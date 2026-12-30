"""
One brain with every skill, and one way to talk to it.

`Mind` is a `Conversation` that also reaches for what the same brain has learned elsewhere:

  things that are really there    `meet` senses them; new ones are asked about
  tools                           fetched in the middle of a sentence when the senses are not enough
  events                          "i soak the pillow . i cool it . is it hard ?"
  plans and causes                "how do i make it hard ?", "why ?", "make it hard ."
  a notebook                      what it is told goes in there, and what is only there it reads up on
  wishes                          "i want to drink something cold .": it walks off and gets it
  real photos                     `look_at` shows them; "is there a dog ?", "what do you see ?", "this is a zorp ." (`photos.asking`)

Whatever is done to things, by which skill ever, is written into one `Diary`. `learn_from_diary` lets the
part that answers "how do i make it hot ?" learn from all of it, also from what was only done at home.

What an utterance calls for is sorted out by a spiking circuit (`Sorter`) that learned it from
sentences of every kind. Each skill keeps the network it was learned with. What they share is the
senses, the memories, the meaning of words, and what is known about the things in view: something
heated is hot for every later question, whichever skill answers it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.acting import Actor
from neurogenesis.brain.choosing import Chooser
from neurogenesis.brain.consequences import FELT, Consequences, State, Step
from neurogenesis.brain.tool_use import NotUnderstood, ToolUser
from neurogenesis.conversation.conversation import FELT_QUALITIES, LOST, NEW, REPLIES, Conversation, Listener, Reply, _Question, learn_to_converse
from neurogenesis.conversation.events import build_event_lessons
from neurogenesis.conversation.goals import LESSONS as WISH_LESSONS, GoalListener, say as say_wish, ways_to_say
from neurogenesis.conversation.lessons import ADD, DEFINE, DEFINED, LITTLE, TELL, THING, Lesson, build_lessons
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.mind.gist import Gist
from neurogenesis.mind.lessons import CALLS, COMPARE, HAPPEN, HOW, MAKE, TALK, WHY, WISH, build
from neurogenesis.mind.readings import LISTENING, Readings, learn_gist
from neurogenesis.mind.recalling import Recall, Recaller, learn_to_recall
from neurogenesis.photos.asking import PhotoTalk
from neurogenesis.shared.experience import N_FELT, Diary, Episode, Moment, join
from neurogenesis.shared.words import Meanings
from neurogenesis.transformer.episodes import ParsedPrompt, tokenize_text
from neurogenesis.transformer.reasoning import MAX_PLAN, NEWS, _picture, _state_of, certainty, plans_for, play_with_things
from neurogenesis.transformer.spiking_transformer import (
    _ATTR_TO_IDX, _OPP_MAP, MAX_WM_SLOTS, SpikingCorticalTransformer, ThoughtGenerationResult,
)
from neurogenesis.transformer.tool_talk import ToolTalk
from neurogenesis.transformer.trying import Thing, try_until
from neurogenesis.world.home_world import WARMTH_WORDS, Goal, HomeWorld, split_wishes
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS, SensorySample

WHAT_IS_IT = "i do not know this . what is it ?"
NO_IDEA = "i do not know ."
NOT_FOUND = "i can not find it ."
ANY = {"something", "anything"}
POINTS = {"it", "place"}      # a word, and a sort of word, that say which thing is meant
ERRAND = 80         # actions it may take to fetch something

HOME = "home"
REMINDERS = 200     # things done at home that it goes over in a night, while it is still learning there
BENCH = "bench"     # where things are tried out one at a time, with nothing around them that matters

# For each tool within reach, a function that uses it on the thing met in this place
Reach = Mapping[str, Callable[[int], float]]


class Switchboard:
    """What an utterance calls for."""

    LR = (0.10, 0.01)
    VIEW = 4              # cells that only tell whether what is spoken of is there
    TELLING = 5.0         # a word is telling if it is heard so many times more often than in talk
    DECISIVE = 100.0      # and so many times more often, that it can hardly be talk ("make", "why") ...
    OFTEN = 0.15          # ... if it is also in this share of the lessons on some skill, so not by chance
    ELSEWHERE = 0.2       # share of questions that is about things not in view

    def __init__(self, ear: Listener, seed: int = 0, events: Sequence[str] = (), comparing: Sequence[str] = ()):
        self.ear, self.seed = ear, seed
        self.events, self.comparing = set(events), set(comparing)
        self.telling: Dict[str, List[str]] = {}
        self.decisive: List[str] = []
        self.knows_ways = bool(self.events)         # to change things, so that "how" and "why" make sense
        self.calls = Sorter(CALLS, seed + 9, n_cues=2048, use_cpp=ear.model.backend == "cpp")

    def _cues(self, words: Sequence[str], in_view: bool, sorts: Optional[Sequence[Optional[str]]] = None) -> List[Tuple[str, ...]]:
        sorts = sorts or [self.ear.sort_of(w) for w in words]
        shape = [
            "<event>" if w in self.events else "<compares>" if w in self.comparing else s
            for w, s in zip(words, self.ear._shape(words, sorts))
        ]
        # "more", where it leaves the meaning to the quality after it, is one piece with it: "more sweet" is like "sweeter"
        shape = [
            s for i, s in enumerate(shape)
            if not (i and s == "<quality>" and shape[i - 1] == "<compares>" and self.ear.meanings.leans(words[i - 1]))]
        # "i would like something soft" is about what is there, if something is. With nothing there, or
        # nothing soft, it is a wish. That changes what each of the words says.
        view = "in view" if in_view else "not in view"
        return [*self.ear._sentence_cues(shape, shape), *((view, w) for w in shape), *((view, str(i)) for i in range(self.VIEW))]

    def learn(self, goals: Sequence[Goal], n: int = 1000, told: Sequence[Sequence[str]] = ()) -> None:
        """`told`: sentences about who did what to whom, which are talk as well."""
        ear, rng = self.ear, np.random.default_rng(self.seed + 200_000)
        slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": sorted(self.events), "c": sorted(self.comparing)}
        heard: List[Tuple[str, Lesson, bool]] = []
        for lesson in build_lessons(16 * n, self.seed + 1):
            absent = lesson.kind in (ADD, DEFINE) or self._new_thing(lesson) or (
                lesson.words[-1] == "?" and not ANY & set(lesson.words) and rng.random() < self.ELSEWHERE)
            heard.append((TALK, lesson, not absent))
            if ANY & set(lesson.words) and lesson.kind not in (ADD, DEFINE, TELL):
                heard.append((WISH, lesson, False))     # nothing like that is here, so somebody goes and gets it
        heard += [(TALK, Lesson(TALK, tuple(words), (LITTLE,) * len(words)), bool(rng.random() < 0.7)) for words in told]
        for _ in range(3 * n):
            goal = goals[rng.integers(len(goals))]
            ways = ways_to_say(goal)
            wordings = WISH_LESSONS[ways[rng.integers(len(ways))]]
            heard.append((WISH, say_wish(goal, wordings[rng.integers(len(wordings))], rng), False))
        for call, known in ((HAPPEN, self.events), (HOW, self.knows_ways), (WHY, self.knows_ways),
                            (MAKE, self.knows_ways), (COMPARE, self.comparing)):
            if known:
                for words in build(call, n, slots, rng):
                    heard.append((call, Lesson(call, tuple(words), (LITTLE,) * len(words)), bool(rng.random() < 0.7)))
        self._notice_telling_words(heard)
        # Telling words alone do not decide: "you made it wet ." only says what became of it
        heard += [(TALK, Lesson(TALK, tuple(words), (LITTLE,) * len(words)), bool(rng.random() < 0.7)) for words in build(TALK, n // 3, slots, rng)]
        order = rng.permutation(len(heard))
        for i, lr in zip(order, np.geomspace(*self.LR, len(order))):
            call, lesson, in_view = heard[int(i)]
            lesson = ear._interrupted(lesson)
            # In the short lists for the other skills every word counts: without "why" it is another question
            sorts = [self._perhaps_unheard(w, p, lesson) for w, p in zip(lesson.words, lesson.parts)] if call in (TALK, WISH) else None
            self.calls.practise([self._cues(lesson.words, in_view, sorts)], [call], lr)

    def _notice_telling_words(self, heard: Sequence[Tuple[str, Lesson, bool]]) -> None:
        """Words that go with one skill much more than with talk, as "why" and "make" do."""
        often = {call: Counter(w for c, lesson, _ in heard if c == call for w in set(lesson.words)) for call in CALLS}
        total = Counter(c for c, _, _ in heard)
        self.telling = {
            call: sorted(w for w, k in often[call].items() if k * total[TALK] > self.TELLING * often[TALK][w] * total[call])
            for call in (HOW, WHY, MAKE)}
        self.decisive = sorted({
            w for call, telling in self.telling.items() for w in telling
            if often[call][w] >= self.OFTEN * total[call] and often[call][w] * total[TALK] > self.DECISIVE * often[TALK][w] * total[call]})

    def may_call_for(self, words: Sequence[str]) -> Set[str]:
        """The skills for which it hears a telling word."""
        return {call for call, telling in self.telling.items() if set(words) & set(telling)}

    def is_no_talk(self, words: Sequence[str]) -> bool:
        """Whether a word in it is hardly ever heard in plain talk."""
        return bool(set(words) & set(self.decisive))

    @staticmethod
    def _new_thing(lesson: Lesson) -> bool:
        return lesson.kind == TELL and lesson.words.count("and") == 1

    def _perhaps_unheard(self, word: str, part: str, lesson: Lesson) -> Optional[str]:
        """People use words it has never heard, most of all when they explain something (as in `Listener.learn`)."""
        ear, sort = self.ear, self.ear.sort_of(word)
        if not word.isalnum() or word in self.events or word in self.comparing:
            return sort
        explained = part == DEFINED or part == THING and self._new_thing(lesson)
        chance = ear.EXPLAINED if explained else ear.MISSED if sort is None else ear.UNKNOWN
        return NEW if ear.rng.random() < chance else sort

    def sort(self, words: Sequence[str], in_view: bool, possible: FrozenSet[str]) -> str:
        if len(possible) == 1:
            return next(iter(possible))
        return self.calls.sort([self._cues(words, in_view)], [possible])[0][0] or TALK


class Mind(Readings, Recall):
    """`tools`, `wishes`, `actor` and `workshop` may be missing; the brain then does without that skill."""

    SURE_ENOUGH = 0.5        # a plan has to come out right in its head more often than this to be told to somebody

    def __init__(
        self, model: SpikingCorticalTransformer, listener: Listener, switch: Optional[Switchboard] = None,
        tools: Optional[ToolTalk] = None, wishes: Optional[GoalListener] = None, actor: Optional[Actor] = None,
        workshop: Optional[Callable[[str], Optional[Thing]]] = None, **language: Any,
    ):
        """
        `workshop` takes a name and gives a real thing of that kind to try things out on, or None.
        `language`: the parts of a `Conversation` that it may have or not (`events`, `words`, `speaker` ...).
        """
        self.switch, self.tools, self.wishes = switch, tools, wishes
        self.actor, self.workshop = actor, workshop
        self.photos: Optional[PhotoTalk] = None     # sees real photos and talks about them
        self.chooser: Optional[Chooser] = None      # which help is worth it at home; in talk only if `tools.chooser` is this one
        self._told: Dict[str, Tuple[State, State]] = {}
        self.diary = Diary()
        self._learned_from = 0       # so many episodes of the diary
        self.recaller: Optional[Recaller] = None    # tells which questions are about what was said on other days
        super().__init__(model, listener, **language)
        if tools is not None:      # a brain saved before they shared word meanings has only those for comparing
            self.meanings = listener.meanings if len(listener.meanings) else tools.tools.meanings

    @classmethod
    def of(cls, talk: Conversation, *skills: Any, **more: Any) -> "Mind":
        """The same brain as in the conversation, with these skills as well."""
        mind = cls(talk.model, talk.listener, *skills, **more, **{k: getattr(talk, k) for k in ("events", "words", "speaker", "together", "order", "dictionary")})
        mind.worked_out = talk.worked_out
        return mind

    _STANDING = (*Recall._STANDING, "sensed", "places", "states", "story", "told_last", "unknown", "guess")

    # -- What all skills live through --------------------------------------------------
    @property
    def diary(self) -> Diary:
        return self._diary

    @diary.setter
    def diary(self, diary: Diary) -> None:
        self._diary, self._learned_from = diary, 0
        if self.actor is not None:
            self.actor.diary = diary          # it writes into the same one

    def learn_from_diary(self) -> None:
        """Learn what comes of doing things from everything that is new in the diary, and go over it."""
        lived = lambda since: [e for e in self.diary.episodes[since:] if e.where != BENCH]    # learned from as it happened
        new = lived(self._learned_from)
        self._learned_from = len(self.diary)
        if self.model.consequences is None:
            self.model.consequences = Consequences(self.model.seed, backend=self.model.backend)
        known = self.model.consequences
        for episode in new:
            known.live(episode)
        rng = np.random.default_rng(self.model.seed + 97_000 + len(self.diary))
        known.go_over(new, rng, remembered=lived(0))
        if self.actor is not None and self.actor.learning:
            for episode in self.diary.only(lambda e: e.where == HOME).sample(REMINDERS, rng):
                self.actor.consequences.live(episode)       # so that one bad day does not undo many good ones

    def sleep(self) -> None:
        """The day is over: it also goes over what was done, and what came of it."""
        super().sleep()
        self.diary.day += 1
        self.learn_from_diary()

    def forget_shared(self) -> None:
        """Lose the diary but for what was only told, and what was learned from it about the doings of other skills."""
        self.diary = self.diary.only(lambda e: False)
        if self.model.consequences is not None:
            self.model.consequences.forget_doings()

    @property
    def meanings(self) -> Meanings:
        return self.listener.meanings

    @meanings.setter
    def meanings(self, meanings: Meanings) -> None:
        self.listener.meanings = meanings
        if self.tools is not None:
            self.tools.tools.meanings = meanings

    def start_over(self) -> None:
        super().start_over()
        self.guess = None                               # what it asked about, to find out what was meant
        if self.photos is not None:
            self.photos.look_away()
        self.sensed: Dict[str, Dict[str, Any]] = {}     # what was felt of the things that are really there
        self.places: Dict[str, int] = {}                # where each of them was met
        self.reach: Reach = {}
        self.unknown: List[str] = []                    # things it has asked about
        self.states: Dict[str, State] = {}              # how things feel after what happened to them
        self.story: Dict[str, List[str]] = {}
        self.told_last: Optional[Tuple[str, str]] = None
        self.used_tool: Optional[str] = None            # in the last reply
        self.calls: List[str] = []                      # what the last utterance was taken to call for
        self._familiar: Set[str] = set()
        self._measured: Dict[str, Set[int]] = {}
        self._touched = 0
        self._wondering: Optional[str] = None           # the quality in question

    # -- Things that are really there ----------------------------------------------
    @property
    def _nouns(self) -> Dict[str, int]:
        nouns = self.model.sensory_brain.noun_word_to_slot
        twins = {t: nouns[self.name(t)] for t in self.scene if "#" in t and self.name(t) in nouns}
        return {**nouns, **twins} if twins else nouns

    @staticmethod
    def name(thing: str) -> str:
        """Two apples are "apple" and "apple#2"."""
        return thing.split("#")[0]

    def _handle(self, word: str) -> str:
        same = 1
        thing = word
        while thing in self.scene or thing in self.sensed:
            same += 1
            thing = f"{word}#{same}"
        return thing

    def meet(self, stimuli: Sequence[Dict[str, Any]], reach: Optional[Reach] = None) -> Reply:
        """
        Come upon things without being told what they are. Each stimulus is what the senses deliver,
        best with a second take (`again`), so that new things can be noticed. `reach` are the tools at hand.
        """
        self.start_over()
        self.calls, self._ties = [], 0
        self.reach = reach or {}
        said = []
        for i, stimulus in enumerate(stimuli[:MAX_WM_SLOTS]):
            sensed = self.model._look_at(stimulus)
            odd = self.tools is not None and self.tools._only_odd(sensed)
            shown = {k: v for k, v in sensed.items() if k != "again"} if odd else sensed
            slot = self.model.encode_scene_to_working_memory(["object_0"], raw_stimuli={0: shown})[0]
            if slot.only_on_paper:
                self._study(slot.entity_name)
                slot.noun_slot = self._nouns[slot.entity_name]
                self._familiar.add(self._handle(slot.entity_name))
            if slot.unfamiliar:
                thing = f"new#{i}"
                self.unknown.append(thing)
            else:
                thing = self._handle(self.model.sensory_brain.noun_slot_to_word[slot.noun_slot])
                said.append(thing)
                if odd:
                    self._familiar.add(thing)
            self.sensed[thing], self.places[thing] = sensed, i
            self.scene.append(thing)
        self.last = self.scene[-1] if self.scene else None
        text = [self._speak("see", t) for t in said]
        if self.unknown:
            text.append(self._ask_what_it_is())
        return Reply(" ".join(text), "add", self.last, self._ties)

    def look_at(self, pictures: np.ndarray) -> None:
        """Be shown real photos (as `photo_world.shrink` gives them), and nothing else. They stay in view until `start_over`."""
        if self.photos is None:
            raise ValueError("this brain has never seen photos; see `photos.asking.PhotoTalk.raised_on`")
        self.start_over()
        self.photos.look(pictures)

    def _study(self, name: str) -> bool:
        """Learn a thing that it only has a page about in its notebook, from the sketches there."""
        page = self.model.notebook.page(name) if self.model.notebook is not None else None
        if page is None or not page.sketches or name in self.model.sensory_brain.noun_word_to_slot:
            return False
        self.model.teach_concept_online(name, views=[SensorySample(concept=name, words=(name,), **s) for s in page.sketches])
        self.listener.little.discard(name)
        return True

    def _ask_what_it_is(self) -> str:
        self.last = self.unknown[0]
        slot = self.model.encode_scene_to_working_memory(["object_0"], raw_stimuli={0: self.sensed[self.last]})[0]
        self.model._asked_about = slot if slot.unfamiliar else None
        return WHAT_IS_IT

    def _hear_what_it_is(self, text: str) -> Optional[str]:
        """Learn the name of the thing it asked about; None if this was no answer."""
        thing = self.unknown[0]
        if "?" in text or self.model._asked_about is None:
            return None
        try:
            word = self.model.hear_answer(text)["word"]
        except ValueError:
            return None
        self.listener.little.discard(word)
        self.unknown.pop(0)
        known = self._handle(word)
        for store in (self.sensed, self.places):
            store[known] = store.pop(thing)
        self.scene[self.scene.index(thing)] = known
        self._familiar.add(known)
        self.last, self._slots = known, {}
        reply = self._speak("see", known)
        return f"{reply} {self._ask_what_it_is()}" if self.unknown else reply

    def _speak(self, reply: str, thing: str, quality: Optional[str] = None) -> str:
        if thing in self._nouns:
            return super()._speak(reply, thing, quality)
        return REPLIES[reply].replace("the {n}", "it").format(q=quality)     # there is no word for it yet

    def _describe(self, thing: str, act: Optional[str], qualities: Sequence[str]) -> str:
        return super()._describe(thing, act, qualities) if thing in self._nouns else f"it is {' and '.join(qualities)} ."

    # -- One utterance -------------------------------------------------------------
    def takes(self, text: str) -> bool:
        """Whether one of its skills is meant, or it waits for an answer, so that this is no story about somebody."""
        words = [self.listener.own_name(w) for w in tokenize_text(text)]
        words = self.listener.plain(words)
        if self.guess is not None and self._answers(words):
            return True
        return (bool(self.unknown) or self._asks_for_what_was_said(words)
                or self._calls_for(words, wish=self.actor is not None and self.wishes is not None) != TALK)

    def begin_turn(self, words: Sequence[str]) -> None:
        super().begin_turn(words)
        self.guess = None

    def say(self, text: str) -> Reply:
        self.used_tool, self.calls = None, []
        about_photo = self.photos.answer(self, text.lower().strip()) if self.photos is not None else None
        return super().say(text.lower().strip()) if about_photo is None else about_photo

    def _reply(self, words: Sequence[str]) -> Reply:
        self._as_before()
        text = " ".join(words)
        if self.unknown:
            learned = self._hear_what_it_is(text)
            if learned is not None:
                return Reply(learned, DEFINE, self.last, self._ties)
        for word in words:
            self._study(word)
        if self.puzzle is None and self.guess is None and self._asks_about_then(words):
            return super()._reply(words)
        settled, told = self._settle(words), len(self.diary.told)
        if settled is not None:
            if told == self._before_last:                  # nothing came of it that could be asked for on another day
                self._keep_as_said(words, settled.text)
            return settled
        if self.actor is not None and self.wishes is not None and self.puzzle is None:
            if self._calls_for(words, wish=True) == WISH:
                goal = self.wishes.understand(text)
                if goal is not None:
                    self.calls = [WISH]
                    return Reply(self._fetch(goal), WISH, self.last, self._ties)
        return super()._reply(words)

    def _qualities(self, words: Sequence[str]) -> List[str]:
        meanings = (self.listener.meaning(w) for w in words if self.listener.sort_of(w) == "quality")
        return [m for m in meanings if m in _ATTR_TO_IDX]

    def _fits(self, thing: str, qualities: Sequence[str]) -> bool:
        slot = self._in_mind(self.scene)[self.scene.index(thing)]
        # Being the only one that is at all spicy will do, but not being the least warm to be cold
        return all(
            certainty(slot.sensory_profile, q) > 0
            or _ATTR_TO_IDX[q] not in _OPP_MAP and slot.contrast_keys[_ATTR_TO_IDX[q]] > 0.5 for q in qualities)

    def _in_view(self, words: Sequence[str]) -> bool:
        """Whether something that is there, or was just talked about, may be what is spoken of."""
        if any(w in self._nouns for w in words):
            return any(w in self.scene or w == self.last for w in words)
        return any(self._fits(t, self._qualities(words)) for t in self.scene)

    def _at_hand(self, words: Sequence[str]) -> bool:
        """Whether what is wished for is there already, just as it is wished."""
        things = [w for w in words if w in self._nouns] or self.scene
        return any(t in self.scene and self._fits(t, self._qualities(words)) for t in things)

    def _calls_for(self, words: Sequence[str], wish: bool = False) -> str:
        if self.switch is None:
            return TALK
        possible = {TALK}
        if wish and not self._at_hand(words):
            possible.add(WISH)
        if self.model.consequences is not None:
            possible |= self.switch.may_call_for(words)
            if self.switch.is_no_talk(words):
                possible.discard(TALK)      # if the skill can not do anything with it, it is talk after all
            if any(w in self.model.consequences.words for w in words):
                possible.add(HAPPEN)
        if self._comparable() is not None and any(w in self.switch.comparing for w in words):
            possible.add(COMPARE)
        return self.switch.sort(words, self._in_view(words), frozenset(possible))

    def _respond(self, words: List[str]) -> Tuple[str, str]:
        words = [self._deed(w) for w in words]
        heard = self._pick_up(words)
        if heard is not None:
            return heard, TELL
        if self.puzzle is None:
            call = self._calls_for(words)
            act = {HAPPEN: self._happen, HOW: self._how, WHY: self._why, MAKE: self._make, COMPARE: self._compare}.get(call)
            reply = act(words) if act is not None and not self._puzzled_by(words) else None
            if reply is not None:
                self.calls.append(call)
                return reply, call
        self.calls.append(TALK)
        return super()._respond(words)

    def _pick_up(self, words: List[str]) -> Optional[str]:
        """
        Somebody says a word that was never explained about a thing that is really there: "the first one is
        plomy", or next to a word that compares, "the first one is more plomy". It feels what the thing is like, or
        how it differs from the other one or from before something happened to it, and what the word goes with
        that way becomes its meaning bit by bit. None if the sentence is about something else.
        """
        if words[-1] == "?" or self.puzzle is not None or self.switch is None or not self.sensed:
            return None
        new = [w for before, w in zip(["", *words], words) if before not in ("a", "an", "the") and self._is_unexplained(w)]
        points = [i for i, (w, sort) in enumerate(zip(words, self.listener.sorts_of(words))) if w in self.scene or POINTS & {w, sort}]
        if len(new) != 1 or not points or words.index(new[0]) < points[0]:
            return None              # nothing says which thing is meant, several words are new, or it is a deed ("i zup the first one")
        thing = self.last if "it" in words else self._which([w for w in words if w not in new])
        if thing not in self.sensed:
            return None
        said = [w for w in words if w in new or w in self.switch.comparing]
        now = self._felt_of(thing)
        if set(said) & self.switch.comparing:
            other = [t for t in self.scene if t in self.sensed and t != thing]
            if len(other) != 1:
                return None          # than which other one ?
            self.meanings.hear_of(said, now, self._felt_of(other[0]))
        else:
            self.meanings.hear_of(said, now)
        self.last = thing
        return REPLIES["noted"].format(n=self.name(thing), q=" ".join(said))

    def _is_unexplained(self, word: str) -> bool:
        """Whether it has at most a meaning for the word that it found out by itself."""
        ear = self.listener
        return (word.isalnum() and word not in _ATTR_TO_IDX and word not in self._nouns and word not in ear.little and word not in self.switch.comparing | self.switch.events
                and word not in self.model.heard_words and not ear.familiar(word))

    def _felt_of(self, thing: str) -> np.ndarray:
        """What it feels of a thing that is there, on average over all takes."""
        sensed = self.sensed[thing]
        return np.mean([join(take) for take in (sensed, sensed.get("again", sensed))], axis=0)

    def _deed(self, word: str) -> str:
        """The event it has seen most of that a new word for doing something stands for."""
        known = self.model.consequences
        if known is None or word not in self.meanings.deeds or word in known.words or self.listener.sort_of(word) != NEW:
            return word
        return self.meanings.deed_like(word, known.words) or word

    def _note(self, thing: str, qualities: Sequence[Optional[str]], lacks: Sequence[Optional[str]] = ()) -> str:
        reply = super()._note(thing, qualities, lacks)
        so = [q for q in qualities if q in _ATTR_TO_IDX]
        if reply != LOST and so:
            self.told_last = (thing, so[0])
        return reply

    def _remove(self, thing: str) -> str:
        reply = super()._remove(thing)
        if reply != LOST:
            for store in (self.sensed, self.states, self.story):
                store.pop(thing, None)
        return reply

    # -- What is known about each thing ----------------------------------------------
    def _in_mind(self, things: Sequence[str]) -> List[Any]:
        """Working memory of these things as they are now: as sensed, or else imagined, after all that happened."""
        key = (self._touched, tuple((t, tuple(self.changed.get(t, ()))) for t in things))
        if key not in self._slots:
            real = {i: self._shown(t) for i, t in enumerate(things) if t in self.sensed}
            names = [f"object_{i}" if i in real else self.name(t) for i, t in enumerate(things)]
            slots = self.model.encode_scene_to_working_memory(
                names, {i: list(self.changed.get(t, ())) for i, t in enumerate(things)}, real)
            happened = [i for i, t in enumerate(things) if t in self.states]
            for i in happened:
                usual = self.model._remember(self.name(things[i]))[1]
                slots[i] = _picture(self.model, slots[i], self._now(things[i]), usual)
            if happened:
                self.model._compare_slots(slots)
            self._slots[key] = slots
        return self._slots[key]

    def _shown(self, thing: str) -> Dict[str, Any]:
        # Something familiar that is odd in one way must not be taken for new
        return {k: v for k, v in self.sensed[thing].items() if k != "again" or thing not in self._familiar}

    def _now(self, thing: str) -> Optional[State]:
        """How it feels, with what was said about it since."""
        state = self.states.get(thing)
        if state is None:
            real = {0: self._shown(thing)} if thing in self.sensed else {}
            state = _state_of(self.model.encode_scene_to_working_memory(["object_0" if real else self.name(thing)], raw_stimuli=real)[0])
        if state is None:
            return None
        for quality in self.changed.get(thing, ()):
            state = self._as_told(state, quality)
        return state

    def _as_told(self, state: State, quality: str) -> State:
        """What was only said, "it is wet", as a feeling: the one sensation that sets wet most apart from dry."""
        pair, at = self._sides(quality), self._felt_as(quality)
        if pair is None or at is None:
            return state
        this, other = (np.concatenate([side[s] for s, _ in FELT]) for side in pair)
        felt = np.concatenate([state[s] for s, _ in FELT])
        # The word brings to mind an average of many things; someone who mentions it means clearly so
        felt[at] = np.clip(this[at] + (this[at] - other[at]) / 2, 0.0, 1.0)
        parts = np.split(felt, np.cumsum([n for _, n in FELT])[:-1])
        return {s: part.astype(np.float32) for (s, _), part in zip(FELT, parts)}

    def _sides(self, quality: str) -> Optional[Tuple[State, State]]:
        """What the word and its opposite bring to mind, or None if it has none."""
        opposite = _OPP_MAP.get(_ATTR_TO_IDX.get(quality))
        if opposite is None:
            return None
        if quality not in self._told:
            pair = (self.model.sensory_brain.perceive(words=[w]) for w in (quality, ATTRIBUTE_WORDS[opposite]))
            self._told[quality] = tuple({s: getattr(p, f"imagined_{s}") for s, _ in FELT} for p in pair)
        pair = self._told[quality]
        return None if any(v is None for side in pair for v in side.values()) else pair

    def _fit(self, thing: str, quality: str) -> Callable[[State], float]:
        slot = self._in_mind([thing])[0]
        usual = self.model._remember(self.name(thing))[1]
        return lambda s: certainty(_picture(self.model, slot, s, usual).sensory_profile, quality)

    # -- Tools -----------------------------------------------------------------------
    def _think(self, scene: Sequence[str], parsed: ParsedPrompt, max_words: int) -> ThoughtGenerationResult:
        res = super()._think(scene, parsed, max_words)
        thing = scene[res.attended_slot]
        if self.tools is None or not self.reach or thing not in self.sensed or thing in self.states:
            return res
        hands, slot = self.tools, res.attended_slot
        hands._sensed = {i: self.sensed[t] for i, t in enumerate(scene) if t in self.sensed}
        hands._familiar = {i for i, t in enumerate(scene) if t in self._familiar}
        hands._measured = {(i, q) for i, t in enumerate(scene) for q in self._measured.get(t, ())}
        self.model._wm_slots = res.wm_slots
        bench = {tool: (lambda i, use=use: use(self.places[scene[i]])) for tool, use in self.reach.items()}
        checks, ties = hands._weigh(res, bench)
        self._ties += ties
        if self._wondering is not None:
            about = self._felt_as(self._wondering)
            checks = [c for c in checks if int(np.argmax(np.abs(hands.tools.tells(c.tool)))) == about]
        if checks:
            check, fetch = hands.choose(checks)
            if fetch:
                hands._read(check.tool, slot, bench)
                self.sensed[thing], self.used_tool = hands._sensed[slot], check.tool
                self._familiar.add(thing)
                self._measured[thing] = {q for i, q in hands._measured if i == slot}
                self._touched += 1
                res = super()._think(scene, parsed, max_words)
        return res

    def _answer(self, question: _Question, words: Sequence[str], parts: Sequence[str]) -> str:
        self._wondering = question.quality      # "is it hot ?" is no reason to fetch the scales
        try:
            return super()._answer(question, words, parts)
        finally:
            self._wondering = None

    def _felt_as(self, quality: str) -> Optional[int]:
        """
        The sensation that sets a quality most apart from its opposite, by its place among all of them. It goes by
        what the two words have come to mean, and only without that by what they bring to mind, which is blurry.
        """
        if quality not in _ATTR_TO_IDX and self.meanings.has_own(quality):
            return self.meanings.about(quality)[0]
        known, opposite = self.meanings, self._opposite(quality)
        if opposite is not None and known.sure(quality) and known.sure(opposite):
            return int(np.argmax(np.abs(known.links[quality] - known.links[opposite])[:N_FELT]))
        pair = self._sides(quality)
        if pair is None:
            return None
        apart = np.concatenate([np.abs(pair[0][s] - pair[1][s]) for s, _ in FELT])
        return int(np.argmax(apart))

    def _comparable(self) -> Optional[List[str]]:
        """Two things that were both sensed twice, and to which nothing happened since."""
        if self.tools is None:
            return None
        there = [t for t in self.scene if "again" in self.sensed.get(t, ()) and t not in self.states and not self.changed.get(t)]
        return there if len(there) == 2 == len(self.scene) else None

    def _compare(self, words: List[str]) -> Optional[str]:
        pair = self._comparable()
        if pair is None:
            return None
        takes = [[self.sensed[t], self.sensed[t]["again"]] for t in pair]
        bench = {tool: (lambda i, use=use: use(self.places[pair[i]])) for tool, use in self.reach.items()}
        try:
            sorts = [self.listener.sort_of(w) for w in words]      # what "red" has to do with sensations it does not know either
            unknown = [w for w, s in zip(words, sorts) if s == NEW or s == "quality" and not self.meanings.sure(w)]
            if self.tools.chooser is not None:
                turn = self.tools.compare_two(" ".join(words), *takes, bench, unknown)
                self._ties += turn.simultaneous_count
                self.last, self.used_tool = pair[turn.slot], turn.tool
                return turn.text
            choice = self.tools.tools.answer(" ".join(words), *takes, bench, unknown=unknown)
        except NotUnderstood:
            return None
        self._ties += choice.simultaneous_count
        self.last, self.used_tool = pair[choice.answer], choice.tool
        return choice.sentence

    # -- Events, plans and causes --------------------------------------------------------
    def _which(self, words: Sequence[str]) -> Optional[str]:
        """The thing that something is done to: understood as if it were only touched."""
        named = [w for w in words if w in self._nouns]
        if named:
            return named[0]
        plain = ["touch" if w in self.model.consequences.words else w for w in words]
        _, parts, _ = self.listener.understand(plain, False)
        pointed = self._point(plain, parts, "touch_feel")
        if pointed is None:
            return None
        scene, parsed = pointed
        return scene[super()._think(scene, parsed, 0).attended_slot]

    def _happen(self, words: List[str]) -> Optional[str]:
        thing = self._which(words)
        state = None if thing is None or self.name(thing) not in self._nouns else self._now(thing)
        if state is None:
            return LOST
        before = self._in_mind([thing])[0].sensory_profile
        events = [w for w in words if w in self.model.consequences.words]
        for event in events:
            state = self.model.consequences.foresee(state, event)
            self.story.setdefault(thing, []).append(event)
        self._becomes(thing, state)
        rise = self._in_mind([thing])[0].sensory_profile - before
        news = [i for i in np.argsort(-rise) if rise[i] >= NEWS and ATTRIBUTE_WORDS[i] not in ("edible", "hazard")]
        for event in events:
            self._was_done(thing, event, [ATTRIBUTE_WORDS[int(i)] for i in news] if event == events[-1] else [])
        if news:
            return self._speak("noted", thing, ATTRIBUTE_WORDS[int(news[0])])
        return self._speak("see", thing)

    def _relive(self, thing: str, deed: str) -> None:
        state = self._now(thing) if self.model.consequences is not None and deed in self.model.consequences.words else None
        if state is not None:
            self.story.setdefault(thing, []).append(deed)
            self._becomes(thing, self.model.consequences.foresee(state, deed))

    def _becomes(self, thing: str, state: State) -> None:
        self.states[thing] = state
        self.changed.pop(thing, None)      # is part of the state now
        self.last = thing
        self._touched += 1

    def _about(self, words: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
        thing = next((w for w in words if w in self._nouns), None) or self.last
        return thing, next(iter(self._qualities(words)), None)

    def _puzzled_by(self, words: Sequence[str]) -> bool:
        """Whether it is about a word that has to be explained first: "how come the rizudi is loud ?"."""
        sorts = self.listener.sorts_of(words)
        known = self.switch.events | self.switch.comparing
        return THING not in sorts and any(s == NEW and w not in known and not self.listener.familiar(w) for w, s in zip(words, sorts))

    def _how(self, words: List[str]) -> Optional[str]:
        thing, quality = self._about(words)
        if quality is None:
            return None
        state = None if thing is None or self.name(thing) not in self._nouns else self._now(thing)
        if state is None:
            return LOST
        self.last, fit = thing, self._fit(thing, quality)
        if fit(state) > 0:
            return self._speak("yes", thing, quality)
        steps = self._way_to(state, fit, MAX_PLAN)
        return NO_IDEA if steps is None else self._plan(steps)

    def _way_to(self, state: State, fit: Callable[[State], float], max_steps: int) -> Optional[Tuple[str, ...]]:
        """The plan it trusts most, and of equally trusted ones the one with the least to do and to walk; None if it trusts none enough."""
        known = self.model.consequences
        plans = plans_for(known, state, fit, max_steps, self.SURE_ENOUGH, anywhere=True)
        best = min(plans, key=lambda p: (-round(p.trust, 6), len(p.steps), sum(bool(known.step(e).needs) for e in p.names), -p.margin), default=None)
        return None if best is None else best.names

    def _plan(self, steps: Sequence[str]) -> str:
        return " , then ".join(self._in_words(self.model.consequences.step(e)) for e in steps) + " ."

    @staticmethod
    def _in_words(step: Step) -> str:
        """One step in words. Rooms and furniture have no names, only the numbers by which it knows them."""
        place = dict(step.needs).get("place")
        act = f"{step.action} it{'' if step.using is None else f' with {step.using}'}"
        return act if place is None else f"take it to room {place} and {act} there"

    def _why(self, words: List[str]) -> Optional[str]:
        thing, quality = self._about(words)
        if quality is None and any(self.listener.sort_of(w) in (NEW, THING) for w in words):
            return None         # "why is the bell blicky ?" is about a word it does not know
        if quality is None and self.told_last is not None:
            thing, quality = self.told_last
        elif quality is None and thing in self.story:      # why it is as it was just said to be
            return self._plan(self.story[thing][-1:])
        if quality is None or thing is None or self.name(thing) not in self._nouns:
            return None
        if thing not in self.story and not self.changed.get(thing):
            return None         # nothing happened that could be a reason, so say whether it is so at all
        self.last, known = thing, self.model.consequences
        state, fit = _state_of(self.model.encode_scene_to_working_memory([self.name(thing)])[0]), self._fit(thing, quality)
        if state is None:
            return NO_IDEA
        cause, was = None, fit(state) > 0
        for event in self.story.get(thing, ()):            # what it saw happen, if that explains it
            state = known.foresee(state, event)
            now = fit(state) > 0
            cause, was = (event if now and not was else cause if now else None), now
        if cause is not None:
            return self._plan([cause])
        steps = self._way_to(_state_of(self.model.encode_scene_to_working_memory([self.name(thing)])[0]), fit, 1)
        return NO_IDEA if steps is None else self._plan(steps)

    def _make(self, words: List[str]) -> Optional[str]:
        """Do it, learning from what goes wrong; without a workshop it can only say how."""
        thing, quality = self._about(words)
        thing_there = self.workshop(self.name(thing)) if thing is not None and self.workshop is not None else None
        if quality is None or thing_there is None or self.name(thing) not in self._nouns or not self.model.consequences.words:
            return self._how(words)      # in the workshop there is no stove to take it to
        real = _Watched(thing_there)
        lived = self.model.consequences.lived
        before = len(lived)
        attempt = try_until(self.model, real, quality, seed=self.model.seed + before)
        self._write_down(lived[before:])
        self.story[thing] = list(attempt.events)
        self._becomes(thing, real.felt)
        for event in attempt.events:
            self._was_done(thing, event, [quality] if attempt.reached and event == attempt.events[-1] else [], by_me=True)
        if not attempt.reached:
            return f"i can not make it {quality} ."
        done = " , then ".join(f"i {e} it" for e in attempt.events)
        return f"{done} . {self._speak('yes', thing, quality)}"

    def _write_down(self, lived: Sequence[Tuple[State, str, State]]) -> None:
        """What was tried out on real things."""
        for before, event, after in lived:
            self.diary.add(Episode(Moment(join(before)), event, Moment(join(after)), BENCH))

    # -- Wishes ------------------------------------------------------------------------------
    def _fetch(self, goal: Goal) -> str:
        actor = self.actor
        actor.world.goal = goal
        steps = actor.pursue(goal, ERRAND)
        held = actor.world.held
        if steps is None or held is None:
            return NOT_FOUND
        found = actor.things[held]
        for store in (self.sensed, self.states, self.story, self.changed):
            store.pop(found.word, None)
        self._touched += 1
        self.scene = [*(t for t in self.scene if t != found.word), found.word][-MAX_WM_SLOTS:]
        self.last = found.word
        if found.warmth in WARMTH_WORDS:
            self.changed[found.word] = [found.warmth]
        return self._speak("here", found.word)

    # -- Saving --------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the brain at `path`, and next to it everything else it has learned."""
        path = Path(path)
        super().save(path)
        meta: Dict[str, Any] = {"learned_from": self._learned_from}
        self.diary.save(path.with_suffix(".diary.npz"))
        arrays: Dict[str, np.ndarray] = {}
        if self.switch is not None:
            meta["switch"] = {"seed": self.switch.seed, "events": sorted(self.switch.events),
                              "comparing": sorted(self.switch.comparing), "telling": self.switch.telling, "decisive": self.switch.decisive,
                              "calls": self.switch.calls.state()}
            arrays["switch"] = self.switch.calls.net.syn_weight
        if self.wishes is not None:
            meta["wishes"] = {"verbs": sorted(self.wishes.verbs), "little": sorted(self.wishes.little), "plays": self.wishes.plays.state(),
                              "seed": self.wishes.plays.seed - 5}
            arrays["wishes"] = self.wishes.plays.net.syn_weight
        if self.gist is not None:
            meta["gist"], arrays["gist"] = self.gist.state(), self.gist.wants.net.syn_weight
        if self.tools is not None:
            self.tools.tools.save(path.with_suffix(".tools.npz"))
            self.tools.save(path.with_suffix(".checking.npz"))
        if self.actor is not None:
            self.actor.save(path.with_suffix(".acting.npz"))
        if self.chooser is not None:
            self.chooser.save(path.with_suffix(".choosing.npz"))
            meta["chooses_in_talk"] = self.tools is not None and self.tools.chooser is self.chooser
        if self.recaller is not None:
            meta["recaller"] = {"seed": self.recaller.seed, "heard": sorted(self.recaller.heard), "asks": self.recaller.asks.state()}
            arrays["recaller"] = self.recaller.asks.net.syn_weight
        if self.photos is not None:
            self.photos.save(path.with_suffix(".photos.npz"))
        meta["has"] = [k for k in ("tools", "actor", "chooser") if getattr(self, k) is not None]
        np.savez_compressed(path.with_suffix(".mind.npz"), meta_json=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str | Path, use_cpp: bool = True, home: Optional[HomeWorld] = None,
             workshop: Optional[Callable[[str], Optional[Thing]]] = None) -> "Mind":
        """`home` must be the one it knows, or it has to get used to another."""
        path = Path(path)
        talk = Conversation.load(path, use_cpp)
        model, ear = talk.model, talk.listener
        data = np.load(path.with_suffix(".mind.npz"), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        switch = wishes = tools = actor = None
        if "switch" in meta:
            m = meta["switch"]
            switch = Switchboard(ear, m["seed"], m["events"], m["comparing"])
            switch.telling, switch.decisive = m["telling"], m.get("decisive", [])
            switch.calls.restore(m["calls"], data["switch"])
        if "wishes" in meta:
            m = meta["wishes"]
            wishes = GoalListener(ear, m["seed"])
            wishes.verbs, wishes.little = set(m["verbs"]), set(m["little"])
            wishes.plays.restore(m["plays"], data["wishes"])
        if "tools" in meta["has"]:
            tools = ToolTalk.load(path.with_suffix(".checking.npz"), model, ToolUser.load(path.with_suffix(".tools.npz"), model.sensory_brain))
        if "actor" in meta["has"] and home is not None:
            actor = Actor.load(path.with_suffix(".acting.npz"), model, home)
        mind = cls.of(talk, switch, tools, wishes, actor, workshop)
        if "gist" in meta:
            mind.listen_with(Gist.restore(ear, talk.words, meta["gist"], data["gist"]))
        if "chooser" in meta["has"]:
            mind.chooser = Chooser.load(path.with_suffix(".choosing.npz"))
            if meta["chooses_in_talk"]:
                mind.tools.chooser = mind.chooser
        if "recaller" in meta:
            m = meta["recaller"]
            mind.recaller = Recaller(m["seed"], use_cpp)
            mind.recaller.heard = set(m["heard"])
            mind.recaller.asks.restore(m["asks"], data["recaller"])
        if path.with_suffix(".photos.npz").exists():
            mind.photos = PhotoTalk.load(path.with_suffix(".photos.npz"), ear)
        if path.with_suffix(".diary.npz").exists():
            mind.diary, mind._learned_from = Diary.load(path.with_suffix(".diary.npz")), meta["learned_from"]
            mind.start_over()       # with all that it was told
        return mind


class _Watched:
    """A real thing, remembering how it was last felt."""

    def __init__(self, thing: Thing):
        self.thing = thing

    def fresh(self) -> State:
        self.felt = self.thing.fresh()
        return self.felt

    def do(self, event: str) -> State:
        self.felt = self.thing.do(event)
        return self.felt


SKILLS = ("wishes", "events", "tools", "acting")


def learn_skill(mind: Mind, skill: str, seed: int, home: Optional[HomeWorld] = None, play: int = 3000,
                talks: int = 800, go_on: bool = False) -> None:
    """
    One more thing to learn, whatever the brain knows already (`acting` is of use only with
    `wishes`). `play` are steps about the home, `talks` the talks in which to try out tools.
    With `go_on` it still learns from what it does at home later; `Mind.learn_from_diary` then belongs to every night.
    """
    from neurogenesis.training.tool_practice import raise_tool_user
    from neurogenesis.transformer.tool_talk_benchmark import practise_talking
    from neurogenesis.world.sensory_world import EmbodiedWorld
    from neurogenesis.world.workbench import Workbench

    model = mind.model
    if skill == "wishes":
        mind.wishes = GoalListener(mind.listener, seed)
        mind.wishes.learn(split_wishes(seed)[0])
    elif skill == "events":
        mind._write_down(play_with_things(model, seed))
    elif skill == "tools":
        bench = Workbench(seed)
        mind.tools = ToolTalk(model, raise_tool_user(model.sensory_brain, bench, seed, meanings=mind.meanings), seed)
        practise_talking(mind.tools, bench, EmbodiedWorld(seed=seed), seed, talks)
    elif skill == "acting":
        mind.actor = Actor(model, (home if home is not None else HomeWorld.large(seed)).copy(seed + 7), seed)
        mind.actor.diary = mind.diary
        mind.actor.play(play)
        mind.actor.learning = go_on
    else:
        raise ValueError(f"unknown skill {skill!r}; known: {', '.join(SKILLS)}")


def learn_shared_meanings(mind: Mind, seed: int) -> None:
    """
    Give all skills one meaning for each word: go over what it remembers of things and of what was
    done to them, together with the words that were said, and hear "more" next to words for qualities.
    """
    from neurogenesis.training.tool_practice import hear_more
    from neurogenesis.world.workbench import Workbench

    brain, known = mind.model.sensory_brain, mind.model.consequences
    mind.meanings.recall([
        (tuple(w for w in e["words"] if w in FELT_QUALITIES), join(e)) for e in brain.episodic_buffer], seed)
    if known is not None:
        for before, event, after in (e for e in known.lived if e[1] not in known.doings):     # nobody said a word at the others
            mind.meanings.hear((event,), Moment(join(before)), Moment(join(after)), doing=True)
    if mind.tools is not None:
        hear_more(mind.tools.tools, Workbench(seed), np.random.default_rng(seed + 97_000))


def learn_what_is_called_for(mind: Mind, seed: int, knows_ways: Optional[bool] = None) -> None:
    """
    Learn to tell from a sentence which skill it needs. Comes last, since it depends on what there is.
    `knows_ways`: whether "how" and "why" are about changing things; by default, if it knows how to.
    """
    comparing = mind.meanings.comparing() if mind.tools is not None else []
    known = mind.model.consequences
    mind.switch = Switchboard(mind.listener, seed, known.words if known is not None else (), comparing)
    mind.switch.knows_ways = known is not None and bool(known.events) if knows_ways is None else knows_ways
    events = [] if mind.events is None else build_event_lessons(600, seed + 1)
    mind.switch.learn(split_wishes(seed)[0], told=[words for x in events for words in (x.told, x.asked)])


def learn_everything(
    model: SpikingCorticalTransformer, seed: int = 0, home: Optional[HomeWorld] = None,
    workshop: Optional[Callable[[str], Optional[Thing]]] = None, play: int = 3000, talks: int = 800, listening: int = LISTENING, **language: Any,
) -> Mind:
    """Teach one brain that knows words and objects to converse, and then every other skill, one after
    another. `language`: what else to give `learn_to_converse`."""
    mind = Mind.of(learn_to_converse(model, seed, **language), workshop=workshop)
    learn_skills(mind, seed, SKILLS, home, play, talks, listening)
    return mind


def learn_skills(mind: Mind, seed: int, skills: Sequence[str] = SKILLS, home: Optional[HomeWorld] = None,
                 play: int = 3000, talks: int = 800, listening: int = LISTENING) -> None:
    """
    Teach a brain that can converse these skills, and then what they have in common. It goes on learning at home.
    `listening`: lessons per kind of sentence in listening loosely (see `gist`), 0 for none.
    """
    for skill in skills:
        learn_skill(mind, skill, seed, home, play, talks, go_on=True)
    if "acting" in skills:
        mind.learn_from_diary()
    learn_shared_meanings(mind, seed)
    learn_what_is_called_for(mind, seed)
    learn_to_recall(mind, seed)
    if listening:
        learn_gist(mind, seed, listening)
