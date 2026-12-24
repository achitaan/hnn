"""
Understanding what someone wants done: "i want to drink something cold , but not sweet ."

`GoalListener` builds on the `Listener` of a conversation, which knows what words mean. Another
`Sorter` learns from lessons which part each word plays in a wish: a quality that is wanted, one
that is not, a thing, what is to be done, or nothing much. How the parts make up a `Goal` is
written by hand, as is the list of parts.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import NEW, Listener
from neurogenesis.conversation.lessons import LITTLE, THING, Lesson
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.spiking_transformer import _HEAD_OF
from neurogenesis.world.home_world import WARMTH_WORDS, Goal

WANTED, AVOIDED, DO = "wanted", "avoided", "do"
PARTS = (WANTED, AVOIDED, THING, DO, LITTLE)
ACT_OF: Dict[str, str] = {"taste": "taste_bite", "touch": "touch_feel", "listen": "listen_hear"}
_SENSE_OF_ACT = {act: sense for sense, act in ACT_OF.items()}
_SENSE_OF_HEAD = {"taste": "taste", "tactile": "touch", "acoustic": "listen"}

VERBS: Dict[str, Tuple[str, ...]] = {
    "taste": ("bite", "taste", "eat", "drink"), "touch": ("touch", "hold", "feel"), "listen": ("listen to", "hear"),
}
LESSONS: Dict[str, Tuple[str, ...]] = {
    "qualities": (
        "{v} something {q} .", "i want to {v} something {q} .", "find something {q} to {v} .", "you should {v} something {q} .",
        "can you {v} something {q} ?", "let us {v} a {q} thing .", "now {v} something that is {q} .", "please {v} one that is {q} .",
        "something {q} is what i want to {v} .", "look for something {q} and {v} it .", "if you see something {q} , {v} it .",
        "i hope to {v} a {q} one today .", "she asks you to {v} something very {q} .",
    ),
    "unspoken": (
        "i want something {q} .", "find something {q} .", "bring me something {q} .", "give me a {q} thing .", "i need something {q} now .",
        "can i have something {q} ?", "is there something {q} ?", "you know what i want , something {q} .", "it is something {q} that i want .",
         "look for one that is {q} .", "something {q} , please .",
    ),
    "avoid": (
        "{v} something {q} but not {x} .", "i want to {v} something {q} and not {x} .", "find something {q} , not {x} , to {v} .",
        "{v} something {q} that is not too {x} .", "{v} something {q} , but it must not be {x} .", "do not {v} something {x} , {v} something {q} .",
        "{v} a {q} thing , nothing {x} .", "it should be {q} and never {x} when you {v} it .", "something not {x} but {q} is what i want to {v} .",
        "unless it is {x} , {v} something {q} .", "{v} something {q} , never {x} .", "never {v} something {x} , only something {q} .",
        "find me something {q} , nothing that is {x} , to {v} .", "{x} is wrong , {v} something {q} .", "i hate {x} , let me {v} something {q} .",
        "{v} something {q} . it can not be {x} .", "find something {q} but never something {x} that i can {v} .",
    ),
    "named": (
        "{v} the {n} .", "i want to {v} the {n} .", "find the {n} and {v} it .", "can you {v} a {n} ?", "now {v} the {n} .",
        "you should {v} this {n} .", "where is the {n} ? i want to {v} it .", "the {n} is there for you to {v} .", "let me {v} my {n} .",
    ),
    "named_warmth": (
        "{v} the {n} when it is {t} .", "i want to {v} the {t} {n} .", "make the {n} {t} and {v} it .", "{v} a {n} that is {t} .",
        "the {n} should be {t} when you {v} it .", "can you {v} the {n} {t} ?", "get the {n} {t} , i want to {v} it .",
    ),
}


def spoken_sense(goal: Goal) -> Optional[str]:
    """The sense that the qualities themselves suggest, when none is mentioned."""
    for q in goal.qualities or ((goal.temperature,) if goal.temperature else ()):
        return _SENSE_OF_HEAD.get(_HEAD_OF[q])
    return None


def ways_to_say(goal: Goal) -> List[str]:
    """The groups of wordings that can express this goal."""
    if goal.thing:
        return ["named_warmth" if goal.temperature else "named"]
    if goal.avoid:
        return ["avoid"]
    return ["qualities"] + (["unspoken"] if spoken_sense(goal) == goal.sense else [])


def say(goal: Goal, template: str, rng: np.random.Generator) -> Lesson:
    """Put a goal into words, with the part that each word plays."""
    qualities = [*goal.qualities, *([goal.temperature] if goal.temperature and not goal.thing else [])]
    rng.shuffle(qualities)
    joint = [("and", LITTLE)] if rng.random() < 0.7 else [(",", LITTLE)]
    out: List[Tuple[str, str]] = []
    for word in template.split():
        if word == "{q}":
            for i, q in enumerate(qualities):
                out += [*(joint if i else []), (q, WANTED)]
        elif word == "{v}":
            verbs = VERBS[goal.sense]
            first, *rest = verbs[rng.integers(len(verbs))].split()
            out += [(first, DO), *((w, LITTLE) for w in rest)]
        elif word in ("{x}", "{n}", "{t}"):
            out.append({"{x}": (goal.avoid, AVOIDED), "{n}": (goal.thing, THING), "{t}": (goal.temperature, WANTED)}[word])
        else:
            out.append((word, LITTLE))
    return Lesson("goal", tuple(w for w, _ in out), tuple(p for _, p in out), ACT_OF[goal.sense])


class GoalListener:
    LR = (0.10, 0.01)
    UNKNOWN = 0.15       # how often a word is treated as unheard, to practise on what is around it
    _MAY_BE = {
        THING: frozenset({THING}), "quality": frozenset({WANTED, AVOIDED}), "act": frozenset({DO, LITTLE}),
        NEW: frozenset({WANTED, AVOIDED, LITTLE}),
    }

    def __init__(self, listener: Listener, seed: int = 0):
        self.listener = listener
        self.rng = np.random.default_rng(seed + 170_000)
        self.verbs: Set[str] = set()      # words for what is to be done
        self.little: Set[str] = set()     # words that in wishes were only ever little ones
        self.plays = Sorter(PARTS, seed + 5, n_cues=2048, use_cpp=listener.model.backend == "cpp")

    def _sorts(self, words: Sequence[str]) -> List[Optional[str]]:
        return [
            None if w in self.little else "act" if w in self.verbs else self.listener.sort_of(w) for w in words
        ]

    def _cues(self, shape: Sequence[str], i: int) -> List[Tuple[str, ...]]:
        cues = self.listener._word_cues(shape, i, "goal")
        # "not", "never" and the like may come some words earlier
        return cues + [("earlier", w) for w in shape[max(0, i - 4):i]]

    def learn(self, goals: Sequence[Goal], n_lessons: int = 3000) -> None:
        """Hear wishes, and see from what the grown-up then does what each word was about."""
        ear, rng = self.listener, self.rng
        lessons = []
        for _ in range(n_lessons):
            goal = goals[rng.integers(len(goals))]
            ways = ways_to_say(goal)
            wordings = LESSONS[ways[rng.integers(len(ways))]]
            lessons.append(say(goal, wordings[rng.integers(len(wordings))], rng))
        heard = [(w, p) for x in lessons for w, p in zip(x.words, x.parts)]
        self.little = {w for w, p in heard if p == LITTLE} - {w for w, p in heard if p != LITTLE}
        self.verbs = {w for w, p in heard if p == DO}
        for word, act in {w: x.act for x in lessons for w, p in zip(x.words, x.parts) if p == DO}.items():
            if ear.meaning(word) != act:
                ear.told(word, act)
        for lesson, lr in zip(lessons, np.geomspace(*self.LR, len(lessons))):
            lesson = ear._interrupted(lesson)
            sorts = [NEW if s is None and w.isalnum() and rng.random() < self.UNKNOWN else s
                     for w, s in zip(lesson.words, self._sorts(lesson.words))]
            shape = ear._shape(lesson.words, sorts)
            may = [self._MAY_BE.get(s, frozenset({LITTLE})) for s in sorts]
            open_ = [i for i, p in enumerate(lesson.parts) if len(may[i]) > 1 and p in may[i]]
            self.plays.practise([self._cues(shape, i) for i in open_], [lesson.parts[i] for i in open_], lr,
                                [may[i] for i in open_])

    def understand(self, sentence: str) -> Optional[Goal]:
        """The goal that the sentence asks for, or None if it seems to ask for nothing that can be sensed."""
        ear = self.listener
        words = tokenize_text(sentence)
        sorts = self._sorts(words)
        shape = ear._shape(words, sorts)
        may = [self._MAY_BE.get(s, frozenset({LITTLE})) for s in sorts]
        parts = [p for p, _ in self.plays.sort([self._cues(shape, i) for i in range(len(words))], may)]
        said = {part: [w for w, p in zip(words, parts) if p == part] for part in PARTS}

        def qualities(part: str) -> List[str]:
            found = [ear.meaning(w) for w in said[part]]
            return [q for q in dict.fromkeys(found) if q in _HEAD_OF]
        wanted, avoided = qualities(WANTED), qualities(AVOIDED)
        if not wanted and not said[THING]:      # a wish must be for something
            wanted, avoided = avoided, []
        warmth = [q for q in wanted if q in WARMTH_WORDS]
        goal = Goal(
            "", tuple(q for q in wanted if q not in WARMTH_WORDS), warmth[0] if warmth else None,
            avoid=avoided[0] if avoided else None, thing=said[THING][0] if said[THING] else None,
        )
        doing = said[DO] or [w for w, s in zip(words, sorts) if s == "act"]
        acts = [_SENSE_OF_ACT[a] for w in doing if (a := ear.meaning(w)) in _SENSE_OF_ACT]
        sense = acts[0] if acts else spoken_sense(goal)
        if sense is None or not (goal.qualities or goal.temperature or goal.thing):
            return None
        return Goal(sense, goal.qualities, goal.temperature, goal.avoid, goal.thing)


def spot_words(ear: GoalListener, sentence: str) -> Optional[Goal]:
    """For comparison: take every quality, thing and act word that occurs, whatever the sentence says about it."""
    words = tokenize_text(sentence)
    sorts = ear._sorts(words)
    meaning = ear.listener.meaning
    found = [meaning(w) for w, s in zip(words, sorts) if s == "quality"]
    warmth = [q for q in found if q in WARMTH_WORDS]
    things = [w for w, s in zip(words, sorts) if s == THING]
    goal = Goal("", tuple(dict.fromkeys(q for q in found if q not in WARMTH_WORDS)), warmth[0] if warmth else None,
                thing=things[0] if things else None)
    acts = [_SENSE_OF_ACT[a] for w, s in zip(words, sorts) if s == "act" and (a := meaning(w)) in _SENSE_OF_ACT]
    sense = acts[0] if acts else spoken_sense(goal)
    return Goal(sense, goal.qualities, goal.temperature, None, goal.thing) if sense else None
