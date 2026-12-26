"""
Understanding what someone wants done: "i want to drink something cold , but not sweet ."

`GoalListener` builds on the `Listener` of a conversation, which knows what words mean. Another
`Sorter` learns from lessons which part each word plays in a wish: a quality that is wanted, one
that is not, a thing, what is to be done, or nothing much. Where a sentence mentions qualities in
several places ("rather something cold than something sweet"), the words close by often do not tell which
one is unwanted. It then goes by all the words of the clause that each stands in, by which comes first,
and by whether the sentence as a whole sounds as if anything is, and takes the most suspicious one. How the parts make
up a `Goal` is written by hand, as are the list of parts, where a clause ends, and that at most one place
is unwanted.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.conversation import NEW, Listener
from neurogenesis.conversation.lessons import LITTLE, THING, Lesson
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.spiking_transformer import _HEAD_OF
from neurogenesis.transformer.word_learning import NOT
from neurogenesis.world.home_world import WARMTH_WORDS, Goal

WANTED, AVOIDED, DO = "wanted", "avoided", "do"
PARTS = (WANTED, AVOIDED, THING, DO, LITTLE)
ACT_OF: Dict[str, str] = {"taste": "taste_bite", "touch": "touch_feel", "listen": "listen_hear"}
_SENSE_OF_ACT = {act: sense for sense, act in ACT_OF.items()}
_SENSE_OF_HEAD = {"taste": "taste", "tactile": "touch", "acoustic": "listen"}

_JOINS = frozenset({"and", ","})            # between qualities that belong together: "cold and wet"
_CLAUSE_ENDS = frozenset(",.;?!")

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
        # The unwanted named first
        "i do not want anything {x} , i want to {v} something {q} .", "nothing {x} please , {v} something {q} .",
        "no more {x} ones , let me {v} a {q} one .", "without anything {x} in it , {v} something {q} .",
        "instead of a {x} thing , {v} a {q} thing .", "leave the {x} one and {v} the {q} one .",
        "i am tired of {x} things , find me a {q} one to {v} .", "if it is {x} i will not {v} it , it has to be {q} .",
        "she can not stand {x} things , so {v} something {q} with her .", "forget the {x} ones , you should {v} something {q} .",
        "{x} is bad , {q} is good , now {v} it .", "you gave me something {x} , but i wanted to {v} something {q} .",
        "never mind {x} things , let us {v} {q} ones .", "avoid {x} things and {v} {q} ones .", "i dislike {x} things , i {v} {q} things .",
        # ... or last
        "{v} something {q} without anything {x} .", "{v} a {q} thing instead of a {x} thing .", "{v} the {q} one , not the {x} one .",
        "i want to {v} everything {q} except what is {x} .", "i would rather {v} something {q} than something {x} .",
        "{v} a {q} one , but no {x} one .", "you can {v} something {q} , only it should not feel {x} .",
        "{v} something {q} , i do not like {x} things .", "{v} something {q} , because {x} things make me sick .",
        "find something {q} to {v} and leave the {x} ones there .", "it is a {q} one i want to {v} , not a {x} one .",
        "{v} something {q} , if it is {x} i do not want it .", "bring me something {q} to {v} , not something {x} .",
        "{v} a {q} thing , and keep the {x} things away from me .", "{v} something {q} . no {x} things , please .",
        "is there something {q} to {v} that has nothing {x} about it ?", "{v} something {q} but avoid the {x} ones .",
        "{v} something that is {q} and that nobody would call {x} .", "let me {v} something {q} , {x} is the last thing i want .",
        "{v} something {q} , anything but {x} .", "anything can be {x} , but not what i {v} , that must be {q} .",
        "{v} something {q} and stay away from {x} things .", "i asked to {v} something {q} , and you give me something {x} .",
        "nobody wants a {x} one , {v} a {q} one .", "{v} something {q} that does not feel {x} at all .",
        "shall we {v} something {q} , and nothing {x} this time ?", "{x} ones are not for me , i {v} {q} ones .",
        "i had enough {x} things , now {v} something {q} .", "{v} a {q} one . if you only find {x} ones , do not bring any .",
        "take away the {x} things , i want to {v} a {q} one .", "the {x} one is no good , {v} the {q} one .",
        "{v} something {q} , but watch out that it is not {x} .", "there are {x} things and {q} things , i only {v} the {q} ones .",
    ),
    # Two things wanted, apart from each other, so that not every second quality is an unwanted one
    "apart": (
        "{v} something {q} that is {r} too .", "find a {q} thing , also {r} , and {v} it .", "it should be {q} and it should be {r} when you {v} it .",
        "i want to {v} something {q} , and i want it {r} .", "{v} a {q} one , the {r} one .", "i like {q} things , and {v} them when they are {r} .",
        "can you {v} something {q} that is really {r} ?", "something {q} , yes , and it must be {r} , that is what i want to {v} .",
        "if it is {q} and if it is {r} , {v} it .", "{v} a {r} thing , one that feels {q} .", "please {v} something {q} , and of course {r} .",
        "let it be {q} , let it be {r} , and let me {v} it .", "out of all {q} things i want to {v} a {r} one .", "{v} something {q} with something {r} about it .",
        "{v} something {q} and at the same time {r} .", "i need something {q} to {v} , and please let it be {r} .",
        "she wants to {v} something {q} , he wants it {r} , so find one for both .", "{v} a {q} thing if you can , best of all a {r} one .",
        "something {q} is good , something {r} is good , {v} one that is both .", "the {q} ones are nice to {v} when they feel {r} .",
        "you know i like {q} things , so {v} one that is {r} for me .", "{v} something {q} , it has to be a {r} one .",
        "i am looking for a {q} thing that seems {r} , to {v} it .", "is it {q} ? is it {r} ? then {v} it .",
        "{v} one of the {q} things , the one that is {r} .", "would you {v} a {q} thing for me , i mean a {r} one ?",
        "only something {q} will do , and only if it is {r} , when i {v} it .", "it is {q} things that i {v} , as {r} as they can be .",
    ),
    # Little words that often go with something unwanted, where nothing is
    "harmless": (
        "should we not {v} something {q} ?", "i never {v} something {q} , let us do it now .", "nothing is better than to {v} something {q} .",
        "can we not {v} something {q} ?", "i can not find something {q} to {v} .", "no , i want to {v} something {q} .",
        "do not stop , {v} something {q} .", "you did not {v} something {q} yet .", "i do not have a {q} thing to {v} .",
        "is it not nice to {v} something {q} ?", "without you i can not {v} something {q} .", "i do not know about you , but i want to {v} something {q} .",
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
    several = len(goal.qualities) + (goal.temperature is not None) > 1
    return ["qualities", "harmless"] + (["apart"] if several else []) + (["unspoken"] if spoken_sense(goal) == goal.sense else [])


def say(goal: Goal, template: str, rng: np.random.Generator) -> Lesson:
    """Put a goal into words, with the part that each word plays."""
    qualities = [*goal.qualities, *([goal.temperature] if goal.temperature and not goal.thing else [])]
    rng.shuffle(qualities)
    apart = qualities.pop() if "{r}" in template.split() else None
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
        elif word in ("{x}", "{n}", "{t}", "{r}"):
            out.append({"{x}": (goal.avoid, AVOIDED), "{r}": (apart, WANTED), "{n}": (goal.thing, THING), "{t}": (goal.temperature, WANTED)}[word])
        else:
            out.append((word, LITTLE))
    return Lesson("goal", tuple(w for w, _ in out), tuple(p for _, p in out), ACT_OF[goal.sense])


class GoalListener:
    LR = (0.10, 0.01)
    UNKNOWN = 0.15       # how often a word is treated as unheard, to practise on what is around it
    IN_PLACES = 3000     # more lessons about qualities in several places ...
    WITH_UNWANTED = 0.5  # ... and the share of them in which one is unwanted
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

    @staticmethod
    def _places(shape: Sequence[str], sorts: Sequence[Optional[str]]) -> List[List[int]]:
        """Where qualities are mentioned; "cold and wet" is one place."""
        out: List[List[int]] = []
        for i, s in enumerate(sorts):
            if s == "quality":
                if out and all(w in _JOINS for w in shape[out[-1][-1] + 1:i]):
                    out[-1].append(i)
                else:
                    out.append([i])
        return out

    @staticmethod
    def _place_cues(shape: Sequence[str], places: Sequence[Sequence[int]], k: int) -> List[Tuple[str, ...]]:
        """What there is to go by for the qualities in the `k`th of several places: its clause, as far as the next place."""
        a, b = places[k][0], places[k][-1]
        start, end = a, b + 1
        while start > (places[k - 1][-1] + 1 if k else 0) and shape[start - 1] not in _CLAUSE_ENDS:
            start -= 1
        while end < (places[k + 1][0] if k + 1 < len(places) else len(shape)) and shape[end] not in _CLAUSE_ENDS:
            end += 1
        before, after, others = shape[start:a], shape[b + 1:end], [*shape[:start], *shape[end:]]
        nth = "first" if k == 0 else "last" if k == len(places) - 1 else "between"
        acts = tuple(str("<act>" in words) for words in (before, after, others))
        framed = ["<start>", "<start>", *shape, "<end>", "<end>"]
        (b2, b1), (a1, a2) = framed[a:a + 2], framed[b + 3:b + 5]
        return [
            ("place",), ("place_nth", nth), ("place_acts", *acts), ("place_nth_acts", nth, *acts),
            ("place_before", b1), ("place_before2", b2, b1), ("place_after", a1), ("place_after2", a1, a2), ("place_around", b1, a1),
            *(("place_clause_before", w) for w in dict.fromkeys(before)), *(("place_clause_after", w) for w in dict.fromkeys(after)),
            *(("place_two", x, y) for words in (before, after) for x, y in zip(words, words[1:])),
        ]

    @staticmethod
    def _whole_cues(shape: Sequence[str]) -> List[Tuple[str, ...]]:
        """What there is to go by for whether anything in the sentence is unwanted."""
        framed = ["<start>", *shape, "<end>"]
        return [("whole",), *(("whole_has", w) for w in dict.fromkeys(shape)), *(("whole_two", x, y) for x, y in zip(framed, framed[1:]))]

    def _learn_places(self, goals: Sequence[Goal]) -> None:
        ear, rng = self.listener, self.rng
        fitting = {way: [g for g in goals if way in ways_to_say(g)] for way in ("avoid", "apart")}
        if not all(fitting.values()):
            return
        for lr in np.geomspace(*self.LR, self.IN_PLACES):
            way = "avoid" if rng.random() < self.WITH_UNWANTED else "apart"
            goal, wordings = fitting[way][rng.integers(len(fitting[way]))], LESSONS[way]
            lesson = ear._interrupted(say(goal, wordings[rng.integers(len(wordings))], rng))
            sorts = [None if s == NEW else s for s in self._sorts(lesson.words)]
            places = self._places(lesson.words, sorts)
            if len(places) < 2:
                continue
            shape = self._shape(lesson.words, [
                NEW if s is None and w.isalnum() and rng.random() < self.UNKNOWN else s for w, s in zip(lesson.words, sorts)], learning=True)
            items = [*(self._place_cues(shape, places, k) for k in range(len(places))), self._whole_cues(shape)]
            right = [*(lesson.parts[p[0]] for p in places), AVOIDED if AVOIDED in lesson.parts else WANTED]
            self.plays.practise(items, right, lr, [self._MAY_BE["quality"]] * len(items))

    def _unwanted(self, shape: Sequence[str], sorts: Sequence[Optional[str]]) -> Dict[int, str]:
        """For qualities in several places, whether each is wanted."""
        places = self._places(shape, sorts)
        if not self._knows_places or not places or len(places) == 1 and len(places[0]) == 1:
            return {}
        unwanted = None
        if len(places) > 1:
            items = [*(self._place_cues(shape, places, k) for k in range(len(places))), self._whole_cues(shape)]
            early = [e for _, e in self.plays.sort(items * 2, [frozenset({part}) for part in (AVOIDED, WANTED) for _ in items])]
            *leads, whole = np.subtract(early[:len(items)], early[len(items):])
            unwanted = int(np.argmax(leads)) if max(leads) + whole > 0 else None
        return {i: AVOIDED if k == unwanted else WANTED for k, place in enumerate(places) for i in place}

    @property
    def _knows_places(self) -> bool:
        """False for a brain saved before there were lessons about it."""
        return ("place",) in self.plays.cues

    def _shape(self, words: Sequence[str], sorts: Sequence[Optional[str]], learning: bool = False) -> List[str]:
        """Any word that has come to mean "not", from pointing or by being told, is heard as the same thing."""
        shape = self.listener._shape(words, sorts)
        if learning or self._knows_places:
            shape = ["<not>" if s == w and w.isalnum() and self.listener.meaning(w) == NOT else s for w, s in zip(words, shape)]
        return shape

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
            shape = self._shape(lesson.words, sorts, learning=True)
            may = [self._MAY_BE.get(s, frozenset({LITTLE})) for s in sorts]
            open_ = [i for i, p in enumerate(lesson.parts) if len(may[i]) > 1 and p in may[i]]
            self.plays.practise([self._cues(shape, i) for i in open_], [lesson.parts[i] for i in open_], lr,
                                [may[i] for i in open_])
        self._learn_places(goals)

    def understand(self, sentence: str, surely: bool = False) -> Optional[Goal]:
        """
        The goal that the sentence asks for, or None if it seems to ask for nothing that can be sensed. If it is `surely`
        a wish, one can also just want to have something: "i would love an apple".
        """
        ear = self.listener
        words = tokenize_text(sentence)
        sorts = self._sorts(words)
        shape = self._shape(words, sorts)
        known = self._unwanted(shape, sorts)
        may = [frozenset({known[i]}) if i in known else self._MAY_BE.get(s, frozenset({LITTLE})) for i, s in enumerate(sorts)]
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
        sense = acts[0] if acts else spoken_sense(goal) or ("touch" if surely else None)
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
