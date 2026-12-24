"""
`GroundedBrain`: grows up in the `EverydayWorld`, understands sentences about it and acts on them.

Growing up: first things are pointed at and named, then described, then films are watched while
somebody says what happens. The brain finds out by itself which words go with which sense
(`meaning.py`). By watching it also learns which words of a sentence belong to the thing that is
pointed at and which to the other one: it compares each word with both things, and a `Sorter`
learns to tell from the order of the words what the eyes have told.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.grounding.judging import Choice, WordCells
from neurogenesis.grounding.meaning import Lexicon
from neurogenesis.grounding.senses import MOVE, SENSES, THING, WHERE, Cells, ThingSenses, move, where
from neurogenesis.grounding.sentences import SELF, Lesson, Teacher
from neurogenesis.world.everyday_world import ACTING, PLACES, EverydayWorld, Scene, Thing

FIRST, SECOND = ROLES = ("first", "second")


class GroundedBrain:
    LOOKS = 1000                # looked at before any lesson, to adjust the senses
    NAMES, POINTED, WATCHED = 3000, 5000, 12000
    PRACTICE = 0.35             # last share of the lessons in which it also checks what words answer to
    OTHERS = 3                  # things or films before this one that it compares with
    SURE = 0.35                 # how much better a word must fit one of two things to teach word order

    def __init__(self, world: EverydayWorld, seed: int = 0):
        self.world, self.seed = world, seed
        self.sense_thing = ThingSenses()
        self.cells = {s: Cells(stepped=s != THING) for s in SENSES}
        self.sorter = Sorter(ROLES, seed + 1)
        self.usual_size: Dict[int, Tuple[int, float]] = {}
        self._before: Dict[str, List[np.ndarray]] = {s: [] for s in SENSES}

    # -- Sensing ----------------------------------------------------------------

    def sense(self, thing: Thing) -> np.ndarray:
        """Which cells fire for a thing. How odd its size is, is only felt once its kind is recognised."""
        felt = self.world.senses(thing)
        plain = self.sense_thing(felt)
        blank = np.concatenate([plain, self.sense_thing.odd_size(0.0, None)])
        fired = self.cells[THING].fire(blank)
        if self.usual_size:
            known = np.fromiter(self.usual_size, int)
            on, off = self._name_synapses(known)
            n = len(plain)
            shown = fired.reshape(-1, len(blank))[:, :n].ravel()
            best = known[int(np.argmax(on @ shown + off))]
            odd = self.sense_thing.odd_size(float(felt["size"]), self.usual_size[best][1])
            fired = self.cells[THING].fire(np.concatenate([plain, odd]))
        return fired

    def _name_synapses(self, known: np.ndarray):
        meanings = self.lexicon.senses[THING]
        stamp = (len(known), int(meanings.all) // 250)
        if getattr(self, "_names", (None,))[0] != stamp:
            on, off = meanings.synapses(known)
            levels = len(Cells.LEVELS)
            n = self.cells[THING].thresholds.shape[1] - len(self.sense_thing.odd_size(0.0, None))
            on, off = (x.reshape(len(known), levels, -1)[:, :, :n].reshape(len(known), -1) for x in (on, off))
            self._names = (stamp, on - off, off.sum(axis=1))
        return self._names[1:]

    def watch(self, scene: Scene, turned: bool = False) -> Dict[str, np.ndarray]:
        """Which cells fire for a film, thinking first of its first thing, or of the other one if `turned`."""
        film, radii = (scene.film[::-1], scene.radii[::-1]) if turned else (scene.film, scene.radii)
        return {WHERE: self.cells[WHERE].fire(where(film, radii)), MOVE: self.cells[MOVE].fire(move(film, radii))}

    # -- Growing up ----------------------------------------------------------------

    def grow_up(self, share: float = 1.0) -> "GroundedBrain":
        teacher = Teacher(self.world)
        self._open_eyes(teacher)
        names, pointed, watched = (int(share * n) for n in (self.NAMES, self.POINTED, self.WATCHED))
        for i in range(names):
            self.attend(teacher.name())
        for i in range(pointed):
            self.attend(teacher.point(), check=i >= (1 - self.PRACTICE) * pointed)
        films = [teacher.watch() for _ in range(watched)]
        start = int((1 - self.PRACTICE) * watched)
        for i, lesson in enumerate(films):
            self.attend(lesson, check=i >= start)
        self.learn_order(films[start:])
        self.try_out()
        return self

    def _open_eyes(self, teacher: Teacher) -> None:
        world = self.world
        things = []
        for _ in range(self.LOOKS):
            felt = world.senses(world.thing())
            odd = self.sense_thing.odd_size(float(world.rng.normal(0, 0.8)), 0.0)
            things.append(np.concatenate([self.sense_thing(felt), odd]))
        self.cells[THING].adjust(np.array(things))
        films = [teacher.watch().scene for _ in range(self.LOOKS)]
        self.cells[WHERE].adjust(np.array([where(s.film, s.radii) for s in films]))
        self.cells[MOVE].adjust(np.array([move(s.film, s.radii) for s in films]))
        self.lexicon = Lexicon(self.cells)
        self.word_cells = {s: WordCells(self.cells[s].n, self.seed + 2) for s in SENSES}
        self.choice = Choice(self.seed + 3)

    def attend(self, lesson: Lesson, check: bool = False) -> None:
        """Hear a sentence while looking at what it is about."""
        ids = self.lexicon.hear(lesson.words)
        sensed = {THING: self.sense(lesson.thing)} if lesson.thing else self.watch(lesson.scene)
        for sense, fired in sensed.items():
            meanings = self.lexicon.senses[sense]
            if check and self._before[sense]:
                meanings.compare(ids, fired, np.array(self._before[sense]))
            meanings.learn(ids, fired)
            self._before[sense] = [fired, *self._before[sense]][: self.OTHERS]
        if lesson.name:
            word = self.lexicon.ids[lesson.words[-1]]
            n, mean = self.usual_size.get(word, (0, 0.0))
            size = float(self.world.senses(lesson.thing)["size"])
            self.usual_size[word] = n + 1, mean + (size - mean) / (n + 1)

    # -- Word order ------------------------------------------------------------------

    def _kinds(self, words: Sequence[str]) -> List[Optional[str]]:
        known = {}
        return [known.setdefault(w, self.lexicon.kind(w)) for w in words]

    def cues(self, words: Sequence[str], kinds: Sequence[Optional[str]], i: int) -> list:
        """What the place of a word in its sentence offers: which words that are not about things come before and after it."""
        def outline(part):
            out = []
            for w, k in part:
                if k != THING:
                    out += [m for m in (k, w) if m is not None and m not in out]
            return out
        marks = list(zip(words, kinds))
        before, after = outline(marks[:i]), outline(marks[i + 1:])
        joints = [m for m in before if m in (WHERE, MOVE)], [m for m in after if m in (WHERE, MOVE)]
        return [
            *(("before", m) for m in dict.fromkeys(before)), *(("after", m) for m in dict.fromkeys(after)),
            ("joints", tuple(joints[0]), tuple(joints[1])), ("last before", before[-1] if before else ""),
            *(("before", m, "after", n) for m in dict.fromkeys(before) for n in dict.fromkeys(after)),
            *(("before", m, "and", n) for j, m in enumerate(dict.fromkeys(before)) for n in list(dict.fromkeys(before))[j + 1:]),
        ]

    def learn_order(self, lessons: Sequence[Lesson], rounds: int = 3) -> None:
        items, right = [], []
        meanings = self.lexicon.senses[THING]
        for lesson in lessons:
            kinds = self._kinds(lesson.words)
            things = [i for i, k in enumerate(kinds) if k == THING]
            if not things:
                continue
            ids = np.array([self.lexicon.ids[lesson.words[i]] for i in things])
            seen = np.array([self.sense(lesson.scene.a), self.sense(lesson.scene.b)])
            fit = np.clip(meanings.answer(ids, seen), -0.5, 1.0)
            for i, (a, b) in zip(things, fit):
                if abs(a - b) > self.SURE:
                    items.append(self.cues(lesson.words, kinds, i))
                    right.append(FIRST if a > b else SECOND)
        self.order_lessons = len(items)
        for k in range(rounds):
            for start in range(0, len(items), 100):
                self.sorter.practise(items[start:start + 100], right[start:start + 100], lr=0.03 / (1 + k))

    def roles(self, words: Sequence[str]) -> List[Optional[str]]:
        """For each word: the sense it is about, and for words about things which of the two is meant."""
        kinds = self._kinds(words)
        things = [i for i, k in enumerate(kinds) if k == THING]
        out: List[Optional[str]] = list(kinds)
        for i, (role, _) in zip(things, self.sorter.sort([self.cues(words, kinds, i) for i in things])):
            out[i] = role or FIRST
        return out

    # -- Understanding -----------------------------------------------------------------

    def _views(self, choices: Sequence) -> Tuple[List[int], List[Dict[str, np.ndarray]]]:
        """Each choice in every way it can be thought of: a film with either of its things in mind first."""
        owner, views = [], []
        for k, choice in enumerate(choices):
            if isinstance(choice, Thing):
                seen = self.sense(choice)
                owner.append(k)
                views.append({FIRST: seen, SECOND: seen})
                continue
            a, b = self.sense(choice.a), self.sense(choice.b)
            for turned in (False, True):
                owner.append(k)
                views.append({FIRST: b if turned else a, SECOND: a if turned else b, **self.watch(choice, turned)})
        return owner, views

    def _heard(self, words: Sequence[str], roles: Sequence[Optional[str]], wanted: Sequence[str]) -> List[Tuple[str, str, np.ndarray]]:
        """What matters of a sentence: for each of the `wanted` roles its sense and the neurons of its words."""
        out = []
        for role in wanted:
            ids = [self.lexicon.ids[w] for w, r in zip(words, roles) if r == role]
            if ids:
                out.append((role, THING if role in ROLES else role, np.array(ids[: WordCells.WORDS])))
        return out

    def _choose(self, words, roles, views: Sequence[Dict[str, np.ndarray]], order: bool = True) -> int:
        votes = []
        for role, sense, ids in self._heard(words, roles, [r for r in (*ROLES, WHERE, MOVE) if r in views[0]]):
            meanings, cells = self.lexicon.senses[sense], self.word_cells[sense]
            cells.listen(meanings, ids)
            answers = np.array([cells.answer(v[role]) for v in views])
            if not order and role in ROLES:
                answers |= np.array([cells.answer(v[SECOND if role == FIRST else FIRST]) for v in views])
            votes += [answers[:, i] for i in range(len(ids))]
        return self.choice.choose(votes, len(views))

    def choose(self, words: Sequence[str], choices: Sequence, order: bool = True) -> int:
        """Which of the things or films a sentence speaks of. Without `order`, a word may be about either thing, for comparison."""
        owner, views = self._views(choices)
        return owner[self._choose(words, self.roles(words), views, order)]

    def name(self, thing: Thing) -> str:
        """What it calls a thing. All names are compared at once, computed directly."""
        known = np.fromiter(self.usual_size, int)
        fit = self.lexicon.senses[THING].evidence(known, self.sense(thing))[:, 0]
        return list(self.lexicon.ids)[known[int(np.argmax(fit))]]

    # -- Doing -----------------------------------------------------------------------------

    def try_out(self, times: int = 15) -> None:
        """Do everything it can do to things at hand, and remember what each of these looks like."""
        world = self.world
        self.imagined: List[Dict[str, np.ndarray]] = []
        for _, do in self.abilities:
            films = [self.watch(do(world, world.thing(SELF, altered=0), world.thing(), world.thing())) for _ in range(times)]
            self.imagined.append({sense: np.mean([f[sense] for f in films], axis=0) > 0.5 for sense in (WHERE, MOVE)})

    def obey(self, words: Sequence[str], around: Sequence[Thing]) -> Tuple[int, Optional[int], Optional[int]]:
        """
        What to do (an index into `abilities`), and which of the things around it to do it with:
        the one that is moved, if any, and the one that it is done to.
        """
        roles = self.roles(words)
        ability = self._choose(words, [r if r in (WHERE, MOVE) else None for r in roles], self.imagined)
        seen = [self.sense(t) for t in around]
        found = [
            self._choose(words, [r if r == role else None for r in roles], [{role: s} for s in seen]) if role in roles else None
            for role in ROLES
        ]
        return ability, found[0], found[1]


def _abilities() -> List[Tuple[str, Callable[..., Scene]]]:
    """What the brain can do. The labels are for scoring; the brain only knows them by number."""
    out: List[Tuple[str, Callable[..., Scene]]] = []
    for verb in ACTING:
        if verb not in ("chase", "follow", "catch"):      # these take somebody else
            out.append((verb, lambda world, me, one, two, v=verb: world.scene(me, two, verb=v)))
    for place in PLACES:
        out.append((place, lambda world, me, one, two, p=place: world.scene(one, two, place=p)))
    return out


GroundedBrain.abilities = _abilities()
