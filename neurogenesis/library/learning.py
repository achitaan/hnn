"""Learning to look things up: what a brain practises before it may use the library by itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from neurogenesis.conversation.events import DOABLE, build_event_lessons
from neurogenesis.conversation.goals import LESSONS as WISHES, say as say_wish, ways_to_say
from neurogenesis.conversation.lessons import build_lessons
from neurogenesis.library import questions
from neurogenesis.library.encyclopedia import Encyclopedia
from neurogenesis.library.looking_up import Elsewhere, LookingUp
from neurogenesis.library.reader import Reader, lessons
from neurogenesis.library.reading import what_is_asked
from neurogenesis.library.remembering import Finding, Findings, Knowing, asked_words, reworded
from neurogenesis.mind.lessons import LESSONS as SKILLS, build
from neurogenesis.mind.recalling import LESSONS as RECALLED
from neurogenesis.world.home_world import split_wishes
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS
from neurogenesis.world.verb_world import PERSONS
from neurogenesis.world.verbs import forms

# About the person who talks to it. No library knows that
PERSONAL = (
    "what is my {k} called ?", "how old is my {k} ?", "where does my {k} live ?", "when is my {p} ?", "where did i put my {o} ?", "what did my {k} say ?", "who is my {k} ?",
    "when are we going to the {p} ?", "do you like my {o} ?", "what time is our {p} ?", "how was my {p} ?", "which {o} is mine ?", "my {k} is called sam .", "the {p} is on monday .",
    "i bought a new {o} .", "we had a {p} at home .", "where is our {o} ?", "is my {k} at home ?", "how are you ?", "what are you doing ?", "are you there ?", "do you remember me ?",
    "i am tired .", "that was a good {p} .", "thank you .", "hello .", "how do you feel ?", "what do you want ?", "when will the {p} be ?", "who came to the {p} ?", "when does {k} come to us ?", "when does the {p} start ?",
)
PERSONAL_WORDS = {"k": ("mother", "father", "sister", "brother", "friend", "teacher", "dog", "cat", "neighbour", "uncle", "aunt", "grandma", "grandpa", "cousin"), "p": ("birthday", "lesson", "dinner", "game", "trip", "meeting"),
                  "o": ("key", "coat", "book", "bike", "phone", "hat")}

FOUND, NOT_FOUND = 700, 1400        # questions it has had before, and ones it has not, for `Knowing`


def own_sentences(seed: int, n: int = 3000) -> List[str]:
    """What is said to it about its own world, from the lessons of every skill."""
    rng = np.random.default_rng(seed + 300_000)
    pick = lambda some: some[int(rng.integers(len(some)))]
    out = [" ".join(x.words) for x in build_lessons(n, seed + 301_000)]
    out += [" ".join(w) for x in build_event_lessons(n // 6, seed + 302_000) for w in (x.told, x.asked)]
    slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": ("heat", "cool", "soak", "drop"), "c": ("hotter", "heavier", "softer", "louder")}
    out += [" ".join(words) for call in SKILLS for words in build(call, n // 12, slots, rng)]
    for ways in RECALLED.values():
        for _ in range(n // 10):
            f = forms(str(pick(sorted(DOABLE))))
            r, q = f"the {pick(CORE_CONCEPTS)}", pick(ATTRIBUTE_WORDS)
            says = f"{r} is {q}" if rng.random() < 0.5 else f"the {pick(PERSONS)} {f['past']} {r}"
            when = pick(("yesterday", "today", "two days ago", "last week"))
            out.append(pick(ways).replace("<when>", when).format(r=r, q=q, **{**f, "s": says}))
    goals = split_wishes(seed)[0]
    for _ in range(n // 4):
        goal = pick(goals)
        out.append(" ".join(say_wish(goal, pick(WISHES[pick(ways_to_say(goal))]), rng).words))
    for _ in range(n // 6):
        out.append(pick(PERSONAL).format(**{k: pick(v) for k, v in PERSONAL_WORDS.items()}))
    return out


def learn_to_tell(ear: Any, seed: int = 0, n: int = 3000) -> Elsewhere:
    """Which questions are about the world at large."""
    asked = [q.question for q in (*questions.general("practice")[:n], *questions.science("practice"))]
    rng = np.random.default_rng(seed + 303_000)
    asked = [reworded(q, rng, drops=0.0) if rng.random() < 0.5 else q for q in asked]
    elsewhere = Elsewhere(ear, seed)
    elsewhere.learn(own_sentences(seed, n), asked)
    return elsewhere


def learn_to_know(seed: int = 0) -> Knowing:
    """When what comes to mind is an answer, and when it only resembles one."""
    rng = np.random.default_rng(seed + 304_000)
    asked = questions.general("practice")
    order = rng.permutation(len(asked))
    had, new = ([asked[int(i)] for i in some] for some in (order[:FOUND], order[FOUND:FOUND + NOT_FOUND]))
    findings = Findings(seed)
    for q in had:
        findings.keep(Finding(asked_words(q.question), what_is_asked(q.question).sort, q.answers[0]))
    practice = []
    for q, knows in [*((q, True) for q in had), *((q, False) for q in new)]:
        text = reworded(q.question, rng)
        found = findings.recall(text)
        if found is not None:
            practice.append((text, found, knows and found.question == asked_words(q.question)))
    knowing = Knowing(seed)
    knowing.learn(practice)
    return knowing


def read_lessons(folders: Sequence[Path], workers: int = 3) -> None:
    """Do the reading for practice before several brains want it at once."""
    for kind, some in (("general", folders[:1]), ("again", folders), ("science", folders)):
        lessons(kind, some, workers)


def learn_to_read(shelves: Sequence[Encyclopedia], seed: int = 0, workers: int = 3) -> Reader:
    """Read for questions whose answers it is told (the first time also what is on the pages is noted down, for all brains)."""
    folders = [s.folder for s in shelves]
    reader = Reader(shelves, seed)
    reader.practise_finding(lessons("general", folders[:1], workers))
    reader.practise_looking_again(lessons("again", folders, workers), [what_is_asked(q.question).sort for q in questions.general("practice")])
    reader.practise_choosing(lessons("science", folders, workers))
    return reader


def learn_to_look_up(talk: Any, ear: Any, shelves: Sequence[Encyclopedia], seed: int = 0, reader: Optional[Reader] = None) -> LookingUp:
    return LookingUp(talk, learn_to_tell(ear, seed), learn_to_know(seed), reader or learn_to_read(shelves, seed), seed=seed)
