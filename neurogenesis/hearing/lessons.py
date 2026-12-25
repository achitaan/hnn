"""What is heard while learning which words to expect: the lessons of every skill, each with the things in view."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from neurogenesis.conversation.goals import LESSONS as WISHES, say, ways_to_say
from neurogenesis.conversation.lessons import ADD, DEFINE, build_lessons
from neurogenesis.mind.lessons import CALLS, TALK, WISH, build
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.world.events import EVENTS
from neurogenesis.world.home_world import split_wishes
from neurogenesis.world.living_home import KINDS, LivingHome
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS
from neurogenesis.world.workbench import WORDS as COMPARING

IN_VIEW = 0.9         # how often what is spoken of is there, in sentences about what is there
PRACTICE_HOMES = 60_000      # as in `benchmarks.goal_benchmark`, whose exams are in other homes
Heard = Tuple[Tuple[str, ...], Tuple[str, ...]]      # words, things in view


def errands_heard(seed: int, n: int) -> List[Tuple[str, ...]]:
    """What people in another home want, as on the errands with which the brain practised choosing its help."""
    home, out = LivingHome(PRACTICE_HOMES + seed), []
    for i in range(n):
        home.begin(KINDS[i % len(KINDS)], i)
        out.append(tuple(tokenize_text(home.task.words)))
    return out


def lessons_of_every_skill(seed: int, n: int = 500) -> List[Heard]:
    """12 n sentences of plain talk, 6 n wishes, and n for each other skill and of errands."""
    rng = np.random.default_rng(seed + 230_000)
    things = {*CORE_CONCEPTS}

    def around(words: Tuple[str, ...], about: bool) -> Heard:
        there = [w for w in words if w in things and about and rng.random() < IN_VIEW]
        others = [str(w) for w in rng.permutation(CORE_CONCEPTS) if w not in words]
        return words, (*there, *others[:max(0, int(rng.integers(0 if there else 1, 4)) - len(there))])

    heard = [around(tuple(x.words), x.kind not in (ADD, DEFINE)) for x in build_lessons(12 * n, seed)]
    goals = split_wishes(seed)[0]
    for _ in range(6 * n):
        goal = goals[rng.integers(len(goals))]
        ways = ways_to_say(goal)
        wordings = WISHES[ways[rng.integers(len(ways))]]
        heard.append(around(tuple(say(goal, wordings[rng.integers(len(wordings))], rng).words), False))
    slots = {"n": CORE_CONCEPTS, "q": ATTRIBUTE_WORDS, "e": EVENTS, "c": sorted(COMPARING)}
    for call in (c for c in CALLS if c not in (TALK, WISH)):
        heard += [around(tuple(words), True) for words in build(call, n, slots, rng)]
    return heard + [around(words, False) for words in errands_heard(seed, n)]
