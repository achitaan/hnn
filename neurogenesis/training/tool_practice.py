"""Growing up with tools: playing with them, hearing comparing words, and answering questions."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.tool_use import NotUnderstood, ToolUser
from neurogenesis.shared.words import Meanings
from neurogenesis.world.sensory_world import ALL_CONCEPTS, CORE_CONCEPTS
from neurogenesis.world.workbench import TOOLS, WORDS, Thing, Workbench

CLEAR, NOISES = 0.035, (0.035, 0.12, 0.20)   # as in the noisy-senses benchmark
EFFORT = 0.1                                 # what fetching a tool costs, where being right is worth 1


def two_takes(world: Workbench, thing: Thing, rng: np.random.Generator, noise: float) -> List[Dict[str, np.ndarray]]:
    return [world.sense(thing, rng, noise) for _ in range(2)]


def bench_with(
    world: Workbench, tools: Iterable[str], things: Sequence[Thing], rng: np.random.Generator
) -> Mapping[str, Callable[[int], float]]:
    return {tool: (lambda i, tool=tool: world.use(tool, things[i], rng)) for tool in tools}


def play_with(
    user: ToolUser, world: Workbench, tools: Iterable[str], rng: np.random.Generator, times: int = 40
) -> None:
    for tool in tools:
        for _ in range(times):
            kind = str(rng.choice(CORE_CONCEPTS))
            a, b = world.thing(rng, kind), world.thing(rng, kind)
            dial = world.use(tool, a, rng), world.use(tool, b, rng)
            user.play(tool, two_takes(world, a, rng, CLEAR), two_takes(world, b, rng, CLEAR), dial)


def hear_words(
    user: ToolUser, world: Workbench, words: Sequence[str], rng: np.random.Generator, times: int = 25
) -> None:
    for _ in range(times):
        for word in rng.permutation(list(words)):
            pair = world.pair(rng, word)
            meant = world.right_answer(word, *pair)
            user.hear(f"this one is {word} .", two_takes(world, pair[meant], rng, CLEAR),
                      two_takes(world, pair[1 - meant], rng, CLEAR))


def ask(
    user: ToolUser, world: Workbench, word: str, tools: Iterable[str], rng: np.random.Generator,
    learning: bool = False, **how: Any,
) -> Tuple[Any, bool]:
    """One question about two new things. Returns the choice and whether the answer was right.

    A question that is not understood gets no answer: the choice is None, and that is not right.
    """
    pair = world.pair(rng, word)
    noise = float(rng.choice(NOISES))
    senses = [two_takes(world, thing, rng, noise) for thing in pair]
    try:
        choice = user.answer(f"which one is {word} ?", *senses, bench_with(world, tools, pair, rng), **how)
    except NotUnderstood:
        return None, False
    right = choice.answer == world.right_answer(word, *pair)
    if learning:
        user.learn(choice, float(right) - EFFORT * (choice.tool is not None))
    return choice, right


MORE = {   # said with "more" while growing up; what other words mean in that place it has to find out by itself
    "sweet": ("taste", 0, 1), "salty": ("taste", 2, 1), "sour": ("taste", 1, 1), "spicy": ("taste", 5, 1),
    "rough": ("touch", 2, 1), "smooth": ("touch", 2, -1),
}


def two_that_differ(
    world: Workbench, rng: np.random.Generator, sense: str, index: int, direction: int, kinds: Sequence[str] = ALL_CONCEPTS,
) -> Tuple[Thing, Thing]:
    """Two things, half the time of the same kind; the first has more of the quality."""
    while True:
        a = world.thing(rng, str(rng.choice(kinds)))
        b = world.thing(rng, a.kind if rng.random() < 0.5 else str(rng.choice(kinds)))
        apart = direction * (a.really(sense, index) - b.really(sense, index))
        if abs(apart) >= 0.02:
            return (a, b) if apart > 0 else (b, a)


def hear_more(user: ToolUser, world: Workbench, rng: np.random.Generator, times: int = 12) -> None:
    """Hear "more" together with words for qualities, and so find out that it is then not about number."""
    for _ in range(times):
        for word in rng.permutation(list(MORE)):
            this, other = two_that_differ(world, rng, *MORE[word])
            user.hear(f"this one is more {word} .", two_takes(world, this, rng, CLEAR), two_takes(world, other, rng, CLEAR))


def practise(user: ToolUser, world: Workbench, rng: np.random.Generator, questions: int = 1500) -> None:
    """Answer questions and hear whether that was right, trying out less and less."""
    for i in range(questions):
        word = str(rng.choice(list(WORDS)))
        ask(user, world, word, TOOLS, rng, learning=True, curiosity=max(0.05, 0.5 * (1 - i / questions)))


def raise_tool_user(brain: NeuroGenesisBrain, world: Workbench, seed: int, questions: int = 1500, meanings: Optional[Meanings] = None) -> ToolUser:
    rng = np.random.default_rng(seed + 91_000)
    user = ToolUser(brain, seed, meanings)
    play_with(user, world, TOOLS, rng)
    hear_words(user, world, list(WORDS), rng)
    practise(user, world, rng, questions)
    return user
