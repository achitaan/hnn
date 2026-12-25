"""
What do the two halves of the `Whole` brain gain from each other?

Each seed is another brain: a grounded half (as in `talk_benchmark`) and a talking half
(`conversation.benchmark.joined_brain`). The same questions about everyday things go to the grounded half by
itself and to the whole:

  - all kinds of question of `talk_benchmark`, about things in view, films and things told
  - who did it and whom it was done to, told in wordings of its own
  - questions with a real word that no lesson had ("which one is scarlet ?"), and with real words that mean none
    of what it can sense, where it should ask
  - told, with nothing in view. Here the talking half begins, and it is compared by itself as well
  - told what somebody did, with rare words as often as common ones ("some mice opened a door ."): whether it says
    that back without a mistake, at once, when it was corrected ("no , ..."), and later. The `family.Talk` in it is
    compared by itself (`--only corrected` measures nothing else)

    python -m neurogenesis.grounding.whole_benchmark [--final] [--out results/whole_final.json]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):     # each process has one core
    os.environ.setdefault(_name, "1")

import numpy as np

from neurogenesis.conversation.benchmark import joined_brain
from neurogenesis.conversation.conversation import Conversation
from neurogenesis.family.english import say_it
from neurogenesis.family.speaker import Speaker
from neurogenesis.family.talk import Talk as Teller
from neurogenesis.family.talk import raise_speaker
from neurogenesis.family.talk_benchmark import happenings, meaning
from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.saving import load, save
from neurogenesis.grounding.first_lessons import CONFIRM, IDENTIFY
from neurogenesis.grounding.talk import Talk
from neurogenesis.grounding.talk_benchmark import KINDS_ASKED, OPPOSITES, Interviewer
from neurogenesis.grounding.talking_lessons import DEV_ASKED, DEV_TALKS, FINAL_ASKED, FINAL_TALKS
from neurogenesis.grounding.whole import Whole
from neurogenesis.language import held_out_words
from neurogenesis.mind.mind import Mind, learn_skills
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.everyday_world import ADJECTIVES, EverydayWorld, Scene
from neurogenesis.world.home_world import HomeWorld

BRAINS = "/tmp/neurogenesis_brains"
DOER, DONE_TO = "told doer", "told done to"

# Written before the two halves were first tried together. Only for reporting: never tune on these, nor copy them into lessons.
FRESH_TOLD: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]] = {
    DOER: (
        (("last night {A} {did} {B} .",), "and who was it , the one that {did} ?"), (("would you believe it , {B} was {done} by {A} .",), "which one was busy {doing} ?"),
        (("my aunt saw {A} {doing} {B} .",), "who {did} here ?"), (("{B} keeps being {done} by {A} .",), "who does all that {doing} ?"),
        (("in the story {A} {does} {B} .",), "which one {does} in the story ?"), (("right now {B} is being {done} by {A} .",), "who is {doing} {B} right now ?"),
        (("it seems that {A} {did} {B} .",), "{B} got {done} , but by whom ?"), (("after lunch {A} will {do} {B} .",), "who will {do} {B} ?"),
    ),
    DONE_TO: (
        (("last night {A} {did} {B} .",), "and who was it , the one that got {done} ?"), (("would you believe it , {B} was {done} by {A} .",), "which one of the two was {done} ?"),
        (("my aunt saw {A} {doing} {B} .",), "who was {done} here ?"), (("{B} keeps being {done} by {A} .",), "who keeps being {done} ?"),
        (("in the story {A} {does} {B} .",), "which one gets {done} in the story ?"), (("right now {B} is being {done} by {A} .",), "who is {A} {doing} right now ?"),
        (("it seems that {A} {did} {B} .",), "what was it that {A} {did} ?"), (("after lunch {A} will {do} {B} .",), "who will be {done} by {A} ?"),
    ),
}
OPPOSITE = {a: b for pair in OPPOSITES for a, b in (pair, pair[::-1])}
WITHOUT_LOOKING = (DOER, DONE_TO, "told place", "new thing")


def real_words(final: bool) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Real words for qualities that things can have here, and some for none of them."""
    groups = held_out_words.FINAL if final else held_out_words.DEV
    return [(w, q) for q, words in groups.items() if q in ADJECTIVES for w in words.split() if w not in ADJECTIVES], [w for w in groups["none"].split() if w not in ADJECTIVES]


def grounded_half(seed: int, folder: Path) -> Talk:
    path = folder / str(seed) / "grounded.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        save(Talk(GroundedBrain(EverydayWorld(seed), seed).grow_up(), seed).learn(), path)
    return load(path)


def talking_half(seed: int, folder: Path) -> Conversation:
    """`joined_brain`, kept in `folder` once it is taught."""
    path = folder / str(seed) / "joined.npz"
    if not path.exists():
        joined_brain(seed, folder).save(path)
    return Conversation.load(path)


def every_skill(seed: int, folder: Path) -> Mind:
    """The talking half when it also foresees, plans, uses tools, fetches things and keeps a diary."""
    path, home = folder / str(seed) / "every_skill.npz", HomeWorld.large(seed).copy(seed + 7)
    if not path.exists():
        mind = Mind.of(joined_brain(seed, folder))
        learn_skills(mind, seed)
        mind.save(path)
    return Mind.load(path, home=home)


def whole_brain(seed: int, folder: Path = Path(BRAINS), skills: bool = False) -> Whole:
    """Raises both halves and the speaker who can be corrected, or takes those kept in `folder`. With `skills` the talking half has every skill."""
    conversation, path = (every_skill if skills else talking_half)(seed, folder), folder / str(seed) / "teller.npz"
    if not path.exists():
        raise_speaker(seed).save(path)
    return Whole(conversation, grounded_half(seed, folder), Teller(conversation, Speaker.load(path)))


def corrected(whole: Whole, seed: int, n: int, keep: List[tuple]) -> Dict[str, Dict[str, float]]:
    """How it says what it is told somebody did, and what a correction changes. Each is told to a brain nobody corrected before."""
    before, out = whole.talk.remember(), {}
    for name, brain in (("teller", whole.teller), ("whole", whole)):
        at_once, after, later = [], [], []
        for h in happenings(seed, n):
            fresh = copy.deepcopy(brain)
            fresh.start_over()
            teller = fresh.teller if name == "whole" else fresh

            def say(text: str) -> str:
                said = fresh.say(text)
                if teller.puzzle is not None:       # it asks what a word means
                    said = fresh.say(meaning(teller.puzzle[0], h))
                return said if name == "whole" else said.text

            told, right = " ".join(say_it(h, "parent")), " ".join(say_it(h, "brain"))
            said = [say(told)]
            at_once.append(said[0].endswith(right))
            if not at_once[-1]:
                said.append(say(f"no , {told}"))
                after.append(said[1].endswith(right))
            later.append(tuple(teller.speaker.say(h)) == say_it(h, "brain"))
            whole.talk.forget_since(before)
            keep.append(("corrected", name, [told], said, later[-1]))
        for kind, hits in (("said back at once", at_once), ("said back once corrected", after), ("said later", later)):
            if hits:
                out.setdefault(kind, {})[name] = 100.0 * float(np.mean(hits))
    return out


def compare(whole: Whole, seed: int, final: bool, n: int, keep: List[tuple], only: Sequence[str] = ()) -> Dict[str, Dict[str, float]]:
    world, talk = EverydayWorld(seed + 60_000), whole.talk
    before = talk.remember()
    hits: Dict[str, Dict[str, List[bool]]] = {}

    def grounded(seen: Any) -> Callable[[str], str]:
        talk.start_over()
        if seen is not None:
            talk.watch(seen) if isinstance(seen, Scene) else talk.look(seen)
        return talk.say

    def both(seen: Any) -> Callable[[str], str]:
        if seen is None:        # what one question teaches the talking half does not leak into the next
            fresh = copy.deepcopy(whole)
            fresh.start_over()
            return fresh.say
        whole.start_over()
        whole.watch(seen) if isinstance(seen, Scene) else whole.look(seen)
        return whole.say

    def talking(seen: Any) -> Callable[[str], str]:
        fresh = copy.deepcopy(whole.conversation)
        return lambda text: fresh.say(text).text

    def ask(kind: str, seen: Any, sentences: Sequence[str], check: Callable[[str], bool], who: Dict[str, Callable]) -> None:
        for name, begin in who.items():
            say = begin(seen)
            said = [say(s) for s in sentences][-1]
            talk.forget_since(before)
            hits.setdefault(kind, {}).setdefault(name, []).append(bool(check(said)))
            keep.append((kind, name, list(sentences), said, hits[kind][name][-1]))

    halves = {"grounded": grounded, "whole": both}
    asks = Interviewer(world, *((FINAL_ASKED, FINAL_TALKS) if final else (DEV_ASKED, DEV_TALKS)))
    told = Interviewer(world, {}, FRESH_TOLD) if final else asks
    jobs: List[Tuple[str, Callable[[], None]]] = [(kind, lambda kind=kind: ask(kind, *asks.ask(kind), halves)) for kind in KINDS_ASKED]
    if final:
        jobs += [(f"{kind} , fresh", lambda kind=kind: ask(f"{kind} , fresh", *told.ask(kind), halves)) for kind in FRESH_TOLD]

    def untold(kind: str, sentences: List[str], check: Callable[[str], bool]) -> None:
        def right(x: str) -> bool:
            # The talking half says "no , the wug is cold ." where the grounded one says "no , the wug is not hot ."
            start, _, q = x[:-2].rpartition(" is ")
            return check(x) or kind == "new thing" and x.startswith("no ,") and q in OPPOSITE and check(f"{start} is not {OPPOSITE[q]} .")
        ask(f"{kind} , nothing in view", None, sentences, right, {**halves, "talking": talking})

    for kind in WITHOUT_LOOKING:
        by = told if kind in FRESH_TOLD else asks
        jobs.append((f"{kind} , nothing in view", lambda kind=kind, by=by: untold(kind, *by.ask(kind)[1:])))
    means, none = real_words(final)

    def real(word: str, q: str) -> None:
        things = asks._things(q, [True, False, False])
        right = things[0].word
        form = asks._pick(asks.wordings[IDENTIFY]).replace("{q}", word)
        ask("real word", [things[i] for i in world.rng.permutation(3)], [form], lambda x: x.endswith(f"it is the {right} ."), halves)

    def is_it(word: str, q: str) -> None:
        has = bool(world.rng.random() < 0.5)
        things = asks._things(q, [has, not has])
        t = things[0]
        answer = f"yes , the {t.word} is {q} ." if has else f"no , the {t.word} is not {q} ."
        form = asks._pick(asks.wordings[CONFIRM]).replace("{A}", f"the {t.word}").replace("{q}", word)
        ask("real word , yes or no", [things[i] for i in world.rng.permutation(2)], [form], lambda x: x.endswith(answer) or x.endswith(answer.replace(f" {q} .", f" {word} .")), halves)

    def strange(word: str) -> None:
        things = [world.thing(asks._who()) for _ in range(3)]
        ask("word for none of it , asks", things, [asks._pick(asks.wordings[IDENTIFY]).replace("{q}", word)], lambda x: "mean" in x and x.endswith("?"), halves)

    jobs += [("real word", lambda: real(*means[int(world.rng.integers(len(means)))])), ("real word , yes or no", lambda: is_it(*means[int(world.rng.integers(len(means)))])), ("word for none of it", lambda: strange(none[int(world.rng.integers(len(none)))]))]
    for kind, job in jobs:
        if not only or any(o in kind for o in only):
            for _ in range(n):
                job()
    return {kind: {name: 100.0 * float(np.mean(x)) for name, x in by.items()} for kind, by in hits.items()}


def evaluate(seed: int, final: bool, n: int, folder: str, only: Sequence[str] = ()) -> Dict[str, Any]:
    start = time.time()
    whole = whole_brain(seed, Path(folder))
    keep: List[tuple] = []
    scores = compare(whole, seed, final, n, keep, only)
    if not only or "corrected" in only:
        scores.update(corrected(whole, seed, n, keep))
    return {"seed": seed, "seconds": round(time.time() - start), "scores": scores, "examples": keep[:: max(1, n // 2)]}


def summary(runs: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    kinds = runs[0]["scores"]
    out = {k: {name: [r["scores"][k][name] for r in runs if k in r["scores"]] for name in by} for k, by in kinds.items()}
    seen = [k for k in KINDS_ASKED if k in kinds]
    if seen:
        out["all kinds of question"] = {name: [float(np.mean([r["scores"][k][name] for k in seen])) for r in runs] for name in ("grounded", "whole")}
    return {k: {name: (round(float(np.mean(x)), 1), round(float(np.std(x)), 1)) for name, x in by.items()} for k, by in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--n", type=int, default=100, help="questions of each kind")
    parser.add_argument("--brains", default=BRAINS)
    parser.add_argument("--only", nargs="*", default=(), help="kinds of question that contain one of these")
    parser.add_argument("--out")
    args = parser.parse_args()
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(min(len(seeds), os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(evaluate, seeds, [args.final] * len(seeds), [args.n] * len(seeds), [args.brains] * len(seeds), [args.only] * len(seeds)))
    table = summary(runs)
    for kind, by in table.items():
        print(f"{kind:34}" + "".join(f"{name:>10} {m:5.1f} ± {s:4.1f}" for name, (m, s) in by.items()))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"seeds": list(seeds), "n": args.n, "summary": table, "runs": runs}, f, indent=1)


if __name__ == "__main__":
    main()
