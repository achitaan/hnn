"""
Trying benchmark: does carrying out a plan and learning from what happens make plans work?

The brain has played with 12 of the 24 everyday things (see `reasoning_benchmark`). It is now asked
to make other things hard, sharp, loud ..., where no single event will do. For half of the
others it may try on real ones, 8 events at most, taking a fresh one whenever it likes:

  random      any event, until it feels the quality
  blind       carries out its plan once without feeling in between
  look        feels the thing after each event and plans again, but learns nothing
  correct     the same, and learns from what it did not expect
  real        `look` with the real rules in place of what the brain has learned

One brain goes through all goals in a row, so with `correct` later goals profit from earlier ones.
Then it is asked for plans again without trying: about the things it tried, and about the rest,
which it never touched, among them 6 new objects. Predictions about untouched things are checked
too, to see that what it knew is not lost.

Every brain does this four times over, each time having played with 12 other things.
Seeds follow `fair_benchmark`. Raised brains are kept in --brains-dir and used again.

    python3 -m neurogenesis.transformer.trying_benchmark --brains-dir /tmp/brains
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.consequences import State
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, summarize
from neurogenesis.transformer.reasoning import MAX_PLAN, certainty, play_with_things, profile_of, things_played_with
from neurogenesis.transformer.reasoning_benchmark import (
    QUALITIES, RealWorld, ask, build_questions, has, real_state,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.trying import GIVE_UP, try_until
from neurogenesis.world.events import EVENTS, happen, happen_in_turn
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS

BUDGET = 8
LIVES = 4      # times each brain starts over, playing with other things
WITHIN = (2, 4, 8)
Goal = Tuple[str, str]     # a thing and the quality it should get


class RealThing:
    """A real thing, felt with a little noise."""

    def __init__(self, concept: str, seed: int) -> None:
        self.concept, self.rng = concept, np.random.default_rng(seed)

    def _feel(self) -> State:
        return {k: np.clip(v + self.rng.normal(0.0, 0.03, v.shape), 0.0, 1.0).astype(np.float32) for k, v in self.state.items()}

    def fresh(self) -> State:
        self.state = real_state(self.concept)
        return self._feel()

    def do(self, event: str) -> State:
        self.state = happen(self.state, event)
        return self._feel()


def two_step_goals(concepts: Sequence[str]) -> List[Goal]:
    """Goals that no single event reaches, but two do."""
    return [
        (c, q) for c in concepts for q in QUALITIES
        if has(real_state(c), q) is False
        and all(has(happen(real_state(c), e), q) is False for e in EVENTS)
        and any(has(happen_in_turn(real_state(c), p), q) for p in itertools.product(EVENTS, repeat=2))
    ]


def attempt(model: SpikingCorticalTransformer, way: str, goal: Goal, seed: int) -> Optional[int]:
    """How many events it took to really reach the goal, or None."""
    concept, quality = goal
    thing = RealThing(concept, seed)
    if way in ("look", "correct", "real"):
        res = try_until(model, thing, quality, BUDGET, learn=way == "correct", seed=seed)
        return res.tried if res.reached and has(thing.state, quality) else None
    rng = np.random.default_rng(seed)
    felt = thing.fresh()
    if way == "blind":
        plan = model.consequences.ways_to(felt, lambda s: certainty(profile_of(model, s), quality), MAX_PLAN) or ()
        for event in plan:
            thing.do(event)
        return len(plan) if has(thing.state, quality) else None
    for i in range(BUDGET):
        if i and i % GIVE_UP == 0:
            thing.fresh()
        thing.do(EVENTS[int(rng.integers(len(EVENTS)))])
        if has(thing.state, quality):
            return i + 1
    return None


def examine(model: SpikingCorticalTransformer, seed: int) -> Dict[str, Any]:
    """Several lives of one brain, each playing with other things, taken together."""
    for word in NOVEL_CONCEPTS:
        model.teach_concept_online(word, n_exposures=6)
    lives = [live(model, 100 * seed + i) for i in range(LIVES)]
    return {
        "seed": seed, "goals": sum(x["goals"] for x in lives),
        **{part: {k: float(np.mean([x[part][k] for x in lives if k in x[part]])) for k in lives[0][part]}
           for part in lives[0] if isinstance(lives[0][part], dict)},
    }


def live(model: SpikingCorticalTransformer, seed: int) -> Dict[str, Any]:
    play_with_things(model, seed)
    played = things_played_with(seed)
    others = [c for c in CORE_CONCEPTS if c not in played]
    others = [others[int(i)] for i in np.random.default_rng(seed + 98_000).permutation(len(others))]
    tried, rest = others[:6], others[6:] + list(NOVEL_CONCEPTS)
    goals = two_step_goals(tried)
    goals = [goals[int(i)] for i in np.random.default_rng(seed + 99_000).permutation(len(goals))]
    plans = {g: [q for q in build_questions(c, seed) if q.kind == "how_2"] for g, c in (("tried", tried), ("rest", rest))}
    foresight = [q for q in build_questions(rest, seed, per_kind=80) if q.kind in ("if_1", "if_2")]

    learned = model.consequences
    out: Dict[str, Any] = {"goals": len(goals)}

    def ask_again(name: str) -> None:
        out[f"asked_{name}"] = {
            **{f"plans_{g}": ask(model, qs)["how_2"] for g, qs in plans.items() if qs}, **ask(model, foresight),
        }

    ask_again("before")
    for way in ("random", "blind", "look", "correct", "real"):
        model.consequences = RealWorld(seed) if way == "real" else copy.deepcopy(learned)
        model.consequences.events = dict(learned.events)
        took = [attempt(model, way, g, seed * 1000 + i) for i, g in enumerate(goals)]
        out[f"try_{way}"] = {f"within_{n}": float(np.mean([t is not None and t <= n for t in took])) for n in WITHIN}
        if way == "correct":
            ask_again("after")
            if not model.consequences.net.verify_dales_law():
                raise AssertionError("Dale's law is broken")
    model.consequences = learned
    return out


def run_seed(seed: int, folder: Optional[Path] = None) -> Dict[str, Any]:
    from neurogenesis.transformer.whole_brain_benchmark import raise_brain

    path = folder / f"brain{seed}.npz" if folder else None
    if path is not None and path.exists():
        return examine(SpikingCorticalTransformer.load_checkpoint(path), seed)
    model = raise_brain("together", seed)
    if path is not None:
        model.save_checkpoint(path)
    return examine(model, seed)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains-dir", type=Path)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains_dir), seeds))
    summary = summarize(rows)
    print("goals per brain:", [r["goals"] for r in rows])
    for section, metrics in summary.items():
        print(f"{section:14s}" + "  ".join(f"{m} {100*v['mean']:.1f}±{100*v['std']:.1f}" for m, v in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
