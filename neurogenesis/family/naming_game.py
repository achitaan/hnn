"""
Naming games: does it help a brain to learn names if it can guess and ask?

A raised brain meets 20 new things that have real English names (how they look, feel, taste and
sound is made up). Three of them lie on the table each time, and the parent names one:

  told      one that the parent picks, more often those that people talk about more
  guesses   one that the brain picks at random and names; the parent says "yes , a cup" or "no , that is a cup"
  asks      the one that looks least familiar to the brain: "what is that ?"

All get the same number of names. Seeds follow `fair_benchmark`.

    python3 -m neurogenesis.family.naming_game
    python3 -m neurogenesis.family.naming_game --final --out results/naming_games_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import SENSES, Explorer
from neurogenesis.conversation.benchmark import raised_brain
from neurogenesis.family.english import Mention, Happening, _weights, say_it
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.big_world import BigWorld

THINGS = (
    "egg", "cookie", "milk", "box", "door", "ball", "book", "cup", "umbrella", "knife",
    "leaf", "shelf", "tooth", "foot", "mouse", "fish", "dog", "cat", "bird", "duck",
)
GAMES = ("told", "guesses", "asks")
AFTER = (10, 20, 40, 80)     # names heard


class Table(BigWorld):
    """`BigWorld` with real names for its things."""

    def __init__(self, seed: int):
        super().__init__(len(THINGS), seed=seed)
        names = dict(zip(self.core_concepts, THINGS))
        self.specs = {names[k]: v for k, v in self.specs.items()}
        self._looks = {names[k]: v for k, v in self._looks.items()}
        self.core_concepts = self.all_concepts = list(THINGS)


def glances(world: Table, thing: str, rng: np.random.Generator) -> List[Dict[str, np.ndarray]]:
    return [{"image": world.sample(thing, rng=rng).image} for _ in range(2)]


def examine(brain: NeuroGenesisBrain, world: Table, seed: int, tries: int = 4) -> Dict[str, float]:
    explorer, rng = Explorer(brain), np.random.default_rng(seed + 96_000)
    said = [(t, explorer.name(glances(world, t, rng))) for t in THINGS for _ in range(tries)]
    return {
        "named right": float(np.mean([a == b for a, b in said])),
        "named wrong": float(np.mean([b is not None and a != b for a, b in said])),
    }


def play(seed: int, game: str, folder: str, after: Sequence[int] = AFTER, talk: Optional[List[str]] = None) -> Dict[str, Any]:
    brain, world = raised_brain(seed, Path(folder)).sensory_brain, Table(seed)
    rng = np.random.default_rng(seed + 98_000)
    explorer, curve, right = Explorer(brain, rng), {}, []
    often = np.array([_weights()[t] for t in THINGS])
    for i in range(1, max(after) + 1):
        table = [str(t) for t in rng.choice(THINGS, 3, replace=False)]
        looks = {t: glances(world, t, rng) for t in table}
        if game == "told":
            p = np.array([often[THINGS.index(t)] for t in table])
            thing = table[int(rng.choice(3, p=p / p.sum()))]
        elif game == "guesses":
            thing = table[int(rng.integers(3))]
        else:
            thing = max(table, key=lambda t: explorer.recognise(looks[t])[1])
        guess = None if game == "told" else explorer.name(looks[thing])
        right.append(guess == thing)
        if talk is not None:
            naming = " ".join(say_it(Happening(Mention("it"), what=Mention(thing, known=False), when="now")))
            talk.append(naming if game == "told" else f"what is that ? {naming}" if guess is None else
                        f"{'an' if guess[0] in 'aeiou' else 'a'} {guess} ? {'yes' if guess == thing else 'no'} , {naming}")
        sense = min(SENSES[1:], key=lambda s: explorer.times_sensed[thing, s])
        if explorer.explore(world.sample(thing, rng=rng), sense).simultaneous_count:
            raise AssertionError("simultaneous spikes in a naming game")
        if i in after:
            curve[str(i)] = examine(brain, world, seed)
    return {"seed": seed, "game": game, "curve": curve, "right guesses while playing": float(np.mean(right))}


def _job(job: Tuple[int, str, str]) -> Dict[str, Any]:
    return play(*job)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(_job, [(s, g, args.brains) for s in seeds for g in GAMES]))
    for m in ("named right", "named wrong"):
        print(m.ljust(24) + "".join(f"{g:>14s}" for g in GAMES))
        for a in map(str, AFTER):
            v = {g: [100 * r["curve"][a][m] for r in rows if r["game"] == g] for g in GAMES}
            print(f"after {a} names".ljust(24) + "".join(f"{np.mean(v[g]):9.1f}±{np.std(v[g]):4.1f}" for g in GAMES))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "per_brain": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
