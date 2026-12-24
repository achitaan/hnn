"""
Help score: how much better does a brain do its tasks when there are things and people to help it?

A brain moves into the living home (`world.living_home`) with everything at hand, and then does the
same tasks again and again, each time starting as it was when it had moved in:

  all            tools, notebook and person
  none           without any of them; somebody still takes what is brought
  no_tools, no_notebook, no_person      without one of them
  broken_tools   the dials show anything at all
  wrong_person   a quarter of the person's answers are false
  always_tool    as `all`, but it has to take the fitting tool for every comparison, however sure it is
                 (only for players with `insists`): what there would be to gain by choosing better

  help score = tasks done with `all` minus tasks done with `none`

Kinds of task weigh the same, and half of them need no help, so the help score cannot come near 100.
A good brain falls back towards its score without help when help is bad, and not below it. That is what
the last two are for. Within one condition the brain goes on learning from one task to the next.

By default the tasks are done by a brain with every skill (`mind.Mind`) through `home_player.Housekeeper`,
whose walking about is written by hand. Another player can be tested with --player: a function that takes
the seed and the folder of raised brains, and returns something with `home`, `do_task()` -> bool, that has moved in.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.help_benchmark --dir /tmp/brains
    python3 -m neurogenesis.benchmarks.help_benchmark --dir /tmp/brains --final --out results/help_final.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.carry_over_benchmark import raise_mind
from neurogenesis.benchmarks.home_player import Housekeeper
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.shared.scoring import Difference, paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.living_home import HOME_TOOLS, KINDS, KnowsAll, LivingHome, give_anything

CONDITIONS: Dict[str, Dict[str, Any]] = {
    "all": {}, "none": dict(tools=False, person=False, notebook=False),
    "no_tools": dict(tools=False), "no_notebook": dict(notebook=False), "no_person": dict(person=False),
    "broken_tools": dict(broken=HOME_TOOLS), "wrong_person": dict(wrong=0.25), "always_tool": {},
}
TASKS = 25                 # of each kind
# (bad help, what it must not fall below)
FALLS_BACK: Dict[str, Tuple[str, str]] = {"broken tools": ("broken_tools", "no_tools"), "wrong person": ("wrong_person", "no_person")}


class Player(Protocol):
    home: LivingHome

    def do_task(self) -> bool: ...


def housekeeper(seed: int, folder: Path) -> Housekeeper:
    raise_mind(seed, folder)
    player = Housekeeper(get_mind(seed, JOINED, folder), LivingHome(seed))
    player.move_in()
    return player


class _Limit:
    """The hand-written plan that knows everything, or somebody who gives just anything."""

    def __init__(self, home: LivingHome, plan: bool):
        self.home, self.plan, self.done = home, plan, 0

    def do_task(self) -> bool:
        self.done += 1
        return KnowsAll(self.home, self.done).run() if self.plan else give_anything(self.home, np.random.default_rng((self.home.seed, self.done)))


def play(player: Player, tasks: int, order: np.random.Generator, kinds: Sequence[str] = KINDS) -> Dict[str, Dict[str, float]]:
    """All tasks, the kinds mixed: for each kind the share done and the acts it took."""
    todo = [(kind, n) for kind in kinds for n in range(tasks)]
    marks: Dict[str, List[Tuple[bool, int]]] = {kind: [] for kind in kinds}
    for k in order.permutation(len(todo)):
        kind, n = todo[int(k)]
        player.home.begin(kind, n)
        player.do_task()
        marks[kind].append((bool(player.home.done), player.home.steps))      # the home says whether it was right, not the player
    return {kind: {"done": float(np.mean([d for d, _ in m])), "acts": float(np.mean([a for _, a in m]))} for kind, m in marks.items()}


def run_job(job: Tuple[int, str, str], player: str, folder: Path, tasks: int) -> Dict[str, Any]:
    seed, who, condition = job
    module, _, function = player.partition(":")
    if who == "brain":
        moved_in = getattr(importlib.import_module(module), function)(seed, folder)
        moved_in.home = moved_in.home.with_help(**CONDITIONS[condition])
        if hasattr(moved_in, "insists"):
            moved_in.insists = condition == "always_tool"
    else:
        moved_in = _Limit(LivingHome(seed).with_help(**CONDITIONS[condition]), who == "plan")
    return {"seed": seed, "who": who, "condition": condition, "kinds": play(moved_in, tasks, np.random.default_rng(seed + 230_000))}


def judge(rows: Sequence[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    def scores(who: str, condition: str, kind: Optional[str] = None, what: str = "done") -> List[float]:
        by_seed = {r["seed"]: r["kinds"] for r in rows if r["who"] == who and r["condition"] == condition}
        return [by_seed[s][kind][what] if kind else float(np.mean([v[what] for v in by_seed[s].values()])) for s in seeds]

    out: Dict[str, Any] = {
        "done": {c: {k: float(np.mean(scores("brain", c, k))) for k in KINDS} | {"mean": float(np.mean(scores("brain", c)))} for c in CONDITIONS},
        "acts": {c: {k: float(np.mean(scores("brain", c, k, "acts"))) for k in KINDS} for c in CONDITIONS},
        "limits": {who: {k: float(np.mean(scores(who, c, k))) for k in KINDS} | {"mean": float(np.mean(scores(who, c)))}
                   for who, c in (("plan", "all"), ("anything", "all"))},
    }
    out["limits"]["plan without help"] = {k: float(np.mean(scores("plan", "none", k))) for k in KINDS} | {"mean": float(np.mean(scores("plan", "none")))}
    if len(seeds) > 1:
        out["help_score"] = paired(scores("brain", "all"), scores("brain", "none"))
        out["help_score_by_kind"] = {k: paired(scores("brain", "all", k), scores("brain", "none", k)) for k in KINDS}
        out["one_help"] = {c: paired(scores("brain", "all"), scores("brain", c)) for c in ("no_tools", "no_notebook", "no_person")}
        out["better_choice_would_add"] = {"measure": paired(scores("brain", "always_tool", "measure"), scores("brain", "all", "measure"))}
        out["falls_back"] = {name: paired(scores("brain", bad), scores("brain", without)) for name, (bad, without) in FALLS_BACK.items()}
    return out


def _plain(found: Any) -> Any:
    if isinstance(found, Difference):
        return found._asdict()
    return {k: _plain(v) for k, v in found.items()} if isinstance(found, dict) else found


def _show(found: Dict[str, Any]) -> None:
    pc = lambda d: f"{100 * d.mean:+.1f} ({100 * d.low:+.1f} to {100 * d.high:+.1f})"
    print(f"{'tasks done, %':20s}" + "".join(f"{k:>12s}" for k in (*KINDS, "mean")))
    for name, row in [*found["done"].items(), *found["limits"].items()]:
        print(f"{name:20s}" + "".join(f"{100 * row[k]:12.1f}" for k in (*KINDS, "mean")))
    if "help_score" in found:
        print(f"\nhelp score {pc(found['help_score'])}")
        for group in ("help_score_by_kind", "one_help", "falls_back", "better_choice_would_add"):
            print(group.replace("_", " ") + ": " + ", ".join(f"{k} {pc(d)}" for k, d in found[group].items()))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--tasks", type=int, default=TASKS, help="of each kind")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--player", default="neurogenesis.benchmarks.help_benchmark:housekeeper", help="module:function")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_mind, folder=args.dir), seeds))
        jobs = [(s, "brain", c) for c in CONDITIONS for s in seeds]
        jobs += [(s, who, c) for who, c in (("plan", "all"), ("plan", "none"), ("anything", "all")) for s in seeds]
        rows = list(pool.map(partial(run_job, player=args.player, folder=args.dir, tasks=args.tasks), jobs))
    found = judge(rows, seeds)
    _show(found)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "seeds": list(seeds), "final": args.final, "tasks_per_kind": args.tasks, "player": args.player,
            "summary": _plain(found), "per_seed": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
