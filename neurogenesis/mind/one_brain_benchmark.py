"""
Is it one brain? Talks to the brain with every skill through all that is around it now.

`family.Talk` (told what somebody did, and corrected) goes around `Mind` (every other skill), and `grounding.Whole`
goes around both and adds the everyday things. Each part is asked its own kind of question, by itself and
through everything around it. What it says must not get worse.

  corrections  told what somebody did, with rare words: said back at once, once corrected, and later.
               `alone` the brain around it can only talk, `joined` it has every skill
  skills       the talks of `mind.benchmark` that need events, plans, tools and wishes: with `Mind`
               directly, through `Talk`, and (with --whole) through `Whole`
  plans        first plans for real things: how many work, and for how many impossible goals it says that
               it knows no way, by how much a plan has to be trusted (`Mind.SURE_ENOUGH`)
  size         neurons and synapses of each part, and numbers in the stores that are no neurons

Uses the brains that `mind.benchmark` raised (--dir). Seeds follow `fair_benchmark`.

    python3 -m neurogenesis.mind.one_brain_benchmark --dir /tmp/brains
    python3 -m neurogenesis.mind.one_brain_benchmark --dir /tmp/brains --whole --final --out results/one_brain_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.planning_benchmark import goals_for
from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.family.english import say_it
from neurogenesis.family.speaker import Speaker
from neurogenesis.family.talk import Talk, raise_speaker
from neurogenesis.family.talk_benchmark import happenings, meaning
from neurogenesis.grounding.whole import Whole
from neurogenesis.grounding.whole_benchmark import grounded_half
from neurogenesis.mind.benchmark import JOINED, Examiner, _wishes, get_mind, only_talk
from neurogenesis.mind.mind import Mind
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning import certainty, plans_for, profile_of, things_played_with
from neurogenesis.transformer.reasoning_benchmark import has
from neurogenesis.transformer.trying_benchmark import RealThing
from neurogenesis.world.sensory_world import CORE_CONCEPTS

LEVELS = (0.0, 0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)       # how much a plan has to be trusted
Scores = Dict[str, Dict[str, float]]


def get_speaker(seed: int, folder: Path) -> Speaker:
    path = folder / "speakers" / f"{seed}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        raise_speaker(seed).save(path)
    return Speaker.load(path)


class Through:
    """A mind that is spoken to only through what is around it, and is otherwise the same."""

    def __init__(self, mind: Mind, around: Any):
        self.__dict__.update(mind=mind, around=around)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.mind, name)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Through":
        mind = copy.deepcopy(self.mind, memo)
        return Through(mind, copy.deepcopy(self.around, memo))

    def start_over(self) -> None:
        self.around.start_over()

    def meet(self, stimuli: Sequence[Any], *more: Any) -> Any:
        self.around.start_over()
        return self.mind.meet(stimuli, *more)

    def say(self, text: str) -> Any:
        self.mind.calls = []
        reply = self.around.say(text)
        return _Said(reply) if isinstance(reply, str) else reply


class _Said:
    """What `Whole` says is only text."""
    simultaneous_count = 0

    def __init__(self, text: str):
        self.text = text


# -- The parts ---------------------------------------------------------------------

def corrections(mind: Mind, speaker: Speaker, seed: int, n: int) -> Scores:
    out: Scores = {}
    for name, inside in (("alone", only_talk(mind)), ("joined", mind)):
        brain = Talk(inside, copy.deepcopy(speaker))
        at_once, after, later = [], [], []
        for h in happenings(seed, n):
            fresh = copy.deepcopy(brain)
            fresh.start_over()

            def say(text: str) -> str:
                said = fresh.say(text).text
                return said if fresh.puzzle is None else fresh.say(meaning(fresh.puzzle[0], h)).text

            told, right = " ".join(say_it(h, "parent")), " ".join(say_it(h, "brain"))
            at_once.append(say(told).endswith(right))
            if not at_once[-1]:
                after.append(say(f"no , {told}").endswith(right))
            later.append(tuple(fresh.speaker.say(h)) == say_it(h, "brain"))
        out[f"corrections, {name}"] = {"at once": float(np.mean(at_once)), "once corrected": float(np.mean(after)) if after else 1.0, "later": float(np.mean(later))}
    return out


def skills(mind: Mind, speaker: Speaker, seed: int, final: bool, grounded: Optional[Any], log: List[Any]) -> Scores:
    ways: Dict[str, Callable[[Mind], Any]] = {"mind": lambda m: m, "through talk": lambda m: Through(m, Talk(m, copy.deepcopy(speaker)))}
    if grounded is not None:
        def around(m: Mind) -> Through:
            talk = Talk(m, copy.deepcopy(speaker))
            return Through(m, Whole(m, grounded, talk))
        ways["through whole"] = around
    out: Scores = {}
    for name, way in ways.items():
        examiner = Examiner(way(copy.deepcopy(mind)), seed, final)
        todo: List[Callable[[], None]] = [partial(examiner.wish, i, *wish) for i, wish in enumerate(_wishes(seed, final, 5))]
        todo += [partial(examiner.events, told) for told in (False, True) for _ in range(20)]
        todo += [examiner.plans] * 30 + [partial(examiner.real_things, False)] * 20
        for k in np.random.default_rng(seed + 214_000).permutation(len(todo)):
            todo[int(k)]()
        out[f"skills, {name}"] = {k: float(np.mean([ok for _, ok in v])) for k, v in sorted(examiner.marks.items())}
        log += [(name, *line) for line in examiner.log]
    return out


def plans(mind: Mind, seed: int) -> Scores:
    """Every goal for things that nothing was seen happening to; what each trust would let it say."""
    model, known = mind.model, mind.model.consequences
    found: Dict[str, List[Tuple[float, bool]]] = {}
    for kind, goals in goals_for([c for c in CORE_CONCEPTS if c not in things_played_with(seed)]).items():
        for concept, quality in goals:
            thing = RealThing(concept, seed)
            best = (plans_for(known, thing.fresh(), lambda s: certainty(profile_of(model, s), quality), hopeless=0.0) or [None])[0]
            for event in best.names if best else ():
                thing.do(event)
            found.setdefault(kind, []).append((best.trust if best else 0.0, has(thing.state, quality) is True))
    return {f"plans, trusted over {level}": {
        **{f"{kind} works": float(np.mean([works and trust > level for trust, works in marks])) for kind, marks in found.items() if kind != "no way"},
        "impossible admitted": float(np.mean([trust <= level for trust, _ in found["no way"]])),
        "works, of those told": float(np.mean(told)) if (told := [works for marks in found.values() for trust, works in marks if trust > level]) else 1.0,
    } for level in LEVELS}


def size(around: Any) -> Scores:
    """Every spiking network that can be reached from here, each counted once, by where it was found first."""
    seen, out = set(), {}

    def visit(thing: Any, where: str, depth: int) -> None:
        if id(thing) in seen or depth > 9:
            return
        if isinstance(thing, EventDrivenSpikingNetwork):
            seen.add(id(thing))
            out[where] = {"neurons": float(thing.n_neurons), "synapses": float(len(thing.syn_weight))}
            return
        inside = vars(thing).items() if hasattr(thing, "__dict__") and type(thing).__module__.startswith("neurogenesis") else (
            thing.items() if isinstance(thing, dict) and len(thing) < 200 else enumerate(thing) if isinstance(thing, (list, tuple)) and len(thing) < 50 else ())
        if inside:
            seen.add(id(thing))
        for name, part in list(inside):
            visit(part, f"{where}.{name}" if where else str(name), depth + 1)
    visit(around, "", 0)
    out["all"] = {k: sum(v[k] for v in out.values()) for k in ("neurons", "synapses")}
    return {f"size, {where}": v for where, v in out.items()}


def run_job(job: Tuple[int, str], folder: Path, final: bool, whole: bool) -> Dict[str, Any]:
    seed, part = job
    mind, speaker, log = get_mind(seed, JOINED, folder), get_speaker(seed, folder), []
    if part == "corrections":
        out = corrections(mind, speaker, seed, 60)
    elif part == "skills":
        out = skills(mind, speaker, seed, final, grounded_half(seed, folder) if whole else None, log)
    elif part == "plans":
        out = plans(mind, seed)
    else:
        talk = Talk(mind, speaker)
        out = size(Whole(mind, grounded_half(seed, folder), talk) if whole else talk)
    return {"seed": seed, "scores": out, "log": log}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where `mind.benchmark` keeps raised brains")
    ap.add_argument("--parts", nargs="+", default=["corrections", "skills", "plans", "size"])
    ap.add_argument("--whole", action="store_true", help="with the everyday things as well; raising that half takes about 13 min per brain")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(run_job, folder=args.dir, final=args.final, whole=args.whole), [(s, p) for p in args.parts for s in seeds]))
    per_seed = [{"seed": s, **{k: v for r in rows if r["seed"] == s for k, v in r["scores"].items()}} for s in seeds]
    column = lambda section, m: [r[section].get(m, np.nan) for r in per_seed]
    summary = {k: {m: float(np.nanmean(column(k, m))) for m in {m: 0 for r in per_seed for m in r[k]}} for k in per_seed[0]}
    for section, metrics in summary.items():
        times = 1 if section.startswith("size") else 100
        print(f"{section:32s}" + "  ".join(f"{m} {times * v:.{0 if times == 1 else 1}f}" for m, v in metrics.items()))
    gains = {}
    for new, old in (("corrections, joined", "corrections, alone"), ("skills, through talk", "skills, mind"), ("skills, through whole", "skills, mind")):
        if new in summary:
            for m in summary[new]:
                pairs = [(a, b) for a, b in zip(column(new, m), column(old, m)) if not np.isnan(a + b)]
                gains[f"{new}: {m}"] = paired(*zip(*pairs))._asdict()
    print("joined against alone, points with their 95% interval:")
    for m, g in gains.items():
        print(f"  {m:60s}{100 * g['mean']:+6.1f}  ({100 * g['low']:+.1f} to {100 * g['high']:+.1f})")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "summary": summary, "gains": gains, "per_seed": per_seed}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
