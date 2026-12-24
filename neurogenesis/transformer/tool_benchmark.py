"""
Tool benchmark: does the brain fetch the right tool, and only when its senses are not enough?

Two things are sensed twice, more or less noisily, and the brain is asked which one is hotter,
heavier, louder, more, softer, ... Some tools are within reach; fetching one costs `EFFORT`.
All ways of answering get the same questions:

  senses     never uses a tool
  random     picks any option
  rule       written by hand, knows what each tool is for: always uses the fitting one
  untrained  has played with the tools and heard the words, but never practised choosing
  learned    chooses by what it learned

Then come words and a tool it never practised with, and a thermometer that breaks.
With `--speech`, whole brains are raised (3 min each) and describe familiar objects at an odd
temperature, felt through noisy senses, without and with the tool they find fitting.
Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.tool_benchmark                    # about 1 min on 4 cores
    python3 -m neurogenesis.transformer.tool_benchmark --final --speech --out results/tools_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.tool_use import ToolUser
from neurogenesis.training.tool_practice import EFFORT, ask, hear_words, play_with, raise_tool_user
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, summarize
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.transformer.whole_brain_benchmark import raise_brain
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, EmbodiedWorld
from neurogenesis.world.workbench import NEW_TOOLS, NEW_WORDS, TOOLS, WORDS, Workbench

MEASURABLE = tuple(w for w, (sense, i, _) in WORDS.items() if (sense, i) in TOOLS.values())
OTHERS = tuple(w for w in WORDS if w not in MEASURABLE)


def a_copy(user: ToolUser) -> ToolUser:
    return copy.deepcopy(user, {id(user.brain): user.brain})


def quiz(
    user: ToolUser, world: Workbench, words: Sequence[str], tools: Iterable[str], seed: int, n: int = 600,
    way: str = "learned",
) -> Dict[str, float]:
    user, rows = a_copy(user), []
    for i in range(n):
        rng = np.random.default_rng((seed, 92_000, i))     # the same things and sensations for every way
        word = words[i % len(words)]
        measured = {**WORDS, **NEW_WORDS}[word][:2]
        fitting = [t for t in tools if world.measures[t] == measured]
        how: Dict[str, Any] = {}
        if way == "senses":
            how["only"] = [None]
        elif way == "rule":
            how["only"] = fitting or [None]
        elif way == "random":
            how["curiosity"] = 1.0
        choice, right = ask(user, world, word, tools, rng, **how)
        if choice is None:
            rows.append((0, 0, 0, 0, np.nan))
            continue
        if choice.simultaneous_count:
            raise AssertionError("simultaneous spikes")
        used_one = choice.tool is not None
        rows.append((right, used_one, choice.tool in fitting, right - EFFORT * used_one, choice.clearness))
    right, used, fitted, score, clearness = np.array(rows, dtype=float).T
    out = {
        "right": right.mean(), "used_tool": used.mean(), "score": score.mean(),
        "used_fitting_tool": fitted.mean(),
        "used_when_unclear": used[clearness < 1.5].mean(), "used_when_clear": used[clearness > 5.0].mean(),
    }
    return {k: float(v) for k, v in out.items()}


def after_breaking(user: ToolUser, world: Workbench, seed: int, n: int = 120) -> Dict[str, float]:
    """The thermometer breaks. How soon is it left alone, while the brain goes on being told right or wrong?"""
    user, world, rng = a_copy(user), copy.deepcopy(world), np.random.default_rng(seed + 93_000)
    world.broken.add("thermometer")
    rows = [ask(user, world, ("hotter", "colder")[i % 2], TOOLS, rng, learning=True) for i in range(n)]
    used = [c is not None and c.tool == "thermometer" for c, _ in rows]
    return {
        "times_used": float(np.sum(used)), "used_in_last_half": float(np.mean(used[n // 2:])),
        "right_in_last_half": float(np.mean([r for _, r in rows[n // 2:]])),
    }


def describe_odd_temperature(seed: int, tries: int = 3) -> Dict[str, Dict[str, float]]:
    """Familiar objects, hot or cold when they should not be. What the dial shows is spoken about as if felt."""
    model = raise_brain("together", seed)
    bench = Workbench(seed)
    user = raise_tool_user(model.sensory_brain, bench, seed)
    world, rng = EmbodiedWorld(seed=seed), np.random.default_rng(seed + 94_000)
    tool = user.tool_for("hotter", TOOLS)
    out = {}
    for condition in ("noisy", "very_noisy"):
        cond, rows = CONDITIONS[condition], []
        for concept in CORE_CONCEPTS:
            odd_word, odd = ("cold", 0.03) if CONCEPT_SPECS[concept].touch[0] >= 0.6 else ("hot", 0.97)
            usual = CONCEPT_SPECS[concept].touch[0]
            for temperature in (odd, usual):
                thing = bench.thing(rng, concept)
                thing.touch[0] = temperature
                for _ in range(tries):
                    felt = sense_object(world, concept, cond, rng)
                    felt["touch"][0] = np.clip(temperature + rng.normal(0, cond.noise), 0, 1)
                    other = sense_object(world, str(rng.choice(CORE_CONCEPTS)), cond, rng)
                    measured = user.with_reading(felt, tool, bench.use(tool, thing, rng))
                    row = [temperature == odd]
                    for first in (felt, measured):
                        words = model.think_and_generate(
                            "i see an object next to another object . i touch the first one .",
                            raw_stimuli={0: first, 1: other},
                        ).generated_tokens
                        row += [odd_word in words, concept in words]
                    rows.append(row)
        table = np.array(rows, dtype=float)
        said, named, said_tool, named_tool = table[table[:, 0] == 1, 1:].mean(axis=0)
        wrongly, _, wrongly_tool, _ = table[table[:, 0] == 0, 1:].mean(axis=0)
        out[f"odd_temperature_{condition}"] = {
            "said": float(said), "said_with_tool": float(said_tool),
            "right_object": float(named), "right_object_with_tool": float(named_tool),
            "said_when_usual": float(wrongly), "said_when_usual_with_tool": float(wrongly_tool),
        }
    return out


def run_seed(seed: int) -> Dict[str, Any]:
    world, brain = Workbench(seed), NeuroGenesisBrain(seed=seed)
    user = raise_tool_user(brain, world, seed)
    out: Dict[str, Any] = {"seed": seed}
    untrained = raise_tool_user(brain, world, seed, questions=0)
    for way in ("senses", "random", "rule", "untrained", "learned"):
        who = untrained if way == "untrained" else user
        out[f"all_{way}"] = quiz(who, world, list(WORDS), TOOLS, seed, way=way)
    for way in ("senses", "learned"):
        out[f"tool_helps_{way}"] = quiz(user, world, MEASURABLE, TOOLS, seed, way=way)
        out[f"no_tool_helps_{way}"] = quiz(user, world, OTHERS, TOOLS, seed, way=way)
    rng = np.random.default_rng(seed + 95_000)
    later = a_copy(user)
    hear_words(later, world, list(NEW_WORDS), rng)
    for way in ("senses", "learned"):
        out[f"new_words_{way}"] = quiz(later, world, list(NEW_WORDS), TOOLS, seed, 300, way)
    bench = {**TOOLS, **NEW_TOOLS}
    out["new_tool_before_playing"] = quiz(later, world, ("harder", "softer"), bench, seed, 300)
    play_with(later, world, NEW_TOOLS, rng)
    out["new_tool_after_playing"] = quiz(later, world, ("harder", "softer"), bench, seed, 300)
    out["broken_thermometer"] = after_breaking(user, world, seed)
    if not user.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return out


def run_job(job: Tuple[str, int]) -> Dict[str, Any]:
    kind, seed = job
    return run_seed(seed) if kind == "choice" else describe_odd_temperature(seed)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--speech", action="store_true", help="also raise whole brains that describe what a tool told them")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(kind, s) for kind in (("choice", "speech") if args.speech else ("choice",)) for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        done = list(pool.map(run_job, jobs))
    rows = [{**row, **(done[i + len(seeds)] if args.speech else {})} for i, row in enumerate(done[: len(seeds)])]
    summary = summarize(rows)
    for section, metrics in summary.items():
        shown = []
        for m, s in metrics.items():
            scale = 1 if m == "times_used" else 100
            shown.append(f"{m} {scale*s['mean']:.1f}±{scale*s['std']:.1f}")
        print(f"{section:26s} " + "  ".join(shown))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
