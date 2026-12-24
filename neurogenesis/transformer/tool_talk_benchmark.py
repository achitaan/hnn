"""
Tools in conversation: does the brain reach for one by itself, and does that make what it says right?

Two familiar objects are met, without their names. Now and then one is oddly hot, cold, loud or
quiet. Then the talk goes on, turn by turn: the brain touches, listens to or looks at one, or is
asked which one is hotter or louder. All tools lie within reach, and nobody mentions them. What it says is right
if it mentions an odd quality that the act shows, and never says "hot", "cold", "loud" or
"quiet" of a thing that is not. Fetching a tool costs `EFFORT`.

  senses   no tools within reach
  rule     written by hand: always checks heat when touching and loudness when listening
  learned  decides by what it learned from hearing whether it was right

Brains are whole ones with every improvement, raised from scratch (3 min each) unless `--brains`
holds a directory with saved ones. Seeds follow `fair_benchmark`.

    python3 -m neurogenesis.transformer.tool_talk_benchmark
    python3 -m neurogenesis.transformer.tool_talk_benchmark --final --out results/tool_talk_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.training.tool_practice import EFFORT, bench_with, raise_tool_user
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, summarize
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.tool_talk import ToolTalk, Turn
from neurogenesis.transformer.whole_brain_benchmark import raise_brain
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, Thing, Workbench

SCENE = "i see an object next to another object ."
ACTS = {"touch": "i touch the {} one .", "sound": "i listen to the {} one .", "look": "i look at the {} one ."}
EXTREMES = {"touch": ("cold", "hot"), "sound": ("quiet", "loud")}   # words for quality 0 of a sense
SENSES = ("clear", "noisy", "very_noisy")


def meet(kind: str, odd: Optional[str]) -> Thing:
    """An ordinary object, or one whose heat ("touch") or loudness ("sound") is far from what is usual."""
    spec = CONCEPT_SPECS[kind]
    real = {s: np.array(getattr(spec, s), dtype=float) for s in ("touch", "taste", "sound")}
    if odd is not None:
        real[odd][0] = 0.03 if real[odd][0] >= 0.5 else 0.97
    return Thing(kind, number=1, picture=np.zeros((1, 1, 3)), **real)


def sense(world: EmbodiedWorld, thing: Thing, condition: str, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    cond = CONDITIONS[condition]
    out = sense_object(world, thing.kind, cond, rng)
    for s in ("touch", "taste", "sound"):
        real = getattr(thing, s)
        out[s] = np.clip(real + rng.normal(0, cond.noise, len(real)), 0, 1).astype(np.float32)
    return out


def a_scene(
    world: EmbodiedWorld, rng: np.random.Generator, condition: str, odd: Sequence[Optional[str]],
    kinds: Sequence[str] = CORE_CONCEPTS,
) -> Tuple[List[Thing], Dict[int, Dict[str, Any]]]:
    things = [meet(str(k), o) for k, o in zip(rng.choice(kinds, 2, replace=False), odd)]
    return things, {i: {**sense(world, t, condition, rng), "again": sense(world, t, condition, rng)}
                    for i, t in enumerate(things)}


def is_right(words: Sequence[str], thing: Thing, odd: Optional[str], act: str) -> bool:
    for s, (low, high) in EXTREMES.items():
        real = thing.really(s, 0)
        if (low in words and real > 0.55) or (high in words and real < 0.45):
            return False
    if odd is not None and act == odd:
        return EXTREMES[odd][int(thing.really(odd, 0) > 0.5)] in words
    return any(w == thing.kind for w in words)


def practise_talking(talk: ToolTalk, bench: Workbench, world: EmbodiedWorld, seed: int, scenes: int = 800) -> None:
    """Meet things, say what they are like, and hear whether that was right, trying out less and less."""
    rng = np.random.default_rng(seed + 96_000)
    for i in range(scenes):
        odd = [str(o) if (o := rng.choice(["touch", "sound", ""])) else None for _ in range(2)]
        things, sensed = a_scene(world, rng, str(rng.choice(SENSES)), odd)
        tools = bench_with(bench, TOOLS, things, rng)
        curiosity = max(0.05, 0.6 * (1 - i / scenes))
        talk.turn(SCENE, sensed, {})
        for act in rng.permutation(list(ACTS)):
            place = int(rng.integers(2))
            turn = talk.turn(ACTS[act].format(("first", "second")[place]), bench=tools, curiosity=curiosity)
            if turn.slot == place:
                right = is_right(turn.thought.generated_tokens, things[place], odd[place], act)
                talk.learn(turn, float(right) - EFFORT * (turn.tool is not None))


class ByRule(ToolTalk):
    """Always checks what the act is about, with the tool that is for it."""

    FOR = {"touch_feel": "thermometer", "listen_hear": "sound_meter"}

    def _weigh(self, thought, bench):
        checks, ties = super()._weigh(thought, bench)
        for c in checks:
            c.hope_fetching, c.hope_leaving = float(c.tool == self.FOR.get(thought.action_mode)), 0.5
        return checks, ties


def talk_about(
    talk: ToolTalk, bench: Workbench, world: EmbodiedWorld, seed: int, condition: str, act: str,
    odd: Optional[str], n: int, tools: Set[str],
) -> Dict[str, float]:
    rows = []
    for i in range(n):
        rng = np.random.default_rng((seed, 97_000, SENSES.index(condition), i))
        place = i % 2
        things, sensed = a_scene(world, rng, condition, [odd if p == place else None for p in range(2)])
        reach = bench_with(bench, tools, things, np.random.default_rng((seed, 98_000, i)))
        talk.turn(SCENE, sensed, {})
        turn = talk.turn(ACTS[act].format(("first", "second")[place]), bench=reach)
        if turn.simultaneous_count:
            raise AssertionError("simultaneous spikes")
        right = is_right(turn.thought.generated_tokens, things[place], odd, act)
        rows.append((right, turn.tool is not None, right - EFFORT * (turn.tool is not None)))
    return dict(zip(("right", "used_tool", "score"), np.mean(rows, axis=0).tolist()))


def whole_talks(
    talk: ToolTalk, bench: Workbench, world: EmbodiedWorld, seed: int, tools: Set[str], n: int = 60
) -> Dict[str, float]:
    """
    One conversation: "which one is hotter ?", "i touch it .", "i touch it ." again. The last
    turn should say the same without measuring again.
    """
    rows = []
    for i in range(n):
        rng = np.random.default_rng((seed, 99_000, i))
        odd = [("touch", None)[int(rng.integers(2))] for _ in range(2)]
        things, sensed = a_scene(world, rng, "very_noisy", odd)
        reach = bench_with(bench, tools, things, rng)
        talk.turn(SCENE, sensed, {})
        a = talk.turn("which one is hotter ?", bench=reach)
        b, c = talk.turn("i touch it .", bench=reach), talk.turn("i touch it .", bench=reach)
        hotter = int(things[1].touch[0] > things[0].touch[0])
        said = is_right(b.thought.generated_tokens, things[a.slot], odd[a.slot], "touch")
        rows.append((a.slot == hotter, b.slot == a.slot, said, a.tool is not None, b.tool is not None,
                     c.text == b.text, b.tool is not None and c.tool is not None))
    names = ("hotter_right", "it_understood", "described_right", "tool_to_compare", "tool_to_describe",
             "says_the_same_again", "fetches_again")
    return dict(zip(names, np.mean(rows, axis=0).tolist()))


def asks_about(talk: ToolTalk, world: EmbodiedWorld, seed: int, condition: str, n: int = 40) -> Dict[str, float]:
    """It should ask what new objects are, but not what a familiar one is that merely feels odd."""
    out = {}
    for name, kinds, odd in (("new", NOVEL_CONCEPTS, None), ("familiar", CORE_CONCEPTS, None),
                             ("familiar_but_odd", CORE_CONCEPTS, "touch")):
        rng, asked = np.random.default_rng(seed + 100_000), []
        for _ in range(n):
            _, sensed = a_scene(world, rng, condition, [odd, odd], kinds)
            talk.turn(SCENE, sensed, {})
            asked.append((talk.turn(ACTS["touch"].format("first")).thought.asked,
                          talk.model.think_turn(SCENE.replace(".", "") + ". " + ACTS["touch"].format("first"),
                                                raw_stimuli=sensed, reset=True).asked))
        out[name], out[f"{name}_without_tool_talk"] = np.mean(asked, axis=0).tolist()
    return out


def run_seed(seed: int, brains: Optional[Path] = None, n: int = 48, scenes: int = 800) -> Dict[str, Any]:
    if brains is None:
        model = raise_brain("together", seed)
    else:
        model = SpikingCorticalTransformer.load_checkpoint(brains / f"{seed}.npz")
    bench, world = Workbench(seed), EmbodiedWorld(seed=seed)
    user = raise_tool_user(model.sensory_brain, bench, seed)
    learned = ToolTalk(model, user, seed)
    practise_talking(learned, bench, world, seed, scenes)
    ways = {
        "senses": (learned, set()), "rule": (ByRule(model, user, seed), set(TOOLS)), "learned": (learned, set(TOOLS)),
    }
    out: Dict[str, Any] = {"seed": seed}
    for way, (talk, tools) in ways.items():
        cells = {}
        for condition in SENSES:
            for act in ACTS:
                for odd in ("touch", "sound", None):
                    cells[condition, act, odd] = talk_about(talk, bench, world, seed, condition, act, odd, n, tools)
        groups = {
            "all": cells,
            **{c: {k: v for k, v in cells.items() if k[0] == c} for c in SENSES},
            "odd_and_asked_about": {k: v for k, v in cells.items() if k[1] == k[2]},
            "odd_otherwise": {k: v for k, v in cells.items() if k[2] and k[1] != k[2]},
            "nothing_odd": {k: v for k, v in cells.items() if not k[2]},
            "looking": {k: v for k, v in cells.items() if k[1] == "look"},
            "very_noisy_odd": {k: v for k, v in cells.items() if k[0] == "very_noisy" and k[1] == k[2]},
        }
        for name, group in groups.items():
            out[f"{name}_{way}"] = {
                m: float(np.mean([v[m] for v in group.values()])) for m in ("right", "used_tool", "score")
            }
        out[f"talk_{way}"] = whole_talks(talk, bench, world, seed, tools)
    for condition in ("clear", "noisy"):
        out[f"asks_what_it_is_{condition}"] = asks_about(learned, world, seed, condition)
    if not learned.values.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", type=Path, help="directory with <seed>.npz, saved from `raise_brain`")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(run_seed, brains=args.brains), seeds))
    summary = summarize(rows)
    for section, metrics in summary.items():
        print(f"{section:30s} " + "  ".join(f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}" for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
