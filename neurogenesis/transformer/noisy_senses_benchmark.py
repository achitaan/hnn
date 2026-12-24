"""
Noisy senses benchmark: recognise and describe objects from degraded raw senses alone.

The prompts never name an object ("i see an object next to another object . i bite
the cold one ."), so everything has to come from the image, touch, taste and sound
that are passed in. Only the words spoken are scored. Questions come from
`build_fair_questions`, so every object is asked about equally often and no question
uses a pair seen in training.

Training and seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.noisy_senses_benchmark
    python3 -m neurogenesis.transformer.noisy_senses_benchmark --final --out results/noisy_senses_final.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import ReasoningEpisode
from neurogenesis.transformer.fair_benchmark import (
    DEV_SEEDS,
    FINAL_SEEDS,
    build_fair_questions,
    summarize,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld

SENSES: Tuple[str, ...] = ("image", "touch", "taste", "sound")


@dataclass(frozen=True)
class Condition:
    noise: float = 0.035               # std of the noise on touch, taste and sound
    pixel_noise: float = 0.0           # extra noise on the image
    senses: Tuple[str, ...] = SENSES   # senses that arrive at all
    drop_one: bool = False             # one random sense per object is lost
    covered: float = 0.0               # side of a square hiding part of the view, as a fraction


CONDITIONS: Dict[str, Condition] = {
    "clear": Condition(),
    "noisy": Condition(noise=0.12, pixel_noise=0.06),
    "very_noisy": Condition(noise=0.20, pixel_noise=0.12),
    "sight_and_touch": Condition(noise=0.055, senses=("image", "touch")),
    "sight_only": Condition(senses=("image",)),
    "noisy_sight_only": Condition(pixel_noise=0.06, senses=("image",)),
    "in_the_dark": Condition(noise=0.055, senses=("touch", "taste", "sound")),
    "half_hidden": Condition(noise=0.055, covered=0.5),
    "noisy_one_lost": Condition(noise=0.12, pixel_noise=0.06, drop_one=True),
}


def sense_object(
    world: EmbodiedWorld, concept: str, cond: Condition, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    """One degraded encounter with an object."""
    s = world.sample(concept, variation=1.0, sensory_noise=cond.noise, rng=rng)
    image = s.image.copy()
    if cond.covered > 0.0:
        whole = image.shape[0]
        side = int(round(whole * cond.covered))
        y, x = (int(v) for v in rng.integers(0, whole - side + 1, size=2))
        background = np.median(np.concatenate([image[0], image[-1]]), axis=0)
        image[y:y + side, x:x + side] = background
    if cond.pixel_noise > 0.0:
        image = image + rng.normal(0.0, cond.pixel_noise, size=image.shape)
    out = {
        "image": np.clip(image, 0.0, 1.0).astype(np.float32),
        "touch": s.touch, "taste": s.taste, "sound": s.sound,
    }
    kept = set(cond.senses)
    if cond.drop_one:
        kept.discard(cond.senses[int(rng.integers(0, len(cond.senses)))])
    return {k: v for k, v in out.items() if k in kept}


def ask_from_senses(
    model: SpikingCorticalTransformer,
    questions: Sequence[ReasoningEpisode],
    cond: Condition,
    seed: int,
    world: Optional[EmbodiedWorld] = None,
) -> Dict[str, Any]:
    """Ask noun-free versions of `questions` and score only the words spoken."""
    world = world or EmbodiedWorld(seed=seed)
    rng = np.random.default_rng(seed + 80_000)
    rows = []
    for ep in questions:
        prompt = "i see an object next to another object ." + ep.prompt.split(" .", 1)[1]
        stimuli = {i: sense_object(world, c, cond, rng) for i, c in enumerate(ep.scene_entities)}
        res = model.think_and_generate(prompt, raw_stimuli=stimuli)
        if res.simultaneous_count:
            raise AssertionError(f"simultaneous spikes on {prompt!r}")
        rows.append(_score_generation(res.generated_text, res.generated_tokens, ep))
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "right_object": sum(r["entity_hit"] for r in rows) / n,
        "correct_description": sum(r["grounded_sentence_ok"] for r in rows) / n,
        "true_attributes": sum(r["attr_any_hit"] and not r["hallucinated"] for r in rows) / n,
        "contradiction": sum(r["hallucinated"] for r in rows) / n,
    }


def notice_odd_temperature(
    model: SpikingCorticalTransformer, seed: int, tries: int = 3, world: Optional[EmbodiedWorld] = None
) -> Dict[str, Any]:
    """Heat (or chill) a familiar object: is it still recognised, and is the odd temperature mentioned?"""
    world = world or EmbodiedWorld(seed=seed)
    rng = np.random.default_rng(seed + 85_000)
    named = noticed = 0
    for concept in CORE_CONCEPTS:
        odd_word, odd = ("cold", 0.03) if CONCEPT_SPECS[concept].touch[0] >= 0.6 else ("hot", 0.97)
        for _ in range(tries):
            felt = sense_object(world, concept, CONDITIONS["clear"], rng)
            felt["touch"][0] = odd
            other = sense_object(world, str(rng.choice(CORE_CONCEPTS)), CONDITIONS["clear"], rng)
            words = model.think_and_generate(
                "i see an object next to another object . i touch the first one .",
                raw_stimuli={0: felt, 1: other},
            ).generated_tokens
            named += concept in words
            noticed += odd_word in words
    n = len(CORE_CONCEPTS) * tries
    return {"n": n, "right_object": named / n, "noticed": noticed / n}


def evaluate_noisy_senses(
    model: SpikingCorticalTransformer, seed: int, per_action: int = 2, world: Optional[EmbodiedWorld] = None
) -> Dict[str, Any]:
    """`world` is where the sensations come from, by default the plain `EmbodiedWorld`."""
    questions = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=per_action)
    out = {name: ask_from_senses(model, questions, c, seed, world) for name, c in CONDITIONS.items()}
    # Objects it was never taught: it cannot know the name, so only `true_attributes` is meaningful
    unknown = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=4 * per_action)
    for name in ("clear", "noisy"):
        res = ask_from_senses(model, unknown, CONDITIONS[name], seed, world)
        out[f"never_met_{name}"] = {k: res[k] for k in ("n", "true_attributes")}
    out["odd_temperature"] = notice_odd_temperature(model, seed, world=world)
    return out


def run_seed(seed: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        model = pretrain_neurogenesis_gpt(
            checkpoint_dir=tmp, seed=seed, reuse_sensory_checkpoint=False, verbose=False
        )["model"]
    return {"seed": seed, **evaluate_noisy_senses(model, seed)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(run_seed, seeds))
    summary = summarize(rows)
    for section, metrics in summary.items():
        print(f"{section:16s} " + "  ".join(
            f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}" for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
