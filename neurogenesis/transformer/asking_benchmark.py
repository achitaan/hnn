"""
Asking benchmark: does the brain say when it does not know something, and learn the answer?

A freshly trained brain senses two unnamed objects and is asked about one. For objects it was
never taught it should ask what they are; for the 24 it knows it should answer. Then it is told
the name of each new object once, with a description for half of the actions, and is asked again
with fresh sensations. Only words spoken are scored. Seeds follow `fair_benchmark`.

    python3 -m neurogenesis.transformer.asking_benchmark
    python3 -m neurogenesis.transformer.asking_benchmark --final --out results/asking_final.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np

from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import ReasoningEpisode, expected_action_attributes, format_grounded_response
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, _actions_for, build_fair_questions, summarize
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld

SENSES_USED = ("clear", "noisy", "very_noisy", "sight_only")


def ask(
    model: SpikingCorticalTransformer, questions: Sequence[ReasoningEpisode], condition: str, seed: int,
    twice: bool = True, world: Optional[EmbodiedWorld] = None,
) -> Dict[str, float]:
    """Noun-free questions about sensed objects. Without `twice` it cannot tell that something is new."""
    world, rng = world or EmbodiedWorld(seed=seed), np.random.default_rng(seed + 81_000)
    asked, named, correct = [], [], []
    for ep in questions:
        stimuli = {}
        for i, concept in enumerate(ep.scene_entities):
            stimuli[i] = sense_object(world, concept, CONDITIONS[condition], rng)
            again = sense_object(world, concept, CONDITIONS[condition], rng)
            if twice:
                stimuli[i]["again"] = again
        res = model.think_and_generate(
            "i see an object next to another object ." + ep.prompt.split(" .", 1)[1], raw_stimuli=stimuli
        )
        if res.simultaneous_count:
            raise AssertionError("simultaneous spikes")
        score = _score_generation(res.generated_text, res.generated_tokens, ep)
        asked.append(res.asked)
        named.append(ep.target_noun in res.generated_tokens)
        correct.append(bool(score["grounded_sentence_ok"]))
    return {"asks": float(np.mean(asked)), "right_name": float(np.mean(named)), "correct_description": float(np.mean(correct))}


def answer_about(
    model: SpikingCorticalTransformer, word: str, actions: Set[str], seed: int, world: Optional[EmbodiedWorld] = None
) -> bool:
    """Show a new object; if the brain asks, tell it. Returns whether it asked."""
    world, rng = world or EmbodiedWorld(seed=seed), np.random.default_rng(seed + 82_000 + NOVEL_CONCEPTS.index(word))
    stimulus = sense_object(world, word, CONDITIONS["clear"], rng)
    stimulus["again"] = sense_object(world, word, CONDITIONS["clear"], rng)
    if not model.think_turn("what is it ?", raw_stimuli={0: stimulus}, reset=True).asked:
        return False
    told = [
        format_grounded_response(word, a, expected_action_attributes(CONCEPT_SPECS[word], a, max_k=2))
        for a in sorted(actions)
    ]
    model.hear_answer(" ".join([f"it is a {word} .", *told]))
    return True


def run_seed(seed: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        model = pretrain_neurogenesis_gpt(
            checkpoint_dir=tmp, seed=seed, reuse_sensory_checkpoint=False, verbose=False
        )["model"]
    old_q = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=2)
    new_q = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=4)
    out: Dict[str, Any] = {"seed": seed}
    for c in SENSES_USED:
        out[f"known_{c}"] = ask(model, old_q, c, seed)
        out[f"new_{c}"] = {"asks": ask(model, new_q, c, seed)["asks"]}
    out["known_clear_never_asking"] = ask(model, old_q, "clear", seed, twice=False)

    rng = np.random.default_rng(seed + 85_000)
    told = {w: {a for a in rng.permutation(_actions_for(w))[: len(_actions_for(w)) // 2]} for w in NOVEL_CONCEPTS}
    out["learning"] = {"asked_first": float(np.mean([answer_about(model, w, told[w], seed) for w in NOVEL_CONCEPTS]))}
    for c in SENSES_USED:
        out[f"known_after_{c}"] = ask(model, old_q, c, seed)
        out[f"new_after_{c}"] = ask(model, new_q, c, seed)
    out["new_after_clear_told"] = ask(model, [q for q in new_q if q.action_mode in told[q.target_noun]], "clear", seed)
    out["new_after_clear_untold"] = ask(model, [q for q in new_q if q.action_mode not in told[q.target_noun]], "clear", seed)
    return out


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
        print(f"{section:26s} " + "  ".join(f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}" for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
