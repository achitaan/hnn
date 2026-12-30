"""
Fair benchmark: fresh questions, several independently trained brains, and a
before/after measure of forgetting.

Why it exists next to the locked evaluators:
  - Individual failures of the seed-42 test set were used as tuning targets, so that
    set no longer measures generalisation.
  - A single training seed hides large run-to-run differences.
  - "Retention" after learning new objects only means something next to the score of
    the same questions *before* learning them.
  - A description depends only on the object and the action, and training describes almost
    every such combination. Fresh object *pairs* therefore mostly test memory of what the
    brain was told. The "untold" section withholds a quarter of the combinations from
    training at a time and asks only about those, so the words must come from the senses.

Seeds are split into DEV_SEEDS (use freely while tuning) and FINAL_SEEDS (only for
reporting a finished change). Every brain is trained from scratch, senses included,
and is asked only about object pairs that its own training never contained.

    python3 -m neurogenesis.transformer.fair_benchmark                # dev seeds
    python3 -m neurogenesis.transformer.fair_benchmark --final --size 2 --out results/fair_final_size2.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.curriculum import hear_episodes, pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import (
    _CONTRAST_SPECS,
    ReasoningEpisode,
    build_reasoning_datasets,
    concept_sensory_profile,
    expected_action_attributes,
    format_grounded_response,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.word_learning import ALL_KINDS, build_word_lessons
from neurogenesis.world.sensory_world import (
    CONCEPT_SPECS,
    CORE_CONCEPTS,
    NOVEL_CONCEPTS,
    EmbodiedWorld,
)

DEV_SEEDS: Tuple[int, ...] = (1, 2, 3, 4)
FINAL_SEEDS: Tuple[int, ...] = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008)

_QUERIES: Dict[str, str] = {
    "taste_bite": "i bite {ref} .",
    "touch_feel": "i touch {ref} .",
    "look_see": "i look at {ref} .",
    "listen_hear": "i listen to {ref} .",
    "safety_check": "is {ref} safe ?",
}


def _actions_for(concept: str) -> Tuple[str, ...]:
    if CONCEPT_SPECS[concept].category == "food":
        return ("taste_bite", "touch_feel", "look_see", "listen_hear")
    return ("touch_feel", "look_see", "listen_hear", "safety_check")


def build_fair_questions(
    train_seed: int, targets: Sequence[str], partners: Sequence[str], per_action: int = 3
) -> List[ReasoningEpisode]:
    """
    Balanced questions: every target object, every sensible action, `per_action`
    different partner/cue combinations. Pairs seen in training under `train_seed`
    and prompts from the locked seed-42 test sets are excluded.
    """
    seen_pairs: Set[Tuple[str, ...]] = set()
    for ep in build_reasoning_datasets(seed=train_seed)["train"]:
        ents = ep.scene_entities
        seen_pairs.update(
            tuple(sorted((a, b))) for i, a in enumerate(ents) for b in ents[i + 1:]
        )
    locked = build_reasoning_datasets(seed=42)
    used_prompts = {
        ep.prompt for key in ("test_unseen_pairs", "test_novel_continual") for ep in locked[key]
    }
    profiles = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in {*targets, *partners}}
    rng = np.random.default_rng(train_seed + 70_000)

    out: List[ReasoningEpisode] = []
    for target in targets:
        options = [
            (partner, cue, head)
            for partner in partners
            if partner != target and tuple(sorted((target, partner))) not in seen_pairs
            for cue, attr, head, gap in _CONTRAST_SPECS
            if profiles[target][attr] >= 0.55
            and profiles[target][attr] - profiles[partner][attr] >= gap
        ]
        for action in _actions_for(target):
            kept = 0
            for k in rng.permutation(len(options)):
                if kept >= per_action:
                    break
                partner, cue, head = options[int(k)]
                slot = int(rng.integers(0, 2))
                ents = (target, partner) if slot == 0 else (partner, target)
                prompt = (
                    f"i see a {ents[0]} next to a {ents[1]} . "
                    + _QUERIES[action].format(ref=f"the {cue} one")
                )
                if prompt in used_prompts:
                    continue
                used_prompts.add(prompt)
                kept += 1
                attrs = tuple(expected_action_attributes(CONCEPT_SPECS[target], action, max_k=2))
                out.append(
                    ReasoningEpisode(
                        episode_id=f"fair_{train_seed}_{len(out):04d}",
                        category=action,
                        prompt=prompt,
                        target_response=format_grounded_response(target, action, attrs),
                        scene_entities=ents,
                        target_slot=slot,
                        target_noun=target,
                        action_mode=action,
                        expected_attrs=attrs,
                        primary_head=head,
                    )
                )
    return out


def ask(model: SpikingCorticalTransformer, questions: Sequence[ReasoningEpisode]) -> Dict[str, Any]:
    """Score only the words the model actually says (never its internal state)."""
    rows = []
    for ep in questions:
        res = model.think_and_generate(ep.prompt)
        if res.simultaneous_count:
            raise AssertionError(f"simultaneous spikes on {ep.prompt!r}")
        rows.append(_score_generation(res.generated_text, res.generated_tokens, ep))
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "right_object": sum(r["entity_hit"] for r in rows) / n,
        "correct_description": sum(r["grounded_sentence_ok"] for r in rows) / n,
        "exact_wording": sum(r["exact_match"] for r in rows) / n,
        "contradiction": sum(r["hallucinated"] for r in rows) / n,
    }


def choose_objects(model: SpikingCorticalTransformer, seed: int, per_kind: int = 100) -> Dict[str, float]:
    """
    How often the brain attends the object that is meant, by kind of question, and how often
    it gets the act right; both again for sentences phrased in ways that lessons never use.
    """
    train = build_reasoning_datasets(seed=seed)["train"]
    hits: Dict[str, List[bool]] = {k: [] for k in (*ALL_KINDS, "act", "new_phrasing_object", "new_phrasing_act")}
    for new in (False, True):
        questions = build_word_lessons(
            train, per_kind * len(ALL_KINDS), seed, held_out=True, new_phrasing=new
        )
        for q in questions:
            if q.previous_slot is None:
                res = model.think_and_generate(q.prompt, max_gen_tokens=1)
            else:
                scene = f"i see a {' , a '.join(q.scene)} . i look at the {q.scene[q.previous_slot]} ."
                first = model.think_turn(scene, max_gen_tokens=1, reset=True)
                if first.simultaneous_count:
                    raise AssertionError(f"simultaneous spikes on {scene!r}")
                res = model.think_turn(f"{q.question} .", max_gen_tokens=1)
            if res.simultaneous_count:
                raise AssertionError(f"simultaneous spikes on {q.prompt!r}")
            hits["new_phrasing_object" if new else q.kind].append(res.attended_slot == q.target_slot)
            hits["new_phrasing_act" if new else "act"].append(res.action_mode == q.action)
    model.reset_working_memory()
    return {k: float(np.mean(v)) for k, v in hits.items()}


def name_from_senses(
    brain: NeuroGenesisBrain, concepts: Sequence[str], seed: int, views: int = 4
) -> Dict[str, float]:
    """Name objects from noisy sensations, with no words given."""
    world = EmbodiedWorld(seed=seed + 90_000)
    hits = {"all_senses": 0, "vision_only": 0, "touch_taste": 0}
    for c in concepts:
        for _ in range(views):
            s = world.sample(c, variation=0.9, sensory_noise=0.04)
            for key, kw in (
                ("all_senses", dict(image=s.image, touch=s.touch, taste=s.taste, sound=s.sound)),
                ("vision_only", dict(image=s.image)),
                ("touch_taste", dict(touch=s.touch, taste=s.taste)),
            ):
                nouns = brain.perceive(**kw).predicted_nouns
                hits[key] += bool(nouns) and nouns[0][0] == c
    n = max(1, len(concepts) * views)
    return {k: v / n for k, v in hits.items()}


def evaluate_forgetting(
    model: SpikingCorticalTransformer, seed: int, several_views: bool = False, describe_new: bool = True
) -> Dict[str, Any]:
    """
    Same questions about the 24 original objects before and after learning 6 new ones. With
    `describe_new`, each new object is also described, for half of the actions, as it is met.
    `new_told` and `new_untold` cover the same questions either way.
    """
    old_q = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS)
    new_q = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS)
    learner = copy.deepcopy(model)
    out: Dict[str, Any] = {
        "old_before": ask(learner, old_q),
        "old_naming_before": name_from_senses(learner.sensory_brain, CORE_CONCEPTS, seed),
    }
    told = {}
    rng = np.random.default_rng(seed + 85_000)
    for word in NOVEL_CONCEPTS:
        # While meeting the object, hear it described for a random half of the actions.
        actions = _actions_for(word)
        told[word] = {actions[int(i)] for i in rng.permutation(len(actions))[: len(actions) // 2]}
        sentences = [
            format_grounded_response(word, a, expected_action_attributes(CONCEPT_SPECS[word], a, max_k=2))
            for a in actions if a in told[word]
        ] if describe_new else []
        learner.teach_concept_online(word, n_exposures=6, several_views=several_views, descriptions=sentences)
    out["old_after"] = ask(learner, old_q)
    out["old_naming_after"] = name_from_senses(learner.sensory_brain, CORE_CONCEPTS, seed)
    out["new_after"] = ask(learner, new_q)
    out["new_told"] = ask(learner, [q for q in new_q if q.action_mode in told[q.target_noun]])
    out["new_untold"] = ask(learner, [q for q in new_q if q.action_mode not in told[q.target_noun]])
    out["new_naming_after"] = name_from_senses(learner.sensory_brain, NOVEL_CONCEPTS, seed)
    out["dales_law"] = bool(
        learner.cortex.verify_dales_law() and learner.sensory_brain.net.verify_dales_law()
    )
    return out


def withheld_folds(seed: int, folds: int = 4) -> List[Set[Tuple[str, str]]]:
    """Splits every sensible object/action combination into parts, each to be left untold once."""
    combos = [(c, a) for c in CORE_CONCEPTS for a in _actions_for(c)]
    order = np.random.default_rng(seed + 80_000).permutation(len(combos))
    return [{combos[int(i)] for i in order[fold::folds]} for fold in range(folds)]


def untold_learners(
    model: SpikingCorticalTransformer, seed: int, folds: int = 4
) -> Iterator[Tuple[SpikingCorticalTransformer, Set[Tuple[str, str]]]]:
    """
    Brains with the same senses whose speaking cortex was never told about some object/action
    combinations, which are returned with each; over all folds each combination is withheld once.
    """
    episodes = build_reasoning_datasets(seed=seed)["train"]
    for withheld in withheld_folds(seed, folds):
        told = [ep for ep in episodes if (ep.target_noun, ep.action_mode) not in withheld]
        learner = SpikingCorticalTransformer(
            sensory_brain=copy.deepcopy(model.sensory_brain), seed=seed,
            learned_attention=model.learned_attention, learned_operations=model.operations is not None,
        )
        if model.learned_attention:  # keep what the brain learned from pointing
            words = "HEARD_WORD->MEANING"
            learner.cortex.syn_weight[learner.cortex.groups[words].slice] = model.cortex.syn_weight[model.cortex.groups[words].slice]
            learner.heard_words = dict(model.heard_words)
            learner.operations = copy.deepcopy(model.operations)
        hear_episodes(learner, told)
        learner.consolidate_sleep(told, n_replay=36)
        yield learner, withheld


def describe_untold(
    model: SpikingCorticalTransformer, seed: int, folds: int = 4,
    score: Optional[Callable[[SpikingCorticalTransformer, Sequence[ReasoningEpisode]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Descriptions of object/action combinations the brain was never told about.
    `score` asks the questions and marks the answers (by default `ask`).
    """
    questions = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS)
    parts = [
        (score or ask)(learner, [q for q in questions if (q.target_noun, q.action_mode) in withheld])
        for learner, withheld in untold_learners(model, seed, folds)
    ]
    n = sum(p["n"] for p in parts)
    return {"n": n, **{k: sum(p[k] * p["n"] for p in parts) / n for k in parts[0] if k != "n"}}


def run_seed(
    seed: int, size: int = 1, learned_attention: bool = False, several_views: bool = False,
    describe_new: bool = True,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        model = pretrain_neurogenesis_gpt(
            checkpoint_dir=tmp, seed=seed, size=size, learned_attention=learned_attention,
            reuse_sensory_checkpoint=False, verbose=False
        )["model"]
    return {
        "seed": seed, "object_choice": choose_objects(model, seed),
        **evaluate_forgetting(model, seed, several_views, describe_new), "old_untold": describe_untold(model, seed),
    }


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for section, first in rows[0].items():
        if not isinstance(first, dict):
            continue
        out[section] = {}
        for metric in first:
            if metric == "n":
                continue
            v = np.array([r[section][metric] for r in rows], dtype=np.float64)
            out[section][metric] = {
                "mean": round(float(v.mean()), 4),
                "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
                "min": round(float(v.min()), 4),
                "max": round(float(v.max()), 4),
            }
    return out


def run_fair_benchmark(
    seeds: Sequence[int] = DEV_SEEDS, size: int = 1, workers: Optional[int] = None,
    learned_attention: bool = False, several_views: bool = False, describe_new: bool = True,
) -> Dict[str, Any]:
    n_workers = workers or min(len(seeds), os.cpu_count() or 1)
    if n_workers > 1:
        with ProcessPoolExecutor(n_workers) as pool:
            n = len(seeds)
            rows = list(pool.map(
                run_seed, seeds, [size] * n, [learned_attention] * n, [several_views] * n, [describe_new] * n
            ))
    else:
        rows = [run_seed(s, size, learned_attention, several_views, describe_new) for s in seeds]
    return {
        "seeds": list(seeds), "size": size, "learned_attention": learned_attention,
        "several_views": several_views, "describe_new": describe_new,
        "summary": summarize(rows), "per_seed": rows,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--size", type=int, default=1, help="how many times larger the sensory brain is")
    ap.add_argument("--learned-attention", action="store_true")
    ap.add_argument("--several-views", action="store_true", help="show each new object from several angles")
    ap.add_argument("--silent-new", action="store_true", help="do not describe new objects while teaching them")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    report = run_fair_benchmark(
        seeds, args.size, args.workers, args.learned_attention, args.several_views, not args.silent_new
    )
    print(f"Brains trained from scratch: {len(seeds)} (seeds {list(seeds)}, size {args.size})")
    for section, metrics in report["summary"].items():
        line = "  ".join(f"{m} {100*s['mean']:.1f}±{100*s['std']:.1f}" for m, s in metrics.items())
        print(f"{section:18s} {line}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
