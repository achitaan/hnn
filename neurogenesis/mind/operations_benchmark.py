"""
Do learned word operations still help when the same brain learns other skills?

This development comparison uses the "together" and "operations" brains from
whole_brain_benchmark. As in mind.benchmark, both learn how events change things
when the other skills are taught. They share language resources but never a model.

Each seed reports one_talk_trials alongside its scores. Follow-ups about a
fetched object depend on a successful wish, so their counts can differ even
within a seed. The question about temperature also needs a clear hot or cold case.

Use an empty directory for a new run. Reuse it to repeat the tests on saved minds.
Add --directions-only to compare object choices across training stages instead.
Keep both the initial checkpoints and the saved minds for this test.

    python -m neurogenesis.mind.operations_benchmark --dir /tmp/operation-minds --workers 2 --out /tmp/talk.json
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import evaluate, follow_ups, joined_brain, talker
from neurogenesis.mind.benchmark import JOINED, get_mind, test_one_talk
from neurogenesis.mind.mind import Mind, learn_skills
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer import direction_benchmark as directions
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, choose_objects
from neurogenesis.transformer.operations_benchmark import INVENTED, combined, teach_invented
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.whole_brain_benchmark import raise_brain
from neurogenesis.transformer.word_learning import build_word_lessons

WAYS = ("together", "operations")


def _check(model: SpikingCorticalTransformer, seed: int, way: str) -> None:
    if model.seed != seed or not model.learned_attention or (model.operations is not None) != (way == "operations"):
        raise ValueError(f"checkpoint does not match {way}, seed {seed}")
    if not (model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()):
        raise AssertionError(f"Dale's law violated for {way}, seed {seed}")


def prepare(folder: Path, seed: int, way: str) -> None:
    """Cache each stage for this pair. The .mind file is the last part that Mind.save writes."""
    saved = folder / way / "minds" / f"{seed}-{JOINED}.npz"
    if saved.with_suffix(".mind.npz").exists():
        return
    base = folder / str(seed) / f"{way}.npz"
    if not base.exists():
        base.parent.mkdir(parents=True, exist_ok=True)
        raise_brain(way, seed).save_checkpoint(base)
    # Reload both brains, even on the first run, so resuming uses the same state.
    model = SpikingCorticalTransformer.load_checkpoint(base)
    _check(model, seed, way)
    mind = Mind.of(joined_brain(seed, folder, model))
    learn_skills(mind, seed)
    saved.parent.mkdir(parents=True, exist_ok=True)
    mind.save(saved)


def run_job(job: Tuple[Path, int, str]) -> Dict[str, Any]:
    folder, seed, way = job
    prepare(folder, seed, way)
    mind = get_mind(seed, JOINED, folder / way)
    _check(mind.model, seed, way)
    # Keep raw questions out of the dialogue history. The mixed skill test
    # gives the mind new experiences, so that test must come last.
    model = copy.deepcopy(mind.model)
    trials: Dict[str, int] = {}
    scores = {
        "object choice": choose_objects(model, seed),
        "combined": combined(model, seed),
        "follow-ups": {"asked again": follow_ups(mind, seed, n=40)},
        "third": evaluate(talker(mind), seed, "third", 40),
        **test_one_talk(mind, seed, final=False, trial_counts=trials),
    }
    # A new object prompts the mind to ask a question. There is no user
    # request to route, so only the answer mark is meaningful here.
    scores["one_talk: right skill"].pop("mixed: asks what a new thing is", None)
    print(f"Finished {way}, seed {seed}", flush=True)
    return {"seed": seed, "way": way, "scores": scores, "one_talk_trials": trials}


def directions_job(job: Tuple[Path, int, str]) -> Dict[str, Any]:
    """Test the same raw attention choices before and after skill training.

    Each stage teaches the invented directions anew on a separate copy.
    For fixed word rules the two copies start with the same random draws,
    even if skill training consumed some. Neither stored model changes.
    """
    folder, seed, way = job
    prepare(folder, seed, way)
    items = directions.scenes(seed)
    train = build_reasoning_datasets(seed=seed)["train"]
    lessons = build_word_lessons(train, 300, seed + 2, kinds=("relation",), relation_phrases=INVENTED)
    scores: Dict[str, Dict[str, float]] = {}
    outcomes: Dict[str, Dict[str, np.ndarray]] = {}
    answers: Dict[str, Dict[str, np.ndarray]] = {}
    lesson_rng = None
    for stage in ("before", "after"):
        if stage == "before":
            model = SpikingCorticalTransformer.load_checkpoint(folder / str(seed) / f"{way}.npz")
        else:
            model = get_mind(seed, JOINED, folder / way).model
        _check(model, seed, way)
        if stage == "before" and way == "together":
            lesson_rng = copy.deepcopy(model.rng)
        outcomes[stage], answers[stage] = {}, {}
        for kind in ("direct", "twice", "invented"):
            probe = teach_invented(model, lessons, rng=lesson_rng) if kind == "invented" else model
            result = directions.score(directions.ask(probe), items, kind, outcomes=outcomes[stage], answers=answers[stage])
            _check(probe, seed, way)
            scores.setdefault(kind, {})[stage] = result["accuracy"]
            scores[kind][stage + "_all_four"] = result["all_four"]
    matched = {}
    for kind in scores:
        matched[kind] = directions.paired_outcomes(outcomes["before"][kind], outcomes["after"][kind],
                                                    labels=("before", "after"))
        matched[kind]["changed_choices"] = int(np.count_nonzero(answers["before"][kind] != answers["after"][kind]))
    print(f"Finished directions for {way}, seed {seed}", flush=True)
    return {"seed": seed, "way": way, "scores": scores, "trials_per_condition": int(outcomes["before"]["direct"].size),
            "matched": matched}


def summarize(rows: Sequence[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    """Pair by seed, regardless of training order. Require complete measurements."""
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("need at least two distinct seeds, each used once")
    index = {(r["way"], r["seed"]): r["scores"] for r in rows}
    if len(index) != len(rows) or set(index) != {(w, s) for w in WAYS for s in seeds}:
        raise ValueError("expected one score per condition and seed")
    first = next(iter(index.values()))
    keys = {section: set(scores) for section, scores in first.items()}
    if any({section: set(scores) for section, scores in row.items()} != keys for row in index.values()):
        raise ValueError("measurements differ across conditions or seeds")
    summary: Dict[str, Any] = {}
    for section, scores in first.items():
        summary[section] = {}
        for key in scores:
            values = {w: [index[w, s][section][key] for s in seeds] for w in WAYS}
            row = {w: float(np.mean(v)) for w, v in values.items()}
            change = paired(values["operations"], values["together"])
            summary[section][key] = {**row, "operations_minus_together": change._asdict()}
    return summary


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, type=Path, help="experiment directory for shared resources and both sets of minds")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--directions-only", action="store_true", help="compare raw directional attention before and after training other skills")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("workers must be positive")
    jobs = [(args.dir, seed, way) for way in WAYS for seed in DEV_SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(directions_job if args.directions_only else run_job, jobs))
    report = {"seeds": list(DEV_SEEDS), "final": False, "summary": summarize(rows, DEV_SEEDS), "per_seed": rows}
    if args.directions_only:
        report["invented_lessons"] = "Both fixed-rule copies start with the pre-skill random stream for their seed."
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
