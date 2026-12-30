"""Compare saved development runs without training again or importing JAX.

    python -m neurogenesis.transformer.paired_models

Differences are first minus second. Positive means more of a metric, including
contradictions. The unit of replication is a training seed, not a question.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS


def _rows(report: dict, brain: str | None = None) -> list[dict]:
    """An ordinary run can write a partial score file between seeds."""
    rows = [r for r in report["per_seed"] if r.get("brain") == brain]
    by_seed = {r["seed"]: r for r in rows}
    if (report.get("final") or sorted(report["seeds"]) != sorted(DEV_SEEDS)
            or len(rows) != len(by_seed) or set(by_seed) != set(DEV_SEEDS)):
        raise ValueError(f"need each development seed exactly once for {brain or 'ordinary'}")
    if any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError(f"inconsistent sections for {brain or 'ordinary'}")
    return [by_seed[s] for s in DEV_SEEDS]


def _compare(first: list[dict], second: list[dict], left: str, right: str) -> dict:
    """Require comparable sets of measurements and equal counts where recorded."""
    if left not in first[0] or right not in second[0]:
        raise ValueError(f"need scores for both {left} and {right}")
    a, b = [r[left] for r in first], [r[right] for r in second]
    if any(x.keys() != a[0].keys() for x in a) or any(x.keys() != b[0].keys() for x in b):
        raise ValueError(f"inconsistent measures for {left} and {right}")
    shared = a[0].keys() & b[0].keys()
    if "n" in shared and any(x["n"] != y["n"] for x, y in zip(a, b)):
        raise ValueError(f"question counts differ for {left} and {right}")
    # The brain records whether it asked. Only the ordinary report
    # includes a paired pre-lesson score for each practice schedule.
    extras = (a[0].keys() ^ b[0].keys()) - {"n"}
    if left in ("answered_plain", "answered_busy_film") and left != right:
        extras = {k for k in extras if k != "asked_first" and not k.startswith("old_before_")}
    if extras:
        raise ValueError(f"unmatched scores for {left} and {right}: {sorted(extras)}")
    if not shared - {"n"}:
        raise ValueError(f"no shared scores for {left} and {right}")
    result = {}
    for metric in sorted(shared - {"n"}):
        x, y = [r[metric] for r in a], [r[metric] for r in b]
        if any(not 0 <= v <= 1 for v in x + y):
            raise ValueError(f"expected a fraction for {metric}")
        result[metric] = {"first": mean(x), "second": mean(y), "difference": paired(x, y)._asdict()}
    return result


def compare(spiking: dict, ordinary: dict) -> dict:
    """Use per-seed scores throughout, never the rounded summary tables."""
    ops, listed = (_rows(spiking, name) for name in ("operations", "together"))
    model = _rows(ordinary)
    replay = "answered_plain_rehearsing"
    current = "answered_plain_current_target"
    if any(current not in row for row in model):
        raise ValueError("need the corrected ordinary benchmark with equal practice budgets")
    common = [k for k in ops[0] if isinstance(ops[0][k], dict)]
    if set(common) != {k for k in listed[0] if isinstance(listed[0][k], dict)}:
        raise ValueError("the two brain conditions must report the same sections")
    cross = {k: k for k in common if k in ("object_choice", "told", "untold") or k.startswith(("plain_", "busy_"))}
    # Hinting supplies the ordinary transformer with the action-specific
    # vocabulary available to the brain. Keep both versions visible.
    cross.update(untold_hinted="untold", answered_plain_rehearsing="answered_plain",
                 answered_busy_film_rehearsing="answered_busy_film")
    return {
        "seeds": list(DEV_SEEDS),
        "operations minus together": {k: _compare(ops, listed, k, k) for k in common},
        "operations minus ordinary": {k: _compare(ops, model, v, k) for k, v in cross.items()},
        "rehearsing minus current_target": _compare(model, model, replay, current),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--brain-results", type=Path, default=Path("results/whole_brain_dev.json"))
    ap.add_argument("--ordinary-results", type=Path, default=Path("results/ordinary_transformer_dev.json"))
    args = ap.parse_args()
    scores = compare(json.loads(args.brain_results.read_text()), json.loads(args.ordinary_results.read_text()))
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
