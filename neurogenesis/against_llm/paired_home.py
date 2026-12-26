"""Recheck the home comparisons in docs/against_qwen.md from saved marks, without calling a model.

    python -m neurogenesis.against_llm.paired_home

Within each seed and kind, each shorter run covers a prefix of the same tasks
(see strange_home.shown_errands). Only use this for the archived runs with that
ordering. The last-three-days run lacks one whole kind in one home.
"""

from __future__ import annotations

import json
from pathlib import Path

from neurogenesis.shared.scoring import paired

MEASURING = {"measure", "gauge"}


def compare(left: dict, right: dict, kinds: set[str], count: int) -> dict:
    """Pair the same tasks, averaging each home's results before estimating uncertainty."""
    if left["part"] != "home" or right["part"] != "home" or left["words_of"] != right["words_of"]:
        raise ValueError("need home runs from the same version")
    a, b = left["marks"], right["marks"]
    if a.keys() != b.keys() or count < 1 or not kinds:
        raise ValueError("need matching homes and a positive number of errands")
    scores = [[], []]
    hits = [0, 0]
    missing = []
    n = 0
    for seed in sorted(a):
        shared = kinds & a[seed].keys() & b[seed].keys()
        if not shared:
            raise ValueError(f"no shared tasks for home {seed}")
        missing.extend((seed, k) for k in sorted(kinds - shared))
        n += count * len(shared)
        for i, marks in enumerate((a[seed], b[seed])):
            total = 0
            for k in shared:
                prefix = marks[k][:count]
                if len(prefix) != count or set(prefix) - {"0", "1"}:
                    raise ValueError(f"incomplete or invalid marks for home {seed}, kind {k}")
                total += prefix.count("1")
            hits[i] += total
            scores[i].append(total / (len(shared) * count))
    return {"asked": n, "right": hits, "missing": missing, "difference": paired(*scores)._asdict()}


def report(runs: list[dict]) -> dict:
    home = [r for r in runs if r["part"] == "home" and r["run"] == 1]
    by_name = {(r["who"], r["history"]): r for r in home}
    if len(by_name) != len(home):
        raise ValueError("ambiguous home runs")
    brain = by_name["brain", "all"]
    kinds = set(brain["by_kind"])
    results = {}
    for mode in ("thinking", "no thinking"):
        model = f"Qwen4-35B-A3B, full size, {mode}"
        whole = by_name[model, "all"]
        results[mode] = {
            "brain minus model": compare(brain, whole, kinds, 3),
            "measuring only": compare(brain, whole, MEASURING, 3),
            "other errands": compare(brain, whole, kinds - MEASURING, 3),
            "whole minus last three days": compare(whole, by_name[model, "last"], kinds, 1),
        }
    return results


if __name__ == "__main__":
    archive = Path("results/against_qwen_new_world.json")
    print(json.dumps(report(json.loads(archive.read_text())["runs"]), indent=2))
