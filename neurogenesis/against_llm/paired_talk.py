"""Compare saved ten-day practice trials by question and by life.

Run python -m neurogenesis.against_llm.paired_talk from the repository root.
The archive groups the four sets of answers under the same history and
question list. Each bit string follows the order within one question type.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from neurogenesis.shared.scoring import paired


def compare(rows: list[dict], left: str, right: str) -> dict:
    """Positive differences favor left. Pair by life, never by individual question."""
    if len(rows) < 2 or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Need distinct paired lives")
    if any(left not in row["marks"] or right not in row["marks"] for row in rows):
        raise ValueError("Each life needs both sets of answers")
    kinds = rows[0]["marks"][left]
    if not kinds:
        raise ValueError("No questions")
    outcomes = {"00": "neither", "01": "right_only", "10": "left_only", "11": "both"}
    by_kind = {k: {"asked": 0, "both": 0, "left_only": 0, "right_only": 0, "neither": 0} for k in kinds}
    scores = {"equal_kinds": ([], []), "equal_questions": ([], [])}
    for row in rows:
        a, b = row["marks"][left], row["marks"][right]
        if a.keys() != kinds.keys() or b.keys() != kinds.keys():
            raise ValueError("Question types differ")
        for k in kinds:
            x, y = a[k], b[k]
            if not x or len(x) != len(kinds[k]) or len(x) != len(y) or set(x + y) - {"0", "1"}:
                raise ValueError(f"Invalid or unmatched marks for {k}")
            counts = by_kind[k]
            counts["asked"] += len(x)
            for i, j in zip(x, y, strict=True):
                counts[outcomes[i + j]] += 1
        for i, answers in enumerate((a, b)):
            scores["equal_kinds"][i].append(mean(s.count("1") / len(s) for s in answers.values()))
            all_marks = "".join(answers.values())
            scores["equal_questions"][i].append(all_marks.count("1") / len(all_marks))
    overall = {key: sum(c[key] for c in by_kind.values()) for key in next(iter(by_kind.values()))}
    return {
        "total": overall,
        "by_kind": by_kind,
        **{key: {"left": mean(x), "right": mean(y), "difference": paired(x, y)._asdict()}
           for key, (x, y) in scores.items()},
    }


if __name__ == "__main__":
    data = json.loads(Path("results/talk_replay_dev.json").read_text())
    print(json.dumps({
        wording: {model: compare(rows, "updated", model) for model in rows[0]["marks"] if model != "updated"}
        for wording, rows in data["sets"].items()
    }, indent=2))
