import pytest

from neurogenesis.transformer.fair_benchmark import DEV_SEEDS
from neurogenesis.transformer.paired_models import compare


def reports():
    spiking, ordinary = [], []
    for s in DEV_SEEDS:
        value = s / 10
        for kind in ("together", "operations"):
            score = value + (0.1 if kind == "operations" else 0.0)
            spiking.append({"seed": s, "brain": kind, "told": {"n": 30, "right": score},
                            "untold": {"n": 60, "right": score}, "answered_plain": {"old": score, "asked_first": 1},
                            "answered_busy_film": {"old": score}})
        ordinary.append({"seed": s, "told": {"n": 30, "right": value}, "untold": {"right": value},
                         "untold_hinted": {"right": value + 0.2}, "answered_busy_film_rehearsing": {"old": value},
                         "answered_plain_rehearsing": {"old": value, "old_before_right": 1},
                         "answered_plain_current_target": {"old": 0, "old_before_right": 1}})
    return ({"seeds": DEV_SEEDS, "per_seed": spiking},
            {"seeds": DEV_SEEDS[::-1], "per_seed": ordinary[::-1]})


def test_saved_results_use_exact_pairs_even_with_rows_in_reverse_order():
    out = compare(*reports())
    side = out["operations minus ordinary"]
    assert side["told"]["right"]["difference"] == pytest.approx(dict(mean=0.1, low=0.1, high=0.1))
    assert side["untold_hinted"]["right"]["difference"]["mean"] == pytest.approx(-0.1)
    assert set(side["answered_plain_rehearsing"]) == {"old"}
    assert out["operations minus together"]["told"]["right"]["difference"]["mean"] == pytest.approx(0.1)
    assert out["rehearsing minus current_target"]["old"]["difference"]["mean"] == pytest.approx(0.25)


@pytest.mark.parametrize("bad", ["short", "duplicate", "counts", "historical", "nonfinite", "missing", "different", "condition", "final"])
def test_incompatible_runs_cannot_produce_intervals(bad):
    spiking, ordinary = reports()
    row = ordinary["per_seed"][0]
    if bad == "short":
        ordinary["per_seed"].pop()
    if bad == "duplicate":
        spiking["per_seed"].append(spiking["per_seed"][0])
    if bad == "counts":
        row["told"]["n"] += 1
    if bad == "historical":
        row.pop("answered_plain_current_target")
    if bad == "nonfinite":
        row["told"]["right"] = float("nan")
    if bad == "missing":
        row["told"].pop("right")
    if bad == "different":
        for entry in ordinary["per_seed"]:
            entry["told"]["unexpected"] = 0
    if bad == "condition":
        for entry in spiking["per_seed"]:
            if entry["brain"] == "operations":
                entry.pop("told")
    if bad == "final":
        ordinary["final"] = True
    with pytest.raises(ValueError):
        compare(spiking, ordinary)
