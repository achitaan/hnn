"""Compact run.py reports without averaging unrelated workloads or devices."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(rows, methods, key, ordered):
    eligible = [m for m in methods if not ordered or "_active" in m]
    winners = Counter(min(eligible, key=lambda m: case["results"][m][key]) for _, case in rows)
    return dict(sorted(winners.items()))


def reduce_report(raw):
    rows = [(g, c) for g in raw["graphs"] for c in g["cases"]]
    methods = list(rows[0][1]["results"])
    gpu = [m for m in methods if m.startswith("gpu_")]
    numerical = {}
    for method in methods:
        checks = [c["results"][method] for _, c in rows]
        numerical[method] = {
            "changed_outputs": sum(r["changed_vs_ordered_fp32"] for r in checks),
            "max_abs_vs_fp64": max(r["max_abs_vs_fp64"] for r in checks),
            "max_abs_vs_ordered_fp32": max(r["max_abs_vs_ordered_fp32"] for r in checks),
            "threshold_1_flips": sum(r["threshold_1_flips"] for r in checks),
            "changed_gpu_repeats": sum(r.get("changed_repeats", 0) for r in checks),
        }
        if "_active" in method and (numerical[method]["changed_outputs"] or
                                    numerical[method]["changed_gpu_repeats"]):
            raise ValueError(f"{method} did not preserve ordered sums")

    by = defaultdict(list)
    cases = []
    for g, c in rows:
        n, b, a = g["n"], c["batch"], c["active"]
        density = g["density"]
        activity = "one" if a == 1 else f"{a / n:g}"
        for group in ("all", f"n={n}", f"batch={b}", f"activity={activity}",
                      f"density={density:g}", g["pattern"]):
            by[group].append((g, c))
        results = c["results"]
        cases.append({
            "n": n, "pattern": g["pattern"], "fan_in": g["fan_in"],
            "batch": b, "active": a, "active_edges": c["active_edges"],
            "resident_us": [round(results[m]["median_us"], 4) for m in methods],
            "host_us": [round(results[m]["estimated_host_us"], 4) for m in methods],
            "gpu_setup_us": [round(results[m]["setup_us"], 2) for m in gpu],
        })

    summary = {}
    for group, subset in by.items():
        table = summary[group] = {"cases": len(subset)}
        for label, key in (("resident", "median_us"), ("host", "estimated_host_us")):
            for ordered in (False, True):
                winners = summarize(subset, methods, key, ordered)
                name = label + ("_ordered" if ordered else "")
                if group == "all":
                    table[name + "_winners"] = winners
                if gpu:
                    table[name + "_gpu_wins"] = sum(winners.get(m, 0) for m in gpu)
        if group in ("random", "blocked"):
            for device in (("cpu", "gpu") if gpu else ("cpu",)):
                ratios = [c["results"][device + "_csr"]["median_us"] /
                          c["results"][device + "_bsr"]["median_us"] for _, c in subset]
                table[device + "_median_csr_over_bsr"] = round(median(ratios), 4)
                table[device + "_bsr_wins"] = sum(r > 1 for r in ratios)

    return {
        **{k: v for k, v in raw.items() if k != "graphs"},
        "methods": methods, "gpu_setup_methods": gpu, "summary": summary,
        "outputs_per_method": sum(g["n"] * c["batch"] for g, c in rows),
        "numerical": numerical,
        "graphs": [{k: v for k, v in g.items() if k != "cases"} for g in raw["graphs"]],
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compact = reduce_report(json.loads(args.input.read_text()))
    print(json.dumps(compact["summary"], indent=2))
    # Keep the report diffable, with one full set of timings per line.
    cases = compact.pop("cases")
    header = json.dumps(compact, indent=2, allow_nan=False).rstrip()[:-2]
    lines = ",\n".join("    " + json.dumps(case, allow_nan=False) for case in cases)
    args.output.write_text(header + ',\n  "cases": [\n' + lines + "\n  ]\n}\n")


if __name__ == "__main__":
    main()
