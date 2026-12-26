"""Verify paired engine measurements and keep one row per workload and run.

Pass bench.py or scaling.py (--scaling) JSON files for one pair of libraries. Each file is one run.
Wall and CPU times are medians per network in microseconds. Speedups are
medians of paired ratios, so the displayed time ratio can differ slightly.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median


PARAMETERS = ("neurons", "fanout", "activity", "weak", "pattern", "learning", "batch", "reuse")
MEASURES = ("workers", "external_events", "final_spikes", "final_synaptic_ops", "changed_weights")


TIMES = ("baseline_wall_us", "candidate_wall_us", "wall_speedup",
         "baseline_cpu_us", "candidate_cpu_us", "cpu_speedup")


def timings(row, repeats, calls):
    if repeats <= 0 or calls <= 0:
        raise ValueError("Use positive repeat and call counts")
    values = []
    for clock in ("wall", "cpu"):
        a, b = (row[k][clock + "_ns"] for k in ("baseline", "candidate"))
        if not all(len(t) == repeats and all(math.isfinite(v) and v > 0 for v in t) for t in (a, b)):
            raise ValueError("Incomplete timing pair")
        speedup = median(x / y for x, y in zip(a, b))
        if speedup != row[clock + "_speedup"]:
            raise ValueError("Reported speedup does not match the pairs")
        values.extend([round(median(t) / (1000 * calls), 4) for t in (a, b)])
        values.append(round(speedup, 5))
    return values


def reduce_reports(reports):
    signatures = {}
    runs = []
    libraries = None
    for data in reports:
        if libraries is None:
            libraries = data["libraries"]
        elif data["libraries"] != libraries:
            raise ValueError("Use the same pair of binaries for all runs")
        run = {k: v for k, v in data.items() if k not in ("rows", "libraries")}
        rows = data["rows"]
        if not rows:
            raise ValueError("Missing measurements")
        serial = {}
        seen = set()
        cases = []
        for row in rows:
            key = tuple(row[k] for k in PARAMETERS)
            identity = (key, row["workers"])
            if identity in seen or not 1 <= row["workers"] <= row["batch"]:
                raise ValueError("Duplicate workload or invalid worker count")
            seen.add(identity)
            trial = (data["seed"], data["bursts"], data["iterations"], *key)
            # Workers, CPU model and allocation may differ. These quantities cannot.
            state = (row["digest"], *(row[k] for k in MEASURES[1:]))
            if signatures.setdefault(trial, state) != state:
                raise ValueError("Different result for the same network and inputs")
            if row["workers"] == 1:
                serial[key] = median(row["candidate"]["wall_ns"])
        for row in rows:
            key = tuple(row[k] for k in PARAMETERS)
            measured = timings(row, data["repeats"], data["iterations"] * row["batch"])
            scale = (round(serial[key] / median(row["candidate"]["wall_ns"]), 5)
                     if key in serial else None)
            cases.append([*key, *(row[k] for k in MEASURES), *measured, scale, row["digest"]])
        runs.append(dict(run, cases=cases))
    if not runs:
        raise ValueError("No input reports")
    columns = [*PARAMETERS, *MEASURES, *TIMES, "candidate_vs_one_worker", "trace_state_sha256"]
    return {"libraries": libraries, "columns": columns, "runs": runs}


def reduce_scaling(reports):
    parameters = ("mode", "neurons", "fan_in", "zeros", "layout", "calls")
    signatures = {}
    runs = []
    libraries = None
    for data in reports:
        if libraries is None:
            libraries = data["libraries"]
        elif libraries != data["libraries"]:
            raise ValueError("Use the same pair of binaries for all runs")
        cases = []
        seen = set()
        for row in data["rows"]:
            key = tuple(row[k] for k in parameters)
            if key in seen:
                raise ValueError("Duplicate scaling workload")
            seen.add(key)
            trial = (data["seed"], *key)
            state = (row["digest"], row["changed_weights"])
            if signatures.setdefault(trial, state) != state:
                raise ValueError("Different weights or thresholds across runs")
            measured = timings(row, data["repeats"], row["calls"])
            cases.append([*key, row["changed_weights"], *measured, row["digest"]])
        if not cases:
            raise ValueError("Missing measurements")
        run = {k: v for k, v in data.items() if k not in ("rows", "libraries")}
        runs.append(dict(run, cases=cases))
    if not runs:
        raise ValueError("No input reports")
    columns = [*parameters, "changed_weights", *TIMES, "weight_threshold_sha256"]
    return {"libraries": libraries, "columns": columns, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scaling", action="store_true", help="read scaling.py reports")
    args = parser.parse_args()
    reducer = reduce_scaling if args.scaling else reduce_reports
    report = reducer(json.loads(p.read_text()) for p in args.reports)
    # One line per workload for compact, diffable results.
    def compact(run):
        meta = {k: v for k, v in run.items() if k != "cases"}
        rows = ",\n".join("    " + json.dumps(row, allow_nan=False) for row in run["cases"])
        return "  " + json.dumps(meta, allow_nan=False)[:-1] + ', "cases": [\n' + rows + "\n  ]}"
    runs = ",\n".join(compact(r) for r in report.pop("runs"))
    args.output.write_text(json.dumps(report, indent=2)[:-2] + ',\n  "runs": [\n' + runs + "\n  ]\n}\n")


if __name__ == "__main__":
    main()
