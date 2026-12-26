"""
Does the loose listener (`gist.Gist`) understand free everyday English better when it is larger, or when it has more lessons?

Each brain is a raised one with every skill (`mind.benchmark`, --dir). Its loose listener is taught anew
(`readings.learn_gist`) in one of these ways, and then takes the free-talk test (`free_talk_benchmark`):

  lessons x N   N times today's lessons per kind of sentence (`readings.LISTENING`)
  wide          more cues per sentence: words two to five apart (not two to three), and runs of three words.
                The circuit then has more cue neurons, so more synapses, from the same lessons

Synapses are counted as cues with a neuron of their own times kinds; that is what grows.
Seeds follow `fair_benchmark`. Tune on DEV_SEEDS with the DEV wordings; `--final` takes FINAL_SEEDS and the
wordings that `free_talk_benchmark --final` takes by default.

    python3 -m neurogenesis.mind.gist_size_benchmark --dir /tmp/brains --ways 1 2 5 wide1 wide2
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.mind import gist as gist_module, readings
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.mind.free_talk_benchmark import IN_THE_END, MARKS, PER_INSTRUCTION, PER_WORDING, SETS, Scenes, examine, score
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS


class WideGist(gist_module.Gist):
    """The same listener with more cues per sentence."""
    FAR = 5       # words up to so many apart are paired as near

    def cues(self, words, shape=None, lost=frozenset(), around=None):
        shape = self.shape(words) if shape is None else shape
        out = super().cues(words, shape, lost, around)
        plain = [w for i, w in enumerate(shape) if i not in lost and w not in gist_module._STOPS]
        out += [("near", a, b) for i, a in enumerate(plain) for b in plain[i + 4:i + self.FAR + 1]]
        out += [("three", a, b, c) for a, b, c in zip(plain, plain[1:], plain[2:])]
        return list(dict.fromkeys(out))


def _way(way: str) -> Tuple[float, bool]:
    wide = way.startswith("wide")
    times = float(way.removeprefix("wide"))
    if not np.isfinite(times) or round(readings.LISTENING * times) < 1:
        raise ValueError(f"{way!r} must specify at least one lesson")
    return times, wide


def run_job(job: Tuple[int, str], folder: Path, wordings: str) -> Dict[str, Any]:
    seed, way = job
    times, wide = _way(way)
    mind = get_mind(seed, JOINED, folder)
    start = time.time()
    readings.learn_gist(mind, seed, round(readings.LISTENING * times), gist_type=WideGist if wide else gist_module.Gist)
    minutes = (time.time() - start) / 60
    items = Scenes(seed, SETS[wordings][0]).items(SETS[wordings][1], PER_WORDING, PER_INSTRUCTION)
    rows = examine(mind, items)
    g = mind.gist
    out = {"seed": seed, "way": way, "cues": len(g.wants.cues), "synapses_used": len(g.wants.cues) * len(g.kinds),
           "synapses_made": int(len(g.wants.net.syn_weight)), "minutes_to_learn": minutes,
           "most_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "scores": score(rows)}
    print(json.dumps({k: v for k, v in out.items() if k != "scores"} | {"all": out["scores"]["= ALL"]}), flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"))
    ap.add_argument("--ways", nargs="+", default=["1", "2", "5", "wide1", "wide2"])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS))
    if len(set(seeds)) != len(seeds):
        ap.error("each seed should appear only once")
    try:
        ways = [_way(w) for w in args.ways]
    except ValueError as e:
        ap.error(str(e))
    if len(set(ways)) != len(ways):
        ap.error("each way should appear only once")
    wordings = "final_2" if args.final else "dev"
    jobs = sorted([(s, w) for w in args.ways for s in seeds], key=lambda j: -_way(j[1])[0])
    # Measure peak memory in a fresh process for every combination.
    with Pool(min(len(jobs), args.workers or os.cpu_count() or 1), maxtasksperchild=1) as pool:
        rows = pool.map(partial(run_job, folder=args.dir, wordings=wordings), jobs, chunksize=1)
    summary: Dict[str, Any] = {}
    base = sorted([r for r in rows if _way(r["way"]) == (1.0, False)], key=lambda r: r["seed"])
    for way in args.ways:
        rs = sorted([r for r in rows if r["way"] == way], key=lambda r: r["seed"])
        s = {k: float(np.mean([r[k] for r in rs])) for k in ("cues", "synapses_used", "minutes_to_learn", "most_memory_mb")}
        for group in ("= ALL", "= real people's words", "= made up"):
            s[group] = {m: float(np.mean([r["scores"][group][m] for r in rs])) for m in MARKS}
        if len(base) >= 2 and _way(way) != (1.0, False) and [r["seed"] for r in rs] == [r["seed"] for r in base]:
            for m in ("right", "wrong", IN_THE_END):
                s[f"against x1: {m}"] = paired([r["scores"]["= ALL"][m] for r in rs], [r["scores"]["= ALL"][m] for r in base])._asdict()
        summary[way] = s
        print(f"{way:8s} right {100 * s['= ALL']['right']:5.1f}  wrong {100 * s['= ALL']['wrong']:5.1f}  in the end {100 * s['= ALL'][IN_THE_END]:5.1f}  "
              f"synapses {s['synapses_used'] / 1e6:5.2f}M  {s['minutes_to_learn']:4.1f} min", flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"final": args.final, "wordings": wordings, "seeds": list(seeds), "summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
