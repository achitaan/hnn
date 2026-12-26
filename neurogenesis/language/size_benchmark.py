"""
Does a larger sentence circuit judge English better, and does it need more to hear for that?

Each brain is new, as in `grammar_benchmark`: it hears real sentences said to children, sorts the words into kinds, and
learns what to expect next (`listener.raise_listener`). What changes is how large it may grow (`size` sets cue slots
and the common-word limits) and how many sentences it hears.

It then judges the sentence pairs of the shared language test (vocabulary and grammar; it says nothing, so the rest
would only be chance) and real unheard sentences against the same with two neighbours swapped.

Also reported per brain: synapses in use (cue neurons that have a word or phrase, times things expected), all synapses
made, minutes to raise, and the most memory the process took. Use a fresh --dir to measure time and memory anew.

Seeds follow `fair_benchmark`. Tune on DEV_SEEDS with the practice items. `--final` takes the locked final items on
FINAL_SEEDS and is recorded in the ledger once per size.

    python3 -m neurogenesis.language.size_benchmark --sizes 1 2 5 10 --heard 100000 --dir /tmp/grammar-sizes
    python3 -m neurogenesis.language.size_benchmark --sizes 1 5 --heard 300000 --final --out results/grammar_sizes_final.json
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

from neurogenesis.language import corpus
from neurogenesis.language.grammar import SentenceCircuit
from neurogenesis.language.listener import HEARD, HEARD_FOR_KINDS, GrammarEar, raise_listener
from neurogenesis.language_test import lock
from neurogenesis.language_test.items import Pair, dev_items
from neurogenesis.language_test.run import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.language_test.scoring import evaluate
from neurogenesis.shared.scoring import paired

N_SWAPPED = 600
Job = Tuple[int, float, int]       # seed, size, sentences heard


def _size_id(size: float) -> str:
    return str(float(size)).removesuffix(".0")


def _name(size: float, heard: int) -> str:
    count = f"{heard // 1000}k" if heard % 1000 == 0 else str(heard)
    return f"size {_size_id(size)}, {count} heard"


def _raised(job: Job, folder: Path) -> Tuple[SentenceCircuit, Dict[str, float]]:
    seed, size, heard = job
    path = folder / f"order-{seed}-x{_size_id(size)}-{heard}.npz"
    facts = path.with_suffix(".json")
    if path.exists() and facts.exists():
        return SentenceCircuit.load(path), json.loads(facts.read_text())
    start = time.time()
    circuit = raise_listener(seed, heard, size=size, save=str(path))
    e = circuit.expecting
    out = {"synapses_used": len(e.cues) * len(e.things), "synapses_made": int(len(e.net.syn_weight)), "cue_neurons": len(e.cues),
           "things_expected": len(e.things), "minutes_to_raise": (time.time() - start) / 60,
           "most_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    facts.write_text(json.dumps(out))
    return circuit, out


def run_job(job: Job, folder: Path, final: bool) -> Dict[str, Any]:
    seed, size, heard = job
    circuit, facts = _raised(job, folder)
    items = [x for x in (lock.final_items() if final else dev_items()) if isinstance(x, Pair)]
    scores = evaluate(GrammarEar(circuit), items)
    unheard = corpus.split_childes(seed, max(heard, HEARD_FOR_KINDS))[1][:N_SWAPPED]
    rng = np.random.default_rng(seed)
    swapped = float(circuit.prefers([(u, corpus.swapped(u, rng)) for u in unheard]).mean())
    row = {"seed": seed, "size": size, "heard": heard, **facts, "grammar": scores["sections"]["grammar"],
           "vocabulary": scores["sections"]["vocabulary"], "parts": scores["parts"], "swapped": swapped}
    print(json.dumps({k: v for k, v in row.items() if k != "parts"}), flush=True)
    return row


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare sizes at the same exposure, and amounts heard at the same size."""
    by: Dict[Tuple[float, int], List[Dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: r["seed"]):
        by.setdefault((r["size"], r["heard"]), []).append(r)
    summary: Dict[str, Any] = {}
    fewest = min(r["heard"] for r in rows)
    metrics = ("grammar", "vocabulary", "swapped", "trigram", "synapses_used", "synapses_made", "minutes_to_raise", "most_memory_mb")
    for (size, heard), rs in by.items():
        s: Dict[str, Any] = {k: float(np.mean([r[k] for r in rs])) for k in metrics if k in rs[0]}
        if "parts" in rs[0]:
            s["parts"] = {p: float(np.mean([r["parts"][p] for r in rs])) for p in rs[0]["parts"]}
        if "trigram" in s and len(rs) >= 2:
            s["swapped against trigram"] = paired([r["swapped"] for r in rs], [r["trigram"] for r in rs])._asdict()
        for ref in ((1.0, heard), (size, fewest)):
            base = by.get(ref)
            if not base or base is rs or len(rs) < 2 or [r["seed"] for r in rs] != [r["seed"] for r in base]:
                continue
            for k in ("grammar", "swapped"):
                if k in s:
                    diff = paired([r[k] for r in rs], [r[k] for r in base])
                    s[f"{k} against {_name(*ref).removesuffix(' heard')}"] = diff._asdict()
        summary[_name(size, heard)] = s
    return summary


def _record(summary: Dict[str, Any], note: str) -> None:
    for name, s in summary.items():
        sections = {k: s[k] for k in ("grammar", "vocabulary")}
        result = {"overall": float(np.mean(list(sections.values()))), "sections": sections}
        lock.record_use(f"sentence circuit (pairs only), {name}", result, note)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=float, nargs="+", default=[1.0])
    ap.add_argument("--heard", type=int, nargs="+", default=[HEARD])
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--final", action="store_true", help="the locked final items on the final seeds; recorded in the ledger")
    ap.add_argument("--note", default="")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/grammar-sizes"))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS))
    if any(not np.isfinite(z) or z <= 0 for z in args.sizes) or min(args.heard) < 1:
        ap.error("sizes and sentence counts must be finite and positive")
    if any(len(set(v)) != len(v) for v in (seeds, args.sizes, args.heard)):
        ap.error("each seed, size and sentence count should appear only once")
    args.dir.mkdir(parents=True, exist_ok=True)
    corpus.childes()   # download before the workers start
    jobs = [(s, z, h) for z in args.sizes for h in args.heard for s in seeds]
    # the largest first, so that the pool ends at about the same time
    jobs.sort(key=lambda j: -j[1] * j[2])
    # ru_maxrss is a lifetime maximum. Each brain needs a fresh process.
    with Pool(min(len(jobs), args.workers or os.cpu_count() or 1), maxtasksperchild=1) as pool:
        rows = pool.map(partial(run_job, folder=args.dir, final=args.final), jobs, chunksize=1)
    summary = summarize(rows)
    for name in summary:
        print(f"{name:24s} grammar {100 * summary[name]['grammar']:5.1f}  swapped {100 * summary[name]['swapped']:5.1f}  "
              f"synapses {summary[name]['synapses_used'] / 1e6:5.2f}M  {summary[name]['minutes_to_raise']:5.0f} min  {summary[name]['most_memory_mb']:5.0f} MB", flush=True)
    if args.final:
        _record(summary, args.note)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"final": args.final, "seeds": list(seeds), "summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
