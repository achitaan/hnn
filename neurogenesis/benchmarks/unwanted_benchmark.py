"""
Does the brain understand what is not wanted, in ways of saying it that no lesson uses?

Wishes it never heard, in the wordings of `conversation.held_out_not`: with something unwanted, with two
wanted qualities apart from each other, and with "not" or "never" though nothing is unwanted.

  brain           `GoalListener`
  words close by  the same lessons, but every word is judged only by its neighbours (the way until now)
  word spotting   takes every quality as wanted

"Told" replaces "not", "isnt", "never" and "no" by a word that it has only been told means "not".
Seeds follow `fair_benchmark`: tune on DEV_SEEDS (with the DEV wordings), report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.unwanted_benchmark --brains-dir /tmp/brains      # about 2 min
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from neurogenesis.benchmarks.acting_benchmark import get_brain
from neurogenesis.benchmarks.wishes_benchmark import same, wishes_in_words
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.conversation.goals import GoalListener, spot_words
from neurogenesis.conversation.held_out_not import DEV, FINAL
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, summarize
from neurogenesis.transformer.word_learning import NOT
from neurogenesis.world.home_world import Goal, split_wishes

PER_WORDING = 10
NEGATIONS = frozenset({"not", "isnt", "never", "no"})
TOLD = "zibble"


class CloseBy(GoalListener):
    IN_PLACES = 0


def run_seed(seed: int, folder: Path, final: bool) -> Dict[str, Any]:
    ear = learn_to_converse(get_brain(seed, folder), seed).listener
    known, unheard = split_wishes(seed)
    brains = {"brain": GoalListener(ear, seed), "words close by": CloseBy(ear, seed)}
    for listener in brains.values():
        listener.learn(known)
        if not listener.plays.net.verify_dales_law():
            raise AssertionError("Dale's law is broken")
    wordings = FINAL if final else DEV
    wishes = [w for way, templates in wordings.items()
              for w in wishes_in_words(unheard, {way: templates}, seed, PER_WORDING * len(templates))]
    # The spotter and the listeners must hear the same sentences
    heard: Dict[str, Callable[[str], Optional[Goal]]] = {
        **{name: listener.understand for name, listener in brains.items()},
        "word spotting": lambda s: spot_words(brains["brain"], s),
    }
    out: Dict[str, Any] = {"seed": seed}
    for name, understand in heard.items():
        right = [same(understand(s), g) for _, g, s in wishes]
        out[name] = {way: float(np.mean([r for r, (w, _, _) in zip(right, wishes) if w == way])) for way in wordings}
    each = out["wordings"] = {}
    for i, template in enumerate(wordings["avoid"]):
        some = [s for s in wishes if s[0] == "avoid"][i::len(wordings["avoid"])]
        each[template] = float(np.mean([same(brains["brain"].understand(s), g) for _, g, s in some]))

    negated = [(g, s) for w, g, s in wishes if w == "avoid" and NEGATIONS & set(s.split())]
    replaced = [(g, " ".join(TOLD if w in NEGATIONS else w for w in s.split())) for g, s in negated]
    out["told"] = {"said plainly": float(np.mean([same(brains["brain"].understand(s), g) for g, s in negated])),
                   "word never heard": float(np.mean([same(brains["brain"].understand(s), g) for g, s in replaced]))}
    ear.told(TOLD, NOT)
    out["told"]["word told"] = float(np.mean([same(brains["brain"].understand(s), g) for g, s in replaced]))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--brains-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains_dir, final=args.final), seeds))
    summary = summarize(rows)
    gains = {way: paired([r["brain"][way] for r in rows], [r["words close by"][way] for r in rows])._asdict()
             for way in rows[0]["brain"]}
    for section, metrics in summary.items():
        if section != "wordings":
            print(f"{section:16s}" + "  ".join(f"{m} {100*v['mean']:.1f}±{100*v['std']:.1f}" for m, v in metrics.items()))
    for template, v in summary["wordings"].items():
        print(f"  {100*v['mean']:5.0f}  {template}")
    print("against words close by:", {m: [round(100 * x, 1) for x in g.values()] for m, g in gains.items()})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "gains": gains, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
