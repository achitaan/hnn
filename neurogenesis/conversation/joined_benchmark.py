"""
What does each language skill add to the joined brain, and what does it cost the others?

One brain per seed learns every skill (`benchmark.joined_brain`). Then each is switched off in turn,
and the brain takes all the tests the skills were built with:

  language test    practice items (`language_test`); its locked items are only for `language_test.run --final`
  conversations    ten turns in unheard wordings (`benchmark`)
  word forms       "are the apples cold ?" (`word_forms.talk_benchmark`)
  events           who did what to whom (`events_benchmark`)

Seeds follow `fair_benchmark`: tune on DEV_SEEDS. `--final` uses FINAL_SEEDS and the FINAL wordings of
the last three tests, and leaves the language test out. Every one of those sets had been used
for reporting by the skill's own benchmark before, so they are held out from lessons, not unseen by people.

    python3 -m neurogenesis.conversation.joined_benchmark            # raises brains first (half an hour each), then about 40 min on 4 cores
    python3 -m neurogenesis.conversation.joined_benchmark --final --skills none --out results/joined_language_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.conversation import events_benchmark
from neurogenesis.conversation.benchmark import evaluate as hold_conversations, joined_brain, talker
from neurogenesis.conversation.conversation import Conversation
from neurogenesis.language_test.items import dev_items
from neurogenesis.language_test.models import Joined
from neurogenesis.language_test.scoring import evaluate as take_language_test
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.word_forms import talk_benchmark as forms_benchmark

# Where each skill sits; without it the brain does what it did before
SKILLS: Dict[str, Tuple[str, ...]] = {
    "word forms": ("listener", "forms"), "events": ("events",), "word kinds": ("listener", "word_kinds"), "dictionary": ("words",),
    "own sentences": ("speaker",), "said together": ("together",), "word order": ("order",),
}


def without(talk: Conversation, skill: str) -> Conversation:
    talk = copy.deepcopy(talk)
    if skill != "none":
        *path, last = SKILLS[skill]
        setattr(getattr(talk, path[0]) if path else talk, last, None)
    return talk


def who_did_what(talk: Conversation, seed: int, which: str) -> Dict[str, float]:
    right: Dict[str, List[bool]] = {}
    for c in events_benchmark.conversations(seed, events_benchmark.WORDINGS[which]):
        if c["kind"] == "ordinary":
            continue
        talk.start_over()
        said = [talk.say(s).text for s in [*c["told"], c["asked"]]][-1].split()
        right.setdefault(c["kind"], []).append(c["right"] in said and not set(c["wrong"]) & set(said))
    return {"every question": float(np.mean([x for v in right.values() for x in v])), **{k: float(np.mean(v)) for k, v in right.items()}}


def measure(talk: Conversation, seed: int, final: bool, n: int) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    if not final:
        test = take_language_test(Joined(copy.deepcopy(talk)), dev_items())
        out["language test"] = {"overall": test["overall"], **test["sections"], **test["parts"]}
    for wordings in ("final", "final_2") if final else ("dev", "second", "third", "talk"):
        out[f"conversations, {wordings}"] = hold_conversations(talker(talk), seed, wordings, n)
    forms = forms_benchmark
    out["word forms"] = forms.ask(talk, seed, forms.FINAL if final else {k: forms.DEV[k] + forms.SECOND[k] + forms.THIRD[k] for k in forms.DEV}, n)
    out["events"] = who_did_what(copy.deepcopy(talk), seed, "final" if final else "dev")
    return out


def run_job(job: Tuple[int, List[str], bool, int, str]) -> Dict[str, Any]:
    seed, skills, final, n, folder = job
    talk = joined_brain(seed, Path(folder))
    return {"seed": seed, **{skill: measure(without(talk, skill), seed, final, n) for skill in skills}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--skills", nargs="+", choices=("none", *SKILLS), default=["none", *SKILLS], help="which to switch off, one at a time")
    ap.add_argument("--conversations", type=int, default=30, help="per brain and set of wordings")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, [(s, args.skills, args.final, args.conversations, args.brains) for s in seeds]))
    summary = {
        skill: {test: {k: [round(float(f([r[skill][test][k] for r in rows if k in r[skill][test]])), 4) for f in (np.mean, np.std)] for k in scores}
                for test, scores in rows[0][skill].items()} for skill in args.skills}
    print(f"{'switched off:':44s}" + "".join(f"{skill:>15s}" for skill in args.skills))
    for test, scores in summary[args.skills[0]].items():
        for k in scores:
            print(f"{test + ', ' + k:44s}" + "".join(f"{100 * summary[skill][test][k][0]:15.1f}" for skill in args.skills))
    if args.out:
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
