"""
Does the brain hear from the verb whether a thing is gone? "A goat ate the lemon" against "a goat licked the lemon".

Three things are in view, then somebody is said to do something to one of them. After the sentences in
GONE it has to answer that the thing is gone, after those in STILL_THERE it may say anything but that. Always
saying the same gives 50% for both together. "Unwatched" are the sentences whose verbs the brain never saw done,
so that only the rest of the sentence can help. Of a verb it does not know the brain may ask ("is the lemon
gone ?"). That is neither right nor wrong here, and counted by itself.

In the pairs of GONE_TWICE and STILL_THERE_TWICE the same unwatched verb comes twice. If the brain asks after the
first sentence it is told, and after the second it should know.

  with       the brain that watched everyday verbs (`outcomes`)
  without    the same lessons, but without having watched

Seeds follow `fair_benchmark`; the _FINAL sentences are only for reporting.

    python3 -m neurogenesis.conversation.outcomes_benchmark        # raises brains first, then 5 min per brain and column
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.benchmark import kinds_heard, raised_brain, talker
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.conversation.outcomes import EVERYDAY
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.more_verbs import all_forms
from neurogenesis.world.sensory_world import CORE_CONCEPTS

WATCHED = frozenset(w for v in EVERYDAY for w in all_forms(v).values())


def tell_apart(talk: Conversation, seed: int, final: bool, n: int = 3) -> Dict[str, Any]:
    """`n` scenes per sentence. Shares of right answers, and those of every sentence by itself."""
    sentences = {"gone": held_out.GONE_FINAL if final else held_out.GONE, "still there": held_out.STILL_THERE_FINAL if final else held_out.STILL_THERE}
    rng = np.random.default_rng(seed)
    each: Dict[str, float] = {}
    out: Dict[str, Any] = {}
    unwatched: List[float] = []
    asked: List[bool] = []
    for outcome, templates in sentences.items():
        for template in templates:
            right = []
            for _ in range(n):
                things = [str(x) for x in rng.choice(CORE_CONCEPTS, 3, replace=False)]
                say = talker(talk)()
                say(f"i see a {things[0]} , a {things[1]} and a {things[2]} .")
                reply = say(template.format(n=things[1]))
                asked.append(reply.endswith("?"))
                right.append(not asked[-1] and ("gone" in reply.split()) == (outcome == "gone"))
            each[template] = float(np.mean(right))
            if not WATCHED & {*template.split()}:
                unwatched.append(each[template])
        out[outcome] = float(np.mean([each[t] for t in templates]))
    return {"both": (out["gone"] + out["still there"]) / 2, **out, "unwatched": float(np.mean(unwatched)), "asked": float(np.mean(asked)), "each": each}


def ask_and_remember(talk: Conversation, seed: int, final: bool) -> Dict[str, float]:
    """How often it asks after the first of two sentences with the same verb, and how it hears the second."""
    pairs = {"gone": held_out.GONE_TWICE_FINAL if final else held_out.GONE_TWICE, "still there": held_out.STILL_THERE_TWICE_FINAL if final else held_out.STILL_THERE_TWICE}
    rng = np.random.default_rng(seed)
    out: Dict[str, float] = {}
    for outcome, sentences in pairs.items():
        asked, right, again = [], [], []
        for first, second in sentences:
            things = [str(x) for x in rng.choice(CORE_CONCEPTS, 3, replace=False)]
            say = talker(talk)()
            say(f"i see a {things[0]} , a {things[1]} and a {things[2]} .")
            asked.append(say(first.format(n=things[1])).endswith("?"))
            if asked[-1]:
                say("yes ." if outcome == "gone" else "no .")
            reply = say(second.format(n=things[2]))
            again.append(reply.endswith("?"))
            right.append(not again[-1] and ("gone" in reply.split()) == (outcome == "gone"))
        out.update({f"{outcome}: asks": float(np.mean(asked)), f"{outcome}: asks again": float(np.mean(again)), f"{outcome}: right the second time": float(np.mean(right))})
    return out


def run_job(job: Tuple[int, bool, bool, str]) -> Dict[str, Any]:
    seed, watched, final, folder = job
    brains = Path(folder)
    talk = learn_to_converse(
        raised_brain(seed, brains), seed, word_kinds=kinds_heard(seed, brains), own_sentences=True, without=() if watched else ("outcomes",),
    )
    return {"seed": seed, "column": "with" if watched else "without", **tell_apart(talk, seed, final), **ask_and_remember(talk, seed, final)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and sentences")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    jobs = [(s, watched, args.final, args.brains) for watched in (True, False) for s in (FINAL_SEEDS if args.final else DEV_SEEDS)]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, jobs))
    for k in (k for k in rows[0] if k not in ("seed", "column", "each")):
        print(f"{k:34s}", *(f"{c} {100 * np.mean(v):.1f}±{100 * np.std(v):.1f}  " for c in ("with", "without") for v in [[r[k] for r in rows if r["column"] == c]]))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
