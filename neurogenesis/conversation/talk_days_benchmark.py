"""
Talking with a brain for eleven days: does it keep what it learned from talking?

Every day someone holds eight ten-turn conversations with it and says some things in wordings it
never heard. When the answer is wrong they say the same again "in other words , ..." in a plainer
way, and the brain learns from the difference (`Listener.compare`). New words are explained and new
things described on the way. On `topic` days the new wordings of a day are all for one purpose, on
`mixed` days for any.

  not corrected   nobody says anything again, and there are no nights
  awake           corrected, no nights
  sleep           corrected, and `Conversation.sleep` after every day

At the end nothing is corrected any more, and it is asked in the wordings used on those days, in the
wordings of its lessons, and in wordings never used. New words and things are asked about again.
Tuning: half of TALK is what people say, the other half is never used. `--final`: NIGHTS is what people say, FINAL is
never used.

    python3 -m neurogenesis.conversation.talk_days_benchmark --final --out results/talk_days_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import WORDINGS, evaluate, make_up, raised_brain
from neurogenesis.conversation.conversation import AGAIN, Conversation, learn_to_converse
from neurogenesis.conversation.lessons import LESSONS
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

DAYS, TALKS = len(LESSONS), 8
CONDITIONS = ("not corrected", "awake", "sleep")


def plan_days(seed: int, how: str, said: str) -> List[Dict[str, Any]]:
    """For each day, the wordings used: new ones where the day has any, those of the lessons for the rest."""
    rng = np.random.default_rng(seed + 77_000)
    new, usual = WORDINGS[said][0], WORDINGS["lesson"][0]
    if how == "topic":
        groups = [list(new)[i] for i in rng.permutation(len(new))]
        return [{**usual, g: new[g]} for g in groups]
    every = [(g, form) for g, forms in new.items() for form in forms]
    order = rng.permutation(len(every))
    days = []
    for d in range(DAYS):
        today: Dict[str, List[str]] = {}
        for i in order[d::DAYS]:
            today.setdefault(every[i][0], []).append(every[i][1])
        days.append({**usual, **today})
    return days


def run_job(job: Tuple[int, str, str, str, str, int, str]) -> Dict[str, Any]:
    seed, how, condition, said, unheard, n, folder = job
    talk = learn_to_converse(raised_brain(seed, Path(folder)), seed)
    out: Dict[str, Any] = {"seed": seed, "how": how, "condition": condition}
    taught: List[Tuple[Any, bool]] = []     # new words and things, and whether it knew them when they came up
    corrected = right_then = turns = right = 0
    for d, wordings in enumerate(plan_days(seed, how, said)):
        for k in range(TALKS):
            talk.start_over()
            for turn in make_up(1000 * seed + 100 * d + k, wordings, WORDINGS["lesson"][1], simpler=WORDINGS["lesson"][0]):
                reply = talk.say(turn.text).text
                if turn.answer is not None and reply.startswith("what does"):
                    reply = talk.say(turn.answer).text
                ok = turn.right(reply)
                turns, right = turns + 1, right + ok
                if not ok and turn.again is not None and condition != "not corrected":
                    ok = turn.right(talk.say(" ".join((*AGAIN, ",", turn.again))).text)
                    corrected, right_then = corrected + 1, right_then + ok
                if turn.kind == "ask about new thing":
                    taught.append((turn, ok))
        if condition == "sleep":
            talk.sleep()
    talk.start_over()
    out["turns right during the days"] = right / turns
    out["corrections a day"] = corrected / DAYS
    out["right after a correction"] = right_then / max(1, corrected)

    def start() -> Callable[[str], str]:
        fresh = copy.deepcopy(talk)
        return lambda text: fresh.say(text).text

    for name, which in (("wordings of those days", said), ("wordings of lessons", "lesson"), ("wordings never used", unheard)):
        out[name] = evaluate(start, seed, which, n)["every turn"]
    out["new things, when described"] = float(np.mean([ok for _, ok in taught]))
    out["new things, at the end"] = float(np.mean([turn.right(start()(turn.again)) for turn, _ in taught]))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--conversations", type=int, default=40, help="per brain, condition and kind of wording, at the end")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    said, unheard = ("nights_said", "final") if args.final else ("talk_said", "talk_rest")
    jobs = [(s, how, c, said, unheard, args.conversations, args.brains) for how in ("topic", "mixed") for c in CONDITIONS for s in seeds]
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        for row in pool.map(run_job, jobs):
            rows.append(row)
            if len(rows) % len(seeds) == 0:
                mine = rows[-len(seeds):]
                scores = {k: [round(float(f([r[k] for r in mine])), 4) for f in (np.mean, np.std)] for k, v in row.items() if isinstance(v, float)}
                summary.setdefault(row["how"], {})[row["condition"]] = scores
                print(f"\n{row['how']}, {row['condition']}")
                for k, (mean, sd) in scores.items():
                    print(f"  {k:28s}" + (f"{mean:6.1f}" if k == "corrections a day" else f"{100 * mean:6.1f}±{100 * sd:.1f}"), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
