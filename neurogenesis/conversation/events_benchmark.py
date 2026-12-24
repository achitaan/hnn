"""
Who did what to whom, told in conversation: "the coin gorps the bell . what got gorped ?"

Every conversation shows the brain two or three things, tells what two of them do, and asks. The
wordings are in no lesson, and half of the verbs are invented.

  who      who did it (`doer`), and whom it was done to (`done to`), after active and passive sentences
  two      two things happened, and the question is about the first
  ordinary an ordinary question ("is the bell loud ?") after an event gets the answer it gets without

  brain          `Conversation` with what it learned about events
  before         the same without that part (PR 14)
  first_named    a fixed rule: the one named first did it

Tune on DEV_SEEDS with DEV wordings, report on FINAL_SEEDS with FINAL wordings once.

    python3 -m neurogenesis.conversation.events_benchmark
    python3 -m neurogenesis.conversation.events_benchmark --final --out results/events_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import _SYLLABLES, raised_brain
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.conversation.events import DOABLE
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.world.verbs import forms

ACTIVE, PASSIVE, DOER, DONE_TO = "active", "passive", "doer", "done to"
Wordings = Dict[str, Tuple[str, ...]]
DEV: Wordings = {
    ACTIVE: ("see , the {a} {past} the {b} .", "the {a} {s} the {b} again ."),
    PASSIVE: ("see , the {b} was {done} by the {a} .", "the {b} is {done} again by the {a} ."),
    DOER: ("so what {past} the {b} ?", "which thing is {ing} ?"),
    DONE_TO: ("so what was {done} ?", "which thing did the {a} {plain} ?"),
}
# Reported once with fewer lesson wordings (results/events_final_fewer_wordings.json), then looked at and used for tuning
SECOND: Wordings = {
    ACTIVE: ("yesterday the {a} {past} the {b} .", "this {a} always {s} that {b} .", "suddenly the {a} was {ing} the {b} .", "can you see the {a} {ing} the {b} ?"),
    PASSIVE: ("yesterday the {b} was {done} by the {a} .", "this {b} is always {done} by that {a} .", "suddenly the {b} got {done} by the {a} .", "the poor {b} is being {done} by the {a} ."),
    DOER: ("do you know what {past} the {b} ?", "which of these was {ing} ?", "and who did all the {ing} ?", "the {b} was {done} by what ?"),
    DONE_TO: ("do you know what was {done} ?", "which of these did the {a} {plain} ?", "and who was {done} there ?", "the {a} {past} what ?"),
}
# Reported once before a told event could remind it of a question (results/events_final_before_reminding.json), then used for tuning
THIRD: Wordings = {
    ACTIVE: ("last night the {a} {past} the {b} twice .", "my friend says the {a} is {ing} the {b} .", "listen , a {a} has just {done} the {b} .", "the {a} will soon {plain} your {b} ."),
    PASSIVE: ("last night the {b} was {done} twice by the {a} .", "my friend says the {b} is {done} by the {a} .", "listen , a {b} has just been {done} by the {a} .", "your {b} will soon be {done} by the {a} ."),
    DOER: ("what do you think {past} the {b} ?", "name the one that was {ing} .", "and what thing keeps {ing} the {b} ?", "whatever {past} the {b} ?", "is there something that {past} the {b} ?"),
    DONE_TO: ("what do you think the {a} {past} ?", "name the one that was {done} .", "and what thing does the {a} keep {ing} ?", "whatever did the {a} {plain} ?", "is there something that was {done} ?"),
}
# Reported once with fewer ways of asking (results/events_final_fewer_questions.json), then used for tuning
FOURTH: Wordings = {
    ACTIVE: ("in the garden the {a} {past} the {b} .", "believe it or not , the {a} {s} the {b} .", "every day the {a} {s} one {b} .", "while we were asleep the {a} {past} the {b} ."),
    PASSIVE: ("in the garden the {b} was {done} by the {a} .", "believe it or not , the {b} is {done} by the {a} .", "every day one {b} is {done} by the {a} .", "while we were asleep the {b} was {done} by the {a} ."),
    DOER: ("quick , what {past} the {b} ?", "show me the thing that {s} the {b} .", "point at the one {ing} .", "any idea who was {ing} just now ?", "i forgot who did the {ing} ."),
    DONE_TO: ("quick , what did the {a} {plain} ?", "show me the thing that the {a} {s} .", "point at the one being {done} .", "any idea who was {done} just now ?", "i forgot who got {done} ."),
}
# Never reported, but looked at while tuning
FIFTH: Wordings = {
    ACTIVE: ("at noon the {a} {past} the {b} .", "nobody knew that the {a} {past} the {b} .", "again and again the {a} {s} the {b} .", "right now a {a} is {ing} the {b} ."),
    PASSIVE: ("at noon the {b} was {done} by the {a} .", "nobody knew that the {b} was {done} by the {a} .", "again and again the {b} is {done} by the {a} .", "right now the {b} is being {done} by a {a} ."),
    DOER: ("let me know who {past} .", "which one would you say was {ing} ?", "who on earth {past} the {b} ?", "all that {ing} , who did it ?", "guess which one {s} ."),
    DONE_TO: ("let me know who was {done} .", "which one would you say got {done} ?", "who on earth did the {a} {plain} ?", "all that {ing} , who was it done to ?", "guess which one is always {done} ."),
}
FINAL: Wordings = {
    ACTIVE: ("before lunch the {a} {past} the {b} .", "i dreamed that the {a} {past} the {b} .", "without a word the {a} {s} the {b} .", "over there the {a} is {ing} the {b} ."),
    PASSIVE: ("before lunch the {b} was {done} by the {a} .", "i dreamed that the {b} was {done} by the {a} .", "without a word the {b} gets {done} by the {a} .", "over there the {b} is being {done} by the {a} ."),
    DOER: ("remind me who {past} .", "of those two , which one was {ing} ?", "what in the world {past} the {b} ?", "somebody was {ing} , but who ?", "try to say which one {s} ."),
    DONE_TO: ("remind me who was {done} .", "of those two , which one got {done} ?", "what in the world did the {a} {plain} ?", "somebody was {done} , but who ?", "try to say which one the {a} {s} ."),
}
# Written before the brain with every skill learned to tell these sentences from wishes (`mind.benchmark`)
FINAL_2: Wordings = {
    ACTIVE: ("near the window the {a} {past} the {b} .", "what a day , the {a} {past} the {b} .", "some say the {a} {s} the {b} at night .", "all of a sudden a {a} {past} my {b} ."),
    PASSIVE: ("near the window the {b} was {done} by the {a} .", "what a day , the {b} was {done} by the {a} .", "some say the {b} is {done} by the {a} at night .", "all of a sudden my {b} was {done} by a {a} ."),
    DOER: ("i want to know who {past} the {b} .", "find out what {past} the {b} .", "can you find the one that was {ing} ?", "did you see what {past} the {b} ?", "please say who was {ing} ."),
    DONE_TO: ("i want to know who was {done} .", "find out what the {a} {past} .", "can you find the one that was {done} ?", "did you see what was {done} ?", "please say what got {done} ."),
}
ORDINARY = ("is the {n} loud ?", "is the {n} sweet ?", "what does the {n} feel like ?", "which one is red ?", "what is next to the {n} ?")
WORDINGS: Dict[str, Wordings] = {"dev": DEV, "second": SECOND, "third": THIRD, "fourth": FOURTH, "fifth": FIFTH, "final": FINAL, "final_2": FINAL_2}
N = 160


def conversations(seed: int, wordings: Wordings) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed + 210_000)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    def event(a: str, b: str, how: str, side: str) -> Tuple[str, str, str]:
        verb = pick(list(DOABLE)) if rng.random() < 0.5 else "".join(rng.choice(_SYLLABLES, size=2)) + "p"
        parts = {"a": a, "b": b, **forms(verb)}
        return pick(wordings[how]).format(**parts), pick(wordings[side]).format(**parts), verb

    out = []
    for i in range(N):
        how, side = (ACTIVE, PASSIVE)[i % 2], (DOER, DONE_TO)[i // 2 % 2]
        a, b, c, d = (str(x) for x in rng.choice(CORE_CONCEPTS, 4, replace=False))
        shown = f"i see a {a} and a {b} ." if rng.random() < 0.5 else f"i see a {b} and a {a} ."
        told, asked, verb = event(a, b, how, side)
        right, wrong = (a, b) if side == DOER else (b, a)
        out.append({"kind": f"{how}, {side}", "told": [shown, told], "asked": asked, "right": right, "wrong": [wrong], "new": verb not in DOABLE,
                    "first_named": (a if how == ACTIVE else b) if side == DOER else (b if how == ACTIVE else a)})
        if i < N // 4:
            other, _, _ = event(c, d, pick((ACTIVE, PASSIVE)), side)
            out.append({"kind": "two", "told": [shown, told, other], "asked": asked, "right": right, "wrong": [wrong, c, d], "first_named": out[-1]["first_named"]})
            out.append({"kind": "ordinary", "told": [shown], "event": told, "asked": pick(ORDINARY).format(n=pick((a, b)))})
    return out


def run_seed(seed: int, folder: str, wordings: str) -> Dict[str, Any]:
    talk = learn_to_converse(raised_brain(seed, Path(folder)), seed)
    learned = talk.events
    out: Dict[str, List[float]] = defaultdict(list)

    def reply(sentences: Sequence[str], events: bool) -> str:
        talk.events = learned if events else None
        talk.start_over()
        return [talk.say(s) for s in sentences][-1].text

    for c in conversations(seed, WORDINGS[wordings]):
        if c["kind"] == "ordinary":
            out["brain: ordinary unchanged"].append(reply([*c["told"], c["event"], c["asked"]], True) == reply([*c["told"], c["asked"]], False))
            continue
        for name in ("brain", "before"):
            words = reply([*c["told"], c["asked"]], name == "brain").split()
            good = c["right"] in words and not set(c["wrong"]) & set(words)
            out[f"{name}: {c['kind']}"].append(good)
            if c["kind"] != "two":
                out[f"{name}: all"].append(good)
                out[f"{name}: {'new' if c['new'] else 'familiar'} verbs"].append(good)
        out["first_named: " + c["kind"]].append(c["first_named"] == c["right"])
        if c["kind"] != "two":
            out["first_named: all"].append(c["first_named"] == c["right"])
    if not all(s.net.verify_dales_law() for s in (learned.wants, learned.plays, learned.voice)):
        raise AssertionError("Dale's law is broken")
    return {"seed": seed, **{k: float(np.mean(v)) for k, v in out.items()}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--wordings", choices=tuple(WORDINGS), help="use these instead of the usual ones")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or min(len(seeds), os.cpu_count() or 1)) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains, wordings=args.wordings or ("final" if args.final else "dev")), seeds))
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k in sorted(rows[0]) if k != "seed" for v in [[r[k] for r in rows]]}
    for k, s in summary.items():
        print(f"{k:32s} {100 * s['mean']:.1f}±{100 * s['std']:.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
