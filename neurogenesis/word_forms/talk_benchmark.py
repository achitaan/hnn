"""
Does a conversation still work when words come in other forms ("are the apples cold ?")?

The same brains hold the same short conversations with and without having learned word forms. FINAL
wordings were written before the brain was changed to do better and are only for reporting; tune on
the others. SECOND and THIRD were the final sets of the first two versions.

    python3 -m neurogenesis.word_forms.talk_benchmark            # brains come from conversation.benchmark
    python3 -m neurogenesis.word_forms.talk_benchmark --final --out results/word_forms_talk_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import OPPOSITE, _Bookkeeper, _says, raised_brain
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, _actions_for

MANY = {
    "apple": "apples", "lemon": "lemons", "strawberry": "strawberries", "banana": "bananas", "pretzel": "pretzels",
    "watermelon": "watermelons", "rock": "rocks", "cactus": "cactuses", "flower": "flowers", "pillow": "pillows",
    "bell": "bells", "coin": "coins", "sponge": "sponges",
}
# {ns} apples, {n} apple; {q} hot; {most} hottest
DEV: Dict[str, Tuple[str, ...]] = {
    "scene": ("i see {ns} and {ms} .", "there are {ns} and {ms} here .", "look , {ns} and {ms} ."),
    "plural": ("are the {ns} {q} ?", "do you think the {ns} are {q} ?", "would you say the {ns} are {q} ?"),
    "touch_feel": ("i touched the {n} .", "what if i am touching the {ns} ?", "i held the {n} ."),
    "taste_bite": ("i tasted the {n} .", "she licked the {n} .", "what if i am biting the {ns} ?"),
    "most": ("which one is the {most} ?", "what is the {most} one here ?"),
}
SECOND: Dict[str, Tuple[str, ...]] = {
    "scene": ("we have {ns} and {ms} .", "here are {ms} and {ns} .", "i can see {ns} next to {ms} ."),
    "plural": ("so are the {ns} {q} ?", "are those {ns} {q} ?", "tell me , are the {ns} {q} ?", "can the {ns} be {q} ?"),
    "touch_feel": ("then i touched the {ns} .", "he is touching the {n} .", "she squeezed the {n} .", "i was holding the {n} ."),
    "taste_bite": ("then i licked the {ns} .", "he is tasting the {n} .", "i was licking the {n} .", "we tasted the {ns} ."),
    "most": ("name the {most} one .", "which of them is the {most} ?", "i want the {most} one ."),
}
THIRD: Dict[str, Tuple[str, ...]] = {
    "scene": ("i found {ns} and {ms} .", "you can see {ns} and {ms} here .", "in the box there are {ns} and {ms} .", "now there are {ms} and {ns} ."),
    "plural": ("do you know if the {ns} are {q} ?", "were the {ns} {q} ?", "i wonder if these {ns} are {q} .", "tell me if the {ns} are {q} .",
               "the {ns} are {q} , are they not ?"),
    "touch_feel": ("yesterday i touched the {n} .", "my friend is holding the {n} .", "the boy squeezed the {ns} .", "we were touching the {n} .",
                   "i was just holding the {ns} .", "she held the {n} for a while ."),
    "taste_bite": ("yesterday i tasted the {n} .", "my friend is licking the {n} .", "the boy tasted the {ns} .", "we were tasting the {n} .",
                   "i was just biting the {ns} ."),
    "most": ("tell me which one is the {most} .", "what would be the {most} thing here ?", "find the {most} one .", "is there one that is the {most} ?"),
}
FINAL: Dict[str, Tuple[str, ...]] = {
    "scene": ("behind the door i spy {ns} and {ms} .", "mother brought {ms} and {ns} .", "what do we have , {ns} and {ms} .",
              "under my bed there are {ns} and {ms} .", "someone has drawn {ms} and {ns} ."),
    "plural": ("excuse me , are the {ns} {q} ?", "are you saying the {ns} are {q} ?", "i cannot tell , are the {ns} {q} ?",
               "let me know whether the {ns} are {q} .", "would you agree that the {ns} are {q} ?"),
    "touch_feel": ("last night i touched the {ns} .", "the baby is holding the {n} .", "grandpa held the {ns} .", "all of us were touching the {n} .",
                   "for a moment i was holding the {n} .", "then the girl squeezed the {n} ."),
    "taste_bite": ("last night i tasted the {ns} .", "the baby is licking the {n} .", "grandpa tasted the {n} .", "all of us were tasting the {ns} .",
                   "then the girl was biting the {n} ."),
    "most": ("say the name of the {most} one .", "what among these is the {most} ?", "which one would you call the {most} ?", "pass me the {most} one ."),
}
MOST = {"hot": "hottest", "cold": "coldest", "soft": "softest", "hard": "hardest", "smooth": "smoothest", "rough": "roughest",
        "wet": "wettest", "dry": "driest", "loud": "loudest", "sweet": "sweetest"}


def ask(talk: Any, seed: int, wordings: Dict[str, Tuple[str, ...]], n: int, log: Optional[List[Any]] = None) -> Dict[str, float]:
    book = _Bookkeeper(seed + 900, {}, {})
    hits: Dict[str, List[bool]] = {}
    for _ in range(n):
        fresh = copy.deepcopy(talk)
        a, b = (str(x) for x in book.rng.choice(sorted(MANY), 2, replace=False))
        book.scene = [a, b]
        turns = [("scene", {}, _says(a, b))]
        thing = book.pick(book.scene)
        yes = book.rng.random() < 0.5
        clear = [q for q in OPPOSITE if (book.values[thing][q] >= 0.7 if yes else book.values[thing][q] <= 0.25)]
        if clear:
            q = book.pick(clear)
            turns.append(("plural", {"n": thing, "q": q}, book.confirmed(thing, q)))
        for act in ("touch_feel", "taste_bite"):
            able = [t for t in book.scene if act in _actions_for(t)]     # nobody asks what a bell tastes like
            if not able:
                continue
            t = book.pick(able)
            turns.append((act, {"n": t}, book.described(t, act)))
        alone = [(t, q) for t in book.scene for q in book.singles_out(t) if q in MOST]
        if alone:
            t, q = book.pick(alone)
            turns.append(("most", {"most": MOST[q]}, _says(t, never=[o for o in book.scene if o != t])))
        for kind, slots, right in turns:
            slots = {**slots, "ns": MANY[slots.get("n", a)], "ms": MANY[b]}
            text = book.pick(wordings[kind]).format(**slots)
            reply = fresh.say(text)
            if reply.simultaneous_count:
                raise AssertionError(f"simultaneous spikes on {text!r}")
            hits.setdefault(kind, []).append(right(reply.text))
            if log is not None:
                log.append((kind, hits[kind][-1], text, reply.text))
    return {"every turn": float(np.mean([x for v in hits.values() for x in v])), **{k: float(np.mean(v)) for k, v in hits.items()}}


def run_job(job: Tuple[int, bool, int, str]) -> Dict[str, Any]:
    seed, final, n, folder = job
    talk = learn_to_converse(raised_brain(seed, Path(folder)), seed)
    wordings, log = FINAL if final else {k: DEV[k] + SECOND[k] + THIRD[k] for k in DEV}, []
    forms, talk.listener.forms = talk.listener.forms, None
    without = ask(talk, seed, wordings, n)
    talk.listener.forms = forms
    return {"seed": seed, "without": without, "with": ask(talk, seed, wordings, n, log), "wrong": [x for x in log if not x[1]][:25]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--conversations", type=int, default=40, help="per brain")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, [(s, args.final, args.conversations, args.brains) for s in seeds]))
    summary = {c: {k: [round(float(f([r[c][k] for r in rows])), 4) for f in (np.mean, np.std)] for k in rows[0]["with"]} for c in ("without", "with")}
    for k in summary["with"]:
        print(f"{k:12s}" + "".join(f"{c:>9s} {100 * summary[c][k][0]:5.1f}±{100 * summary[c][k][1]:4.1f}" for c in summary))
    for x in [w for r in rows for w in r["wrong"][:8]]:
        print("  ", *x)
    if args.out:
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
