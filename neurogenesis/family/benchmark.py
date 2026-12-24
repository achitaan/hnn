"""
Does a parent who answers help a brain learn to speak? Every brain starts knowing single words
but no grammar, and gets the same number of sentences from the parent.

  listens         the parent talks, the brain guesses about which of three things
  shown           the same, but the parent points at it
  corrected       the brain talks, the parent rephrases or answers
  asks            corrected, but the brain picks what it is least sure how to say
  overhears       listens to what a parent said to another brain that was corrected
  overhears_asks  the same with another brain that picked for itself

`clear` homes have three different things going on; in `alike` ones they differ in one respect, such
as when they happen. Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.family.benchmark
    python3 -m neurogenesis.family.benchmark --final --out results/parent_final.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.family.english import (
    KEPT_BACK_PAST, KEPT_BACK_PLURAL, MADE_UP_NOUNS, MADE_UP_VERBS, NOUNS, VERBS, Happening, Home, Mention, past, plural, say_it, spell,
)
from neurogenesis.family.parent import Child, Exchange
from neurogenesis.family.speaker import Speaker
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

AFTER = (50, 100, 200, 400, 800, 1600)     # sentences from the parent
CLEAR = ("listens", "shown", "corrected", "asks", "overhears", "overhears_asks")
ALIKE = ("listens", "shown", "corrected", "asks")
IRREGULAR_PAST = tuple(v for v in VERBS if past(v) != spell(v, "-ed"))
IRREGULAR_PLURAL = tuple(n for n, (p, _) in NOUNS.items() if p and p != spell(n, "-s"))


def _single_words(home: Home) -> Dict[str, List[Tuple[Happening, str, str]]]:
    """Simple sentences about one word: what it should be, and what it is when a rule is overdone."""
    def verb(v: str, when: str, who: str = "she") -> Happening:
        sort = VERBS[v][1] if v in VERBS else None
        what = Mention({"food": "apple", "drink": "water", "being": "dog", "box": "box"}.get(sort, "ball")) if sort else None
        return Happening(Mention(who), v, what, when=when)

    def noun(n: str) -> Happening:
        return Happening(Mention("she"), "see", Mention(n, many=True), when="later")

    return {
        "special pasts": [(verb(v, "past"), past(v), spell(v, "-ed")) for v in IRREGULAR_PAST],
        "special plurals": [(noun(n), plural(n), spell(n, "-s")) for n in IRREGULAR_PLURAL],
        "pasts never heard": [(verb(v, "past"), past(v), "") for v in sorted(KEPT_BACK_PAST)],
        "plurals never heard": [(noun(n), plural(n), "") for n in sorted(KEPT_BACK_PLURAL)],
        "pasts of made-up words": [(verb(v, "past"), spell(v, "-ed"), "") for v in MADE_UP_VERBS],
        "plurals of made-up words": [(noun(n), spell(n, "-s"), "") for n in MADE_UP_NOUNS],
        "she blicks": [(verb(v, "always"), spell(v, "-s"), "") for v in MADE_UP_VERBS],
    }


def examine(speaker: Speaker, seed: int, n: int = 100) -> Dict[str, float]:
    """What it can say. Nothing is learned from this."""
    home, out = Home(seed + 90_000), {}
    by_form: Dict[str, List[bool]] = {}
    for name, often in (("everyday sentences", True), ("sentences with rare words too", False)):
        ok = []
        for _ in range(n):
            h = home.happens(often)
            ok.append(tuple(speaker.say(h)) == say_it(h, "brain"))
            by_form.setdefault({"say": "statements", "deny": "denials"}.get(h.form, "questions"), []).append(ok[-1])
        out[name] = float(np.mean(ok))
    out.update({k: float(np.mean(v)) for k, v in by_form.items()})
    for name, items in _single_words(home).items():
        said = [speaker.say(h) for h, _, _ in items]
        out[name] = float(np.mean([right in s for s, (_, right, _) in zip(said, items)]))
        if items[0][2]:
            out[name + " overdone"] = float(np.mean([over in s for s, (_, _, over) in zip(said, items)]))
    return out


Job = Tuple[int, str, bool, Tuple[int, ...], Optional[List[Exchange]]]


def raise_child(job: Job) -> Tuple[Dict[str, Any], List[Exchange]]:
    seed, way, alike, after, overheard = job
    child, log, curve = Child(seed, way if overheard is None else "listens", alike), [], {}
    for i in range(1, max(after) + 1):
        if overheard is None:
            log.append(child.exchange())
        else:
            child.overhear(overheard[i - 1], sure=False)
        if i in after:
            curve[str(i)] = examine(child.speaker, seed)
    if not child.speaker.next.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    out: Dict[str, Any] = {"seed": seed, "way": way, "home": "alike" if alike else "clear", "curve": curve}
    if log and log[0].wanted is not None:
        out["parent understood"] = float(np.mean([x.wanted == x.meant or x.words[-1] != "?" and x.wanted.form in ("ask", "ask_what")
                                                  and replace(x.wanted, form=x.meant.form) == x.meant for x in log]))
    return out, log


def _all(results: Iterable[Any], n: int) -> List[Any]:
    out = []
    for r in results:
        out.append(r)
        print(f"\r{len(out)} of {n} brains", end="", file=sys.stderr, flush=True)
    return out


def area(curve: Dict[str, Dict[str, float]], measure: str) -> float:
    """The mean over the learning curve, with every doubling counting the same."""
    return float(np.mean([c[measure] for c in curve.values()]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--after", type=int, nargs="+", default=list(AFTER), help="examine after so many sentences")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds, after = FINAL_SEEDS if args.final else DEV_SEEDS, tuple(args.after)
    first: List[Job] = [(s, w, False, after, None) for w in CLEAR[:4] for s in seeds] + [(s, w, True, after, None) for w in ALIKE for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        done = _all(pool.map(raise_child, first), len(first))
        logs = {(r["way"], r["seed"]): log for r, log in done if r["home"] == "clear"}
        neighbour = dict(zip(seeds, [*seeds[1:], seeds[0]]))
        second: List[Job] = [(s, "overhears" + ("_asks" if w == "asks" else ""), False, after, logs[w, neighbour[s]]) for w in ("corrected", "asks") for s in seeds]
        done += _all(pool.map(raise_child, second), len(second))
    rows = [r for r, _ in done]
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "per_brain": rows}, indent=1))
    report(rows)
    return 0


def report(rows: Sequence[Dict[str, Any]]) -> None:
    after = list(rows[0]["curve"])
    for home, ways in (("clear", CLEAR), ("alike", ALIKE)):
        by = {w: sorted((r for r in rows if r["home"] == home and r["way"] == w), key=lambda r: r["seed"]) for w in ways}
        print(f"\n{home} home".ljust(33) + "".join(f"{w:>16s}" for w in ways))
        for a in after:
            print(f"everyday, after {a:>5s}".ljust(32) + "".join(f"{100 * np.mean([r['curve'][a]['everyday sentences'] for r in by[w]]):16.1f}" for w in ways))
        for m in rows[0]["curve"][after[0]]:
            print(f"{m}, at end".ljust(32) + "".join(f"{100 * np.mean([r['curve'][after[-1]][m] for r in by[w]]):10.1f}±{100 * np.std([r['curve'][after[-1]][m] for r in by[w]]):5.1f}" for w in ways))
        base = by["listens"]
        for m in ("everyday sentences", "sentences with rare words too", "special pasts"):
            for w in ways[1:]:
                d = [100 * (area(r["curve"], m) - area(b["curve"], m)) for r, b in zip(by[w], base)]
                print(f"  {w} against listens, whole curve, {m}: {np.mean(d):+.1f} (better in {sum(x > 0 for x in d)} of {len(d)}, standard error {np.std(d, ddof=1) / len(d) ** 0.5:.1f})")
        if any("parent understood" in r for r in rows):
            print("  parent understood:", {w: round(float(np.mean([r["parent understood"] for r in by[w]])), 3) for w in ways if "parent understood" in by[w][0]})


if __name__ == "__main__":
    raise SystemExit(main())
