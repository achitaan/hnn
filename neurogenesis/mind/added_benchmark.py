"""
What do two later additions do to the finished brain with every skill?

  follow_ups  it expects that a question may be asked again about another thing ("is the apple hot ?
              and the bell ?"), so that less evidence is enough for that right after one (`Listener.EXPECTS`)
  dictionary  the same, and it opens a dictionary at words it does not know, before it asks
  without     neither

The same minds take the same tests in each of the three ways: conversations in wordings that no
lesson has (with the brain only talking, and with every skill able to answer), questions asked again
about another thing, and questions with words that the brain never learned. Nothing is learned for it,
so the differences come from the additions alone.

The minds are those of `mind.benchmark` (`<dir>/minds/<seed>-all.npz`).

    python3 -m neurogenesis.mind.added_benchmark --dir /tmp/brains
    python3 -m neurogenesis.mind.added_benchmark --dir /tmp/brains --final --out results/added_final.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.conversation import held_out_wordings
from neurogenesis.conversation.benchmark import _Bookkeeper, evaluate, follow_ups, talker
from neurogenesis.conversation.conversation import NEW, Conversation
from neurogenesis.language.dictionary import Dictionary
from neurogenesis.language.meaning_benchmark import NONE, _judge, _questions, word_list
from neurogenesis.mind.benchmark import JOINED, get_mind, only_talk
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

WAYS = ("without", "follow_ups", "dictionary")
PARTS = ("asked again", "unknown words", "only talking", "every skill")
AGAINST = (("follow_ups", "without"), ("dictionary", "follow_ups"))


def unknown_words(talk: Conversation, seed: int, final: bool) -> Dict[str, float]:
    """Yes-or-no questions and choices with words it never learned: how often it is right, asks back or is wrong."""
    book = _Bookkeeper(seed, held_out_wordings.SECOND, held_out_wordings.SECOND_REFERENCES)
    judged: Dict[str, List[str]] = {"a quality": [], "no quality": []}
    for word, quality in word_list(final):
        if talk.listener.sort_of(word) != NEW:
            continue        # it came up in the lessons
        for kind, scene, question, right in _questions(word, quality, book):
            say = talker(talk)()
            say(" ".join(f"i see a {t} ." for t in scene))
            reply = say(question.replace("{w}", word))
            judged["no quality" if quality == NONE else "a quality"].append(_judge(reply, kind, right, word))
    return {f"word that means {group}: {k}": float(np.mean([x == k for x in v])) for group, v in judged.items() for k in ("right", "asked", "wrong")}


def run_job(job: Tuple[int, str, str, Path, bool, int]) -> Dict[str, Any]:
    seed, way, part, folder, final, n = job
    mind = get_mind(seed, JOINED, folder)
    if way == "without":
        mind.listener.EXPECTS = {}  # disable follow-ups only for this mind
    mind.dictionary = Dictionary() if way == "dictionary" else None
    talk = only_talk(mind)
    scores: Dict[str, float] = {}
    if part == "asked again":
        scores[part] = follow_ups(talk, seed, final, n=n)
    elif part == "unknown words":
        scores.update(unknown_words(talk, seed, final))
    else:
        who, which = part.split(", ")
        out = evaluate(talker(talk if who == "only talking" else mind), seed, which, n)
        scores.update({f"{part}: {k}": v for k, v in out.items()})
    return {"seed": seed, "way": way, "scores": scores}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised minds are kept")
    ap.add_argument("--conversations", type=int, default=30, help="per mind and set of wordings")
    ap.add_argument("--ways", nargs="+", default=WAYS, choices=WAYS)
    ap.add_argument("--parts", nargs="+", default=PARTS, choices=PARTS)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=2, help="each worker loads a complete mind")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    if len(set(seeds)) != len(seeds):
        ap.error("each seed should appear only once")
    if args.workers < 1 or args.conversations < 1:
        ap.error("workers and conversations must be positive")
    sets = ("final_3", "final_5") if args.final else ("second", "third")
    ways = [w for w in WAYS if w in args.ways]
    against = [x for x in AGAINST if {*x} <= {*ways}] if len(seeds) > 1 else []
    parts = [p for part in args.parts for p in ([part] if part in PARTS[:2] else [f"{part}, {s}" for s in sets])]
    jobs = [(s, way, part, args.dir, args.final, args.conversations) for part in parts for s in seeds for way in ways]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_job, jobs))
    per_seed: Dict[str, List[Dict[str, Any]]] = {way: [{"seed": s} for s in seeds] for way in ways}
    for row in rows:
        per_seed[row["way"]][list(seeds).index(row["seed"])].update(row["scores"])
    summary: Dict[str, Dict[str, Any]] = {}
    for k in per_seed[ways[0]][0]:
        if k == "seed" or any(k not in r for way in ways for r in per_seed[way]):
            continue
        score = {way: [r[k] for r in per_seed[way]] for way in ways}
        differences = {f"{way} against {base}": [round(x, 4) for x in paired(score[way], score[base])] for way, base in against}
        summary[k] = {**{way: round(float(np.mean(v)), 4) for way, v in score.items()}, **differences}
        print(f"{k:52s}" + "".join(f"{100 * summary[k][way]:8.1f}" for way in ways)
              + "".join("   {:+5.1f} [{:+5.1f}, {:+5.1f}]".format(*(100 * x for x in d)) for d in differences.values()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        report = {"seeds": list(seeds), "final": args.final, "conversations": args.conversations,
                  "summary": summary, "per_seed": per_seed}
        args.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
