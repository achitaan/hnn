"""
Can the brain find out from speech to children alone which past belongs to which word?

DEV is the half of the speech that was said to the younger children, for tuning. FINAL is the half said to
the older ones, by other transcripts. What it worked out is then practised by a brain (`WordForms`), next to a
brain that is told the true pairs of the same words, and both are asked for every past form.

    python3 -m neurogenesis.word_forms.families_benchmark
    python3 -m neurogenesis.word_forms.families_benchmark --final --out results/word_families_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.word_forms.benchmark import is_exception, with_rule
from neurogenesis.word_forms.families import OFTEN, Company, as_lessons, download_speech, find_past
from neurogenesis.word_forms.lessons import load_forms, stream
from neurogenesis.word_forms.spiking_families import find_past_spiking, hearings
from neurogenesis.word_forms.word_forms import Example, WordForms

HEARD = 10_000
Lessons = List[Tuple[Example, int]]


def practise(job: Tuple[int, Lessons, List[Example], List[Example]]) -> Dict[str, object]:
    seed, lessons, exceptions, new = job
    brain = WordForms(seed)
    for batch in stream(lessons, HEARD, seed):
        brain.hear(batch)
    said = brain.say([(e.base, "before") for e in exceptions])
    return {
        "exceptions_right": float(np.mean([a == e.form for a, e in zip(said, exceptions)])),
        "exceptions_by_rule": float(np.mean([a in with_rule(e.base, "before") for a, e in zip(said, exceptions)])),
        "new_words_right": float(np.mean([a == e.form for a, e in zip(brain.say([(e.base, "before") for e in new]), new)])),
        "said": {e.base: a for a, e in zip(said, exceptions)},
    }


def true_past() -> Dict[str, Set[str]]:
    true: Dict[str, Set[str]] = {}
    for e, _ in load_forms():
        if e.meaning == "before":
            true.setdefault(e.base, set()).add(e.form)
    return true


def match(job: Tuple[int, Company, Dict[str, np.ndarray]]) -> List[Tuple[str, str]]:
    seed, company, heard = job
    return [(m.base, m.form) for m in find_past_spiking(company, heard, seed)[1]]


def spiking(args: argparse.Namespace, sentences: List[List[str]], company: Company) -> int:
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    heard = hearings(sentences, company)
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        claims = list(pool.map(match, [(s, company, heard) for s in seeds]))
    true = true_past()
    right = [[c for c in found if c[1] in true.get(c[0], ())] for found in claims]
    report = {
        "seeds": list(seeds), "claimed": [len(c) for c in claims], "right": [len(r) for r in right],
        "went_with_go": [("go", "went") in c for c in claims], "claims": [[" ".join(c) for c in found] for found in claims],
    }
    print("claimed", report["claimed"], "right", report["right"], "went with go", report["went_with_go"])
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--speech", type=Path, default=Path("/tmp/neurogenesis_speech"), help="where the speech is kept")
    ap.add_argument("--spiking", action="store_true", help="only see how well spiking neurons find the exceptions")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    sentences = download_speech(args.speech)
    half = len(sentences) // 2
    sentences = sentences[half:] if args.final else sentences[:half]
    company = Company(sentences)
    if args.spiking:
        return spiking(args, sentences, company)
    regular, found = find_past(company)

    # Only from here on is the list of real forms looked at
    true = true_past()
    often = lambda w: w in company.index and company.heard[w] >= OFTEN   # noqa: E731
    there = [e for e, _ in load_forms() if e.meaning == "before" and is_exception(e) and e.base != e.form and often(e.base) and often(e.form)]
    right = [m for m in found if m.form in true.get(m.base, ())]
    report: Dict[str, object] = {
        "regular_pairs": len(regular), "regular_in_the_list": sum(f in true.get(b, ()) for b, f in regular),
        "exceptions_there": len(there), "exceptions_claimed": len(found), "exceptions_right": len(right),
        "right": [f"{m.base} {m.form}" for m in right], "wrong": [f"{m.base} {m.form}" for m in found if m not in right],
        "missed": [f"{e.base} {e.form}" for e in there if (e.base, e.form) not in {(m.base, m.form) for m in found}],
    }
    for k, v in report.items():
        print(k, v if isinstance(v, int) else ", ".join(v))

    lessons = {
        "worked out by itself": as_lessons(company, regular, found),
        "told": [(Example(b, "before", f), company.heard[f]) for b, fs in true.items() for f in fs if often(b) and f in company.index],
    }
    heard = {e.base for v in lessons.values() for e, _ in v}
    new = [e for e, _ in load_forms() if e.meaning == "before" and not is_exception(e) and e.base not in heard]
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    print("new regular words:", len(new))
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        for name, words in lessons.items():
            rows = list(pool.map(practise, [(s, words, there, new) for s in seeds]))
            report[name] = {
                k: [round(float(f([r[k] for r in rows])), 4) for f in (np.mean, np.std)] for k in ("exceptions_right", "exceptions_by_rule", "new_words_right")
            }
            print(name, report[name], {w: [r["said"].get(w) for r in rows] for w in ("go", "come", "take", "eat")})
    if args.out:
        args.out.write_text(json.dumps({"seeds": list(seeds), "new_words": len(new), **report}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
