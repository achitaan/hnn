"""
A small offline check of sentence capacity on ALFRED household instructions.

    python3 -m neurogenesis.language.instruction_sizes --out results/instruction_sizes_practice.json

Every brain sees the same practice pairs. For each seed, sort words by the same 2,000 training
instructions, then teach word order on the first 500 or all 2,000. Compare each original instruction
with one swap of adjacent words. Ties count half. The trigram baseline only reads the sentences
used for word order. This tests adjacent word order in short commands. General grammar,
instruction comprehension and performance in unseen homes require other tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.language import corpus, instructions
from neurogenesis.language.grammar import SentenceCircuit, common_words
from neurogenesis.language.grammar_benchmark import ThreeWords
from neurogenesis.language.listener import find_kinds
from neurogenesis.language.size_benchmark import summarize
from neurogenesis.language_test.run import DEV_SEEDS
from neurogenesis.mind.gist import words_of

BUDGETS = (500, 2000)
SIZES = (1, 2)


def _sentences(split: str) -> List[corpus.Sentence]:
    # Drop the outcome label. Every handled thing has the same name.
    lines = (tuple(w for w in words_of(text.replace("{a}", "object")) if w.isalpha()) + (".",)
             for _, text in instructions.heard(split))
    return list(dict.fromkeys(s for s in lines if 4 <= len(s) <= 14 and len(set(s[:-1])) > 1))


def examples() -> Tuple[List[corpus.Sentence], List[corpus.Pair]]:
    train = _sentences("train")
    seen = set(train)
    rng = np.random.default_rng(0)
    pairs = [(s, corpus.swapped(s, rng)) for s in _sentences("valid_seen") if s not in seen]
    return train, [(s, t) for s, t in pairs if t not in seen]


def _baseline(train: List[corpus.Sentence], pairs: List[corpus.Pair]) -> float:
    scores = ThreeWords(train).wrongness([s for pair in pairs for s in pair])
    good, bad = scores[::2], scores[1::2]
    return float(np.mean((good < bad) + 0.5 * (good == bad)))


def run() -> Dict[str, Any]:
    train, pairs = examples()
    if len(train) < max(BUDGETS) or not pairs:
        raise ValueError("insufficient training instructions or held-out pairs")
    rows = []
    for seed in DEV_SEEDS:
        pool = [train[i] for i in np.random.default_rng(seed).permutation(len(train))[:max(BUDGETS)]]
        kind_of, guess, _ = find_kinds(pool, seed)
        common = common_words(pool)
        for n in BUDGETS:
            trigram = _baseline(pool[:n], pairs)
            for size in SIZES:
                circuit = SentenceCircuit(kind_of, common, seed, guess=guess, size=size)
                circuit.listen(pool[:n])
                scores = circuit.prefers(pairs)
                e = circuit.expecting
                assert e.net.verify_dales_law()
                row = {"seed": seed, "size": size, "heard": n, "swapped": float(scores.mean()), "trigram": trigram,
                       "ties": int((scores == 0.5).sum()), "synapses_used": len(e.cues) * len(e.things),
                       "synapses_made": len(e.net.syn_weight)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    return {"final": False, "source": "ALFRED train and valid_seen", "pairs": len(pairs), "word_kind_sentences": max(BUDGETS),
            "seeds": list(DEV_SEEDS), "summary": summarize(rows), "rows": rows}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = run()
    print(json.dumps(result["summary"], indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
