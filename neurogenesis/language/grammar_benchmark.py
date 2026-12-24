"""
Does a brain that only ever heard real sentences tell a grammatical sentence from an
ungrammatical one that it never heard?

Each brain is new. It hears a sample of what parents said to their children (AO-CHILDES), sorts
the words into kinds, and learns to expect what comes next (`listener.raise_listener`). It then
takes the sentence pairs of the shared language test (`language_test`), and one more test:

  swapped     real sentences that no brain heard, against the same with two neighbours swapped

  spiking     the circuit of `grammar.SentenceCircuit`; it judges sentences and does nothing else
  joined      the talking brain of PR 14 with that circuit as its ear for grammar: it takes the whole test
  no memory   the same without the slow memory of what was said earlier in the sentence
  usage kinds the same with the kinds of words from `word_kinds`
  three words counting which word followed which two (a word trigram with back-off) on the same
              sentences; arithmetic, not neurons: the usual yardstick for "only local word order"

Seeds follow `fair_benchmark`. Tune on DEV_SEEDS with the practice items. `--final` takes the
locked final items on FINAL_SEEDS, for the joined brain only, and is recorded in the ledger:
use it once, to report a finished change.

    python3 -m neurogenesis.language.grammar_benchmark                      # about 40 min on 4 cores
    python3 -m neurogenesis.language.grammar_benchmark --final --note "..." --out results/grammar_final.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from neurogenesis.language import corpus
from neurogenesis.language.grammar import SentenceCircuit
from neurogenesis.language.listener import HEARD, HEARD_FOR_KINDS, GrammarEar, TalkerWithEar, raise_listener
from neurogenesis.language_test.models import Model
from neurogenesis.language_test.run import DEV_SEEDS, FINAL_SEEDS, take_test

NO_MEMORY = tuple(u for u in SentenceCircuit.USE if u not in ("M", "MX"))
N_SWAPPED = 600


class ThreeWords(Model):
    """Counting which word followed which two, backing off to one and to none."""
    name = "three_words"

    def __init__(self, heard: Sequence[Sequence[str]]):
        self.counts = [Counter(), Counter(), Counter()]
        for s in heard:
            t = ("<s>", "<s>") + tuple(s)
            for i in range(2, len(t)):
                for o in range(3):
                    self.counts[o][t[i - o:i + 1]] += 1
        self.context = [Counter(), Counter(), Counter()]
        for o in (1, 2):
            for gram, n in self.counts[o].items():
                self.context[o][gram[:-1]] += n
        self.total = sum(self.counts[0].values())

    def wrongness(self, sentences: Sequence[Sequence[str]]) -> np.ndarray:
        out = []
        for s in sentences:
            t, logp = ("<s>", "<s>") + tuple(s), 0.0
            for i in range(2, len(t)):
                p, back = None, 1.0
                for o in (2, 1, 0):
                    n = self.counts[o].get(t[i - o:i + 1], 0)
                    if n:
                        p = back * n / (self.context[o][t[i - o:i]] if o else self.total)
                        break
                    back *= 0.4
                logp += np.log(p if p is not None else back / (10 * self.total))
            out.append(-logp)
        return np.array(out)

    judge = GrammarEar.judge
    choose = GrammarEar.choose
    speak = GrammarEar.speak

    @property
    def circuit(self):
        return self


def make(column: str, n_heard: int, notes: Optional[Path] = None):
    def one(seed: int) -> Model:
        if column == "joined":
            from neurogenesis.language_test.run import _talking

            model: Model = TalkerWithEar(_talking(seed), raise_listener(seed, n_heard))
        elif column == "three words":
            model = ThreeWords(corpus.split_childes(seed, max(n_heard, HEARD_FOR_KINDS))[0][:n_heard])
        else:
            model = GrammarEar(raise_listener(
                seed, n_heard, kinds="usage" if column == "usage kinds" else "company",
                use=NO_MEMORY if column == "no memory" else None,
            ))
        model.name = column
        # the extra test rides along: real unheard sentences against the same with two neighbours swapped
        unheard = corpus.split_childes(seed, max(n_heard, HEARD_FOR_KINDS))[1][:N_SWAPPED]
        rng = np.random.default_rng(seed)
        w = model.circuit.wrongness([s for u in unheard for s in (u, corpus.swapped(u, rng))])
        model.swapped = float(np.mean(np.where(w[0::2] < w[1::2], 1.0, np.where(w[0::2] == w[1::2], 0.5, 0.0))))
        print(f"{column} seed {seed}: swapped {model.swapped:.3f}", flush=True)
        if notes is not None:
            with notes.open("a") as f:
                f.write(json.dumps({"column": column, "seed": seed, "swapped": model.swapped}) + "\n")
        return model
    return one


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="the locked final items on the final seeds; recorded in the ledger")
    ap.add_argument("--note", default="", help="with --final: what finished change this reports")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--heard", type=int, default=HEARD, help="sentences each brain hears")
    ap.add_argument("--columns", nargs="*", default=None)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = tuple(args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS))
    columns = args.columns or (["joined"] if args.final else ["spiking", "no memory", "usage kinds", "three words"])
    corpus.childes()   # download before the workers start
    results: Dict[str, Any] = {}
    notes = args.out.with_suffix(".swapped.jsonl") if args.out else None
    if notes is not None:
        notes.parent.mkdir(parents=True, exist_ok=True)
        notes.write_text("")
    for column in columns:
        out = take_test(make(column, args.heard, notes), seeds, args.final, args.workers, args.note, name=column)
        results[column] = {k: out[k] for k in ("overall", "sections", "parts", "topics", "speaking", "seeds", "test", "per_seed") if k in out}
        print(column, "overall", round(100 * out["overall"][0], 1), {k: round(100 * v[0], 1) for k, v in out["parts"].items()}, flush=True)
    if args.out and notes is not None:
        rows = [json.loads(line) for line in notes.read_text().splitlines()]
        notes.unlink()
        for column in results:
            scores = [r["swapped"] for r in rows if r["column"] == column]
            results[column]["swapped"] = [round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)]
            results[column]["swapped_per_seed"] = {str(r["seed"]): r["swapped"] for r in rows if r["column"] == column}
        args.out.write_text(json.dumps({"sentences_heard": args.heard, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
