"""
How well a brain holds thousands of real words, as their number grows.

Every brain learns its own random choice of words in its own order. After each stage it is tested on
words from all lessons so far and on the very first ones, which shows whether later words crowd
them out. Same seeds as `fair_benchmark`.

    python3 -m neurogenesis.language.words_benchmark            # tuning seeds
    python3 -m neurogenesis.language.words_benchmark --final --out results/words_final.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.sparse as sp

from neurogenesis.language.word_store import N_PAIRS, WordStore, letter_pairs, real_words
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

STAGES = (1000, 3000, 10000, 30000)
FIRST = 500        # the words whose fate is followed from the start
N_TEST = 500
LESSON = 100       # words taught together

_ABC = "abcdefghijklmnopqrstuvwxyz"


def misspell(word: str, rng: np.random.Generator) -> str:
    """One letter wrong, missing, doubled or swapped with the next."""
    i = int(rng.integers(len(word) - 1))
    kind = int(rng.integers(4))
    if kind == 0:
        return word[:i] + _ABC[int(rng.integers(26))] + word[i + 1:]
    if kind == 1:
        return word[:i] + word[i + 1:]
    if kind == 2:
        return word[:i] + word[i] + word[i:]
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def _by_computation(patterns: Sequence[np.ndarray], n: int, queries: Sequence[np.ndarray]) -> List[int]:
    """The pattern most like each query, comparing all of them exactly: as good as any store can be."""
    def table(rows: Sequence[np.ndarray]) -> sp.csr_matrix:
        sizes = np.array([len(r) for r in rows])
        values = np.repeat(1.0 / np.sqrt(np.maximum(sizes, 1)), sizes)
        return sp.csr_matrix((values, np.concatenate(rows), np.concatenate([[0], np.cumsum(sizes)])), (len(rows), n))
    return np.asarray((table(queries) @ table(patterns).T).toarray().argmax(axis=1)).tolist()


def _test(store: WordStore, words: Sequence[str], meaning: Dict[str, Set[str]], taught: Set[str], rng: np.random.Generator) -> Dict[str, float]:
    known = set(store.words)
    heard = store.hear(words)
    described = store.describe(words)

    long = [w for w in words if len(w) >= 5]
    wrong = [misspell(w, rng) for w in long]
    pairs = [(w, m) for w, m in zip(long, wrong) if m not in known]
    guessed = store.hear([m for _, m in pairs], certain_only=False)
    noticed = store.hear([m for _, m in pairs])

    spellings = [letter_pairs(w) for w in store.words]
    best = _by_computation(spellings, N_PAIRS, [letter_pairs(m) for _, m in pairs])

    cell = {w: i for i, w in enumerate(store.words)}
    told = [w for w in store.words if w in taught]

    def named(share: float) -> Tuple[float, float]:
        parts = [list(rng.permutation(sorted(meaning[w]))[: max(1, round(share * len(meaning[w])))]) for w in words]
        # Words that are described alike (synonyms) are equally right
        def right(names: Sequence[Optional[str]]) -> float:
            return float(np.mean([n is not None and meaning.get(n) == meaning[w] for n, w in zip(names, words)]))

        computed = _by_computation([np.array([cell[d] for d in meaning[w]]) for w in told], len(cell), [np.array([cell[d] for d in p]) for p in parts])
        return right(store.name(parts)), right([told[i] for i in computed])

    half, half_computed = named(0.5)

    return {
        "recognised": float(np.mean([h == w for h, w in zip(heard, words)])),
        "misspelled_recognised": float(np.mean([g == w for g, (w, _) in zip(guessed, pairs)])),
        "misspelled_by_computation": float(np.mean([store.words[b] == w for b, (w, _) in zip(best, pairs)])),
        "misspelled_noticed": float(np.mean([n is None for n in noticed])),
        "described_exactly": float(np.mean([d == meaning[w] for d, w in zip(described, words)])),
        "named_from_description": named(1.0)[0],
        "named_from_half_of_it": half,
        "half_by_computation": half_computed,
    }


def run_brain(seed: int, stages: Sequence[int] = STAGES) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    lexicon = real_words()
    lexicon = [lexicon[i] for i in rng.permutation(len(lexicon))]
    meaning = {w: set(d) for w, d in lexicon}
    store = WordStore(seed=seed)
    out: List[Dict[str, object]] = []
    done = 0
    for stage in stages:
        t0 = time.perf_counter()
        for i in range(done, stage, LESSON):
            store.learn(lexicon[i:min(i + LESSON, stage)])
        learn_ms = 1000 * (time.perf_counter() - t0) / (stage - done)
        done = stage
        taught = [w for w, _ in lexicon[:done]]
        everything = _test(store, [taught[i] for i in rng.choice(done, N_TEST, replace=False)], meaning, set(taught), rng)
        first = _test(store, taught[:FIRST], meaning, set(taught), rng)

        t0 = time.perf_counter()
        for w in taught[:50]:
            store.describe([w])
        understand_ms = 1000 * (time.perf_counter() - t0) / 50
        t0 = time.perf_counter()
        for w in taught[:50]:
            store.name([sorted(meaning[w])])
        name_ms = 1000 * (time.perf_counter() - t0) / 50
        out.append({
            "words_taught": done, "words_held": len(store.words), "neurons": store.n_neurons, "synapses": store.n_synapses,
            "synapses_if_all_linked": store.net.populations["LETTERS"].size * len(store.words) + 2 * len(store.words) ** 2,
            "learn_ms_per_word": learn_ms, "understand_ms": understand_ms, "name_ms": name_ms,
            "all": everything, "first": first,
        })
    return out


def _mean(runs: Sequence[object]) -> object:
    if isinstance(runs[0], dict):
        return {k: _mean([r[k] for r in runs]) for k in runs[0]}
    return {"mean": float(np.mean(runs)), "sd": float(np.std(runs))}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="use the final seeds, only to report a finished change")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers) as pool:
        brains = list(pool.map(run_brain, seeds))
    stages = [_mean([b[k] for b in brains]) for k in range(len(STAGES))]
    for s in stages:
        m = {k: v["mean"] for k, v in s.items() if "mean" in v}
        print(f"\n{m['words_taught']:.0f} words taught, {m['words_held']:.0f} held: {m['neurons']:.0f} neurons, {m['synapses']:.0f} synapses "
              f"({m['synapses_if_all_linked']:.0f} if all were linked)")
        print(f"  per word: learn {m['learn_ms_per_word']:.1f} ms, understand {m['understand_ms']:.1f} ms, name {m['name_ms']:.1f} ms")
        for k in s["all"]:
            print(f"  {k:26s} {s['all'][k]['mean']:6.1%} ± {s['all'][k]['sd']:.1%}   first {FIRST}: {s['first'][k]['mean']:6.1%}")
    if args.out:
        args.out.write_text(json.dumps({"seeds": list(seeds), "stages": stages, "brains": brains}, indent=1))


if __name__ == "__main__":
    main()
