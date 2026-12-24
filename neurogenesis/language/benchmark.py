"""
How well do the kinds of words that the brain finds by itself agree with those of linguists?

Each brain listens to 4.3 million words of real speech to children (see `childes`), with a random
tenth of all words left out as if never heard. The tags of the linguists are used only here:
every kind is named after the tag that most of its words have in the tagged training speech, and
then scored on speech from other families. Reported are

  four kinds   things (nouns and names), actions (verbs), qualities (adjectives), all others
  balanced     the same, averaged over the four, so that guessing the most common one scores 25%
  all tags     the 15 or so universal parts of speech
  new words    of the words left out, those that are things, actions or qualities: the kind the
               brain gives them after 1, 3 or 10 uses

next to

  one kind     the most common answer for everything
  k-means      a standard clustering method, given the same remembered uses and as many clusters
  untrained    the same circuit before it listened
  best         the tag that each word most often has: the limit for anything that gives each word one kind

    python3 -m neurogenesis.language.benchmark            # DEV_SEEDS on development speech
    python3 -m neurogenesis.language.benchmark --final --out results/word_kinds_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.language.childes import heard_speech, tagged_speech
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

FOUR = {"NOUN": "thing", "PROPN": "thing", "VERB": "action", "ADJ": "quality"}
Labels = Dict[str, int]                      # the kind of each word
Words = Sequence[Tuple[str, str]]


def in_four(tag: str) -> str:
    return FOUR.get(tag, "other")


def named(labels: Labels, tagged: Words, coarse: Callable[[str], str]) -> Dict[int, str]:
    seen: Dict[int, Counter] = defaultdict(Counter)
    for word, tag in tagged:
        if word in labels:
            seen[labels[word]][coarse(tag)] += 1
    return {k: c.most_common(1)[0][0] for k, c in seen.items()}


def agreement(labels: Labels, learn: Words, test: Words) -> Dict[str, float]:
    """Words without a kind count as wrong."""
    out = {}
    for name, coarse in (("four kinds", in_four), ("all tags", str)):
        names = named(labels, learn, coarse)
        hits: Dict[str, List[bool]] = defaultdict(list)
        for word, tag in test:
            hits[coarse(tag)].append(names.get(labels.get(word, -1)) == coarse(tag))
        out[name] = float(np.mean([h for v in hits.values() for h in v]))
        if name == "four kinds":
            out["balanced"] = float(np.mean([np.mean(v) for v in hits.values()]))
            out.update({f"  {k}": float(np.mean(v)) for k, v in sorted(hits.items())})
    return out


def k_means(brain: WordKinds, seed: int, rounds: int = 30, starts: int = 3) -> Labels:
    """Clusters of words by the share of each neighbour in their remembered uses (square roots, unit length)."""
    words = [w for w in brain.kind_of]
    rng = np.random.default_rng(seed)
    x = np.zeros((len(words), 2 * brain.n_neighbours), dtype=np.float32)
    for i, w in enumerate(words):
        for side in (0, 1):
            use = brain.uses[w][:, side]
            np.add.at(x[i], use[use >= 0] + side * brain.n_neighbours, 1.0)
    x = np.sqrt(x)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    best, best_fit = np.zeros(len(words), dtype=int), -1.0
    for _ in range(starts):
        centres = x[rng.choice(len(x), brain.n_kinds, replace=False)]
        for _ in range(rounds):
            near = x @ centres.T
            label = near.argmax(axis=1)
            for k in range(brain.n_kinds):
                if (label == k).any():
                    centres[k] = x[label == k].sum(axis=0)
            centres /= np.maximum(np.linalg.norm(centres, axis=1, keepdims=True), 1e-9)
        if (fit := float(near.max(axis=1).mean())) > best_fit:
            best, best_fit = label, fit
    return dict(zip(words, best.tolist()))


def new_words(brain: WordKinds, left_out: frozenset, utterances: Sequence[Sequence[str]], tagged: Words, seed: int) -> Dict[str, float]:
    tags: Dict[str, Counter] = defaultdict(Counter)
    for word, tag in tagged:
        if word in left_out:
            tags[word][in_four(tag)] += 1
    truth = {w: c.most_common(1)[0][0] for w, c in tags.items() if c.total() >= 3 and c.most_common(1)[0][1] >= 0.8 * c.total()}
    uses: Dict[str, List[Tuple[int, int]]] = {w: [] for w, kind in truth.items() if kind != "other"}
    for n, u in enumerate(utterances):
        for i, w in enumerate(u):
            if w in uses:
                uses[w].append((n, i))
    rng = np.random.default_rng(seed)
    words = sorted(w for w in uses if len(uses[w]) >= 10)
    shown = {w: np.array([brain.around(utterances[n])[i] for n, i in (uses[w][j] for j in rng.permutation(len(uses[w]))[:10])]) for w in words}
    names = named(brain.kind_of, tagged, in_four)
    right = np.array([truth[w] for w in words])
    out = {"n new words": float(len(words)), "new words, one kind": max(float(np.mean(right == k)) for k in set(right))}
    for n in (1, 3, 10):
        said = np.array([names.get(-1 if k is None else k, "") for k in brain.guess([shown[w][:n] for w in words])])
        out[f"new words, {n} uses"] = float(np.mean(said == right))
        out[f"new words, {n} uses, balanced"] = float(np.mean([np.mean(said[right == k] == k) for k in sorted(set(right))]))
        for k in sorted(set(right)):
            out[f"  {k}, {n} uses"] = float(np.mean(said[right == k] == k))
    return out


def run_job(job: Tuple[int, str]) -> Dict[str, Any]:
    seed, split = job
    utterances = heard_speech()
    learn = [x for u in tagged_speech("train") for x in u]
    test = [x for u in tagged_speech(split) for x in u]
    rng = np.random.default_rng(seed + 70_000)
    left_out = frozenset(w for w in sorted({w for u in utterances for w in u}) if rng.random() < 0.1)
    brain = WordKinds(seed)
    brain.listen(utterances, unfamiliar=left_out)
    if not brain.net.verify_dales_law():
        raise AssertionError("Dale's law is broken")
    known = [x for x in test if x[0] not in left_out]
    fresh = WordKinds(seed)
    minds = [brain._comes_to_mind(brain.uses[w]) for w in brain.kind_of]
    guesses = [k for i in range(0, len(minds), 32) for k in fresh._decide(minds[i:i + 32], "USED")]
    out: Dict[str, Any] = {
        "seed": seed, "words with a kind": len(brain.kind_of),
        "known words": {
            "brain": agreement(brain.kind_of, learn, known), "k-means": agreement(k_means(brain, seed), learn, known),
            "untrained": agreement({w: k for w, k in zip(brain.kind_of, guesses) if k is not None}, learn, known),
            "one kind": agreement(dict.fromkeys(brain.kind_of, 0), learn, known),
            "best": agreement({w: i for i, w in enumerate(brain.kind_of)}, learn, known),
        },
    }
    out["new words"] = new_words(brain, left_out, utterances, [*learn, *test], seed)
    # Words that were never heard at all, and rarely heard ones: whatever the brain makes of the uses it remembers
    for word in {w for w, _ in known if w not in brain.kind_of}:
        brain.kind(word)
    out["known words"]["brain, rare words too"] = agreement(brain.kind_of, learn, known)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and the test families")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds, split = (FINAL_SEEDS, "test") if args.final else (DEV_SEEDS, "dev")
    heard_speech()    # download once, before the brains start
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, [(s, split) for s in seeds]))

    def spread(values: Sequence[float]) -> List[float]:
        return [round(float(np.mean(values)), 4), round(float(np.std(values)), 4)]

    known = {who: {k: spread([r["known words"][who][k] for r in rows]) for k in rows[0]["known words"][who]} for who in rows[0]["known words"]}
    new = {k: spread([r["new words"][k] for r in rows]) for k in rows[0]["new words"]}
    for who, scores in known.items():
        print(f"{who:24s}" + "  ".join(f"{k.strip()} {100 * m:.1f}±{100 * d:.1f}" for k, (m, d) in scores.items()))
    for k, (m, d) in new.items():
        print(f"{k:36s}" + (f"{m:.0f}" if k.startswith("n ") else f"{100 * m:.1f}±{100 * d:.1f}"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "speech": split, "known_words": known, "new_words": new, "per_seed": rows}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
