"""
Does the brain find the words in speech without spaces?

    python3 -m neurogenesis.listening.benchmark            # tuning seeds and tuning speech
    python3 -m neurogenesis.listening.benchmark --final    # only to report a finished change

Every seed is a new brain that hears its own four fifths of the training speech, in its own order,
and is then tested on separate utterances. Complete sequences of sounds can recur across these splits.
The competition results also score utterances whose complete sound sequence is new to that brain.
A word counts as found only when both its ends are right and no break is put inside it. Ends of
utterances are given to everyone, so they are left out of the scores for breaks.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from multiprocessing import Pool
from typing import Callable, Dict, List, Sequence, Set, Tuple

import numpy as np

from neurogenesis.listening.speech import FINAL_FROM, TUNING_FROM, Heard, fetch, misheard, named_like_readers, read_aloud, readers, said_to_babies
from neurogenesis.listening.word_finder import WordFinder, settle
from neurogenesis.listening.word_memory import VOWELS, WordMemory
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

HEAD_START = {"syllables to babies": 4.0, "sounds to babies": 2.3, "sounds read aloud": 3.6}   # set on tuning speech
MISHEARD = (0.1, 0.2, 0.3, 0.5)
WITHOUT = {   # the brain with one part taken away, each with the head starts that suit what is left (tuning speech)
    "without expectation": (dict(expectation=False), {"syllables to babies": 2.2, "sounds to babies": 2.3, "sounds read aloud": 3.5}),
    "without own breaks": (dict(own_breaks=False), {"syllables to babies": 12.0, "sounds to babies": 6.5, "sounds read aloud": 8.0}),
}
COMPETE = {"then its words compete": VOWELS, "then its words compete, any sound may be a word": None}
Breaks = List[List[bool]]


# -- Scores ------------------------------------------------------------------
def _words(ends: Sequence[bool]) -> List[Tuple[int, int]]:
    at = [0] + [i for i, e in enumerate(ends, start=1) if e] + [len(ends) + 1]
    return list(zip(at, at[1:]))


def score(heard: List[Heard], found: Breaks) -> Dict[str, float]:
    right = put = real = b_right = b_put = b_real = 0
    said: Set[tuple] = set()
    thought: Set[tuple] = set()
    for h, f in zip(heard, found, strict=True):
        if len(h.ends) != len(f) or len(f) != max(len(h.sounds) - 1, 0):
            raise ValueError("one boundary decision is needed between every pair of adjacent sounds")
        if not h.sounds:
            continue
        a, b = _words(h.ends), _words(f)
        right += len(set(a) & set(b)); put += len(b); real += len(a)
        b_right += sum(x and y for x, y in zip(h.ends, f)); b_put += sum(f); b_real += sum(h.ends)
        said |= {h.sounds[i:j] for i, j in a}
        thought |= {h.sounds[i:j] for i, j in b}
    f1 = lambda r, p, q: 200.0 * r / max(p + q, 1)
    return {
        "words": f1(right, put, real), "breaks": f1(b_right, b_put, b_real),
        "breaks_right": 100.0 * b_right / max(b_put, 1), "breaks_found": 100.0 * b_right / max(b_real, 1),
        "vocabulary": f1(len(said & thought), len(said), len(thought)),
    }


def _competition_scores(heard: List[Tuple[str, ...]], test: List[Heard], before: Breaks, after: Breaks) -> Dict[str, float]:
    """Compare the two stages on identical inputs, including those not repeated from training."""
    result = score(test, after)
    result["words_before_competition"] = score(test, before)["words"]
    known = set(heard)
    for name, repeated in (("unseen", False), ("repeated", True)):
        indices = [i for i, h in enumerate(test) if (h.sounds in known) == repeated]
        subset = [test[i] for i in indices]
        result[f"{name}_utterances"] = len(subset)
        result[f"words_{name}"] = score(subset, [after[i] for i in indices])["words"]
        result[f"words_{name}_before_competition"] = score(subset, [before[i] for i in indices])["words"]
    return result


# -- Known ways to find words --------------------------------------------------
def _transitions(learn: List[Heard]) -> Dict[str, Callable[[str, str], float]]:
    one, two = Counter(), Counter()
    left, right = Counter(), Counter()
    for h in learn:
        one.update(h.sounds)
        for a, b in zip(h.sounds, h.sounds[1:]):
            two[a, b] += 1; left[a] += 1; right[b] += 1
    n = sum(one.values())
    return {
        "forward": lambda a, b: two[a, b] / max(left[a], 1),
        "backward": lambda a, b: two[a, b] / max(right[b], 1),
        "information": lambda a, b: float(np.log((two[a, b] + 0.1) * n / ((one[a] + 1) * (one[b] + 1)))),
    }


def _dips(p: List[float]) -> List[bool]:
    return [0 < i < len(p) - 1 and p[i] < p[i - 1] and p[i] < p[i + 1] for i in range(len(p))]


def puddle(learn: List[Heard], test: List[Heard], edge: int) -> Breaks:
    """PUDDLE (Monaghan and Christiansen 2010): keep whole utterances, and find known ones inside others."""
    known: Counter = Counter()
    begin, end = set(), set()

    def cut(u: tuple, learning: bool) -> List[bool]:
        n, start, i, ends = len(u), 0, 0, [False] * len(u)
        while i < n:
            inside = sorted(((known[u[i:j]], j) for j in range(i + 1, n + 1) if u[i:j] in known), reverse=True)
            for _, j in inside:
                if (i == 0 or u[max(0, i - edge):i] in end) and (j == n or u[j:j + edge] in begin):
                    if i > start:
                        ends[i - 1] = True
                    ends[j - 1] = True
                    start = i = j
                    break
            else:
                i += 1
        ends[-1] = True
        if learning:
            for a, b in _words(ends[:-1]):
                known[u[a:b]] += 1
                if b - a >= edge:
                    begin.add(u[a:a + edge]); end.add(u[b - edge:b])
        return ends[:-1]

    for h in learn:
        cut(h.sounds, True)
    return [cut(h.sounds, False) for h in test]


def known_ways(learn: List[Heard], test: List[Heard], tune: List[Heard], seed: int, edge: int) -> Dict[str, Breaks]:
    rng = random.Random(seed)
    share = sum(sum(h.ends) for h in test) / max(sum(len(h.ends) for h in test), 1)
    p = _transitions(learn)
    pairs = lambda h: list(zip(h.sounds, h.sounds[1:]))
    out = {
        "a break after every one": [[True] * len(h.ends) for h in test],
        "random, right number of breaks": [[rng.random() < share for _ in h.ends] for h in test],
        "dips in transition probability": [_dips([p["forward"](a, b) for a, b in pairs(h)]) for h in test],
        "PUDDLE": puddle(learn, test, edge),
    }
    # The brain's head start is set on tuning speech, so these get the same: the level that is best there.
    for name in ("forward", "backward", "information"):
        values = [[p[name](a, b) for a, b in pairs(h)] for h in tune]
        levels = np.quantile(np.concatenate([v for v in values if v]), np.linspace(0.05, 1.0, 39))
        best = max(levels, key=lambda x: score(tune, [[v <= x for v in vs] for vs in values])["words"])
        label = {"forward": "low transition probability", "backward": "low backward probability", "information": "low mutual information"}[name]
        out[label + ", tuned level"] = [[p[name](a, b) <= best for a, b in pairs(h)] for h in test]
    return out


# -- The infants' experiment --------------------------------------------------
def made_up_stream(words: int, seed: int) -> Heard:
    """Two minutes of four made-up words without a single pause, as in Saffran, Aslin and Newport (1996)."""
    rng = random.Random(seed)
    kinds = [("tu", "pi", "ro"), ("go", "la", "bu"), ("bi", "da", "ku"), ("pa", "do", "ti")]
    said: List[Tuple[str, ...]] = []
    for _ in range(words):
        said.append(rng.choice([w for w in kinds if not said or w != said[-1]]))
    return Heard(tuple(x for w in said for x in w), tuple(i % 3 == 2 for i in range(3 * words - 1)))


def infants(seeds: Sequence[int]) -> Dict[str, List[float]]:
    """Words right in a second stream after hearing one, for a new brain per seed, by expectation alone and with everything."""
    out: Dict[str, List[float]] = {}
    for name, parts in (("expectation alone", dict(runs=False)), ("everything", {})):
        for seed in seeds:
            heard, test = made_up_stream(180, 2 * seed), made_up_stream(180, 2 * seed + 1)
            brain = settle([heard.sounds], seed=seed, **parts)
            out.setdefault(name, []).append(score([test], brain.breaks([test.sounds]))["words"])
    return out


# -- Runs --------------------------------------------------------------------
def speech_for(setting: str, seed: int, final: bool) -> Tuple[List[Heard], List[Heard], List[Heard]]:
    """What this brain hears, what it is tested on, and tuning speech."""
    rng = random.Random(seed)
    if setting == "sounds read aloud":
        by = read_aloud()
        learn, tune, last = readers(list(by))
        if final:
            learn = learn + tune
        rng.shuffle(learn)
        gather = lambda names: [h for n in names for h in by[n]]
        return gather(learn[: round(0.8 * len(learn))]), gather(last if final else tune), gather(tune)
    every = said_to_babies("syllable" if setting.startswith("syllables") else "sound")
    until = FINAL_FROM if final else TUNING_FROM
    talks = [every[i:i + 200] for i in range(0, until, 200)]
    rng.shuffle(talks)
    tune = every[TUNING_FROM:FINAL_FROM]
    return [h for t in talks[: round(0.8 * len(talks))] for h in t], every[FINAL_FROM:] if final else tune, tune


def _one(job) -> Tuple[str, str, int, Dict[str, Dict[str, float]]]:
    setting, what, seed, final, head_start, parts, share = job
    learn, test, tune = speech_for(setting, seed, final)
    if what == "known ways":
        found = known_ways(learn, test, tune, seed, 1 if setting.startswith("syllables") else 2)
        return setting, what, seed, {name: score(test, f) for name, f in found.items()}
    if share:
        learn, test = misheard(learn, share, seed), misheard(test, share, seed + 1)
    if what == "competition":
        if setting == "sounds to babies":
            learn, test = named_like_readers(learn), named_like_readers(test)
        heard = [h.sounds for h in learn]
        brain = WordFinder(seed=seed, head_start=head_start)
        brain.listen(heard)
        # Compare on the same phoneme inventory. Mapping the child-directed
        # corpus to readers' sounds merges a few distinct source symbols.
        probes = [h.sounds for h in test]
        before = brain.breaks(probes)
        initial = brain.breaks(heard)
        assert brain.net.verify_dales_law()
        # Both variants start with exactly the same boundary decisions.
        results = {}
        for name, vowels in parts.items():
            memory = WordMemory(vowels)
            memory.listen(heard, initial)
            result = _competition_scores(heard, test, before, memory.breaks(probes))
            result["spikes_per_utterance"] = memory.race.spikes / max(memory.race.runs, 1)
            assert memory.race.net is None or memory.race.net.verify_dales_law()
            results[name] = result
        return setting, what, seed, results
    if head_start is None:
        brain = settle([h.sounds for h in learn], seed=seed)
    else:
        brain = WordFinder(seed=seed, head_start=head_start, **parts)
        brain.listen([h.sounds for h in learn])
    result = score(test, brain.breaks([h.sounds for h in test]))
    assert brain.net.verify_dales_law()
    result["neurons"], result["utterances"] = len(brain.cues) + 3, len(learn)
    result["head_start"] = brain.head_start
    return setting, what, seed, {what: result}


def run(seeds: Sequence[int], final: bool, settings: Sequence[str], processes: int = 4, only: Sequence[str] = ()) -> Dict[str, Dict]:
    jobs = []
    compete = {name: vowels for name, vowels in COMPETE.items() if not only or name in only}
    for setting in settings:
        h = HEAD_START[setting]
        for seed in seeds:
            jobs.append((setting, "known ways", seed, final, h, {}, 0.0))
            jobs.append((setting, "brain", seed, final, h, {}, 0.0))
            jobs += [(setting, "brain " + k, seed, final, starts[setting], parts, 0.0) for k, (parts, starts) in WITHOUT.items()]
            jobs.append((setting, "brain, settled by itself", seed, final, None, {}, 0.0))
            if compete and not setting.startswith("syllables"):   # with syllables it is worse: 86.0 against 91.0 on tuning seeds
                jobs.append((setting, "competition", seed, final, h, compete, 0.0))
            if setting == "sounds read aloud":
                jobs += [(setting, f"brain, {s:.0%} of sounds misheard", seed, final, h, {}, s) for s in MISHEARD]
    if only:
        jobs = [j for j in jobs if j[1] in only or j[1] == "competition"]
    # Sparse Git checkouts must finish before workers read the same cache.
    for source in sorted({"books" if j[0] == "sounds read aloud" else "babies" for j in jobs}):
        fetch(source)
    out: Dict[str, Dict] = {s: {} for s in settings}
    with Pool(processes) as pool:
        for setting, _, seed, results in pool.imap_unordered(_one, jobs):
            for name, r in results.items():
                out[setting].setdefault(name, {})[str(seed)] = r
    for table in out.values():
        for name, by_seed in table.items():
            rows = [by_seed[str(s)] for s in seeds]
            by_seed["mean"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            by_seed["sd"] = {k: float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in rows[0]}
    return out


def show(out: Dict[str, Dict]) -> None:
    for setting, table in out.items():
        print(f"\n{setting:42s}  words  (sd)  breaks right/found  vocabulary")
        for name, r in sorted(table.items(), key=lambda x: -x[1]["mean"]["words"]):
            m = r["mean"]
            print(f"  {name:40s} {m['words']:5.1f} ({r['sd']['words']:4.1f})   {m['breaks_right']:5.1f} / {m['breaks_found']:5.1f}      {m['vocabulary']:5.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--settings", nargs="*", default=list(HEAD_START))
    ap.add_argument("--only", nargs="*", default=[], help="some ways only, by name")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    result = run(FINAL_SEEDS if args.final else DEV_SEEDS, args.final, args.settings, args.processes, args.only)
    show(result)
    if not args.only:
        result["two minutes without pauses"] = infants(FINAL_SEEDS if args.final else DEV_SEEDS)
        print("\nwords right after two minutes of four made-up words without pauses:", result["two minutes without pauses"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
