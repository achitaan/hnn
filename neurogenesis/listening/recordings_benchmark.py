"""
Does the brain find the words in recordings of people reading aloud?

    python3 -m neurogenesis.listening.recordings_benchmark            # tuning seeds and readers
    python3 -m neurogenesis.listening.recordings_benchmark --final    # only to report a finished change

Every seed is a new ear and a new `WordFinder`, raised on four fifths of the readers and tested on readers
that neither has heard. The "taught" ear was told which sound is spoken when; the "untold" one was told
nothing. While the word finder learns, a taught ear hears readers it was not taught with, so that it is as
unsure as it will be with strangers. A break counts as right within 30 ms of a true one, and a word when
both its ends do and no break is put inside it. The historical "words" score assumes perfect boundaries at
pauses and only considers stretches retained by the ear. "ordered_words" uses a one-to-one alignment on
those same stretches. "word_spans" checks both endpoints against every non-silent word in the recording,
including words next to pauses and in stretches the ear failed to detect.

The word finder of a taught ear has first heard speech to babies in clear sounds (from a dictionary). An
untold ear has its own groups of sounds, which no dictionary knows, so its word finder starts from nothing.
Both then hear the recordings twice.

"words in mind" is another way: the words found in clear speech to babies compete there and in stories told in
clear sounds (`WordMemory`), and the recordings are then heard for those words (`WordHearer`). With --final it is
also tested on "strangers": 16 people of another collection, with word ends marked by hand.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
from scipy.io import wavfile

from neurogenesis.listening.benchmark import known_ways, puddle
from neurogenesis.listening.running_ear import CENTRE, SILENCE, STEP, RunningEar, Stretch, shapes, used_to
from neurogenesis.listening.speech import (
    TUNING_FROM, Heard, fetch, fetch_stories, named_like_readers, readers, recordings, said_to_babies, stories, strangers,
)
from neurogenesis.listening.word_finder import WordFinder
from neurogenesis.listening.word_memory import WordHearer, WordMemory
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

NEAR = 0.03
EARS = {"taught": dict(moments=300, directions=80), "untold": dict(moments=32, directions=40, change=-1.0)}
HEAD_START = {"taught": 1.5, "untold": 4.0}   # set on tuning readers
ALONE = 3.3        # the same for a taught ear's word finder that has not heard clear speech before
CLEAR = 2.3        # and while it hears clear speech
WAYS = {"taught": ("brain", "brain, best guesses only", "brain, no clear speech before"), "untold": ("brain", "brain, best guesses only")}
FOLDS = 4
TOLD = 150000      # phrases of stories


class Said(NamedTuple):
    stretch: Stretch
    ends: List[float]   # true ends of words inside it, seconds
    in_mind: List[float] = []   # those heard with words in mind


class Clip(NamedTuple):
    stretches: List[Said]   # what the ear retained, possibly nothing
    words: Tuple[Tuple[float, float], ...]   # reference intervals in this file only


def _readers() -> Tuple[List[str], List[str], List[str]]:
    """Split by reader name without loading the other readers' annotations."""
    names = {p.parent.name for p in fetch("books").glob("*/*.TextGrid")}
    if len(names) != 40:
        raise ValueError(f"expected 40 LibriSpeech readers, found {len(names)}")
    return readers(sorted(names))


def _voice(name: str) -> Tuple[List[np.ndarray], list]:
    said = strangers()[name] if name.startswith("dr") else recordings([name])[name]
    waves = [wavfile.read(r.path)[1].astype(np.float64) / 32768 for r in said]
    return used_to([shapes(w) for w in waves]), said


def remember(seed: int) -> WordMemory:
    """The words found in clear speech to babies, and then in stories."""
    babies = [h.sounds for h in _clear(seed)]
    finder = WordFinder(seed=seed, head_start=CLEAR)
    finder.listen(babies)
    memory = WordMemory(spikes=False)   # use the faster pruned search for the large story corpus
    memory.listen(babies, finder.breaks(babies))
    memory.listen(stories(seed, TOLD))
    return memory


def _hear(job) -> List[List[Clip]]:
    """Raise an ear on some readers and let it hear others. One list per reader heard."""
    kind, seed, learn, test, with_words = job
    ear = RunningEar(seed=seed, **EARS[kind])
    heard, sounds = [], []
    for name in learn:
        voice, said = _voice(name)
        heard += voice
        if kind == "untold":
            continue
        for x, r in zip(voice, said, strict=True):
            spoken = np.full(len(x), SILENCE, dtype=object)
            when = CENTRE + STEP * np.arange(len(x))
            for a, b, s in r.sounds:
                spoken[(when >= a) & (when < b)] = s
            sounds.append(spoken.astype(str))
    if kind == "taught":
        ear.learn(heard, sounds)
    else:
        ear.learn_untold(heard)
    del heard, sounds
    hearer = WordHearer(ear, remember(seed)) if with_words else None
    out: List[List[Clip]] = []
    for name in test:
        out.append([])
        for x, r in zip(*_voice(name), strict=True):
            kept = []
            borders: List[float] = []
            for t in sorted({round(t, 4) for p in hearer.hear(x) for t in (p.start, p.end)}) if hearer else ():
                if not borders or t - borders[-1] > 0.025:   # a very short silence between words is one break
                    borders.append(t)
            for s in ear.hear(x):
                if len(s.guess) > 1:
                    inside = [[t for t in times if s.edges[0] + NEAR < t < s.edges[-1] - NEAR]
                              for times in (r.word_ends, borders)]
                    kept.append(Said(s, *inside))
            out[-1].append(Clip(kept, r.word_spans))
    return out


def _matches(guesses: Sequence[float], ends: Sequence[float]) -> List[int | None]:
    """Most ordered one-to-one pairs within 30 ms, then least total timing error.

    Keep the best alignment of every prefix of ends to the guesses so far.
    A nearest-first choice can use up the only match for the next break.
    """
    row = [(0, 0.0, ())] * (len(ends) + 1)
    for i, t in enumerate(guesses):
        previous, row = row, [row[0]]
        for j, y in enumerate(ends):
            best = max(previous[j + 1], row[j])  # leave t or y unmatched
            distance = abs(t - y)
            if distance <= NEAR + 1e-9:
                n, cost, pairs = previous[j]
                best = max(best, (n + 1, cost - distance, pairs + ((i, j),)))
            row.append(best)
    aligned: List[int | None] = [None] * len(guesses)
    for i, j in row[-1][2]:
        aligned[i] = j
    return aligned


def _nearest(guesses: List[float], ends: List[float]) -> List[int | None]:
    """The historical nearest-unused rule, retained for comparison."""
    matched, taken = [], set()
    for t in guesses:
        near = [(abs(t - y), j) for j, y in enumerate(ends) if j not in taken and abs(t - y) <= NEAR + 1e-9]
        j = min(near)[1] if near else None
        matched.append(j)
        if j is not None:
            taken.add(j)
    return matched


def score(said: List[Said], found: List[List[float]], *, ordered: bool = False) -> Dict[str, float]:
    """Score only the stretches the ear retained, assuming perfect edges at pauses."""
    b_right = b_put = b_real = right = put = real = 0
    for x, ours in zip(said, found, strict=True):
        inside = _matches(ours, x.ends) if ordered else _nearest(ours, x.ends)
        match = [-1, *inside, len(x.ends)]
        b_right += sum(j is not None for j in inside)
        b_put += len(ours)
        b_real += len(x.ends)
        right += sum(a is not None and b == a + 1 for a, b in zip(match, match[1:]))
        put += len(ours) + 1
        real += len(x.ends) + 1
    return {
        "words": 200.0 * right / max(put + real, 1),
        "breaks": 200.0 * b_right / max(b_put + b_real, 1),
        "breaks_right": 100.0 * b_right / max(b_put, 1),
        "breaks_found": 100.0 * b_right / max(b_real, 1),
    }


def _span_scores(clips: List[Clip], found: List[List[float]]) -> Dict[str, float]:
    """Compare actual word intervals in each file, including speech the ear missed.

    Both lists of intervals are ordered and non-overlapping. If either endpoint
    is too early, this guess cannot match this or any later reference. Likewise
    a late guess rules out this reference for any later guess.
    """
    right = put = real = offset = 0
    margin = NEAR + 1e-9
    for clip in clips:
        real += len(clip.words)
        index = 0
        stops = found[offset:offset + len(clip.stretches)]
        for x, breaks in zip(clip.stretches, stops, strict=True):
            edges = [x.stretch.edges[0], *breaks, x.stretch.edges[-1]]
            for a, b in zip(edges, edges[1:]):
                if not a < b:
                    raise ValueError("word boundaries must increase within the stretch")
                put += 1
                while index < len(clip.words):
                    start, end = clip.words[index]
                    if a < start - margin or b < end - margin:
                        break
                    index += 1
                    if a <= start + margin and b <= end + margin:
                        right += 1
                        break
        offset += len(clip.stretches)
    if offset != len(found):
        raise ValueError("expected one set of breaks per stretch")
    return {
        "word_spans": 200.0 * right / max(put + real, 1),
        "span_precision": 100.0 * right / max(put, 1),
        "span_recall": 100.0 * right / max(real, 1),
        "reference_words": real,
        "predicted_words": put,
        "matched_words": right,
    }


def _as_heard(said: List[Said]) -> List[Heard]:
    """Align each annotation to at most one sound boundary for tuning controls."""
    return [Heard(tuple(x.stretch.guess), tuple(j is not None for j in _matches(x.stretch.edges[1:-1], x.ends)))
            for x in said]


def _clear(seed: int) -> List[Heard]:
    every = named_like_readers(said_to_babies("sound")[:TUNING_FROM])
    talks = [every[i:i + 200] for i in range(0, len(every), 200)]
    random.Random(seed).shuffle(talks)
    return [h for t in talks for h in t]


def _judge(job) -> Tuple[str, int, Dict[str, Dict[str, float]]]:
    kind, seed, what, learn, tests, tune, head_start = job
    groups = {who: [x for clip in clips for x in clip.stretches] for who, clips in tests.items()}
    test = [x for part in groups.values() for x in part]
    table = {}
    for name, found in _find(kind, seed, what, learn, test, tune, head_start).items():
        if len(found) != len(test):
            raise ValueError("expected one set of breaks per stretch")
        table[name] = {}
        offset = 0
        for who, part in groups.items():
            predicted = found[offset:offset + len(part)]
            offset += len(part)
            ordered = score(part, predicted, ordered=True)
            table[name][who] = {
                **score(part, predicted),
                "ordered_words": ordered["words"],
                "ordered_breaks": ordered["breaks"],
                **_span_scores(tests[who], predicted),
            }
    return kind, seed, table


def _find(kind, seed, what, learn, test, tune, head_start) -> Dict[str, List[List[float]]]:
    """Where words end in each stretch, in seconds, by one or several ways."""
    def times(found):
        return [[t for t, e in zip(x.stretch.edges[1:-1], f, strict=True) if e] for x, f in zip(test, found, strict=True)]

    if what == "words in mind":
        return {what: [x.in_mind for x in test]}
    if what == "known ways":
        # Only the explicit random control is given the reference rate.
        rng, places = random.Random(seed), sum(len(x.stretch.edges) - 2 for x in test)
        share = sum(len(x.ends) for x in test) / max(places, 1)
        learned = _as_heard(learn)
        unlabelled = [Heard(tuple(x.stretch.guess), (False,) * (len(x.stretch.guess) - 1)) for x in test]
        found = known_ways(learned, unlabelled, learned if tune is learn else _as_heard(tune), seed, 2)
        found["pauses alone"] = [[False] * (len(x.stretch.edges) - 2) for x in test]
        found["random, right number of breaks"] = [[rng.random() < share for _ in x.stretch.edges[1:-1]] for x in test]
        if kind == "taught":
            found["PUDDLE, clear speech before"] = puddle(_clear(seed) + learned, unlabelled, 2)
        return {k: times(f) for k, f in found.items()}
    several, clear = what != "brain, best guesses only", kind == "taught" and what != "brain, no clear speech before"
    brain = WordFinder(seed=seed, head_start=CLEAR, trust_in_expectation=1 if clear else 2)
    if clear:
        brain.listen([h.sounds for h in _clear(seed)])
    brain.head_start, brain.hearings = head_start, 8 if several else 1
    look = (lambda s: s.stretch.sounds) if several else (lambda s: s.stretch.guess)
    for _ in range(2):
        brain.listen([look(s) for s in learn])
    assert brain.net.verify_dales_law()
    return {what: times(brain.breaks([look(s) for s in test]))}


def hear_all(kind: str, seed: int, final: bool) -> List[Tuple]:
    """The jobs for one ear: what the word finder learns from, then what it is tested on."""
    learn, tune, last = _readers()
    if final:
        learn = learn + tune
    random.Random(seed).shuffle(learn)
    learn = learn[: round(0.8 * len(learn))]
    test = last + sorted(strangers()) if final else tune
    if kind == "untold":
        return [(kind, seed, learn, learn + test, False)]   # told nothing, so it may hear what it learned from
    folds = [learn[i::FOLDS] for i in range(FOLDS)]
    return [(kind, seed, [n for n in learn if n not in fold], fold, False) for fold in folds] + [(kind, seed, learn, test, True)]


def _one_ear(pool, kind: str, seed: int, final: bool, who: Dict[str, int]):
    """Release the acoustic results of one ear before loading the next."""
    parts = pool.map(_hear, hear_all(kind, seed, final), chunksize=1)
    each = [reader for part in parts for reader in part]
    n_test = sum(who.values())
    learn = [x for reader in each[:-n_test] for clip in reader for x in clip.stretches]
    heard = iter(each[-n_test:])
    tests = {w: [clip for _ in range(n) for clip in next(heard)] for w, n in who.items()}
    jobs = []
    for what in (*WAYS[kind], *(["words in mind"] if kind == "taught" else []), "known ways"):
        head_start = ALONE if what == "brain, no clear speech before" else HEAD_START[kind]
        # Tune the simple controls on training readers only.
        jobs.append((kind, seed, what, learn, tests, learn, head_start))
    return pool.map(_judge, jobs, chunksize=1)


def run(seeds: Sequence[int], final: bool, kinds: Sequence[str], processes: int = 4) -> Dict[str, Dict]:
    if not seeds or len(set(seeds)) != len(seeds) or processes < 1:
        raise ValueError("recordings need distinct seeds and a positive number of processes")
    if not kinds or len(set(kinds)) != len(kinds) or not set(kinds) <= EARS.keys():
        raise ValueError("choose taught or untold ears, each at most once")
    # No worker should see a checkout or a book that is still being written.
    if "taught" in kinds:
        if importlib.util.find_spec("cmudict") is None:
            raise ModuleNotFoundError("the taught ear needs cmudict, install the speech extra with pip install -e '.[speech]'")
        fetch("babies")
        fetch_stories()
    fetch("recordings")
    who = {"readers": len(_readers()[2 if final else 1])}
    if final:
        who["strangers"] = len(strangers())
    out: Dict[str, Dict] = {f"{k} ear, {w}": {} for k in kinds for w in who}
    with Pool(processes, maxtasksperchild=1) as pool:
        for kind in kinds:
            for seed in seeds:
                for _, _, results in _one_ear(pool, kind, seed, final, who):
                    for name, by_people in results.items():
                        for w, r in by_people.items():
                            out[f"{kind} ear, {w}"].setdefault(name, {})[str(seed)] = r
                print(f"Finished {kind} ear, seed {seed}", flush=True)
    for table in out.values():
        for by_seed in table.values():
            rows = [by_seed[str(s)] for s in seeds]
            by_seed["mean"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            by_seed["sd"] = {k: float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0 for k in rows[0]}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--ears", nargs="+", choices=list(EARS), default=list(EARS))
    ap.add_argument("--brains", type=int, help="fewer seeds, for a quick look")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    if args.brains is not None and not 1 <= args.brains <= len(seeds):
        ap.error(f"choose 1 to {len(seeds)} brains")
    result = run(seeds[: args.brains], args.final, args.ears, args.processes)
    for kind, table in result.items():
        print(f"\n{kind:42s}   spans  (sd)    precision/recall   words  ordered  breaks")
        for name, r in sorted(table.items(), key=lambda x: -x[1]["mean"]["word_spans"]):
            m, sd = r["mean"], r["sd"]
            print(f"  {name:40s}  {m['word_spans']:5.1f} ({sd['word_spans']:3.1f})   "
                  f"{m['span_precision']:5.1f} / {m['span_recall']:5.1f}      {m['words']:5.1f}  "
                  f"{m['ordered_words']:5.1f}    {m['breaks']:5.1f}")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
