"""
Does the brain find the words in recordings of people reading aloud?

    python3 -m neurogenesis.listening.recordings_benchmark            # tuning seeds and readers
    python3 -m neurogenesis.listening.recordings_benchmark --final    # only to report a finished change

Every seed is a new ear and a new `WordFinder`, raised on four fifths of the readers and tested on readers
that neither has heard. The "taught" ear was told which sound is spoken when; the "untold" one was told
nothing. While the word finder learns, a taught ear hears readers it was not taught with, so that it is as
unsure as it will be with strangers. A break counts as right within 30 ms of a true one, and a word when
both its ends do and no break is put inside it. Words next to a pause need only their other end.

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
from typing import Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
from scipy.io import wavfile

from neurogenesis.listening.benchmark import known_ways, puddle
from neurogenesis.listening.running_ear import CENTRE, SILENCE, STEP, RunningEar, Stretch, shapes, used_to
from neurogenesis.listening.speech import (
    TUNING_FROM, Heard, fetch, fetch_stories, named_like_readers, read_aloud, readers, recordings, said_to_babies, stories, strangers,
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


def _hear(job) -> List[List[Said]]:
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
    out: List[List[Said]] = []
    for name in test:
        out.append([])
        for x, r in zip(*_voice(name)):
            borders: List[float] = []
            for t in sorted({round(t, 4) for p in hearer.hear(x) for t in (p.start, p.end)}) if hearer else ():
                if not borders or t - borders[-1] > 0.025:   # a very short silence between words is one break
                    borders.append(t)
            for s in ear.hear(x):
                if len(s.guess) > 1:
                    out[-1].append(Said(s, *([t for t in times if s.edges[0] + NEAR < t < s.edges[-1] - NEAR] for times in (r.word_ends, borders))))
    return out


def score(said: List[Said], found: List[List[float]]) -> Dict[str, float]:
    b_right = b_put = b_real = right = put = real = 0
    for x, ours in zip(said, found, strict=True):
        match, taken = [-1], set()
        for t in ours:
            near = [(abs(t - y), j) for j, y in enumerate(x.ends) if j not in taken and abs(t - y) <= NEAR + 1e-9]
            match.append(min(near)[1] if near else None)
            taken.add(match[-1])
        match.append(len(x.ends))
        b_right += len(taken - {None}); b_put += len(ours); b_real += len(x.ends)
        right += sum(a is not None and b == a + 1 for a, b in zip(match, match[1:]))
        put += len(ours) + 1; real += len(x.ends) + 1
    f1 = lambda r, p, q: 200.0 * r / max(p + q, 1)
    return {"words": f1(right, put, real), "breaks": f1(b_right, b_put, b_real), "breaks_right": 100.0 * b_right / max(b_put, 1), "breaks_found": 100.0 * b_right / max(b_real, 1)}


def _as_heard(said: List[Said]) -> List[Heard]:
    """Best guesses, with the true ends moved to the nearest border between sounds."""
    out = []
    for x in said:
        edges = x.stretch.edges[1:-1]
        marked = [False] * len(edges)
        for y in x.ends:
            # As in score(), each end can support just one decision.
            near = [(abs(t - y), j) for j, t in enumerate(edges) if not marked[j] and abs(t - y) <= NEAR + 1e-9]
            if near:
                marked[min(near)[1]] = True
        out.append(Heard(tuple(x.stretch.guess), tuple(marked)))
    return out


def _clear(seed: int) -> List[Heard]:
    every = named_like_readers(said_to_babies("sound")[:TUNING_FROM])
    talks = [every[i:i + 200] for i in range(0, len(every), 200)]
    random.Random(seed).shuffle(talks)
    return [h for t in talks for h in t]


def _judge(job) -> Tuple[str, int, Dict[str, Dict[str, float]]]:
    kind, seed, what, learn, tests, tune, head_start = job
    table = {}
    test = [x for part in tests.values() for x in part]
    for name, found in _find(kind, seed, what, learn, test, tune, head_start).items():
        rest = iter(found)
        table[name] = {who: score(part, [next(rest) for _ in part]) for who, part in tests.items()}
    return kind, seed, table


def _find(kind, seed, what, learn, test, tune, head_start) -> Dict[str, List[List[float]]]:
    """Where words end in each stretch, in seconds, by one or several ways."""
    def times(found):
        return [[t for t, e in zip(x.stretch.edges[1:-1], f, strict=True) if e] for x, f in zip(test, found, strict=True)]

    if what == "words in mind":
        return {what: [x.in_mind for x in test]}
    if what == "known ways":
        # with as many random breaks as there are ends of words
        rng, places = random.Random(seed), sum(len(x.stretch.edges) - 2 for x in test)
        share = sum(len(x.ends) for x in test) / places
        learned = _as_heard(learn)
        found = known_ways(learned, _as_heard(test), learned if tune is learn else _as_heard(tune), seed, 2)
        found["pauses alone"] = [[False] * (len(x.stretch.edges) - 2) for x in test]
        found["random, right number of breaks"] = [[rng.random() < share for _ in x.stretch.edges[1:-1]] for x in test]
        if kind == "taught":
            found["PUDDLE, clear speech before"] = puddle(_clear(seed) + learned, _as_heard(test), 2)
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
    learn, tune, last = readers(sorted(read_aloud()))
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
    learn = [x for reader in each[:-n_test] for x in reader]
    heard = iter(each[-n_test:])
    tests = {w: [x for _ in range(n) for x in next(heard)] for w, n in who.items()}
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
    who = {"readers": len(readers(sorted(read_aloud()))[2 if final else 1])}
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
        print(f"\n{kind:42s}  words  (sd)  breaks  (sd)  right/found")
        for name, r in sorted(table.items(), key=lambda x: -x[1]["mean"]["words"]):
            m, sd = r["mean"], r["sd"]
            print(f"  {name:40s} {m['words']:5.1f} ({sd['words']:3.1f})  {m['breaks']:5.1f} ({sd['breaks']:3.1f})  {m['breaks_right']:5.1f} / {m['breaks_found']:5.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
