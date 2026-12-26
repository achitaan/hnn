"""
Does the brain learn real English by reading children's books?

A spiking reader (`reader.Reader`) reads 52 stories from three public-domain children's books,
guessing every word before it sees it, once. It is then tested on 16 stories it has never read, and
compared with word-count models (`ngram.Counts`) that read the same stories.

  python3 -m neurogenesis.reading.benchmark            # tuning stories, 2 brains
  python3 -m neurogenesis.reading.benchmark --final    # test stories, 8 brains

Measured, always on words of the reading vocabulary only:
  first guess    the word whose neuron fires first is the next word
  in first five  the next word is among the first five neurons to fire
  surprise       perplexity. Neurons give an order, not a chance, so each place in the order is
                 given the chance that place had of being right on the tuning stories. The count
                 models are shown both with their own chances and judged the same way.
  word question  "which of these four words comes next?", the real one and three others drawn
                 by how common they are. Guessing gives 25%.
  story question "which of these two sentences comes next?", the real next sentence of the story
                 and a sentence of similar length from another story. Guessing gives 50%.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from neurogenesis.reading import corpus
from neurogenesis.reading.ngram import Counts
from neurogenesis.reading.reader import Reader, frequent_pairs

DEV_SEEDS = (1, 2)
FINAL_SEEDS = (101, 102, 103, 104, 105, 106, 107, 108)
N_WORDS = 1000
TIMES_READ = 1   # a second reading did not help on the tuning stories
RATE = 0.05
QUESTION_SEED = 7

Place = Tuple[int, int]   # story and word


def training_data(stories: Sequence[corpus.Story], n_words: int) -> Tuple[List[str], List[List[int]], np.ndarray]:
    """Build the vocabulary and word frequencies from reading material alone."""
    vocab = corpus.vocabulary(stories, n_words)
    if n_words < 6:
        raise ValueError("word questions need four choices plus the two reserved symbols")
    if len(vocab) < n_words:
        raise ValueError(f"only {len(vocab)} vocabulary entries available for {n_words} requested")
    read = corpus.as_numbers(stories, vocab)
    common = np.bincount([w for s in read for w in s], minlength=n_words).astype(float)
    common[:2] = 0.0
    return vocab, read, common


def known(stories: Sequence[Sequence[int]]) -> List[Place]:
    return [(s, i) for s in range(len(stories)) for i in range(1, len(stories[s])) if stories[s][i] > 1]


# -- Questions ---------------------------------------------------------------
def word_questions(stories, places: Sequence[Place], common: np.ndarray, rng) -> np.ndarray:
    """For each place three other words, drawn by how common they are."""
    others = np.zeros((len(places), 3), dtype=np.int64)
    for n, (s, i) in enumerate(places):
        chance = common.copy()
        chance[stories[s][i]] = 0.0
        others[n] = rng.choice(len(common), size=3, replace=False, p=chance / chance.sum())
    return others


def sentences(story: Sequence[int]) -> List[Tuple[int, int]]:
    starts = [i for i, w in enumerate(story) if w == 1]
    return [(a + 1, b) for a, b in zip(starts, starts[1:]) if 6 <= b - a - 1 <= 30]


def story_questions(stories, rng, most: int = 400) -> List[Tuple[int, int, int, List[int]]]:
    """Story, where its next sentence starts and ends, and a sentence from another story instead."""
    every = [(s, a, b) for s, story in enumerate(stories) for a, b in sentences(story)
             if a > 60 and any(w > 1 for w in story[a:b])]
    out = []
    for n in rng.permutation(len(every)):
        s, a, b = every[n]
        fits = [(s2, a2, b2) for s2, a2, b2 in every if s2 != s and abs((b2 - a2) - (b - a)) <= 2]
        if fits:
            s2, a2, b2 = fits[rng.integers(len(fits))]
            out.append((s, a, b, list(stories[s2][a2:b2])))
        if len(out) == most:
            break
    return out


def instead(stories, question) -> Tuple[List[int], List[int]]:
    """The story as it would read with the other sentence, and the places of that sentence's known words."""
    s, a, b, other = question
    text = list(stories[s][:a]) + other
    return text, [i for i in range(a, len(text)) if text[i] > 1]


# -- Turning an order into chances ----------------------------------------------
class Calibration:
    """The chance that the word at each place of the order is the right one, counted on tuning stories."""

    def __init__(self, places_of_right: np.ndarray, n_words: int):
        # Both the spiking reader and the count models exclude <unk> and <s>.
        choices = n_words - 2
        edges = np.unique(np.round(np.geomspace(1, choices + 1, 40)).astype(int)) - 1
        counts = np.histogram(places_of_right, bins=edges)[0] + 0.5
        widths = np.diff(edges)
        self.chance = np.repeat(counts / counts.sum() / widths, widths)

    def __call__(self, place: np.ndarray) -> np.ndarray:
        valid = (place >= 0) & (place < len(self.chance))
        return np.where(valid, self.chance[np.clip(place, 0, len(self.chance) - 1)], 0.0)


def places_from_chances(p: np.ndarray) -> np.ndarray:
    order = np.argsort(-p, axis=1, kind="stable")
    place = np.empty_like(order)
    np.put_along_axis(place, order, np.arange(p.shape[1])[None, :], axis=1)
    return place


# -- Scoring -----------------------------------------------------------------
def score(place: np.ndarray, right: np.ndarray, others: np.ndarray, calibration: Calibration, first=None) -> Dict[str, float]:
    at = place[np.arange(len(right)), right]
    return {
        "first_guess": float(np.mean((first if first is not None else place.argmin(axis=1)) == right)),
        "in_first_five": float(np.mean(at < 5)),
        "surprise": float(np.exp(-np.mean(np.log(calibration(at))))),
        "word_question": float(np.mean(at < np.take_along_axis(place, others, axis=1).min(axis=1))),
    }


def reader_places(reader: Reader, stories, places: Sequence[Place], batch: int = 64) -> np.ndarray:
    return np.concatenate([
        reader.order([reader.cues(stories[s], i) for s, i in places[b: b + batch]]) for b in range(0, len(places), batch)
    ])


def reader_first(reader: Reader, stories, places: Sequence[Place], batch: int = 64) -> np.ndarray:
    return np.concatenate([
        reader.guess([reader.cues(stories[s], i) for s, i in places[b: b + batch]]) for b in range(0, len(places), batch)
    ])


def counts_chances(model: Counts, stories, places: Sequence[Place]) -> np.ndarray:
    p = np.stack([model.chances(stories[s], i) for s, i in places])
    p[:, :2] = 0.0
    return p / p.sum(axis=1, keepdims=True)


def sentence_score(chance_of_right: np.ndarray) -> float:
    return float(np.mean(np.log(chance_of_right))) if len(chance_of_right) else -np.inf


def story_question_score(chances_real: List[np.ndarray], chances_other: List[np.ndarray]) -> float:
    return float(np.mean([sentence_score(a) > sentence_score(b) for a, b in zip(chances_real, chances_other)]))


# -- One brain ---------------------------------------------------------------
def raise_reader(seed: int, read, n_words: int, rarity, times: int = TIMES_READ, rate: float = RATE, gist: bool = True) -> Reader:
    reader = Reader(n_words, seed=seed, rarity=rarity, pairs=frequent_pairs(read), gist=gist)
    rng = np.random.default_rng(seed)
    for k in range(times):
        reader.read([read[j] for j in rng.permutation(len(read))], lr=rate)
    return reader


def one_brain(args) -> Dict[str, object]:
    seed, final, gist, times, rate, n_words = args
    started = time.time()
    data = prepare(final, n_words)
    read, tune, test = data["read"], data["tune"], data["test"]
    reader = raise_reader(seed, read, n_words, data["rarity"], times, rate, gist)
    tune_places = known(tune)[:6000]
    tuned = reader_places(reader, tune, tune_places)
    calibration = Calibration(tuned[np.arange(len(tune_places)), [tune[s][i] for s, i in tune_places]], n_words)
    places, right, others, questions = data["places"], data["right"], data["others"], data["questions"]
    place = reader_places(reader, test, places)
    out = score(place, right, others, calibration, first=reader_first(reader, test, places))
    # Every word of the real continuation has already been ranked above.
    by_word = dict(zip(places, calibration(place[np.arange(len(right)), right])))
    real, other = [], []
    for q in questions:
        s, a, b, _ = q
        real.append(np.array([by_word[s, i] for i in range(a, b) if test[s][i] > 1]))
        text, where = instead(test, q)
        got = reader_places(reader, [text], [(0, i) for i in where])
        other.append(calibration(got[np.arange(len(where)), [text[i] for i in where]]))
    out["story_question"] = story_question_score(real, other)
    out.update(seed=seed, gist=gist, seconds=round(time.time() - started, 1))
    return out


_PREPARED: Dict[Tuple[bool, int], Dict[str, object]] = {}


def prepare(final: bool, n_words: int) -> Dict[str, object]:
    if (final, n_words) not in _PREPARED:
        read_s, tune_s, test_s = corpus.load()
        if not final:   # tune on a split of the tuning stories, and leave the test stories alone
            tune_s, test_s = tune_s[::2], tune_s[1::2]
        vocab, read, common = training_data(read_s, n_words)
        tune, test = (corpus.as_numbers(x, vocab) for x in (tune_s, test_s))
        rng = np.random.default_rng(QUESTION_SEED)
        places = known(test)
        _PREPARED[(final, n_words)] = dict(
            vocab=vocab, read=read, tune=tune, test=test, rarity=-common, places=places,
            right=np.array([test[s][i] for s, i in places]), others=word_questions(test, places, common, rng),
            questions=story_questions(test, rng), n_read=sum(len(s.words) for s in read_s),
            stories=dict(read=len(read_s), tune=len(tune_s), test=len(test_s)),
        )
    return _PREPARED[(final, n_words)]


def count_models(final: bool, n_words: int) -> Dict[str, Dict[str, float]]:
    data = prepare(final, n_words)
    read, tune, test = data["read"], data["tune"], data["test"]
    places, right, others, questions = data["places"], data["right"], data["others"], data["questions"]
    tune_places = known(tune)[:6000]
    out = {}
    for order, name in ((1, "how common each word is"), (2, "counts after one word"), (3, "counts after two words")):
        model = Counts(n_words, order)
        model.read(read)
        p_tune = counts_chances(model, tune, tune_places)
        calibration = Calibration(places_from_chances(p_tune)[np.arange(len(tune_places)), [tune[s][i] for s, i in tune_places]], n_words)
        p = counts_chances(model, test, places)
        row = score(places_from_chances(p), right, others, calibration)
        row["surprise_own_chances"] = float(np.exp(-np.mean(np.log(p[np.arange(len(right)), right]))))
        by_word = dict(zip(places, p[np.arange(len(right)), right]))
        real, other = [], []
        for q in questions:
            s, a, b, _ = q
            real.append(np.array([by_word[s, i] for i in range(a, b) if test[s][i] > 1]))
            text, where = instead(test, q)
            other.append(counts_chances(model, [text], [(0, i) for i in where])[np.arange(len(where)), [text[i] for i in where]])
        row["story_question"] = story_question_score(real, other)
        out[name] = row
    return out


MEASURES = ("first_guess", "in_first_five", "surprise", "word_question", "story_question")


def summary(rows: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    return {m: {"mean": float(np.mean([r[m] for r in rows])), "sd": float(np.std([r[m] for r in rows]))} for m in MEASURES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true", help="test stories and final seeds; only to report a finished change")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--times", type=int, default=TIMES_READ, help="how often the stories are read")
    parser.add_argument("--rate", type=float, default=RATE)
    parser.add_argument("--words", type=int, default=N_WORDS)
    parser.add_argument("--no-gist", action="store_true", help="only the reader without the gist of the story")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str)
    args = parser.parse_args()
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    data = prepare(args.final, args.words)
    kinds = [False] if args.no_gist else [True, False]
    jobs = [(seed, args.final, gist, args.times, args.rate, args.words) for gist in kinds for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one_brain, jobs))
    report = {
        "stories": data["stories"], "words_read": data["n_read"], "vocabulary": args.words, "times_read": args.times,
        "rate": args.rate, "final": args.final, "seeds": list(seeds), "words_tested": len(data["places"]),
        "story_questions": len(data["questions"]),
        "reader": {("with gist" if gist else "last three words only"): {
            "summary": summary([r for r in rows if r["gist"] == gist]), "brains": [r for r in rows if r["gist"] == gist],
        } for gist in kinds},
        "counts": count_models(args.final, args.words),
    }
    print(f"{'':28s}" + "".join(f"{m:>16s}" for m in MEASURES))
    for name, got in report["reader"].items():
        print(f"{'spiking reader, ' + name:28s}"[:44] + "".join(f"{got['summary'][m]['mean']:10.3f}±{got['summary'][m]['sd']:<5.3f}" for m in MEASURES))
    for name, row in report["counts"].items():
        print(f"{name:28s}" + "".join(f"{row[m]:16.3f}" for m in MEASURES) + f"   own chances {row['surprise_own_chances']:.1f}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
