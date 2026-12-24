"""
How well does the brain hear words said by people it never heard?

Every seed learns to hear from scratch, from other recordings in another order. Then, with strangers:

  words        one recorded word at a time, out of the whole vocabulary
  sentences    the wordings no lesson uses, every word of three letters or more said by a different
               stranger (shorter words are not in the corpus and stay typed); also with every word
               said twice, by two strangers
  talk         the conversations of `conversation.benchmark`, typed and heard
  new words    20 words it was never taught, from 1, 5 or 20 recordings each

Seeds follow `fair_benchmark`: DEV_SEEDS hear the `tuning` people, FINAL_SEEDS the `final` ones.

One thread per brain, or they get in each other's way:

    export OPENBLAS_NUM_THREADS=1
    python3 -m neurogenesis.hearing.benchmark                 # about half an hour on 4 cores
    python3 -m neurogenesis.hearing.benchmark --final --out results/hearing_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import WORDINGS, evaluate, make_up, raised_brain
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.conversation.lessons import build_lessons
from neurogenesis.hearing.corpus import FOLDER, NEW_WORDS, SpokenWords, vocabulary
from neurogenesis.hearing.ear import Ear, adapt
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

FEWEST = 12        # recordings a word needs to be learned at all


def rows_of(speech: SpokenWords, rows: np.ndarray) -> Dict[str, np.ndarray]:
    return {str(w): np.flatnonzero(speech.word[rows] == w) for w in np.unique(speech.word[rows])}


def taught_ear(speech: SpokenWords, seed: int, folder: Path, n_cells: int = 2500, most: int = 400) -> Ear:
    """An ear that learned words and sentences, kept in `folder`."""
    path = folder / f"ear_{seed}.npz"
    if path.exists():
        return Ear.load(path)
    rng = np.random.default_rng(seed)
    words = [w for w in vocabulary() if ((speech.word == w) & (speech.group == "learn")).sum() >= FEWEST]
    rows = speech.of(words, "learn", most, rng)
    ear = Ear(words, seed, n_cells)
    ear.learn(speech.loudness[rows], speech.word[rows])
    rows = speech.of(words, "sentences", most, rng)
    evidence = ear.evidence(ear.fire(speech.loudness[rows]))
    ear.learn_sentences([lesson.words for lesson in build_lessons(6000, seed)], rows_of(speech, rows), evidence)
    rows = speech.of(words, "sentences", 4, rng)
    ear.remember(speech.loudness[rows], speech.word[rows])
    folder.mkdir(parents=True, exist_ok=True)
    ear.save(path)
    return ear


def _share(hits: Any) -> float:
    return float(np.mean(hits))


def hear_words(ear: Ear, speech: SpokenWords, rows: np.ndarray, rng: np.random.Generator) -> Dict[str, float]:
    """All recordings by summing directly, and some of them in spikes."""
    spikes = ear.fire(speech.loudness[rows])
    said = np.array([ear.index[w] for w in speech.word[rows]])
    evidence = ear.evidence(spikes)
    own = evidence[np.arange(len(said)), said][:, None]
    ahead = (evidence >= own).sum(axis=1) - 1
    right = ahead == 0
    out = {"right": _share(right), "among_first_5": _share(ahead < 5), "n": float(len(rows))}
    out["right_per_word"] = _share([right[said == w].mean() for w in np.unique(said)])
    for voice in ("FEMALE", "MALE"):
        out[f"right_{voice.lower()}"] = _share(right[speech.voice[rows] == voice])
    other = np.array([rng.choice(np.flatnonzero((said == w) & (speech.person[rows] != p))) for w, p in zip(said, speech.person[rows])])
    out["right_heard_from_two_people"] = _share((evidence + evidence[other]).argmax(axis=1) == said)
    some = rng.choice(len(rows), 300, replace=False)
    heard = [ear.hear(spikes[i]) for i in some]
    out["spikes_agree"] = _share([h.word == ear.words[evidence[i].argmax()] for h, i in zip(heard, some)])
    out["spikes_right"] = _share([h.word == ear.words[said[i]] for h, i in zip(heard, some)])
    if any(h.simultaneous_count for h in heard) or not ear._network().verify_dales_law():
        raise AssertionError("simultaneous spikes, or Dale's law is broken")
    return out


def nearest_average(ear: Ear, speech: SpokenWords, learned: np.ndarray, rows: np.ndarray) -> float:
    """For comparison: the word whose average recording looks most alike."""
    x = adapt(speech.loudness[learned]).reshape(len(learned), -1)
    average = np.stack([x[speech.word[learned] == w].mean(axis=0) for w in ear.words])
    average /= np.linalg.norm(average, axis=1, keepdims=True)
    return _share(np.array(ear.words)[(adapt(speech.loudness[rows]).reshape(len(rows), -1) @ average.T).argmax(axis=1)] == speech.word[rows])


class Room:
    """Says typed sentences in strangers' voices, and tells what the ear made of them."""

    def __init__(self, ear: Ear, speech: SpokenWords, rows: np.ndarray, seed: int):
        self.ear, self.spikes, self.of = ear, ear.fire(speech.loudness[rows]), rows_of(speech, rows)
        self.rng = np.random.default_rng(seed + 5)

    def say(self, words: List[str], times: int = 1) -> List[object]:
        return [self.spikes[self.rng.choice(self.of[w], times)] if w in self.of else w for w in words]


def hear_sentences(room: Room, texts: List[List[str]]) -> Dict[str, float]:
    alone, together, twice, flawless, flawless_twice = [], [], [], [], []
    for words in texts:
        said = room.say(words)
        spoken = [i for i, x in enumerate(said) if not isinstance(x, str)]
        first, last = (room.ear.hear_sentence(said, passes) for passes in (1, 3))
        alone += [first[i] == words[i] for i in spoken]
        together += [last[i] == words[i] for i in spoken]
        flawless.append(last == words)
        last = room.ear.hear_sentence(room.say(words, 2), 3)
        twice += [last[i] == words[i] for i in spoken]
        flawless_twice.append(last == words)
    return {"words_right_each_alone": _share(alone), "words_right_in_sentence": _share(together), "words_right_said_twice": _share(twice),
            "whole_sentences_right": _share(flawless), "whole_sentences_right_said_twice": _share(flawless_twice)}


def new_words(ear: Ear, speech: SpokenWords, group: str, rng: np.random.Generator) -> Dict[str, float]:
    names = [str(w) for w in rng.choice(NEW_WORDS, 20, replace=False)]
    rows, old = speech.of(names, group, 20, rng), speech.of(ear.words, group, 5, rng)
    spikes, old_spikes = ear.fire(speech.loudness[rows]), ear.fire(speech.loudness[old])
    out = {"old_right_before": _share(np.array(ear.words)[ear.evidence(old_spikes).argmax(axis=1)] == speech.word[old])}
    for n in (1, 5, 20):
        learner = copy.deepcopy(ear)
        for w in names:
            learner.add_word(w, speech.loudness[speech.of([w], "learn", n, rng)])
        evidence, words = learner.evidence(spikes), np.array(learner.words)
        out[f"right_among_all_after_{n}"] = _share(words[evidence.argmax(axis=1)] == speech.word[rows])
        out[f"right_among_20_after_{n}"] = _share(np.array(names)[evidence[:, -20:].argmax(axis=1)] == speech.word[rows])
        out[f"old_right_after_{n}"] = _share(words[learner.evidence(old_spikes).argmax(axis=1)] == speech.word[old])
    return out


def talk(ear: Ear, room: Room, seed: int, which: str, n: int, brains: Path) -> Dict[str, Dict[str, float]]:
    taught = learn_to_converse(raised_brain(seed, brains), seed)

    def talker(passes: int, times: int) -> Callable[[], Callable[[str], str]]:
        def start() -> Callable[[str], str]:
            fresh = copy.deepcopy(taught)

            def say(text: str) -> str:
                words = tokenize_text(text)
                if passes:
                    words = ear.hear_sentence(room.say(words, times), passes)
                return fresh.say(" ".join(words)).text
            return say
        return start

    return {name: evaluate(talker(passes, times), seed, which, n)
            for name, passes, times in (("typed", 0, 0), ("each_word_alone", 1, 1), ("in_sentence", 3, 1), ("said_twice", 3, 2))}


def run_job(job: Tuple[int, bool, int, str, str]) -> Dict[str, Any]:
    seed, final, n, folder, brains = job
    speech, rng, t0 = SpokenWords(folder), np.random.default_rng(seed + 9), time.time()
    group, which = ("final", "final") if final else ("tuning", "second")
    ear = taught_ear(speech, seed, Path(folder) / "ears")
    rows = speech.of(ear.words, group, 60, rng)
    out: Dict[str, Any] = {"seed": seed, "vocabulary": len(ear.words), "words": hear_words(ear, speech, rows, rng)}
    out["words"]["nearest_average"] = nearest_average(ear, speech, speech.of(ear.words, "learn", 40, rng), rows)
    print(seed, round(time.time() - t0), out["words"], flush=True)
    room = Room(ear, speech, rows, seed)
    texts = [tokenize_text(t.text) for k in range(20) for t in make_up(1000 * seed + k + 700_000, *WORDINGS[which])]
    out["sentences"] = hear_sentences(room, texts)
    out["new_words"] = new_words(ear, speech, group, rng)
    print(seed, round(time.time() - t0), out["sentences"], out["new_words"], flush=True)
    if n:
        out["talk"] = talk(ear, room, seed, which, n, Path(brains))
        print(seed, round(time.time() - t0), {k: v["every turn"] for k, v in out["talk"].items()}, flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved seeds, people and wordings")
    ap.add_argument("--conversations", type=int, default=30, help="per brain")
    ap.add_argument("--speech", default=str(FOLDER))
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_job, [(s, args.final, args.conversations, args.speech, args.brains) for s in seeds]))

    def summed(parts: List[Any]) -> Any:
        if isinstance(parts[0], dict):
            return {k: summed([p[k] for p in parts if k in p]) for k in parts[0]}
        return [round(float(np.mean(parts)), 4), round(float(np.std(parts)), 4)]

    summary = summed([{k: v for k, v in r.items() if k != "seed"} for r in rows])
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
