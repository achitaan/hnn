"""
How well does the brain hear words said by people it never heard?

Every seed learns to hear from scratch, from other recordings in another order. Then, with strangers:

  words        one recorded word at a time, out of the whole vocabulary
  sentences    the wordings no lesson uses, every word of three letters or more said by a different
               stranger (shorter words are not in the corpus and stay typed): each word alone, with
               what the lessons or also everyday sentences lead it to expect, asking for every word
               it is unsure of, or with every word said twice (summed, a few also in spikes)
  talk         the conversations of `conversation.benchmark`, typed and heard: never asking, asking
               for every unclear word, or only where it matters (`talk.SpokenTalk`). Words are made
               out by summing, and in the first conversations in spikes as well, to compare
  new words    20 words it was never taught, from 1, 5 or 20 recordings each

Seeds follow `fair_benchmark`: DEV_SEEDS hear the `tuning` people, FINAL_SEEDS the `final` ones.

One thread per brain, or they get in each other's way:

    export OPENBLAS_NUM_THREADS=1
    python3 -m neurogenesis.hearing.benchmark                 # 3 brains at a time; an ear takes about 35 minutes to learn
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
from scipy.sparse import csr_matrix

from neurogenesis.conversation.benchmark import WORDINGS, evaluate, make_up, raised_brain
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.hearing.corpus import FOLDER, NEW_WORDS, SpokenWords, strange_words, vocabulary
from neurogenesis.hearing.ear import STRANGE, Ear, adapt
from neurogenesis.hearing.everyday import read_everyday, retell
from neurogenesis.hearing.lessons import lessons_of_every_skill
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

FEWEST = 12        # recordings a word needs to be learned at all
MOST_STRANGE = 40  # recordings heard of each word that it only learns not to know
SOONER = 20.0      # lead below which a brain asks that would rather ask too often
EVERYDAY = (300_000, 150_000)     # everyday sentences to learn from, as they were said and retold


def rows_of(speech: SpokenWords, rows: np.ndarray) -> Dict[str, np.ndarray]:
    return {str(w): np.flatnonzero(speech.word[rows] == w) for w in np.unique(speech.word[rows])}


def taught_ears(speech: SpokenWords, seed: int, folder: Path, n_cells: int = 2500, most: int = 400) -> Tuple[Ear, Ear]:
    """
    An ear that learned words, and expects what everyday sentences and the conversation lessons taught
    it; and the same ear knowing only the lessons. Kept in `folder`/ears.
    """
    path, plain = (folder / "ears" / f"ear_{seed}{end}.npz" for end in ("", "_lessons_only"))
    if path.exists():
        return Ear.load(path), Ear.load(plain)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    lessons, there = zip(*lessons_of_every_skill(seed))
    if plain.exists():
        ear = Ear.load(plain)
        rows = speech.of(ear.words, "sentences", most, rng)
        evidence = ear.evidence(ear.fire(speech.loudness[rows]))
    else:
        words = [w for w in vocabulary() if ((speech.word == w) & (speech.group == "learn")).sum() >= FEWEST]
        ear = Ear([*words, STRANGE], seed, n_cells)
        rows = np.sort(np.concatenate([speech.of(words, "learn", most, rng), speech.of(strange_words(), "learn", MOST_STRANGE, rng)]))
        ear.learn(speech.loudness[rows], np.where(np.isin(speech.word[rows], words), speech.word[rows], STRANGE))
        rows = speech.of(words, "sentences", most, rng)
        evidence = ear.evidence(ear.fire(speech.loudness[rows]))
        ear.learn_sentences(lessons, rows_of(speech, rows), evidence, there=there)
        old = speech.of(words, "sentences", 4, rng)
        ear.remember(speech.loudness[old], speech.word[old])
        ear.save(plain)
    ear.contexts, ear.expect = {}, ear.expect[:0]
    said, gaps = read_everyday(folder / "AOCHILDES", ear.words)
    said = [said[i] for i in rng.permutation(len(said))[:EVERYDAY[0]]]
    gaps = [gaps[i] for i in rng.permutation(len(gaps))[:EVERYDAY[1]]]
    for sentences in (said, retell(gaps, rng)):
        ear.learn_sentences(sentences, rows_of(speech, rows), evidence, rounds=1, lr=(0.3, 0.3))
    ear.learn_sentences(lessons, rows_of(speech, rows), evidence, there=there)
    ear.save(path)
    return ear, Ear.load(plain)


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
    names = np.array([w for w in ear.words if w != STRANGE])
    x = adapt(speech.loudness[learned]).reshape(len(learned), -1)
    average = np.stack([x[speech.word[learned] == w].mean(axis=0) for w in names])
    average /= np.linalg.norm(average, axis=1, keepdims=True)
    return _share(names[(adapt(speech.loudness[rows]).reshape(len(rows), -1) @ average.T).argmax(axis=1)] == speech.word[rows])


class Room:
    """Says typed sentences in strangers' voices, and tells what the ear made of them."""

    def __init__(self, ear: Ear, speech: SpokenWords, rows: np.ndarray, seed: int):
        self.ear, self.spikes, self.of = ear, ear.fire(speech.loudness[rows]), rows_of(speech, rows)
        self.seed = seed
        self.start_over()

    def start_over(self) -> None:
        self.rng, self.repeats = np.random.default_rng(self.seed + 5), np.random.default_rng(self.seed + 6)
        self.asked = self.spoken = self.sentences = 0

    def say(self, words: List[str], times: int = 1) -> List[object]:
        return [self.spikes[self.rng.choice(self.of[w], times)] if w in self.of else w for w in words]


    def repeat(self, word: str) -> csr_matrix:
        self.asked += 1
        return self.spikes[int(self.repeats.choice(self.of[word]))]

    def questions(self) -> Dict[str, float]:
        return {"per_spoken_word": self.asked / self.spoken, "per_utterance": self.asked / self.sentences} if self.spoken else {}


Way = Callable[..., List[str]]       # (words, gist=None) -> the words made out


def listeners(ear: Ear, plain: Ear, room: Room, spiking: bool) -> Dict[str, Way]:
    """Ways of making out a typed sentence that strangers say."""
    def alone(words: List[str], gist: Any = None) -> List[str]:
        return ear.hear_sentence(room.say(words), 1, spiking)

    def lessons_only(words: List[str], gist: Any = None) -> List[str]:
        return plain.hear_sentence(room.say(words), spiking=spiking)

    def in_sentence(words: List[str], gist: Any = None) -> List[str]:
        return ear.hear_sentence(room.say(words), spiking=spiking)

    def asks_where_it_matters(words: List[str], gist: Any = None) -> List[str]:
        said = room.say(words)
        room.spoken += sum(not isinstance(w, str) for w in said)
        room.sentences += 1
        return ear.hear_sentence(said, spiking=spiking, again=lambda i, _: room.repeat(words[i]), gist=gist)

    def asks_sooner(words: List[str], gist: Any = None) -> List[str]:
        ear.UNSURE = SOONER
        heard = asks_where_it_matters(words, gist)
        del ear.UNSURE
        return heard

    def asks_for_all(words: List[str], gist: Any = None) -> List[str]:
        return asks_where_it_matters(words)

    def said_twice(words: List[str], gist: Any = None) -> List[str]:
        return ear.hear_sentence(room.say(words, 2), spiking=spiking)
    return {f.__name__: f for f in (alone, lessons_only, in_sentence, asks_for_all, asks_where_it_matters, asks_sooner, said_twice)}


def hear_sentences(room: Room, ways: Dict[str, Way], texts: List[List[str]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, way in ways.items():
        room.start_over()       # the same recordings for every way
        right, whole = [], []
        for words in texts:
            heard = way(words)
            right += [h == w for h, w in zip(heard, words) if w in room.of]
            whole.append(heard == words)
        out[name] = {"words_right": _share(right), "whole_sentences_right": _share(whole), **room.questions()}
    return out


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


def talk(room: Room, ways: Dict[str, Way], seed: int, which: str, n: int, brains: Path) -> Dict[str, Dict[str, float]]:
    taught = learn_to_converse(raised_brain(seed, brains), seed)

    def talker(way: Way) -> Callable[[], Callable[[str], str]]:
        def start() -> Callable[[str], str]:
            fresh = copy.deepcopy(taught)
            return lambda text: fresh.say(" ".join(way(tokenize_text(text), gist=fresh.gist))).text
        return start

    out = {}
    for name, way in {"typed": lambda words, gist: words, **ways}.items():
        room.start_over()
        out[name] = {**evaluate(talker(way), seed, which, n), **room.questions()}
    return out


def run_job(job: Tuple[int, bool, int, str, str]) -> Dict[str, Any]:
    seed, final, n, folder, brains = job
    speech, rng, t0 = SpokenWords(folder), np.random.default_rng(seed + 9), time.time()
    group, which = ("final", "final") if final else ("tuning", "second")
    ear, plain = taught_ears(speech, seed, Path(folder))
    rows = speech.of(ear.words, group, 60, rng)
    out: Dict[str, Any] = {"seed": seed, "vocabulary": len(ear.words), "words": hear_words(ear, speech, rows, rng)}
    out["words"]["nearest_average"] = nearest_average(ear, speech, speech.of(ear.words, "learn", 40, rng), rows)
    print(seed, round(time.time() - t0), out["words"], flush=True)
    room = Room(ear, speech, rows, seed)
    texts = [tokenize_text(t.text) for k in range(60) for t in make_up(1000 * seed + k + 700_000, *WORDINGS[which])]
    ways, summed = (listeners(ear, plain, room, spiking) for spiking in (True, False))
    # Nothing matters outside a conversation
    out["sentences"] = hear_sentences(room, {k: way for k, way in summed.items() if k not in ("asks_where_it_matters", "asks_sooner")}, texts)
    out["sentences_in_spikes"], out["same_in_sums"] = (hear_sentences(room, {"asks_for_all": w["asks_for_all"]}, texts[:30]) for w in (ways, summed))
    ear._net = None       # large, and copied along otherwise
    out["new_words"] = new_words(ear, speech, group, rng)
    print(seed, round(time.time() - t0), out["sentences"], out["new_words"], flush=True)
    if n:
        asking = "asks_where_it_matters"
        out["talk"] = talk(room, {k: summed[k] for k in ("in_sentence", "asks_for_all", asking, "asks_sooner")}, seed, which, n, Path(brains))
        out["talk_in_spikes"], out["talk_same_in_sums"] = (talk(room, {asking: w[asking]}, seed, which, min(n, 4), Path(brains))[asking] for w in (ways, summed))
        print(seed, round(time.time() - t0), {k: v["every turn"] for k, v in out["talk"].items()}, flush=True)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved seeds, people and wordings")
    ap.add_argument("--conversations", type=int, default=30, help="per brain")
    ap.add_argument("--speech", default=str(FOLDER))
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 1), help="each needs about 4 GB of memory")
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
