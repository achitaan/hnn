"""
Building sentences learned from real speech to children, against learned from the lessons' grammar.

For every brain (the seeds of `fair_benchmark`), kinds of words are found by listening to all of
AO-CHILDES (`WordKinds`, PR 24), and then three speakers learn, each from scratch:
  real      utterances said to children (`N_REAL`), with the meaning `Reader` takes from each;
  lessons   the 8,000 sentences of `build_lessons`, read the same way;
  both      the two mixed.
They are asked to say again, from its meaning alone, real utterances that none of them heard, and
to say what is meant about made-up scenes (as in `benchmark.told`), scored by `judge`. A trigram
model of the same real utterances, searching for the likeliest order of the same meaning, is the
comparison for real speech; `benchmark.py` holds the scores of the first speaker, which learned from
the lessons' own kind of meaning.

    python -m neurogenesis.speaking.real_benchmark [--final] [--out results/real_speech_final.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.language.childes import heard_speech as heard_words
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.speaking.benchmark import link_parser
from neurogenesis.speaking.judge import judge
from neurogenesis.speaking.lessons import CORE_CONCEPTS, GrownUp, build_lessons, make_up_message
from neurogenesis.speaking.real_speech import (
    END, JOIN, LITTLE, PERSON, Meaning, Reader, RealSpeaker, Utterance, heard_speech, may_follow, plain, spell,
)
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

N_REAL = 40_000
N_LESSONS = 8_000
N_TEST = 800
N_SCENES = 300
FOLDER = Path(os.environ.get("NEUROGENESIS_BRAINS", "/tmp/neurogenesis_brains"))


def kinds_for(seed: int) -> WordKinds:
    path = FOLDER / f"kinds_{seed}.npz"
    if path.exists():
        return WordKinds.load(path)
    kinds = WordKinds(seed)
    kinds.listen(heard_words())
    path.parent.mkdir(parents=True, exist_ok=True)
    kinds.save(path)
    return kinds


def _find_kinds(seed: int) -> None:
    kinds_for(seed)


def split(seed: int, reader: Reader, utterances: Sequence[Utterance]) -> Tuple[List[Utterance], List[Utterance]]:
    """Utterances of 3 to 10 known words: some to hear, and others, never heard, to say again."""
    fit = [u for u in utterances if 3 <= len(u[0]) <= 10 and all(w in LITTLE or w in PERSON or w in JOIN or w in reader.kinds.kind_of for w in u[0])]
    order = np.random.default_rng(seed).permutation(len(fit))
    held = [fit[i] for i in order[:2 * N_TEST]]
    kept = {u for u, _ in held}
    hear = [u for u in (fit[i] for i in order[2 * N_TEST:]) if u[0] not in kept][:N_REAL]
    heard = {u for u, _ in hear}
    return hear, [u for u in held if u[0] not in heard][:N_TEST]


def lessons(seed: int) -> List[Utterance]:
    return [(tuple(s.split()[:-1]), False) for _, s in build_lessons(N_LESSONS, seed + 11)]


def scenes(seed: int) -> Tuple[list, List[Utterance]]:
    """Made-up things to say, and how a grown-up says them, which only the meaning is taken from."""
    grown_up, rng = GrownUp(np.random.default_rng(seed + 7)), np.random.default_rng(seed + 9)
    messages = [make_up_message(rng) for _ in range(N_SCENES)]
    return messages, [(tuple(grown_up.say(m).split()[:-1]), False) for m in messages]


# -- Comparison --------------------------------------------------------------------------
class Trigram:
    """Counts of three words in a row, with Witten-Bell smoothing, and a search for the likeliest order of a meaning."""

    def __init__(self, utterances: Sequence[Utterance]):
        self.c, self.h, self.t = (Counter(), Counter(), Counter()), (Counter(), Counter(), Counter()), (Counter(), Counter(), Counter())
        for u, _ in utterances:
            words = ("<s>", "<s>", *u, END)
            for i in range(2, len(words)):
                for n in range(3):
                    ctx = words[i - n:i]
                    self.t[n][ctx] += (ctx, words[i]) not in self.c[n]
                    self.c[n][ctx, words[i]] += 1
                    self.h[n][ctx] += 1

    def logp(self, ctx: Tuple[str, str], w: str) -> float:
        p = 1e-5
        for n in range(3):
            x = ctx[2 - n:]
            if self.h[n][x]:
                p = (self.c[n][x, w] + self.t[n][x] * p) / (self.h[n][x] + self.t[n][x])
        return math.log(p)

    def say(self, m: Meaning, kinds: set, width: int = 12, longest: int = 18) -> List[str]:
        """Beam search over the orders the meaning allows; an ending rewrites the word before it."""
        ctx = lambda words: tuple((["<s>", "<s>"] + words)[-2:])
        beams = [(0.0, 0.0, [], [])]       # score, score before the last word, steps, words
        done: List[Tuple[float, List[str]]] = []
        for _ in range(longest):
            best = max((d for d, _ in done), default=-math.inf)
            grown: Dict[tuple, tuple] = {}
            for score, before, steps, words in beams:
                for step in may_follow(m, steps, kinds):
                    if step == END:
                        done.append((score + self.logp(ctx(words), END), words))
                        continue
                    i = RealSpeaker._which(m, steps, step)
                    if step.startswith("+"):
                        out = words[:-1] + [spell(words[-1], step[1:])]
                        new = (before + self.logp(ctx(words[:-1]), out[-1]), before)
                    else:
                        out = words + [m.items[i].word if i is not None and m.items[i].thing is not None else step]
                        new = (score + self.logp(ctx(words), out[-1]), score)
                    if new[0] <= best:
                        continue
                    later = steps + [(step, i)]
                    key = (ctx(out), frozenset(j for _, j in later if j is not None), sum(x in ("not", "n't") for x, _ in later), step.startswith("+"))
                    if key not in grown or grown[key][0] < new[0]:
                        grown[key] = (*new, later, out)
            by_said: Dict[int, list] = {}
            for g in grown.values():
                by_said.setdefault(len(g[2]) - sum(x in LITTLE for x, _ in g[2]), []).append(g)
            beams = [g for group in by_said.values() for g in sorted(group, key=lambda g: -g[0])[:width]]
            if not beams:
                break
        return max(done, key=lambda d: d[0])[1] if done else []


def parses(sentences: Sequence[str]) -> Optional[List[bool]]:
    """link-grammar's verdicts, a hundred at a time, one by one where it loses count; None where it is not installed."""
    out: List[bool] = []
    for i in range(0, len(sentences), 100):
        part = link_parser(sentences[i:i + 100])
        if part is None:
            part = [bool(v and v[0]) for v in (link_parser([x]) for x in sentences[i:i + 100])]
            if not any(part) and link_parser(["the dog runs ."]) is None:
                return None
        out += part
    return out


# -- One brain ---------------------------------------------------------------------------
def score(said: Sequence[Sequence[str]], test: Sequence[Utterance], messages: Optional[list] = None) -> Dict[str, float]:
    out: Dict[str, float] = {"same as said": float(np.mean([plain(a) == plain(b) for (a, _), b in zip(test, said)]))}
    long_ = [plain(a) == plain(b) for (a, _), b in zip(test, said) if len(a) >= 6]
    out["same as said, 6 words or more"] = float(np.mean(long_))
    parsed = parses([" ".join(plain(s)) for s in said])
    if parsed is not None:
        out["link-grammar"] = float(np.mean(parsed))
    if messages is not None:
        verdicts = [judge(" ".join(plain(s)) + " .", m, set(CORE_CONCEPTS)) for s, m in zip(said, messages)]
        out["well formed"], out["says what was meant"] = (float(x) for x in np.mean(verdicts, axis=0))
    return out


def run(job: Tuple[int, str]) -> Tuple[int, str, dict]:
    seed, who = job
    kept = FOLDER / f"real_speech_{seed}_{who}_{N_REAL}.json"      # a finished job is not done again
    if kept.exists():
        return seed, who, json.loads(kept.read_text())
    utterances = heard_speech()
    reader = Reader(kinds_for(seed), utterances)
    hear, test = split(seed, reader, utterances)
    messages, scene_words = scenes(seed)
    result: dict = {}
    if who == "trigram":
        lm = Trigram(hear)
        kinds = {s for u, a in hear for s, _ in reader.read(u, a)[1]} | {END} | set(LITTLE) | set(PERSON) | set(JOIN) | {"+s", "+ing", "+ed", "+er"}
        say = lambda us: [lm.say(reader.read(u, a)[0], kinds) for u, a in us]
    else:
        heard = {"real": hear, "lessons": lessons(seed), "both": hear + lessons(seed)}[who]
        heard = [heard[i] for i in np.random.default_rng(seed + 3).permutation(len(heard))]
        speaker = RealSpeaker(reader, seed)
        result["right while learning"] = speaker.learn(heard)
        say = speaker.say_again
    said = say(test)
    result["real"] = score(said, test)
    result["examples"] = [" ".join(a) + " | " + " ".join(b) for (a, _), b in list(zip(test, said))[:20]]
    said = say(scene_words)
    result["scenes"] = score(said, scene_words, messages)
    result["scene examples"] = [" ".join(a) + " | " + " ".join(b) for (a, _), b in list(zip(scene_words, said))[:20]]
    kept.write_text(json.dumps(result))
    return seed, who, result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--who", nargs="*", default=["real", "both", "lessons", "trigram"])
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(_find_kinds, seeds))
    with ProcessPoolExecutor(args.workers) as pool:     # a speaker needs about 3 GB
        done = list(pool.map(run, [(s, w) for s in seeds for w in args.who]))
    per_seed: dict = {}
    for seed, who, r in done:
        per_seed.setdefault(str(seed), {})[who] = r
    summary = {}
    for who in args.who:
        for part in ("real", "scenes"):
            for key in per_seed[str(seeds[0])][who][part]:
                values = [per_seed[str(s)][who][part][key] for s in seeds if key in per_seed[str(s)][who][part]]
                summary[f"{part} | {who} | {key}"] = [round(float(np.mean(values)), 4), round(float(np.std(values)), 4)]
    for k, (mean, sd) in summary.items():
        print(f"{k:55s} {100 * mean:6.1f} ± {100 * sd:4.1f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"seeds": seeds, "n_real": N_REAL, "n_lessons": N_LESSONS, "summary": summary, "per_seed": per_seed}, indent=1))


if __name__ == "__main__":
    main()
