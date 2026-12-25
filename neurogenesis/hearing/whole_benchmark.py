"""
Can the brain with every skill be spoken to? The same words typed, and said by strangers that its ear never heard.

One raised brain (`mind.benchmark`) with one ear (`benchmark.taught_ears`) for each seed. Every word is another
recording of another stranger; words that the corpus has no recording of (one or two letters, invented names) stay typed, and
those of the lessons that it has too few of to teach them ("quieter", "pretzel").
The ear was not taught the words that only the tests have, so it has to make do with what it takes them for.

  small talk   conversations of ten turns, by the brain that has every skill
  skills       wishes fetched in the home, things done to things, "how", "why", "make it", comparing two things
  errands      in strange homes, as in `benchmarks.goal_benchmark`, after some days of living alone there

Ways of listening:

  typed        nothing to hear
  never asks   what it makes out at first, from the sound, the words around it and the things in view
  asks         it asks for unclear words, where another word that it may have heard would change what it does (`talk.gist_of`)

and, with --compare, two parts of that taken away: `blind` does not expect things in view, `alone` hears every word by itself;
and `asks less` and `asks more`, which take another lead of the likeliest word for sure.

Seeds follow `fair_benchmark`: DEV_SEEDS hear the `tuning` people in older wordings, FINAL_SEEDS the `final` people in
those of `held_out_spoken`, and get errands that no other benchmark had.

    export OPENBLAS_NUM_THREADS=1
    python3 -m neurogenesis.hearing.whole_benchmark --dir /tmp/brains       # raises ears that are missing, about half an hour each
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.goal_benchmark import ACTS, ERRANDS_FROM, HELP, _kept, asked_there, settle
from neurogenesis.benchmarks.wishes_benchmark import wishes_in_words
from neurogenesis.conversation.benchmark import WORDINGS, evaluate
from neurogenesis.hearing import held_out_spoken
from neurogenesis.hearing.benchmark import Room, taught_ears
from neurogenesis.hearing.corpus import FOLDER, SpokenWords, vocabulary
from neurogenesis.hearing.ear import Ear
from neurogenesis.hearing.talk import UNSURE, errand_of, gist_of, in_view
from neurogenesis.mind import held_out_wordings
from neurogenesis.mind.benchmark import JOINED, Examiner, get_mind
from neurogenesis.mind.mind import Mind
from neurogenesis.conversation import held_out_goals
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.home_world import split_wishes

WORDINGS["spoken"] = (held_out_spoken.TALK, held_out_spoken.REFERENCES)
WAYS, COMPARED = ("typed", "never asks", "asks"), ("asks less", "asks more", "blind", "alone")
UNSURE_BELOW = {"asks less": Ear.UNSURE, "asks more": 28.0}      # lead, instead of `talk.UNSURE`
FINAL_ERRANDS_FROM = 21_000      # `goal_benchmark` has used up those before
PARTS = ("small talk", "skills", "errands")
EACH = 60              # recordings of a word that may be said
Listen = Callable[[List[str], Callable[[Sequence[str]], object], Sequence[str]], List[str]]
Scores = Dict[str, float]


class Listening:
    """Strangers say what is typed, and this tells what the ear made of it, and counts."""

    def __init__(self, ear: Ear, room: Room, way: str):
        self.ear, self.room, self.way = ear, room, way
        self.words = self.right = 0
        self.log: List[Tuple[str, str]] = []

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Listening":
        return self             # the ear learns nothing here

    def __call__(self, words: List[str], gist: Callable[[Sequence[str]], object], there: Sequence[str]) -> List[str]:
        if self.way == "typed":
            return words
        said = self.room.say(words)
        spoken = [i for i, w in enumerate(said) if not isinstance(w, str)]
        self.room.spoken += len(spoken)
        self.room.sentences += 1
        more: Dict[str, Any] = {}
        self.ear.UNSURE = UNSURE_BELOW.get(self.way, UNSURE)
        if self.way.startswith("asks"):
            more = dict(again=lambda i, _: self.room.repeat(words[i]), gist=gist)
        heard = self.ear.hear_sentence(said, 1 if self.way == "alone" else 3, False, there=() if self.way in ("blind", "alone") else there, **more)
        self.words += len(spoken)
        self.right += sum(heard[i] == words[i] for i in spoken)
        self.log.append((" ".join(words), " ".join(heard)))
        return heard

    def counts(self) -> Scores:
        if self.way == "typed":
            return {}
        return {"words right": self.right / max(1, self.words), "questions per utterance": self.room.asked / max(1, self.room.sentences)}


class ByEar:
    """A mind that is only spoken to."""

    def __init__(self, mind: Mind, listen: Listening):
        self.__dict__.update(mind=mind, listen=listen)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.mind, name)

    def say(self, text: str) -> Any:
        return self.mind.say(" ".join(self.listen(tokenize_text(text), partial(gist_of, self.mind), in_view(self.mind))))


def small_talk(mind: Mind, listen: Listening, seed: int, final: bool, n: int) -> Scores:
    def start() -> Callable[[str], str]:
        fresh = ByEar(copy.deepcopy(mind), listen)
        return lambda text: fresh.say(text).text
    return evaluate(start, seed, "spoken" if final else "third", n)


def skills(mind: Mind, listen: Listening, seed: int, final: bool, n: int) -> Scores:
    examiner = Examiner(ByEar(copy.deepcopy(mind), listen), seed, final)
    examiner.words = held_out_spoken.CALLS if final else held_out_wordings.FIFTH
    wishes = wishes_in_words(split_wishes(seed)[1], held_out_spoken.WISHES if final else held_out_goals.DEV, seed, max(1, n // 4))
    todo: List[Callable[[], None]] = [partial(examiner.wish, i, *wish) for i, wish in enumerate(wishes)]
    todo += [partial(examiner.events, told) for told in (False, True) for _ in range(n)]
    todo += [examiner.plans] * n + [partial(examiner.real_things, False)] * n
    for k in np.random.default_rng(seed + 214_000).permutation(len(todo)):
        todo[int(k)]()
    marks = {k: float(np.mean([ok for _, ok in v])) for k, v in sorted(examiner.marks.items())}
    asked = ("wish", "happen", "how", "why", "make", "compare")
    return {"skills, mean": float(np.mean([marks[k] for k in asked if k in marks])), **marks}


def errands(lived: Any, listen: Listening, asked: Sequence[Tuple[str, int]]) -> Scores:
    who = copy.deepcopy(lived)
    who.home, who.learning = who.home.with_help(**HELP["all"]), False
    marks: Dict[str, List[bool]] = {}
    for kind, number in asked:
        who.home.begin(kind, number)
        heard = listen(tokenize_text(who.home.task.words), partial(errand_of, who.mind), ())
        who.home.task = replace(who.home.task, words=" ".join(heard))      # if it asks once more what is wanted, it hears the same again
        who.do_task()
        marks.setdefault(kind, []).append(bool(who.home.done))
    out = {kind: float(np.mean(m)) for kind, m in marks.items()}
    return {"errands, mean": float(np.mean(list(out.values()))), **out}


def run_job(job: Tuple[int, str], folder: Path, speech: str, final: bool, ways: Sequence[str], n: int, days: int) -> Dict[str, Any]:
    seed, part = job
    ear = taught_ears(SpokenWords(speech), seed, Path(speech))[0]
    voices, rng = SpokenWords(speech), np.random.default_rng(seed + 9)
    too_rare = set(vocabulary()) - set(ear.words)
    rows = voices.of(sorted(set(voices.word) - too_rare), "final" if final else "tuning", EACH, rng)
    room = Room(ear, voices, rows, seed)
    if part == "errands":
        asked, barred = asked_there(seed, n, FINAL_ERRANDS_FROM if final else ERRANDS_FROM)
        lived = settle(seed, folder, barred)
        lived.live(days, ACTS)
        test: Callable[[Listening], Scores] = lambda listen: errands(lived, listen, asked)
    else:
        mind = get_mind(seed, JOINED, folder)
        test = lambda listen: (small_talk if part == "small talk" else skills)(mind, listen, seed, final, n)
    out: Dict[str, Any] = {"seed": seed, "part": part, "scores": {}, "log": {}}
    for way in ways:
        room.start_over()       # the same recordings for every way
        listen = Listening(ear, room, way)
        out["scores"][way] = {**test(listen), **listen.counts()}
        out["log"][way] = listen.log
    return out


def _raise_ear(seed: int, speech: str) -> None:
    taught_ears(SpokenWords(speech), seed, Path(speech))


def judge(rows: Sequence[Dict[str, Any]], seeds: Sequence[int], ways: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for part in dict.fromkeys(r["part"] for r in rows):
        at = {r["seed"]: r["scores"] for r in rows if r["part"] == part}
        for m in dict.fromkeys(m for s in at.values() for way in ways for m in s[way]):
            line: Dict[str, Any] = {way: float(np.mean([at[s][way][m] for s in seeds if m in at[s][way]])) for way in ways if any(m in at[s][way] for s in seeds)}
            for new, old in (("asks", "typed"), ("asks", "never asks"), ("never asks", "blind"), ("never asks", "alone")):
                both = [s for s in seeds if new in at[s] and old in at[s] and m in at[s][new] and m in at[s][old]]
                if len(both) > 1:
                    line[f"{new} against {old}"] = paired([at[s][new][m] for s in both], [at[s][old][m] for s in both])._asdict()
            out[f"{part}: {m}"] = line
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved seeds, people and wordings")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=PARTS)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--ways", nargs="+", choices=(*WAYS, *COMPARED))
    ap.add_argument("--n", type=int, default=20, help="conversations, talks of each kind, and errands of each kind, per brain")
    ap.add_argument("--days", type=int, default=20, help="lived alone before the errands")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--speech", default=str(FOLDER))
    ap.add_argument("--workers", type=int, default=3, help="each needs about 2.5 GB of memory")
    ap.add_argument("--keep", type=Path, help="folder for what each job gave, so that a run that was stopped can go on")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--log", type=Path, help="what was said and heard; not for the final wordings")
    args = ap.parse_args(argv)
    seeds, ways = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS), args.ways or (*WAYS, *(COMPARED if args.compare else ()))
    run = partial(run_job, folder=args.dir, speech=args.speech, final=args.final, ways=ways, n=args.n, days=args.days)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(partial(_raise_ear, speech=args.speech), seeds))
        rows = list(pool.map(partial(_kept, run=run, keep=args.keep), [(s, p) for p in args.parts for s in seeds]))
    found = judge(rows, seeds, ways)
    for name, line in found.items():
        print(f"{name:52s}" + "".join(f"{way} {100 * line[way]:5.1f}  " for way in ways if way in line)
              + "".join(f" | {k} {100 * d['mean']:+.1f} ({100 * d['low']:+.1f} to {100 * d['high']:+.1f})" for k, d in line.items() if isinstance(d, dict)))
    if args.log and not args.final:
        args.log.write_text(json.dumps([{k: r[k] for k in ("seed", "part", "log")} for r in rows], indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "days": args.days, "each": args.n, "summary": found,
                                        "per_seed": [{k: v for k, v in r.items() if k != "log"} for r in rows]}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
