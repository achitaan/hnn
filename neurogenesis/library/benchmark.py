"""
Does looking things up help the brain with what it was never taught, and does it still know it days later?

Each brain gets quiz questions to answer in its own words and school science questions with answers to choose from:

  before    without a library, when it has looked nothing up yet
  looked up with the library
  later     days later without the library, asked in other words, after everything else it looked up and as many nights
  wiped     the same later questions with what it found wiped from memory
  never     questions it never had, asked on that later day: right is only to say that it does not know
  search    no brain at all: the page that plain word search puts first (its title, or the option it was found with)

"sure" is how often it answers without "maybe", and how often it is right then. `--talk` tests in the whole brain that
talk about its own world is left alone. Tune on DEV_SEEDS with the `tuning` questions; report with `--final`.

    python3 -m neurogenesis.library.benchmark --dir /tmp/brains --out results/looking_up_dev.json
"""

from __future__ import annotations

import argparse
import json
import re
import string
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np

from neurogenesis.library import questions
from neurogenesis.library.encyclopedia import CACHE, MORE_BOOKS, Encyclopedia, words_in
from neurogenesis.library.learning import learn_to_know, learn_to_read, read_lessons
from neurogenesis.library.looking_up import LookingUp
from neurogenesis.library.reader import Reader, shelf_names
from neurogenesis.library.reading import compare_options
from neurogenesis.library.remembering import Findings, reworded
from neurogenesis.shared.scoring import paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

NIGHTS = 5
_shelves: List[Encyclopedia] = []


class _Nobody:
    """Stands in for the rest of the brain, which has no part in this test."""

    def sleep(self) -> None: ...
    def start_over(self) -> None: ...


def get_reader(seed: int, shelves: Sequence[Encyclopedia], folder: Path) -> Reader:
    path = folder / "readers" / f"{seed}-{shelf_names([s.folder for s in shelves])}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        learn_to_read(shelves, seed).save(path)
    return Reader.load(path, shelves)


def _compare(job: Tuple[List[Path], Any]) -> Any:
    folders, q = job
    if [s.folder for s in _shelves] != folders:
        _shelves[:] = [Encyclopedia(f) for f in folders]
    return compare_options(q.question, q.options, _shelves)


def _share(right: Sequence[bool]) -> float:
    return float(np.mean(right)) if len(right) else 0.0


def test(seed: int, shelves: Sequence[Encyclopedia], folder: Path, part: str, compared: Sequence[Any]) -> Dict[str, Any]:
    """`shelves`: the books it has. Quiz questions are first searched for in the first of them."""
    general, science = questions.general(part), questions.science(part)
    reader = get_reader(seed, shelves, folder)
    same = {(q.question, tuple(q.options)): c for q, c in zip(science, compared)}
    reader.compare = lambda question, options, shelves: same[question, tuple(options)]        # what the books say does not depend on the brain
    brain = LookingUp(_Nobody(), None, learn_to_know(seed), reader, seed=seed)       # nothing here needs telling apart from talk
    out: Dict[str, Any] = {}

    def ask(rng: Any = None) -> Tuple[List[bool], List[bool], List[bool], List[bool]]:
        """Quiz answers right, and said for sure; science right, and answered at all."""
        say = (lambda q: reworded(q, rng)) if rng is not None else (lambda q: q)
        found = [brain.find_out(say(q.question)) for q in general]
        chosen = [brain.find_out(say(q.question), q.options) for q in science]
        return ([f is not None and questions.is_right(f.answer, q.answers) for f, q in zip(found, general)], [f is not None and f.sure for f in found],
                [f is not None and questions.plain(f.answer) == questions.plain(q.options[q.answer]) for f, q in zip(chosen, science)], [f is not None for f in chosen])

    def note(name: str, right: List[bool], sure: List[bool], chosen: List[bool], answered: List[bool]) -> None:
        # Where it does not know, it has to guess among the options
        guessed = [float(c) if a else 1.0 / len(q.options) for c, a, q in zip(chosen, answered, science)]
        levels = {level.lower(): _share([g for g, q in zip(guessed, science) if q.level == level]) for level in ("Easy", "Challenge")}
        out[name] = {"quiz": _share(right), "quiz said for sure": _share(sure), "quiz right when sure": _share([r for r, s in zip(right, sure) if s]),
                     "science": _share(guessed), **{f"science {k}": v for k, v in levels.items()}}

    brain.reader = None
    note("before", *ask())
    brain.reader = reader
    first = ask()
    note("looked up", *first)
    out["marks"] = {"quiz": [int(x) for x in first[0]], "science": [int(x) for x in first[2]]}

    brain.reader = None                      # the library is closed from here on
    for _ in range(NIGHTS):
        brain.sleep()
    rng = np.random.default_rng((seed, 310_000))
    later = ask(rng)
    note("later", *later)
    out["later"]["quiz, of those right at first"] = _share([b for a, b in zip(first[0], later[0]) if a])
    never = [brain.find_out(q.question) for q in questions.general("spare")]
    out["never"] = {"admits": _share([f is None for f in never])}
    out["synapses"] = {"reading": reader.n_synapses, "found": brain.findings.store.n_synapses, "findings": len(brain.findings)}
    brain.findings = Findings(seed)
    note("wiped", *ask(np.random.default_rng((seed, 310_000))))
    return out


# -- In the whole brain -----------------------------------------------------------------
class _Slots(dict):
    """Something for every slot of a wording."""
    VALUES = {"n": "bell", "a": "bell", "b": "pillow", "q": "hot", "r": "the bell", "e": "heat", "c": "hotter", "y": "pillow", "when": "two days ago", "s": "the bell is hot", "place": "left"}

    def __missing__(self, slot: str) -> str:
        return self.VALUES.get(slot, "bell")


def own_talk(final: bool) -> List[str]:
    """Whole sentences about its own world in wordings that no lesson has."""
    from neurogenesis.conversation import held_out_goals, held_out_wordings
    from neurogenesis.mind import free_talk, held_out_memory, held_out_wordings as held_out_calls
    from neurogenesis.speaking import fuller_items

    def texts(x: Any) -> Iterator[str]:
        if isinstance(x, str):
            yield x
        else:
            for y in x.values() if isinstance(x, dict) else x:
                yield from texts(y)

    out = []
    for module in (held_out_wordings, held_out_goals, held_out_calls, held_out_memory, free_talk, fuller_items):
        for name in dir(module):
            if name.isupper() and "REFERENCES" not in name and ("FINAL" in name) == final and isinstance(getattr(module, name), (dict, tuple)) and (module is not fuller_items or name.startswith("ASKING")):
                out += [re.sub(r"<\w+>", "bell", string.Formatter().vformat(t, (), _Slots())) for t in texts(getattr(module, name)) if " " in t]
    return out


def test_talk(seed: int, folder: Path, part: str) -> Dict[str, Any]:
    from neurogenesis.library.learning import learn_to_tell
    from neurogenesis.mind.benchmark import JOINED, get_mind

    elsewhere = learn_to_tell(get_mind(seed, JOINED, folder).listener, seed)
    own = own_talk(part.startswith("final"))
    wrong = [t for t in own if elsewhere.is_at_large(t)]
    return {"own talk left alone": 1 - len(wrong) / len(own), "sentences": len(own), "taken for questions about the world": wrong if not part.startswith("final") else len(wrong),
            "quiz noticed": _share([elsewhere.is_at_large(q.question) for q in questions.general(part)]),
            "science noticed": _share([elsewhere.is_at_large(q.question) for q in questions.science(part)])}


# -- Without a brain ----------------------------------------------------------------
def plain_search(shelves: Sequence[Encyclopedia], part: str) -> Dict[str, float]:
    """What word search finds by itself. It is the same every time."""
    general, science = questions.general(part), questions.science(part)
    out: Dict[str, float] = {}
    for n, shelf in enumerate(shelves):
        name = shelf_names([shelf.folder])
        if name != "science":            # its sentences have no titles
            titles, there = [], []
            for q in general:
                pages = [shelf[i] for i, _ in shelf.search(words_in(q.question), 12)]
                asked = set(questions.plain(q.question).split())
                named = [re.sub(r" \(.*\)$", "", p.title) for p in pages]
                new = [t for t in named if not set(questions.plain(t).split()) <= asked] or named       # a title that the question does not already say
                titles.append(bool(new) and questions.is_right(new[0], q.answers))
                there.append(any(f" {a} " in f" {questions.plain(p.title + ' . ' + p.text)} " for p in pages for a in q.answers))
            out[f"quiz, {name}"], out[f"quiz, answer is on the pages, {name}"] = _share(titles), _share(there)
        fits = [compare_options(q.question, q.options, shelves[n:n + 1])[1] for q in science]
        right = [int(np.argmax(f)) == q.answer for f, q in zip(fits, science)]
        out[f"science, {name}"] = _share(right)
        for level in ("Easy", "Challenge"):
            out[f"science {level.lower()}, {name}"] = _share([r for r, q in zip(right, science) if q.level == level])
    return out


# -- Running -------------------------------------------------------------------------
def _job(job: Tuple[int, List[Path], Path, str, Sequence[Any]]) -> Tuple[int, Dict[str, Any]]:
    seed, folders, folder, part, compared = job
    shelves = [Encyclopedia(f) for f in folders]
    return seed, plain_search(shelves, part) if seed < 0 else test(seed, shelves, folder, part, compared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path("/tmp/neurogenesis_brains"))
    parser.add_argument("--final", action="store_true", help="The questions and brains that nothing was tuned on")
    parser.add_argument("--more-books", action="store_true", help="Also the ARC corpus of science sentences and the longer articles of the full Wikipedia")
    parser.add_argument("--talk", action="store_true", help="Whether brains with every skill (raised by mind.benchmark) tell such questions from talk about their own world")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    folders = MORE_BOOKS if args.more_books else [CACHE]
    seeds, part = (FINAL_SEEDS, "final_2") if args.final else (DEV_SEEDS, "tuning")
    if args.talk:
        with ProcessPoolExecutor(args.workers) as pool:
            told = dict(zip(seeds, pool.map(test_talk, seeds, [args.dir] * len(seeds), [part] * len(seeds))))
        for name in ("own talk left alone", "quiz noticed", "science noticed"):
            print(f"{name:24s}", " ".join(f"{100 * t[name]:6.1f}" for t in told.values()))
        if args.out:
            args.out.write_text(json.dumps({"part": part, "brains": {str(s): t for s, t in told.items()}}, indent=1))
        return
    Encyclopedia(folders[0]).titles          # made once, before several want it
    if not all((args.dir / "readers" / f"{s}-{shelf_names(folders)}.npz").exists() for s in seeds):
        read_lessons(folders, args.workers)
    with ProcessPoolExecutor(args.workers) as pool:
        compared = list(pool.map(_compare, [(folders, q) for q in questions.science(part)], chunksize=4))
        found = dict(pool.map(_job, [(s, folders, args.dir, part, compared) for s in (-1, *seeds)]))
    alone = found.pop(-1)
    print("no brain, word search alone:", {k: round(v, 3) for k, v in alone.items()})
    summary: Dict[str, Any] = {}
    for name in ("before", "looked up", "later", "wiped"):
        for what in found[seeds[0]][name]:
            values = [found[s][name][what] for s in seeds]
            summary[f"{name}: {what}"] = [float(np.mean(values)), float(np.std(values))]
    summary["never: admits"] = [float(np.mean([found[s]["never"]["admits"] for s in seeds])), 0.0]
    whats = ("quiz", "science", "science easy", "science challenge")
    for what in whats:
        # Word search in the books that suit it best: sentences about science for science, otherwise the first shelf
        same = f"{what}, science" if f"{what}, science" in alone else f"{what}, {shelf_names(folders[:1])}"
        looked = [found[s]["looked up"][what] for s in seeds]
        summary[f"looked up over before, {what}"] = list(paired(looked, [found[s]["before"][what] for s in seeds]))
        summary[f"looked up over search, {what}"] = list(paired(looked, [alone[same]] * len(seeds)))
        summary[f"later over wiped, {what}"] = list(paired([found[s]["later"][what] for s in seeds], [found[s]["wiped"][what] for s in seeds]))
    for k, v in summary.items():
        print(f"{k:48s}", " ".join(f"{100 * x:6.1f}" for x in v))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"part": part, "books": shelf_names(folders), "word search": alone, "summary": summary, "brains": {str(s): found[s] for s in seeds}}, indent=1))


if __name__ == "__main__":
    main()
