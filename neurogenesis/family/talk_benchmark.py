"""
Does the brain of `gpt-talk` get better when a person corrects it?

A person tells it 60 things that happened, one at a time, and it says each back in its own words.
Three brains raised alike hear the same things:

  uncorrected   nobody minds its mistakes
  told again    after a mistake it hears the right sentence once more, as just another sentence
  corrected     after a mistake the person says "no , ...", and it practises until it says it so

Afterwards all go through what they were told again, say new sentences with the same special forms
("went", "feet"), and take the exam of `benchmark`. Also: whether "no , ..." with another fact is
taken as a fact, and whether earlier conversations (`neurogenesis.conversation.benchmark`) still go
as well. Seeds follow `fair_benchmark`.

    python3 -m neurogenesis.family.talk_benchmark
    python3 -m neurogenesis.family.talk_benchmark --final --out results/corrections_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import evaluate, raised_brain
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.family.benchmark import examine
from neurogenesis.family.english import Happening, Home, Mention, past, plural, say_it, spell
from neurogenesis.family.parent import _variation
from neurogenesis.family.talk import _SENSING, Talk, raise_speaker
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

PEOPLE = ("uncorrected", "told again", "corrected")
THINGS_TOLD = 60


def happenings(seed: int, n: int) -> List[Happening]:
    """Things somebody did, does or will do, with rare words as often as common ones."""
    home, out = Home(seed + 70_000), []
    while len(out) < n:
        h = home.happens(often=False)
        if h.does and h.does not in _SENSING and h.form in ("say", "deny"):      # sensing is for the conversation: "i taste the apple ."
            out.append(h)
    return out


def special_forms(h: Happening, rng: np.random.Generator, n: int = 4) -> List[Tuple[str, Happening]]:
    """Each special form in this one, with other sentences it belongs in, half of them with a noun before the verb and half after it."""
    home, out = Home(int(rng.integers(1 << 30)) + 80_000), []
    if h.when == "past" and h.form == "say" and past(h.does) != spell(h.does, "-ed"):
        out += [(past(h.does), Happening(who, h.does, h.what, when="past")) for who in rng.permutation([Mention(p) for p in ("she", "they", "we", "it")] + [
            Mention("woman"), Mention("child", known=False)])[:n]]
    for m in (h.who, h.what):
        if m is not None and m.many and plural(m.noun) != spell(m.noun, "-s"):
            several = Mention(m.noun, many=True)
            for i in range(n):
                other = home.happens(often=False)
                while other.does is None or other.what is None or m.noun in (other.who.noun, other.what.noun):
                    other = home.happens(often=False)
                out.append((plural(m.noun), replace(other, form="say", **{"who" if i % 2 else "what": several})))
    return out


def _meaning(form: str, h: Happening) -> str:
    """What the person says when asked about a word."""
    if h.does and form == past(h.does):
        return f"it means {h.does} ."
    return next((f"it means {m.noun} ." for m in (h.who, h.what) if m is not None and m.many and plural(m.noun) == form), "never mind .")


def tell(talk: Talk, things: Sequence[Happening], person: str) -> Dict[str, Any]:
    first, after, wrong, understood = [], [], [], []
    for h in things:
        right = " ".join(say_it(h, "brain"))
        said = talk.say(" ".join(say_it(h, "parent"))).text
        asked = talk.puzzle[0] if talk.puzzle is not None else None
        if asked:
            said = talk.say(_meaning(asked, h)).text
        understood.append(talk.last is not None and talk.last.about == h)
        first.append(said.endswith(right))
        if first[-1]:
            continue
        wrong.append(h)
        if person == "told again":
            talk.speaker.hear(say_it(h, "parent"), h, "parent")
        elif person == "corrected":
            said = talk.say("no , " + " ".join(say_it(h, "parent"))).text
            if talk.puzzle is not None:
                said = talk.say(_meaning(talk.puzzle[0], h)).text
            after.append(said.endswith(right))
    half = len(things) // 2
    again = {id(h): tuple(talk.speaker.say(h)) == say_it(h, "brain") for h in things}
    rng = np.random.default_rng(len(things))
    forms = [(w, f) for h in wrong for w, f in special_forms(h, rng)]
    out = {
        "understood what it was told": float(np.mean(understood)),
        "right at once, first half": float(np.mean(first[:half])), "right at once, second half": float(np.mean(first[half:])),
        "all of them, afterwards": float(np.mean(list(again.values()))),
        "those it got wrong, afterwards": float(np.mean([again[id(h)] for h in wrong])),
    }
    if after:
        out["right straight after a correction"] = float(np.mean(after))
    if forms:
        out["their special forms in new sentences"] = float(np.mean(
            [w in talk.speaker.say(f) for w, f in forms]))
        out["those new sentences without any mistake"] = float(np.mean([tuple(talk.speaker.say(f)) == say_it(f, "brain") for _, f in forms]))
    return out


def new_facts(talk: Talk, things: Sequence[Happening], rng: np.random.Generator) -> float:
    """How often "no , ..." with another fact replaces the first in memory, and is not taken as another wording."""
    ok = []
    for h in things:
        other = _variation(h, rng)
        while other.form not in ("say", "deny") or (other.when, other.form) == (h.when, h.form):
            other = _variation(h, rng)
        trial = copy.deepcopy(talk)
        trial.say(" ".join(say_it(h, "parent")))
        trial.say("no , " + " ".join(say_it(other, "parent")))
        ok.append(bool(trial.told) and (trial.told[-1].when, trial.told[-1].form) == (other.when, other.form) and len(trial.told) == 1)
    return float(np.mean(ok))


def run_seed(job: Any) -> Dict[str, Any]:
    seed, wordings, folder, conversations = job
    path = Path(folder) / str(seed) / "talk.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        Talk(learn_to_converse(raised_brain(seed, Path(folder)), seed), raise_speaker(seed)).save(path)
    fresh = Talk.load(path)
    things = happenings(seed, THINGS_TOLD)
    out: Dict[str, Any] = {"seed": seed, "before": examine(fresh.speaker, seed)}
    for person in PEOPLE:
        talk = copy.deepcopy(fresh)
        out[person] = {**tell(talk, things, person), **{f"exam: {k}": v for k, v in examine(talk.speaker, seed).items()}}
    out["new facts taken as facts"] = new_facts(fresh, things[:20], np.random.default_rng(seed))

    def start(make: Callable[[], Any]) -> Callable[[], Callable[[str], str]]:
        def begin() -> Callable[[str], str]:
            talk = make()
            return lambda text: talk.say(text).text
        return begin

    out["conversations"] = {
        "without": evaluate(start(lambda: copy.deepcopy(fresh.conversation)), seed, wordings, conversations),
        "with": evaluate(start(lambda: copy.deepcopy(fresh)), seed, wordings, conversations),
    }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--conversations", type=int, default=40, help="earlier conversations per brain")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(s, "final" if args.final else "dev", args.brains, args.conversations) for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_seed, jobs))

    def cell(values: Sequence[Optional[float]]) -> str:
        v = [100 * x for x in values if x is not None]
        return f"{np.mean(v):9.1f}±{np.std(v):4.1f}" if v else " " * 14

    print(" " * 44 + f"{'before':>14s}" + "".join(f"{p:>14s}" for p in PEOPLE))
    for m in dict.fromkeys(k for r in rows for p in PEOPLE for k in r[p]):
        print(m.ljust(44) + cell([r["before"].get(m.replace("exam: ", "")) if "exam" in m else None for r in rows])
              + "".join(cell([r[p].get(m) for r in rows]) for p in PEOPLE))
    print("new facts taken as facts".ljust(44) + cell([r["new facts taken as facts"] for r in rows]))
    print("\nearlier conversations".ljust(45) + f"{'without':>14s}{'with':>14s}")
    for m in rows[0]["conversations"]["without"]:
        print(m.ljust(44) + "".join(cell([r["conversations"][w].get(m) for r in rows]) for w in ("without", "with")))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "per_brain": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
