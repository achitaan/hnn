"""
The brain against language models in a new world: does it learn there, and does it remember?

  talk    ten days of talk, then questions about them (`days_of_talk`)
  home    twenty days in a strange home with tools nobody explains, then errands there (`strange_home`)

First the brain goes through it. What it lived through, and how it did, is kept in a folder; a language model then gets the same
history in its prompt and the same questions and errands: with `all` of the history, the `last` three days, or `none`.
Seeds follow `fair_benchmark`. Practice seeds hear the wordings SECOND and have the PRACTICE tools, `--final` takes FINAL for both.

    python3 -m neurogenesis.against_llm.benchmark brain --final --keep /tmp/new_world
    python3 -m neurogenesis.against_llm.benchmark model --final --keep /tmp/new_world --gguf qwen3.5-9b.gguf
    LLM_API_KEY=... python3 -m neurogenesis.against_llm.benchmark model --final --keep /tmp/new_world \\
        --url https://.../v1 --model qwen4-max --prices 1.5 0.15 4.5 --most-dollars 20
    python3 -m neurogenesis.against_llm.benchmark show --final --keep /tmp/new_world

`known` asks a language model what the brain was tested on in the small world that it was raised in (`known_world`), with all of
what the brain knows of that world in the prompt:

    python3 -m neurogenesis.against_llm.benchmark known --final --gguf qwen3.5-9b.gguf --arc ARC-V1-Feb2018.zip

`look_up` asks general knowledge questions, with and without the pages that the brain's search found (`looking_up`):

    python3 -m neurogenesis.against_llm.benchmark look_up --final --gguf qwen3.5-9b.gguf --questions questions_final.jsonl

Every run on this machine also says how many tokens an API would charge for (`Bill`).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.against_llm import days_of_talk, known_world, looking_up, strange_home
from neurogenesis.against_llm.chat import Bill, Chats, Local, Remote
from neurogenesis.benchmarks.gadget_benchmark import DAYS, HOMES, TASKS, asked_there, exam
from neurogenesis.benchmarks.goal_benchmark import practised_chooser
from neurogenesis.benchmarks.living_benchmark import ACTS
from neurogenesis.brain.choosing import Chooser
from neurogenesis.brain.discovering import Discoverer
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.workbench import Workbench

PARTS = ("talk", "home")


def _kept(keep: Path, final: bool, part: str, who: str, seed: int, history: str = "all") -> Path:
    return keep / ("final" if final else "practice") / part / f"{who}-{history}-{seed}.json"


def journal_home(seed: int, final: bool) -> strange_home.Journal:
    """The home of `gadget_benchmark`, with everything written down."""
    home = strange_home.Journal(HOMES + seed, "final" if final else "practice")
    home.dials = Workbench(seed).dials
    return home


# -- The brain ---------------------------------------------------------------------------------

def brain_talks(seed: int, brains: Path, final: bool) -> Dict[str, Any]:
    from neurogenesis.family.talk import Talk
    from neurogenesis.mind.one_brain_benchmark import get_speaker
    from neurogenesis.mind.recalling import learn_to_recall
    mind = get_mind(seed, JOINED, brains)
    if mind.recaller is None:                           # raised before it could be asked for what it was told
        learn_to_recall(mind, seed)
    days = days_of_talk.make_days(seed, "FINAL" if final else "SECOND")
    replies = days_of_talk.brain_replies(Talk(mind, get_speaker(seed, brains)), days)
    return {"marks": days_of_talk.marks(days, replies), "replies": replies}


def brain_at_home(seed: int, brains: Path, final: bool, n_days: int = DAYS) -> Dict[str, Any]:
    which = "final" if final else "practice"
    asked, barred = asked_there(seed, which, TASKS)
    mind = get_mind(seed, JOINED, brains)
    mind.chooser = Chooser.load(practised_chooser(seed, brains))
    home = journal_home(seed, final)
    who = Discoverer(mind, home, seed=seed, barred=barred)
    who.live(n_days, ACTS)
    journal, home.days = home.days, []
    marks: Dict[str, List[bool]] = {}
    for errand in asked:                                # one at a time, as each errand of a language model begins anew
        done = exam(copy.deepcopy(who), [errand], "all")[errand[0]]
        marks.setdefault(errand[0], []).append(bool(done))
    return {"marks": marks, "journal": journal, "asked": asked}


def _brain_job(job: Tuple[str, int], keep: Path, brains: Path, final: bool) -> None:
    part, seed = job
    path = _kept(keep, final, part, "brain", seed)
    if not path.exists():
        found = (brain_talks if part == "talk" else brain_at_home)(seed, brains, final)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found))
        print(part, seed, {k: float(np.mean(v)) for k, v in found["marks"].items()}, flush=True)


# -- The language model --------------------------------------------------------------------------

def test_model(chats: Chats, part: str, seed: int, history: str, keep: Path, final: bool, per_kind: int) -> None:
    """Errands are kept one by one, so that a run that was stopped goes on with the rest."""
    path = _kept(keep, final, part, chats.name, seed, history)
    before = copy.copy(chats.bill)
    path.parent.mkdir(parents=True, exist_ok=True)
    if part == "talk":
        if path.exists():
            return
        days = days_of_talk.make_days(seed, "FINAL" if final else "SECOND")
        replies = days_of_talk.model_replies(chats, days, history)
        path.write_text(json.dumps({"marks": days_of_talk.marks(days, replies), "replies": replies, "bill": _since(before, chats)}))
    else:
        lived = json.loads(_kept(keep, final, part, "brain", seed).read_text())
        errands = strange_home.shown_errands([tuple(e) for e in lived["asked"]], per_kind)
        found: Dict[str, Any] = json.loads(path.read_text()) if path.exists() else {"done": [], "bill": {}}
        earlier = found["bill"]

        def finished(errand: Dict[str, Any]) -> None:
            found["done"].append(errand)
            found["bill"] = {k: v + earlier.get(k, 0) for k, v in _since(before, chats).items()}
            right = {tuple(e["errand"]): e["right"] for e in found["done"]}
            found["marks"] = {}
            for e in errands:
                if e in right:
                    found["marks"].setdefault(e[0], []).append(right[e])
            path.write_text(json.dumps(found))
            print("  errand", seed, history, *errand["errand"], errand["right"], errand["turns"], flush=True)

        rest = [e for e in errands if e not in {tuple(d["errand"]) for d in found["done"]}]
        if not rest:
            return
        strange_home.run_errands(chats, journal_home(seed, final), lived["journal"], rest, history, finished=finished)
    found = json.loads(path.read_text())
    print(part, seed, history, {k: float(np.mean(v)) for k, v in found["marks"].items()}, found["bill"], flush=True)


def _since(before: Bill, chats: Chats) -> Dict[str, int]:
    return {k: v - getattr(before, k) for k, v in chats.bill.as_dict().items()}


def test_once(chats: Chats, what: str, part: str, keep: Path, final: bool, run: Callable[[], Dict[str, List[bool]]]) -> None:
    path = keep / ("final" if final else "practice") / what / f"{chats.name}-{part}.json"
    if not path.exists():
        before = copy.copy(chats.bill)
        marks = run()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"marks": marks, "bill": _since(before, chats)}))
    found = json.loads(path.read_text())
    print(part, {k: round(float(np.mean(v)), 3) for k, v in found["marks"].items()}, found["bill"], flush=True)


# -- Showing it -----------------------------------------------------------------------------------

def summary(keep: Path, final: bool, seeds: Sequence[int], per_kind: int) -> Dict[str, Any]:
    """For each part, who, and history: the mean of each brain's (or home's) marks, kind by kind, on what all were asked."""
    out: Dict[str, Any] = {}
    for part in PARTS:
        rows: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {}
        for path in sorted((keep / ("final" if final else "practice") / part).glob("*.json")):
            who, history, seed = path.stem.rsplit("-", 2)
            if int(seed) in seeds:
                found = json.loads(path.read_text())
                if part == "talk":                      # the replies are kept, so that all are marked by the same rules
                    found["marks"] = days_of_talk.marks(days_of_talk.make_days(int(seed), "FINAL" if final else "SECOND"), found["replies"])
                rows.setdefault((who, history), {})[int(seed)] = found
        for (who, history), of in rows.items():
            kinds: Dict[str, List[float]] = {}
            for found in of.values():
                for kind, marks in found["marks"].items():
                    kinds.setdefault(kind, []).append(float(np.mean(marks[:per_kind] if part == "home" else marks)))
            means = {k: float(np.mean(v)) for k, v in kinds.items()}
            row: Dict[str, Any] = {"seeds": sorted(of), "all": float(np.mean(list(means.values()))), **means}
            if who == "brain" and part == "home":
                row["all, every errand"] = float(np.mean([np.mean(m) for f in of.values() for m in f["marks"].values()]))
            if "bill" in next(iter(of.values())):
                row["bill"] = {k: sum(f["bill"][k] for f in of.values()) for k in next(iter(of.values()))["bill"]}
            out.setdefault(part, {})[f"{who}, {history}"] = row
    return out


def show(found: Dict[str, Any], prices: Optional[Sequence[float]] = None) -> None:
    for part, rows in found.items():
        print(f"\n{part}")
        for who, row in rows.items():
            print(f"  {who:34s} {100 * row['all']:5.1f}  ({len(row['seeds'])})  " + ", ".join(f"{k} {100 * v:.0f}" for k, v in row.items() if isinstance(v, float) and k != "all"))
            if "bill" in row:
                b = row["bill"]
                cost = f", ${Bill(**b).dollars(prices[0], prices[2], prices[1]):.2f}" if prices else ""
                print(f"  {'':34s} {b['calls']} replies, {b['read']:,} tokens read ({b['again']:,} of them again), {b['written']:,} written{cost}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("brain", "model", "known", "look_up", "show"))
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds, wordings and tools")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--parts", nargs="+", choices=(*PARTS, *known_world.PARTS), help="talk and home; for `known` talk, which, untold, language and science")
    ap.add_argument("--arc", type=Path, help="the zip file ARC-V1-Feb2018 with school science questions")
    ap.add_argument("--histories", nargs="+", choices=days_of_talk.HISTORIES, default=days_of_talk.HISTORIES)
    ap.add_argument("--questions", type=Path, help="the file of general knowledge questions")
    ap.add_argument("--most-questions", type=int, default=400, help="of each kind, for look_up")
    ap.add_argument("--keep", type=Path, default=Path("/tmp/new_world"), help="folder for what each run gave")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept, in minds/")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--errands", type=int, default=1, help="of each kind and home, for a language model")
    ap.add_argument("--gguf", help="a language model on this machine")
    ap.add_argument("--size", type=int, default=98_304, help="tokens that fit in all its chats together")
    ap.add_argument("--at-once", type=int, default=8)
    ap.add_argument("--url", help="or one behind an API")
    ap.add_argument("--model")
    ap.add_argument("--prices", nargs=3, type=float, metavar=("READ", "AGAIN", "WRITTEN"), help="dollars for a million tokens")
    ap.add_argument("--most-dollars", type=float, help="stop before more than this is spent")
    ap.add_argument("--more", type=json.loads, default={}, help="JSON that goes into every request")
    ap.add_argument("--thinks", type=int, default=0, help="tokens that a reply may take on top, to think")
    ap.add_argument("--mark", action="store_true", help="ask the API to keep the shared beginning, which makes it cheaper to read again")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    parts = args.parts or (known_world.PARTS if args.what == "known" else PARTS)
    if args.what == "brain":
        with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
            list(pool.map(partial(_brain_job, keep=args.keep, brains=args.dir, final=args.final), [(p, s) for p in parts for s in seeds]))
    elif args.what != "show":
        if args.url:
            if args.prices is None or args.most_dollars is None or not args.model:
                ap.error("an API costs money: give --model, --prices and --most-dollars")
            chats: Chats = Remote(args.url, args.model, most_dollars=args.most_dollars, prices=tuple(args.prices), at_once=args.at_once, more=args.more, thinks=args.thinks, mark=args.mark)
        elif args.gguf:
            chats = Local(args.gguf, args.at_once, args.size)
        else:
            ap.error("give --gguf or --url")
        if args.what == "known":
            for part in parts:
                if part != "science" or args.arc:
                    test_once(chats, "known", part, args.keep, args.final, partial(known_world.run, chats, part, seeds, args.final, args.arc))
            return 0
        if args.what == "look_up":
            for kind in ("quiz", "science"):
                for pages in (False, True):
                    test_once(chats, "look_up", f"{kind}-{'pages' if pages else 'head'}", args.keep, args.final,
                              partial(looking_up.run, chats, args.questions, kind, pages, args.most_questions))
            return 0
        for seed in seeds:                              # one seed after the other, so that a run that stops early is of use
            for part in parts:
                for history in args.histories:
                    test_model(chats, part, seed, history, args.keep, args.final, args.errands)
    found = summary(args.keep, args.final, seeds, args.errands)
    show(found, args.prices)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "summary": found}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
