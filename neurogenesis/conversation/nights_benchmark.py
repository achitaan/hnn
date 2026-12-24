"""
Learning sentences over many days, with and without sleep.

Every form of sentence in the lessons is heard on one day only. On `topic` days all sentences of
a day want the same thing (33 days: only questions about how things feel today, only things leaving
tomorrow); on `mixed` days each day brings a few forms of every kind. `later` is a brain that has
already had all its lessons, and then hears 11 days of new wordings (DEV and SECOND) by topic.

  awake       nothing happens at night
  again       every evening the day's own sentences are practised again, as often as a night dreams
  sleep       `Listener.sleep`: remembered sentences from any day come back
  own answer  the same, but the brain has to rely on what it takes the sentences to mean by then
  no days     only for `later`: the brain as it was before those days
  shuffled    all days' sentences in one random order: no days at all, and no nights

Scored: how many sentences are understood completely (what is wanted, and the part of every word),
for the sentences of each day that evening, for all days' sentences at the end, and for wordings
never heard; and how many turns of a conversation in wordings never heard are answered right.
Seeds and brains are those of `conversation.benchmark`; DEV and SECOND wordings are for tuning, NIGHTS
for `--final`.

    python3 -m neurogenesis.conversation.nights_benchmark --final --out results/nights_final.json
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

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.benchmark import WORDINGS, evaluate, raised_brain
from neurogenesis.conversation.conversation import PLAN, REPLIES, Conversation, Listener, revisit_relations
from neurogenesis.conversation.lessons import LESSONS, LITTLE, PHRASE, REFERENCES, Lesson, build_lessons
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS

PARTS = 3                      # days on which each kind of sentence comes up, each time in other forms
DAYS = PARTS * len(LESSONS)
PER_DAY = PER_NIGHT = 200
CONDITIONS = {
    "topic": ("awake", "again", "sleep", "own answer", "shuffled"),
    "mixed": ("awake", "again", "sleep", "shuffled"),
    "later": ("no days", "awake", "again", "sleep"),
}


def plan_days(seed: int, how: str) -> List[List[Lesson]]:
    """The sentences of each day. Things are only pointed out in two of the six ways on any one day."""
    rng = np.random.default_rng(seed + 88_000)
    days: List[Dict[str, List[str]]] = []
    references = dict(REFERENCES)
    if how == "later":
        references = {k: (*held_out.DEV_REFERENCES[k], *held_out.SECOND_REFERENCES[k]) for k in REFERENCES}
        days = [{g: [*held_out.DEV[g], *held_out.SECOND[g]]} for g in LESSONS]
        days = [days[i] for i in rng.permutation(len(days))]
    elif how == "topic":
        for group, forms in LESSONS.items():
            forms = [forms[i] for i in rng.permutation(len(forms))]
            days += [{group: forms[i::PARTS]} for i in range(PARTS)]
        days = [days[i] for i in rng.permutation(len(days))]
    else:
        every = [(g, form) for g, forms in LESSONS.items() for form in forms]
        order = rng.permutation(len(every))
        for d in range(DAYS):
            day: Dict[str, List[str]] = {}
            for i in order[d::DAYS]:
                day.setdefault(every[i][0], []).append(every[i][1])
            days.append(day)
    out = []
    for d, wordings in enumerate(days):
        ways = [list(references)[i] for i in rng.permutation(len(references))[:2]]
        out.append(build_lessons(PER_DAY, 100 * seed + d, wordings, {k: references[k] for k in ways}))
    return out


def understood(listener: Listener, lessons: Sequence[Lesson]) -> float:
    """Share of sentences in which both what is wanted and the part of every word are right."""
    def alike(a: Sequence[str], b: Sequence[str]) -> bool:
        return all({x, y} <= {LITTLE, PHRASE} or x == y for x, y in zip(a, b))
    hits = [kind == x.kind and alike(parts, x.parts) for x in lessons for kind, parts, _ in [listener.understand(x.words)]]
    return float(np.mean(hits))


def on_its_own(listener: Listener, lesson: Lesson) -> Lesson:
    """The sentence, but with the kind and parts that the brain now believes it has."""
    kind, parts, _ = listener.understand(lesson.words)
    return replace(lesson, kind=kind, parts=tuple(old if {new, old} <= {LITTLE, PHRASE} else new for new, old in zip(parts, lesson.parts)))


def live(listener: Listener, days: Sequence[Sequence[Lesson]], condition: str, seed: int) -> float:
    """Go through the days. Returns how well each day's own sentences were understood the next morning."""
    rng = np.random.default_rng(seed + 99_000)
    if condition == "shuffled":
        every = [x for day in days for x in day]
        listener.spend_day([every[i] for i in rng.permutation(len(every))])
        return float("nan")
    mornings = []
    for day in days:
        listener.spend_day(day)
        if condition == "again":
            for i in rng.integers(len(day), size=PER_NIGHT):
                listener.practise(day[i], listener.DAY_LR)
        elif condition == "sleep":
            listener.sleep(PER_NIGHT)
        elif condition == "own answer":
            for i in rng.integers(len(listener.memories), size=PER_NIGHT):
                listener.practise(on_its_own(listener, listener.memories[i]), listener.DAY_LR)
        mornings.append(understood(listener, day[:20]))
    return float(np.mean(mornings)) if mornings else float("nan")


def run_job(job: Tuple[int, str, str, str, int, str]) -> Dict[str, Any]:
    seed, how, condition, unheard, n, folder = job
    model = raised_brain(seed, Path(folder))
    revisit_relations(model, seed)
    listener = Listener(model, seed)
    out: Dict[str, Any] = {"seed": seed, "how": how, "condition": condition}
    school = build_lessons(300, seed + 555)
    if how == "later":
        listener.learn(build_lessons(6000, seed))
        out["school lessons, before"] = understood(listener, school)
    days = plan_days(seed, how)
    out["that day's, next morning"] = live(listener, days if condition != "no days" else [], condition, seed)
    out["all days', at the end"] = understood(listener, [x for day in days for x in day[:20]])
    if how == "later":
        out["school lessons, at the end"] = understood(listener, school)
    wordings, references = WORDINGS[unheard]
    out["never heard"] = understood(listener, build_lessons(600, seed + 777, wordings, references))
    for name, sentence in REPLIES.items():
        model.learn_reply(sentence, PLAN[name])
    talk = Conversation(model, listener)

    def start() -> Callable[[str], str]:
        fresh = copy.deepcopy(talk)
        return lambda text: fresh.say(text).text

    out["conversation turns"] = evaluate(start, seed, unheard, n)["every turn"]
    if not all(s.net.verify_dales_law() for s in (listener.wants, listener.plays)):
        raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--how", nargs="+", choices=tuple(CONDITIONS), default=list(CONDITIONS))
    ap.add_argument("--conversations", type=int, default=30, help="per brain and condition")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    if not args.final and "later" in args.how:
        print("note: in `later`, the unheard wordings are only unheard with --final")
    jobs = [(s, how, c, "nights" if args.final else "dev", args.conversations, args.brains)
            for how in args.how for c in CONDITIONS[how] for s in seeds]
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        for row in pool.map(run_job, jobs):
            rows.append(row)
            if len(rows) % len(seeds) == 0:
                mine = rows[-len(seeds):]
                print(f"{row['how']:6s} {row['condition']:11s}", *(
                    f"| {k} {100 * np.mean([r[k] for r in mine]):.1f}±{100 * np.std([r[k] for r in mine]):.1f}"
                    for k, v in row.items() if isinstance(v, float) and v == v), flush=True)
    summary: Dict[str, Any] = {}
    for how in args.how:
        for c in CONDITIONS[how]:
            mine = [r for r in rows if (r["how"], r["condition"]) == (how, c)]
            summary.setdefault(how, {})[c] = {
                k: [round(float(f([r[k] for r in mine])), 4) for f in (np.mean, np.std)]
                for k, v in mine[0].items() if isinstance(v, float) and v == v}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
