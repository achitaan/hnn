"""
Does the brain choose the help that is worth it? Tasks in the living home, with effort counted.

`before` is the brain of `help_benchmark` (`Housekeeper`): choosing is learned only for two things compared on a
workbench, and written by hand for all else. `chooses` is `ChoosingHousekeeper`: one learned circuit for all help,
after `PRACTICE` errands with everything at hand, which no test repeats. Both do the same tasks.

  all, none, no_*, broken_tools, wrong_person       as in `help_benchmark`
  always_tool, always_person, always_all            takes that help whenever it fits, however sure it is
  unpractised        has never practised, and learns from nothing during the test either
  misled             practised as long, but was told at random whether errands had gone well
  new_tools (errands of the kind "measure" only)
    known            it learned on a workbench what the tools tell, as in all of the above
    unknown          it knows nothing about any tool of the home
    played           the same, but it has then played with them for some days in the home
    played_broken    the same, with dials that showed anything at all while it played

  worth = tasks done - PRICE * acts            PRICE is `brain.choosing.PRICE`

With --talk, the same circuit decides in conversation (`ToolTalk`), against the two circuits that were
learned there for comparing and describing: after practice in talk alone, and after errands in the home as well.

    python3 -m neurogenesis.benchmarks.choosing_benchmark --dir /tmp/brains
    python3 -m neurogenesis.benchmarks.choosing_benchmark --dir /tmp/brains --final --out results/choosing_final.json
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.benchmarks.carry_over_benchmark import raise_mind
from neurogenesis.benchmarks.choosing_player import PRACTICE, ChoosingHousekeeper, choosing_housekeeper
from neurogenesis.benchmarks.help_benchmark import CONDITIONS, TASKS, _plain, housekeeper, play
from neurogenesis.brain.choosing import PRICE, Chooser
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.shared.scoring import paired
from neurogenesis.training.tool_practice import EFFORT, NOISES, bench_with, two_takes
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.tool_talk import ToolTalk
from neurogenesis.transformer.tool_talk_benchmark import ACTS, SENSES, practise_talking, talk_about
from neurogenesis.world.living_home import HOME_TOOLS, KINDS
from neurogenesis.world.sensory_world import EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, WORDS, Workbench

HELP = [c for c in CONDITIONS if c != "always_tool"]
ALWAYS: Dict[str, Tuple[str, ...]] = {"always_tool": ("tool",), "always_person": ("person",), "always_all": ("tool", "person", "notebook")}
UNTAUGHT = ("unpractised", "misled")
NEW_TOOLS = ("known", "unknown", "played", "played_broken")
TALKS = ("two circuits", "practised in talk", "and then at home")
TALK_SCENES = 600


def _practised(seed: int, folder: Path, misled: bool = False, start: Optional[Path] = None) -> Path:
    """What it has learned about choosing after practice, kept in a file."""
    path = folder / "choosing" / f"{seed}{'-misled' if misled else ''}{'-talk' if start else ''}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        player = choosing_housekeeper(seed, folder, 0)
        if start is not None:
            player.chooser = Chooser.load(start)
        player.practise(misled=misled)
        player.chooser.save(path)
    return path


def _chooses(seed: int, folder: Path, condition: str) -> ChoosingHousekeeper:
    player = choosing_housekeeper(seed, folder, 0)
    if condition == "unpractised":
        player.chooser.learns = False
    else:
        player.chooser = Chooser.load(_practised(seed, folder, condition == "misled"))
    player.chooser.always = ALWAYS.get(condition, ())
    return player


def _forget_tools(player: ChoosingHousekeeper, condition: str) -> List[str]:
    """Returns the tools that it then found out about by itself."""
    if condition == "known":
        return []
    for tool in HOME_TOOLS:
        player.mind.tools.tools.tools.pop(tool, None)
    if condition == "unknown":
        return []
    home = player.home
    player.home = home.with_help(broken=HOME_TOOLS) if condition == "played_broken" else home
    found = player.play_with_new_tools()
    player.home = home
    return found


def run_job(job: Tuple[int, str, str], folder: Path, tasks: int) -> Dict[str, Any]:
    seed, who, condition = job
    if who == "talk":
        return {"seed": seed, "who": who, "condition": condition, **talk(seed, folder, condition)}
    player = housekeeper(seed, folder) if who == "before" else _chooses(seed, folder, condition)
    row: Dict[str, Any] = {"seed": seed, "who": who, "condition": condition}
    if who == "new_tools":
        row["found"] = _forget_tools(player, condition)
    player.home = player.home.with_help(**CONDITIONS.get(condition, {}))
    if who == "before":
        player.insists = condition == "always_tool"
    row["kinds"] = play(player, tasks, np.random.default_rng(seed + 230_000), ("measure",) if who == "new_tools" else KINDS)
    if who != "before":
        if player.chooser.ties:
            raise AssertionError("simultaneous spikes")
        if not player.chooser.values.net.verify_dales_law():
            raise AssertionError("Dale's law is broken")
        took: Dict[str, int] = {}
        for topic, means in player.log:
            took[f"{topic}: {means}"] = took.get(f"{topic}: {means}", 0) + 1
        row["took"], row["trust"] = took, dict(player.chooser.trust)
    return row


# -- In conversation -------------------------------------------------------------------


def practise_in_talk(talker: ToolTalk, seed: int, scenes: int = TALK_SCENES) -> None:
    """Describing things, and comparing them, and hearing each time whether it was right."""
    bench, rng = Workbench(seed), np.random.default_rng(seed + 260_000)
    practise_talking(talker, bench, EmbodiedWorld(seed=seed), seed, scenes)
    for i in range(scenes):
        word = str(rng.choice(list(WORDS)))
        pair, noise = bench.pair(rng, word), float(rng.choice(NOISES))
        talker.chooser.curiosity = max(0.05, 0.5 * (1 - i / scenes))
        turn = talker.compare_two(f"which one is {word} ?", *(two_takes(bench, t, rng, noise) for t in pair), bench_with(bench, TOOLS, pair, rng))
        talker.learn(turn, float(turn.slot == bench.right_answer(word, *pair)))
    talker.chooser.curiosity = 0.0


def _talked(seed: int, folder: Path) -> Path:
    path = folder / "choosing" / f"{seed}-only-talk.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        mind = get_mind(seed, JOINED, folder)
        talker = ToolTalk(mind.model, mind.tools.tools, seed, Chooser(seed))
        practise_in_talk(talker, seed)
        talker.chooser.save(path)
    return path


def talk(seed: int, folder: Path, condition: str, scenes: int = 24, questions: int = 300) -> Dict[str, Any]:
    mind, bench, world = get_mind(seed, JOINED, folder), Workbench(seed), EmbodiedWorld(seed=seed)
    talker = mind.tools
    if condition != TALKS[0]:
        path = _talked(seed, folder)
        if condition == TALKS[2]:
            path = _practised(seed, folder, start=path)
        talker = ToolTalk(mind.model, mind.tools.tools, seed, Chooser.load(path))
    cells = [talk_about(talker, bench, world, seed, c, act, odd, scenes, set(TOOLS)) for c in SENSES for act in ACTS for odd in ("touch", "sound", None)]
    rows = []
    for i in range(questions):
        rng = np.random.default_rng((seed, 92_000, i))
        word, noise = list(WORDS)[i % len(WORDS)], float(NOISES[i % len(NOISES)])
        pair = bench.pair(rng, word)
        takes, reach, question = [two_takes(bench, t, rng, noise) for t in pair], bench_with(bench, TOOLS, pair, rng), f"which one is {word} ?"
        if talker.chooser is None:
            choice = talker.tools.answer(question, *takes, reach)
            answer, fetched = choice.answer, int(choice.tool is not None)
        else:
            turn = talker.compare_two(question, *takes, reach)
            answer, fetched = turn.slot, sum(d.option.means == "tool" for d in turn.decisions)
        right = answer == bench.right_answer(word, *pair)
        rows.append((right, fetched, right - EFFORT * fetched))
    names = ("right", "used_tool", "score")
    return {"describing": {m: float(np.mean([c[m] for c in cells])) for m in names}, "comparing": dict(zip(names, np.mean(rows, axis=0).tolist()))}


# -- Adding it up ------------------------------------------------------------------------


def judge(rows: Sequence[Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    by = {(r["who"], r["condition"], r["seed"]): r for r in rows}
    conditions = lambda who: list(dict.fromkeys(r["condition"] for r in rows if r["who"] == who))

    def scores(who: str, condition: str, what: str, kind: Optional[str] = None) -> List[float]:
        out = []
        for s in seeds:
            kinds = [v for k, v in by[who, condition, s]["kinds"].items() if kind in (None, k)]
            done, acts = (float(np.mean([v[w] for v in kinds])) for w in ("done", "acts"))
            out.append({"done": done, "acts": acts, "worth": done - PRICE * acts}[what])
        return out

    out: Dict[str, Any] = {"price": PRICE}
    for who in ("before", "chooses"):
        out[who] = {c: {**{k: float(np.mean(scores(who, c, "done", k))) for k in KINDS},
                        **{w: float(np.mean(scores(who, c, w))) for w in ("done", "acts", "worth")}} for c in conditions(who)}
    out["new_tools"] = {c: {w: float(np.mean(scores("new_tools", c, w))) for w in ("done", "acts", "worth")} for c in conditions("new_tools")}
    if conditions("talk"):
        out["talk"] = {c: {part: {m: float(np.mean([by["talk", c, s][part][m] for s in seeds])) for m in ("right", "used_tool", "score")}
                           for part in ("describing", "comparing")} for c in conditions("talk")}
    if len(seeds) < 2:
        return out
    against = lambda a, b, what="done", kind=None: paired(scores(*a, what, kind), scores(*b, what, kind))
    now = ("chooses", "all")
    out["help_score"] = {who: against((who, "all"), (who, "none")) for who in ("before", "chooses")}
    out["chooses_minus_before"] = {what: {c: against(("chooses", c), ("before", c), what) for c in HELP} for what in ("done", "worth")}
    out["by_kind_minus_before"] = {k: against(now, ("before", "all"), "done", k) for k in KINDS}
    out["worth_against"] = {c: against(now, ("chooses", c), "worth") for c in (*ALWAYS, *UNTAUGHT)}
    out["falls_back"] = {"broken tools": against(("chooses", "broken_tools"), ("chooses", "no_tools")),
                         "broken tools, measure": against(("chooses", "broken_tools"), ("chooses", "no_tools"), "done", "measure"),
                         "wrong person": against(("chooses", "wrong_person"), ("chooses", "no_person"))}
    out["new_tools_gain"] = {f"{a} - {b}": against(("new_tools", a), ("new_tools", b)) for a, b in (("played", "unknown"), ("played", "played_broken"), ("played", "known"))}
    if conditions("talk"):
        out["talk_against_two_circuits"] = {c: {part: paired(*([by["talk", x, s][part]["score"] for s in seeds] for x in (c, TALKS[0])))
                                                for part in ("describing", "comparing")} for c in TALKS[1:]}
    return out


def _show(found: Dict[str, Any]) -> None:
    pc = lambda d: f"{100 * d.mean:+.1f} ({100 * d.low:+.1f} to {100 * d.high:+.1f})"
    print(f"{'%, and acts':26s}" + "".join(f"{k:>12s}" for k in (*KINDS, "done", "acts", "worth")))
    for who in ("before", "chooses"):
        for c, row in found[who].items():
            print(f"{who + ' ' + c:26s}" + "".join(f"{row[k] * (1 if k == 'acts' else 100):12.1f}" for k in (*KINDS, "done", "acts", "worth")))
    for c, row in found["new_tools"].items():
        print(f"new tools {c:16s} done {100 * row['done']:.1f}  acts {row['acts']:.1f}  worth {100 * row['worth']:.1f}")
    for c, parts in found.get("talk", {}).items():
        print(f"talk, {c:18s} " + "   ".join(f"{p}: right {100 * v['right']:.1f}, tools {100 * v['used_tool']:.0f}, score {100 * v['score']:.1f}" for p, v in parts.items()))
    for name, group in found.items():
        if name not in ("before", "chooses", "new_tools", "talk", "price"):
            print(name.replace("_", " ") + ":")
            for k, d in group.items():
                print(f"  {k}: " + (", ".join(f"{x} {pc(y)}" for x, y in d.items()) if isinstance(d, dict) else pc(d)))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--tasks", type=int, default=TASKS, help="of each kind")
    ap.add_argument("--talk", action="store_true", help="also in conversation")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    jobs = [(s, "before", c) for c in (*HELP, "always_tool") for s in seeds]
    jobs += [(s, "chooses", c) for c in (*HELP, *ALWAYS, *UNTAUGHT) for s in seeds]
    jobs += [(s, "new_tools", c) for c in NEW_TOOLS for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_mind, folder=args.dir), seeds))
        ready = [pool.submit(_practised, s, args.dir, misled) for misled in (False, True) for s in seeds]
        if args.talk:
            jobs += [(s, "talk", c) for c in TALKS for s in seeds]
            ready += [pool.submit(_practised_after_talk, s, args.dir) for s in seeds]
        for r in ready:
            r.result()
        rows = list(pool.map(partial(run_job, folder=args.dir, tasks=args.tasks), jobs))
    found = judge(rows, seeds)
    _show(found)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "tasks_per_kind": args.tasks, "practice": PRACTICE,
                                        "summary": _plain(found), "per_seed": rows}, indent=1) + "\n")
    return 0


def _practised_after_talk(seed: int, folder: Path) -> Path:
    return _practised(seed, folder, start=_talked(seed, folder))


if __name__ == "__main__":
    raise SystemExit(main())
