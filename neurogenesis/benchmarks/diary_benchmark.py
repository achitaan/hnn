"""
Diary benchmark: does what was only ever done at home help to answer a question in talk?

A brain plays about the house (`HomeWorld.large`), where it finds a stove and a freezer. All that it does
goes into its diary. Then it is asked "how do i make it hot ?" or cold, about things that the
diary says nothing about, in wordings that no lesson uses. It is right if carrying out the
answer in the real home gives the thing that temperature.

  never      no play of any kind
  elsewhere  play at home, never at the workbench
  directly   play at the workbench ("heat it"), never at home
  unrelated  as much play in a home whose stove and freezer do nothing
  wrongly    as much play in a home where they leave things at a random temperature
  swapped    as much play in a home where the stove cools and the freezer heats
  wiped      `elsewhere`, but the diary and what was learned from it are taken away before the question

What is hand-written: the form of the diary, the way facts are dropped from a `Doing`, and the set phrase of
the answer. That "use" in one room heats, in which room, and that this makes things "hot", is learned.

With `--home living` it plays in a `LivingHome` instead, which has a sink too, and where things melt, dry,
freeze hard and clatter when dropped. Then it is asked for every quality that one or two such events can bring
about, and `carry_out_there` lets the real events happen.

`--part back` is the other way round. After play at the workbench, or none, it has only a short time in the
living home, and is asked the same; now only things that can be done there count.

`--part on` looks at forgetting. A brain that has had its play lives on for 60 days of errands, once as before,
when it stopped learning, and once learning from each of them, every night going over the day.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.benchmarks.diary_benchmark --brains-dir /tmp/brains
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np

from neurogenesis.benchmarks.acting_benchmark import brain_policy, get_brain, try_goals
from neurogenesis.brain.acting import Actor
from neurogenesis.brain.consequences import Consequences
from neurogenesis.brain.tinkering import Tinkerer
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.mind.mind import Mind, learn_skill, learn_what_is_called_for
from neurogenesis.shared.experience import Diary, Episode
from neurogenesis.shared.scoring import carried_over, paired
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning import REPLAYS, SETTLE, play_with_things, things_played_with
from neurogenesis.transformer.reasoning_benchmark import QUALITIES, ask as ask_events, build_questions, has, real_state
from neurogenesis.world.events import EVENTS, State, happen, happen_in_turn
from neurogenesis.world.home_world import ACTIONS, COLD, HOT, LOOSE_THINGS, Event, HomeWorld, is_harmful, split_goals
from neurogenesis.world.sensory_world import CORE_CONCEPTS
from neurogenesis.world.living_home import DOES, FREEZER, SINK, STOVE, LivingHome

PLAY = 3000          # acts at home
N_ASKED = 12         # at most so many things to ask about, which no lesson is about
WARMTHS = ("hot", "cold")
CONDITIONS = ("never", "elsewhere", "directly", "unrelated", "wrongly", "swapped", "wiped")

# Neither set is in the lessons. FINAL was written before anything was measured, and is only for reporting.
DEV = ("how do i make it {q} ?", "how would you get it {q} ?", "is there a way to make it {q} ?")
FINAL = (
    "what is a good way to make it {q} ?", "how am i supposed to get it {q} ?", "how can somebody make it {q} ?",
    "do you happen to know how to make it {q} ?",
)


# -- Homes that teach something else ------------------------------------------------

class UselessHome(HomeWorld):
    """The stove and the freezer do nothing."""

    def act(self, action: str, thing: Optional[int] = None) -> Event:
        was = list(self.temperature)
        event = super().act(action, thing)
        if self.temperature != was:
            self.temperature = [self._instead(old, new) for old, new in zip(was, self.temperature)]
        return event

    def _instead(self, old: float, new: float) -> float:
        return old


class FickleHome(UselessHome):
    """They leave things at any temperature."""

    def _instead(self, old: float, new: float) -> float:
        return old if old == new else float(self.rng.uniform(0, 1))


class SwappedHome(UselessHome):
    """The stove cools and the freezer heats."""

    def _instead(self, old: float, new: float) -> float:
        return old if old == new else 1.0 - new


class OddLivingHome(LivingHome):
    """What the furniture there does, `what` says: "nothing", "anything" or "swapped"."""

    what = "nothing"

    def _use(self, thing: Optional[int], using: Optional[int], view: Any) -> Any:
        kind = self.things[using].kind if using in self.things else None
        if kind not in DOES or thing != self.held or using not in view:
            return super()._use(thing, using, view)
        event = {"nothing": None, "anything": str(self.rng.choice(EVENTS)), "swapped": DOES[NEXT[kind]]}[self.what]
        if event is not None:
            self.things[thing].state = happen(self.things[thing].state, event)
        return self._sensed()


NEXT = {STOVE: FREEZER, FREEZER: SINK, SINK: STOVE}
ODD = {"unrelated": "nothing", "wrongly": "anything", "swapped": "swapped"}


class DiaryWithout(Diary):
    """Keeps nothing about certain things. Which thing it really is only the examiner knows."""

    def __init__(self, world: Any, things: Sequence[str]):
        super().__init__()
        self.world, self.things = world, set(things)

    def add(self, episode: Episode) -> None:
        held = self.world.held
        kind = None if held is None else self.world.things[held]
        if getattr(kind, "kind", kind) not in self.things:
            super().add(episode)


# -- One brain ------------------------------------------------------------------------

def asked_about(seed: int) -> List[str]:
    """Things nothing was seen happening to at the workbench, and which the diary leaves out."""
    others = [c for c in LOOSE_THINGS if c not in things_played_with(seed) and not is_harmful(c)]
    return [others[int(i)] for i in np.random.default_rng(seed + 220_000).permutation(len(others))[:N_ASKED]]


def live(mind: Mind, home: Type[HomeWorld], seed: int, play: int, without: Sequence[str] = ()) -> None:
    world = home.large(seed).copy(seed + 7)
    mind.actor = Actor(mind.model, world, seed)
    mind.diary = DiaryWithout(world, without)
    mind.actor.play(play)
    mind.actor.learning = False
    mind.learn_from_diary()


def live_there(mind: Mind, which: str, seed: int, play: int, without: Sequence[str]) -> None:
    """The same in a `LivingHome`."""
    home: LivingHome = LivingHome(seed)
    if which in ODD:
        home = OddLivingHome(seed)
        home.what = ODD[which]
    mind.diary = DiaryWithout(home, without)
    Tinkerer(home, mind.diary, seed).play(play)
    mind.learn_from_diary()


def carry_out_there(said: str, concept: str, home: LivingHome) -> Optional[State]:
    """What the thing is really like after doing as it was told; None if nothing can be done with that."""
    state = real_state(concept)
    for step in said.rstrip(" .").split(" , then "):
        there = re.fullmatch(r"take it to room (\d+) and use it with thing (\d+) there", step)
        plain = re.fullmatch(r"(?:take it to room \d+ and )?(\w+) it(?: there)?", step)
        if there:
            kind, place = home.furniture[int(there[2])] if int(there[2]) < len(home.furniture) else (None, None)
            if place == int(there[1]) and kind in DOES:
                state = happen(state, DOES[kind])
        elif plain and plain[1] in EVENTS:
            state = happen(state, plain[1])
        else:
            return None
    return state


def goals_there(seed: int) -> List[Tuple[str, str, int]]:
    """Things, qualities that they do not have, and how many events it takes to give them those."""
    out = []
    for concept, q in itertools.product(asked_about(seed), QUALITIES):
        state = real_state(concept)
        if has(state, q) is False:
            for n in (1, 2):
                if any(has(happen_in_turn(state, p), q) for p in itertools.product(EVENTS, repeat=n)):
                    out.append((concept, q, n))
                    break
    return out


def ask_how_there(mind: Mind, seed: int, wordings: Sequence[str], log: List[Any]) -> Dict[str, float]:
    home, marks = LivingHome(seed), {}
    for i, (concept, q, n) in enumerate(goals_there(seed)):
        mind.start_over()
        mind.say(f"i see a {concept} .")
        reply = mind.say(wordings[i % len(wordings)].format(q=q))
        now = carry_out_there(reply.text, concept, home)
        right = now is not None and has(now, q) is True
        warmth = q in WARMTHS
        for name in ("both", f"{n} events", "warmth" if warmth else "other qualities"):
            marks.setdefault(name, []).append(right)
        log.append((concept, q, reply.text, right))
    return {name: float(np.mean(m)) for name, m in sorted(marks.items())}


def carry_out(said: str, concept: str, home: HomeWorld) -> Optional[float]:
    """The temperature that the thing really has after doing as it was told; None if nothing can be done with that."""
    state = real_state(concept)
    steps = said.rstrip(" .").split(" , then ")
    for step in steps:
        there = re.fullmatch(r"take it to room (\d+) and (\w+) it there", step)
        plain = re.fullmatch(r"(\w+) it", step)
        if there and there[2] in ACTIONS:
            world = home.copy(0)
            world.SLIP = 0.0
            world.things[0], world.place, world.held = concept, int(there[1]), 0
            world.temperature[0] = float(state["touch"][0])
            world.act(there[2], 0)
            state["touch"][0] = world.temperature[0]
        elif plain and plain[1] in EVENTS:
            state = happen(state, plain[1])
        else:
            return None
    return float(state["touch"][0])


def ask_how(mind: Mind, seed: int, wordings: Sequence[str], log: List[Any]) -> Dict[str, float]:
    home, marks = HomeWorld.large(seed), {q: [] for q in WARMTHS}
    for concept, q, words in itertools.product(asked_about(seed), WARMTHS, wordings):
        if has(real_state(concept), q) is not False:
            continue
        mind.start_over()
        mind.say(f"i see a {concept} .")
        reply = mind.say(words.format(q=q))
        if reply.simultaneous_count:
            raise AssertionError("simultaneous spikes")
        now = carry_out(reply.text, concept, home)
        marks[q].append(now is not None and (now >= HOT if q == "hot" else now <= COLD))
        log.append((concept, q, reply.text, marks[q][-1]))
    return {**{q: float(np.mean(m)) if m else float("nan") for q, m in marks.items()}, "both": float(np.mean(sum(marks.values(), [])))}


BACK = ("never", "elsewhere", "directly", "wrongly", "wiped")
SHORT = 600          # acts at home after the workbench


def way_back(seed: int, folder: Optional[Path], final: bool, play: int) -> Dict[str, Any]:
    """`elsewhere` is the workbench now, `directly` the full play at home, `wiped` has the workbench but no use of it."""
    model = get_brain(seed, folder)
    model.consequences = None
    start = Mind(model, learn_to_converse(model, seed).listener)
    learn_what_is_called_for(start, seed, knows_ways=True)
    out: Dict[str, Any] = {"seed": seed, "log": {}}
    for which in BACK:
        mind = copy.deepcopy(start)
        if which in ("elsewhere", "wrongly", "wiped"):
            lived = play_with_things(mind.model, seed)
            if which == "wrongly":              # what became of one thing is put down to what was done to another
                known, rng = Consequences(seed, backend=model.backend), np.random.default_rng(seed + 221_000)
                mind.model.consequences = known
                ends = rng.permutation(len(lived))
                for again in range(REPLAYS + 1):
                    for i in range(len(lived)):
                        known.watch(lived[i][0], lived[i][1], lived[int(ends[i])][2], calm=SETTLE**again)
            if which == "wiped":
                mind.model.consequences.REMINDS = np.inf
        live_there(mind, "elsewhere", seed, play if which == "directly" else SHORT, asked_about(seed))
        known = mind.model.consequences
        known.events = {n: i for n, i in known.events.items() if n in known.doings}     # there is no workbench at home
        out[which] = ask_how_there(mind, seed, FINAL if final else DEV, out["log"].setdefault(which, []))
    return out


def live_on(seed: int, folder: Optional[Path], final: bool, play: int, days: int = 60) -> Dict[str, Any]:
    """Skills before and after 60 days of errands, with and without learning from them."""
    model = get_brain(seed, folder)
    model.consequences = None
    mind = Mind(model, learn_to_converse(model, seed).listener)
    learn_skill(mind, "events", seed)
    mind.actor = Actor(model, HomeWorld.large(seed).copy(seed + 7), seed)
    mind.actor.diary = mind.diary
    mind.actor.play(play)
    mind.learn_from_diary()
    learn_what_is_called_for(mind, seed)
    practised, unpractised = split_goals(seed)
    questions = build_questions([c for c in CORE_CONCEPTS if c not in things_played_with(seed)], seed, per_kind=80)

    def examine(mind: Mind) -> Dict[str, float]:
        actor, world = mind.actor, mind.actor.world
        was, actor.learning = actor.learning, False
        kept = mind.diary
        mind.diary = Diary()                            # a test is not part of its life
        goals = try_goals(brain_policy(actor, 80), HomeWorld.large(seed), unpractised, seed + 300_000, 2)
        out = {"goals at home": goals["reached"], "steps to them": goals["steps_when_reached"]}
        out.update({f"workbench: {k}": v for k, v in ask_events(mind.model, questions).items()})
        out["how, from home"] = ask_how(mind, seed, FINAL if final else DEV, [])["both"]
        mind.diary, mind._learned_from = kept, len(kept)
        actor.learning = was
        actor.move_to(world)
        return out

    out: Dict[str, Any] = {"seed": seed, "before": examine(mind)}
    for which in ("not learning", "learning"):
        later = copy.deepcopy(mind)
        later.diary, later._learned_from = later.diary, len(later.diary)
        later.actor.learning = which == "learning"
        rng = np.random.default_rng(seed + 222_000)
        for day in range(days):
            goal = practised[rng.integers(len(practised))]
            world = HomeWorld.large(seed).copy(seed * 1000 + 600_000 + day)
            world.new_day(goal)
            later.actor.move_to(world)
            later.actor.pursue(goal, 80)
            if which == "learning":
                later.learn_from_diary()
        out[which] = examine(later)
    return out


def run_seed(seed: int, folder: Optional[Path], final: bool, play: int, living: bool) -> Dict[str, Any]:
    model = get_brain(seed, folder)
    model.consequences = None
    start = Mind(model, learn_to_converse(model, seed).listener)
    # Whatever it knows or does not know, it understands the question: that it asks for a way to change something
    learn_what_is_called_for(start, seed, knows_ways=True)
    homes = {"elsewhere": HomeWorld, "unrelated": UselessHome, "wrongly": FickleHome, "swapped": SwappedHome}
    out: Dict[str, Any] = {"seed": seed, "log": {}}
    elsewhere = None
    for which in CONDITIONS:
        if which == "wiped":
            if elsewhere is None:
                raise ValueError("the wiped control needs the earlier elsewhere trial")
            mind = elsewhere
            mind.forget_shared()
        else:
            mind = copy.deepcopy(start)
        if which == "directly":
            mind._write_down(play_with_things(mind.model, seed))
            learn_what_is_called_for(mind, seed)
        elif which in homes:
            if living:
                live_there(mind, which, seed, play, asked_about(seed))
            else:
                live(mind, homes[which], seed, play, asked_about(seed))
        out[which] = (ask_how_there if living else ask_how)(mind, seed, FINAL if final else DEV, out["log"].setdefault(which, []))
        if which in homes:
            known = mind.model.consequences
            out[which]["found"] = [[n, sorted(map(list, d.needs), key=str), d.reliable] for n, d in known.doings.items()]
            if not known.net.verify_dales_law():
                raise AssertionError("Dale's law is broken")
        if which == "elsewhere":
            elsewhere = mind
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--play", type=int, default=PLAY)
    ap.add_argument("--part", choices=("there", "back", "on"), default="there")
    ap.add_argument("--home", choices=("large", "living"), default="large")
    ap.add_argument("--brains-dir", type=Path)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    run = {"there": partial(run_seed, living=args.home == "living"), "back": way_back, "on": live_on}[args.part]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(run, folder=args.brains_dir, final=args.final, play=args.play), seeds))
    for which in (k for k in rows[0] if k not in ("seed", "log")):
        scores = {q: [r[which].get(q, np.nan) for r in rows] for q in rows[0][which] if q != "found"}
        print(f"{which:12s}" + "  ".join(f"{q} {np.nanmean(v) if q.startswith('steps') else 100 * np.nanmean(v):.1f}" for q, v in scores.items())
              + "   per brain " + " ".join(f"{100 * v:.0f}" for v in scores.get("both", scores.get("goals at home"))))
    if args.part == "on":
        verdict: Dict[str, Any] = {
            f"{which}: {q}": paired([r[which][q] for r in rows], [r["before"][q] for r in rows])
            for which in ("not learning", "learning") for q in rows[0]["before"]}
    else:
        verdict = carried_over(*([r[w]["both"] for r in rows] for w in BACK))
    for name, value in verdict.items():
        print(f"{name}: {value}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "verdict": verdict, "per_seed": rows}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
