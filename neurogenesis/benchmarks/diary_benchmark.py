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
about, and `carry_out` lets the real events happen.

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

from neurogenesis.benchmarks.acting_benchmark import get_brain
from neurogenesis.brain.acting import Actor
from neurogenesis.brain.tinkering import Tinkerer
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.mind.mind import Mind, learn_what_is_called_for
from neurogenesis.shared.experience import Diary, Episode
from neurogenesis.shared.scoring import carried_over
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning import play_with_things, things_played_with
from neurogenesis.transformer.reasoning_benchmark import QUALITIES, has, real_state
from neurogenesis.world.events import EVENTS, State, happen, happen_in_turn
from neurogenesis.world.home_world import ACTIONS, COLD, HOT, LOOSE_THINGS, Event, HomeWorld, is_harmful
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


def run_seed(seed: int, folder: Optional[Path], final: bool, play: int, living: bool) -> Dict[str, Any]:
    model = get_brain(seed, folder)
    model.consequences = None
    start = Mind(model, learn_to_converse(model, seed).listener)
    # Whatever it knows or does not know, it understands the question: that it asks for a way to change something
    learn_what_is_called_for(start, seed, knows_ways=True)
    homes = {"elsewhere": HomeWorld, "unrelated": UselessHome, "wrongly": FickleHome, "swapped": SwappedHome}
    out: Dict[str, Any] = {"seed": seed, "log": {}}
    for which in CONDITIONS:
        if which == "wiped":
            mind.forget_shared()                 # `elsewhere` again, see below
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
            kept = mind
        if which == "swapped":
            mind = kept
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--play", type=int, default=PLAY)
    ap.add_argument("--home", choices=("large", "living"), default="large")
    ap.add_argument("--brains-dir", type=Path)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(partial(run_seed, folder=args.brains_dir, final=args.final, play=args.play, living=args.home == "living"), seeds))
    for which in CONDITIONS:
        print(f"{which:12s}" + "  ".join(f"{q} {100 * np.nanmean([r[which][q] for r in rows]):5.1f}" for q in rows[0][which] if q != "found")
              + "   per brain " + " ".join(f"{100 * r[which]['both']:.0f}" for r in rows))
    verdict = carried_over(*([r[w]["both"] for r in rows] for w in ("never", "elsewhere", "directly", "wrongly", "wiped")))
    print(verdict)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "verdict": verdict, "per_seed": rows}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
