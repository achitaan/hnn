"""
Joined benchmark: what does each skill lose when one brain learns all of them?

One brain per seed grows up (`gpt-train --everything`). From there it learns to converse, and then

  alone    only the one skill that is tested
  joined   every skill, one after another: wishes, events, tools, acting (see `mind.learn_everything`)

  later    the joined brain after it has met 20 invented things, heard 8 new words for qualities, and
           written all of it in a notebook

and all take the same test, the one the skill was built with. The skills it grew up with are tested
before (`alone`) and after learning everything else (`joined`).

Then the joined brain is talked to. Nobody says which skill a sentence needs (`Mind.say`), and no
lesson uses these wordings. "one_talk" gives how often the right skill was used and how often the
answer was right; "mixed" are questions that need two skills at once. The "language" tests (word
forms, who did what to whom, ...) are taken in the same way: `alone` the brain can only talk,
`joined` it has to find out that no other skill is meant.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS with the SECOND wordings, report on FINAL_SEEDS with FINAL.

    python3 -m neurogenesis.mind.benchmark --dir /tmp/brains            # raised brains and minds are kept there
    python3 -m neurogenesis.mind.benchmark --dir /tmp/brains --final --out results/joined_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.benchmarks.acting_benchmark import get_brain
from neurogenesis.benchmarks.wishes_benchmark import same, wishes_in_words
from neurogenesis.brain.notebook import Notebook
from neurogenesis.conversation import held_out_goals
from neurogenesis.conversation.benchmark import OPPOSITE, evaluate, joined_brain
from neurogenesis.conversation.conversation import Conversation
from neurogenesis.conversation.joined_benchmark import who_did_what
from neurogenesis.mind import held_out_wordings
from neurogenesis.mind.lessons import COMPARE, HAPPEN, HOW, MAKE, TALK, WHY, WISH
from neurogenesis.mind.mind import Mind, learn_shared_meanings, learn_skill, learn_what_is_called_for
from neurogenesis.training.tool_practice import bench_with
from neurogenesis.transformer.asking_benchmark import answer_about, ask as ask_twice
from neurogenesis.transformer.fair_benchmark import (
    DEV_SEEDS, FINAL_SEEDS, _actions_for, ask, build_fair_questions, choose_objects,
)
from neurogenesis.transformer.episodes import format_grounded_response
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS as SENSED, evaluate_noisy_senses, sense_object
from neurogenesis.transformer.notebook_benchmark import InventedWorld, describe
from neurogenesis.transformer.reasoning import things_played_with
from neurogenesis.transformer.reasoning_benchmark import QUALITIES as FEELINGS, ask as ask_events, build_questions, has, real_state
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.tool_benchmark import quiz
from neurogenesis.transformer.tool_talk_benchmark import a_scene, talk_about
from neurogenesis.transformer.trying_benchmark import RealThing, attempt, two_step_goals
from neurogenesis.transformer.whole_brain_benchmark import in_busy_rooms
from neurogenesis.word_forms import talk_benchmark as word_forms
from neurogenesis.world.events import EVENTS, happen_in_turn
from neurogenesis.world.home_world import HomeWorld, split_wishes
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld
from neurogenesis.world.workbench import NEW_WORDS, TOOLS, WORDS, Workbench

ALONE: Dict[str, Tuple[str, ...]] = {
    "talk": (), "wishes": ("wishes", "acting"), "events": ("events",), "tools": ("tools",),
}
JOINED, LATER = "all", "later"
CONDITIONS = ("alone", "joined", "later")
NEW_THINGS, NEW_QUALITIES = 20, 8
BUDGET = 80
Section = Dict[str, float]


# -- Raising -----------------------------------------------------------------------

def workshop(seed: int) -> Callable[[str], Optional[RealThing]]:
    return lambda word: RealThing(word, seed) if word in CONCEPT_SPECS else None


def get_mind(seed: int, which: str, folder: Path) -> Mind:
    mind = Mind.load(folder / "minds" / f"{seed}-{which}.npz", home=HomeWorld.large(seed).copy(seed + 7), workshop=workshop(seed))
    if which == LATER:
        mind.model.notebook = copy.deepcopy(Notebook(_notebook(seed, folder)))
        mind.model.notebook.path = None       # tests write nothing down for the next one
    return mind


def _notebook(seed: int, folder: Path) -> Path:
    return folder / "minds" / f"{seed}-{LATER}.notebook.json"


def _made_up(rng: np.random.Generator) -> str:
    return "".join(str(rng.choice(list("kmprtvz"))) + str(rng.choice(list("aeiou"))) for _ in range(3)) + "x"


def live_on(mind: Mind, seed: int) -> None:
    """Meet many new things, one after another, and hear new words for qualities it knows."""
    world, rng = InventedWorld(NEW_THINGS, seed), np.random.default_rng(seed + 212_000)
    for name in world.all_concepts:
        mind.meet([_shown(world, name, rng)])
        if mind.unknown:
            spec = world.specs[name]
            mind.say(" ".join([f"it is a {name} .", *(
                format_grounded_response(name, a, describe(spec, a)) for a in ("touch_feel", "listen_hear"))]))
    for quality in rng.choice(("hot", "cold", "wet", "dry", "hard", "soft", "loud", "quiet"), NEW_QUALITIES, replace=False):
        mind.say(f"{_made_up(rng)} means {quality} .")
    mind.start_over()


def _shown(world: InventedWorld, name: str, rng: np.random.Generator) -> Dict[str, Any]:
    return {**sense_object(world, name, SENSED["clear"], rng), "again": sense_object(world, name, SENSED["clear"], rng)}


def raise_minds(seed: int, folder: Path) -> None:
    """The same brain, having learned each skill alone, and all of them."""
    paths = {which: folder / "minds" / f"{seed}-{which}.npz" for which in (*ALONE, JOINED, LATER)}
    if all(p.exists() for p in paths.values()):
        return
    start = Mind.of(joined_brain(seed, folder, get_brain(seed, folder)))
    for which, skills in {**ALONE, JOINED: ("wishes", "events", "tools", "acting")}.items():
        mind = copy.deepcopy(start)
        for skill in skills:
            learn_skill(mind, skill, seed, go_on=True)
        if "acting" in skills:
            mind.learn_from_diary()
        learn_shared_meanings(mind, seed)
        learn_what_is_called_for(mind, seed)
        mind.save(paths[which])
    _notebook(seed, folder).unlink(missing_ok=True)
    mind.model.notebook = Notebook(_notebook(seed, folder))
    live_on(mind, seed)
    mind.save(paths[LATER])


# -- The test each skill was built with ----------------------------------------------

def test_first_skills(model: SpikingCorticalTransformer, seed: int) -> Dict[str, Section]:
    world = EmbodiedWorld(seed=seed)
    old = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=2)
    new = build_fair_questions(seed, NOVEL_CONCEPTS, CORE_CONCEPTS, per_action=4)
    few = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1)
    out: Dict[str, Section] = {
        "object_choice": choose_objects(model, seed), "told": ask(model, old),
        **{f"plain_{k}": v for k, v in evaluate_noisy_senses(model, seed, world=world).items()},
        **in_busy_rooms(model, few, seed),
        "asks": {"about_new": ask_twice(model, new, "clear", seed)["asks"], "about_known": ask_twice(model, old, "clear", seed)["asks"]},
    }
    learner, rng = copy.deepcopy(model), np.random.default_rng(seed + 85_000)
    actions = {w: set(rng.permutation(_actions_for(w))[: len(_actions_for(w)) // 2]) for w in NOVEL_CONCEPTS}
    for w in NOVEL_CONCEPTS:
        answer_about(learner, w, actions[w], seed)
    out["after_6_new"] = {
        **{f"new_{k}": v for k, v in ask_twice(learner, new, "clear", seed).items() if k != "asks"},
        **{f"old_{k}": v for k, v in ask_twice(learner, old, "clear", seed).items() if k != "asks"},
    }
    return out


def talker(talk: Conversation) -> Callable[[], Callable[[str], str]]:
    def start() -> Callable[[str], str]:
        fresh = copy.deepcopy(talk)      # what one conversation teaches does not leak into the next
        return lambda text: fresh.say(text).text
    return start


def only_talk(mind: Mind) -> Conversation:
    """The same brain when it can do nothing but talk, so that nothing can be taken for another skill."""
    talk = Conversation(mind.model, mind.listener, mind.events, mind.words, mind.speaker, mind.together, mind.order)
    talk.worked_out = mind.worked_out
    return talk


def test_talk(mind: Mind, seed: int, final: bool) -> Dict[str, Section]:
    return {"talk": evaluate(talker(only_talk(mind)), seed, "final" if final else "second", 40)}


def test_language(talk: Conversation, seed: int, final: bool) -> Dict[str, Section]:
    """The tests that the language skills were built with, answered by `talk.say`."""
    out = {f"language: conversations, {k}": evaluate(talker(talk), seed, k, 30) for k in (("final_2",) if final else ("third", "talk"))}
    out["language: word forms"] = word_forms.ask(talk, seed, word_forms.FINAL if final else word_forms.THIRD, 30)
    for k in ("final", "final_2") if final else ("fourth", "fifth"):
        out[f"language: who did what, {k}"] = who_did_what(copy.deepcopy(talk), seed, k)
    return out


def test_events(mind: Mind, seed: int, final: bool) -> Dict[str, Section]:
    model = mind.model
    others = [c for c in CORE_CONCEPTS if c not in things_played_with(seed)]
    out = {"events": ask_events(model, build_questions(others, seed, per_kind=80))}
    before, took = model.consequences, []
    model.consequences = copy.deepcopy(before)
    for i, goal in enumerate(two_step_goals(others)):
        took.append(attempt(model, "correct", goal, seed * 1000 + i))
    model.consequences = before
    out["trying"] = {f"within_{n}": float(np.mean([t is not None and t <= n for t in took])) for n in (2, 4, 8)}
    return out


def test_tools(mind: Mind, seed: int, final: bool) -> Dict[str, Section]:
    bench, world = Workbench(seed), EmbodiedWorld(seed=seed)
    helped = tuple(w for w, (sense, i, _) in WORDS.items() if (sense, i) in TOOLS.values())
    out = {"tools_compare": quiz(mind.tools.tools, bench, helped, TOOLS, seed, 300)}
    for name, tools in (("tools_describe", set(TOOLS)), ("senses_describe", set())):
        cells = [
            talk_about(mind.tools, bench, world, seed, condition, act, odd, 24, tools)
            for condition in ("noisy", "very_noisy") for act, odd in (("touch", "touch"), ("sound", "sound"), ("touch", None))
        ]
        out[name] = {m: float(np.mean([c[m] for c in cells])) for m in cells[0]}
    return out


def _wishes(seed: int, final: bool, per_way: int = 10) -> List[Tuple[str, Any, str]]:
    return wishes_in_words(split_wishes(seed)[1], held_out_goals.FINAL if final else held_out_goals.DEV, seed, per_way)


def _day(seed: int, i: int, goal: Any) -> HomeWorld:
    world = HomeWorld.large(seed).copy(seed * 1000 + i)
    world.new_day(goal)
    return world


def test_wishes(mind: Mind, seed: int, final: bool) -> Dict[str, Section]:
    understood, reached, given = [], [], []
    for i, (_, goal, sentence) in enumerate(_wishes(seed, final)):
        heard = mind.wishes.understand(sentence)
        understood.append(same(heard, goal))
        for want, marks in ((heard, reached), (goal, given)):
            mind.actor.move_to(_day(seed, i, goal))
            marks.append(want is not None and mind.actor.pursue(want, BUDGET) is not None)
    return {"wishes": {"understood": float(np.mean(understood)), "reached": float(np.mean(reached)), "reached_goal_given": float(np.mean(given))}}


def test_new_things(mind: Mind, seed: int, final: bool) -> Dict[str, Section]:
    """Whether it still knows each of the things it met while living on, and what they are like."""
    world, rng = InventedWorld(NEW_THINGS, seed), np.random.default_rng(seed + 213_000)
    rows = []
    for name in world.all_concepts:
        said = mind.meet([_shown(world, name, rng)]).text
        rows.append((name in said.split(), "what is it" in said))
    named, asks = np.mean(rows, axis=0)
    return {"things_met_later": {"named": float(named), "asks_again": float(asks)}}


OWN_TEST = {"talk": test_talk, "events": test_events, "tools": test_tools, "wishes": test_wishes}


# -- Talking to the brain that has learned everything ----------------------------------

def _yes_or_no(reply: str, yes: bool) -> bool:
    return reply.split()[:1] == ["yes" if yes else "no"]


_PLACE = re.compile(r"\b(stove|freezer|(?:room|place) (\d+))\b")


def what_happens(said: str, home: HomeWorld) -> Optional[List[str]]:
    """
    What really happens to a thing when somebody follows the answer. "heat it" is heating, and so is using
    it at the stove, but the answer has to say where: "take it to room 4 and use it there" or "use the stove".
    None if there is nothing in it to follow, or more than two steps.
    """
    steps, place = [], None
    for clause in said.split(" , then "):
        named = _PLACE.search(clause)
        if named:
            place = {"stove": home.stove, "freezer": home.freezer}.get(named[1], named[2])
        for word in clause.split():
            if word in EVENTS:
                steps.append(word)
            elif word == "use":
                happens = None if place is None else {home.stove: "heat", home.freezer: "cool"}.get(int(place))
                if happens is None:
                    return None
                steps.append(happens)
    return steps if 0 < len(steps) <= 2 else None


class Examiner:
    """Makes up short talks. What is true in them is worked out from the real world, which the brain never sees."""

    def __init__(self, mind: Mind, seed: int, final: bool):
        self.mind, self.seed = mind, seed
        self.words = held_out_wordings.FINAL if final else held_out_wordings.SECOND
        self.rng = np.random.default_rng((seed, 210_000))
        self.marks: Dict[str, List[Tuple[bool, bool]]] = {}
        self.log: List[Tuple[str, bool, str, str]] = []
        self.things = [c for c in CORE_CONCEPTS if c not in things_played_with(seed)]

    def pick(self, options: Sequence[Any]) -> Any:
        return options[int(self.rng.integers(len(options)))]

    def phrase(self, call: str, **slots: str) -> str:
        return self.pick(self.words[call]).format(**slots)

    def note(self, kind: str, expected: Optional[str], sentence: str, right: Callable[[str], bool]) -> str:
        reply = self.mind.say(sentence)
        if reply.simultaneous_count:
            raise AssertionError(f"simultaneous spikes on {sentence!r}")
        ok = bool(right(reply.text))
        self.marks.setdefault(kind, []).append((expected is None or self.mind.calls[:1] == [expected], ok))
        self.log.append((kind, ok, sentence, reply.text))
        return reply.text

    def _clear(self, state: Dict[str, np.ndarray], but: Sequence[str] = ()) -> List[str]:
        return [q for q in FEELINGS if q not in but and has(state, q) is not None]

    def events(self, told: bool) -> None:
        """Two things on the table; one is changed, and perhaps something was said about it before."""
        a, b = (str(x) for x in self.rng.choice(self.things, 2, replace=False))
        self.mind.start_over()
        self.mind.say(f"i see a {a} and a {b} .")
        state = real_state(a)
        if told:
            q, sense, at, value = self.pick([("wet", "touch", 3, 0.95), ("dry", "touch", 3, 0.05), ("hot", "touch", 0, 0.95), ("hard", "touch", 1, 0.9)])
            state[sense][at] = value
            self.mind.say(f"the {a} is {q} now .")
        ref = f"the {a}"
        for _ in range(1 if told else int(self.rng.integers(1, 3))):
            e = self.pick(EVENTS)
            before, state = state, happen_in_turn(state, [e])
            now = state
            self.note("happen", HAPPEN, self.phrase("happen", e=e, r=ref), lambda said: "not" not in said and a in said)
            ref = "it"
        name = "mixed: told, then happens" if told else "after events"
        changed = [q for q in self._clear(state) if has(real_state(a), q) is not has(state, q)]
        for q in [self.pick(changed)] if changed else []:
            self.note(f"{name}, changed", TALK, f"is it {q} ?", lambda said: _yes_or_no(said, has(now, q)))
        q = self.pick([q for q in self._clear(state) if q not in changed] or ["hot"])
        if has(state, q) is not None and not told:
            self.note(f"{name}, unchanged", TALK, f"is it {q} ?", lambda said: _yes_or_no(said, has(now, q)))
        other = self.pick(self._clear(real_state(b)))
        self.note("the thing nothing happened to", TALK, f"is the {b} {other} ?", lambda said: _yes_or_no(said, has(real_state(b), other)))
        new = [q for q in changed if has(before, q) is False and has(now, q)]
        if new and not told:
            q = self.pick(new)
            self.note("why", WHY, self.phrase("why", r=f"the {a}", q=q), lambda said: e in said.split())

    def plans(self) -> None:
        a = self.pick(self.things)
        goals = [q for q in FEELINGS if has(real_state(a), q) is False and any(has(happen_in_turn(real_state(a), [e]), q) for e in EVENTS)]
        if not goals:
            return
        q = self.pick(goals)
        self.mind.start_over()
        self.mind.say(f"i see a {a} .")

        def works(said: str) -> bool:
            steps = what_happens(said, HomeWorld.large(self.seed))
            return steps is not None and has(happen_in_turn(real_state(a), steps), q) is True
        self.note("how", HOW, self.phrase("how", r=self.pick([f"the {a}", "it"]), q=q), works)
        self.note("make", MAKE, self.phrase("make", r=self.pick([f"the {a}", "it"]), q=q), lambda said: said.endswith(f"is {q} ."))

    def real_things(self, new: bool) -> None:
        """Two things are really there, felt through noisy senses, with tools at hand."""
        condition = "clear" if new else self.pick(["noisy", "very_noisy"])
        odd = [None, None]
        if not new:
            odd[int(self.rng.integers(2))] = self.pick(["touch", "sound", None])
        kinds = NOVEL_CONCEPTS if new else CORE_CONCEPTS
        world, bench = EmbodiedWorld(seed=self.seed), Workbench(self.seed)
        things, sensed = a_scene(world, self.rng, condition, odd, kinds)
        mind = self.mind
        text = mind.meet([sensed[0], sensed[1]], bench_with(bench, TOOLS, things, self.rng)).text
        if new:
            self.marks.setdefault("mixed: asks what a new thing is", []).append((True, text.count("what is it ?") == 1 and len(mind.unknown) == 2))
        while mind.unknown:
            mind.say(f"it is a {things[mind.places[mind.unknown[0]]].kind} .")
        prefix = "mixed: just named, " if new else ""
        word = self.pick([w for w in WORDS if WORDS[w][0] != "number"])
        sense, i, direction = WORDS[word]
        real = [t.really(sense, i) for t in things]
        if abs(real[0] - real[1]) >= 0.05:
            right = int(direction * (real[1] - real[0]) > 0)
            self.note(prefix + "compare", COMPARE, self.phrase("compare", c=word), lambda said: ("first", "second")[right] in said)
        for q, at in (("hot", ("touch", 0)), ("loud", ("sound", 0))):
            at_place = self.pick([0, 1])
            value = things[at_place].really(*at)
            if not 0.38 < value < 0.62:
                self.note(prefix + "is it hot or loud", TALK, f"is the {('first', 'second')[at_place]} one {q} ?", lambda said: _yes_or_no(said, value > 0.5))
        e = self.pick(EVENTS)
        thing = things[0]
        start = {s: np.asarray(getattr(thing, s), dtype=np.float32) for s in ("touch", "taste", "sound")}
        now = happen_in_turn(start, [e])
        changed = [q for q in self._clear(now) if has(start, q) is False and has(now, q)]
        if changed:
            q = self.pick(changed)
            mind.say(f"i {e} the first one .")
            self.note(("mixed: just named, " if new else "mixed: sensed, ") + "then happens", TALK, f"is it {q} ?", lambda said: _yes_or_no(said, True))

    def wish(self, i: int, way: str, goal: Any, sentence: str) -> None:
        mind = self.mind
        world = _day(self.seed, i, goal)
        mind.start_over()
        mind.actor.move_to(world)

        def fetched(said: str) -> bool:
            held = world.held
            return said.startswith("here is") and held is not None and _suits(world, held, goal)
        self.note("wish", WISH, sentence, fetched)
        if self.log[-1][1]:
            word = world.things[world.held]
            warmth = world.temperature[world.held]
            if not 0.38 < warmth < 0.62:
                self.note("mixed: fetched, then asked", TALK, "is it hot ?", lambda said: _yes_or_no(said, warmth > 0.5))
            state = real_state(word)
            state["touch"][0] = warmth
            now = happen_in_turn(state, ["cool" if warmth > 0.5 else "heat"])
            q = "cold" if warmth > 0.5 else "hot"
            mind.say(f"i {'cool' if warmth > 0.5 else 'heat'} it .")
            self.note("mixed: fetched, then happens", TALK, f"is it {q} ?", lambda said: _yes_or_no(said, bool(has(now, q))))


def _suits(world: HomeWorld, held: int, goal: Any) -> bool:
    """Whether the thing in the hand is what was wished for, whatever has been done with it since."""
    from neurogenesis.world.home_world import COLD, HOT, has_qualities

    warmth = world.temperature[held]
    return has_qualities(world.things[held], goal) and not (
        goal.temperature == "hot" and warmth < HOT or goal.temperature == "cold" and warmth > COLD
        or goal.avoid == "hot" and warmth >= HOT or goal.avoid == "cold" and warmth <= COLD)


def test_one_talk(mind: Mind, seed: int, final: bool, log: Optional[List[Any]] = None) -> Dict[str, Section]:
    talk = evaluate(talker(mind), seed, "final" if final else "second", 40)
    examiner = Examiner(mind, seed, final)
    todo: List[Callable[[], None]] = []
    for i, wish in enumerate(_wishes(seed, final, 8)):
        todo.append(partial(examiner.wish, i, *wish))
    todo += [partial(examiner.events, told) for told in (False, True) for _ in range(40)]
    todo += [examiner.plans] * 40 + [partial(examiner.real_things, False)] * 40
    for k in np.random.default_rng(seed + 211_000).permutation(len(todo)):
        todo[int(k)]()
    for _ in range(12):          # last, each time by a brain that has not met these things yet
        fresh = copy.deepcopy(mind)
        examiner.mind = fresh
        examiner.real_things(True)
    if log is not None:
        log += examiner.log
    return {
        "one_talk: small talk": talk,
        "one_talk: right skill": {k: float(np.mean([m[0] for m in v])) for k, v in sorted(examiner.marks.items())},
        "one_talk: right answer": {k: float(np.mean([m[1] for m in v])) for k, v in sorted(examiner.marks.items())},
    }


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Section]]:
    """Mean and spread over brains; a kind of question that did not come up with some brain is left out for that one."""
    out: Dict[str, Dict[str, Section]] = {}
    for section in (k for k, v in rows[0].items() if isinstance(v, dict)):
        for metric in dict.fromkeys(m for r in rows for m in r[section] if m != "n"):
            v = [r[section][metric] for r in rows if metric in r[section]]
            out.setdefault(section, {})[metric] = {
                "mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 4)}
    return out


# -- Running it -----------------------------------------------------------------------

def conditions_for(part: str) -> Tuple[str, ...]:
    return {"one talk": ("joined", "later"), "new things": ("later",)}.get(part, CONDITIONS)


def run_job(job: Tuple[int, str, str], folder: Path, final: bool) -> Dict[str, Any]:
    seed, part, which = job
    get = partial(get_mind, seed, folder=folder)
    learned = LATER if which == "later" else JOINED
    if part == "first skills":
        out = test_first_skills(get_brain(seed, folder) if which == "alone" else get(learned).model, seed)
    elif part == "language":
        mind = get("talk" if which == "alone" else learned)
        out = test_language(only_talk(mind) if which == "alone" else mind, seed, final)
    elif part == "one talk":
        out = test_one_talk(get(learned), seed, final)
    elif part == "new things":
        out = test_new_things(get(learned), seed, final)
    else:
        out = OWN_TEST[part](get(part if which == "alone" else learned), seed, final)
    return {"seed": seed, "which": which, "sections": out}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--parts", nargs="+", default=["first skills", *OWN_TEST, "language", "new things", "one talk"])
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_minds, folder=args.dir), seeds))
        jobs = [(s, part, w) for part in args.parts for w in conditions_for(part) if w in args.conditions for s in seeds]
        rows = list(pool.map(partial(run_job, folder=args.dir, final=args.final), jobs))
    per_seed = {
        which: [{"seed": s, **{k: v for r in rows if r["seed"] == s and r["which"] == which for k, v in r["sections"].items()}} for s in seeds]
        for which in CONDITIONS
    }
    summary = {which: summarize(r) for which, r in per_seed.items() if len(r[0]) > 1}
    print(f"{'':58s}" + "".join(f"{w:>14s}" for w in CONDITIONS))
    for section in dict.fromkeys(k for which in summary.values() for k in which):
        for m in dict.fromkeys(m for which in summary.values() for m in which.get(section, {})):
            cells = [summary.get(w, {}).get(section, {}).get(m) for w in CONDITIONS]
            print(f"{section + ' ' + m:58s}" + "".join(f"{100*c['mean']:8.1f}±{100*c['std']:4.1f} " if c else " " * 14 for c in cells))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "summary": summary, "per_seed": per_seed}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
