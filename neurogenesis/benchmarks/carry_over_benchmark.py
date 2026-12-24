"""
What carries over: something is taught in one skill, and another skill is tested.

Every brain has all skills (`mind.learn_everything`). For each direction it takes the same test

  never      without the lesson
  elsewhere  after the lesson in the first skill
  directly   after a lesson in the skill that is tested
  wrongly    after a lesson in the first skill that was false, but just as long
  unrelated  after an equally long lesson in the first skill about something else
  wiped      as `elsewhere`, but then what the skills share is put back as it was before
  chance     what blind guessing would score

and something carries over only if `elsewhere` beats all of them but `directly` (`shared.scoring`). Things
in the tests were not in the lessons. Also measured: what the first skill loses when the second is taught
as well (`source`), what the second loses on what it knew (`known`), and how many lessons in the second
skill the first one saves.

Each direction has a label. "works today": must stay as it is. "wiring": two stores of the same thing
only have to be joined by hand, so it is no evidence that the brain learns more. "learned": nobody wrote
down how the two belong together.

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS. Sentences are ones that the brain
knows from its lessons, since this is not about understanding wordings.

    python3 -m neurogenesis.benchmarks.carry_over_benchmark --dir /tmp/brains
    python3 -m neurogenesis.benchmarks.carry_over_benchmark --dir /tmp/brains --final --out results/carry_over_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

from neurogenesis.benchmarks.acting_benchmark import get_brain
from neurogenesis.mind.benchmark import JOINED, get_mind, what_happens
from neurogenesis.mind.mind import Mind, learn_everything, learn_skill
from neurogenesis.shared.scoring import Difference, carried_over, lessons_needed, paired
from neurogenesis.training.tool_practice import CLEAR, bench_with, two_takes
from neurogenesis.transformer import reasoning
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.reasoning import play_with_things, things_played_with
from neurogenesis.transformer.reasoning_benchmark import has, real_state
from neurogenesis.transformer.tool_talk_benchmark import a_scene
from neurogenesis.world.events import EVENTS, happen, happen_in_turn
from neurogenesis.world.home_world import COIN, COLD, HOT, LOOSE_THINGS, WARMTH_WORDS, Goal, HomeWorld, all_goals, has_qualities, is_harmful
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, Workbench

CONDITIONS = ("never", "elsewhere", "directly", "wrongly", "unrelated", "wiped")
LEVEL = 0.8            # lessons are counted until this share of what direct lessons can bring is reached
BUDGET = 80            # actions in which to reach a goal at home
HEARD = 25             # times each comparing word is heard, as in `tool_practice.hear_words`
PLAY, SHORT_PLAY = 3000, 200      # steps at home: as when growing up, and just enough to look around

# Quality words that can be compared too, each with its opposite next to it: (sense, index, direction).
# Rough, smooth and tastes are left out, because growing up may use them to practise comparing with "more".
FELT_AS: Dict[str, Tuple[str, int, int]] = {
    "hot": ("touch", 0, 1), "cold": ("touch", 0, -1), "hard": ("touch", 1, 1), "soft": ("touch", 1, -1),
    "wet": ("touch", 3, 1), "dry": ("touch", 3, -1),
    "loud": ("sound", 0, 1), "quiet": ("sound", 0, -1),
}
COMPARED = {"hot": "hotter", "cold": "colder", "hard": "harder", "soft": "softer",
            "loud": "louder", "quiet": "quieter"}
Words = Dict[str, str]                       # quality -> the word that stands for it
Lesson = Callable[[Mind], None]
Test = Callable[[Mind], float]


def things_asked_about(seed: int) -> List[str]:
    """No lesson here is about these."""
    return [c for c in CORE_CONCEPTS if c not in things_played_with(seed)]


# -- Lessons ---------------------------------------------------------------------------

def invent_words(seed: int) -> Tuple[Words, Words]:
    """A new word for every quality, and another set that the tests never use."""
    rng, words = np.random.default_rng(seed + 220_000), []
    while len(words) < 2 * len(FELT_AS):
        word = "".join(str(rng.choice(list(letters))) for letters in ("bdfgkmpt", "aeiou", "rlnv", "aeiou", "bdgmtz")) + "y"
        if word not in words:
            words.append(word)
    return dict(zip(FELT_AS, words)), dict(zip(FELT_AS, words[len(FELT_AS):]))


def mixed_up(words: Words) -> Words:
    """Every word means something of quite another kind."""
    names = list(words.values())
    return dict(zip(words, names[2:] + names[:2]))


def tell_meanings(words: Words, mind: Mind) -> None:
    for quality, word in words.items():
        mind.say(f"{word} means {quality} .")
    mind.start_over()


def hear_compared(words: Words, seed: int, mind: Mind, times: int = HEARD) -> None:
    """"This one is more plomy", said about one of two real things, over and over."""
    bench, rng, kinds = Workbench(seed), np.random.default_rng(seed + 221_000), things_played_with(seed)
    for _ in range(times):
        for quality in rng.permutation(list(words)):
            sense, i, direction = FELT_AS[quality]
            while True:
                kind = str(rng.choice(kinds))
                pair = [bench.thing(rng, k) for k in (kind, kind if rng.random() < 0.5 else str(rng.choice(kinds)))]
                real = [direction * t.really(sense, i) for t in pair]
                if abs(real[0] - real[1]) >= 0.02:
                    break
            this = int(np.argmax(real))
            mind.tools.tools.hear(f"this one is more {words[quality]} .", *(two_takes(bench, pair[k], rng, CLEAR) for k in (this, 1 - this)))


COMMENTS = {      # what somebody says in passing about one of two things that are there
    "alone": ("the {p} one is {w} .", "look , the {p} one is {w} .", "i think the {p} one is {w} ."),
    "against": ("the {p} one is more {w} .", "look , the {p} one is more {w} .", "i think the {p} one is more {w} ."),
}


def chat_about(words: Words, seed: int, mind: Mind, how: str, times: int = HEARD) -> None:
    """
    An ordinary talk, not a lesson: the brain comes upon two things, and somebody says of one of them that it
    is plomy (`alone`), or more plomy (`against` the other). Nobody explains the word or says whom to compare.
    """
    world, bench, rng = EmbodiedWorld(seed=seed), Workbench(seed), np.random.default_rng((seed, 226_000))
    for i in range(times):
        for quality in rng.permutation(list(words)):
            sense, at, direction = FELT_AS[quality]
            while True:
                things, sensed = a_scene(world, rng, "clear", [None, None], things_played_with(seed))
                real = [direction * (t.really(sense, at) - 0.5) for t in things]
                this = int(np.argmax(real))
                if real[this] - real[1 - this] >= 0.02 and (how == "against" or real[this] >= 0.12):
                    break
            mind.meet([sensed[0], sensed[1]])
            mind.say(COMMENTS[how][i % 3].format(p=("first", "second")[this], w=words[quality]))
    mind.start_over()


ERRANDS = ("i want something {q} .", "i would like something {q} .", "find something {q} .")


def do_errands(seed: int, mind: Mind, broken: Optional[str] = None, days: int = 8, a_day: int = 5) -> None:
    """It looks about a new home by itself, then gets what it is asked for, in talk, and sleeps on every day."""
    kinds, rng = things_played_with(seed), np.random.default_rng((seed, 227_000))
    learn_skill(mind, "acting", seed, LessonHome.for_lesson(seed, kinds, broken), play=PLAY // 3, go_on=True)
    mind.sleep()
    for day in range(days):
        for i in range(a_day):
            warmth = str(rng.choice(WARMTH_WORDS))
            home = LessonHome.for_lesson(seed, kinds, broken).copy(seed * 1000 + 900 + day * a_day + i)
            home.new_day()
            mind.start_over()
            mind.actor.move_to(home)
            mind.say(ERRANDS[i % len(ERRANDS)].format(q=warmth))
        mind.sleep()


class LessonHome(HomeWorld):
    """The usual home, with only some `kinds` of things, and a stove and freezer that may be `broken`."""

    kinds: Sequence[str] = LOOSE_THINGS
    broken: Optional[str] = None      # "random": things come out at any temperature, "dead": nothing happens

    @classmethod
    def for_lesson(cls, seed: int, kinds: Sequence[str], broken: Optional[str] = None) -> "LessonHome":
        home = cls.large(seed)
        home.kinds, home.broken = tuple(k for k in kinds if k in LOOSE_THINGS), broken
        home.new_day()
        return home

    def new_day(self, goal: Optional[Goal] = None) -> None:
        super().new_day(goal)
        allowed = [k for k in self.kinds if goal is None or has_qualities(k, goal) and not is_harmful(k)]
        first = goal is not None and not any(t in allowed for t in self.things)
        for i, name in enumerate(self.things):
            if name in self.kinds or name == COIN:
                continue
            new = str(self.rng.choice(allowed if first else self.kinds))
            first = False
            if self.temperature[i] == CONCEPT_SPECS[name].touch[0]:
                self.temperature[i] = CONCEPT_SPECS[new].touch[0]
            self.things[i] = new

    def act(self, action: str, thing: Optional[int] = None) -> Any:
        was = list(self.temperature)
        event = super().act(action, thing)
        if self.broken and self.temperature != was:
            self.temperature[self.held] = was[self.held] if self.broken == "dead" else float(self.rng.uniform(0, 1))
        return event


def live_at_home(seed: int, mind: Mind, steps: int = PLAY, broken: Optional[str] = None) -> None:
    learn_skill(mind, "acting", seed, LessonHome.for_lesson(seed, things_played_with(seed), broken), play=steps)


def play_at_bench(seed: int, mind: Mind, false: bool = False, events: Sequence[str] = EVENTS) -> None:
    """Heating, cooling, soaking and dropping things. With `false`, what comes out has to do with neither the thing nor the event."""
    rng, kinds = np.random.default_rng(seed + 222_000), things_played_with(seed)
    anything = lambda state, event: happen(real_state(str(rng.choice(kinds))), str(rng.choice(EVENTS)))
    with mock.patch.object(reasoning, "happen", anything if false else happen), mock.patch.object(reasoning, "EVENTS", tuple(events)):
        learn_skill(mind, "events", seed)


# -- Tests -----------------------------------------------------------------------------

class Examiner:
    """Asks the questions, and keeps some of the answers to look at."""

    def __init__(self, seed: int):
        self.seed, self.log = seed, []

    def ask(self, mind: Mind, question: str) -> str:
        reply = mind.say(question)
        if reply.simultaneous_count:
            raise AssertionError(f"simultaneous spikes on {question!r}")
        self.log.append((question, reply.text))
        return reply.text

    def talk(self, mind: Mind, words: Words, per_answer: int = 4) -> float:
        """"Is it plomy ?", with yes and no weighing the same for every word."""
        rng, marks = np.random.default_rng(self.seed + 223_000), []
        for quality, word in words.items():
            for yes in (True, False):
                things = [c for c in rng.permutation(things_asked_about(self.seed)) if has(real_state(c), quality) is yes][:per_answer]
                right = []
                for c in things:
                    mind.start_over()
                    mind.say(f"i see a {c} .")
                    right.append(self.ask(mind, f"is it {word} ?").split()[:1] == ["yes" if yes else "no"])
                if right:
                    marks.append(np.mean(right))
        return float(np.mean(marks))

    def compare(self, mind: Mind, words: Mapping[str, str], n: int = 12) -> float:
        rng, right = np.random.default_rng(self.seed + 224_000), []
        world, bench = EmbodiedWorld(seed=self.seed), Workbench(self.seed)
        for quality, word in words.items():
            sense, i, direction = FELT_AS[quality]
            for _ in range(n):
                while True:
                    things, sensed = a_scene(world, rng, "clear", [None, None], things_asked_about(self.seed))
                    real = [direction * t.really(sense, i) for t in things]
                    if abs(real[0] - real[1]) >= 0.1:
                        break
                mind.meet([sensed[0], sensed[1]], bench_with(bench, TOOLS, things, rng))
                said = self.ask(mind, f"which one is {word} ?").split()
                right.append([w for w in said if w in ("first", "second")] == [("first", "second")[int(np.argmax(real))]])
        return float(np.mean(right))

    def how(self, mind: Mind, words: Words, among: Sequence[str] = WARMTH_WORDS) -> float:
        """"How do i make it hot ?": the answer is carried out on the real thing, whatever words name the act."""
        home, right = mind.actor.world if mind.actor is not None else HomeWorld.large(self.seed), []
        for quality in among:
            for c in things_asked_about(self.seed):
                state = real_state(c)
                if has(state, quality) is not False or not any(has(happen(state, e), quality) for e in EVENTS):
                    continue
                mind.start_over()
                mind.say(f"i see a {c} .")
                steps = what_happens(self.ask(mind, f"how do i make it {words[quality]} ?"), home)
                right.append(steps is not None and has(happen_in_turn(state, steps), quality) is True)
        return float(np.mean(right))

    def fetch(self, mind: Mind, words: Words, days: int = 4) -> float:
        right = []
        for quality in FELT_AS:
            warmth = quality if quality in WARMTH_WORDS else None
            goal = Goal("listen" if quality in ("loud", "quiet") else "touch", () if warmth else (quality,), warmth)
            for day in range(days):
                home = HomeWorld.large(self.seed).copy(self.seed * 1000 + 700 + day)
                home.new_day(goal)
                mind.start_over()
                mind.actor.move_to(home)
                said = self.ask(mind, f"i want something {words[quality]} .")
                right.append(said.startswith("here is") and home.held is not None and has_qualities(home.things[home.held], goal)
                             and (warmth is None or (home.temperature[home.held] >= HOT if warmth == "hot" else home.temperature[home.held] <= COLD)))
        return float(np.mean(right))

    def goals(self, mind: Mind, n: int = 32) -> float:
        """Goals that ask for something hot or cold, given directly, with things that no lesson was about."""
        kinds = things_asked_about(self.seed)
        goals = [g for g in all_goals() if g.temperature and any(has_qualities(k, g) and not is_harmful(k) for k in kinds if k in LOOSE_THINGS)]
        order, reached = np.random.default_rng(self.seed + 225_000).permutation(len(goals)), []
        actor = copy.deepcopy(mind.actor, {id(mind.model): mind.model})
        for i in range(n):
            goal = goals[order[i % len(goals)]]
            home = LessonHome.for_lesson(self.seed, kinds).copy(self.seed * 1000 + 800 + i)
            home.new_day(goal)
            actor.move_to(home)
            reached.append(actor.pursue(goal, BUDGET) is not None)
        return float(np.mean(reached))


# -- Directions ------------------------------------------------------------------------

def nothing(mind: Mind) -> None:
    pass


@dataclass
class Direction:
    label: str
    test: Test
    elsewhere: Lesson
    directly: Lesson
    wrongly: Lesson
    unrelated: Lesson
    chance: float
    source: Test                                            # the skill that the lesson is given in
    begin: Lesson = nothing                                 # what makes the brain one that has not learned this yet
    then: Lesson = nothing                                  # after the lesson, before the test, in every condition but `directly`
    known: Optional[Test] = None                            # what the tested skill could do before
    upper: Optional[Test] = None                            # instead of `directly`, if the two are the same lesson
    more: Optional[Callable[[Mind, int], None]] = None      # that many lessons in the tested skill
    amounts: Tuple[int, ...] = ()
    told: bool = False                                      # the lesson goes through what talk knows of words


def without(*skills: str) -> Lesson:
    def forget(mind: Mind) -> None:
        if "events" in skills:
            mind.model.consequences = None
        if "acting" in skills:
            mind.actor = None
        if hasattr(mind, "forget_shared"):
            mind.forget_shared()
        mind.start_over()
    return forget


def directions(seed: int, exam: Examiner) -> Dict[str, Direction]:
    new, other = invent_words(seed)
    plain = {q: q for q in new}
    more = lambda words: {q: f"more {w}" for q, w in words.items()}
    talk, compare = (lambda m: exam.talk(m, new)), (lambda m: exam.compare(m, more(new)))
    known_talk, known_compare = (lambda m: exam.talk(m, plain)), (lambda m: exam.compare(m, COMPARED))
    told = dict(elsewhere=partial(tell_meanings, new), wrongly=partial(tell_meanings, mixed_up(new)),
                unrelated=partial(tell_meanings, other), directly=partial(tell_meanings, new), told=True)
    short = lambda m: live_at_home(seed, m, SHORT_PLAY)
    rooms, acts = HomeWorld.large(seed).n_places, 1 + len(EVENTS)          # "use" in some room, or an event
    how, goals = (lambda m: exam.how(m, plain)), exam.goals
    return {
        "told word, in talk": Direction("works today", talk, **told, upper=known_talk, chance=0.5, source=talk, known=known_talk),
        "told word, in planning": Direction(
            "works today", lambda m: exam.how(m, new), **told, upper=how, chance=1 / len(EVENTS), source=talk, known=how),
        "told word, in fetching": Direction(
            "works today", lambda m: exam.fetch(m, new), **told, upper=lambda m: exam.fetch(m, plain), chance=0.0, source=talk),
        "told word, in comparing": Direction(
            "wiring", compare, **{**told, "directly": partial(hear_compared, new, seed)}, chance=0.5, source=talk, known=known_compare,
            more=lambda m, n: hear_compared(new, seed, m, n), amounts=(0, 1, 2, 4, 8, 16, 25)),
        "word heard in comparing, in talk": Direction(
            "learned", talk, elsewhere=partial(hear_compared, new, seed), directly=partial(tell_meanings, new),
            wrongly=partial(hear_compared, mixed_up(new), seed), unrelated=partial(hear_compared, other, seed),
            chance=0.5, source=compare, known=known_talk),
        "word heard in talk of two things, in talk": Direction(
            "learned", talk, elsewhere=partial(chat_about, new, seed, how="against"), directly=partial(tell_meanings, new),
            wrongly=partial(chat_about, mixed_up(new), seed, how="against"), unrelated=partial(chat_about, other, seed, how="against"),
            chance=0.5, source=compare, known=known_talk),
        "word heard in talk of one thing, in comparing": Direction(
            "learned", compare, elsewhere=partial(chat_about, new, seed, how="alone"), directly=partial(hear_compared, new, seed),
            wrongly=partial(chat_about, mixed_up(new), seed, how="alone"), unrelated=partial(chat_about, other, seed, how="alone"),
            chance=0.5, source=talk, known=known_compare),
        "errands at home, in talk": Direction(
            "learned", how, begin=without("events", "acting"), elsewhere=partial(do_errands, seed), directly=partial(play_at_bench, seed),
            wrongly=lambda m: do_errands(seed, m, "random"), unrelated=lambda m: do_errands(seed, m, "dead"),
            chance=1 / acts / 2 + 1 / acts / rooms / 2, source=goals),
        "stove used at home, in talk": Direction(
            "learned", how, begin=without("events", "acting"), elsewhere=partial(live_at_home, seed),
            directly=partial(play_at_bench, seed), wrongly=lambda m: live_at_home(seed, m, broken="random"),
            unrelated=lambda m: live_at_home(seed, m, broken="dead"), chance=1 / acts / 2 + 1 / acts / rooms / 2, source=goals,
            more=lambda m, n: play_with_things(m.model, seed, n) if n else None, amounts=(0, 2, 5, 10, 20, 40)),
        "heated at the workbench, at home": Direction(
            "learned", goals, begin=without("events", "acting"), then=short, elsewhere=partial(play_at_bench, seed),
            directly=partial(live_at_home, seed), wrongly=lambda m: play_at_bench(seed, m, false=True),
            unrelated=lambda m: play_at_bench(seed, m, events=("soak", "drop")), chance=0.0, source=how,
            more=lambda m, n: live_at_home(seed, m, n), amounts=(100, 200, 400, 800, 1600, 3000)),
    }


def share(mind: Mind) -> None:
    """Let the skills take what they can from what the others lived through, if the brain can do so."""
    if hasattr(mind, "learn_from_diary"):
        mind.learn_from_diary()


def wipe(mind: Mind, before: Mind, told: bool) -> None:
    """Put back what the skills share, and leave what the first skill keeps for itself."""
    if hasattr(mind, "forget_shared"):
        mind.forget_shared()
    if hasattr(mind, "meanings"):
        vars(mind.meanings).clear()
        vars(mind.meanings).update(vars(copy.deepcopy(before.meanings, {id(before.model): mind.model})))
    if told:
        mind.model.heard_words = dict(before.model.heard_words)
        mind.model.cortex.syn_weight[:] = before.model.cortex.syn_weight
        mind.listener.little = set(before.listener.little)
        mind.listener._meanings.clear()


def examine(direction: Direction, base: Mind) -> Dict[str, Any]:
    """All scores of one brain for one direction."""
    d, start = direction, copy.deepcopy(base)
    d.begin(start)

    def after(*lessons: Lesson, wiped: bool = False) -> Mind:
        mind = copy.deepcopy(start)
        for lesson in lessons:
            lesson(mind)
        share(mind)
        if wiped:
            wipe(mind, start, d.told)
        return mind

    minds = {
        "never": after(), "elsewhere": after(d.elsewhere), "wrongly": after(d.wrongly), "unrelated": after(d.unrelated),
        "wiped": after(d.elsewhere, wiped=True), "directly": after(d.directly), "both": after(d.elsewhere, d.directly),
    }
    out: Dict[str, Any] = {"source": {k: d.source(copy.deepcopy(minds[k])) for k in ("elsewhere", "both")}}
    if d.known is not None:
        out["known"] = {k: d.known(copy.deepcopy(minds[k])) for k in ("never", "elsewhere")}
    for name in CONDITIONS:
        mind = minds[name]
        if name != "directly":
            d.then(mind)
        out[name] = (d.upper if name == "directly" and d.upper is not None else d.test)(mind)
    out["chance"] = d.chance
    if d.more is not None:
        out["lessons"], curves = list(d.amounts), {}
        for name, taught in (("never", start), ("elsewhere", after(d.elsewhere))):
            curves[name] = []
            for n in d.amounts:
                mind = copy.deepcopy(taught)
                d.more(mind, n)
                share(mind)
                curves[name].append(d.test(mind))
        out["curves"] = curves
    return out


# -- Running it ------------------------------------------------------------------------

def raise_mind(seed: int, folder: Path) -> None:
    """The brain with every skill, as `mind.benchmark` keeps it, without the others that it raises."""
    path = folder / "minds" / f"{seed}-{JOINED}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        learn_everything(get_brain(seed, folder), seed).save(path)


def run_job(job: Tuple[int, str], folder: Path) -> Dict[str, Any]:
    seed, name = job
    exam = Examiner(seed)
    scores = examine(directions(seed, exam)[name], get_mind(seed, JOINED, folder))
    picked = np.random.default_rng(0).permutation(len(exam.log))[:12]
    return {"seed": seed, "direction": name, **scores, "examples": [exam.log[int(i)] for i in sorted(picked)]}


def judge(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One direction over all brains."""
    column = lambda key, part=None: [r[key] if part is None else r[key][part] for r in rows]
    out: Dict[str, Any] = {"scores": {c: float(np.mean(column(c))) for c in (*CONDITIONS, "chance")}}
    if len(rows) > 1:
        out.update(carried_over(**{c: column(c) for c in (*CONDITIONS, "chance")}))
        out["source_after_second_skill"] = paired(column("source", "both"), column("source", "elsewhere"))
        if "known" in rows[0]:
            out["known_after_lesson"] = paired(column("known", "elsewhere"), column("known", "never"))
    if "curves" in rows[0]:
        lessons = rows[0]["lessons"]
        curves = {k: np.mean([r["curves"][k] for r in rows], axis=0) for k in ("never", "elsewhere")}
        level = curves["never"][0] + LEVEL * (curves["never"][-1] - curves["never"][0])
        needed = {k: lessons_needed(lessons, v, level) for k, v in curves.items()}
        out["lessons"] = {"amounts": lessons, **{k: v.tolist() for k, v in curves.items()}, "level": float(level),
                          "needed": needed, "saved": needed["never"] - needed["elsewhere"]}
    return out


def _show(name: str, label: str, found: Dict[str, Any]) -> None:
    pc = lambda d: f"{100 * d.mean:+.1f} ({100 * d.low:+.1f} to {100 * d.high:+.1f})"
    print(f"\n{name}  [{label}]")
    print("  " + "  ".join(f"{k} {100 * v:.1f}" for k, v in found["scores"].items()))
    for key, value in found.items():
        if isinstance(value, Difference):
            print(f"  {key.replace('_', ' '):28s}{pc(value)}")
    if "carries_over" in found:
        print(f"  carries over: {'yes' if found['carries_over'] else 'no' if found['can_be_judged'] else 'cannot be judged, too little room'}")
    if "lessons" in found:
        needed = found["lessons"]["needed"]
        print(f"  lessons needed: {needed['never']:.0f} without, {needed['elsewhere']:.0f} with")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--dir", type=Path, default=Path("/tmp/brains"), help="where raised brains are kept")
    ap.add_argument("--only", nargs="+", help="parts of the names of the directions to test")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = args.seeds or (FINAL_SEEDS if args.final else DEV_SEEDS)
    known = {n: d.label for n, d in directions(0, Examiner(0)).items() if not args.only or any(o in n for o in args.only)}
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        list(pool.map(partial(raise_mind, folder=args.dir), seeds))
        rows = list(pool.map(partial(run_job, folder=args.dir), [(s, n) for n in known for s in seeds]))
    found = {n: judge([r for r in rows if r["direction"] == n]) for n in known}
    for name, label in known.items():
        _show(name, label, found[name])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        plain = {n: {k: v._asdict() if isinstance(v, Difference) else v for k, v in f.items()} for n, f in found.items()}
        args.out.write_text(json.dumps({"seeds": list(seeds), "final": args.final, "labels": known, "summary": plain, "per_seed": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
