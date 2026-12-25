"""The two scores of what helps: help in the living home, and lessons that carry over from one skill to another."""

import numpy as np
import pytest

from neurogenesis.benchmarks.carry_over_benchmark import (
    FELT_AS, LessonHome, directions, Examiner, invent_words, mixed_up, things_asked_about,
)
from neurogenesis.mind.benchmark import what_happens
from neurogenesis.benchmarks.help_benchmark import CONDITIONS, judge, play
from neurogenesis.shared.scoring import carried_over, lessons_needed
from neurogenesis.transformer.reasoning import things_played_with
from neurogenesis.world.home_world import Goal, HomeWorld
from neurogenesis.world.living_home import KINDS, KnowsAll, LivingHome

SEED = 3


def test_an_answer_is_followed_in_the_real_home():
    home = HomeWorld.large(SEED)
    assert what_happens("heat it .", home) == ["heat"]
    assert what_happens("soak it , then cool it .", home) == ["soak", "cool"]
    assert what_happens(f"take it to room {home.stove} and use it there .", home) == ["heat"]
    assert what_happens("use the freezer .", home) == ["cool"]
    other = next(p for p in range(home.n_places) if p not in (home.stove, home.freezer))
    for useless in ("use it .", f"take it to room {other} and use it there .", "i do not know .", "drop it , then drop it , then heat it ."):
        assert what_happens(useless, home) is None


def test_lessons_and_tests_are_about_different_things():
    assert not set(things_asked_about(SEED)) & set(things_played_with(SEED))
    kinds = things_asked_about(SEED)
    home = LessonHome.for_lesson(SEED, kinds)
    for day in range(20):
        home = home.copy(day)
        home.new_day(goal := Goal("touch", (), "hot"))
        assert set(home.things) <= {*kinds, "coin"} and home.goal == goal
    assert (home.stove, home.freezer, home.cupboards) == (lambda h: (h.stove, h.freezer, h.cupboards))(HomeWorld.large(SEED))


@pytest.mark.parametrize("broken", [None, "random", "dead"])
def test_a_false_lesson_at_home_teaches_nothing_true(broken):
    home, warmth = LessonHome.for_lesson(SEED, things_played_with(SEED), broken), []
    for _ in range(40):
        home.held, home.place, home.temperature[0] = 0, home.stove, 0.4
        home.act("use")
        warmth.append(home.temperature[0])
    changed = [w for w in warmth if w != 0.4]
    if broken is None:
        assert set(changed) == {0.92}
    elif broken == "dead":
        assert not changed
    else:
        assert min(changed) < 0.3 and max(changed) > 0.7


def test_invented_words_are_new_and_wrong_lessons_really_wrong():
    new, other = invent_words(SEED)
    assert len({*new.values(), *other.values()}) == 2 * len(FELT_AS)
    wrong = {w: q for q, w in mixed_up(new).items()}
    for quality, word in new.items():
        assert FELT_AS[wrong[word]][:2] != FELT_AS[quality][:2]


def test_every_direction_says_whether_it_is_learned():
    assert {d.label for d in directions(SEED, Examiner(SEED)).values()} == {"works today", "wiring", "learned"}


def test_a_brain_that_only_guesses_has_not_carried_anything_over():
    never, half, directly = [0.0, 0.0, 0.0], [0.5, 0.48, 0.52], [1.0, 0.97, 1.0]
    assert carried_over(never, half, directly, never, never)["carries_over"]
    assert not carried_over(never, half, directly, never, never, chance=[0.5] * 3)["carries_over"]
    assert not carried_over(never, half, directly, never, never, unrelated=half)["carries_over"]


def test_lessons_are_counted_between_the_points_measured():
    assert lessons_needed([0, 10, 20], [0.0, 0.5, 1.0], 0.75) == pytest.approx(15)
    assert lessons_needed([0, 10], [0.9, 1.0], 0.8) == 0 and lessons_needed([0, 10], [0.1, 0.2], 0.8) == 10


class _Plan:
    """Knows everything, so that the help score of the benchmark itself can be checked."""

    def __init__(self, home):
        self.home = home

    def do_task(self):
        return KnowsAll(self.home).run()


def test_the_help_score_counts_what_the_home_says():
    rows = []
    for seed in (1, 2):
        for condition, help_ in CONDITIONS.items():
            kinds = play(_Plan(LivingHome(seed).with_help(**help_)), 4, np.random.default_rng(seed))
            assert set(kinds) == set(KINDS)
            rows += [{"seed": seed, "who": who, "condition": condition, "kinds": kinds} for who in ("brain", "plan", "anything")]
    found = judge(rows, (1, 2))
    assert found["done"]["all"]["mean"] == 1.0 and found["help_score"].mean > 0.1
    assert found["help_score_by_kind"]["fetch"].mean == 0 and set(found["falls_back"]) == {"broken tools", "wrong person"}
