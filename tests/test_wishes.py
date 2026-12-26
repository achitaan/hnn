"""Wishes in plain sentences, and the larger home with locked cupboards and moving furniture."""

from pathlib import Path

import numpy as np
import pytest

from neurogenesis.brain.acting import Actor, ConsequenceNet, Situation
from neurogenesis.conversation import held_out_goals, held_out_not
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.conversation.goals import LESSONS, GoalListener
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.home_world import COIN, Goal, HomeWorld, all_wishes, split_wishes

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"


@pytest.fixture(scope="module")
def model():
    return SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)


@pytest.fixture(scope="module")
def listener(model):
    ear = GoalListener(learn_to_converse(model, 0).listener, 0)
    ear.learn(split_wishes(0)[0])
    return ear


@pytest.mark.parametrize("sentence, goal", [
    ("i really want to drink something cold and wet .", Goal("taste", ("wet",), "cold")),
    ("find something sweet to eat , but not hot .", Goal("taste", ("sweet",), avoid="hot")),
    ("please hold the bread when it is cold .", Goal("touch", (), "cold", thing="bread")),
    ("i need something loud .", Goal("listen", ("loud",))),
    ("hello there .", None),
])
def test_understands_wishes(listener, sentence, goal):
    assert listener.understand(sentence) == goal


def test_understands_a_word_it_was_just_told(listener):
    listener.listener.told("blicky", "cold")
    assert listener.understand("i want to touch something blicky and hard .") == Goal("touch", ("hard",), "cold")


@pytest.mark.parametrize("sentence, goal", [
    ("i want to eat something sweet rather than something wet .", Goal("taste", ("sweet",), avoid="wet")),
    ("no wet things today , let me eat a sweet one .", Goal("taste", ("sweet",), avoid="wet")),
    ("touch any smooth thing , not a wet one .", Goal("touch", ("smooth",), avoid="wet")),
    ("i want to touch something smooth that is cold too .", Goal("touch", ("smooth",), "cold")),
    ("why not eat something sweet ?", Goal("taste", ("sweet",))),
])
def test_tells_what_is_not_wanted(listener, sentence, goal):
    assert listener.understand(sentence) == goal


def test_a_word_told_to_mean_not_is_understood_in_wishes(listener):
    listener.listener.told("zibble", "not")
    assert listener.understand("eat something sweet , but it must zibble be wet .") == Goal("taste", ("sweet",), avoid="wet")


def test_wordings_for_testing_are_not_lessons():
    tests = {w for wordings in (held_out_goals.DEV, held_out_goals.FINAL, held_out_not.DEV, held_out_not.SECOND, held_out_not.FINAL)
             for templates in wordings.values() for w in templates}
    assert not tests & {w for templates in LESSONS.values() for w in templates}


def test_only_a_coin_opens_a_locked_cupboard():
    home = HomeWorld.large(1)
    home.SLIP = 0.0
    home.place = next(iter(home.locked_cupboards))
    for name, lid in (("water", "locked"), (COIN, "open")):
        home.things[0], home.held, home.where[0] = name, 0, None
        home.act("open")
        assert home.cupboard_here() == lid
    moved = home.rearranged(5)
    assert moved.doors == home.doors and moved.stove != home.stove


@pytest.mark.parametrize("columns,cupboards,reused", [(2, 2, 2), (3, 3, 1), (3, 2, 0)])
def test_rearranging_a_crowded_home_reuses_only_unavoidable_rooms(monkeypatch, columns, cupboards, reused):
    home = HomeWorld(1, columns=columns, cupboards=cupboards, locked=1)
    place = HomeWorld._place_furniture
    attempts = 0

    def bounded(world):
        nonlocal attempts
        attempts += 1
        assert attempts < 100, "no possible furniture layout"
        place(world)

    monkeypatch.setattr(HomeWorld, "_place_furniture", bounded)
    moved = home.rearranged(3)
    assert moved.stove != home.stove and moved.freezer != home.freezer
    assert moved.doors == home.doors and moved.locked_cupboards == {moved.cupboards[0]}
    occupied = {moved.stove, moved.freezer, *moved.cupboards}
    assert len(occupied) == cupboards + 2
    assert len(occupied & {home.stove, home.freezer}) == reused


def test_learns_two_ways_to_the_same_change():
    """A shut cupboard opens for anyone, a locked one only with a coin in the hand."""
    net, rng = ConsequenceNet(0), np.random.default_rng(0)

    def at(place, lid, holding):
        return Situation(place, place, "full" if holding else "free", "mild", lid, False, holding).facts()
    for _ in range(300):
        lid = str(rng.choice(["shut", "locked"]))
        holding = [None, "coin", "water", "bread"][rng.integers(4)]
        works = lid == "shut" or holding == "coin"
        net.learn(at(int(rng.integers(12)), lid, holding), "open", [("lid", "open")] if works else [])
    for place in range(12):
        assert net.predict(at(place, "shut", None), "open") == (("lid", "open"),)
        assert net.predict(at(place, "locked", "coin"), "open") == (("lid", "open"),)
        assert net.predict(at(place, "locked", "water"), "open") == ()


def test_copes_when_the_furniture_has_moved(model):
    home = HomeWorld.large(3)
    actor = Actor(model, home.copy(0), 3)
    actor.play(3000)
    warm = [g for g in all_wishes() if g.temperature]
    moved, rng, reached = home.rearranged(4), np.random.default_rng(0), []
    for i in range(50):
        goal = warm[rng.integers(len(warm))]
        world = moved.copy(i)
        world.new_day(goal)
        actor.move_to(world)
        reached.append(actor.pursue(goal, 80) is not None)
    assert np.mean(reached[25:]) >= 0.8
    assert actor.consequences.net.verify_dales_law()
