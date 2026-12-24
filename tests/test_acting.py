"""Acting towards goals: learning what actions do by trying, and imagining ways to a goal."""

from pathlib import Path

import numpy as np
import pytest

from neurogenesis.brain.acting import FACTS, HAND, Actor, ConsequenceNet, Situation, SituationMap
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.home_world import ACTIONS, N_PLACES, Goal, HomeWorld, all_goals, split_goals

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"


def facts(place, thing, warmth="mild"):
    where = {"held": HAND, "here": place, "away": None}[thing]
    return Situation(place, where, "full" if thing == "held" else "free", warmth, "none", False).facts()


def teach(net, trials, rng):
    """Heating works in room 1, with the thing in the hand, nine times in ten."""
    for _ in range(trials):
        f = facts(int(rng.integers(N_PLACES)), str(rng.choice(["held", "here", "away"])), str(rng.choice(["cold", "mild"])))
        works = {("place", 1), ("thing", "held")} <= f and rng.random() < 0.9
        net.learn(f, "use", [("warmth", "hot")] if works else [])


def test_learns_what_an_action_needs():
    net = ConsequenceNet(0)
    teach(net, 400, np.random.default_rng(0))
    for thing in ("held", "here", "away"):
        for place in range(N_PLACES):
            for warmth in ("cold", "mild"):
                expected = (("warmth", "hot"),) if (thing, place) == ("held", 1) else ()
                assert net.predict(facts(place, thing, warmth), "use") == expected
    assert net.predict(facts(1, "held"), "taste") == ()
    assert net.net.verify_dales_law()


def test_an_early_failure_does_not_silence_for_good():
    net = ConsequenceNet(0)
    f = facts(1, "held")
    net.learn(f, "use", [("warmth", "hot")])
    for _ in range(3):
        net.learn(f, "use", [])
    assert net.predict(f, "use") == ()
    for _ in range(10):
        net.learn(f, "use", [("warmth", "hot")])
    assert net.predict(f, "use") == (("warmth", "hot"),)


def test_a_hunch_ignores_only_what_says_little():
    net = ConsequenceNet(0)
    rng = np.random.default_rng(0)
    for _ in range(200):          # nearly everything is mild, and heating was only seen on mild things
        f = facts(int(rng.integers(N_PLACES)), str(rng.choice(["held", "here", "away"])))
        net.learn(f, "use", [("warmth", "hot")] if {("place", 1), ("thing", "held")} <= f else [])
    cold = facts(1, "held", "cold")
    assert net.predict(cold, "use") == ()
    assert net.predict(cold, "use", hunch=True) == (("warmth", "hot"),)
    assert net.predict(facts(2, "held"), "use", hunch=True) == ()


def test_the_wave_finds_the_shortest_way():
    def at(p):
        return Situation(p, None, "free", "mild", "none", False)
    ways = SituationMap()
    for a, action, b in ((0, "east", 1), (1, "east", 2), (2, "east", 3), (0, "south", 4), (4, "east", 3)):
        ways.add(at(a), action, at(b))
    action, far = ways.first_step(at(0), lambda s: s.place == 3)
    assert action == "south"
    assert ways.first_step(at(2), lambda s: s.place == 3)[1] < far
    assert ways.first_step(at(3), lambda s: s.place == 0) is None


def test_the_home_plays_fair():
    for seed in range(8):
        home = HomeWorld(seed)
        assert all(home.route(0, p) or p == 0 for p in range(N_PLACES))
        practise, rest = split_goals(seed)
        assert not set(practise) & set(rest) and set(practise) | set(rest) == set(all_goals())
    home = HomeWorld(3)
    a, b = home.copy(5), home.copy(5)
    for world in (a, b):
        world.new_day(Goal("taste", ("wet",), "cold"))
    assert (a.things, a.where, a.place) == (b.things, b.where, b.place)
    hidden = [i for i, inside in enumerate(a.inside) if inside]
    if hidden:
        a.place = a.where[hidden[0]]
        with pytest.raises(ValueError):
            a.glance(hidden[0])


def test_reaches_goals_it_never_practised():
    model = SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)
    home = HomeWorld(11)
    actor = Actor(model, home.copy(0), 11)
    actor.play(800)
    actor.learning = False
    weights = actor.consequences.net.syn_weight.copy()
    reached = {"actor": [], "random": []}
    rng = np.random.default_rng(0)
    for i, goal in enumerate(all_goals()):
        world = home.copy(100 + i)
        world.new_day(goal)
        actor.move_to(world)
        reached["actor"].append(actor.pursue(goal) is not None)
        world = home.copy(100 + i)
        world.new_day(goal)
        reached["random"].append(any(
            world.act(str(rng.choice(ACTIONS)), int(rng.choice(world.in_view())) if world.in_view() else None).satisfied
            for _ in range(40)
        ))
    assert np.mean(reached["actor"]) >= 0.8
    assert np.mean(reached["random"]) <= 0.4
    assert np.array_equal(weights, actor.consequences.net.syn_weight)
    assert actor.consequences.net.verify_dales_law()
