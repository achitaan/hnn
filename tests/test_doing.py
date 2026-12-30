"""Watching somebody at home, and doing what the verb said."""

from pathlib import Path

import numpy as np
import pytest

from neurogenesis.benchmarks.doing_benchmark import GOALS, Trial, by_wish
from neurogenesis.brain.acting import HAND, Situation
from neurogenesis.brain.doing import Doer
from neurogenesis.conversation.verb_learning import VerbLearner
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.home_people import DOINGS, FACT_OF, PLACES, SAFE_THINGS, Person, is_done
from neurogenesis.world.home_world import COIN, HomeWorld
from neurogenesis.world.verb_world import VERBS, Scene, VerbWorld

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"


@pytest.fixture(scope="module")
def life():
    model, home, world = SpikingCorticalTransformer.load_checkpoint(CHECKPOINT), HomeWorld(1), VerbWorld(1)
    doer = Doer(model, home.copy(5), 1)
    doer.play(600)
    doer.learning = False
    verbs = VerbLearner(model, 1)
    verbs.nouns |= set(PLACES)
    verbs.first_lessons([(world.scene(v, v, alone=True), v) for _ in range(8) for v in map(str, world.rng.permutation(list(VERBS)))])
    person = Person(home, world, 1)
    for _ in range(6):
        for what, word in (("heat", "gorp"), ("bring", "blick"), ("taste", "zup")):
            a = person.afternoon(what, word)
            only = a.doings[a.about]
            verbs.hear(Scene(a.words, [only.happening], 0, person.name))
    return home, doer, verbs


def test_the_person_does_what_is_said():
    home, world = HomeWorld(2), VerbWorld(2)
    person = Person(home, world, 2)
    for what in DOINGS:
        a = person.afternoon(what, "gorp")
        assert a.doings[a.about].what == what and len(a.doings) == 3
        assert "gorp" in a.words and "?" not in a.words
        assert all(s in {*FACT_OF, "acts", "moves", "is_end", "is_place"} for d in a.doings for p in d.happening.who for s in p.seen)


def test_the_person_can_demonstrate_a_fetch_from_a_locked_cupboard():
    person = Person(HomeWorld.large(7), VerbWorld(7), 7)
    home = person.home
    thing = next(i for i, name in enumerate(home.things) if name != COIN and name in SAFE_THINGS)
    home.where[thing], home.inside[thing] = home.cupboards[0], True
    assert home.where[thing] in home.locked_cupboards
    demonstration = person.do("fetch", thing, None)
    assert home.held == thing
    assert ("grab", False) in demonstration.steps  # the key
    assert demonstration.steps[-1] == ("grab", True)


def test_an_object_away_from_the_agent_is_not_here():
    wish = {"thing": "here"}
    s = Situation(0, 1, "free", "mild", None, False)
    assert not Doer._holds(wish, s)
    assert not Doer._holds(wish, s._replace(where=HAND))
    assert Doer._holds(wish, s._replace(where=0))


def test_a_demonstration_requires_more_than_one_thing():
    person = Person(HomeWorld(3, things_per_day=1), VerbWorld(3), 3)
    with pytest.raises(ValueError, match="two things"):
        person.afternoon("heat", "gorp")


def test_the_verb_becomes_a_wish(life):
    home, doer, verbs = life
    thing, wish = doer.understand("gorp the lemon .".split(), verbs)
    assert thing == "lemon" and wish["warmth"] == "hot"
    thing, wish = doer.understand("blick the lemon to the freezer .".split(), verbs)
    assert thing == "lemon" and wish["room"] == (home.freezer,)       # it may have been watched with the stove
    assert doer.understand("zup the lemon .".split(), verbs)[1]["sensed"] == "taste"
    assert doer.understand("the lemon .".split(), verbs) == (None, {})


def test_carries_out_what_it_wants(life):
    home, doer, _ = life
    done = []
    for i, what in enumerate(("fetch", "heat", "open", "bring", "taste") * 3):
        trial = Trial(home, what, 50 + i)
        assert not is_done(trial.world, what, trial.thing, trial.place)
        doer.move_to(trial.world)
        done.append(by_wish(trial, doer, trial.name, GOALS[what](trial.world, trial.place)))
    assert np.mean(done) > 0.6


def test_without_a_wish_it_does_nothing(life):
    _, doer, _ = life
    assert doer.carry_out("lemon", {})[0] == 0


def test_one_condition_cannot_teach_the_next_what_was_tried(life):
    home, trained, _ = life
    initial = trained.tried.copy()
    trial = Trial(home, "heat", 172)
    first, actor = trial.ready(trained)
    outcome = actor.carry_out(first.name, GOALS["heat"](first.world, first.place))
    again, other = trial.ready(trained)
    assert len(actor.diary) > 0 and not other.diary
    assert actor.tried != initial
    assert trained.tried == other.tried == initial
    assert actor.map is not other.map and actor.hunches is not other.hunches
    assert other.carry_out(again.name, GOALS["heat"](again.world, again.place)) == outcome
