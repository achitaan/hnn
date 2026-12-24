"""Tests for planning with forecasts that can be wrong."""

import numpy as np
import pytest

from neurogenesis.brain.planning import Events, Planner
from neurogenesis.shared.experience import N_FELT, Moment
from neurogenesis.transformer import reasoning
from neurogenesis.transformer.reasoning import play_with_things, plans_for
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

STEPS = [("shaky", None), ("steady", None), ("use", "stove")]


class Stub:
    """Raises the first sensation: `shaky` only if it is just right by chance, `use` with the stove always, `steady` in two steps."""

    def __init__(self, sure=1.0):
        self.sure = sure

    def foresee(self, before, action, using=None):
        felt = before.felt.copy()
        if action == "shaky":
            felt[0] = 1.0 if abs(before.felt[1] - 0.5) < 0.02 else 0.0
        elif action == "steady":
            felt[0] = min(1.0, felt[0] + 0.45)
        elif using == "stove":
            felt[0] = 0.9
        return Moment(felt, before.facts), self.sure if action == "use" else 1.0


def hot(moment):
    return float(moment.felt[0]) - 0.7


@pytest.fixture
def now():
    felt = np.full(N_FELT, 0.5, np.float32)
    felt[0] = 0.0
    return Moment(felt, frozenset({("place", 3)}))


def test_prefers_the_plan_that_works_when_things_are_slightly_different(now):
    planner = Planner(Stub(), STEPS[:2])
    assert Planner(Stub(), STEPS[:2], times=1).best(now, hot).names == ("shaky",)
    assert planner.best(now, hot).names == ("steady", "steady")


def test_takes_the_shorter_of_equally_trusted_plans_and_tells_what_to_use(now):
    assert Planner(Stub(), STEPS).best(now, hot).steps == (("use", "stove"),)


def test_goes_by_how_sure_the_forecast_is(now):
    assert Planner(Stub(sure=0.3), STEPS).best(now, hot).names == ("steady", "steady")


def test_admits_when_there_is_no_way(now):
    assert Planner(Stub(), STEPS).best(now, lambda m: float(m.felt[5]) - 0.99) is None
    assert Planner(Stub(), []).best(now, hot) is None


def test_the_same_question_gets_the_same_plan_and_unsensed_stays_unknown(now):
    felt = now.felt.copy()
    felt[8:18] = np.nan
    seen = []

    def fits(moment):
        seen.append(moment)
        return hot(moment)
    first, again = (Planner(Stub(), STEPS, seed=4).rank(Moment(felt, now.facts), fits) for _ in range(2))
    assert first == again
    assert all(np.isnan(m.felt[8:18]).all() and m.facts == now.facts for m in seen)


def test_plans_from_what_the_brain_has_learned(monkeypatch):
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    play_with_things(model, 42)
    monkeypatch.setattr(reasoning, "happen", None)       # the rules of the world
    known = model.consequences
    assert Events(known).foresee(Moment(np.zeros(N_FELT, np.float32)), "unheard of")[1] == 0.0
    assert model.think_and_generate("how do i make the pillow hard ?").generated_text == "soak it, then cool it."
    from neurogenesis.transformer.reasoning_benchmark import real_state
    plans = plans_for(known, real_state("pillow"), lambda s: float(s["touch"][1]) - 0.62)
    assert plans[0].names == ("soak", "cool") and plans[0].trust > 0.5


def test_with_much_to_choose_from_most_long_plans_are_soon_left_out(now):
    many = [*STEPS[:2], *((f"useless {i}", None) for i in range(8))]
    planner, lived = Planner(Stub(), many), []
    foresee = planner.outcomes.foresee
    planner.outcomes.foresee = lambda *what: lived.append(what) or foresee(*what)
    assert planner.best(now, hot).names == ("steady", "steady")
    assert len(lived) < 0.5 * planner.times * len(many) * (1 + len(many))
