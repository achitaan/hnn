"""Tests for thinking through what happens to things."""

import numpy as np
import pytest

from neurogenesis.brain.consequences import FELT, Consequences
from neurogenesis.transformer.reasoning import play_with_things, things_played_with
from neurogenesis.transformer.reasoning_benchmark import RealWorld, build_questions, has, real_state
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.events import EVENTS, happen, happen_in_turn
from neurogenesis.world.sensory_world import CORE_CONCEPTS

SEED = 42


@pytest.fixture(scope="module")
def model():
    m = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    play_with_things(m, SEED)
    return m


def thing(**felt):
    state = {k: np.full(n, 0.2, dtype=np.float32) for k, n in FELT}
    state["touch"][:4] = [felt.get(k, 0.5) for k in ("temp", "hard", "rough", "moist")]
    return state


def test_events_follow_from_what_a_thing_is_like():
    pillow, water = real_state("pillow"), real_state("water")
    assert has(happen(pillow, "cool"), "hard") is False
    assert has(happen_in_turn(pillow, ("soak", "cool")), "hard") is True
    assert has(happen(water, "cool"), "hard") is True
    assert has(happen_in_turn(water, ("cool", "drop")), "sharp") is True
    assert has(happen(real_state("coin"), "drop"), "sharp") is False
    assert np.array_equal(pillow["touch"], real_state("pillow")["touch"])


def test_learns_a_consequence_that_depends_on_the_thing_and_applies_it_to_another():
    rng = np.random.default_rng(0)
    mind = Consequences(seed=1)
    assert mind.foresee(thing(), "cool")["touch"][1] == pytest.approx(0.5)  # nothing known, nothing expected
    lived = []
    for _ in range(40):
        moist = float(rng.choice([0.05, 0.95]))
        before = thing(temp=float(rng.uniform(0.3, 0.9)), hard=0.1, rough=float(rng.random()), moist=moist)
        lived.append((before, "cool", happen(before, "cool")))
    for again in range(6):
        for case in lived:
            mind.watch(*case, calm=0.7**again)
    wet, dry = (mind.foresee(thing(temp=0.6, hard=0.1, moist=m), "cool")["touch"] for m in (0.95, 0.05))
    assert wet[0] < 0.2 and dry[0] < 0.2
    assert wet[1] > 0.7 and dry[1] < 0.3
    assert mind.net.verify_dales_law()


def test_both_engines_agree(model):
    slow = Consequences(SEED, backend="python")
    slow.events = dict(model.consequences.events)
    slow.net.syn_weight[:] = model.consequences.net.syn_weight
    state = real_state("water")
    for event in EVENTS[:2]:
        a, b = model.consequences.foresee(state, event), slow.foresee(state, event)
        assert all(np.array_equal(a[k], b[k]) for k in a)


def test_answers_about_things_it_never_saw_anything_happen_to(model):
    others = [c for c in CORE_CONCEPTS if c not in things_played_with(SEED)]
    marks = {}
    for q in build_questions(others, SEED, per_kind=30):
        res = model.think_and_generate(q.prompt)
        assert res.simultaneous_count == 0
        marks.setdefault((q.kind, q.changed), []).append(q.right(res.generated_tokens))
    score = {k: np.mean(v) for k, v in marks.items()}
    assert score["if_1", True] >= 0.65 and score["if_1", False] >= 0.85
    assert score["if_2", True] >= 0.60 and score["if_2", False] >= 0.75
    assert score["choose", True] >= 0.80


def test_it_uses_what_it_learned_and_not_the_rules_of_the_world(model, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("looked up the answer")

    monkeypatch.setattr("neurogenesis.transformer.reasoning.happen", forbidden)
    res = model.think_and_generate("i soak the pillow . i cool it . is it hard ?")
    assert res.generated_text == "the pillow is hard." and res.imagined_events == ("soak", "cool")
    res = model.think_and_generate("i cool the water . i touch it .")
    assert "water" in res.generated_tokens and "hard" in res.generated_tokens
    assert model.think_and_generate("how do i make the pillow wet ?").generated_text == "soak it."
    assert model.think_and_generate("the water is hard now . why ?").generated_text == "cool it."


def test_other_prompts_are_answered_as_before(model):
    plain = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    assert plain.consequences is None
    for prompt in ("i see a red apple next to hot coffee . i bite the cold one .", "i see a bell . i drop it .",
                   "i see a cactus next to a pillow . is the first one safe ?"):
        assert model.think_and_generate(prompt).generated_text == plain.think_and_generate(prompt).generated_text


def test_what_it_learned_is_saved(model, tmp_path):
    model.save_checkpoint(tmp_path / "brain.npz")
    again = SpikingCorticalTransformer.load_checkpoint(tmp_path / "brain.npz")
    prompt = "i soak the pillow . i cool it . i touch it ."
    assert again.think_and_generate(prompt).generated_text == model.think_and_generate(prompt).generated_text


def test_real_world_answers_nearly_all_questions(model):
    """The questions are fair: whoever knows the events and the objects gets them right."""
    learned = model.consequences
    model.consequences = RealWorld(SEED)
    model.consequences.events = dict(learned.events)
    try:
        qs = [q for q in build_questions(CORE_CONCEPTS, SEED, per_kind=30) if q.kind.startswith(("if", "choose"))]
        assert np.mean([q.right(model.think_and_generate(q.prompt).generated_tokens) for q in qs]) >= 0.85
    finally:
        model.consequences = learned
