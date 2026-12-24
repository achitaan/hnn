"""Tests for reaching for a tool in the middle of a conversation."""

import numpy as np
import pytest

from neurogenesis.training.tool_practice import ask, bench_with, raise_tool_user
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.tool_benchmark import a_copy
from neurogenesis.transformer.tool_talk import ToolTalk
from neurogenesis.transformer.tool_talk_benchmark import ACTS, SCENE, ByRule, a_scene, practise_talking
from neurogenesis.world.sensory_world import EmbodiedWorld
from neurogenesis.world.workbench import TOOLS, Workbench

SEED = 3


@pytest.fixture(scope="module")
def raised():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    bench = Workbench(SEED)
    return model, raise_tool_user(model.sensory_brain, bench, SEED, questions=600), bench, EmbodiedWorld(SEED)


def scene(raised, condition, odd, seed=0, kinds=("apple", "wood")):
    rng = np.random.default_rng(seed)
    things, sensed = a_scene(raised[3], rng, condition, odd, kinds)
    return things, sensed, bench_with(raised[2], TOOLS, things, rng)


def test_a_known_thing_that_feels_odd_is_described_not_asked_about(raised):
    model, user, *_ = raised
    things, sensed, _ = scene(raised, "clear", ["touch", None])
    assert model.think_turn(f"{SCENE} i touch the first one .", raw_stimuli=sensed, reset=True).asked
    talk = ToolTalk(model, user, SEED)
    talk.turn(SCENE, sensed)
    said = talk.turn(ACTS["touch"].format("first"))
    assert not said.thought.asked and {things[0].kind, "hot"} <= set(said.thought.generated_tokens)


def test_a_new_thing_is_still_asked_about(raised):
    talk = ToolTalk(raised[0], raised[1], SEED)
    _, sensed, _ = scene(raised, "clear", [None, None], kinds=("soup", "feather"))
    talk.turn(SCENE, sensed)
    assert talk.turn(ACTS["touch"].format("first")).thought.asked


def test_a_reading_is_remembered_and_leaves_the_conversation_intact(raised):
    talk = ByRule(raised[0], raised[1], SEED)
    things, sensed, tools = scene(raised, "clear", ["touch", None])
    before = sensed[0]["touch"].copy()
    talk.turn(SCENE, sensed, tools)
    first = talk.turn(ACTS["touch"].format("first"), bench=tools)
    again = talk.turn("i touch it .", bench=tools)
    assert (first.tool, again.tool) == ("thermometer", None)
    assert first.slot == again.slot == 0 and again.text == first.text
    assert first.thought.attention_trace["turn_index"] + 1 == again.thought.attention_trace["turn_index"]
    assert np.array_equal(sensed[0]["touch"], before)
    assert first.simultaneous_count == again.simultaneous_count == 0


def test_comparing_in_a_conversation_sets_what_it_means(raised):
    talk = ToolTalk(raised[0], raised[1], SEED)
    _, sensed, tools = scene(raised, "clear", [None, "touch"], kinds=("apple", "ice"))
    talk.turn(SCENE, sensed, tools)
    hotter = talk.turn("which one is hotter ?", bench=tools)
    then = talk.turn("i touch it .", bench=tools)
    assert hotter.thought is None and hotter.text == f"the {('first', 'second')[hotter.slot]} one is hotter ."
    assert then.slot == hotter.slot


def test_it_learns_to_check_only_when_that_helps(raised, tmp_path):
    model, user, bench, world = raised
    talk = ToolTalk(model, user, SEED)
    practise_talking(talk, bench, world, SEED, scenes=300)
    used = {"look": 0, "clear": 0}
    for i in range(12):
        _, sensed, tools = scene(raised, "clear", [None, None], seed=i, kinds=("apple", "wood", "rock", "mint"))
        talk.turn(SCENE, sensed, tools)
        used["look"] += talk.turn(ACTS["look"].format("first"), bench=tools).tool is not None
        used["clear"] += talk.turn(ACTS["touch"].format("first"), bench=tools).tool is not None
    assert used["look"] <= 3 and used["clear"] <= 4
    assert talk.values.net.verify_dales_law()

    talk.save(tmp_path / "talk.npz")
    again = ToolTalk.load(tmp_path / "talk.npz", model, user)
    _, sensed, tools = scene(raised, "noisy", ["touch", None])
    hopes = []
    for t in (talk, again):
        t.turn(SCENE, sensed)
        checks, _ = t._weigh(model.think_turn(ACTS["touch"].format("first")), tools)
        hopes.append([(c.tool, c.hope_leaving, c.hope_fetching) for c in checks])
    assert hopes[0] and hopes[0] == hopes[1]


def test_unsure_senses_do_not_make_a_good_tool_seem_useless(raised):
    _, user, bench, _ = raised
    user, rng = a_copy(user), np.random.default_rng(SEED)
    quality = user.understand("hotter")[1]
    before = abs(user.tells("thermometer")[quality])
    for _ in range(150):
        ask(user, bench, "hotter", TOOLS, rng, only=["thermometer"])
    assert abs(user.tells("thermometer")[quality]) > before - 0.12
