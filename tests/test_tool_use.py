"""Tests for finding out what tools are for and choosing when to use them."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.tool_use import ToolUser
from neurogenesis.training.tool_practice import ask, hear_words, play_with, raise_tool_user
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.tool_benchmark import a_copy, after_breaking, quiz
from neurogenesis.world.sensory_world import EmbodiedWorld
from neurogenesis.world.workbench import MOST, NEW_TOOLS, NEW_WORDS, TOOLS, WORDS, Workbench

SEED = 11


@pytest.fixture(scope="module")
def grown():
    world, brain = Workbench(SEED), NeuroGenesisBrain(seed=SEED)
    return raise_tool_user(brain, world, SEED, questions=1000), world


def test_dials_follow_what_they_measure_and_the_toy_nothing():
    world, rng = Workbench(3), np.random.default_rng(3)
    things = [world.thing(rng) for _ in range(60)]
    assert all(1 <= t.number <= MOST and t.picture.shape == (48, 48, 3) for t in things)
    for tool, measured in TOOLS.items():
        shown = [world.use(tool, t, rng) for t in things]
        if measured:
            assert abs(np.corrcoef(shown, [t.really(*measured) for t in things])[0, 1]) > 0.9
        else:
            assert abs(np.corrcoef(shown, [t.touch[0] for t in things])[0, 1]) < 0.5


def test_playing_shows_what_each_tool_is_for(grown):
    user, world = grown
    for tool, word in (("thermometer", "hotter"), ("scales", "heavier"), ("sound_meter", "louder"), ("counter", "more")):
        assert user.tool_for(word, TOOLS) == tool
        assert abs(user.tells(tool)[user.understand(word)[1]]) > 0.7
    dial = world.dials["thermometer"]
    cold, hot = (user.imagine("thermometer", shown) for shown in (dial.lowest, dial.highest))
    assert cold[0] == hot[0] == 0 and cold[1] < 0.15 and hot[1] > 0.85
    assert np.abs(user.tells("toy")).max() < 0.6


def test_tools_help_and_are_left_alone_when_they_do_not(grown):
    user, world = grown
    measurable = ("hotter", "lighter", "louder", "fewer")
    alone = quiz(user, world, measurable, TOOLS, SEED, 200, "senses")
    helped = quiz(user, world, measurable, TOOLS, SEED, 200)
    assert helped["right"] > alone["right"] + 0.03
    assert helped["used_fitting_tool"] > 0.95 * helped["used_tool"]
    assert helped["used_when_unclear"] > helped["used_when_clear"] + 0.3
    assert quiz(user, world, ("rougher", "sweeter"), TOOLS, SEED, 200)["used_tool"] < 0.2


def test_new_words_and_new_tools_need_no_practice(grown):
    user, world = a_copy(grown[0]), grown[1]
    rng = np.random.default_rng(5)
    hear_words(user, world, list(NEW_WORDS), rng)
    assert user.tool_for("warmer", TOOLS) == "thermometer"
    play_with(user, world, NEW_TOOLS, rng)
    asked = quiz(user, world, ("harder", "softer"), {**TOOLS, **NEW_TOOLS}, SEED, 150)
    assert asked["used_fitting_tool"] > max(0.1, 0.8 * asked["used_tool"])


def test_a_broken_tool_is_given_up(grown):
    assert after_breaking(*grown, SEED)["used_in_last_half"] < 0.2


def test_spikes_stay_sequential_and_excitatory(grown):
    user, world = grown
    choice, _ = ask(user, world, "hotter", TOOLS, np.random.default_rng(1))
    assert choice.simultaneous_count == 0 and user.net.verify_dales_law()
    assert choice.sentence.endswith("one is hotter .")


def test_unknown_words_are_not_guessed(grown):
    user, world = grown
    with pytest.raises(ValueError):
        user.understand("which one is prettier ?")


def test_what_was_learned_survives_saving(grown, tmp_path):
    user, world = grown
    user.save(tmp_path / "tools.npz")
    again = ToolUser.load(tmp_path / "tools.npz", user.brain)
    for i, word in enumerate(WORDS):
        a, b = (ask(u, world, word, TOOLS, np.random.default_rng(i))[0] for u in (a_copy(user), a_copy(again)))
        assert (a.tool, a.answer, a.hopes) == (b.tool, b.answer, b.hopes)


def test_speech_trusts_a_dial_more_than_a_noisy_hand(grown):
    user, world = grown
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    senses, rng = EmbodiedWorld(4), np.random.default_rng(4)
    heard = {"hand": 0, "tool": 0}
    for name in ("lemon", "banana", "rock", "water", "coin", "wood"):
        thing = world.thing(rng, name)
        thing.touch[0] = 0.97
        felt, other = (sense_object(senses, n, CONDITIONS["very_noisy"], rng) for n in (name, "bread"))
        felt["touch"][0] = 0.75     # what the noisy hand makes of it
        read = user.with_reading(felt, "thermometer", world.use("thermometer", thing, rng))
        assert read["measured"] == {"touch": (0,)} and felt["touch"][0] == 0.75
        for how, first in (("hand", felt), ("tool", read)):
            res = model.think_and_generate(
                "i see an object next to another object . i touch the first one .", raw_stimuli={0: first, 1: other})
            heard[how] += "hot" in res.generated_tokens
    assert heard["tool"] >= 5 > heard["hand"]
