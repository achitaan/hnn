from pathlib import Path

import numpy as np
import pytest

from neurogenesis.transformer.noisy_senses_benchmark import (
    CONDITIONS,
    ask_from_senses,
    notice_odd_temperature,
    sense_object,
)
from neurogenesis.transformer.fair_benchmark import build_fair_questions
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"
SCENE = "i see an object next to another object . i touch the first one ."


@pytest.fixture(scope="module")
def model():
    return SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)


def test_conditions_degrade_only_what_they_say():
    world = EmbodiedWorld(seed=1)
    rng = np.random.default_rng(1)
    assert set(sense_object(world, "apple", CONDITIONS["sight_only"], rng)) == {"image"}
    assert set(sense_object(world, "apple", CONDITIONS["in_the_dark"], rng)) == {"touch", "taste", "sound"}
    assert len(sense_object(world, "apple", CONDITIONS["noisy_one_lost"], rng)) == 3


def test_recognises_objects_from_very_noisy_senses(model):
    questions = build_fair_questions(3, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1)
    assert ask_from_senses(model, questions, CONDITIONS["very_noisy"], 3)["right_object"] >= 0.75


def test_surprising_sensation_overrules_memory(model):
    result = notice_odd_temperature(model, seed=3, tries=1)
    assert result["right_object"] >= 0.9
    assert result["noticed"] >= 0.4


def test_missing_senses_do_not_break(model):
    world = EmbodiedWorld(seed=2)
    felt = {"touch": world.sample("rock").touch, "taste": None}
    assert model.think_and_generate(SCENE, raw_stimuli={0: felt, 1: {}}).generated_text


def test_newly_taught_object_is_recognised_from_noisy_senses():
    model = SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)
    world = EmbodiedWorld(seed=4)
    rng = np.random.default_rng(4)
    stimuli = {
        0: sense_object(world, "soup", CONDITIONS["noisy"], rng),
        1: sense_object(world, "rock", CONDITIONS["noisy"], rng),
    }
    assert "soup" not in model.think_and_generate(SCENE, raw_stimuli=stimuli).generated_tokens
    model.teach_concept_online("soup", n_exposures=6)
    assert "soup" in model.think_and_generate(SCENE, raw_stimuli=stimuli).generated_tokens
