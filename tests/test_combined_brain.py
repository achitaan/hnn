"""Tests for improvements that have to work together: learned words, told descriptions, live senses."""

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer import fair_benchmark
from neurogenesis.transformer.curriculum import hear_episodes
from neurogenesis.transformer.episodes import ReasoningEpisode, format_grounded_response
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import EmbodiedWorld


def test_untold_benchmark_keeps_learned_word_meanings(monkeypatch):
    model = SpikingCorticalTransformer(
        sensory_brain=NeuroGenesisBrain.load("checkpoints/stage_6.npz"), seed=5, learned_attention=True
    )
    words = model.cortex.groups["HEARD_WORD->MEANING"].slice
    model.heard_words = {"hot": 0}
    model.cortex.syn_weight[words] = np.linspace(0.0, 1.0, words.stop - words.start)
    learners = []
    monkeypatch.setattr(fair_benchmark, "hear_episodes", lambda learner, episodes: learners.append(learner))
    monkeypatch.setattr(SpikingCorticalTransformer, "consolidate_sleep", lambda *a, **k: None)
    monkeypatch.setattr(fair_benchmark, "ask", lambda learner, questions: {"n": len(questions)})
    fair_benchmark.describe_untold(model, seed=1, folds=2)
    assert len(learners) == 2
    for learner in learners:
        assert learner.heard_words == {"hot": 0} and learner.heard_words is not model.heard_words
        assert np.array_equal(learner.cortex.syn_weight[words], model.cortex.syn_weight[words])


def test_told_words_are_recalled_for_a_recognised_object_unless_it_feels_surprising():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    attrs = ("cold", "hard")
    told = ReasoningEpisode(
        episode_id="told", category="test", prompt="i see a apple . i touch it .",
        target_response=format_grounded_response("apple", "touch_feel", attrs), scene_entities=("apple",),
        target_slot=0, target_noun="apple", action_mode="touch_feel", expected_attrs=attrs, primary_head="position",
    )
    hear_episodes(model, [told] * 3)
    scene = "i see an object next to another object . i touch the first one ."
    world, rng = EmbodiedWorld(seed=2), np.random.default_rng(2)
    stimuli = {i: sense_object(world, c, CONDITIONS["noisy"], rng) for i, c in enumerate(("apple", "rock"))}

    res = model.think_and_generate(scene, raw_stimuli=stimuli)
    assert "apple" in res.generated_tokens
    assert res.description_recalled and res.thought_attributes == list(attrs)
    assert res.simultaneous_count == 0

    # The same apple, but hot. Sensor noise can hide the surprise, so look at several scenes.
    noticed = 0
    for seed in range(2, 14):
        world, rng = EmbodiedWorld(seed=seed), np.random.default_rng(seed)
        stimuli = {i: sense_object(world, c, CONDITIONS["noisy"], rng) for i, c in enumerate(("apple", "rock"))}
        stimuli[0]["touch"][0] = 0.97
        res = model.think_and_generate(scene, raw_stimuli=stimuli)
        noticed += "apple" in res.generated_tokens and not res.description_recalled and "hot" in res.thought_attributes
    assert noticed >= 10


def test_words_heard_about_a_new_object_are_recalled_when_it_is_only_sensed():
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    model.teach_concept_online("glass", descriptions=["it feels cold and smooth"])
    world, rng = EmbodiedWorld(seed=2), np.random.default_rng(2)
    stimuli = {i: sense_object(world, c, CONDITIONS["noisy"], rng) for i, c in enumerate(("glass", "rock"))}
    res = model.think_and_generate("i see an object next to another object . i touch the first one .", raw_stimuli=stimuli)
    assert "glass" in res.generated_tokens
    assert res.description_recalled and res.thought_attributes == ["cold", "smooth"]
    assert res.simultaneous_count == 0
