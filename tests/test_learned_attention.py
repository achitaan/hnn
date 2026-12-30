"""The brain can learn what the words of a question do, from pointing alone."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.transformer.curriculum import teach_words
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import choose_objects
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.word_learning import ALL_KINDS, FIRST_KINDS_MIX, build_word_lessons

CKPT = "checkpoints/stage_6.npz"


def _new_brain():
    return SpikingCorticalTransformer(NeuroGenesisBrain.load(CKPT), seed=42, learned_attention=True)


@pytest.fixture(scope="module")
def taught():
    train = build_reasoning_datasets(seed=42)["train"]
    model = _new_brain()
    lessons = build_word_lessons(train, 6000, 42, FIRST_KINDS_MIX) + build_word_lessons(train, 3000, 43)
    assert teach_words(model, lessons, first_words=6000) == 0  # simultaneous spikes
    return model


def test_choice_is_at_chance_before_lessons_and_learned_after(taught):
    before, after = choose_objects(_new_brain(), 42, per_kind=40), choose_objects(taught, 42, per_kind=40)
    assert np.mean([before[k] for k in ALL_KINDS]) < 0.55
    assert np.mean([after[k] for k in ALL_KINDS]) > 0.85
    assert before["act"] < 0.3 and after["act"] > 0.95
    assert after["new_phrasing_act"] > 0.95 and after["new_phrasing_object"] > 0.85
    assert taught.cortex.verify_dales_law()


def test_erasing_the_learned_synapses_erases_the_ability(taught):
    group = taught.cortex.groups["HEARD_WORD->MEANING"].slice
    saved = taught.cortex.syn_weight[group].copy()
    taught.cortex.syn_weight[group] = 0.15
    erased = choose_objects(taught, 42, per_kind=20)
    taught.cortex.syn_weight[group] = saved
    assert np.mean(list(erased.values())) < 0.55


def test_words_survive_saving(taught, tmp_path):
    taught.save_checkpoint(tmp_path / "m.npz")
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "m.npz")
    words = list(taught.heard_words)
    assert loaded.hear(words) == taught.hear(words)
    assert ("hot", "hot") in loaded.hear(words)
    assert ("bite", "taste_bite") in loaded.hear(words)


def test_resume_word_lessons_preserves_plasticity(tmp_path):
    # The original checkpoint predates saved random states. Start it once,
    # then compare an uninterrupted series of pointing lessons with a restart.
    from neurogenesis.transformer.operations_benchmark import INVENTED

    brain = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    settled = frozenset(w for w, _ in brain.hear(list(brain.heard_words)))
    train = build_reasoning_datasets(seed=1)["train"]
    lessons = build_word_lessons(train, 24, 3, kinds=("relation",), relation_phrases=INVENTED)
    for lesson in lessons[:8]:
        assert brain.learn_words(lesson, brain.WORD_LR, settled) == 0
    path = tmp_path / "learner.npz"
    brain.save_checkpoint(path)
    resumed = SpikingCorticalTransformer.load_checkpoint(path)
    for model in (brain, resumed):
        for lesson in lessons[8:]:
            assert model.learn_words(lesson, model.WORD_LR, settled) == 0
        assert model.cortex.verify_dales_law()
    np.testing.assert_array_equal(resumed.cortex.syn_weight, brain.cortex.syn_weight)
    assert resumed.hear(["wug", "blick"]) == brain.hear(["wug", "blick"])


def test_unknown_words_mean_nothing(taught):
    assert taught.hear(["zorp"]) == []


def test_lessons_and_test_questions_never_share_the_tested_pairs():
    train = build_reasoning_datasets(seed=42)["train"]
    seen = {frozenset(p) for ls in build_word_lessons(train, 700, 42) for p in zip(ls.scene, ls.scene[1:])}
    for q in build_word_lessons(train, 140, 42, held_out=True):
        target = q.scene[q.target_slot]
        assert all(frozenset((target, c)) not in seen for c in q.scene if c != target)


def test_quality_with_negation_picks_the_right_one_in_the_wired_brain():
    # Two query volleys used to add up and silence every object.
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    res = model.think_and_generate("i see a chili , a water , a flower . i touch the drier not round one .")
    assert res.attended_entity == "chili"


def test_wired_brain_refuses_word_lessons():
    model = SpikingCorticalTransformer(NeuroGenesisBrain.load(CKPT), seed=42)
    lesson = build_word_lessons(build_reasoning_datasets(seed=42)["train"], 1, 42)[0]
    with pytest.raises(ValueError):
        model.learn_words(lesson, 0.05)
