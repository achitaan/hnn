"""Tests for saying "I do not know this", asking, and learning from the answer."""

import copy
from pathlib import Path

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.exploration import Explorer
from neurogenesis.transformer.curriculum import pretrain_neurogenesis_gpt
from neurogenesis.transformer.spiking_transformer import QUESTION, SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS, EmbodiedWorld


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("brain")
    return pretrain_neurogenesis_gpt(
        checkpoint_dir=str(folder), seed=5, reuse_sensory_checkpoint=False, verbose=False
    )["model"]


@pytest.fixture
def model(trained):
    return copy.deepcopy(trained)


def twice(name, seed=5, senses=("image", "touch", "taste", "sound")):
    world, rng = EmbodiedWorld(seed=seed), np.random.default_rng(seed)
    first, second = ({s: getattr(world.sample(name, rng=rng), s) for s in senses} for _ in range(2))
    return {**first, "again": second}


def test_it_asks_about_new_objects_and_answers_about_known_ones(model):
    for name in NOVEL_CONCEPTS:
        res = model.think_and_generate("what is it ?", raw_stimuli={0: twice(name)})
        assert res.asked and res.generated_text == QUESTION
        assert not set(res.generated_tokens) & set(CORE_CONCEPTS)
        assert res.simultaneous_count == 0
    answers = [model.think_and_generate("i touch it .", raw_stimuli={0: twice(n)}) for n in CORE_CONCEPTS]
    assert sum(r.asked for r in answers) <= 1
    assert sum(n in r.generated_tokens for r, n in zip(answers, CORE_CONCEPTS)) >= 22


def test_it_learns_the_answer_and_keeps_talking_about_the_object(model):
    new = NOVEL_CONCEPTS[0]
    assert model.think_turn("what is it ?", raw_stimuli={0: twice(new)}, reset=True).asked
    learned = model.hear_answer(f"it is a {new} . it feels cold and hard .")
    assert learned["word"] == new
    assert model.sensory_brain.net.verify_dales_law() and model.cortex.verify_dales_law()

    follow_up = model.think_turn("now i touch it .")
    assert not follow_up.asked and new in follow_up.generated_tokens
    assert {"cold", "hard"} <= set(follow_up.generated_tokens)

    met_again = model.think_and_generate("i look at it .", raw_stimuli={0: twice(new, seed=6)})
    assert not met_again.asked and new in met_again.generated_tokens


def test_the_answer_is_learned_from_what_was_sensed_not_from_a_perfect_example(model):
    new, stimulus = NOVEL_CONCEPTS[0], twice(NOVEL_CONCEPTS[0], senses=("image", "touch"))
    model.think_and_generate("what is it ?", raw_stimuli={0: stimulus})
    model.hear_answer(f"this is called a {new}")
    memories = [m for m in model.sensory_brain.episodic_buffer if m["concept"] == new]
    assert memories and all(m["taste"] is None and m["sound"] is None for m in memories)
    assert {m["touch"].tobytes() for m in memories} == {stimulus["touch"].tobytes(), stimulus["again"]["touch"].tobytes()}


def test_answers_without_a_question_or_a_name_are_refused(model):
    with pytest.raises(ValueError, match="not asked"):
        model.hear_answer("it is a soup .")
    model.think_and_generate("what is it ?", raw_stimuli={0: twice(NOVEL_CONCEPTS[0])})
    before = dict(model.sensory_brain.noun_word_to_slot)
    for answer in ("", "look !", "it is cold .", "it feels cold ."):
        with pytest.raises(ValueError, match="no name"):
            model.hear_answer(answer)
    assert model.sensory_brain.noun_word_to_slot == before


def test_it_does_not_ask_without_a_second_take_or_without_memories(model):
    single = twice(NOVEL_CONCEPTS[0])
    single.pop("again")
    assert not model.think_and_generate("what is it ?", raw_stimuli={0: single}).asked
    model.sensory_brain.episodic_buffer.clear()
    assert not model.think_and_generate("what is it ?", raw_stimuli={0: twice(NOVEL_CONCEPTS[0])}).asked


def test_a_saved_brain_keeps_its_memories_and_still_asks(model, tmp_path):
    model.save_checkpoint(tmp_path / "gpt.npz")
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "gpt.npz")
    old, new = model.sensory_brain.episodic_buffer, loaded.sensory_brain.episodic_buffer
    assert len(old) == len(new) > 0
    for a, b in zip(old, new):
        assert a["concept"] == b["concept"] and a["words"] == b["words"]
        for s in ("image", "touch", "taste", "sound"):
            assert (a[s] is None and b[s] is None) or np.array_equal(a[s], b[s])
    assert loaded.think_and_generate("what is it ?", raw_stimuli={0: twice(NOVEL_CONCEPTS[0])}).asked


def test_the_committed_brain_asks_about_new_objects_only():
    brain = SpikingCorticalTransformer.load_checkpoint(Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz")
    asked = {n: brain.think_and_generate("what is it ?", raw_stimuli={0: twice(n)}).asked for n in (*CORE_CONCEPTS, *NOVEL_CONCEPTS)}
    assert all(asked[n] for n in NOVEL_CONCEPTS)
    assert sum(asked[n] for n in CORE_CONCEPTS) <= 1


def test_partial_memories_survive_saving(tmp_path):
    brain, world = NeuroGenesisBrain(seed=5), EmbodiedWorld(seed=5)
    for name in ("apple", "apple", "rock", "rock"):
        for stage in (2, 4):
            brain.experience(world.sample(name), stage_id=stage)
    loaded = NeuroGenesisBrain.load(brain.save(tmp_path / "b.npz"))
    assert [m["taste"] is None for m in loaded.episodic_buffer] == [m["taste"] is None for m in brain.episodic_buffer]
    assert any(m["taste"] is None for m in loaded.episodic_buffer)


def test_looks_are_remembered_for_old_and_new_objects(model):
    world, rng = EmbodiedWorld(seed=5), np.random.default_rng(5)
    explorer = Explorer(model.sensory_brain, rng)
    glances = lambda n: [{"image": world.sample(n, rng=rng).image} for _ in range(2)]
    assert explorer.name(glances(NOVEL_CONCEPTS[0])) is None
    for name in NOVEL_CONCEPTS:
        for sense in ("touch", "taste", "sound"):
            explorer.explore(world.sample(name, rng=rng), sense)
    everything = [*CORE_CONCEPTS, *NOVEL_CONCEPTS]
    assert np.mean([explorer.name(glances(n)) == n for n in everything]) >= 0.9


def test_names_learned_by_exploring_are_said_also_after_saving(model, tmp_path):
    world, rng = EmbodiedWorld(seed=5), np.random.default_rng(5)
    explorer = Explorer(model.sensory_brain, rng)
    for name in NOVEL_CONCEPTS:
        for sense in ("touch", "taste", "sound"):
            explorer.explore(world.sample(name, rng=rng), sense)
    model.save_checkpoint(tmp_path / "explored.npz")  # before it has said any of them
    loaded = SpikingCorticalTransformer.load_checkpoint(tmp_path / "explored.npz")
    for brain in (model, loaded):
        right = []
        for name in (*CORE_CONCEPTS, *NOVEL_CONCEPTS):
            look = {"image": world.sample(name, rng=rng).image}
            recognised = brain._explorer().closest([look])[0]
            assert recognised in brain.think_and_generate("what is it ?", raw_stimuli={0: look}).generated_tokens
            right.append(recognised == name)
        assert np.mean(right) >= 0.9 and all(right[-len(NOVEL_CONCEPTS):])
    loaded.save_checkpoint(tmp_path / "spoken.npz")
    again = SpikingCorticalTransformer.load_checkpoint(tmp_path / "spoken.npz")
    for name in NOVEL_CONCEPTS:
        look = {"image": world.sample(name, rng=rng).image}
        assert name in again.think_and_generate("what is it ?", raw_stimuli={0: look}).generated_tokens


def test_hearing_a_name_does_not_weaken_the_links_of_other_names(model, monkeypatch):
    brain, world = model.sensory_brain, EmbodiedWorld(seed=5)
    explorer = Explorer(brain)
    monkeypatch.setattr(brain, "balance_noun_inputs", lambda: None)
    group = brain.net.groups["V_IT->LANG_NOUN"].slice
    before = brain.net.syn_weight[group].copy()
    explorer.explore(world.sample("apple"), "image")
    changed = np.unique(brain.net.syn_post[group][brain.net.syn_weight[group] != before])
    apple = brain.net.populations["LANG_NOUN"].start_idx + brain.noun_word_to_slot["apple"]
    assert changed.tolist() == [apple]
