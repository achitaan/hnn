"""Tests for writing things down, looking them up when unsure, and not believing every note."""

import copy
from pathlib import Path

import numpy as np
import pytest

from neurogenesis.brain.notebook import Notebook
from neurogenesis.transformer.notebook_benchmark import InventedWorld, describe
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.sensory_world import CORE_CONCEPTS, EmbodiedWorld

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"
SENSES = ("image", "touch", "taste", "sound")
WORLD = InventedWorld(12, seed=3)


@pytest.fixture(scope="module")
def saved():
    return SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)


@pytest.fixture
def model(saved):
    out = copy.deepcopy(saved)
    out.notebook, out.max_names = Notebook(), 30
    return out


def twice(name, seed=5, world=WORLD):
    rng = np.random.default_rng(seed)
    first, second = ({s: getattr(world.sample(name, rng=rng), s) for s in SENSES} for _ in range(2))
    return {**first, "again": second}


def meet(model, name, answer=""):
    assert model.think_turn("what is it ?", raw_stimuli={0: twice(name)}, reset=True).asked
    return model.hear_answer(f"it is a {name} . {answer}")


def test_it_goes_on_learning_names_on_paper_when_its_neurons_are_full(model):
    for name in WORLD.all_concepts:
        meet(model, name, f"it feels {' and '.join(describe(WORLD.specs[name], 'touch_feel'))} .")
    on_paper = [n for n in WORLD.all_concepts if n not in model.sensory_brain.noun_word_to_slot]
    assert len(on_paper) == 6 and len(model.notebook) == 12

    for name in on_paper:
        res = model.think_and_generate("i touch it .", raw_stimuli={0: twice(name, seed=6)})
        assert res.looked_up and not res.asked and res.simultaneous_count == 0
        assert name in res.generated_tokens and name in res.generated_text and res.attended_entity == name
        assert not set(res.generated_tokens) & set(CORE_CONCEPTS)
    assert model.sensory_brain.net.verify_dales_law() and model.cortex.verify_dales_law()

    model.notebook = None
    assert model.think_and_generate("i touch it .", raw_stimuli={0: twice(on_paper[0])}).asked
    with pytest.raises(ValueError, match="no room"):
        model.hear_answer(f"it is a {on_paper[0]} .")


def test_a_thing_known_only_from_paper_can_be_talked_about_by_name(model):
    name = WORLD.all_concepts[0]
    model.notebook.write(name, [_seen(model, name)], {"touch_feel": describe(WORLD.specs[name], "touch_feel")})
    res = model.think_and_generate(f"i see a {name} next to a rock . i touch the first one .")
    assert res.looked_up and name in res.generated_tokens
    assert set(describe(WORLD.specs[name], "touch_feel")) <= set(res.generated_tokens)


def _seen(model, name, world=WORLD):
    take = {k: v for k, v in twice(name, world=world).items() if k != "again"}
    return {**take, "image": model.sensory_brain.look(take["image"])}


def test_it_relies_on_itself_when_sure(model, monkeypatch):
    """What it was told goes before a note, and known objects are not looked for in the notebook."""
    model.hear_description("apple", "it feels cold and smooth")
    model.notebook.write("apple", said={"touch_feel": ("cold", "wet")})
    res = model.think_and_generate("i see an apple . i touch it .")
    assert res.description_recalled and not res.looked_up and "smooth" in res.generated_tokens
    monkeypatch.setattr(type(model), "LOOKS_UP_WHEN_SURE", True)
    res = model.think_and_generate("i see an apple . i touch it .")
    assert res.looked_up and "wet" in res.generated_tokens


def forget_told(model):
    model._fit = model._learn_what_fits()   # which words fit is learned from what it was told
    for tract in ("TOLD_CONJ->ATTR1", "TOLD_CONJ->ATTR2"):
        model.cortex.syn_weight[model.cortex.groups[tract].slice] = 0.0
    model.cortex.rebuild_csr()


def test_it_looks_up_what_it_was_never_told_but_not_against_its_senses(model):
    forget_told(model)
    own = model.think_and_generate("i see fire . i touch it .")
    assert not own.description_recalled and not own.looked_up
    model.notebook.write("fire", said={"touch_feel": ("hot", "hazard")})
    assert model.think_and_generate("i see fire . i touch it .").looked_up

    model.notebook.write("fire", said={"touch_feel": ("cold", "hard")})
    res = model.think_and_generate("i see fire . i touch it .")
    assert res.doubted_note and not res.looked_up
    assert res.generated_text == own.generated_text


def test_a_teller_who_is_often_wrong_loses_trust_and_can_regain_it(model):
    forget_told(model)
    ask = lambda: model.think_and_generate("i see fire . i touch it .")  # noqa: E731
    model.notebook.write("fire", said={"touch_feel": ("cold", "hard")}, by="liar")
    at_first = model._trust_in("liar")
    for _ in range(10):
        ask()
    low = model._trust_in("liar")
    assert low < 0.5 < at_first == model._trust_in("somebody else")
    model.notebook.write("fire", said={"touch_feel": ("hot", "hazard")}, by="liar")
    for _ in range(10):
        res = ask()
    assert res.looked_up and model._trust_in("liar") > low


def test_when_two_people_disagree_it_goes_by_its_senses(model):
    forget_told(model)
    for order in (("a", "b"), ("b", "a")):
        model._trust.clear()
        model.notebook = Notebook()
        model.notebook.write("fire", said={"touch_feel": ("cold", "wet")}, by=order[0])
        model.notebook.write("fire", said={"touch_feel": ("hot", "hazard")}, by=order[1])
        res = model.think_and_generate("i see fire . i touch it .")
        assert res.looked_up and {"hot", "hazard"} <= set(res.generated_tokens)
        assert model._trust_in(order[1]) > model._trust_in(order[0])


def test_with_room_for_every_name_it_writes_down_and_learns(model):
    model.max_names = None
    for name in WORLD.all_concepts[:8]:
        meet(model, name, "it tastes sweet .")
    assert set(WORLD.all_concepts[:8]) <= set(model.sensory_brain.noun_word_to_slot) & set(model.notebook.pages)


def test_a_page_with_a_name_that_belongs_to_something_else_is_thrown_out(model):
    name = WORLD.all_concepts[0]
    model.notebook.write("apple", [_seen(model, name)])
    res = model.think_turn("what is it ?", raw_stimuli={0: twice(name)}, reset=True)
    assert res.asked and res.doubted_note
    model.hear_answer(f"it is a {name} .")
    assert set(model.notebook.pages) == {name}


def test_pages_survive_on_disk_and_another_brain_can_read_them(model, saved, tmp_path):
    path, name = tmp_path / "notes" / "notebook.json", WORLD.all_concepts[1]
    model.notebook = Notebook(path)
    meet(model, name, "it tastes sweet and wet .")
    other = copy.deepcopy(saved)
    other.notebook = Notebook(path)
    mine, read = model.notebook.page(name), other.notebook.page(name)
    assert read.said == mine.said == {"taste_bite": {"": ("sweet", "wet")}}
    for a, b in zip(mine.sketches, read.sketches):
        assert all(np.array_equal(a[s], b[s]) for s in SENSES)
    res = other.think_and_generate("i look at it .", raw_stimuli={0: twice(name, seed=8)})
    assert name in res.generated_tokens and name not in other.sensory_brain.noun_word_to_slot


def test_known_objects_are_answered_the_same_with_an_empty_notebook(model, saved):
    world = EmbodiedWorld(seed=5)
    for name in CORE_CONCEPTS[:6]:
        a, b = (m.think_and_generate("i touch it .", raw_stimuli={0: twice(name, world=world)}) for m in (model, saved))
        assert a.generated_text == b.generated_text and not a.looked_up


def sight(name, seed=6, world=WORLD):
    view = twice(name, seed, world)
    return {"image": view["image"], "again": {"image": view["again"]["image"]}}


def test_things_known_only_from_paper_are_recognised_by_sight(model):
    world, brain = InventedWorld(100, seed=3), model.sensory_brain
    for name in world.all_concepts:
        first = twice(name, 5, world)
        model.notebook.write(name, [{**v, "image": brain.look(v["image"])} for v in (first, first["again"])])
    named = [
        model.encode_scene_to_working_memory(["object"], raw_stimuli={0: sight(name, world=world)})[0].entity_name
        for name in world.all_concepts
    ]
    assert np.mean([a == b for a, b in zip(named, world.all_concepts)]) >= 0.85


def test_what_is_not_sensed_now_comes_from_the_sketches(model):
    for name in WORLD.all_concepts[:7]:
        meet(model, name)
    name = WORLD.all_concepts[6]
    felt, seen = (
        model.encode_scene_to_working_memory(["object"], raw_stimuli={0: view})[0] for view in (twice(name, 6), sight(name))
    )
    assert felt.entity_name == seen.entity_name == name
    assert np.allclose(seen.imagined_touch, felt.imagined_touch, atol=0.15)


def test_the_eyes_turn_to_what_looks_like_a_sketch(model):
    from neurogenesis.transformer.notebook_benchmark import InventedRooms

    brain, rooms = model.sensory_brain, InventedRooms(12, seed=3)
    name, rng = WORLD.all_concepts[0], np.random.default_rng(4)
    look = brain.look(WORLD.sample(name, rng=rng).image)
    also = brain.average_look([look])[:, None]
    assert np.allclose(brain.match_pictures([look], also), 1.0, atol=1e-5)
    pictures = [rooms.sample(name, rng=rng).image for _ in range(8)]
    plainly = [brain.match_pictures([brain.look(p)], also)[0, 0] for p in pictures]
    guided = [brain.match_pictures([brain.look(p, also=also)], also)[0, 0] for p in pictures]
    assert np.mean(guided) >= np.mean(plainly) and guided != plainly
