"""The yardstick must see only what the brain sees, and answer the same calls."""

import copy

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")

from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import _actions_for, ask, build_fair_questions, withheld_folds
from neurogenesis.transformer.ordinary_transformer import Config, OrdinaryTransformer
from neurogenesis.transformer.asking_benchmark import answer_about
from neurogenesis.world.sensory_world import CORE_CONCEPTS, NOVEL_CONCEPTS

TINY = Config(width=16, inner=16, eye_layers=1, layers=1, batch=8, first_steps=2, told_steps=2, new_steps=2)


@pytest.fixture(scope="module")
def grown():
    return OrdinaryTransformer(TINY, seed=1).grow_up()


def test_lessons_hold_no_new_objects_and_as_many_sensations_as_the_brain_gets(grown):
    lessons = grown.lessons
    assert len(lessons.sensations) == 60 * len(CORE_CONCEPTS)
    assert sum(bool(s.words) for s in lessons.sensations) == 14 * len(CORE_CONCEPTS)
    assert len(lessons.pointed) == 9000
    assert [e.prompt for e in lessons.told] == [e.prompt for e in build_reasoning_datasets(seed=1)["train"]]
    met = {s.concept for s in lessons.sensations} | {c for l in lessons.pointed for c in l.scene}
    assert not met & set(NOVEL_CONCEPTS)


def test_every_lesson_word_is_known_and_fits(grown):
    rows = [grown._old_row() for _ in range(500)]
    batch = grown._batch(rows[:8])
    assert batch["say"].sum() > 0
    text = grown._encode("i see an object next to another object . what is it ?")
    assert grown.ids["<UNK>"] not in text


def test_withheld_combinations_are_never_practised(grown):
    withheld = withheld_folds(1)[0]
    other = grown.without(withheld)
    assert other.lessons.told
    assert not {(e.target_noun, e.action_mode) for e in other.lessons.told} & withheld
    assert len(grown.lessons.told) > len(other.lessons.told)


def test_withheld_folds_cover_every_combination_once():
    folds = withheld_folds(3)
    combos = [c for f in folds for c in f]
    assert len(combos) == len(set(combos)) == sum(len(_actions_for(c)) for c in CORE_CONCEPTS)


def test_answers_the_benchmark_calls_and_learns_a_name(grown):
    learner = copy.copy(grown)
    learner.lessons = copy.copy(grown.lessons)
    learner.lessons.of, learner._new = dict(grown.lessons.of), []
    learner.cfg = Config(**{**vars(grown.cfg), "asks_below": 1.1})
    before = learner.params["words"]
    assert answer_about(learner, "soup", {"touch_feel"}, seed=1)
    assert learner.lessons.of["soup"] and learner._new[0][1][0][0] == "touch_feel"
    assert not np.allclose(before, learner.params["words"])
    assert "soup" not in grown.lessons.of
    scores = ask(grown, build_fair_questions(1, CORE_CONCEPTS[:2], CORE_CONCEPTS, per_action=1))
    assert 0.0 <= scores["correct_description"] <= 1.0
    pointed = grown.think_and_generate("i see a fire , a ice . i touch the cold one .", max_gen_tokens=1)
    assert pointed.attended_slot in (0, 1)
