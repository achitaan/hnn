"""The yardstick must see only what the brain sees, and answer the same calls."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("optax")

from neurogenesis.transformer import ordinary_benchmark
from neurogenesis.transformer.episodes import build_reasoning_datasets
from neurogenesis.transformer.fair_benchmark import _actions_for, ask, build_fair_questions, withheld_folds
from neurogenesis.transformer.ordinary_transformer import PICTURE, Config, OrdinaryTransformer, Sensation, _Row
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


@pytest.mark.parametrize("n, objects", [(1, 1), (8, 1), (8, 3), (64, 1)])
def test_dense_batches_keep_every_picture_and_target(n, objects):
    rows = []
    for i in range(n):
        shown = {}
        for j in range(objects):
            image = np.full((1, PICTURE, PICTURE, 3), i * objects + j + 1, np.uint8)
            shown[j] = (Sensation("apple", {"image": image}), ("image",))
        rows.append(_Row([1] * objects + [i + 2], shown, objects))
    model = SimpleNamespace(rng=np.random.default_rng(1))
    batch = OrdinaryTransformer._batch(model, rows)
    np.testing.assert_array_equal(batch["words"][:, objects], np.arange(n) + 2)
    np.testing.assert_array_equal(batch["say"][:, objects], np.ones(n))
    slots = batch["shown"][:, :objects].ravel()
    np.testing.assert_array_equal(slots, np.arange(n * objects))
    # Follow the assignment from pictures back to their objects.
    values = batch["pictures"][:, 0, 0, 0] @ batch["whose"][:, slots]
    np.testing.assert_allclose(values * 255, slots + 1)


def test_answer_conditions_start_at_the_same_random_state(monkeypatch):
    model = SimpleNamespace(cfg=TINY, lessons=SimpleNamespace(of={}), rng=np.random.default_rng(1))
    draws = []

    def answer(learner, word, actions, seed, world):
        if word == NOVEL_CONCEPTS[0]:
            draws.append(learner.rng.random())

    monkeypatch.setattr(ordinary_benchmark, "answer_about", answer)
    monkeypatch.setattr(ordinary_benchmark, "ask_twice", lambda *args, **kwargs: {})
    ordinary_benchmark.after_answers(model, seed=1)
    assert len(draws) > 1 and draws == [model.rng.random()] * len(draws)


def test_both_models_hear_the_same_descriptions_in_each_room(monkeypatch):
    # Original whole-brain benchmark used consecutive draws for the two rooms.
    seed = 1
    rng = np.random.default_rng(seed + 85_000)
    plain, film = [
        [(word, set(rng.permutation(_actions_for(word))[: len(_actions_for(word)) // 2])) for word in NOVEL_CONCEPTS]
        for _ in range(2)
    ]
    assert plain != film
    heard = []
    monkeypatch.setattr(ordinary_benchmark, "answer_about",
                        lambda model, word, actions, seed, world: heard.append((word, actions)))
    monkeypatch.setattr(ordinary_benchmark, "ask_twice", lambda *args, **kwargs: {})
    model = SimpleNamespace(cfg=TINY, lessons=SimpleNamespace(of={}), rng=np.random.default_rng(seed))
    ordinary_benchmark.after_answers(model, seed)
    assert heard == plain * len(ordinary_benchmark.PRACTICE) + film


def test_withholding_nothing_reproduces_the_original_lessons(grown):
    replay = grown.without(set())
    assert replay.steps_done == grown.steps_done
    np.testing.assert_array_equal(replay.params["words"], grown.params["words"])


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
