"""Guessing new verbs from their sentences and from what is seen."""

from pathlib import Path

import numpy as np
import pytest

from neurogenesis.conversation.verb_benchmark import Exam, split_verbs
from neurogenesis.conversation.verb_learning import VerbLearner
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.verb_world import CLASS_OF, VERBS, Happening, Participant, Scene, VerbWorld

CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints" / "gpt_latest.npz"


@pytest.fixture(scope="module")
def model():
    return SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)


def raise_learner(model, world, new=(), rounds=12, **how):
    learner = VerbLearner(model, 0, **how)
    familiar = [v for v in VERBS if v not in new]
    order = [str(v) for _ in range(rounds) for v in world.rng.permutation(familiar)]
    learner.first_lessons([(world.scene(v, v, alone=True), v) for v in order])
    return learner


@pytest.fixture(scope="module")
def learner(model):
    return raise_learner(model, VerbWorld(0), new=[v for v in VERBS if CLASS_OF[v] in ("give-13.1", "eat-39.1")])


def people(**seen):
    return Happening([Participant(w, True, set(s.split())) for w, s in seen.items()], frozenset())


GIVING = people(girl="acts had", boy="gets", baby="changes_hands")
GETTING = people(girl="had", boy="acts gets", baby="changes_hands")


def test_word_order_tells_giving_from_getting(learner):
    for words, right in (
        ("the girl will gorp the baby to the boy .", 0), ("the boy will gorp the baby from the girl .", 1),
        ("she will gorp the baby to him .", 0), ("he will gorp the baby from her .", 1),
    ):
        assert learner.meant(words.split(), [GIVING, GETTING]) == right


def test_finds_the_verb_among_unheard_words(learner):
    assert learner.find_verb("today the girl will gorp the apple .".split()) == "gorp"
    assert learner.find_verb("wait , she will blick .".split()) == "blick"
    assert learner.find_verb("the girl .".split()) is None


def test_one_hearing_is_enough_to_find_it_again(model):
    world = VerbWorld(3)
    learner = raise_learner(model, world, new=["eat", "drink"])
    learner.hear(world.scene("eat", "gorp", alone=True, around="test"))
    right = [
        learner.which("gorp", [world.glimpse(world.happen(v)[0]) for v in ("run", "eat", "give", "break")]) == 1 for _ in range(12)
    ]
    assert np.mean(right) > 0.7
    assert learner.net.verify_dales_law()


def test_both_backends_agree(model):
    fits = []
    for use_cpp in (True, False):
        learner = raise_learner(model, VerbWorld(5), rounds=1, use_cpp=use_cpp)
        nouns, cues = learner._listen("the girl will give the baby to the boy .".split(), "give")
        fits.append([learner._fits(cues, learner._sights_of(h, nouns)) for h in (GIVING, GETTING)])
    assert np.allclose(fits[0], fits[1], atol=0.005) and fits[0][0] > fits[0][1]


def test_new_verbs_are_new_in_kind():
    for seed in range(5):
        familiar, new = split_verbs(np.random.default_rng(seed))
        assert not {CLASS_OF[v] for v in familiar} & {CLASS_OF[v] for v in new}
        assert set(familiar) | set(new) == set(VERBS)


def test_the_exam_gives_nothing_away():
    exam = Exam(1)
    assert not set(exam.word.values()) & {w for scenes in exam.lessons.values() for s, _ in scenes for w in s.words}
    assert {at for _, at in exam.sides} == {0, 1}
    assert {s.about for hearing in exam.hearings for _, s in hearing} >= {0, 1, 2}


def test_growing_keeps_what_was_learned(learner):
    before = learner.meant("the girl will gorp the baby to the boy .".split(), [GETTING, GIVING])
    often = learner.often.copy()
    learner._grow(2 * often.shape[0], 2 * often.shape[1])
    assert np.array_equal(learner.often[:often.shape[0], :often.shape[1]], often)
    assert learner.meant("the girl will gorp the baby to the boy .".split(), [GETTING, GIVING]) == before == 1
