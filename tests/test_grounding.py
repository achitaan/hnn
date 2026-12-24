"""Words tied to what is sensed and done."""

import itertools

import numpy as np
import pytest

from neurogenesis.grounding.brain import FIRST, SECOND, GroundedBrain
from neurogenesis.grounding.judging import CLEAREST, LEVELS, Choice
from neurogenesis.grounding.meaning import Meanings
from neurogenesis.grounding.senses import THING, Cells
from neurogenesis.grounding.sorting import Sorter
from neurogenesis.grounding.sentences import (
    ACTING_FORMS, COMMANDS, DEV_FORMS, FINAL_FORMS, GOING_FORMS, PLACED, STAYING_FORMS, Examiner, Teacher, does, doing, done, withheld,
)
from neurogenesis.world.everyday_things import KINDS, load_pictures
from neurogenesis.world.everyday_world import ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING, EverydayWorld


@pytest.fixture(scope="module")
def brain():
    return GroundedBrain(EverydayWorld(3), 3).grow_up(share=0.2)


def test_every_thing_has_a_picture_of_its_own():
    pictures = load_pictures()
    assert list(pictures) == list(KINDS)
    flat = np.array([p.ravel() for p in pictures.values()])
    assert len(np.unique(flat, axis=0)) == len(KINDS)


def test_every_quality_can_be_given_to_anything_and_taken_away():
    world = EverydayWorld(0)
    for quality, word in itertools.product(ADJECTIVES, ("dog", "ice", "pretzel", "trumpet")):
        assert ADJECTIVES[quality].holds(world.thing(word, [quality]))
        assert not ADJECTIVES[quality].holds(world.thing(word, but=[quality]))


def test_every_film_can_be_made():
    world = EverydayWorld(0)
    films = [dict(place=p) for p in PLACES] + [dict(verb=v) for v in STAYING + ACTING]
    films += [dict(verb=v, path=p) for v in GOING for p in PATHS]
    for film in films:
        assert np.isfinite(world.scene(world.thing(), world.thing(), **film).film).all()


def test_word_forms():
    assert [does(v) for v in ("push", "carry", "touch", "eat")] == ["pushes", "carries", "touches", "eats"]
    assert [doing(v) for v in ("hit", "chase", "carry")] == ["hitting", "chasing", "carrying"]
    assert [done(v) for v in ("drop", "carry", "eat", "chase")] == ["dropped", "carried", "eaten", "chased"]


def test_lessons_never_use_a_withheld_pair():
    teacher = Teacher(EverydayWorld(1))
    for i in range(1500):
        lesson = teacher.point() if i % 3 == 0 else teacher.watch()
        words, scene = lesson.words, lesson.scene
        for one, two in zip(words, words[1:]):
            assert not (one in ADJECTIVES and two in KINDS and withheld(one, two)), words
        if scene is not None:
            what = scene.path or scene.place
            assert not (scene.path and withheld(scene.verb, scene.path))
            assert not (what and (withheld(what, scene.a.word) or withheld(what, scene.b.word)))
            if scene.verb in ACTING:
                assert not withheld(scene.verb + " done", scene.b.word)


def test_test_wordings_are_not_in_the_lessons():
    lessons = {*PLACED, *GOING_FORMS, *STAYING_FORMS, *ACTING_FORMS, *COMMANDS}
    for forms in (DEV_FORMS, FINAL_FORMS):
        assert not lessons & {f.strip(" .?") for group in forms.values() for f in group}


def test_word_cells_fire_as_the_evidence_says(brain):
    """The spiking cells answer exactly like the sums that they stand for."""
    meanings, cells = brain.lexicon.senses[THING], brain.word_cells[THING]
    ids = np.array([brain.lexicon.ids[w] for w in ("dog", "red", "hot")])
    cells.listen(meanings, ids)
    clear = np.minimum(meanings.clarity(ids), CLEAREST)
    for _ in range(10):
        fired = brain.sense(brain.world.thing())
        likely = -np.log1p(np.exp(-clear ** 2 * (meanings.answer(ids, fired)[:, 0] - 0.5)))
        assert (cells.answer(fired)[: len(ids)] == (likely[:, None] > LEVELS)).mean() > 0.97


def test_the_best_supported_choice_wins_wherever_it_stands():
    choice = Choice()
    rng = np.random.default_rng(0)
    for _ in range(10):
        votes = np.array([[np.arange(len(LEVELS)) < rng.integers(0, 8) for _ in range(4)] for _ in range(3)])
        best = int(rng.integers(4))
        votes[:, best] = np.arange(len(LEVELS)) < 11
        assert choice.choose(list(votes), 4) == best


def test_synapses_keep_to_dales_law(brain):
    for cells in brain.word_cells.values():
        assert cells.net.syn_weight.min() >= 0.0
    net = brain.choice.net
    inhibitory = net.is_inhibitory[net.syn_pre].astype(bool)
    assert (net.syn_weight[inhibitory] <= 0).all() and (net.syn_weight[~inhibitory] >= 0).all()


def test_a_short_childhood_already_ties_words_to_the_world(brain):
    assert np.mean([brain.lexicon.kind(w) == THING for w in KINDS]) > 0.6
    assert all(brain.lexicon.kind(w) is None for w in ("the", "a", "is"))
    examiner, rng, right = Examiner(EverydayWorld(77), new=True), np.random.default_rng(0), 0
    for kind in ("quality", "place", "acting", "acted on"):
        for _ in range(12):
            question = examiner.ask(kind)
            order = rng.permutation(4)
            right += order[brain.choose(question.words, [question.choices[i] for i in order])] == 0
    assert right / 48 > 0.45       # chance is 0.25


def test_order_of_words_is_learned_from_watching(brain):
    active = brain.roles("the ball pushes the car".split())
    passive = brain.roles("the ball is pushed by the car".split())
    assert (active[1], active[4]) == (FIRST, SECOND)
    assert (passive[1], passive[6]) == (SECOND, FIRST)


def test_a_long_sentence_does_not_bring_up_a_kind_that_is_ruled_out():
    sorter = Sorter(("one", "other"), 1)
    long = [f"cue {i}" for i in range(80)]
    for _ in range(4):
        sorter.practise([long], ["one"], 0.5)
    assert sorter.sort([long])[0][0] == "one"
    assert sorter.sort([long], [frozenset({"other"})])[0][0] == "other"


def test_words_that_are_mixed_up_are_told_apart():
    """Two words of which only one rare cell differs, among many that vary by chance."""
    rng = np.random.default_rng(0)
    m = Meanings(np.ones(40))

    def felt(word):
        fired = rng.random(40) < 0.5
        fired[0] = word == 1
        return fired.astype(float)

    for _ in range(60):
        word = int(rng.integers(2))
        m.learn(np.array([word]), felt(word))
    m.share = np.r_[0.02, np.ones(39)]       # it has little say
    ids = np.array([0, 1])

    def right():
        rng_words = [int(w) for w in rng.integers(2, size=300)]
        return np.mean([m.evidence(ids, felt(w))[:, 0].argmax() == w for w in rng_words])

    before = right()
    m.share = np.ones(40)
    for _ in range(1500):
        word = int(rng.integers(2))
        m.mix_up(word, np.array([1 - word]), felt(word), 0.03)
    assert right() > max(before, 0.95)


def test_cells_tell_gone_from_smaller():
    """Being gone is rare, so thresholds at common values alone cannot see it."""
    felt = np.r_[np.ones(960), np.full(20, 0.5), np.zeros(20)][:, None].astype(np.float32)
    cells = Cells(stepped=True)
    cells.adjust(felt)
    assert (cells.fire(np.array([0.5])) != cells.fire(np.array([0.0]))).any()
