"""Finding words in an unbroken run of sounds (made-up words, so no speech has to be fetched)."""

import random

import numpy as np
import pytest

from neurogenesis.listening.benchmark import infants, known_ways, score
from neurogenesis.listening.speech import Heard
from neurogenesis.listening.word_finder import WordFinder, description_length, settle


def _made_up_speech(n: int, seed: int):
    rng = random.Random(7)
    words = sorted({"".join(rng.choice("ptkbdg") + rng.choice("aiou") for _ in range(k)) for k in (1, 2, 2, 3) for _ in range(12)})
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        said = [rng.choice(words) for _ in range(rng.randint(1, 5))]
        ends = [i == len(w) - 1 for w in said for i in range(len(w))]
        out.append(Heard(tuple("".join(said)), tuple(ends[:-1])))
    return out


@pytest.fixture(scope="module")
def speech():
    return _made_up_speech(3000, 1), _made_up_speech(300, 2)


@pytest.fixture(scope="module")
def finder(speech):
    f = WordFinder(seed=1, head_start=2.0)
    f.listen([h.sounds for h in speech[0]])
    return f


def test_finds_words_better_than_known_ways(finder, speech):
    learn, test = speech
    ours = score(test, finder.breaks([h.sounds for h in test]))["words"]
    known = known_ways(learn, test, test, seed=1, edge=2)
    assert ours > 60
    assert ours > score(test, known["dips in transition probability"])["words"] + 10
    assert ours > score(test, known["random, right number of breaks"])["words"] + 30


def test_words_put_together_are_what_was_heard(finder, speech):
    for h in speech[1][:20]:
        assert tuple(x for w in finder.words(h.sounds) for x in w) == h.sounds
    assert finder.words(()) == []
    assert finder.words(("p",)) == [("p",)]
    assert finder.words(("never", "heard")) in ([("never", "heard")], [("never",), ("heard",)])


def test_testing_teaches_nothing_and_dales_law_holds(finder, speech):
    before = finder.net.syn_weight.copy()
    finder.breaks([h.sounds for h in speech[1][:50]])
    assert np.array_equal(before, finder.net.syn_weight)
    assert finder.net.verify_dales_law()


def test_reference_engine_agrees():
    learn, test = _made_up_speech(60, 3), _made_up_speech(20, 4)
    out = []
    for cpp in (True, False):
        f = WordFinder(seed=1, head_start=3.0, use_cpp=cpp, n_cues=256)
        f.PAUSES_ONLY = 20
        f.listen([h.sounds for h in learn])
        out.append((f.breaks([h.sounds for h in test]), f.net.syn_weight.copy(), f.spikes))
    assert out[0][0] == out[1][0] and out[0][2] == out[1][2]
    assert np.array_equal(out[0][1], out[1][1])


def test_cues_keep_their_times_through_empty_and_repeated_hearings():
    groups = [[[4, 1], [], [4]], [[], [2, 3, 1], [2]], [[], [], []]]
    starts = 1.0 + WordFinder.GAP_MS * np.arange(len(groups))
    times, cues, counts = WordFinder._cue_events(groups, starts)
    expected = [(start + 0.6 * h + 0.003 * i, neuron)
                for start, group in zip(starts, groups)
                for h, hearing in enumerate(group)
                for i, neuron in enumerate(hearing)]
    assert list(zip(times, cues)) == expected
    assert counts.tolist() == [3, 4, 0]


def test_unknown_sounds_do_not_invent_cues_when_testing():
    finder = WordFinder()
    assert len(finder.breaks([["x", "y", "z"]])[0]) == 2
    assert not finder.cues and not np.any(finder._strengths())


def test_growing_keeps_what_was_learned():
    learn, test = _made_up_speech(300, 5), _made_up_speech(50, 6)
    small, large = WordFinder(seed=1, n_cues=64), WordFinder(seed=1, n_cues=8192)
    for f in (small, large):
        f.listen([h.sounds for h in learn])
    assert len(small.growths) > 1 and len(large.growths) == 1
    assert small.breaks([h.sounds for h in test]) == large.breaks([h.sounds for h in test])


def test_scores():
    h = Heard(tuple("abcde"), (False, True, False, True))
    assert score([h], [[False, True, False, True]])["words"] == 100.0
    s = score([h], [[False, True, False, False]])   # ab|cde: one of three words, one of two breaks
    assert s["words"] == pytest.approx(200 / 5) and s["breaks_right"] == 100.0 and s["breaks_found"] == 50.0


def test_settles_without_being_told_where_words_end(speech):
    learn, test = speech
    f = settle([h.sounds for h in learn], seed=1, head_starts=(1.0, 2.0, 5.0))
    assert 1.0 < f.head_start < 3.5
    assert score(test, f.breaks([h.sounds for h in test]))["words"] > 50


def test_true_words_make_the_briefest_description(speech):
    heard = [h.sounds for h in speech[0]]
    true = description_length(heard, [h.ends for h in speech[0]])
    assert true < description_length(heard, [[False] * len(h.ends) for h in speech[0]])
    assert true < description_length(heard, [[True] * len(h.ends) for h in speech[0]])


def test_two_minutes_without_a_single_pause_are_enough():
    assert infants([1])["expectation alone"] == [100.0]
