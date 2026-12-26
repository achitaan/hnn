"""An ear for running speech, on made-up speech of a few plain tones (so no recordings have to be fetched)."""

import numpy as np
import pytest

from neurogenesis.listening.running_ear import CENTRE, RATE, SILENCE, STEP, RunningEar, shapes, used_to
from neurogenesis.listening.word_finder import WordFinder

TONES = {"low": 300.0, "middle": 1200.0, "high": 4000.0}


def _speech(seed: int, n: int = 25):
    """Recordings of tones in a random order, with a pause in the middle, and which tone sounds at each moment."""
    rng = np.random.default_rng(seed)
    waves, spoken = [], []
    for _ in range(n):
        order = [SILENCE] + list(rng.choice(list(TONES), 5)) + [SILENCE] + list(rng.choice(list(TONES), 5)) + [SILENCE]
        order = [x for x, before in zip(order, [None] + order) if x != before]
        wave, tone = [], []
        for x in order:
            t = np.arange(int(RATE * (0.2 if x == SILENCE else rng.uniform(0.08, 0.15)))) / RATE
            wave.append((0.0 if x == SILENCE else 0.3) * np.sin(2 * np.pi * TONES.get(x, 0.0) * t))
            tone += [x] * len(t)
        w = np.concatenate(wave) + 0.001 * rng.standard_normal(len(tone))
        waves.append(shapes(w))
        spoken.append(np.array(tone)[((CENTRE + STEP * np.arange(len(waves[-1]))) * RATE).astype(int)])
    return used_to(waves), spoken


@pytest.fixture(scope="module")
def speech():
    return _speech(1), _speech(2, 8)


def _order(spoken):
    return [x for x, before in zip(spoken, [None] + list(spoken)) if x != before and x != SILENCE]


def test_a_taught_ear_hears_the_right_sounds(speech):
    (learn, sounds), (test, true) = speech
    ear = RunningEar(seed=1, moments=20, directions=8)
    ear.learn(learn, sounds)
    for x, spoken in zip(test, true):
        heard = ear.hear(x)
        assert len(heard) == 2   # cut at the pause
        assert [g for s in heard for g in s.guess] == _order(spoken)
        for s in heard:
            assert len(s.edges) == len(s.guess) + 1 and s.edges == sorted(s.edges)
            assert all(max(p, key=p.get) == g and sum(p.values()) <= 1.0 + 1e-6 for p, g in zip(s.sounds, s.guess))


def test_an_untold_ear_gives_each_sound_a_group_of_its_own(speech):
    (learn, _), (test, true) = speech
    ear = RunningEar(seed=1, moments=20, directions=8)
    ear.learn_untold(learn, groups=6)
    together = {}
    for x, spoken in zip(test, true):
        for group, tone in zip(ear._weigh(x)[0] // 3, spoken):
            together.setdefault(group, []).append(tone)
    right = sum(max(tones.count(t) for t in set(tones)) for tones in together.values())
    assert right / sum(map(len, together.values())) > 0.8


def test_an_unsure_ear_can_leave_it_open():
    f = WordFinder(seed=1, head_start=2.0, hearings=8, trust_in_expectation=2)
    f.PAUSES_ONLY = 5
    unsure = [{"p": 0.7, "b": 0.3}, "a", {"t": 0.5, "d": 0.5}, "o"]
    f.listen([unsure] * 20)
    assert {("sound", "p"), ("sound", "b")} <= set(f.cues)
    drawn = f._hear(unsure, np.random.default_rng(0))
    assert len(drawn) == 8 and sum(s[2] == "t" for s in drawn) == 4 and all(s[1] == "a" for s in drawn)
    assert f.breaks([unsure]) == f.breaks([unsure]) and len(f.breaks([unsure])[0]) == 3
    assert f.net.verify_dales_law()


def test_silent_features_stay_finite_and_short_audio_has_a_clear_error():
    with np.errstate(divide="raise", invalid="raise"):
        silent, = used_to([shapes(np.zeros(RATE))])
    assert np.isfinite(silent).all()
    with pytest.raises(ValueError, match="25 ms"):
        shapes(np.empty(0))


def test_the_ear_always_offers_a_sound_even_when_an_untold_ear_is_unsure():
    ear = RunningEar()
    ear.sounds = [f"group {i}" for i in range(50)] + [SILENCE]
    stretch = ear._stretch([(0, 10, 0)], np.full((10, 51), 1 / 51), possible=6)
    assert stretch.sounds[0]
    WordFinder().listen([stretch.sounds])


@pytest.mark.parametrize("weights", [{}, {"a": 0.0}, {"a": -1.0}, {"a": np.nan}])
def test_invalid_sound_weights_cannot_be_sampled(weights):
    with pytest.raises(ValueError, match="weights"):
        WordFinder().listen([[weights]])
