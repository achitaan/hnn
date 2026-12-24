"""Hearing, tested on made-up sounds: the real recordings are too large to come with the code."""

import numpy as np
import pytest

from neurogenesis.hearing.cochlea import BANDS, MOMENTS, RATE, cochlea
from neurogenesis.hearing.corpus import NEW_WORDS, SpokenWords, vocabulary
from neurogenesis.hearing.ear import Ear

WORDS = ("apple", "bell", "coin", "hot", "cold", "bite", "ring")
_TUNES = {w: np.random.default_rng(i).uniform(300, 3500, 4) for i, w in enumerate((*WORDS, "wug"))}


def say(word: str, rng: np.random.Generator) -> np.ndarray:
    """A 'word': four tones in a row, in a voice that is higher or lower, faster or slower, and noisy."""
    pitch, pace = rng.uniform(0.92, 1.08), rng.uniform(0.9, 1.1)
    t = np.arange(int(0.18 * pace * RATE)) / RATE
    tones = np.concatenate([np.sin(2 * np.pi * f * pitch * t) * np.hanning(len(t)) for f in _TUNES[word]])
    wave = np.zeros(RATE)
    start = int((RATE - len(tones)) / 2 + rng.integers(-1000, 1000))
    wave[start:start + len(tones)] = rng.uniform(0.1, 0.8) * tones
    return wave + 0.01 * rng.normal(size=RATE)


def recordings(words, n: int, seed: int):
    rng = np.random.default_rng(seed)
    said = np.repeat(words, n)
    return np.stack([cochlea(say(w, rng)) for w in said]), said


@pytest.fixture(scope="module")
def ear() -> Ear:
    ear = Ear(WORDS, seed=1, n_cells=60)
    ear.learn(*recordings(WORDS, 12, 0), rounds=3)
    return ear


def test_cochlea_hears_pitch_and_handles_short_and_resampled_sounds():
    t = np.arange(RATE) / RATE
    low, high = (cochlea(np.sin(2 * np.pi * f * t))[20:80].mean(axis=0).argmax() for f in (300, 3000))
    assert low < high
    assert cochlea(np.zeros(100)).shape == (MOMENTS, BANDS)
    slow = cochlea(np.sin(2 * np.pi * 3000 * np.arange(16_000) / 16_000), 16_000)
    assert abs(slow[20:80].mean(axis=0).argmax() - high) <= 1


def test_hears_words_in_new_voices_and_spikes_agree_with_the_sums(ear):
    sounds, said = recordings(WORDS, 5, 99)
    spikes = ear.fire(sounds)
    evidence = ear.evidence(spikes)
    heard = [ear.hear(spikes[i]) for i in range(len(said))]
    assert [h.word for h in heard] == [ear.words[i] for i in evidence.argmax(axis=1)]
    assert np.mean([h.word == w for h, w in zip(heard, said)]) >= 0.8
    assert all(h.simultaneous_count == 0 and h.likely[0] == h.word for h in heard)
    assert ear._network().verify_dales_law()
    twice = spikes[[0, 1]]     # the same word, said by two people
    assert said[0] == said[1] and ear.hear(twice).word == ear.words[int(evidence[:2].sum(axis=0).argmax())]


def test_running_speech_of_any_length(ear):
    rng = np.random.default_rng(3)
    when, cells, drive = ear.hear_running(np.concatenate([say(w, rng) for w in ("bell", "coin", "hot")]), RATE)
    assert len(when) == len(cells) == len(drive) == 291 and when[0] == 50.0


def test_both_engines_hear_the_same(ear, tmp_path):
    ear.save(tmp_path / "ear.npz")
    python, cpp = (Ear.load(tmp_path / "ear.npz", use_cpp=c) for c in (False, True))
    spikes = ear.fire(recordings(WORDS[:3], 1, 5)[0])
    for i in range(3):
        assert python.hear(spikes[i]).likely == cpp.hear(spikes[i]).likely


def test_sentences_help_where_the_sound_does_not(ear):
    sounds, said = recordings(WORDS, 6, 7)
    evidence = ear.evidence(ear.fire(sounds))
    sentences = [["bite", "the", "apple", "."], ["ring", "the", "bell", "."]] * 60
    learner = Ear.__new__(Ear)
    learner.__dict__.update(ear.__dict__, contexts={}, expect=np.zeros((0, len(WORDS)), np.float32), rng=np.random.default_rng(0))
    # Everything sounds the same here, so only the neighbours can tell
    learner.learn_sentences(sentences, {w: np.flatnonzero(said == w) for w in ("apple", "bell")}, np.zeros_like(evidence))
    silence = learner.cells.fire(np.zeros((1, MOMENTS, BANDS), np.float32))[0]
    assert learner.hear(silence, learner.around(["bite", "the", None, "."], 2)).word == "apple"
    assert learner.hear(silence, learner.around(["ring", "the", None, "."], 2)).word == "bell"
    # What is typed is taken as it is
    assert learner.hear_sentence(["bite", "the", "coin"]) == ["bite", "the", "coin"]
    assert len(learner.hear_sentence(["bite", "the", silence, "."])) == 4


def test_learns_a_new_word_without_touching_the_old_ones(ear, tmp_path):
    ear.save(tmp_path / "ear.npz")
    learner = Ear.load(tmp_path / "ear.npz")
    learner.add_word("wug", recordings(["wug"], 5, 3)[0])
    np.testing.assert_array_equal(learner.sound[:, :-1], Ear.load(tmp_path / "ear.npz").sound)
    spikes = learner.fire(recordings(["wug"], 6, 4)[0])
    assert np.mean([learner.hear(spikes[i]).word == "wug" for i in range(6)]) >= 0.5


def test_words_and_people_are_kept_apart(tmp_path):
    known = set(vocabulary())
    assert {"apple", "hot", "bite"} <= known and not known & set(NEW_WORDS)
    with pytest.raises(FileNotFoundError):
        SpokenWords(tmp_path)
    people = [f"{i * 37:012x}" for i in range(400)]
    np.save(tmp_path / "loudness.npy", np.zeros((400, MOMENTS, BANDS), np.float16))
    import json
    (tmp_path / "clips.json").write_text(json.dumps([["apple", p, "NAN"] for p in people]))
    speech = SpokenWords(tmp_path)
    rng = np.random.default_rng(0)
    groups = {g: set(speech.person[speech.of(["apple"], g, 1000, rng)]) for g, _ in SpokenWords.GROUPS}
    assert sum(map(len, groups.values())) == 400 and len(set.union(*groups.values())) == 400
    assert all(groups.values())
