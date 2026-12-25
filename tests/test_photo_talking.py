"""Learning to say sentences about photos. None of this needs the real photos."""

import numpy as np
import pytest

from neurogenesis.photos.talking import END, Talker, cues, known_captions, most_alike
from neurogenesis.photos.talking_benchmark import Closeness, grammatical, score

WORDS = "a dog cat cow runs sleeps on the grass bed".split()
SCENES = [(thing, act, place) for thing in ("dog", "cat", "cow") for act in ("runs", "sleeps") for place in ("grass", "bed")]
NEVER = ("cat", "runs")      # never talked about together
TOLD = [s for s in SCENES if s[:2] != NEVER]


def seen(*what, clearly=2.0):
    return np.array([clearly if w in what else -0.5 for w in WORDS], dtype=np.float32)


@pytest.fixture(scope="module")
def lessons():
    kinds = np.random.default_rng(0).integers(len(TOLD), size=600)
    return [(i, ("a", TOLD[k][0], TOLD[k][1], "on", "the", TOLD[k][2])) for i, k in enumerate(kinds)], np.stack([seen(*TOLD[k]) for k in kinds])


@pytest.fixture(scope="module")
def talker(lessons):
    return Talker.raised_on(WORDS, *lessons, seed=0)


def test_says_what_it_sees_in_the_right_order(talker):
    for thing, act, place in TOLD:
        assert " ".join(talker.say(seen(thing, act, place))) == f"a {thing} {act} on the {place}"
    assert talker.net.verify_dales_law()


def test_says_a_sentence_it_never_heard_when_it_sees_clearly(talker):
    """With a dimmer sight it may fall back on the usual "a cat sleeps"."""
    assert " ".join(talker.say(seen("cat", "runs", "grass", clearly=3.0))) == "a cat runs on the grass"


def test_listens_only_to_captions_of_known_words():
    assert known_captions([["A dog runs on grass.", "a zebra runs on grass"], ["the bed"]], WORDS) == [(0, ("a", "dog", "runs", "on", "grass"))]


def test_cues_do_not_hold_what_comes_next():
    said = ("a", "dog", "runs")
    assert ("3", "a", "dog", "runs") in cues(said) and ("3", "<start>", "<start>", "<start>") in cues(())


def test_both_engines_say_the_same(lessons):
    heard, fits = lessons
    said, weights = [], []
    for use_cpp in (True, False):
        t = Talker.raised_on(WORDS, heard[:40], fits, seed=0, use_cpp=use_cpp)    # raises if two neurons ever fire together
        said.append([t.say(seen(*s)) for s in SCENES[:2]])
        weights.append(t.net.syn_weight.copy())
    np.testing.assert_allclose(weights[0], weights[1], atol=1e-5)
    assert said[0] == said[1]


def test_saved_and_loaded_talker_says_the_same(talker, tmp_path):
    talker.save(tmp_path / "talker.npz")
    again = Talker.load(tmp_path / "talker.npz")
    assert again.words[-1] == END
    assert [again.say(seen(*s)) for s in SCENES] == [talker.say(seen(*s)) for s in SCENES]


def test_most_alike_repeats_what_was_heard(lessons):
    heard, fits = lessons
    assert " ".join(most_alike(seen("cat", "sleeps", "bed"), fits, heard)) == "a cat sleeps on the bed"


def test_scores():
    people = [["a dog runs on the grass".split()] * 4, ["a cat sleeps on the bed".split()] * 4, ["the red bus".split()] * 4]
    close = Closeness(people)
    assert close(people[0][0], 0) == pytest.approx(10.0)
    assert close(people[0][0], 2) < 0.1
    s = score([photo[0] for photo in people], people, close, {tuple(people[0][0])})
    assert s["content"] == 1.0 and s["content_luck"] == 0.0 and s["own_words"] == pytest.approx(2 / 3)
    verdicts = grammatical(["a dog runs on the grass".split(), "the of on dog a".split(), []])
    assert verdicts in (None, [True, False, False])
