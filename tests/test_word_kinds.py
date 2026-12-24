"""Tests for finding kinds of words by listening to how they are used."""

import os
import subprocess
import sys

import numpy as np
import pytest

from neurogenesis.conversation.conversation import LOST, NEW, Conversation, Listener
from neurogenesis.language.childes import split_word
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer

THINGS = [f"thing{i}" for i in range(12)]
ACTIONS = [f"act{i}" for i in range(12)]
QUALITIES = [f"quality{i}" for i in range(12)]


def small_talk(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a, b = rng.choice(THINGS, 2)
        act, q = rng.choice(ACTIONS), rng.choice(QUALITIES)
        out.append([["the", a, "is", q], ["you", act, "the", a], ["a", q, a, "can", act, "it"], ["we", act, "a", b], ["it", "is", "very", q]][rng.integers(5)])
    return out


@pytest.fixture(scope="module")
def brain():
    brain = WordKinds(seed=1, n_kinds=8, n_neighbours=40)
    brain.NIGHTS = 60     # so few words need more thinking back than thousands do
    brain.listen(small_talk(3000), often=20, unfamiliar=frozenset({"thing0", "act0", "quality0"}))
    return brain


def test_words_used_alike_get_the_same_kind_without_being_told(brain):
    kinds = [{brain.kind(w) for w in group[1:]} for group in (THINGS, ACTIONS, QUALITIES)]
    assert None not in set.union(*kinds)
    assert not kinds[0] & kinds[1] and not kinds[0] & kinds[2] and not kinds[1] & kinds[2]
    assert brain.net.verify_dales_law()


def test_a_new_word_is_placed_by_how_it_is_used(brain):
    for word, like, sentence in (("blick", THINGS, "the blick is"), ("dax", ACTIONS, "you dax the"), ("wug", QUALITIES, "is very wug")):
        assert brain.kind(word) is None
        for _ in range(2):
            brain.hear(sentence.split())
        assert brain.kind(word) in {brain.kind(w) for w in like[1:]}


def test_words_in_their_usual_places_are_more_at_home(brain):
    good = ["the thing3 is quality2", "you act4 the thing5", "it is very quality7", "a quality2 thing9 can act3 it"]
    scrambled = ["quality2 the is thing3", "the you thing5 act4", "very it quality7 is", "it act3 a can thing9 quality2"]
    scores = brain.at_home([x.split() for x in good + scrambled])
    assert all(a > b for a, b in zip(scores[:4], scores[4:]))
    assert brain.at_home([[], ["never", "heard"]]) == [0.0, 0.0]


def test_both_engines_agree():
    talk = small_talk(1000)
    fast, slow = (WordKinds(seed=2, n_kinds=8, n_neighbours=40, use_cpp=cpp) for cpp in (True, False))
    for brain in (fast, slow):
        brain.NIGHTS = 60
        brain.listen(talk, often=20, places_from=500)
    assert fast.kind_of == slow.kind_of and len(set(fast.kind_of.values())) > 1
    np.testing.assert_allclose(fast.net.syn_weight, slow.net.syn_weight, atol=1e-5)


def test_saved_kinds_are_the_same_when_loaded(brain, tmp_path):
    brain.hear("the zorp is".split())
    brain.save(tmp_path / "kinds.npz")
    loaded = WordKinds.load(tmp_path / "kinds.npz")
    for word in (*THINGS, *ACTIONS, *QUALITIES, "the", "zorp"):
        assert loaded.kind(word) == brain.kind(word)


def test_a_word_no_lesson_had_is_heard_as_the_one_used_most_alike(brain):
    model = SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz")
    listener = Listener(model, word_kinds=brain)
    listener.little = {"act1", "the"}
    assert listener.sort_of("act2") is None and listener.heard_as("act2") == "act1"
    assert listener.sort_of("nonsense") == NEW and listener.heard_as("nonsense") == "nonsense"   # never heard in use
    listener.little = {"the"}
    model.learn_meaning("quality1", "soft")
    listener._stand_ins.clear()
    assert listener.sort_of("quality2") == NEW    # used like a word with a meaning, so worth asking about
    listener.word_kinds = None
    assert listener.heard_as("act2") == "act2"


def test_short_forms_are_heard_as_two_words():
    assert split_word("don't") == ("do", "n't") and split_word("it's") == ("it", "'s") and split_word("gonna") == ("gon", "na")
    assert split_word("'s") == ("'s",) and split_word("dog") == ("dog",)


def test_a_stand_in_that_leads_nowhere_is_given_up(brain):
    talk = Conversation(SpikingCorticalTransformer.load_checkpoint("checkpoints/gpt_latest.npz"), None)
    talk.listener = Listener(talk.model, word_kinds=brain)
    talk.listener.little = {"act1"}
    tried = []

    def react(words):
        tried.append(talk.listener.heard_as("act2"))
        return (LOST if tried[-1] == "act1" else "what does act2 mean ?"), "identify"

    talk._react = react
    assert talk._respond(["act2"]) == ("what does act2 mean ?", "identify") and tried == ["act1", "act2"]
    assert talk.listener.heard_as("act2") == "act1"     # but next time it may be of use


def test_talking_goes_on_when_real_speech_cannot_be_fetched(tmp_path):
    texts, nowhere = tmp_path / "texts", "http://127.0.0.1:9"
    env = {**os.environ, "NEUROGENESIS_TEXTS": str(texts), "HTTPS_PROXY": nowhere, "https_proxy": nowhere}
    code = ("from neurogenesis.language.listening import Listening\nl = Listening()\nassert l.still() or not l.done\n"
            "l._process.wait()\nassert l.heard() == (None, None) and l.done and l.failed\n")
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=60)
    assert not list(texts.iterdir())      # nothing half done is left behind
