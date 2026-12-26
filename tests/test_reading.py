"""The spiking reader: it learns what comes next from local plasticity alone."""

import numpy as np

from neurogenesis.reading import benchmark, corpus
from neurogenesis.reading.language_test import BookReader
from neurogenesis.reading.benchmark import Calibration, places_from_chances, sentences
from neurogenesis.reading.ngram import Counts
from neurogenesis.reading.reader import Reader, frequent_pairs

TEXT = "the cat sat on the mat . the dog sat on the rug . the cat saw the dog . the dog saw the cat ."


def _story():
    words = corpus.words_of(TEXT * 6)
    vocab = [corpus.UNKNOWN, corpus.START] + sorted(set(words) - {corpus.START})
    return vocab, corpus.as_numbers([corpus.Story("test", "test", words)], vocab)


def test_words_and_sentences():
    words = corpus.words_of('"Who is _there_?" said the Tulip--softly.')
    assert words == ['"', "who", "is", "there", "?", corpus.START, '"', "said", "the", "tulip", ",", "softly", ".", corpus.START]
    story = [1] + [5] * 8 + [1] + [6] * 3 + [1]
    assert sentences(story) == [(1, 9)]


def test_reader_learns_what_comes_next():
    vocab, stories = _story()
    reader = Reader(len(vocab), seed=3, pairs=frequent_pairs(stories))
    before = reader.read(stories, lr=0.2)
    after = reader.read(stories, lr=0.2)
    assert after > before and after > 0.6
    assert reader.net.verify_dales_law()
    story = stories[0]
    i = next(i for i in range(3, len(story)) if vocab[story[i - 1]] == "on")
    assert vocab[int(reader.guess([reader.cues(story, i)])[0])] == "the"
    place = reader.order([reader.cues(story, i)])[0]
    assert place[vocab.index("the")] == 0 and sorted(place[2:]) == list(range(len(vocab) - 2))


def test_only_expected_words_weaken():
    vocab, stories = _story()
    reader = Reader(len(vocab), seed=3)
    cues = reader.cues(stories[0], 5)
    right, other = vocab.index("mat"), vocab.index("rug")
    for _ in range(5):
        reader.learn([cues], [other], [[]], lr=0.3)
    grown = reader.weights()["NEAR1"][:, other].sum()
    reader.learn([cues], [right], [[other]], lr=0.3)
    assert reader.weights()["NEAR1"][:, other].sum() < grown
    assert reader.weights()["NEAR1"][:, right].sum() > 0


def test_counts_and_calibration():
    vocab, stories = _story()
    model = Counts(len(vocab), 3)
    model.read(stories)
    story = stories[0]
    i = next(i for i in range(3, len(story)) if vocab[story[i - 1]] == "on")
    p = model.chances(story, i)
    assert abs(p.sum() - 1.0) < 1e-6 and vocab[int(p.argmax())] == "the"
    assert places_from_chances(p[None])[0, p.argmax()] == 0
    chance = Calibration(np.array([0, 0, 0, 1, 5]), 20).chance
    assert abs(chance.sum() - 1.0) < 1e-9 and chance[0] > chance[10]


def test_batches_give_the_same_predictions_as_separate_words():
    words = np.random.default_rng(1).integers(2, 15, 200).tolist()
    reader = Reader(15, seed=1)
    reader.read([words], lr=0.05)
    cues = [reader.cues(words, i) for i in range(1, 64)]
    assert np.array_equal(reader.guess(cues), [reader.guess([c])[0] for c in cues])
    assert reader.expect(cues) == [reader.expect([c])[0] for c in cues]
    assert np.array_equal(reader.order(cues), [reader.order([c])[0] for c in cues])


def test_many_wrong_guesses_cannot_cut_off_the_right_word():
    reader = Reader(100, seed=1)
    cues = reader.cues([1, 2], 1)
    reader.learn([cues], [2], [list(range(3, 90))], lr=0.1)
    assert reader.weights()["NEAR1"][1, 2] > 0


def test_calibration_puts_all_probability_on_predictable_words():
    n_words = 20
    calibration = Calibration(np.arange(n_words - 2), n_words)
    # The unknown word and sentence start have no pacing input and can never win.
    assert np.isclose(calibration(np.arange(n_words - 2)).sum(), 1.0)
    assert np.array_equal(calibration(np.array([n_words - 2, n_words - 1])), [0.0, 0.0])


def test_reader_engines_predict_the_same_words():
    stories = [[1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 2, 3, 4]]
    readers = [Reader(8, seed=1, pairs=frequent_pairs(stories), use_cpp=cpp) for cpp in (True, False)]
    for reader in readers:
        reader.read(stories, lr=0.05)
        assert reader.net.verify_dales_law()
    fast, slow = readers
    cues = [fast.cues(stories[0], i) for i in range(1, 8)]
    np.testing.assert_allclose(fast.net.syn_weight, slow.net.syn_weight, atol=1e-6)
    assert np.array_equal(fast.guess(cues), slow.guess(cues))
    assert np.array_equal(fast.order(cues), slow.order(cues))


def test_shared_language_reader_uses_only_reading_and_tuning_stories(monkeypatch):
    read = corpus.Story("book", "read", corpus.words_of(TEXT * 2))
    tune = corpus.Story("book", "tune", corpus.words_of("the bear sat on the mat ."))
    # The final split is deliberately unusable. Constructing the judge must leave it alone.
    monkeypatch.setattr(corpus, "load", lambda: ([read], [tune], [object()]))
    monkeypatch.setattr(benchmark, "N_WORDS", len(_story()[0]))
    reader = BookReader(seed=1)
    assert "bear" not in reader.index
    assert np.isfinite(reader.judge(["the cat sat .", "a unicorn smiled ."])).all()
