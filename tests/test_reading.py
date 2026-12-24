"""The spiking reader: it learns what comes next from local plasticity alone."""

import numpy as np

from neurogenesis.reading import corpus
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
