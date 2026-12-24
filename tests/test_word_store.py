import numpy as np
import pytest

from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.language.word_store import WordStore, letter_pairs, real_words


@pytest.fixture(scope="module")
def lexicon():
    return real_words()


@pytest.fixture(scope="module")
def store(lexicon):
    s = WordStore(seed=3, n_words=256)   # small, so that it has to grow
    for i in range(0, 600, 100):
        s.learn(lexicon[i:i + 100])
    return s


def test_sprouting_leaves_other_synapses_alone():
    net = EventDrivenSpikingNetwork(seed=0)
    for name in "ABC":
        net.add_population(name, "X", 4, is_input=name == "A", heterogeneity=0.0)
    net.add_projection("A->B", "A", "B", connectivity=0.0, delay_range=(1.0, 1.2))
    net.add_projection("B->C", "B", "C", connectivity=1.0, w_init_range=(0.1, 0.9), delay_range=(1.0, 1.2))
    net.compile()
    assert net.groups["A->B"].count == 0
    before = net.get_group_weights_matrix("B->C").copy()
    b0 = net.populations["B"].start_idx
    net.sprout("A->B", np.array([0]), np.array([b0 + 2]), 0.7, np.array([1.1]))
    np.testing.assert_array_equal(net.get_group_weights_matrix("B->C"), before)
    assert net.get_group_weights_matrix("A->B")[0, 2] == np.float32(0.7)
    with pytest.raises(AssertionError):
        net.sprout("A->B", np.array([b0]), np.array([b0]), 0.1, np.array([1.0]))


def test_every_word_has_its_own_letter_pairs(lexicon):
    assert len({tuple(letter_pairs(w)) for w, _ in lexicon}) == len(lexicon) > 30000


def test_hears_describes_and_names_real_words(store, lexicon):
    taught = lexicon[:600]
    words = [w for w, _ in taught]
    assert store.hear(words) == words
    assert store.describe(words) == [set(d) for _, d in taught]
    meaning = {w: set(d) for w, d in taught}
    named = store.name([d for _, d in taught])
    assert np.mean([meaning.get(n) == meaning[w] for n, w in zip(named, words)]) > 0.97


def test_notices_new_words_and_guesses_misspelled_ones(store, lexicon):
    assert store.hear(["wug", "watter"]) == [None, None]
    long = [w for w, _ in lexicon[:600] if len(w) >= 6][:100]
    missing = [w[:3] + w[4:] for w in long]    # the fourth letter left out
    assert np.mean([g == w for g, w in zip(store.hear(missing, certain_only=False), long)]) > 0.85
    assert store.describe(["wug"]) == [set()]


def test_describing_again_adds_to_what_is_known():
    s = WordStore(seed=1, n_words=64)
    s.learn([("wug", ["small", "bird"]), ("dax", ["small", "blue", "tool"])])
    s.learn([("wug", ["blue"])])
    assert s.describe(["wug", "dax"]) == [{"small", "bird", "blue"}, {"small", "blue", "tool"}]
    assert s.name([["small", "blue", "bird"], ["small", "blue", "tool"]]) == ["wug", "dax"]


def test_size_per_word_stays_the_same_and_obeys_the_rules(store):
    assert store.n_synapses / len(store.words) < 35
    assert store.net.verify_dales_law()


def test_saving_keeps_every_word(store, lexicon, tmp_path):
    store.save(tmp_path / "words.npz")
    again = WordStore.load(tmp_path / "words.npz")
    words = [w for w, _ in lexicon[:50]]
    assert again.describe(words) == store.describe(words)
    again.learn([("wug", ["small", "bird"])])
    assert again.describe(["wug"]) == [{"small", "bird"}] and again.describe(words) == store.describe(words)


def test_both_kernels_agree():
    lessons = [("wug", ["small", "bird"]), ("dax", ["blue", "tool"])]
    stores = [WordStore(seed=2, n_words=32, use_cpp=cpp) for cpp in (True, False)]
    for s in stores:
        s.learn(lessons)
        assert s.name([["blue", "tool"]]) == ["dax"]
    np.testing.assert_allclose(stores[0].net.syn_weight, stores[1].net.syn_weight, rtol=1e-6)
