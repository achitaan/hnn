"""The circuit that expects what comes next, and the sentence circuit built on it."""

import numpy as np

from neurogenesis.language import corpus
from neurogenesis.language.expecting import Expecting
from neurogenesis.language.grammar import SentenceCircuit


def _toy(rng, n):
    """What comes depends on cue a four times in five; cue b says nothing."""
    items, came = [], []
    for _ in range(n):
        a, b = int(rng.integers(4)), int(rng.integers(4))
        items.append([("a", a), ("b", b)])
        came.append(a if rng.random() < 0.8 else int(rng.integers(4)))
    return items, came


def _taught(use_cpp=True, rounds=25):
    circuit = Expecting(seed=3, n_cues=32, n_next=8, use_cpp=use_cpp)
    circuit.SEEN = 1
    rng = np.random.default_rng(0)
    surprises = [circuit.learn(*_toy(rng, 60), lr=0.1) for _ in range(rounds)]
    return circuit, surprises


def test_expecting_learns_from_its_surprise():
    circuit, surprises = _taught()
    assert np.mean(surprises[-5:]) < 0.75 * surprises[0]
    for a in range(4):
        ids = [circuit._cue_neurons([("a", a), ("b", 0)], learning=False)]
        shares = circuit.shares(circuit.expect(ids))[0]
        assert int(np.argmax(shares)) == circuit.things[a]
        assert shares[circuit.things[a]] > 0.5


def test_expecting_keeps_to_the_rules_of_the_engine():
    circuit, _ = _taught()
    net = circuit.net
    assert net.verify_dales_law()
    g = net.groups["CUE->NEXT"]
    w = net.syn_weight[g.slice]
    assert w.min() >= 0.0 and w.max() <= 2 * circuit.MIDDLE
    assert np.abs(w - circuit.MIDDLE).max() > 0.5    # and it did learn


def test_a_cue_that_adds_nothing_stays_quiet():
    """Because all cues share one error, the cue that says nothing new learns far less than the one that tells."""
    circuit, _ = _taught()
    net, g = circuit.net, circuit.net.groups["CUE->NEXT"]
    cue0 = net.populations["CUE"].start_idx
    spread = {}
    for name in "ab":
        ids = [circuit.cues[(name, i)] for i in range(4)]
        w = np.concatenate([net.syn_weight[g.slice][net.syn_pre[g.slice] == cue0 + i] for i in ids])
        spread[name] = float(np.abs(w - circuit.MIDDLE).mean())
    assert spread["a"] > 2 * spread["b"]


def test_both_engines_expect_alike():
    fast, _ = _taught(use_cpp=True, rounds=3)
    slow, _ = _taught(use_cpp=False, rounds=3)
    ids = [fast._cue_neurons([("a", a), ("b", 1)], learning=False) for a in range(4)]
    assert np.array_equal(fast.expect(ids), slow.expect(ids))


# -- A small language with agreement across a clause -------------------------------
NOUNS = {"dog": "dogs", "cat": "cats", "bird": "birds", "pig": "pigs", "cow": "cows", "duck": "ducks"}
VERBS = {"sees": "see", "likes": "like", "hears": "hear"}
KIND = {**{n: 0 for n in NOUNS}, **{n: 1 for n in NOUNS.values()}, **{v: 2 for v in VERBS}, **{v: 3 for v in VERBS.values()},
        "big": 4, "small": 4, "loud": 4}
COMMON = ["the", "that", "is", "are", "."]


def _sentence(rng, subject, plural, inner, inner_plural, verb, quality):
    s = ["the", NOUNS[subject] if plural else subject, "that", "the", NOUNS[inner] if inner_plural else inner,
         VERBS[verb] if inner_plural else verb, "are" if plural else "is", quality, "."]
    return tuple(s)


def _language(rng, n, allowed):
    out = []
    while len(out) < n:
        subject, inner = rng.choice(list(NOUNS), 2, replace=False)
        if allowed(subject, inner):
            out.append(_sentence(rng, subject, rng.random() < 0.5, inner, rng.random() < 0.5,
                                 str(rng.choice(list(VERBS))), str(rng.choice(["big", "small", "loud"]))))
    return out


def test_sentence_circuit_learns_agreement_across_a_clause():
    """
    "the dogs that the cat sees are big": the verb must agree with the first noun, not the nearest.
    Tested with pairs of nouns it never heard together.
    """
    rng = np.random.default_rng(1)
    unheard = {("dog", "cat"), ("bird", "pig"), ("cow", "duck"), ("cat", "cow")}
    heard = _language(rng, 700, lambda a, b: (a, b) not in unheard)
    circuit = SentenceCircuit(KIND, COMMON, seed=1)
    circuit.expecting.SEEN = 1
    circuit.listen(heard)
    good = _language(rng, 40, lambda a, b: (a, b) in unheard)
    assert not set(good) & set(heard)
    wrong_number = [tuple("is" if w == "are" else "are" if w == "is" else w for w in s) for s in good]
    wrong_order = [corpus.swapped(s, rng) for s in good]
    assert circuit.prefers(list(zip(good, wrong_number))).mean() > 0.9
    assert circuit.prefers(list(zip(good, wrong_order))).mean() > 0.9


def test_words_of_unknown_kind_are_passed_over_or_guessed():
    circuit = SentenceCircuit(KIND, COMMON, seed=1)
    assert circuit.thing("the") == "the" and circuit.thing("dog") == ("kind", 0) and circuit.thing("blick") is None
    guessing = SentenceCircuit(KIND, COMMON, seed=1, guess=lambda words: {w: 1 for w in words})
    guessing.wrongness([("the", "blicks", "are", "big", ".")])
    assert guessing.thing("blicks") == ("kind", 1)


def test_swapped_changes_only_the_order():
    rng = np.random.default_rng(0)
    s = ("where", "is", "the", "little", "dog", "?")
    for _ in range(10):
        t = corpus.swapped(s, rng)
        assert t != s and sorted(t) == sorted(s) and t[-1] == "?"


def test_a_saved_circuit_judges_as_before(tmp_path):
    from neurogenesis.language.kinds import WordKinds, company

    rng = np.random.default_rng(2)
    heard = _language(rng, 150, lambda a, b: True)
    words = sorted({w for s in heard for w in s})
    kinds = WordKinds(6, seed=2)
    kinds.learn(company(heard, words, n_context=10, n_cues=6), {w: 1.0 for w in words})
    circuit = SentenceCircuit(kinds.kind_of, COMMON, seed=2, guess=kinds.guess)
    circuit.expecting = type(circuit.expecting)(seed=2, n_cues=64, n_next=8)   # small, so that it has to grow
    circuit.expecting.SEEN = 1
    circuit.listen(heard)
    assert len(circuit.expecting.sizes) > 1
    test = _language(rng, 12, lambda a, b: True) + [("the", "blicks", "that", "the", "dog", "sees", "are", "wuggy", ".")]
    path = tmp_path / "ear.npz"
    circuit.save(path)
    again = SentenceCircuit.load(path)
    assert np.array_equal(again.wrongness(test), circuit.wrongness(test))
    assert again.thing("blicks") == circuit.thing("blicks") is not None
    assert again.expecting.backend == again.guess.__self__.sorter.backend == "cpp"
    python = SentenceCircuit.load(path, use_cpp=False)
    assert python.expecting.backend == python.guess.__self__.sorter.backend == "python"
    np.testing.assert_array_equal(python.wrongness(test[-1:]), again.wrongness(test[-1:]))


def test_batched_learning_matches_every_word_of_an_eager_replay():
    """Unknown words, boundaries inside a sentence and a short last batch must keep the same schedule."""
    def fresh():
        circuit = SentenceCircuit({"dog": 0, "dogs": 1}, ["the", "is", "are", "."], seed=2, size=0.01)
        circuit.expecting = Expecting(seed=2, n_cues=8, n_next=8, room=8)
        circuit.BATCH = 3
        return circuit

    eager, batched = fresh(), fresh()
    heard = [("the", "dog", "is", "new", "."), ("dogs", "are", ".")] * 86
    items, came = [], []
    for sentence in heard:
        for i, word in enumerate(sentence):
            thing = eager.thing(word)
            if thing is not None:
                items.append(eager.cues(sentence, i))
                came.append(thing)
    starts = range(0, len(items), eager.BATCH)
    surprises = []
    for start, lr in zip(starts, np.geomspace(*eager.LR, len(starts))):
        part = slice(start, start + eager.BATCH)
        surprises.append(eager.expecting.learn(items[part], came[part], float(lr)))

    progress = []
    actual = batched.listen(iter(heard), lambda *row: progress.append(row))
    assert actual == np.mean(surprises[-(len(surprises) // 10):])
    assert progress == [(199 * eager.BATCH, len(items), np.mean(surprises[:200]))]
    np.testing.assert_array_equal(batched.expecting.net.syn_weight, eager.expecting.net.syn_weight)
    assert batched.expecting.cues == eager.expecting.cues and not batched.expecting.met
    assert len(batched.expecting.cues) == batched.expecting.room
    judged = batched.word_by_word(heard[0])
    assert judged[3] == ("new", None)
    assert sum(v for _, v in judged if v is not None) == batched.wrongness(heard[:2], batch=3)[0]
    assert batched.word_by_word(()) == []
