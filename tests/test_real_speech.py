"""Building sentences learned from real speech: reading meanings, what may come next, and learning to say."""

import numpy as np

from neurogenesis.speaking.real_speech import END, Reader, RealSpeaker, may_follow, plain, spell


class FewKinds:
    """A stand-in for `WordKinds`, with kinds as a listener could have found them."""

    def __init__(self):
        groups = {
            0: "ball cup dog cat book shoe",
            1: "red big blue little",
            2: "throw see want like eat",
            3: "fell went ran",
        }
        self.kind_of = {w: k for k, words in groups.items() for w in words.split()}
        self.kind_of.update({w + "s": 0 for w in groups[0].split()})

    def kind(self, word):
        return self.kind_of.get(word)


def corpus(rng, n):
    things, qualities, acts = "ball cup dog cat book shoe".split(), "red big blue little".split(), "throw see want like eat".split()
    out = []
    for _ in range(n):
        t, q, a = (str(rng.choice(x)) for x in (things, qualities, acts))
        out += [
            (("the", t, "is", q), False), (("is", "the", t, q), True), (("you", a, "the", t), False),
            (("the", t, "is", "not", q), False), (("i", a, "the", q, t + "s"), False), (("a", q, t), False),
        ]
    return [out[i] for i in rng.permutation(len(out))]


def test_spelling():
    assert [spell(*x) for x in [("run", "ing"), ("make", "ing"), ("bake", "ed"), ("try", "ed"), ("stop", "ed"), ("box", "s"), ("baby", "s"), ("see", "ing"), ("try", "ing"), ("hot", "er")]] == [
        "running", "making", "baked", "tried", "stopped", "boxes", "babies", "seeing", "trying", "hotter"]
    assert plain(["it", "'s", "n't"]) == ["it", "is", "not"]


def test_reading_takes_away_order_and_little_words():
    reader = Reader(FewKinds(), corpus(np.random.default_rng(0), 200), own=0)
    assert 0 in reader.things and 1 not in reader.things
    m, steps = reader.read(("i", "like", "the", "red", "balls"))
    assert [x.word for x in m.items] == ["i", "like", "red", "ball"]
    assert [x.role for x in m.items] == ["who", "of", "on", "other"]
    assert m.items[3].form == "many" and m.items[3].how == "known"
    assert [s for s, _ in steps] == ["i", "<kind 2>", "the", "<kind 1>", "<kind 0>", "+s"]
    m, _ = reader.read(("the", "dog", "is", "not", "big", "but", "the", "cat", "is"))
    assert m.parts == 2 and m.no == {0} and m.whole == {0, 1}
    assert [x.part for x in m.items] == [0, 0, 1, 1]


def test_nothing_ends_while_something_is_unsaid_and_no_babbling():
    reader = Reader(FewKinds(), corpus(np.random.default_rng(0), 50), own=0)
    m, steps = reader.read(("the", "dog", "is", "not", "big"))
    kinds = {s for s, _ in steps} | {END, "the", "a", "is", "not", "be"}
    assert END not in may_follow(m, steps[:3], kinds)
    assert END in may_follow(m, steps, kinds)
    assert "not" not in may_follow(m, steps, kinds)                  # said as often as meant
    assert "be" not in may_follow(m, [("a", None), ("be", None), ("a", None)], kinds)
    assert "the" not in may_follow(m, [("the", None)], kinds)


def test_learns_to_say_unheard_sentences_from_their_meaning():
    rng = np.random.default_rng(1)
    heard = corpus(rng, 120)
    reader = Reader(FewKinds(), heard, own=0)
    speaker = RealSpeaker(reader, seed=3)
    speaker.learn(heard)
    new = [(("the", "shoe", "is", "not", "blue"), False), (("you", "eat", "the", "book"), False), (("i", "see", "the", "big", "cups"), False)]
    said = speaker.say_again(new)
    assert sum(plain(a) == plain(b) for (a, _), b in zip(new, said)) >= 2, said
