import numpy as np
import pytest

from neurogenesis.shared.experience import N_FELT, Moment
from neurogenesis.shared.words import N_QUALITIES, Meanings

HOT, HEAVY, WET = 0, 4, 3


def thing(rng, **felt):
    row = rng.uniform(0.2, 0.8, N_FELT)
    for name, value in felt.items():
        row[{"hot": HOT, "heavy": HEAVY, "wet": WET}[name]] = value
    return row


def taught(seed=0):
    """Knows "hot", "cold" and "wet" from remembered things, "more" from numbers, and what "more" is worth next to them."""
    rng, words = np.random.default_rng(seed), Meanings()
    memories = []
    for _ in range(120):
        hot, wet = rng.random(), rng.random()
        said = [*(["hot"] if hot > 0.6 else ["cold"] if hot < 0.4 else []), *(["wet"] if wet > 0.6 else [])]
        memories.append((said, thing(rng, hot=hot, wet=wet)))
    words.recall(memories, seed)
    for _ in range(25):
        few, many = np.append(thing(rng), 0.2), np.append(thing(rng), 0.7)
        words.hear_of("this one is more .".split(), many, few)
        words.hear_of("this one is fewer .".split(), few, many)
    for i in range(60):
        word, at = (("hot", HOT), ("wet", WET))[i % 2]
        a, b = (np.append(thing(rng), rng.random()) for _ in range(2))
        words.hear_of(f"this one is more {word} .".split(), *((a, b) if a[at] > b[at] else (b, a)))
    return words, rng


def test_a_word_heard_while_comparing_is_right_for_single_things():
    words, rng = taught()
    for name, at in (("plomy", HOT), ("zumpy", HEAVY)):
        for _ in range(25):
            a, b = thing(rng), thing(rng)
            words.hear(("this", "one", "is", "more", name), *((Moment(a), Moment(b)) if b[at] > a[at] else (Moment(b), Moment(a))))
    assert words.like("plomy", ("hot", "cold", "wet")) == "hot"
    assert words.like("zumpy", ("hot", "cold", "wet")) is None and words.has_own("zumpy")
    assert words.fits("plomy", Moment(thing(rng, hot=0.98))) > 0 > words.fits("plomy", Moment(thing(rng, hot=0.02)))
    assert words.fits("zumpy", Moment(thing(rng, heavy=0.98))) > 0 > words.fits("zumpy", Moment(thing(rng, heavy=0.02)))


def test_a_word_heard_of_single_things_can_compare():
    words, rng = taught()
    for _ in range(25):
        words.hear(("this", "is", "plomy"), Moment(thing(rng, hot=rng.uniform(0.8, 1.0))))
    cool, warm = Moment(thing(rng, hot=0.3)), Moment(thing(rng, hot=0.7))
    assert words.fits("plomy", cool, warm) > 0 > words.fits("plomy", warm, cool)
    assert words.decides("which one is more plomy ?".split()) == "plomy"


def test_more_is_about_number_only_by_itself():
    words, _ = taught()
    assert words.decides("which one is more ?".split()) == "more" and words.about("more") == (N_QUALITIES - 1, 1)
    assert words.decides("which one is more hot ?".split()) == "hot"
    assert words.decides("which one is more plomy ?".split(), unknown=("plomy",)) is None
    assert "more" in words.comparing() and "hot" not in words.comparing()


def test_told_words_take_over_what_is_known_and_wiping_is_putting_back(tmp_path):
    words, rng = taught()
    words.told("plomy", "hot")
    np.testing.assert_array_equal(words.links["plomy"], words.links["hot"])
    words.told("tarvy", "red")
    assert "tarvy" not in words.links
    for _ in range(5):
        words.hear(("i", "zorf", "it"), Moment(thing(rng, hot=0.3)), Moment(thing(rng, hot=0.95)), doing=True)
    np.savez(tmp_path / "words.npz", **words.state())
    with np.load(tmp_path / "words.npz", allow_pickle=False) as data:
        again = Meanings.restore(data)
    for name in ("times_heard", "compares", "trust", "times_done", "met"):
        assert getattr(again, name) == getattr(words, name)
    for w, row in words.links.items():
        np.testing.assert_array_equal(again.links[w], row)
    np.testing.assert_array_equal(again.deeds["zorf"], words.deeds["zorf"])


def test_what_was_not_sensed_teaches_nothing():
    words, rng = taught()
    felt = thing(rng, hot=0.95)
    felt[8:] = np.nan
    words.hear(("this", "is", "plomy"), Moment(felt))
    assert np.isfinite(words.links["plomy"]).all() and not words.links["plomy"][8:].any()


def test_words_for_what_is_done_are_told_apart():
    words, rng = taught()
    for name, at in (("heat", HOT), ("soak", WET), ("zorf", WET)):
        for _ in range(12):
            before = thing(rng)
            after = before.copy()
            after[at] = 0.95
            words.hear(("i", name, "it"), Moment(before), Moment(after), doing=True)
    assert words.deed_like("zorf", ("heat", "soak")) == "soak"
    assert words.strength("zorf") == 0        # what is done is not how something is


def test_a_change_felt_only_in_part_still_teaches_a_word_for_what_is_done():
    words, rng = taught()
    before = thing(rng, hot=0.2)
    after = np.where(np.arange(N_FELT) < 8, before, np.nan)
    after[HOT] = 0.95
    words.hear(("i", "zorf", "it"), Moment(before), Moment(after), doing=True)
    assert np.isfinite(words.deeds["zorf"]).all() and int(np.argmax(words.deeds["zorf"][:N_FELT])) == HOT


def test_a_quality_word_decides_even_when_it_fits_only_most_of_the_time():
    words, _ = taught()
    words.told("plomy", "hot")
    words.trust["plomy"] = (0.35, 15)
    assert words.decides("which one is more plomy ?".split()) == "plomy"
