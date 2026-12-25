"""Sizes are settings: today's size is the default, and a larger one grows where it says."""

from neurogenesis.language.expecting import Expecting
from neurogenesis.language.grammar import SentenceCircuit


def test_default_size_is_unchanged():
    c = SentenceCircuit({"a": 0, "b": 1}, ["a", "b"], seed=0)
    assert c.expecting.room == Expecting.ROOM
    assert c.expecting.sizes == [(4096, 256)]


def test_larger_circuit_has_room_for_more():
    words = [f"w{i}" for i in range(2000)]
    c = SentenceCircuit({w: i % 48 for i, w in enumerate(words)}, words, seed=0, size=4.0)
    assert c.expecting.room == 2 * Expecting.ROOM
    assert len(c.own) == 2 * SentenceCircuit.OWN and len(c.familiar) == 2 * SentenceCircuit.FAMILIAR
    c.listen([("w1", "w2", "w3", "."), ("w2", "w1", ".")] * 5)
    assert c.expecting.sizes == [(2 * Expecting.ROOM, 2 * SentenceCircuit.OWN + 48 + 16)]
