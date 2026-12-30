"""Sizes are settings: today's size is the default, and a larger one grows where it says."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from neurogenesis.language import size_benchmark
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


@pytest.mark.parametrize("size", [0, -1, float("inf"), float("nan"), 1e-20])
def test_bad_sizes_never_build_an_empty_circuit(size):
    with pytest.raises(ValueError, match="size"):
        SentenceCircuit({}, [], seed=0, size=size)


@pytest.mark.parametrize("how", ["company", "usage"])
def test_word_kind_budget_applies_to_both_sorters(how):
    from neurogenesis.language.listener import find_kinds

    heard = [("the", "dog", "runs", "."), ("a", "cat", "sits", ".")] * 32
    kinds, _, _ = find_kinds(heard, seed=1, how=how, n_kinds=3)
    assert kinds and set(kinds.values()) <= {0, 1, 2}


def test_size_is_saved_and_older_circuits_still_load(tmp_path):
    sentences = [("the", "dog", "runs", "."), ("the", "dogs", "run", ".")]
    c = SentenceCircuit({}, sorted(set(sum(sentences, ()))), seed=1, size=2)
    c.listen(sentences * 6)
    path = tmp_path / "order.npz"
    c.save(path)
    again = SentenceCircuit.load(path)
    assert again.expecting.room == c.expecting.room != Expecting.ROOM
    np.testing.assert_array_equal(again.wrongness(sentences), c.wrongness(sentences))

    old = Expecting(seed=1, n_cues=8, n_next=4)
    meta = old.state()
    del meta["room"]
    assert Expecting.restore(meta, old.net.syn_weight).room == Expecting.ROOM


def test_wide_listener_keeps_scene_cues_while_learning_and_answering():
    from neurogenesis.mind.gist_size_benchmark import WideGist

    ear = SimpleNamespace(model=SimpleNamespace(backend="cpp"), sort_of=lambda w: None, heard_as=lambda w: w)
    gist = WideGist(ear, None, ("cool", "heat"), seed=1)
    words = "let it sit in the fridge .".split()
    cues = gist.cues(words, around=True)
    assert ("around", "True", "fridge") in cues
    assert ("near", "let", "fridge") in cues and ("three", "in", "the", "fridge") in cues
    assert ("around", "False", "fridge") in gist.cues(words, words, frozenset(), False)
    gist.be_told("cool", words, around=True)
    assert gist.hunch(words, around=True).wants == "cool"


def test_size_comparisons_match_on_the_other_variable_and_seed():
    rows = [
        {"seed": seed, "size": size, "heard": n, "grammar": seed / 10 + size / 100 + (n - 1000) / 1000}
        for size in (1, 2) for n in (1001, 1002) for seed in ((1, 2) if size == 1 else (2, 1))
    ]
    summary = size_benchmark.summarize(rows)
    assert len(summary) == 4
    result = summary["size 2, 1002 heard"]
    assert result["grammar against size 1, 1002"]["low"] == pytest.approx(.01)
    assert result["grammar against size 2, 1001"]["low"] == pytest.approx(.001)
    one = size_benchmark.summarize([r for r in rows if r["seed"] == 1])
    assert all(set(s) == {"grammar"} for s in one.values())


def test_size_ledger_uses_section_scores_without_opening_final_items(tmp_path, monkeypatch):
    ledger = tmp_path / "test.jsonl"
    monkeypatch.setattr(size_benchmark.lock, "LEDGER", ledger)
    scores = {"grammar": 0.75, "vocabulary": 0.5}
    size_benchmark._record({"size 1, 100k heard": scores}, "synthetic")
    entry = json.loads(ledger.read_text())
    assert entry["overall"] == .625 and entry["sections"] == scores and "pairs only" in entry["model"]


def test_practice_job_scores_a_saved_circuit_as_before(tmp_path, monkeypatch):
    from neurogenesis.language_test.items import Pair

    train = [("the", "dog", "runs", "."), ("the", "cat", "sits", ".")] * 10
    test = [("the", "cat", "runs", ".")]
    items = [Pair("grammar", "world/order", "the dog runs .", "runs dog the ."),
             Pair("vocabulary", "real/words", "the cat sits .", "the blick sits .")]
    monkeypatch.setattr(size_benchmark.corpus, "split_childes", lambda seed, n: (train, test))
    monkeypatch.setattr(size_benchmark, "dev_items", lambda: items)
    job = (1, 2, len(train))
    fresh = size_benchmark.run_job(job, tmp_path, False)
    assert size_benchmark.run_job(job, tmp_path, False) == fresh
    assert 0 <= fresh["swapped"] <= 1 and fresh["synapses_used"] < fresh["synapses_made"]


def test_instruction_probe_has_a_disjoint_split_and_a_trigram_control(tmp_path, monkeypatch):
    from neurogenesis.language import instruction_sizes as probe

    train, pairs = probe.examples()
    assert len(train) >= max(probe.BUDGETS) and pairs
    assert set(train).isdisjoint(sentence for pair in pairs for sentence in pair)
    assert all(good != bad and sorted(good) == sorted(bad) for good, bad in pairs)

    # Use a small sample here. The full practice run trains sixteen circuits.
    monkeypatch.setattr(probe, "examples", lambda: (train[:100], pairs[:4]))
    monkeypatch.setattr(probe, "BUDGETS", (10, 20))
    monkeypatch.setattr(probe, "DEV_SEEDS", (1, 2))
    path = tmp_path / "instructions.json"
    assert probe.main(["--out", str(path)]) == 0
    report = json.loads(path.read_text())
    assert not report["final"] and report["pairs"] == 4 and report["word_kind_sentences"] == 20
    assert len(report["rows"]) == 8
    s = report["summary"]["size 2, 20 heard"]
    assert s["swapped against trigram"]["mean"] == pytest.approx(s["swapped"] - s["trigram"])
