"""Check every write made by the activity-aware SOUND -> WORD practice update."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from neurogenesis.hearing import ear, sound_update
from neurogenesis.hearing.ear import Ear


def _cues(rng, n, lengths):
    # Deliberately allow duplicates and unsorted cues. A repeated entry must
    # teach twice, including when the same synapse changes in another lesson.
    ids = rng.integers(n, size=sum(lengths), dtype=np.int32)
    return csr_matrix((np.ones(len(ids), np.float32), ids, np.r_[0, np.cumsum(lengths)]),
                      shape=(len(lengths), n))


def _bitwise(left, right):
    assert np.array_equal(left.view(np.uint32), right.view(np.uint32))


def test_two_lesson_cancellation_must_round_after_each_addition():
    table = np.array([[1, 0]], np.float32)
    spikes = csr_matrix(np.ones((2, 1), np.float32))
    change = np.array([[1, -1], [-1, 1]], np.float32)
    sound_update.active_words(table, spikes, change, 2**-24)
    # Adding half an ulp first rounds back to one. Reducing both lessons
    # before touching the synapse would incorrectly leave its weight at one.
    assert table[0, 0] == np.nextafter(np.float32(1), np.float32(0))
    assert table[0, 1] == 0


@pytest.mark.parametrize("seed", range(1, 5))
def test_packed_changes_preserve_repeated_additions(seed):
    rng = np.random.default_rng(seed)
    for words, lengths in ((7, []), (11, [0, 0]), (17, [23, 0, 19, 41, 4]), (597, [1, 58, 9, 0, 59])):
        cues = _cues(rng, 12, lengths)
        expected = rng.standard_normal((12, words), dtype=np.float32)
        actual = expected.copy()
        for lr in (0.0, *np.geomspace(*Ear.LR, 4)):
            change = np.zeros((len(lengths), words), np.float32)
            for i, row in enumerate(change):
                count = (0, 1, 3, 5, 8)[i]
                if count:
                    choices = rng.choice(words, count + 1, replace=False)
                    row[choices[0]], row[choices[1:]] = count, -1
            sound_update.all_words(expected, cues, change, lr)
            if sound_update.separate_rounding(words):
                sound_update.active_words(actual, cues, change, lr)
            else:
                sound_update.update(actual, cues, change, lr)
            _bitwise(actual, expected)


def test_nonunit_spikes_small_tables_and_fused_builds_use_original(monkeypatch):
    def unexpected(*args):
        pytest.fail("unsupported case chose sparse writes")

    monkeypatch.setattr(sound_update, "active_words", unexpected)
    rng = np.random.default_rng(1)
    for words, unit, fused in ((7, True, False), (597, False, False), (597, True, True)):
        monkeypatch.setattr(sound_update, "separate_rounding", lambda width: not fused)
        sound = np.zeros((20_000, words), np.float32)
        spikes = _cues(rng, len(sound), [1024])
        if not unit:
            spikes.data[0] = 0.5
        change = np.zeros((1, words), np.float32)
        change[0, :2] = (1, -1)
        sound_update.update(sound, spikes, change, 0.5)
        assert sound[:, 0].sum() == 0.5 * spikes.data.sum()
        np.testing.assert_array_equal(sound[:, 1], -sound[:, 0])


def test_real_practice_batch_weights_lapses_and_rivals_match(monkeypatch):
    # One group from the six-group ear. No recordings or checkpoint needed.
    words = tuple(map(str, range(597)))
    control, candidate = (Ear(words, seed=1, groups=ear.GROUPS[:1]) for _ in range(2))
    assert control.sound.shape == (20_000, 597)
    rng = np.random.default_rng(2)
    rng.random(dtype=np.float32, out=control.sound)
    control.sound -= 0.5
    candidate.sound[:] = control.sound

    called = []
    active = sound_update.active_words

    def observe(sound, cues, change, lr):
        called.append(cues.nnz)
        assert np.all(np.count_nonzero(change, axis=1) <= Ear.RIVALS + 1)
        active(sound, cues, change, lr)

    monkeypatch.setattr(sound_update, "active_words", observe)
    for batch, lr in zip((1, 17, 65, Ear.BATCH), np.geomspace(*Ear.LR, 4)):
        lengths = rng.integers(50, 750, size=batch)
        lengths[0] = 0
        spikes = _cues(rng, len(control.sound), lengths)
        right = rng.integers(len(words), size=batch)
        other = spikes.copy()
        expected = control._practise(control.sound, spikes, right, lr)
        assert candidate._practise(candidate.sound, other, right, lr, zero_initialized=True) == expected
        assert candidate.rng.bit_generator.state == control.rng.bit_generator.state
        for field in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(other, field), getattr(spikes, field))
        _bitwise(candidate.sound, control.sound)
    assert bool(called) == sound_update.separate_rounding(len(words))


def test_external_table_with_signed_zeros_retains_the_original_writes():
    ear_model = Ear(tuple(map(str, range(384))), n_cells=1500, groups=ear.GROUPS[:1])
    ear_model.sound.fill(-0.0)
    spikes = _cues(np.random.default_rng(2), len(ear_model.sound), [4000])
    ear_model._practise(ear_model.sound, spikes, np.array([0]), 0.02)
    # Untouched entries keep -0. Adding +0 to a cue that fired gives +0.
    touched = spikes.indices[0]
    silent = np.setdiff1d(np.arange(len(ear_model.sound)), spikes.indices)[0]
    assert np.signbit(ear_model.sound[silent]).all()
    values = ear_model.sound[touched]
    assert np.count_nonzero(values) == Ear.RIVALS + 1
    assert not np.signbit(values[values == 0]).any()


def test_small_batches_and_large_workspaces_fall_back(monkeypatch):
    rng = np.random.default_rng(3)
    sound = np.zeros((12_000, 384), np.float32)
    change = np.zeros((1, 384), np.float32)
    change[0, :2] = (1, -1)
    calls = []
    monkeypatch.setattr(sound_update, "all_words", lambda *args: calls.append("full"))
    monkeypatch.setattr(sound_update, "separate_rounding", lambda width: True)
    sound_update.update(sound, _cues(rng, len(sound), [767]), change, 0.02)
    assert calls == ["full"]
    sound_update.update(sound, _cues(rng, len(sound), [768]), change, 0.02)
    assert calls == ["full"] and np.any(sound)
    monkeypatch.setattr(sound_update, "_MAX_SLOTS", 1024)
    sound_update.update(sound, _cues(rng, len(sound), [768]), change, 0.02)
    assert calls == ["full", "full"]


def test_full_training_selects_the_sparse_writer_and_matches_all_learned_arrays(monkeypatch):
    # One real group, large enough for the normal dispatch. No stub for grow,
    # fire, lapses, ranking, practice or the learning schedule.
    words = tuple(map(str, range(384)))
    labels = np.repeat(words[:16], 5)
    loudness = np.random.default_rng(6).standard_normal((80, ear.MOMENTS, ear.BANDS), dtype=np.float32)
    before, after = (Ear(words, seed=3, n_cells=1400, groups=(("level", 5),)) for _ in range(2))
    with monkeypatch.context() as previous:
        previous.setattr(sound_update, "update", sound_update.all_words)
        before.learn(loudness, labels, rounds=2, voices=0)

    batches, retained = [], []
    active = sound_update.active_words
    dispatch = sound_update.update

    def observe_batch(sound, spikes, change, lr):
        batches.append(spikes.nnz)
        dispatch(sound, spikes, change, lr)

    def observe(sound, spikes, change, lr):
        retained.append(spikes.nnz)
        active(sound, spikes, change, lr)

    monkeypatch.setattr(sound_update, "active_words", observe)
    monkeypatch.setattr(sound_update, "update", observe_batch)
    after.learn(loudness, labels, rounds=2, voices=0)
    # After the first round the margin test can leave very few cues to teach.
    assert len(batches) == 2 and batches[0] >= 768
    if sound_update.separate_rounding(len(words)):
        assert retained == [n for n in batches if n >= 768]
    else:
        assert retained == []
    _bitwise(before.sound, after.sound)
    assert before.rng.bit_generator.state == after.rng.bit_generator.state
    left, right = before.groups[0], after.groups[0]
    assert left.rng.bit_generator.state == right.rng.bit_generator.state
    for key in ("mean", "view", "prefers"):
        _bitwise(getattr(left, key), getattr(right, key))
    _bitwise(before.evidence(before.fire(loudness[:2])), after.evidence(after.fire(loudness[:2])))


def test_learning_and_subsequent_word_races_match(monkeypatch):
    # Force both writers on a small ear so the real firing network fits in a unit test.
    words = tuple(map(str, range(12)))
    if not sound_update.separate_rounding(len(words)):
        pytest.skip("SciPy fuses products on this platform, so only the original path is eligible")
    loudness = np.random.default_rng(9).standard_normal((24, ear.MOMENTS, ear.BANDS), dtype=np.float32)
    labels = np.repeat(words, 2)
    recorded = []
    for writer in (sound_update.all_words, sound_update.active_words):
        monkeypatch.setattr(sound_update, "update", writer)
        model = Ear(words, seed=1, n_cells=16, groups=(("level", 5),))
        model.learn(loudness, labels, rounds=3, voices=0)
        net = model._network()
        assert net.verify_dales_law()
        traces = []
        native = net.run

        def trace(*args, **kwargs):
            result = native(*args, **kwargs)
            assert result.is_strictly_sequential() and result.simultaneous_count == 0
            traces.append((result.spike_times.copy(), result.spike_neurons.copy(), result.spike_sources.copy()))
            return result

        monkeypatch.setattr(net, "run", trace)
        heard = model.hear(model.fire(loudness[:1]))
        assert heard.word is not None and heard.simultaneous_count == 0
        recorded.append((model.sound, heard, traces))
    before, after = recorded
    _bitwise(before[0], after[0])
    assert before[1] == after[1]
    assert len(before[2]) == len(after[2]) == 2
    for reference, observed in zip(before[2], after[2]):
        for expected, got in zip(reference, observed):
            np.testing.assert_array_equal(expected, got)
