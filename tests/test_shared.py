import numpy as np
import pytest

from neurogenesis.shared.experience import FELT, N_FELT, Diary, Episode, Moment, join, split
from neurogenesis.shared.scoring import carried_over, paired


def episode(i: int, where: str = "home") -> Episode:
    felt = np.full(N_FELT, i / 10, np.float32)
    felt[-1] = np.nan
    return Episode(Moment(felt, frozenset({("place", i), ("harm", False)})), "use", Moment(felt + 0.01, frozenset({("lid", "open")})),
                   where, "stove" if i % 2 else None, ("i", "heat", "it"))


def test_the_senses_have_the_order_that_consequences_uses():
    consequences = pytest.importorskip("neurogenesis.brain.consequences")
    assert FELT == consequences.FELT
    felt = np.arange(N_FELT, dtype=np.float32)
    assert np.array_equal(join(split(felt)), felt) and np.array_equal(join(split(felt)), consequences._join(split(felt)))


def test_a_sense_that_is_missing_is_unknown():
    felt = np.arange(N_FELT, dtype=np.float32)
    assert np.array_equal(join(split(felt)), felt)
    assert np.isnan(join({"touch": np.zeros(8)})[8:]).all()


def test_a_diary_survives_saving(tmp_path):
    diary = Diary([episode(i) for i in range(4)])
    diary.save(tmp_path / "diary.npz")
    again = Diary.load(tmp_path / "diary.npz")
    for a, b in zip(diary, again, strict=True):
        assert (a.action, a.where, a.using, a.words, a.before.facts, a.after.facts) == (b.action, b.where, b.using, b.words, b.before.facts, b.after.facts)
        np.testing.assert_array_equal(a.before.felt, b.before.felt)
        np.testing.assert_array_equal(a.after.felt, b.after.felt)
    Diary().save(tmp_path / "empty.npz")
    assert len(Diary.load(tmp_path / "empty.npz")) == 0


def test_parts_and_shuffled_diaries_leave_the_diary_alone():
    diary = Diary([episode(i, "home" if i < 5 else "bench") for i in range(8)])
    assert len(diary.only(lambda e: e.where == "bench")) == 3
    mixed = diary.shuffled(np.random.default_rng(0))
    assert [e.before for e in mixed] == [e.before for e in diary] and [e.after for e in mixed] != [e.after for e in diary]
    assert len(diary) == 8


def test_a_moment_needs_all_sensations():
    with pytest.raises(ValueError):
        Moment(np.zeros(3))


def test_a_difference_is_only_real_if_it_holds_across_brains():
    before = np.array([0.5, 0.6, 0.7, 0.4])
    assert paired(before + [0.10, 0.11, 0.09, 0.10], before).better
    noisy = paired(before + [0.3, -0.3, 0.2, -0.1], before)
    assert not noisy.better and not noisy.worse_than(0.02)
    assert paired(before - [0.10, 0.11, 0.09, 0.10], before).worse_than(0.02)


def test_carrying_over_must_beat_its_controls():
    never, taught, directly = [0.2, 0.25, 0.22], [0.6, 0.66, 0.61], [0.8, 0.82, 0.79]
    assert carried_over(never, taught, directly, never, never)["carries_over"]
    assert not carried_over(never, taught, directly, taught, never)["carries_over"]      # a wrong lesson helped as much
    assert not carried_over(never, taught, directly, never, taught)["carries_over"]      # it was not in the shared store
    assert not carried_over(never, [0.25, 0.3, 0.27], [0.3, 0.35, 0.32], never, never)["can_be_judged"]


@pytest.mark.parametrize("before", [[0.4], 0.4, [[0.4], [0.5]], [0.4, 0.5, 0.6]])
def test_a_single_score_or_wrong_shape_cannot_stand_in_for_paired_seeds(before):
    with pytest.raises(ValueError, match="same length"):
        paired([0.8, 0.9], before)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_paired_rejects_nonfinite_scores(bad):
    with pytest.raises(ValueError, match="finite"):
        paired([0.1, bad], [0.2, 0.3])


@pytest.mark.parametrize("sure", [0, 1, -0.1, np.nan])
def test_paired_rejects_invalid_confidence(sure):
    with pytest.raises(ValueError, match="confidence"):
        paired([0.1, 0.2], [0.2, 0.3], sure)
