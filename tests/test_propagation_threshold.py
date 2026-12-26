"""A binary activity vector cannot distinguish all float32 arrival histories."""
import numpy as np

from benchmarks.propagation import run, threshold


def test_equal_activity_can_straddle_a_threshold():
    matrix, ids = threshold.example()
    n = matrix.shape[0]
    assert np.array_equal(*run.pack(ids, n))
    reference = run.reference(matrix.tocsc(), ids)
    assert np.all(reference.high == 1)
    assert np.all(reference.ordered[0] == np.nextafter(np.float32(1), np.float32(0)))
    assert np.all(reference.ordered[1] == 1)
    # Whichever common result the two columns get, one decision per target differs.
    same = np.ones_like(reference.ordered)
    assert run.check(same, reference, require_order=False)["threshold_1_flips"] == n
