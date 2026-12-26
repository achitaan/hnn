"""Target-row placement controls for fixed-weight propagation."""
import numpy as np
import pytest

from benchmarks.propagation import layouts, run


@pytest.mark.parametrize("n,fan_in", [(64, 8), (384, 24), (1024, 64)])
def test_block_fill_preserves_connections_and_each_arrival(n, fan_in):
    weights = layouts.projection(n, fan_in, seed=1)
    assert weights.has_canonical_format
    np.testing.assert_array_equal(np.diff(weights.indptr), fan_in)
    dense = weights.toarray()
    assert np.all((dense >= 0).all(axis=0) | (dense <= 0).all(axis=0))
    ids = run.spike_ids(n, batch=5, active=n // 8, seed=2)
    reference = run.reference(weights.tocsc(), ids)
    for mix in layouts.MIXES:
        placed, inverse = layouts.reorder(weights, mix)
        bsr = placed.tobsr(blocksize=(8, 8))
        assert bsr.nnz == weights.nnz * mix
        np.testing.assert_array_equal(np.count_nonzero(bsr.data, axis=(1, 2)), 64 // mix)
        assert bsr.toarray()[inverse].tobytes() == dense.tobytes()
        actual = run.reference(placed.tocsc(), ids)
        assert actual.edges == reference.edges
        assert actual.ordered[:, inverse].tobytes() == reference.ordered.tobytes()


def test_disjoint_blocks_require_valid_sizes_and_mix():
    for n, fan_in in [(96, 8), (64, 16), (128, 0), (128, 12)]:
        with pytest.raises(ValueError, match="disjoint"):
            layouts.projection(n, fan_in, seed=1)
    with pytest.raises(ValueError, match="mix"):
        layouts.reorder(layouts.projection(64, 8, seed=1), mix=3)
