"""Exercise a threshold where arrival order matters even without delays or learning."""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy import sparse

if __package__:
    from . import run
else:  # standalone, with run.py and kernels.cu beside this file
    import run


def example():
    """Two opposite arrival orders encode exactly the same column of unit spikes."""
    # The eight stored float32 weights add to exactly one in float64. Forward
    # float32 accumulation lands one representable value below one, reverse at one.
    weights = np.array([.01, .01, .05, .12, .20, .20, .20, .21], np.float32)
    n = 256
    matrix = sparse.csr_matrix((np.tile(weights, n), np.tile(np.arange(8, dtype=np.int32), n),
                                np.arange(n + 1, dtype=np.int32) * 8), shape=(n, n))
    ids = np.array([range(8), range(7, -1, -1)], dtype=np.int32)
    return matrix, ids


def compare(cuda):
    lib = run.build(cuda)
    environment = run.environment(lib, cuda)
    matrix, ids = example()
    matrices, _ = run.prepare(matrix, cuda)
    ref = run.reference(matrices["active"], ids)
    n = matrix.shape[0]
    if not (np.all(ref.high == 1) and np.all(ref.ordered[0] < 1) and np.all(ref.ordered[1] == 1)):
        raise AssertionError("unexpected float32 arithmetic for the threshold example")
    case = run.run_case(lib, matrices, ids, samples=3, cuda=cuda)
    fields = ("changed_vs_ordered_fp32", "max_abs_vs_fp64", "threshold_1_flips")
    return {
        "environment": environment, "targets": n, "ids": ids.tolist(),
        "weights_fp32": matrix.data[:8].tolist(), "exact_sum": float(ref.high[0, 0]),
        "ordered_sums": ref.ordered[:, 0].tolist(),
        "results": {k: {name: v[name] for name in fields} for k, v in case["results"].items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.cuda), allow_nan=False, indent=2) + "\n")
