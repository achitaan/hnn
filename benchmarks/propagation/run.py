"""Compare frozen synaptic current sums. This does not simulate an HNN episode."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
if __name__ == "__main__":
    for var in THREADS:
        os.environ[var] = "1"

import numpy as np
import scipy
from scipy import sparse

# Shared with kernels.cu
BLOCK, TILE = 8, 256
METHODS = ("dense", "csr", "bsr", "active", "active_dense")


def projection(n, fan_in, pattern, seed):
    """W[target, source], signed by source. Same edge count for both layouts."""
    if pattern not in ("random", "blocked") or n % BLOCK or fan_in % BLOCK or not 0 < fan_in <= n:
        raise ValueError("use random or blocked and positive sizes divisible by 8 with fan_in <= n")
    rng = np.random.default_rng([seed, n, fan_in])
    inhibitory = rng.random(n) < 0.2
    width = BLOCK if pattern == "blocked" else 1
    rows, degree = n // width, fan_in // width
    columns = np.stack([rng.choice(rows, degree, replace=False) for _ in range(rows)])
    columns.sort(axis=1)
    if width > 1:
        columns = np.repeat((columns[:, :, None] * width + np.arange(width)).reshape(rows, fan_in),
                            width, axis=0)
    columns = columns.ravel().astype(np.int32)
    values = rng.uniform(0.01, 0.25, size=n * fan_in).astype(np.float32)
    values[inhibitory[columns]] *= -1
    return sparse.csr_matrix((values, columns, np.arange(n + 1, dtype=np.int32) * fan_in), (n, n))


def spike_ids(n, batch, active, seed):
    """Independent unit spikes, unique sources within each sample, in arrival order."""
    rng = np.random.default_rng([seed, n, 0])
    return np.stack([rng.permutation(n)[:active] for _ in range(batch)]).astype(np.int32)


def pack(ids, n, batch_first=True):
    rows = np.arange(len(ids))[:, None]
    x = np.zeros((len(ids), n) if batch_first else (n, len(ids)), np.float32)
    x[(rows, ids) if batch_first else (ids, rows)] = 1
    return x


def tile_starts(outgoing):
    """Offsets into each source's sorted targets for disjoint GPU warps."""
    n = outgoing.shape[0]
    tiles = (n + TILE - 1) // TILE
    which = np.repeat(np.arange(n, dtype=np.int32) * tiles, np.diff(outgoing.indptr))
    which += outgoing.indices // TILE
    counts = np.bincount(which, minlength=n * tiles)
    return np.cumsum(np.r_[0, counts], dtype=np.int32)


@dataclass
class Reference:
    high: np.ndarray
    ordered: np.ndarray
    bound: np.ndarray
    edges: int


def reference(outgoing, ids):
    """Independent scalar order over spikes. A source has no duplicate targets."""
    shape = (len(ids), outgoing.shape[0])
    high, ordered = np.zeros(shape, np.float64), np.zeros(shape, np.float32)
    mass, count = np.zeros(shape, np.float64), np.zeros(shape, np.int32)
    for b, spikes in enumerate(ids):
        for source in spikes:
            lo, hi = outgoing.indptr[source:source + 2]
            targets = outgoing.indices[lo:hi]
            values = outgoing.data[lo:hi]
            high[b, targets] += values
            ordered[b, targets] += values
            mass[b, targets] += np.abs(values)
            count[b, targets] += 1

    # Unit multipliers are exact. At most (count - 1) additions can round.
    # Use a per-result forward error bound, including for cancellation near zero.
    u = np.finfo(np.float32).eps / 2
    q = np.maximum(0, count - 1) * u
    return Reference(high, ordered, mass * q / (1 - q), int(count.sum()))


def check(result, ref, require_order):
    if result.shape != ref.high.shape or result.dtype != np.float32 or not np.isfinite(result).all():
        raise AssertionError("wrong shape, dtype or nonfinite output")
    error = np.abs(result - ref.high)
    if (error > ref.bound).any():
        raise AssertionError(f"exceeds float32 sum bound in {(error > ref.bound).sum()} outputs")
    changed = np.count_nonzero(result.view(np.uint32) != ref.ordered.view(np.uint32))
    if require_order and changed:
        raise AssertionError(f"ordered fan-out changed {changed} outputs")
    return {
        "max_abs_vs_fp64": float(error.max()),
        "max_abs_vs_ordered_fp32": float(np.max(np.abs(result - ref.ordered))),
        "changed_vs_ordered_fp32": int(changed),
        "threshold_1_flips": int(np.count_nonzero((result >= 1) != (ref.ordered >= 1))),
    }


def timed(fn, samples):
    """Warm single-threaded calls. Group very short operations for clock resolution."""
    for _ in range(2):
        fn()
    start = time.perf_counter_ns()
    result = fn()
    repeats = min(64, max(1, 300_000 // max(1, time.perf_counter_ns() - start)))
    times = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        for _ in range(repeats):
            result = fn()
        times.append((time.perf_counter_ns() - start) / (1000 * repeats))
    return result, times, repeats


def prepare(weights, cuda):
    """Convert once from canonical CSR. Record storage including padding and indices."""
    matrices = {"csr": weights}
    costs = {}
    for method, convert in (
        ("csr", lambda: weights),
        ("bsr", lambda: weights.tobsr(blocksize=(BLOCK, BLOCK))),
        ("active", weights.tocsc),
        ("dense", weights.toarray),
        ("active_dense", lambda: weights.T.toarray(order="C")),
    ):
        start = time.perf_counter_ns()
        matrix = matrices[method] = convert()
        us = (time.perf_counter_ns() - start) / 1000
        size = sum(a.nbytes for a in parts(matrix) if a is not None)
        costs[method] = {"pack_us": us if method != "csr" else 0, "bytes": size}
    if cuda:
        start = time.perf_counter_ns()
        offsets = matrices["tiles"] = tile_starts(matrices["active"])
        costs["active"]["gpu_offsets_us"] = (time.perf_counter_ns() - start) / 1000
        costs["active"]["gpu_bytes"] = (
            costs["active"]["bytes"] - matrices["active"].indptr.nbytes + offsets.nbytes
        )
    return matrices, costs


def parts(matrix):
    if isinstance(matrix, np.ndarray):
        return None, None, matrix
    return matrix.indptr, matrix.indices, matrix.data


def pointers(*arrays):
    return [None if a is None else a.ctypes.data_as(ct.c_void_p) for a in arrays]


def build(cuda):
    src = Path(__file__).with_name("kernels.cu")
    command = (["nvcc", "-arch=native", "-Xcompiler=-fPIC,-march=native"] if cuda else
               ["g++", "-x", "c++", "-fPIC", "-march=native"])
    command += ["-std=c++17", "-shared", "-O3", str(src)]
    if cuda:
        command += ["-lcusparse", "-lcublas"]
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "kernels.so"
        subprocess.run(command + ["-o", str(shared)], check=True)
        lib = ct.CDLL(str(shared))
    lib.fanout.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5
    lib.fanout.restype = None
    if cuda:
        lib.gpu_info.argtypes = [ct.c_char_p]
        lib.gpu_bench.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 5 + [ct.c_int] * 2 + [
            ct.c_void_p, ct.c_char_p]
    return lib


def cpu(lib, method, matrix, ids, x, samples):
    if method.startswith("active"):
        y = np.empty((len(ids), matrix.shape[0]), np.float32)
        args = [matrix.shape[0], *ids.shape, *pointers(ids, *parts(matrix), y)]
        _, times, repeats = timed(lambda: lib.fanout(*args), samples)
    else:
        transposed, times, repeats = timed(lambda: matrix @ x, samples)
        y = transposed.T
    return y, {"resident_us": times, "repeats": repeats}


def gpu(lib, method, matrices, ids, x, samples):
    batch, n = x.shape
    ptr, col, values = parts(matrices[method])
    if method == "active":
        ptr = matrices["tiles"]
    data = ids if method.startswith("active") else x
    nnz = values.size if col is None else col.size
    result = np.empty((batch, n), np.float32)
    stats = np.empty(2 + 2 * samples, np.float64)
    error = ct.create_string_buffer(512)
    repeats = 16
    status = lib.gpu_bench(METHODS.index(method), n, batch, ids.shape[1], nnz,
                           *pointers(ptr, col, values, data, result), samples, repeats,
                           stats.ctypes.data, error)
    if status:
        raise RuntimeError(f"{method}, {n=}, {batch=}: {error.value.decode()}")
    if method.startswith("active") and stats[1] != 0:
        raise AssertionError("ordered fan-out varied between GPU repeats")
    return result, {
        "setup_us": float(stats[0]),
        "changed_repeats": int(stats[1]),
        "resident_us": stats[2:2 + samples].tolist(),
        "round_trip_us": stats[2 + samples:].tolist(),
        "repeats": repeats,
        "input_bytes": data.nbytes,
        "output_bytes": result.nbytes,
    }


def run_case(lib, matrices, ids, samples, cuda):
    n = matrices["csr"].shape[0]
    ref = reference(matrices["active"], ids)
    cpu_x, cpu_pack, _ = timed(lambda: pack(ids, n, batch_first=False), samples)
    if cuda:
        gpu_x, gpu_pack, _ = timed(lambda: pack(ids, n), samples)
    results = {}
    for method in METHODS:
        ordered = method.startswith("active")
        for device in (("cpu", "gpu") if cuda else ("cpu",)):
            if device == "cpu":
                y, record = cpu(lib, method, matrices[method], ids, cpu_x, samples)
                pack_us = cpu_pack
            else:
                y, record = gpu(lib, method, matrices, ids, gpu_x, samples)
                pack_us = gpu_pack
            record.update(check(y, ref, ordered))
            record["median_us"] = float(np.median(record["resident_us"]))
            host = record.get("round_trip_us", record["resident_us"])
            packing = 0 if ordered else np.median(pack_us)
            record["estimated_host_us"] = float(packing + np.median(host))
            results[f"{device}_{method}"] = record
    return {
        "batch": len(ids), "active": ids.shape[1], "active_edges": ref.edges,
        "cpu_pack_us": cpu_pack, **({"gpu_pack_us": gpu_pack} if cuda else {}),
        "results": results,
    }


def cases(suite):
    if suite == "smoke":
        sizes = [(384, 24)]
        batches = (1, 8)
    else:
        sizes = [(n, n // divisor) for n in (1024, 2048, 8192) for divisor in (128, 32, 8)]
        batches = (1, 8, 64)
    for n, fan_in in sizes:
        for pattern in ("random", "blocked"):
            activities = (1, n // 8) if suite == "smoke" else (1, n // 64, n // 8)
            yield n, fan_in, pattern, [(b, a) for b in batches for a in activities]


def run_graph(lib, n, fan_in, pattern, workloads, args):
    weights = projection(n, fan_in, pattern, args.seed)
    matrices, costs = prepare(weights, args.cuda)
    graph = {
        "n": n, "pattern": pattern, "fan_in": fan_in, "density": fan_in / n,
        "edges": weights.nnz, "block_fill": weights.nnz / matrices["bsr"].nnz,
        "formats": costs, "cases": [],
    }
    for batch, active in workloads:
        ids = spike_ids(n, batch, active, args.seed)
        graph["cases"].append(run_case(lib, matrices, ids, args.samples, args.cuda))
    return graph


def environment(lib, cuda):
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    model = next((line.split(":", 1)[1].strip() for line in cpuinfo if line.startswith("model name")),
                 platform.machine())
    info = {
        "cpu": model, "system": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "threads": {v: os.environ.get(v) for v in THREADS},
        "g++": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    }
    if cuda:
        message = ct.create_string_buffer(512)
        if lib.gpu_info(message):
            raise RuntimeError(message.value.decode())
        info["gpu"] = message.value.decode()
        info["nvcc"] = subprocess.check_output(["nvcc", "--version"], text=True).splitlines()[-1]
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("smoke", "full"), default="smoke")
    p.add_argument("--cuda", action="store_true", help="include CUDA 12.x methods, fail if unavailable")
    p.add_argument("--samples", type=int, default=7)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.samples < 1 or args.seed < 0:
        p.error("samples must be positive and seed nonnegative")
    lib = build(args.cuda)
    report = {
        "suite": args.suite, "seed": args.seed, "samples": args.samples, "block": BLOCK,
        "tile": TILE, "environment": environment(lib, args.cuda), "graphs": [],
    }
    for n, fan_in, pattern, workloads in cases(args.suite):
        print(f"{n=} {fan_in=} {pattern}", file=sys.stderr, flush=True)
        report["graphs"].append(run_graph(lib, n, fan_in, pattern, workloads, args))
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
