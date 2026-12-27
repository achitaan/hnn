# How much do smaller events help?

The [new scheduler](engine-performance.md#what-changed) changes the handling of future inputs and reduces two record sizes. To measure the effect of size, we kept the revised algorithm and added padding to bring the records back to their original widths.

| Build | Pending event | Cached active edge | Queue |
|---|---:|---:|---|
| Original | 32 bytes | 16 bytes | Before [the scheduling changes](engine-performance.md) |
| Padded | 32 bytes | 16 bytes | Revised |
| Compact | 24 bytes | 12 bytes | Revised, as shipped in source |

The compact build beat the padded build in **39 of 40** paired [timing comparisons](../results/engine_padding_dev.json), with a median speedup of **1.042×**. The median was 1.041× on the EPYC 9655 and 1.049× on the EPYC 4564P. The only loss was 0.9993× on the 4564P at seed 17 with 99% weak edges. Comparing the compact binary with itself gave a median of 1.0005× and a range of 0.984× to 1.034×.

## Where record size mattered

- For sorted inputs at 1,024 cells with learning off, the padded revision lost to the original on both seeds and both hosts. Shrinking the records recovered that loss. The compact version won all four, though the median gain over the original was only 1.5%.
- With many probes, both the scheduling changes and the smaller records helped. Relative to the padded build, reducing the widths gave another 1.140×.
- With all inputs at zero on 4,096 cells, the main gain came from collecting and sorting the initial burst once. Even with padding the revised engine gave 5.394×. This case deliberately stresses insertion of equal times.
- Results vary with the workload. These ten cases emphasize the queue. For an estimate across more networks, use the [1,080 comparisons](engine-performance.md#measured-gains-and-losses).

The first three numeric columns below are measured wall speedups, each relative to the build on the left of the arrow. The last two are changes in simulated first-level data cache misses for the compact build compared with the indicated starting build. A negative change means fewer misses.

| Case and input | Neurons | Fan-out | Original → padded | Padded → compact | Original → compact | Misses vs original | Misses vs padded |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0. Sorted | 1,024 | 64 | 0.945× | 1.073× | 1.015× | −9.1% | −9.0% |
| 1. Sorted, learning | 1,024 | 64 | 0.982× | 1.038× | 1.025× | −3.3% | −3.3% |
| 2. Shuffled | 512 | 64 | 0.984× | 1.046× | 1.033× | −14.2% | −14.1% |
| 3. Widely spaced | 512 | 8 | 1.415× | 1.040× | 1.491× | −14.4% | −11.0% |
| 4. Many probes | 256 | 8 | 2.137× | 1.140× | 2.431× | −34.8% | −21.9% |
| 5. All at zero | 4,096 | 8 | 5.394× | 1.035× | 5.679× | −94.7% | −4.9% |
| 6. Sorted | 4,096 | 8 | 1.074× | 1.043× | 1.120× | −5.5% | −4.8% |
| 7. Sorted, learning | 4,096 | 64 | 0.994× | 1.043× | 1.034× | −2.9% | −2.9% |
| 8. Sorted | 128 | 8 | 0.984× | 1.048× | 1.048× | −4.5% | −2.1% |
| 9. Sorted, 99% weak | 4,096 | 64 | 1.102× | 1.017× | 1.127× | −1.5% | −1.5% |

Relative to the original build, the compact build reduced simulated first-level data misses on all 20 networks. The median reduction was 7.5%. Relative to the padded build, it reduced misses on 19 of 20 networks with a median reduction of 4.8%. The exception was the 128-cell case at seed 17, where the count rose from 724 to 734. Across individual timing pairs, the compact version beat the padded one 688 times out of 800. The only loss against the original in the 40 case medians was 0.991× on the 4564P in that 128-cell case.

The [simulation](../results/engine_cache_dev.json) uses Cachegrind's model of separate 32 KiB, eight-way first-level instruction and data caches, with an 8 MiB 16-way last-level cache and 64-byte lines. It counts one native call per build in a new process. The first call initializes scratch space before instrumentation starts, so simulated caches start empty even though the arrays already exist. Data misses count reads plus writes. The table gives the mean of the two within-seed percentage changes.

Cachegrind models virtual addresses and omits effects such as hardware prefetching and contention. Its counts help explain trends. Padding can also affect generated instructions, so the timing difference includes more than cache misses. The original-to-padded comparison includes every other change in the revised engine.

## How we compared the builds

Two separate RunPod machines each exposed four logical CPUs. We used one worker on one network and the same x86-64-v3 binaries on both machines. Both ran Python 3.12.16 and NumPy 2.3.5. For each of two seeds, 1 and 17, we timed four separate comparisons per case, including the control. We reversed their order at seed 17 and reversed the case order on the second host. Each comparison alternated which build ran first for 20 pairs after one warmup. Take the median of the paired ratios, then the median of the four host and seed results. These columns come from separate timings, so their medians need not multiply.

Cases 1 and 7 enable learning. Each timing uses one episode for learning, 256 episodes for the tiny 128-neuron case and four for other inference cases. State resets before each episode. Edge reuse across calls is off. The same graph, initial weights and burst times are used for every build. The first five cases also appear in the [sampling profile](engine-performance.md#where-cpu-time-went). All ten use the [recurrent network generator](engine-performance.md#native-matrix).

The harness checked the spike traces, state, counts and weights for every episode of the warmup and for the last episode in each timed group. We also ran each simulated case directly outside Valgrind and compared the digests with both remote hosts. All three builds agreed on 48,382 spikes, 1,359,276 synaptic operations and 282,432 changed weights summed over the 20 distinct networks, counting each once.

## Reproduce the comparison

Start with `run`, `flags`, `baseline.so` and `candidate.so` from the [native build instructions](engine-performance.md#reproduce-the-measurements). Stay in that Bash session at the repository root. The padding uses unnamed bit fields. A failed size or alignment check means this control is unsuitable for the target ABI.

```bash
set -e
cp "$run/candidate.so" "$run/revision.so"
cp benchmarks/engine/bench.py "$run/bench.py"
sed -e '/^struct SpikeEvent {$/,/^};$/s/^};$/    uint64_t : 64;\n};/' \
    -e '/^struct ActiveEdge {$/,/^};$/s/^};$/    uint32_t : 32;\n};/' \
    neurogenesis/engine/spiking_core.cpp > "$run/padded.cpp"
cat >> "$run/padded.cpp" <<'CPP'

static_assert(sizeof(SpikeEvent) == 32 && alignof(SpikeEvent) == 8);
static_assert(sizeof(ActiveEdge) == 16 && alignof(ActiveEdge) == 4);
CPP
g++ "${flags[@]}" "$run/padded.cpp" -o "$run/padded.so"
```

### Timing the three builds

The [native harness](../benchmarks/engine/bench.py) constructs a separate recurrent network for each case. Use the following wrapper to run on one machine. Set `reverse=1` on the second machine to reverse the workload order. The timed machine needs Python, NumPy, the two benchmark scripts and the three shared libraries. Run the last line in a fresh directory for each host to retain both reports.

```bash
cat > "$run/widths.py" <<'PY'
"""Pair the three engine layouts on the same synthetic trials."""
import hashlib
import json
from pathlib import Path
import sys

from bench import Trial, compare, describe_host, load

patterns = [
    ("sorted", False, 1024, 64, .125, 4), ("sorted", True, 1024, 64, .125, 4),
    ("shuffled", False, 512, 64, .75, 4), ("gapped", False, 512, 8, .25, 16),
    ("probes", False, 256, 8, .125, 16), ("coincident", False, 4096, 8, 1., 1),
    ("sorted", False, 4096, 8, .5, 4), ("sorted", True, 4096, 64, .5, 4),
    ("sorted", False, 128, 8, .05, 4), ("sorted", False, 4096, 64, .125, 4),
]
files = {k: Path(k + ".so") for k in ("baseline", "padded", "revision")}
calls = {k: load(p) for k, p in files.items()}
pairs = [("baseline", "padded"), ("padded", "revision"),
         ("baseline", "revision"), ("revision", "revision")]
out = dict(host=describe_host(), repeats=20, rows=[],
           libraries={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()})
reverse = int(sys.argv[1])
out["reverse"] = reverse
for seed in (1, 17):
    for i in (reversed(range(10)) if reverse else range(10)):
        pattern, learning, n, k, activity, bursts = patterns[i]
        weak = .99 if i == 9 else 0.
        t = Trial(n, k, activity, weak, bursts, pattern, learning, seed)
        iterations = 1 if learning else 256 if n == 128 else 4
        ref = None
        for a, b in (reversed(pairs) if seed == 17 else pairs):
            kernels = {"baseline": calls[a], "candidate": calls[b]}
            r = compare([t], kernels, 1, iterations, 20, learning, False)
            if ref is None:
                ref = r["digest"]
            if ref != r["digest"]:
                raise AssertionError("Simulation changed between pairs")
            out["rows"].append(dict(seed=seed, case=i, left=a, right=b, pattern=pattern,
                                    learning=learning, neurons=n, fanout=k, weak=weak,
                                    bursts=bursts, activity=activity, iterations=iterations, **r))
        print(seed, i, "passed", flush=True)
Path("widths.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
PY
reverse=0
(cd "$run" && python widths.py "$reverse")
```

Each row of `widths.json` names the two builds in `left` and `right`. The harness calls their timings `baseline` and `candidate`, in that order, even for the control. For each row divide the 20 left wall times by the corresponding right wall times and take the median. Use the same procedure for process CPU times. Group by workload and comparison before taking a median across hosts and seeds.

### Simulating the caches

On Linux x86-64 with Valgrind 3.24.0 and its headers, build a wrapper with the kernel's argument types. The wrapper enables instrumentation for the call and its callees. The rest of the Python process runs with instrumentation disabled. Keep both the time measurements and their initial checks outside Valgrind.

```bash
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
{
    echo '#include <cstdint>'
    echo '#include <valgrind/cachegrind.h>'
    sed -n '/^int run_event_driven_sim(/,/^)/{s/^) .*/);/;p;}' neurogenesis/engine/spiking_core.cpp
    cat <<'CPP'
template<class... A> int measured(int (*kernel)(A...), A... args) {
    CACHEGRIND_START_INSTRUMENTATION;
    int result = kernel(args...);
    CACHEGRIND_STOP_INSTRUMENTATION;
    return result;
}
template<class... A> auto wrapper(int (*)(A...)) { return &measured<A...>; }
extern "C" auto get_wrapper() {
    return wrapper(static_cast<decltype(&run_event_driven_sim)>(nullptr));
}
CPP
} | g++ -O3 -std=c++17 -x c++ -shared -fPIC - -o "$run/measure.so"
cat > "$run/measure.py" <<'PY'
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from benchmarks.engine.bench import Trial, load

patterns = [
    ("sorted", False, 1024, 64, .125, 4), ("sorted", True, 1024, 64, .125, 4),
    ("shuffled", False, 512, 64, .75, 4), ("gapped", False, 512, 8, .25, 16),
    ("probes", False, 256, 8, .125, 16), ("coincident", False, 4096, 8, 1., 1),
    ("sorted", False, 4096, 8, .5, 4), ("sorted", True, 4096, 64, .5, 4),
    ("sorted", False, 128, 8, .05, 4), ("sorted", False, 4096, 64, .125, 4),
]
lib, seed, case = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
pattern, learning, n, k, activity, bursts = patterns[case]
weak = .99 if case == 9 else 0.
test = Trial(n, k, activity, weak, bursts, pattern, learning, seed)
kernel = load(lib)
bridge = ct.CDLL(str(Path(__file__).with_name("measure.so").resolve()))
bridge.get_wrapper.restype = ct.c_void_p
wrapped = ct.CFUNCTYPE(ct.c_int)(bridge.get_wrapper())
test.run(kernel)
expected = test.check(learning)
np.copyto(test.weight, test.initial)
if wrapped(kernel, *test.native) or test.check(learning) != expected:
    raise AssertionError("Measurement changed the simulation")
print(json.dumps(dict(seed=seed, case=case, pattern=pattern, learning=learning,
                      neurons=n, fanout=k, activity=activity, bursts=bursts, weak=weak,
                      result=expected, sha256=hashlib.sha256(lib.read_bytes()).hexdigest())))
PY
for seed in 1 17; do
    for case in {0..9}; do
        for build in baseline padded revision; do
            file="$run/$build-$seed-$case"
            args=("$run/measure.py" "$run/$build.so" "$seed" "$case")
            python "${args[@]}" > "$file.native"
            valgrind --tool=cachegrind --cache-sim=yes --branch-sim=yes \
                --instr-at-start=no --D1=32768,8,64 --I1=32768,8,64 --LL=8388608,16,64 \
                --cachegrind-out-file="$file.cg" python "${args[@]}" > "$file.json" 2> "$file.log"
            cmp "$file.native" "$file.json"
        done
        echo "$seed $case measured"
    done
done
```

Each `.cg` file begins with the simulated cache sizes and an `events` line giving the column order in the final `summary` line. Add `D1mr` and `D1mw` for first-level data misses, and `DLmr` and `DLmw` for last-level data misses. Use `Ir` for instructions. The JSON output for each case includes the trial digest, emitted spike count, synaptic operations and number of changed weights, in that order.

```bash
python - "$run" <<'PY'
from pathlib import Path
from statistics import mean
import hashlib, json, sys

root = Path(sys.argv[1])
timing = json.loads((root / "widths.json").read_text())
for case in range(10):
    deltas = []
    for seed in (1, 17):
        d1 = []
        states = []
        for name in ("baseline", "padded", "revision"):
            path = root / f"{name}-{seed}-{case}"
            d = json.loads(path.with_suffix(".json").read_text())
            states.append(d["result"])
            assert d["sha256"] == timing["libraries"][name]
            lines = path.with_suffix(".cg").read_text().splitlines()
            keys = next(s for s in lines if s.startswith("events:")).split()[1:]
            counts = dict(zip(keys, map(int, lines[-1].split()[1:]), strict=True))
            d1.append(counts["D1mr"] + counts["D1mw"])
        assert states[0] == states[1] == states[2]
        rows = [r for r in timing["rows"] if r["seed"] == seed and r["case"] == case]
        assert len(rows) == 4
        assert all(r["digest"] == hashlib.sha256(states[0][0].encode()).hexdigest() for r in rows)
        deltas.append([100 * (d1[2] / v - 1) for v in d1[:2]])
    print(case, *(round(mean(x), 1) for x in zip(*deltas)))
PY
```

The single-network timing harness hashes the hexadecimal digest of the trial once more. This is how it combines multiple networks in a batch. Paths and allocation layout can change the counts between runs. Compare the builds in the same environment.
