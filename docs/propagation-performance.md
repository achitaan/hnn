# Sparse propagation and ordered learning

Use the event queue for HNN firing. With one active source per sample, the CPU
won every case that included going to the GPU and back. The GPU often won on
many independent fixed-weight sums. The [production change](#the-change-in-hnn)
is in speech practice, where we can skip zero updates without changing the order
in which the ear learns.

## What can be combined safely?

In [the delay test](../tests/test_propagation.py), an excitatory source fires at
0.25 ms and sends +1.125 with 1 ms delay. An inhibitory source fires at 0.375 ms
and sends −0.625. The sum is always 0.5, below the target's threshold of 1.

| Inhibitory delay | Target spike | Final excitatory weight with learning |
|---|---|---|
| 1 ms | 1.25 ms | 1.21875 |
| 0.5 ms | None | 1.125 |

The native and Python traces, including sources, times, voltages and thresholds,
agree exactly in both orders, with and without learning. There are no ties or
Dale violations. HNN applies decay, checks threshold and refractory state, and
can teach synapses between arrivals. Even a perfectly rounded sum can lose
that information. The matrix kernels below stay outside the simulator.

The [arrival audit](arrival-timing.md) counted 1,220,017 synaptic deliveries in seven HNN workloads. Only six of the 990,485 arrival times involved multiple sources, each sending to different targets. In a separate 960-lesson comparison, freezing the weight at emission changed 2,732 spike voltages. The times and learned weights still matched on those lessons. A two-neuron example produced an extra spike and changed the final weight from 0.306524 to 1.467752.

## Workloads and measurements

The [runner](../benchmarks/propagation/run.py) uses synthetic directed graphs.
For scale, the default untrained `SpikingCorticalTransformer(seed=1)` has
1,172 sensory neurons and 2,147 cortical neurons. Counting weights with
`abs(net.syn_weight) > np.float32(0.003)` at unit gain gives 27,504 and
54,140 edges respectively, or 2.00% and 1.17% of each square. The nonempty
8 × 8 blocks in neuron order are about 32% and 51% full. These are static
counts before lesions, gating or any episode. The sensory network has 314,886
structural synapses, including weak links which may still learn.

Each sweep crosses 1,024, 2,048 and 8,192 neurons with the following factors.

- Each target receives edges from 1/128, 1/32 or 1/8 of the sources. Each
  source has one sign. Weights have magnitudes from 0.01 to 0.25.
- Edges are random or packed in complete 8 × 8 blocks at equal edge count.
  These two patterns bracket the much more varied connectivity of real groups.
- Each sample contains one active source, 1/64 or 1/8 of the sources, in
  random order without replacement. Each emits one unit impulse.
- Each batch holds 1, 8 or 64 independent samples sharing fixed weights.
  The 162 cases have equal weight in win counts, regardless of frequency in HNN.

For each batch the output is a dense vector of accumulated currents per sample,
starting from zero. All ten methods use the same float32 values and source IDs.

| Method | Single CPU thread | CUDA 12.4 |
|---|---|---|
| Dense | NumPy matrix multiplication | cuBLAS SGEMM, pedantic math |
| Compressed sparse rows (CSR) | SciPy CSR × dense | cuSPARSE SpMM, CSR algorithm 1 |
| Block sparse rows (BSR) | SciPy BSR × dense | cuSPARSE BSRMM, 8 × 8 blocks |
| Active, sparse weights | C++ visits only the active sources' outgoing edges | Each warp owns up to 256 targets and synchronizes between sources |
| Active, dense weights | C++ adds the active dense rows | Each thread adds one target's contributions in source order |

**Resident** reports the median of seven warmed samples. CPU wall time includes
Python dispatch, the SciPy or NumPy result allocation or a reusable C++ buffer
cleared at every call. Short CPU calls are grouped. GPU time uses CUDA events
around 16 launches, divided by 16. **Host** estimates time from active IDs
to a host result. For CUDA this uses the median wall time of a single input
copy, operation and synchronous result copy on each trial. For both devices
we add the median cost of constructing a dense spike array when needed.
The active methods consume IDs directly. All runs reuse the same inputs within
a case, so caches can help. There is no overlapping of transfers across batches.

Matrix conversion from CSR, padded storage, CUDA allocation, upload and setup
are recorded separately. Startup, driver initialization and compilation are
excluded. A batch of one is a matrix-vector operation. Comparing these numbers
with full neural episodes would omit queueing, spike generation and learning.

## Results on RunPod

A GPU win means the fastest measured GPU method beat the fastest CPU method
in that same case. The ordered columns restrict both sides to the two active
methods. Each column is out of 162. Repeats use the first seed on a new allocation.

| Run | Host CPU | Resident | Host | Ordered resident | Ordered host |
|---|---|---:|---:|---:|---:|
| [RTX 4090, seed 1](../results/propagation_4090_1_dev.json) | EPYC 7542 | 119 | 70 | 116 | 70 |
| [RTX 4090, repeat](../results/propagation_4090_repeat_dev.json) | Threadripper PRO 3975WX | 119 | 67 | 113 | 65 |
| [RTX 4090, seed 2](../results/propagation_4090_2_dev.json) | Ryzen 9 7950X | 107 | 55 | 100 | 51 |
| [A40, seed 1](../results/propagation_a40_1_dev.json) | Xeon Gold 6342 | 115 | 59 | 106 | 57 |
| [A40, repeat](../results/propagation_a40_repeat_dev.json) | Xeon Gold 6342 | 115 | 56 | 106 | 54 |
| [A40, seed 2](../results/propagation_a40_2_dev.json) | Xeon Gold 6342 | 115 | 58 | 107 | 56 |

With host inputs and outputs the CPU won the same 91 cases on all six runs.
The GPU won 53 consistently and the remaining 18 depended on the run.
Restricting the comparison to ordered methods gave 91 consistent CPU wins
and 49 consistent GPU wins. Even with identical inputs, a new allocation
changed the winning device in five cases on the RTX 4090 and three on the A40
when considering all methods.

For each level below, 54 cases hold that level fixed and vary everything
else. The entries give the range of GPU win counts across allocations, using
all methods. Changing the host CPU or the connection to the GPU can move the
crossover. These runs do not isolate the effect of the GPU model.

| Factor and three levels | Resident wins out of 54 | Host wins out of 54 |
|---|---|---|
| Neurons, 1,024 / 2,048 / 8,192 | 29–31 / 32–40 / 46–48 | 8–15 / 16–21 / 30–34 |
| Edge density, 0.78125% / 3.125% / 12.5% | 29–36 / 38–39 / 40–44 | 10–16 / 16–25 / 27–29 |
| Batch size, 1 / 8 / 64 | 16–23 / 37–42 / 54 | 10–12 / 17–26 / 28–32 |
| Active sources, one / 1.5625% / 12.5% | 24–26 / 36–42 / 47–51 | 0 / 18–28 / 36–42 |

At batch 64 the GPU won all 324 comparisons with resident data, including
when restricted to ordered sums. With one active source the CPU won all
324 comparisons that included packing and transfers.

### Where the time goes

On the first RTX 4090 allocation, 1,024 neurons with 32 random incoming edges
each and one active source took 1.00 µs by sparse CPU fan-out, 3.19 µs on
the resident GPU and 13.77 µs with copies. At 8,192 neurons, 256 random incoming
edges, 128 active sources and 64 samples, the same three numbers were
2,371, 59 and 254 µs. Both methods first needed a 17.4 ms conversion to
outgoing edges. The GPU also needed 8.0 ms for tile offsets and 2.3 ms for
setup. At the observed savings it would take about five such batches to
recover that extra preparation cost.

Block layout matters even at fixed sparsity. For that second matrix, CSR
took 16.0 MiB. BSR took 226.0 MiB with random edges and 8.1 MiB with packed
blocks. Comparing resident times across the six sweeps, BSR beat CSR in
57–60 of 81 packed cases on GPU and 27–45 on CPU. With random edges BSR
never beat CSR on either device.

### How full do the blocks need to be?

The first sweep compared different graphs. To isolate storage layout, a [second experiment](../benchmarks/propagation/layouts.py) changed only the order of the target rows. It used 1,024, 2,048 and 8,192 neurons, with either 24 incoming edges per neuron or connections from 1/16 of all sources. The batches, active counts and ten implementations were the same as above.

Start with full 8 × 8 blocks. Within each group of 64 targets, give the eight blocks of rows disjoint source blocks. Interleave rows from one, two, four or eight of these blocks. This leaves the **same graph**, weights, source IDs and arrival order. Every stored block is now 100%, 50%, 25% or 12.5% full. The number of stored weight slots doubles at each step. The script checks that reversing the permutation restores all CSR arrays byte for byte. It also restores the order of the reference currents and compares their digests across layouts.

We ran seeds 1 and 2 on each GPU, reversing the order of layouts on seed 2. Both seeds used the same allocation per GPU. The RTX 4090 shared a host with a Xeon Gold 6133, and the A40 with a Xeon Gold 6342. For each row below, the same 216 comparisons contribute to the CPU and GPU columns. A win means BSR was faster than CSR on the same device. Speedup is the median of the individual CSR times divided by the corresponding BSR times. All of these times use resident data.

| Nonzero fraction per block | CPU wins for BSR | CPU speedup | GPU wins for BSR | GPU speedup | GPU wins at batch 64, out of 72 |
|---:|---:|---:|---:|---:|---:|
| 100% | 68 | 0.644× | 188 | 2.147× | 72 |
| 50% | 17 | 0.330× | 142 | 1.355× | 72 |
| 25% | 0 | 0.167× | 49 | 0.750× | 18 |
| 12.5% | 0 | 0.085× | 0 | 0.384× | 0 |

On CPU, all 85 BSR wins were for single vectors. On GPU, the half-full layout won 82 of 108 times on the 4090 and 60 of 108 on the A40. All 49 quarter-full wins had 24 inputs per target. Going from full blocks to one-eighth occupancy increased GPU BSR time by a median factor of 5.85× across matched cases. For GPU CSR the corresponding factor was 1.005×.

The fastest of all ten methods can be different. GPU BSR won 144 of 864 resident cases and only 20 when we included packing and transfers. One of the four active methods won 582 and 798 cases respectively. Each active method matched 78,938,112 ordered float32 outputs in this extra sweep, counting repeated layouts and allocations. These are development workloads, with the same inputs reused across methods and layouts.

The test assumes that the next step can consume the chosen row order. It does not charge for choosing a permutation or rearranging each result. Altering neuron or event order inside a simulation can change a tie, so the engine does not apply this transformation. The graph generator deliberately controls occupied blocks. The measurements give no universal fill threshold for real projections with a mixture of full and almost empty blocks.

See the reduced reports for [RTX 4090 seed 1](../results/layouts_4090_1_dev.json), [seed 2](../results/layouts_4090_2_dev.json), [A40 seed 1](../results/layouts_a40_1_dev.json) and [seed 2](../results/layouts_a40_2_dev.json).

### Numerical checks

A separate ordered reference accumulates the same delivered values in float64
and float32. The float64 sum is exact for this range and number of float32
terms. For each target receiving `k` nonzero terms the allowed absolute error
is `q / (1 - q) × sum(abs(terms))`, where `q = max(k - 1, 0) × 2^-24`.
Unit multipliers are exact. A nonfinite result or an error outside this bound
fails the run. For active methods any bit difference from the ordered float32
sum or variation between measured GPU round trips also fails.

Both active methods matched every ordered float32 bit on both devices across
88,805,376 outputs per method, including the same-seed repeats.
In the first RTX 4090 sweep, each of the other methods differed from that
reference at 3.95 to 4.05 million of 14,800,896 positions. CUDA CSR also
gave a different output array from its warmup in 252 of 1,134 repeated
round trips on each RTX 4090 run and 308 on each A40 run. The error comparisons
use the final result of each case. A fixed threshold of 1 showed no flips on
these random inputs.

A [deliberate boundary case](../results/propagation_threshold_dev.json) sends
the same eight positive currents in opposite orders to 256 targets. The exact
sum is 1. Ordered float32 addition gives 0.9999999403953552 one way and 1 the
other. Each dense, CSR and BSR method disagreed with the ordered threshold
decision on 256 of 512 outputs. The active methods had no disagreements.
Even here, matching the final sum would leave the delay problem above.

### One changed decision in the layout sweep

On the second seed the 8,192-neuron projection with 512 incoming edges, 128 active inputs and batch 64 produced a threshold difference without tuning the weights. On both hosts and in all four row orders, the final result of each dense and BSR method and CPU CSR differed from the ordered decision at one position. The other methods had no flips. The repeated observations use the same underlying inputs.

A local CPU CSR replay reproduced a [single changed decision](../results/layout_threshold_dev.json) at zero-based sample 26, target 4,895 in the original order. The hash of the original CSR matrix and the digest of all restored ordered sums matched the two GPU sweeps. All nine contributions to this target were positive. Their exact sum was 0.9999999348074198. In float32, arrival order gave 1.0 and increasing source ID gave 0.9999999403953552, the next float below 1. Both are within the usual summation error bound. Only the first reaches threshold.

We replayed the nine weights in a separate ten-neuron network. The inputs spike 1/32 ms apart. Each source's delay makes its impulse arrive at 1 ms. We assign the source times and delays in two ways to reproduce the two enqueue orders at that instant. The first order fired the target and changed all nine weights with learning enabled. The second gave no target spike and no changes. Inference gave the same respective firing decisions and kept the weights fixed. C++ and Python agreed on every spike and weight within each condition. This example demonstrates a consequence of changing order. The frequency in HNN remains unknown.

<details>
<summary>Replay the nine currents with the native and Python engines</summary>

```python
import json
from pathlib import Path
import numpy as np
from neurogenesis.engine import EventDrivenSpikingNetwork

case = json.loads(Path("results/layout_threshold_dev.json").read_text())
ids = case["active_source_ids_in_arrival_order"]
weights = np.array(case["weight_fp32"], dtype=np.float32)
times = np.arange(len(ids)) / 32
for order in (np.arange(len(ids)), np.argsort(ids)):
    for learning in (False, True):
        outputs = []
        for backend in ("python", "cpp"):
            net = EventDrivenSpikingNetwork(seed=2)
            net.add_population("in", "test", len(ids), is_input=True, heterogeneity=0)
            net.add_population("out", "test", 1, heterogeneity=0)
            net.add_projection("p", "in", "out", weights_matrix=weights[:, None])
            net.compile()
            assert net._lib is not None
            net.syn_delay[order] = 1 - times
            result = net.run(times, order, np.full(len(ids), 1.5), t_max=2.,
                             enable_learning=learning, group_lr={"p": .25}, backend=backend)
            assert result.is_strictly_sequential() and result.simultaneous_count == 0
            assert net.verify_dales_law()
            assert np.array_equal(result.spike_times[:len(ids)], times)
            assert np.array_equal(result.spike_neurons[:len(ids)], order)
            fired = bool(result.spike_counts[-1])
            if fired:
                assert result.spike_times[-1] == 1.
            changes = np.count_nonzero(net.syn_weight != weights)
            outputs.append([a.tobytes() for a in (result.spike_times, result.spike_neurons,
                            result.spike_v, result.spike_sources, result.spike_theta, net.syn_weight)])
        assert outputs[0] == outputs[1]
        print(float(np.cumsum(weights[order])[-1]), learning, fired, changes)
```

</details>

## Reproduce

On Linux, use Python 3.10 or newer, NumPy 1.26 or newer, SciPy 1.11 or newer
and g++. For the CUDA runs use a CUDA 12.x development image with `nvcc`,
cuBLAS and cuSPARSE. The reported sweeps used CUDA 12.4, NumPy 2.2.6 and
SciPy 1.15.3. The timing suite needs only `run.py` and
[`kernels.cu`](../benchmarks/propagation/kernels.cu) in the same directory.
The runner compiles in a temporary directory and fixes CPU math libraries
at one thread. Use the separate `threshold.py` for the boundary case.

```bash
export PYTHONPATH="$PWD"
python3 benchmarks/propagation/run.py --suite smoke --output /tmp/cpu.json
python3 benchmarks/propagation/run.py --cuda --suite smoke --samples 3 --output /tmp/smoke.json
python3 benchmarks/propagation/run.py --cuda --suite full --samples 7 --seed 1 --output /tmp/full.json
python3 benchmarks/propagation/threshold.py --cuda --output /tmp/threshold.json
python3 benchmarks/propagation/reduce.py /tmp/full.json --output /tmp/reduced.json
for seed in 1 2; do
    python3 -m benchmarks.propagation.layouts --cuda --suite full --seed "$seed" \
        --output "/tmp/layouts-$seed.json"
    python3 -m benchmarks.propagation.reduce "/tmp/layouts-$seed.json" \
        --output "/tmp/layouts-$seed-reduced.json"
done
python3 -m pytest -q tests/test_propagation*.py
```

Use `--seed 2` for the second data draw. The full suite keeps several
representations in memory together. Allow about 2 GiB of free host memory.
The reports give microseconds per batch. In the compact reports, `methods`
gives the order of the per-case time arrays.
`gpu_setup_methods` gives the order for GPU setup times. The reducer compares
unrounded medians before shortening the numbers in the tables.

## The change in HNN

[Speech practice](../neurogenesis/hearing/ear.py) already computes evidence
for a batch before changing any weights. After cue loss and ranking, the right
word can gain up to eight units and each rival within the margin loses one.
All other words receive zero. With 597 words and 250 retained cues per lesson,
256 lessons with eight rivals each require 576,000 nonzero updates. The previous
loop visited 38,208,000 entries. One default group has 2,500 cells with eight
delay slots each. We use the 597-word vocabulary size from the earlier spoken
benchmark, giving a 20,000 × 597 practice table for that group.

[The new writer](../neurogenesis/hearing/sound_update.py) packs the changing
words of each lesson, then uses `np.add.at` on the corresponding synapses.
Repeated cues and repeated lessons still perform each float32 addition in order.
For example, adding and then subtracting half an ulp at 1 can leave the weight
one representable value below 1. Summing the two corrections first would
incorrectly leave 1. Neither the margin test nor the random draw changes.

Only the table trained from positive zero inside `Ear._learn_from` qualifies.
The original update remains available for supplied tables, where adding zero can
change the sign of negative zero. The dispatch requires a contiguous float32
table of at least 16 MiB, at least 384 words and 768 retained unit cues.
It falls back if the packed indices and amounts would exceed 24 MiB on a
64-bit host. A cached cancellation check on the original SciPy routine also
keeps that routine on builds that fuse its multiply and add. The optimization
does not touch the event queue or replace `Ear.hear`.

### Speech practice experiments

[Controlled CPU measurements](../results/practice_update_dev.json) use 25
synthetic workloads on each of two hosts, pinned to one CPU, with development
seeds 1 and 2 and two NumPy/SciPy pairs, 1.26.4/1.11.4 and 2.2.6/1.15.3.
Each trial starts all writers from identical weights and reverses their timing
order on alternate trials. The four learning rates cycle from 0.02 to 0.002.
After each step, including warmup, the [benchmark](../benchmarks/propagation/practice.py)
compares the full weight tables bit for bit outside the timer. Each ratio divides
the original median time by the new median over 11 trials, including the cost
of deciding which path to take. Ranges span the four runs on each processor. Values above 1 favor the new code.

| 20,000 × 597 weights | EPYC 9654 | EPYC 9575F |
|---|---:|---:|
| Update only, one lesson, eight rivals | 0.93–0.95× | 0.93–0.98× |
| Update only, four lessons, eight rivals | 1.48–1.60× | 1.55–1.77× |
| Update only, 256 lessons, eight rivals | 2.04–2.25× | 2.40–3.30× |
| Update only, 256 lessons, one rival | 5.69–6.41× | 9.25–10.90× |
| Synthetic practice, 32 lessons | 1.25–1.26× | 1.31–1.45× |
| Synthetic practice, 256 lessons | 1.28–1.30× | 1.45–1.53× |

Update-only cases target 250 retained cues per lesson, varying by ±25%.
The synthetic practice cases start with about 625 cues each, copy the selected
batch, apply 60% random cue loss, compute CSR evidence, select rivals and update
the weights. Across the eight runs the median speedup at 256 lessons was
2.32× for the eight-rival update alone and 1.38× for synthetic practice.
These figures exclude sound preprocessing, cell growth and speech inference.

Small batches can lose time even when the original loop is selected. With
one or two lessons the median update speed was 0.95×, about 4 or 7 µs of
overhead respectively. At 128 words and 256 lessons, forcing sparse updates
gave just 0.30–0.53× the original speed. With 384 words and the same 20,000
cues, the selected path reached 1.18–2.03×. The cutoffs are conservative.
Some 383-word cases also benefited when forced.

The [tests](../tests/test_hearing_update.py) compare the original and selected
writers across irregular sparse rows, duplicated cues, cancellation, small
tables, alternate rounding and signed zeros. They also train 1,400 sound cells
and 384 word neurons on 80 synthetic clips through `Ear.learn`, check that the
new path runs, and compare learned arrays, random streams and evidence. A small
ear forces both writers separately and checks the two subsequent word races
down to timestamps, neuron IDs and sources.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -m benchmarks.propagation.practice --seed 1 --samples 11 --output /tmp/practice.json
python3 -m pytest -q tests/test_hearing_update.py
```

For standalone timing, put `practice.py` and `sound_update.py` together and run
`python3 practice.py` with the same options. No recording or checkpoint is needed.
