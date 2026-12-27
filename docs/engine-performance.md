# CPU performance of the spiking engine

These measurements compare [the original engine at dcb8376](https://github.com/achitaan/hnn/commit/dcb83768e2804fd56b07847233dd8367cef9f63d) with [the revised C++ kernel](../neurogenesis/engine/spiking_core.cpp). Each network still fires one neuron at a time. SIMD updates independent weights between simulations. Multiple CPU workers process independent networks.

The revised engine gave a **median speedup of 1.061×** across the native tests. In end-to-end runs, Sorter practice on 32 items sped up by **1.617×**. Sensory learning was slightly slower at **0.991×**. See the [native results](#measured-gains-and-losses), [end-to-end timings](#end-to-end-workloads) and [reproduction commands](#reproduce-the-measurements).

## Where CPU time went

On an AMD EPYC 9V74, [profile_kernel.py](../benchmarks/engine/profile_kernel.py) sampled each optimized build with debug symbols for five CPU seconds per case. The compiled instruction bytes in each library’s `.text` section matched the corresponding timed binary. See the [line counts and checksums](../results/engine_profile_dev.json). The table counts samples whose innermost C++ source line belongs to the comparator, heap, bucket sort or timing wheel. Only samples inside the library's executable code enter the denominator. Python and calls into other libraries, including the exponential function, are outside it. These shares locate hot code. Use the separate paired timings below to measure speed.

| Inputs | Neurons | Fan-out | Learning | Queue samples, original | Revised |
|---|---:|---:|---|---:|---:|
| Sorted | 1,024 | 64 | Off | 214/414 (51.7%) | 192/409 (46.9%) |
| Sorted | 1,024 | 64 | On | 156/428 (36.4%) | 166/424 (39.2%) |
| Shuffled | 512 | 64 | Off | 240/427 (56.2%) | 256/416 (61.5%) |
| Widely spaced | 512 | 8 | Off | 280/409 (68.5%) | 174/345 (50.4%) |
| Many probes | 256 | 8 | Off | 362/475 (76.2%) | 226/378 (59.8%) |

The largest share came from workloads with many external probes in bursts several seconds apart. The earlier queue sent nearly every such input through a four-way heap, even when the caller had already supplied them in order. In the original probe case the event comparison alone accounted for 155 of 475 samples. The revised profile had a smaller queue share on both widely spaced and probe-heavy workloads. The share rose for shuffled inputs and sorted training. These samples describe the distribution of work within each build. The profile uses one trial per case and a shared CPU, so changes in share do not measure absolute time saved.

## What changed

* The queue holds future external inputs in a contiguous array. It checks whether the delayed part of the train is ordered and sorts it by time only if needed. When the 16 ms window empties, the queue jumps to the next occupied window across both the train and the heap of delayed synaptic arrivals. Times at or above 10¹² ms stay on the heap. An initial burst within the first 1/256 ms is sorted once, avoiding repeated shifts on large groups of inputs at zero.
* A fine bucket still compares the original double timestamp and then the enqueue order. The upper 32 bits of the sequence key hold the one-based emitting spike number, or zero for external input. The lower 32 bits hold the position in the input array, outgoing CSR array or cached active row. Each is bounded by the signed 32-bit array lengths. Gaps from skipped edges preserve order. Ties between different input sources are resolved here, regardless of the order in which a window was filled.
* The spike log already records the emitting neuron. Looking it up only when a new neuron fires saves a field in every pending event. Frozen inference keeps the current in the event. Learning keeps the synapse index and reads the weight at arrival, including any changes while the spike was in flight. On x86-64 the event shrank from 32 to 24 bytes and a cached active edge from 16 to 12 bytes. Per-worker vectors retain their capacity between calls.
* Homeostasis accumulates each postsynaptic sum in the original float32 edge order. When there are more edges than posts in the ID range, a second pass caches one factor per post. Disabled posts keep their existing weights. AVX2 builds scale and clip eight independent weights at a time on this path and during sleep. Small tails and builds without AVX2 use scalar code. The Python reference now uses strict comparisons when clipping homeostatic weights, matching C++ even at a signed zero bound. No reduction was reassociated.
* Each batch member has its own mutable weights, state and output arrays. Native calls release the Python GIL through `ctypes.CDLL`. Workers have separate scratch space. The steady-state cache test runs consecutive inference on one thread with unchanged weights, delays, gains, lesions and connectivity. Independent jobs start with edge reuse off. A new job can land on any worker.

The [record size comparison](engine-locality.md) kept the revised scheduler and padded its records back to the original widths. Restoring the compact layout gave 1.042× median speedup over that control, winning 39 of 40 cases. With all inputs at zero on 4,096 cells, even the padded version was 5.394× faster than the original. On sorted 1,024-cell inference the padded version was slower in every case and the compact one recovered the loss.

### Other designs tested

The simpler two-level wheel remained useful. In exploratory single-process trials on a shared CPU, replacing it with 4,096 direct buckets or comparing the next external input at every pop slowed the median case. Smaller events that deferred reading the target, more fine buckets, a specialized loop for each learning mode, and directly sorting short coarse buckets gave inconsistent gains. A separate buffer for synapses in just the next window added another source to merge for a small, noisy change. The final design uses the existing heap for those synapses.

An AVX2 gather experiment filtered outgoing currents in groups of eight during inference. Against the same scheduler with scalar filtering on an EPYC 9654, median wall speedups were 0.97× on mixed inputs and 0.95× across four fractions of weak links. The gate still has to check lesions, preserve edge order and enqueue individual arrivals. SIMD therefore stays in homeostasis and sleep. An EPYC 7713 pilot compared two ways to handle shuffled inputs. One streamed an ordered subsequence and put the remaining inputs on the heap. The other sorted the delayed train once when needed. On 32 shuffled bursts the latter raised median speedup over the original kernel from 1.01× to 1.12×. The default short sorted case went from 1.04× to 1.03×. These were development trials, separate from the reported comparisons.

## Measured gains and losses

Across [1,080 native comparisons](../results/engine_native_dev.json), the median wall speedup was **1.061×**. All spike, state and weight digests matched across kernels, worker counts and hosts for the same workload. All 444 learning cases changed weights and all 636 inference cases left them unchanged. The median was 1.071× for inference and 1.052× for learning. With the probe-heavy and coincident stress tests set aside, the other 1,024 cases had a median of 1.058×.

The two RunPod CPU hosts each exposed eight logical CPUs to the process. Both used Python 3.12.16 and NumPy 2.3.5. Results pool starting seeds 1 and 17. Each additional member uses the next seed, giving separate networks for indices 0–7 in each group. Each speedup is the original elapsed time divided by the revised time at the **same worker count**, taking the median of the paired ratios for each case and then the median across cases. Each case counts equally. The workload mix determines the overall median.

| Native workload | Cases per host | EPYC 7713 | EPYC 4564P |
|---|---:|---:|---:|
| Sorted, one or eight networks | 240 | 1.043× | 1.036× |
| Sorted, shuffled and widely spaced, one or four networks | 144 | 1.077× | 1.081× |
| Steady inference with reusable edges | 48 | 1.088× | 1.107× |
| Inference with 0–99% weak links | 48 | 1.082× | 1.076× |
| 32 bursts, sorted and shuffled | 32 | 1.135× | 1.131× |
| Many subthreshold probes | 16 | 1.826× | 1.930× |
| All inputs at zero | 12 | 2.281× | 2.320× |

The revised kernel was slower in 49 cases, 43 of them with multiple workers. Ten cases fell below 0.95×. The worst was 0.775× on the EPYC 4564P at seed 17, with eight workers learning on eight 4,096-neuron networks at 5% activity and fan-out 64. The corresponding process CPU ratio was 1.005×. Small wall-time differences deserve caution. A [24-case control](../results/engine_control_dev.json) using the same original binary twice on a separate EPYC 9575F gave a median of 0.995×. The 10th and 90th percentiles across the 24 ratios were 0.955× and 1.080×, using linear interpolation between the observed endpoints. This control used five pairs per case and the original harness with edge reuse disabled. It illustrates timing variation on a shared host. It cannot determine the uncertainty for another workload or host.

### Network size, sparsity and activity

These rows use the sorted matrix with one network and one worker. The inference and learning columns pool both activity settings. The activity columns pool both learning settings. All four pool both hosts and seeds.

| Neurons | Fan-out | Density | Inference | Learning | 5% activity | 50% activity |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 8 | 6.30% | 1.053× | 1.035× | 1.036× | 1.059× |
| 128 | 64 | 50.39% | 1.034× | 1.017× | 1.033× | 1.028× |
| 1,024 | 8 | 0.78% | 1.081× | 1.064× | 1.057× | 1.090× |
| 1,024 | 64 | 6.26% | 1.046× | 1.023× | 1.030× | 1.032× |
| 4,096 | 8 | 0.20% | 1.111× | 1.079× | 1.089× | 1.100× |
| 4,096 | 64 | 1.56% | 1.037× | 1.029× | 1.032× | 1.034× |

A separate test retained the graph and varied the fraction of links below the transmission cutoff. At 0%, 50%, 90% and 99% weak links, median inference speedups were 1.065×, 1.059×, 1.092× and 1.109× respectively.

### Independent networks on multiple workers

Here the baseline changes. The table compares the **same revised kernel** on eight independent networks against processing all eight serially. It measures median throughput ratios over fan-outs, activity levels, learning settings and seeds. Each row uses the same number of networks at every worker count.

| EPYC CPU | Neurons per network | 2 workers | 4 workers | 8 workers |
|---|---:|---:|---:|---:|
| 7713 | 128 | 1.16× | 1.44× | 1.08× |
| 4564P | 128 | 1.20× | 1.26× | 1.66× |
| 7713 | 1,024 | 1.88× | 2.72× | 2.66× |
| 4564P | 1,024 | 1.82× | 2.65× | 3.13× |
| 7713 | 4,096 | 1.85× | 2.77× | 3.36× |
| 4564P | 4,096 | 1.92× | 3.60× | 3.94× |

For 4,096-neuron inference with 64 outgoing connections per neuron and 50% activity, throughput rose from 23.4 to 123.5 networks/s on the 7713 and from 52.9 to 261.3 on the 4564P with eight workers. For small tasks, dispatch costs can dominate. With 128 neurons, fan-out 8 and 5% activity, eight workers delivered only 0.29× and 0.30× serial throughput respectively. Time a representative batch before increasing the worker count.

### Running independent networks in Python

Use [NetworkBatch](../neurogenesis/engine/batch.py) when each input should have its own copy of a compiled network. Choose `workers=1` for serial execution, then measure a representative batch before adding workers. A single learning trajectory stays on the ordinary `net.run` path.

```python
import numpy as np
from neurogenesis.engine import EventDrivenSpikingNetwork, NetworkBatch

net = EventDrivenSpikingNetwork(seed=1)
net.add_population("in", "example", 4, is_input=True)
net.add_population("out", "example", 3)
net.add_projection("forward", "in", "out", w_init_range=(.5, .9))
net.compile()

trains = [(np.array([0., .2]), np.array([i, (i + 1) % 4]),
           np.array([1.6, 1.6])) for i in range(4)]
with NetworkBatch(net, size=4, workers=2) as batch:
    learning = batch.run(trains, enable_learning=True, group_lr={"forward": .05})
    probes = batch.run(trains)
    first_weights = batch.members[0].syn_weight.copy()
```

Every index keeps its own weights across calls. Each call resets membrane state and traces by default. Use `reset_state=False` with continuing timestamps to carry them over too. The template is unchanged. Results follow the input order. The batch holds a full copy of the network per slot plus per-worker scratch space. It rejects `reuse_edge_cache=True` because a member can move between threads. Wait for the call to finish before modifying members or input arrays. If a worker fails, other members may already have learned.

The worker table above measures native calls and dispatch, excluding the public Python wrapper. To measure that wrapper with copies of a feedforward network, run `python -m benchmarks.engine.batches --output batches.json` on an otherwise idle host. The [driver](../benchmarks/engine/batches.py) times construction separately, warms each pool once, rotates the order of the worker counts and compares each slot's spikes, state and weights after every round. Its activity fraction counts a subset of the input half of the network, sampled without replacement.

Run `python -m benchmarks.engine.replay_batches --output replay.json` to measure recorded inputs from all seven workloads. Run it again with `--reverse --output reverse.json` to reverse both the workload order and the worker rotation. Both runs require the bundled checkpoints.

The [application replay](../benchmarks/engine/replay_batches.py) takes the network immediately before its first call and captures trains with identical simulation options. It checks the first copy against that call. On each later round it rotates the trains one place. Each slot keeps its own weights and starts a fresh simulation. We count the spikes and synaptic operations once, including the warmup. We compare final weights with the template after the last round.

- Sorter and Reader use their first call on four inputs generated with seeds 1–4. The template comes from seed 1. Sorter’s first call decides the class. The separate corrective update comes later.
- Perception and sensory learning use the four recordings for apple, coffee, ice and bell. In sensory learning each copy learns from one object per round. Updates made outside the simulator are excluded.
- Speech uses the first call for prompts 1 and 4, which give distinct trains with the same 650 ms horizon. Prompt 2 duplicates the first train and prompt 3 needs 780 ms.

This measures the public `NetworkBatch.run` call, including Python and worker dispatch. Input encoding, capture, copying the template, reply generation and further calls within the original tasks fall outside the timer. Use the [end-to-end results](#end-to-end-workloads) to compare complete tasks.

### Choosing a worker count

On an AMD EPYC 9V74 with four CPUs available, **neuron count alone was a poor guide to worker choice**. Eight copies of the 697-neuron Reader ran 3.08× as fast with four workers. At the same batch size the 2,385-neuron speech circuit reached 2.30×. Keep short calls serial and reuse a batch across rounds when each slot needs its own learning history.

Both tables report wall speedups over one worker on the same build, including Python dispatch. A pair gives **two workers / four workers**. Each comparison used two runs, one warmup per run and 12 timed rounds per run. We rotated the worker order and took the median of all 24 paired ratios. The [reproduction commands](#public-batch-measurements) use Python 3.12.14 and NumPy 2.3.5 on this host. The two runs matched on every history digest, spike count and final count of changed weights.

#### Feedforward networks

The [240 cases](../results/engine_batches_dev.json) cover seeds 1 and 17, fan-outs 8 and 64, input activity of 5% and 50%, and learning both off and on. Each cell below is the median across those 16 combinations. The single-slot column gives serial wall time. Two slots use at most two workers.

| Neurons | One slot | 2 slots | 4 slots | 8 slots | 16 slots |
|---|---:|---:|---:|---:|---:|
| 128 | 37.3 µs | 0.36× | 0.50× / 0.46× | 0.57× / 0.53× | 0.66× / 0.61× |
| 1,024 | 173.4 µs | 1.00× | 1.18× / 1.25× | 1.39× / 1.69× | 1.38× / 1.88× |
| 4,096 | 793.7 µs | 1.42× | 1.50× / 2.09× | 1.59× / 2.44× | 1.57× / 2.54× |

With eight 1,024-neuron networks, four workers delivered 0.52× at fan-out 8 and 5% activity, but 2.60× at fan-out 64 and 50% activity. Across the 144 cases with at least four slots, four workers won 93 pooled comparisons. They won in both runs in 89 cases and lost in both in 49. Of the 120 learning cases, 94 changed weights. The remaining inputs produced no net change.

#### Recorded inputs

The [21 application replays](../results/engine_replay_batches_dev.json) reverse the order of both workloads and workers on the second run. The time column gives median serial wall time for a batch of eight divided by eight. Each row measures the simulation call described [above](#running-independent-networks-in-python).

| Input | Neurons | Serial ms per slot | 4 slots | 8 slots | 16 slots |
|---|---:|---:|---:|---:|---:|
| Sorter, 1 item | 521 | 0.056 | 0.50× / 0.44× | 0.52× / 0.40× | 0.64× / 0.50× |
| Sorter, 16 items | 537 | 0.957 | 1.49× / 1.93× | 1.70× / 2.30× | 1.64× / 2.54× |
| Sorter, 32 items | 577 | 4.762 | 1.67× / 2.61× | 1.52× / 2.59× | 1.58× / 2.77× |
| Reader | 697 | 7.849 | 1.61× / 3.00× | 1.77× / 3.08× | 1.73× / 2.99× |
| Perception | 1,028 | 4.783 | 1.74× / 2.64× | 1.75× / 2.87× | 1.69× / 3.03× |
| Sensory learning | 1,028 | 4.809 | 1.72× / 2.51× | 1.68× / 2.77× | 1.75× / 2.96× |
| Speech | 2,385 | 0.941 | 1.44× / 1.98× | 1.55× / 2.30× | 1.57× / 2.44× |

Both worker counts beat serial execution in the same 18 of 21 cases in each run. The one-item Sorter slowed down at every batch size. The comparisons covered 2,225,566 spikes and 593,600 final weight differences from the templates, counting each slot once in one run including warmup. Only sensory learning changed weights in these calls.

Copying a network can cost more than a call. Building eight speech copies for four workers took 41.45 and 43.64 ms in the two runs. A warmed batch took 3.21 ms at the median, compared with 7.53 ms serially. Setup times exclude the first call and vary widely. For eight perception copies with four workers the two setup times were 317.18 and 41.01 ms. Measure setup separately if you plan to create a batch for a single round.

### Weight updates between simulations

The [240 weight-scaling comparisons](../results/engine_scaling_dev.json) measure the combined effect of caching scale factors and using AVX2. Each column gives the median wall speedup at one fan-in. Final weight and threshold digests matched in every case. The revised build was slower in 12 cases with a minimum speedup of 0.974×.

| Rule | 7713, fan-in 1 | 7713, fan-in 64 | 4564P, fan-in 1 | 4564P, fan-in 64 |
|---|---:|---:|---:|---:|
| Normalize | 1.018× | 1.907× | 1.011× | 2.067× |
| Cap | 1.037× | 1.749× | 1.024× | 1.926× |
| Sleep | 1.543× | 3.496× | 1.671× | 4.066× |

### How much did explicit AVX2 add?

A [second comparison](../results/engine_simd_dev.json) isolates explicit vector instructions from the other changes. Two more RunPod hosts with four vCPUs each, an EPYC 9655 and an EPYC 9575F, ran the single-threaded scaling test on seeds 1 and 17. The `compiler` build uses the revised source, keeps the same compiler optimization and instruction target, and undefines `__AVX2__` to omit the hand-written intrinsics. The compiler can still vectorize. The `final` build is the same binary used in the main comparison.

Each cell shows the median wall speedup at the stated fan-in. The three comparisons used separate sets of 12 alternating pairs per case. Each starts from the same arrays. The medians in one column need not multiply to the overall median.

| Operation and build comparison | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normalize, original → compiler | 1.064× | 1.059× | 1.180× | 1.290× | 1.362× | 1.416× | 1.506× |
| Normalize, compiler → final | 0.987× | 1.026× | 1.074× | 1.149× | 1.268× | 1.232× | 1.291× |
| Normalize, original → final | 1.045× | 1.117× | 1.294× | 1.469× | 1.757× | 1.790× | 2.010× |
| Cap, original → compiler | 1.072× | 1.020× | 1.106× | 1.221× | 1.282× | 1.372× | 1.370× |
| Cap, compiler → final | 0.974× | 1.040× | 1.058× | 1.103× | 1.160× | 1.174× | 1.270× |
| Cap, original → final | 1.047× | 1.064× | 1.182× | 1.348× | 1.562× | 1.630× | 1.779× |
| Sleep, original → compiler | 0.979× | 0.980× | 0.987× | 0.997× | 0.997× | 0.999× | 0.996× |
| Sleep, compiler → final | 1.657× | 2.056× | 2.552× | 2.774× | 3.021× | 3.851× | 4.323× |
| Sleep, original → final | 1.624× | 2.006× | 2.484× | 2.727× | 2.854× | 3.829× | 4.376× |

At fan-in 1, normalization and capping skip both the factor cache and the explicit vector loop on these projections. Small changes there can reflect compiler layout and measurement noise. With more inputs, the compiler build benefits from reusing a scale factor per target. Explicit AVX2 helps most on sleep, which has no factor cache. It improved every one of the 168 sleep cases over the compiler build. Larger fan-in here also means more weights per call, so it amortizes fixed call overhead.

The final build beat the original in 832 of 840 cases across all three rules on these two hosts. All 2,520 comparisons agreed on every threshold and weight. The cases at fan-in 1 and 64 also reproduced the digests from the first two hosts. The file names the three comparisons `factor`, `intrinsics` and `combined`, respectively. The first includes all changes outside the explicit intrinsics.

## End-to-end workloads

The [workflow results](../results/engine_workloads_dev.json) include Python overhead on a shared AMD EPYC 9V74 with Python 3.12.14 and NumPy 2.3.5. These are single-thread CPU times, measured with 17 alternating pairs at seed 1. Each trial starts from a fresh model or checkpoint. The timer excludes setup, checkpoint loading and trace comparison. An untimed audit compared every call's spike log, state and weight digest. Timed runs also checked the final state and replies.

| Workload | Spikes | Changed weights | Original ms | Revised ms | Speedup | Middle 50% | Faster pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sorter practice, 1 item | 28 | 18 | 0.723 | 0.648 | 1.005× | 0.867–1.312× | 11/17 |
| Sorter practice, 16 items | 670 | 240 | 5.809 | 4.411 | 1.342× | 1.228–1.500× | 17/17 |
| Sorter practice, 32 items | 2,582 | 423 | 22.336 | 13.968 | 1.617× | 1.484–1.782× | 17/17 |
| Reader, 4 stories | 5,135 | 404 | 32.859 | 31.056 | 1.085× | 0.937–1.179× | 10/17 |
| Perception, 4 objects | 2,893 | 0 | 46.130 | 39.499 | 1.100× | 0.998–1.246× | 13/17 |
| Sensory learning, 4 objects | 2,433 | 35,076 | 53.266 | 53.739 | 0.991× | 0.842–1.069× | 7/17 |
| Speech, 4 prompts | 3,104 | 0 | 130.138 | 125.845 | 1.092× | 0.894–1.197× | 11/17 |

The clearest gain was in multi-item Sorter practice, which schedules many weak probes. The one-item result was close to even and sensory learning was slightly slower. Each Sorter row uses a different number of classes, so compare the two kernels within each row. Speedup is the median of the paired ratios. The times shown separately are medians over each build’s runs. The middle 50% uses the first and third quartiles from Python’s `statistics.quantiles`.

The [arrival audit](arrival-timing.md) replays all seven cases with the Python reference and counts which deliveries coincide. It also checks the effect of using a weight from firing time during learning.

### Full training from scratch

The [checkpoint comparison](../results/engine_training_dev.json) used the [training and evaluation commands](integration.md#comparing-like-training-runs) at seed 42. We ran both the default word rules and `--learned-operations`, each in a separate directory. We compared one fresh run of the revised engine at `961c73f` to two independent runs of the older build at `2257606`, within each setting.

| Word effects | Matching numeric arrays per comparison | Pretraining spikes | Exact sentences | Stress score |
|---|---:|---:|---:|---:|
| Listed | 238/238 | 208,469 | 79/80 | 97.929 |
| Learned | 238/238 | 208,469 | 79/80 | 98.929 |

All 15 files contained the same array keys. Within each setting the non-metadata arrays matched in shape, type and each byte in C order. The structured metadata matched after excluding elapsed times. Training histories, stress results and speech reports matched after excluding paths and timing fields. Both modes grounded all 80 unseen pairs. Pretraining and both evaluations reported zero spike ties. The stress checks also confirmed Dale’s law. These checks cover one training seed. They do not measure training speed.

### Does listener training also reproduce the same spikes?

We [retrained the intent listener](../results/listener_replay_dev.json) on the four saved fixed-rule minds used in the [capacity comparison](integration.md#does-a-larger-listener-understand-more). For each seed and lesson setting, a new process loaded the same mind and used one of the two x86-64-v3 kernels. We recorded the time, firing neuron, triggering source, membrane potential and threshold of every spike emitted by the simulator during `learn_gist`.

| Lesson setting | Calls | Calls with learning enabled | Spikes | Synaptic operations | Final weight entries |
|---|---:|---:|---:|---:|---:|
| 1,400 | 486,897 | 105,924 | 22,735,813 | 515,943,235 | 6,291,648 |
| 2,800 | 746,161 | 170,405 | 31,191,668 | 724,773,916 | 11,010,240 |
| Total | 1,233,058 | 276,329 | 53,927,481 | 1,240,717,151 | 17,301,888 |

The table counts each matched run once. Final weight entries include the unused capacity in the listener arrays. All eight pairs matched on the complete spike digest, final listener weights, neuron state and saved cue and trust data. Every training call had strictly increasing spike times. The final networks passed the sign check. After training, both kernels produced identical replies, skill selections and marks for all 256 development probes across the two settings. Those calls are outside the table. This check covers the default listener with two amounts of practice. The wider variant was evaluated separately.

<details>
<summary>Reproduce the listener training and reply checks</summary>

Use the same Bash session as the [native build](#reproduce-the-measurements). Set `minds` to the [directory containing both sets of trained minds](integration.md#comparing-the-same-minds-across-skills). This is a separate training check and can take much longer than a single inference run. The exercise uses only development wordings.

```bash
mkdir "$run/intent"
cat > "$run/intent/replay.py" <<'PY'
"""Train one listener under one shared kernel, then replay how and make."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import time

from benchmarks.engine.workloads import load, network, state, digest
from neurogenesis.mind.benchmark import JOINED, get_mind
from neurogenesis.mind.free_talk_benchmark import (
    Scenes, SETS, PER_WORDING, PER_INSTRUCTION, examine, score)
from neurogenesis.mind import readings

libpath, saved, seed, way, output = sys.argv[1:]
libpath, saved, output = map(Path, (libpath, saved, output))
seed = int(seed)
assert way in ("1", "2") and seed in range(1, 5)
lib = load(libpath)
orig = network.EventDrivenSpikingNetwork.run
counts = dict(calls=0, learning_calls=0, spikes=0, synaptic_ops=0)
traces = hashlib.sha256()

def checked(net, *args, **kw):
    assert net._lib is lib and kw.get("backend", "cpp") == "cpp"
    result = orig(net, *args, **kw)
    assert result.is_strictly_sequential() and not result.simultaneous_count
    counts["calls"] += 1
    counts["learning_calls"] += int(kw.get("enable_learning", False))
    counts["spikes"] += int(result.total_spikes)
    counts["synaptic_ops"] += int(result.synaptic_ops)
    traces.update(digest(result.spike_times, result.spike_neurons, result.spike_sources,
                         result.spike_v, result.spike_theta).encode())
    if counts["calls"] % 50000 == 0:
        print(seed, way, counts, round(time.process_time(), 1), flush=True)
    return result

def fingerprint(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, allow_nan=False).encode()).hexdigest()

with patch.object(network, "_LIB_CACHE", lib):
    mind = get_mind(seed, JOINED, saved)
    with patch.object(network.EventDrivenSpikingNetwork, "run", checked):
        readings.learn_gist(mind, seed, readings.LISTENING * int(way))
    g = mind.gist
    net = g.wants.net
    assert net._lib is lib and net.verify_dales_law() and counts["learning_calls"] > 0
    items = Scenes(seed, SETS["dev"][0]).items(SETS["dev"][1], PER_WORDING, PER_INSTRUCTION)
    keep = [item for item in items if item[0] in ("how", "make")]
    assert len(items) == 488 and len(keep) == 32
    answers = examine(mind, keep)
    scores = score(answers)
    rows = [dict(kind=r["kind"], first=r["mark"], end=r["in the end"],
                 calls=r["took it for"][1:]) for r in answers]
    summary = dict(seed=seed, way=way, **counts, training_spikes_sha256=traces.hexdigest(),
                   listener_state_sha256=state(net), lookup_sha256=fingerprint(g.state()),
                   weights=int(net.n_synapses), weights_sha256=digest(net.syn_weight),
                   replies_sha256=fingerprint(answers), cues=len(g.wants.cues), rows=rows,
                   scores={k: scores[k] for k in ("how", "make")})
    print("complete", seed, way, counts, summary["scores"], round(time.process_time(), 1))
    with output.open("x") as f:
        json.dump(dict(library=hashlib.sha256(libpath.read_bytes()).hexdigest(),
                       result=summary), f, indent=2, allow_nan=False)
PY
for seed in 1 2 3 4; do
    for way in 1 2; do
        for build in baseline candidate; do
            python "$run/intent/replay.py" "$run/$build.so" "$minds/together" \
                "$seed" "$way" "$run/intent/$seed-$way-$build.json"
        done
    done
done
python - "$run/intent" <<'PY'
from collections import Counter
from pathlib import Path
import json, sys

folder = Path(sys.argv[1])
totals = Counter()
for seed in (1, 2, 3, 4):
    for way in (1, 2):
        pair = [json.loads((folder / f"{seed}-{way}-{build}.json").read_text())
                for build in ("baseline", "candidate")]
        assert pair[0]["library"] != pair[1]["library"]
        row = pair[0]["result"]
        assert row == pair[1]["result"]
        totals.update({k: row[k] for k in ("calls", "learning_calls", "spikes", "synaptic_ops", "weights")})
print(totals)
PY
```

</details>

## Reproduce the measurements

Run the Bash blocks in one shell from the repository root. The standalone scripts use Python, NumPy and the two shared libraries. The end-to-end comparisons and tests also need the project's development dependencies and the bundled checkpoints. These commands keep both comparison builds outside the checkout. The test suite uses its own loader and may rebuild the local kernel.

```bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
run=$(mktemp -d)
git show dcb83768e2804fd56b07847233dd8367cef9f63d:neurogenesis/engine/spiking_core.cpp > "$run/baseline.cpp"
flags=(-O3 -funroll-loops -std=c++17 -shared -fPIC -march=x86-64-v3)
g++ "${flags[@]}" "$run/baseline.cpp" -o "$run/baseline.so"
g++ "${flags[@]}" neurogenesis/engine/spiking_core.cpp -o "$run/candidate.so"
pair=("$run/baseline.so" "$run/candidate.so")
```

The measurements used GCC 14.2.0 on hosts supporting x86-64-v3. Use a target supported by the host for both binaries. A generic x86-64 check replaces `-march=x86-64-v3` with `-march=x86-64 -ffp-contract=off`. Avoid fast math. The production loader builds with `-march=native` and accepts kernel revision 3, so a newer file timestamp cannot select an old binary. The benchmark accepts revisions 2 and 3 because the C calling convention is unchanged.

### Native matrix

[bench.py](../benchmarks/engine/bench.py) builds recurrent networks with 25% inhibitory cells, distinct outgoing targets per source and no self-links. Density equals fan-out divided by the number of other cells. Activity sets the number of primary external arrivals per burst as a fraction of the neuron count, with replacement. It does not prescribe how many neurons fire. The weak fraction sets weights below the inference cutoff. Plastic groups retain the original learning rules for weak synapses.

The default train has four bursts 16 ms apart with ties at the boundary. Shuffling changes the input order. Widely spaced bursts are 3,000 ms apart with four subthreshold probes per primary input. The probe-heavy case divides that same total probe current over 64 arrivals. The coincident stress case puts all primary inputs at zero. Input ties are allowed. Tied emitted spikes fail the comparison.

```bash
mkdir "$run/native"
for seed in 1 17; do
    native_case() {
        local name="$1"
        shift
        python -m benchmarks.engine.bench "${pair[@]}" --seed "$seed" \
            --output "$run/native/$name-$seed.json" "$@"
    }
    native_case ties --neurons 128 1024 4096 --fanout 8 --activity 1 --bursts 1 \
        --pattern coincident --batch 1 --workers 1 --iterations 2 --repeats 8
    native_case probes --neurons 256 1024 --fanout 8 64 --activity .125 --bursts 16 \
        --pattern probes --batch 1 --workers 1 --iterations 2 --repeats 10
    native_case matrix --neurons 128 1024 4096 --fanout 8 64 --activity .05 .5 \
        --batch 1 8 --workers 1 2 4 8 --iterations 3 --repeats 8
    native_case edge --neurons 1024 --fanout 8 64 --activity .125 --weak 0 .9 \
        --pattern sorted shuffled gapped --batch 1 4 --workers 1 4 --iterations 3 --repeats 8
    native_case reuse --neurons 128 1024 4096 --fanout 8 64 --activity .05 .5 \
        --pattern sorted gapped --reuse --iterations 4 --repeats 10
    native_case sparsity --neurons 256 1024 4096 --fanout 8 64 --activity .125 \
        --weak 0 .5 .9 .99 --learning 0 --batch 1 --workers 1 --iterations 5 --repeats 10
    native_case train --neurons 256 1024 --fanout 8 --activity .125 .5 --bursts 32 \
        --pattern shuffled sorted --batch 1 --workers 1 --iterations 2 --repeats 10
    python -m benchmarks.engine.scaling "${pair[@]}" --seed "$seed" --repeats 12 \
        --output "$run/scaling-$seed.json"
done
python -m benchmarks.engine.summarize "$run"/native/*.json --output "$run/native.json"
python -m benchmarks.engine.summarize --scaling "$run"/scaling-*.json --output "$run/scaling.json"

# Optional same-build control
cp "$run/baseline.so" "$run/control.so"
python -m benchmarks.engine.bench "$run/baseline.so" "$run/control.so" --neurons 128 1024 \
    --iterations 2 --repeats 5 --output "$run/control.json"
```

Each seed produces 270 native cases, excluding combinations with more workers than networks. Learning runs carry weights across iterations within each trial. Neuron state resets each episode. The harness restores initial weights before each timed trial, checks every episode in an untimed pass, then alternates baseline first and candidate first. Timings include the native calls and any worker dispatch. Network construction, the warmup, cache priming and digest checks are outside the timers. The run fails if it reaches the spike cap, emits a late or tied spike, or violates Dale’s law. SHA-256 covers the emitted times, neuron IDs, sources, voltage, threshold, neuron state, counts, synaptic operations and weights. Worker counts must agree.

[scaling.py](../benchmarks/engine/scaling.py) adds 60 cases per seed. It times normalization, capping and sleep on independent copies of the initial weights. Every repetition verifies the resulting weights and thresholds byte for byte. A regular projection uses contiguous post IDs in repeated order. A mixed projection shuffles those IDs and masks some inhibitory and lesioned cells. The fan-in is one or 64, with either 0% or 80% of weights set to zero.

For the separate AVX2 comparison, use the same shell variables and run the three pairs on each host. Reverse the order of the three comparisons for the second seed.

```bash
g++ "${flags[@]}" -U__AVX2__ neurogenesis/engine/spiking_core.cpp -o "$run/compiler.so"
for seed in 1 17; do
    pairs=(factor intrinsics combined)
    if [[ $seed = 17 ]]; then pairs=(combined intrinsics factor); fi
    for comparison in "${pairs[@]}"; do
        case "$comparison" in
            factor)     left=baseline; right=compiler ;;
            intrinsics) left=compiler; right=candidate ;;
            combined)   left=baseline; right=candidate ;;
        esac
        python -m benchmarks.engine.scaling "$run/$left.so" "$run/$right.so" \
            --fan-in 1 2 4 8 16 32 64 --repeats 12 --seed "$seed" \
            --output "$run/$comparison-$seed.json"
    done
done
for comparison in factor intrinsics combined; do
    python -m benchmarks.engine.summarize --scaling "$run/$comparison-"*.json \
        --output "$run/$comparison.json"
done
```

Compare the summaries by seed, rule, size, fan-in, fraction of zeros, layout and calls. Check that the hashes and changed-weight counts agree across all three. The report stores the three sets of timing columns on the same row.

### Public batch measurements

Use an idle host for these timings. The commands below use the library from the ordinary Python loader. We used CPUs 1–4 on Linux with a four-CPU quota. Adjust the affinity to the available cores or leave `pin=()` on platforms without `taskset`. The scripts compare workers within the same build.

```bash
(
    set -e
    export MALLOC_ARENA_MAX=2
    pin=(taskset --cpu-list 1-4)
    for trial in 1 2; do
        seeds=(1 17)
        if (( trial == 2 )); then seeds=(17 1); fi
        for seed in "${seeds[@]}"; do
            sizes=(1 2 4 8 16)
            if (( (trial == 1 && seed == 17) || (trial == 2 && seed == 1) )); then
                sizes=(16 8 4 2 1)
            fi
            for size in "${sizes[@]}"; do
                workers=(1)
                if (( size >= 2 )); then workers+=(2); fi
                if (( size >= 4 )); then workers+=(4); fi
                "${pin[@]}" python -m benchmarks.engine.batches --seed "$seed" \
                    --batch "$size" --workers "${workers[@]}" --repeats 12 \
                    --output "$run/trial-$trial-seed-$seed-size-$size.json"
            done
        done
    done
    "${pin[@]}" python -m benchmarks.engine.replay_batches --output "$run/replay-1.json"
    "${pin[@]}" python -m benchmarks.engine.replay_batches --reverse --output "$run/replay-2.json"
)
```

Match rows by seed, network parameters and batch size for the feedforward cases, and by workload and batch size for the replays. Check that both runs give identical `history_sha256` and counts. For each worker count, divide each serial `wall_ns` by its paired time, pool both runs and take the median. Run order and setup times are recorded separately from those ratios.

### End-to-end checks, profiling and tests

```bash
python -m benchmarks.engine.workloads "${pair[@]}" --repeats 17 --seed 1 --output "$run/workloads.json"
python tests/compare_engine.py "${pair[@]}" --output "$run/parity.json"
python -m pytest -qs tests/test_engine*.py

g++ "${flags[@]}" -g "$run/baseline.cpp" -o "$run/baseline-debug.so"
g++ "${flags[@]}" -g neurogenesis/engine/spiking_core.cpp -o "$run/candidate-debug.so"
for build in baseline candidate; do
    python -m benchmarks.engine.profile_kernel "$run/$build-debug.so" --seconds 5 > "$run/$build-profile.json"
done
```

The profiler needs Linux with glibc and GNU binutils. It uses the process profiling timer, so run it separately from other profilers. For the table above, sum the `inner` counts on lines 32–290 of the original source. The corresponding lines in the revised source are 41–331. These ranges end immediately before the floating-point clamp.

The [engine tests](../tests/test_engine.py) compare spike timing and learning against the Python heap. [Scheduling tests](../tests/test_engine_scheduling.py) exercise equal arrivals, fractions of a tick, out-of-window inputs, early termination, a weight update between two in-flight arrivals, mixed network sizes and parallel runs with learning. [Scaling tests](../tests/test_engine_scaling.py) compare the bits of the weights and thresholds through repeated updates, including signed zeros, one-float32-step neighbours of the cutoffs, scalar tails and disabled posts.

The [randomized comparison](../tests/compare_engine.py) tries out-of-window inputs, time increments near machine precision, shuffled and tied arrivals, lesions, transmission gains, learning, cached inference and spike caps. In the [saved run](../results/engine_parity_dev.json), four libraries and the Python heap agreed bit for bit on 1,500 episodes across 300 seeds, with 33,846 spikes and 150,345 deliveries. Independent tests compared 628,736 weights plus thresholds over 512 seeds with short rows, vector tails, signed zeros and values on both sides of a cutoff. Those tests also inject infinities and NaNs into isolated scaling calls.

The library hashes in that report are in command-line order. We used the original and revised x86-64-v3 binaries, the revised native build and the revised generic x86-64 build with contraction off, in that order. The example above compares the first two with Python. Pass the other library paths as additional positional arguments for the full check. Different compilers, processor targets and source paths can change the library hashes.

We replayed the same 1,500 episodes and 512 scaling seeds with GCC’s undefined-behavior sanitizer and floating-point cast checks. The run finished without a diagnostic and reproduced both digests. To repeat on Linux with GCC, run the commands below in the same shell.

```bash
g++ -O2 -march=native -g1 -fno-omit-frame-pointer -std=c++17 -shared -fPIC \
    -fsanitize=undefined,float-cast-overflow -fno-sanitize-recover=all \
    neurogenesis/engine/spiking_core.cpp -o "$run/instrumented.so"
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    python tests/compare_engine.py "$run/instrumented.so" --output "$run/instrumented.json"
```
