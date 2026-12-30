# Can arrivals be combined in the spiking engine?

Across seven HNN workloads, **no two delivered synaptic events reached the same neuron at the same time**. Freezing a weight when a neuron fired also changed the voltage logged for 2,732 spikes in a longer learning test. These measurements help explain why the engine keeps individual arrivals and reads a live weight when learning. They complement the [fixed-weight matrix benchmarks](propagation-performance.md).

## How often do sources coincide?

We replayed [the seven application benchmarks](engine-performance.md#end-to-end-workloads) at seed 1 using the bundled checkpoints. The [arrival counts](../results/engine_arrivals_dev.json) include 79 simulation calls, 16,845 spikes and 1,220,017 synaptic deliveries. The Python reference queue let us observe each delivery. Every call reproduced the native spike log, state and synaptic operation count, and each workload reproduced the original trace and state digest. Replies and final weights matched too.

Each row counts distinct double-precision arrival times within a call, then sums across calls. We excluded external stimuli, events that the engine skips and setup, including checkpoint loading. During learning an arrival can teach a synapse even when the target is refractory. Such events count as deliveries.

| Workload | Deliveries | Distinct times | Times with multiple deliveries | Times with multiple sources |
|---|---:|---:|---:|---:|
| Sorter, 1 item | 146 | 146 | 0 | 0 |
| Sorter, 16 items | 6,128 | 6,128 | 0 | 0 |
| Sorter, 32 items | 30,144 | 30,142 | 2 | 0 |
| Reader, 4 stories | 476,958 | 473,321 | 34 | 0 |
| Perception, 4 objects | 266,380 | 203,562 | 934 | 0 |
| Sensory learning, 4 objects | 241,018 | 192,160 | 837 | 0 |
| Speech, 4 prompts | 199,243 | 85,026 | 1,712 | 6 |
| **Total** | **1,220,017** | **990,485** | **3,519** | **6** |

Of the 3,519 shared times, 3,513 involved one source sending signals to several targets. The other six each involved two sources in the speech workload. All 233,051 deliveries at shared times went to distinct targets within their time and call. This leaves room to optimize how a single active source visits its outgoing links. Summing contributions from multiple sources into one target would have required grouping different times in these runs. Other networks can have coincident inputs. Even there, the engine checks threshold and refractory state after each arrival.

## Can the engine store the weight at firing time?

In the four sensory learning calls, **863 of 241,018** deliveries found a weight that had changed since the source fired. At 42 of those arrivals the target was outside its refractory period. We tested the effect using [two temporary C++ builds](../results/engine_in_flight_dev.json). Both stored an extra copy of the synaptic weight when scheduling a learning event. The control still read the current weight at arrival. The other build used the stored value only when adding the incoming current to the membrane voltage. Both still calculated plasticity from the current weight. Neither build is shipped.

The control matched the production engine exactly. With the stored weight, 17 of 2,433 pre-reset spike voltages changed on the four objects, and one membrane voltage differed at the end. Spike times, neuron IDs and learned weights matched.

We then started each of four streams from the same stage-six checkpoint and presented 10 noisy examples of each of the 24 familiar objects in shuffled order, using the stage-five learning rules. We verified identical input spike trains across builds at every lesson. The seed controls the samples and their order. It does not change the starting checkpoint.

| Seed | Spikes | Synaptic deliveries | Different spike voltages | Lessons with a different spike voltage | Lessons ending with different state |
|---:|---:|---:|---:|---:|---:|
| 1 | 140,213 | 13,593,594 | 681 | 209 | 5 |
| 2 | 140,096 | 13,585,094 | 687 | 209 | 2 |
| 3 | 140,159 | 13,609,976 | 696 | 206 | 4 |
| 4 | 139,915 | 13,566,534 | 668 | 202 | 3 |
| **Total** | **560,383** | **54,355,198** | **2,732** | **826** | **14** |

Only the membrane voltage differed in the 14 end states. These lessons reset membrane state at the next call. Across all 960 lessons, all spike times, neuron IDs, sources, thresholds and learned weights matched. A difference in voltage need not change a decision on a given workload.

The [two-neuron regression test](../tests/test_engine_scheduling.py) shows where it does. The source fires at 0 and 1 ms with a 2 ms delay. An external stimulus fires the target at 1.5 ms. The first synaptic arrival at 2 ms depresses the link while the target is refractory. At 3 ms the live weight leaves the target below threshold. With the stored weight of 1.125 it fires again. The final weight is **0.306524 with the live read and 1.467752 with the stored value**. The live build, control and Python reference agree.

## Reproduce the checks

Run from the repository root on Linux with a C++17 compiler, a freshly built native kernel and the bundled checkpoints. Set `PYTHONHASHSEED=0`, `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` before starting Python. The examples use the revision 3 event layout and the reference queue's tuple format. The first example groups every delivered event by exact time as an independent check of the counts taken in queue order. Run the second example in a separate process. It builds both experimental libraries in a temporary directory.

<details>
<summary>Verify the 79 calls against the native engine</summary>

```python
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from benchmarks.engine import workloads
from neurogenesis.engine import network


def count(case):
    net_class = network.EventDrivenSpikingNetwork
    run = net_class.run
    stats = Counter()
    lib = network._load_cpp_kernel()
    root = Path("checkpoints")
    native = workloads.run_once(case, root, 1, lib, audit=True)
    prepared = workloads.setup(case, root, 1)

    def observed(net, *args, **kw):
        learning = kw.get("enable_learning", False)
        pending = {}
        arrivals = defaultdict(list)

        class Queue:
            @staticmethod
            def heappush(queue, e):
                if learning and e[3] >= 0:
                    pending[e[1]] = net.syn_weight[e[3]]
                heapq.heappush(queue, e)

            @staticmethod
            def heappop(queue):
                e = heapq.heappop(queue)
                t, order, post, syn, pre, _ = e
                refractory = t < net.t_ref_end[post]
                if syn >= 0 and not net.is_lesioned[post] and (learning or not refractory):
                    arrivals[t].append((pre, post))
                    if learning and pending.pop(order) != net.syn_weight[syn]:
                        stats["weight_changed_in_transit"] += 1
                        if not refractory:
                            stats["weight_changed_outside_refractory"] += 1
                return e

        kw["backend"] = "python"
        with patch.object(network, "heapq", Queue):
            result = run(net, *args, **kw)
        assert not pending and result.total_spikes < kw.get("max_spikes", 8000)
        assert sum(map(len, arrivals.values())) == result.synaptic_ops
        if learning:
            stats["learning_deliveries"] += result.synaptic_ops
        stats["deliveries"] += result.synaptic_ops
        stats["arrival_times"] += len(arrivals)
        for events in arrivals.values():
            sources = len({pre for pre, post in events})
            stats["max_sources_at_one_time"] = max(stats["max_sources_at_one_time"], sources)
            stats["repeat_target_at_same_time"] += len(events) - len({post for pre, post in events})
            if len(events) > 1:
                stats["shared_times"] += 1
                stats["deliveries_at_shared_times"] += len(events)
            if sources > 1:
                stats["multi_source_times"] += 1
                stats["deliveries_at_multi_source_times"] += len(events)
        return result

    with patch.object(workloads, "setup", return_value=prepared):
        with patch.object(net_class, "run", observed):
            assert workloads.run_once(case, root, 1, lib, audit=True) == native
    return stats


recorded = json.loads(Path("results/engine_arrivals_dev.json").read_text())
for row in recorded["cases"]:
    observed = count(row["workload"])
    metadata = {"seed", "workload", "calls", "spikes", "trace_state_sha256", "changed_weights"}
    assert all(observed[k] == v for k, v in row.items() if k not in metadata)
    assert set(observed) <= set(row)
    print(row["workload"], dict(observed))
```

</details>

<details>
<summary>Rebuild both controls and replay the learning episodes</summary>

Each printed row gives the sample seed (0 for the four canonical objects), spikes, synaptic deliveries, changed pre-reset voltages, affected lessons and differing end states. The last three lines give the spike times and final weight in the two-neuron test, in production, control and stored-weight order.

```python
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from benchmarks.engine import workloads
from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.engine import network
from neurogenesis.world.sensory_world import EmbodiedWorld


def build(folder, name, text):
    src = folder / (name + ".cpp")
    so = folder / (name + ".so")
    src.write_text(text)
    subprocess.run(["g++", "-O3", "-march=native", "-funroll-loops",
                    "-std=c++17", "-shared", "-fPIC", src, "-o", so], check=True)
    return workloads.load(so)


with TemporaryDirectory() as folder:
    src = Path("neurogenesis/engine/spiking_core.cpp").read_text()
    tag = "    };\n};\n\ninline bool event_less"
    assign = "event.syn_idx = s;"
    read = "std::fma(syn_weight[s], tx_gain, v[j])"
    assert all(src.count(x) == 1 for x in (tag, assign, read))
    added = src.replace(tag, tag.replace("\n};", "\n    float at_send = 0.0f;\n};"))
    added = added.replace(assign, assign + "\n                            event.at_send = syn_weight[s];")
    frozen = added.replace(read, "std::fma(ev.at_send, tx_gain, v[j])")
    libraries = [network._load_cpp_kernel(), build(Path(folder), "live", added),
                 build(Path(folder), "frozen", frozen)]


def new_brain(lib):
    with patch.object(network, "_LIB_CACHE", lib):
        brain = NeuroGenesisBrain.load(Path("checkpoints/stage_6.npz"))
        assert brain.net._lib is lib and lib is not None
        return brain


def measure(brain, item):
    r = brain.experience(item, stage_id=5)
    assert brain.net.verify_dales_law() and r.is_strictly_sequential() and not r.simultaneous_count
    trace = workloads.digest(r.spike_times, r.spike_neurons, r.spike_sources,
                             r.spike_theta, r.spike_counts, r.first_spike_times)
    return trace, r.spike_v, workloads.state(brain.net), r.synaptic_ops


for seed in (0, 1, 2, 3, 4):
    world = EmbodiedWorld(seed=seed)
    if seed == 0:
        items = [world.canonical(name) for name in ("apple", "coffee", "ice", "bell")]
    else:
        items = world.build_dataset(world.core_concepts, samples_per_concept=10, seed=seed)
    brains = [new_brain(lib) for lib in libraries]
    n_spikes = n_deliveries = changed = lessons = end_states = 0
    for item in items:
        live, shadow, sent = [measure(b, item) for b in brains]
        assert live[0] == shadow[0] == sent[0] and live[3] == shadow[3] == sent[3]
        assert live[2] == shadow[2] and live[1].tobytes() == shadow[1].tobytes()
        assert brains[0].net.syn_weight.tobytes() == brains[2].net.syn_weight.tobytes()
        n_spikes += len(live[1])
        n_deliveries += live[3]
        changes = np.count_nonzero(live[1].view("u4") != sent[1].view("u4"))
        changed += changes
        lessons += changes > 0
        end_states += live[2] != sent[2]
    print(seed, n_spikes, n_deliveries, changed, lessons, end_states)


for lib in libraries:
    with patch.object(network, "_LIB_CACHE", lib):
        net = network.EventDrivenSpikingNetwork(seed=1)
        for pop in ("pre", "post"):
            net.add_population(pop, "test", 1, tau_ref=1., theta_adapt_inc=0.,
                               v_reset=0., heterogeneity=0.)
        net.add_projection("link", "pre", "post", w_init_range=(1.125, 1.125),
                           w_max=1.5, delay_range=(2., 2.))
        net.compile()
        result = net.run(np.array([0., 1., 1.5]), np.array([0, 0, 1]), np.full(3, 1.5),
                         enable_learning=True, group_lr={"link": .5}, a_minus=1.,
                         ltd_inactive=0.)
        print(result.spike_times.tolist(), float(net.syn_weight[0]))
```

</details>
