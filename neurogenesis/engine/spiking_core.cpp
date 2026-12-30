/*
 * NeuroGenesis Event-Driven Continuous-Time Spiking Neural Kernel (C++17)
 *
 * Implements strictly sequential, asynchronous, one-event-at-a-time spiking dynamics:
 *   - Continuous-time priority queue with a timing wheel and overflow heap
 *   - Exact analytical exponential decay of membrane potential V(t) and adaptive threshold theta(t)
 *   - Absolute refractory periods & spike-frequency adaptation (ALIF neurons)
 *   - Strict Dale's Law (excitatory weights >= 0, inhibitory weights <= 0)
 *   - Individualized continuous axonal conduction delays d_ij > 0
 *   - Local causal asymmetric STDP & hippocampal symmetric coincidence STDP (Mishra et al. 2016)
 *   - Heterosynaptic competition, Turrigiano homeostatic synaptic scaling, and intrinsic plasticity
 *   - Full causal spike-by-spike logging (timestamp, neuron_id, triggering pre_neuron, V, theta)
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

struct SpikeEvent {
    double time;         // Exact continuous time in ms
    // External inputs are enqueued first. Then each spike enqueues its
    // outgoing edges in row order. The pair (emission, position) preserves
    // that ordering even when some edges are skipped. Each fits in 32 bits
    // since both max_spikes and the array lengths are signed int32_t.
    uint64_t seq_id;     // High half: 1-based emission or 0 for an input
    int32_t target;
    union {
        float current;   // External input or frozen inference current
        int32_t syn_idx; // Learning reads a live weight at arrival
    };
};

inline bool event_less(const SpikeEvent& a, const SpikeEvent& b) {
    return (a.time < b.time) || (a.time == b.time && a.seq_id < b.seq_id);
}

inline void heap_push(std::vector<SpikeEvent>& heap, const SpikeEvent& ev) {
    size_t idx = heap.size();
    heap.emplace_back();
    while (idx > 0) {
        size_t parent = (idx - 1) >> 2;
        if (event_less(ev, heap[parent])) {
            heap[idx] = heap[parent];
            idx = parent;
        } else {
            break;
        }
    }
    heap[idx] = ev;
}

inline SpikeEvent heap_pop(std::vector<SpikeEvent>& heap) {
    SpikeEvent top = heap[0];
    SpikeEvent last = heap.back();
    heap.pop_back();
    const size_t n = heap.size();
    if (n > 0) {
        size_t idx = 0;
        while (true) {
            size_t c0 = (idx << 2) + 1;
            if (c0 >= n) break;
            size_t best;
            if (c0 + 3 < n) {
                size_t b01 = event_less(heap[c0 + 1], heap[c0]) ? (c0 + 1) : c0;
                size_t b23 = event_less(heap[c0 + 3], heap[c0 + 2]) ? (c0 + 3) : (c0 + 2);
                best = event_less(heap[b23], heap[b01]) ? b23 : b01;
            } else {
                best = c0;
                for (size_t c = c0 + 1; c < n; ++c) {
                    if (event_less(heap[c], heap[best])) {
                        best = c;
                    }
                }
            }
            if (event_less(heap[best], last)) {
                heap[idx] = heap[best];
                idx = best;
            } else {
                break;
            }
        }
        heap[idx] = last;
    }
    return top;
}

struct ActiveEdge {
    float delay;
    float eff_w;
    int32_t post_k;
};

// Sort vector in DESCENDING order of (time, seq_id) so minimum element is at .back()
inline void sort_desc(std::vector<SpikeEvent>& v) {
    const size_t n = v.size();
    if (n <= 1) return;
    if (n <= 32) {
        for (size_t i = 1; i < n; ++i) {
            SpikeEvent key = v[i];
            size_t j = i;
            while (j > 0 && event_less(v[j - 1], key)) {
                v[j] = v[j - 1];
                --j;
            }
            v[j] = key;
        }
    } else {
        std::sort(v.begin(), v.end(), [](const SpikeEvent& a, const SpikeEvent& b) {
            return event_less(b, a);
        });
    }
}

struct HierWheelQueue {
    // Level 1: 64 coarse slots x 0.25 ms = 16.0 ms ring window
    static constexpr double L1_INV = 4.0;
    static constexpr int64_t L1_SLOTS = 64;
    static constexpr int64_t L1_MASK = L1_SLOTS - 1;
    // Level 2: 64 fine sub-slots per 0.25 ms slice -> 1/256 ms = 0.00390625 ms
    static constexpr double L2_INV = 256.0;
    static constexpr int64_t L2_SLOTS = 64;
    static constexpr int64_t L2_MASK = L2_SLOTS - 1;
    static constexpr double MAX_WHEEL_T = 1e12;

    std::vector<SpikeEvent> l1_wheel[L1_SLOTS];
    uint64_t l1_occ = 0;
    std::vector<SpikeEvent> l2_wheel[L2_SLOTS];
    uint64_t l2_occ = 0;
    std::vector<SpikeEvent> overflow;
    // Future external inputs form a linear stream even across gaps of
    // thousands of windows. In-flight synapses can still use the heap.
    std::vector<SpikeEvent> future_inputs;
    size_t next_input = 0;

    int64_t l1_win_start = 0;
    int64_t l1_win_end = L1_SLOTS;
    int64_t cur_l1_tick = 0;
    int64_t cur_l2_tick = 0;
    uint32_t cur_l1_slot = 0;
    uint32_t cur_l2_slot = 0;
    bool initialized = false;

    void reset() {
        if (!initialized) {
            for (int i = 0; i < L1_SLOTS; ++i) l1_wheel[i].reserve(64);
            for (int i = 0; i < L2_SLOTS; ++i) l2_wheel[i].reserve(32);
            overflow.reserve(2048);
            initialized = true;
        } else {
            uint64_t m1 = l1_occ;
            while (m1) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(m1));
                l1_wheel[b].clear();
                m1 &= (m1 - 1);
            }
            l1_occ = 0;
            uint64_t m2 = l2_occ;
            while (m2) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctzll(m2));
                l2_wheel[b].clear();
                m2 &= (m2 - 1);
            }
            l2_occ = 0;
            overflow.clear();
            future_inputs.clear();
            next_input = 0;
        }
        l1_win_start = 0;
        l1_win_end = L1_SLOTS;
        cur_l1_tick = 0;
        cur_l2_tick = 0;
        cur_l1_slot = 0;
        cur_l2_slot = 0;
    }

    inline void push_l2_sorted(uint32_t s2, const SpikeEvent& ev) {
        auto& vec = l2_wheel[s2];
        size_t pos = vec.size();
        vec.emplace_back();
        while (pos > 0 && event_less(vec[pos - 1], ev)) {
            vec[pos] = vec[pos - 1];
            --pos;
        }
        vec[pos] = ev;
        l2_occ |= (1ULL << s2);
    }

    inline void push_l1(int64_t tick, const SpikeEvent& ev) {
        uint32_t slot = static_cast<uint32_t>(tick & L1_MASK);
        l1_wheel[slot].push_back(ev);
        l1_occ |= (1ULL << slot);
    }

    inline void push(const SpikeEvent& ev) {
        double t_arr = ev.time;
        if (t_arr >= 0.0 && t_arr < MAX_WHEEL_T) {
            int64_t t2 = static_cast<int64_t>(t_arr * L2_INV);
            if (t2 < cur_l2_tick) t2 = cur_l2_tick;
            int64_t t1 = t2 >> 6;
            if (t1 == cur_l1_tick) {
                uint32_t s2 = static_cast<uint32_t>(t2 & L2_MASK);
                if (t2 == cur_l2_tick) {
                    push_l2_sorted(s2, ev);
                } else {
                    l2_wheel[s2].push_back(ev);
                    l2_occ |= (1ULL << s2);
                }
                return;
            }
            if (t1 < l1_win_end) {
                push_l1(t1, ev);
                return;
            }
        }
        heap_push(overflow, ev);
    }

    inline void push_input(const SpikeEvent& ev) {
        if (ev.time < 1.0 / L2_INV) {
            // Collect the initial burst before sorting. Inserting ties one
            // at a time into a reverse-sorted bucket would be quadratic.
            l2_wheel[0].push_back(ev);
            l2_occ |= 1;
        } else if (ev.time >= L1_SLOTS / L1_INV && ev.time < MAX_WHEEL_T) {
            future_inputs.push_back(ev);
        } else {
            push(ev);
        }
    }

    void finish_inputs() {
        sort_desc(l2_wheel[0]);
        // Only window order matters here. Fine buckets order exact ties
        // by seq_id, including ties between external inputs and synapses.
        const auto earlier = [](const SpikeEvent& a, const SpikeEvent& b) { return a.time < b.time; };
        if (!std::is_sorted(future_inputs.begin(), future_inputs.end(), earlier)) {
            std::sort(future_inputs.begin(), future_inputs.end(), earlier);
        }
    }

    inline bool advance() {
        uint64_t m2 = l2_occ & (~0ULL << cur_l2_slot);
        if (m2 != 0) {
            uint32_t next_s2 = static_cast<uint32_t>(__builtin_ctzll(m2));
            cur_l2_slot = next_s2;
            cur_l2_tick = (cur_l1_tick << 6) | next_s2;
            sort_desc(l2_wheel[cur_l2_slot]);
            return true;
        }

        while (true) {
            uint64_t m1 = l1_occ & (~0ULL << cur_l1_slot);
            if (m1 != 0) {
                uint32_t next_s1 = static_cast<uint32_t>(__builtin_ctzll(m1));
                cur_l1_slot = next_s1;
                cur_l1_tick = l1_win_start + next_s1;
                l1_occ &= ~(1ULL << next_s1);
                auto& src_vec = l1_wheel[next_s1];
                for (const auto& ev : src_vec) {
                    int64_t t2 = static_cast<int64_t>(ev.time * L2_INV);
                    uint32_t s2 = static_cast<uint32_t>(t2 & L2_MASK);
                    l2_wheel[s2].push_back(ev);
                    l2_occ |= (1ULL << s2);
                }
                src_vec.clear();
                if (l2_occ != 0) {
                    uint32_t first_s2 = static_cast<uint32_t>(__builtin_ctzll(l2_occ));
                    cur_l2_slot = first_s2;
                    cur_l2_tick = (cur_l1_tick << 6) | first_s2;
                    sort_desc(l2_wheel[cur_l2_slot]);
                    return true;
                }
                continue;
            }

            // Refill from both sources, starting at the earlier window.
            // Sorting each fine bucket also resolves ties between sources.
            const bool more_inputs = next_input < future_inputs.size();
            if (overflow.empty() && !more_inputs) return false;
            double t0 = more_inputs ? future_inputs[next_input].time : overflow[0].time;
            if (!overflow.empty() && overflow[0].time < t0) t0 = overflow[0].time;
            if (t0 >= MAX_WHEEL_T || t0 < 0.0) return true;
            int64_t min_t1 = static_cast<int64_t>(t0 * L1_INV);
            if (min_t1 < l1_win_end) min_t1 = l1_win_end;
            l1_win_start = min_t1 & ~L1_MASK;
            l1_win_end = l1_win_start + L1_SLOTS;
            cur_l1_slot = 0;

            while (next_input < future_inputs.size()) {
                const auto& ev = future_inputs[next_input];
                int64_t t1 = static_cast<int64_t>(ev.time * L1_INV);
                if (t1 >= l1_win_end) break;
                push_l1(t1, ev);
                ++next_input;
            }
            while (!overflow.empty()) {
                double ot = overflow[0].time;
                if (ot >= MAX_WHEEL_T || ot < 0.0) break;
                int64_t t1 = static_cast<int64_t>(ot * L1_INV);
                if (t1 >= l1_win_end) break;
                push_l1(t1, heap_pop(overflow));
            }
            if (l1_occ == 0 && !overflow.empty()) return true;
        }
    }

    // Every push already checked the horizon. Retire a drained slot
    // here, once, when the next event actually needs a new slot.
    inline bool pop(SpikeEvent& out) {
        if (l2_wheel[cur_l2_slot].empty()) {
            l2_occ &= ~(1ULL << cur_l2_slot);
            if (!advance()) return false;
            if (l2_wheel[cur_l2_slot].empty()) {
                out = heap_pop(overflow);
                return true;
            }
        }
        auto& vec = l2_wheel[cur_l2_slot];
        out = vec.back();
        vec.pop_back();
        return true;
    }
};

inline float clampf(float val, float lo, float hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

#if defined(__AVX2__)
// Each lane updates one weight, outside the event loop. As in clampf(),
// a strict lower-bound violation wins. MINPS takes its second operand
// on ties or unordered comparisons, preserving signed zero and NaNs.
inline __m256 scale_weights(__m256 weights, __m256 factors, __m256 enabled,
                            const float* lo, const float* hi) {
    const __m256 scaled = _mm256_mul_ps(weights, factors);
    const __m256 minimum = _mm256_loadu_ps(lo);
    const __m256 capped = _mm256_min_ps(_mm256_loadu_ps(hi), scaled);
    const __m256 clipped = _mm256_blendv_ps(capped, minimum, _mm256_cmp_ps(scaled, minimum, _CMP_LT_OQ));
    return _mm256_blendv_ps(weights, clipped, enabled);
}
#endif

}  // namespace

extern "C" {

// Keep in sync with network._compatible_kernel. Revision 3 shares the
// revision-2 ABI but a stale binary lacks the optimized scheduler.
int neurogenesis_kernel_revision() { return 3; }

/**
 * Run a continuous-time, strictly one-at-a-time event-driven spiking simulation.
 *
 * Returns 0 on success.
 */
int run_event_driven_sim(
    // Network topology sizes
    int32_t n_neurons,
    int32_t /*n_synapses*/,
    int32_t n_groups,
    // Neuron static parameters [n_neurons]
    const uint8_t* __restrict__ is_inhibitory,
    const uint8_t* __restrict__ is_lesioned,
    const float* __restrict__ /*tau_m*/,
    const float* __restrict__ /*tau_theta*/,
    const float* __restrict__ tau_ref,
    const float* __restrict__ v_rest,
    const float* __restrict__ v_reset,
    const float* __restrict__ theta_base,
    const float* __restrict__ theta_adapt_inc,
    const float* __restrict__ tau_trace_pre,
    const float* __restrict__ tau_trace_post,
    // Compile-time cached 1.0 / tau [n_neurons]
    const double* __restrict__ inv_m_ptr,
    const double* __restrict__ inv_th_ptr,
    const double* __restrict__ inv_pre_ptr,
    const double* __restrict__ inv_post_ptr,
    // Neuron dynamic state [n_neurons] (in/out)
    float* __restrict__ v,
    float* __restrict__ theta,
    double* __restrict__ t_last,
    double* __restrict__ t_ref_end,
    float* __restrict__ x_trace,
    float* __restrict__ y_trace,
    double* __restrict__ t_last_spike,
    int32_t* __restrict__ spike_count,
    double* __restrict__ first_spike_time,
    // Synapse arrays [n_synapses]
    const int32_t* __restrict__ syn_pre,
    const int32_t* __restrict__ syn_post,
    float* __restrict__ syn_weight,           // in/out (modified by STDP if learning enabled)
    const float* __restrict__ syn_delay,
    const int32_t* __restrict__ syn_group,
    const float* __restrict__ syn_w_min,
    const float* __restrict__ syn_w_max,
    // Outgoing CSR [n_neurons + 1], [n_synapses] + group-run headers
    const int32_t* __restrict__ out_row_ptr,
    const int32_t* __restrict__ out_syn_idx,
    const int32_t* __restrict__ out_grp_ptr,
    const int32_t* __restrict__ out_grp_id,
    const int32_t* __restrict__ out_grp_start,
    const int32_t* __restrict__ out_grp_end,
    // Incoming CSR [n_neurons + 1], [n_synapses] + group-run headers
    const int32_t* __restrict__ in_row_ptr,
    const int32_t* __restrict__ in_syn_idx,
    const int32_t* __restrict__ in_grp_ptr,
    const int32_t* __restrict__ in_grp_id,
    const int32_t* __restrict__ in_grp_start,
    const int32_t* __restrict__ in_grp_end,
    // External sensory spike train [n_ext]
    int32_t n_ext,
    const double* __restrict__ ext_times,
    const int32_t* __restrict__ ext_neurons,
    const float* __restrict__ ext_currents,
    // Learning & simulation parameters
    double t_max,
    int32_t max_spikes,
    int32_t reset_state,
    int32_t enable_learning,
    int32_t reuse_edge_cache,
    const float* __restrict__ group_lr,        // [n_groups]
    const float* __restrict__ group_mod,       // [n_groups] neuromodulator gain
    const float* __restrict__ group_tx_gain,   // [n_groups] cholinergic presynaptic transmission gain (Hasselmo 1999)
    const uint8_t* __restrict__ group_sym,     // [n_groups] 0=causal STDP, 1=symmetric coincidence STDP
    float a_plus,
    float a_minus,
    float ltd_inactive,
    double min_spike_dt_epsilon,  // Biophysical micro-separation (e.g. 1e-4 ms) preventing exact ties
    // Outputs
    double* __restrict__ out_spike_times,      // [max_spikes]
    int32_t* __restrict__ out_spike_neurons,   // [max_spikes]
    int32_t* __restrict__ out_spike_sources,   // [max_spikes]
    float* __restrict__ out_spike_v,           // [max_spikes]
    float* __restrict__ out_spike_theta,       // [max_spikes]
    int32_t* __restrict__ out_n_spikes,
    int64_t* __restrict__ out_syn_ops,
    int32_t* __restrict__ out_simultaneous_count
) {
    (void)out_row_ptr;
    (void)in_row_ptr;
    if (reset_state) {
        for (int32_t i = 0; i < n_neurons; ++i) {
            v[i] = v_rest[i];
            theta[i] = theta_base[i];
            t_last[i] = 0.0;
            t_ref_end[i] = -1e9;
            x_trace[i] = 0.0f;
            y_trace[i] = 0.0f;
            t_last_spike[i] = -1e9;
            spike_count[i] = 0;
            first_spike_time[i] = -1.0;
        }
    } else {
        for (int32_t i = 0; i < n_neurons; ++i) {
            spike_count[i] = 0;
            first_spike_time[i] = -1.0;
        }
    }

    // Reusable per-thread scratch buffers (zero heap allocation overhead across calls)
    thread_local HierWheelQueue tq;
    tq.reset();
    thread_local std::vector<ActiveEdge> active_edges;
    thread_local std::vector<int32_t> edge_start;
    thread_local std::vector<int32_t> edge_count;
    thread_local const float* cached_weight_ptr = nullptr;
    thread_local int32_t cached_n_neurons = -1;
    if (!enable_learning) {
        const bool can_reuse = (reuse_edge_cache != 0)
            && (cached_weight_ptr == syn_weight)
            && (cached_n_neurons == n_neurons)
            && (static_cast<int32_t>(edge_start.size()) >= n_neurons);
        if (!can_reuse) {
            active_edges.clear();
            if (static_cast<int32_t>(edge_start.size()) < n_neurons) {
                edge_start.resize(n_neurons);
                edge_count.resize(n_neurons);
            }
            std::fill(edge_start.begin(), edge_start.begin() + n_neurons, -1);
            cached_weight_ptr = syn_weight;
            cached_n_neurons = n_neurons;
        }
    } else {
        cached_weight_ptr = nullptr;
    }

    thread_local std::vector<uint8_t> group_plastic;
    thread_local std::vector<float> group_eff_lr;
    if (static_cast<int32_t>(group_plastic.size()) < n_groups) {
        group_plastic.resize(n_groups);
        group_eff_lr.resize(n_groups);
    }
    if (enable_learning) {
        for (int32_t g = 0; g < n_groups; ++g) {
            float elr = group_lr[g] * group_mod[g];
            group_eff_lr[g] = elr;
            group_plastic[g] = (elr > 0.0f) ? 1 : 0;
        }
    } else {
        for (int32_t g = 0; g < n_groups; ++g) {
            group_eff_lr[g] = 0.0f;
            group_plastic[g] = 0;
        }
    }

    const uint8_t* __restrict__ g_plastic_ptr = group_plastic.data();
    const float* __restrict__ g_eff_lr_ptr = group_eff_lr.data();

    for (int32_t e = 0; e < n_ext; ++e) {
        int32_t target = ext_neurons[e];
        if (target < 0 || target >= n_neurons) continue;
        if (is_lesioned[target]) continue;
        double t_ev = ext_times[e];
        if (!(0.0 <= t_ev && t_ev <= t_max)) continue;
        tq.push_input(SpikeEvent{t_ev, static_cast<uint64_t>(e), target, ext_currents[e]});
    }

    tq.finish_inputs();

    int32_t n_emitted = 0;
    int64_t syn_ops = 0;
    int32_t simultaneous_count = 0;
    double last_global_spike_time = -1e9;

    SpikeEvent ev;
    while (n_emitted < max_spikes && tq.pop(ev)) {
        double t = ev.time;
        int32_t j = ev.target;
        if (is_lesioned[j]) continue;
        if (!enable_learning && t < t_ref_end[j]) continue;

        // 1. Exact analytical exponential decay of neuron j from t_last[j] to t
        // Use an explicit fused multiply-add wherever network.py uses _add_scaled.
        // Rounding the product separately can change which neurons reach threshold
        // on builds without hardware FMA or with contraction disabled.
        double dt = t - t_last[j];
        if (dt > 0.0) {
            float vj = v[j];
            float vr = v_rest[j];
            if (vj != vr) {
                float decay_m = std::exp(static_cast<float>(-dt * inv_m_ptr[j]));
                v[j] = std::fma(vj - vr, decay_m, vr);
            }
            float thj = theta[j];
            float thb = theta_base[j];
            if (thj != thb) {
                float decay_th = std::exp(static_cast<float>(-dt * inv_th_ptr[j]));
                theta[j] = std::fma(thj - thb, decay_th, thb);
            }
            t_last[j] = t;
        }

        const bool not_refractory = (t >= t_ref_end[j]);

        // 2. Deliver the single incoming event impulse
        const uint32_t parent = static_cast<uint32_t>(ev.seq_id >> 32);
        if (parent) {
            syn_ops += 1;
            const int32_t s = enable_learning ? ev.syn_idx : -1;
            // During the absolute refractory period, high-conductance K+ rectifier channels
            // clamp membrane voltage at V_reset (preventing sub-E_K double-hyperpolarization).
            if (not_refractory) {
                float new_v;
                if (!enable_learning) {
                    new_v = v[j] + ev.current;
                } else {
                    int32_t g_s = syn_group[s];
                    float tx_gain = (g_s >= 0 && g_s < n_groups) ? group_tx_gain[g_s] : 1.0f;
                    new_v = std::fma(syn_weight[s], tx_gain, v[j]);
                }
                if (new_v < -8.0f) new_v = -8.0f;
                v[j] = new_v;
            }

            // Pre-synaptic arrival plasticity (anti-causal LTD or Mishra-2016 symmetric coincidence LTP)
            if (enable_learning && !is_inhibitory[j]) {
                int32_t g = syn_group[s];
                if (g >= 0 && g < n_groups) {
                    float lr = g_eff_lr_ptr[g];
                    if (lr > 0.0f && t_last_spike[j] > -1e8 && y_trace[j] > 0.03f) {
                        double dt_post = t - t_last_spike[j];
                        if (dt_post > 0.05 && dt_post < 4.5 * tau_trace_post[j]) {
                            float y_now = y_trace[j] * std::exp(static_cast<float>(-dt_post * inv_post_ptr[j]));
                            if (y_now > 0.03f) {
                                float w = syn_weight[s];
                                float dw = 0.0f;
                                if (group_sym[g]) {
                                    dw = lr * (0.75f * a_plus) * y_now * (syn_w_max[s] - w);
                                } else {
                                    dw = -lr * a_minus * y_now * (w - syn_w_min[s]);
                                }
                                float new_w = clampf(w + dw, syn_w_min[s], syn_w_max[s]);
                                if (!is_inhibitory[syn_pre[s]] && new_w < 0.0f) new_w = 0.0f;
                                if (is_inhibitory[syn_pre[s]] && new_w > 0.0f) new_w = 0.0f;
                                syn_weight[s] = new_w;
                            }
                        }
                    }
                }
            }
        } else {
            // External sensory receptor trigger
            if (not_refractory) {
                v[j] += ev.current;
            }
        }

        // 3. Check firing threshold strictly for THIS single neuron j
        if (not_refractory && v[j] >= theta[j]) {
            // Ensure biophysical strict monotonicity in spike timestamp log
            double spike_t = t;
            if (spike_t <= last_global_spike_time) {
                spike_t = last_global_spike_time + min_spike_dt_epsilon;
                if (spike_t <= last_global_spike_time) {
                    // The requested separation can be smaller than one tick of a double.
                    spike_t = std::nextafter(last_global_spike_time, std::numeric_limits<double>::infinity());
                }
            }
            // The current arrived in time, but a separation can move a spike
            // beyond the window. Do not reset the neuron or teach a late spike.
            if (spike_t > t_max) continue;
            if (spike_t <= last_global_spike_time) {
                simultaneous_count += 1;
            }
            last_global_spike_time = spike_t;

            float v_before_reset = v[j];
            float th_at_spike = theta[j];

            // Record spike event
            out_spike_times[n_emitted] = spike_t;
            out_spike_neurons[n_emitted] = j;
            // The emitting neuron is already in the immutable log prefix.
            out_spike_sources[n_emitted] = parent ? out_spike_neurons[parent - 1] : -1;
            out_spike_v[n_emitted] = v_before_reset;
            out_spike_theta[n_emitted] = th_at_spike;
            n_emitted += 1;

            // Update neuron j post-spike state
            v[j] = v_reset[j];
            theta[j] += theta_adapt_inc[j];
            t_ref_end[j] = spike_t + tau_ref[j];

            if (t_last_spike[j] > -1e8) {
                double dt_sp = spike_t - t_last_spike[j];
                if (dt_sp > 0.0) {
                    x_trace[j] *= std::exp(static_cast<float>(-dt_sp * inv_pre_ptr[j]));
                    y_trace[j] *= std::exp(static_cast<float>(-dt_sp * inv_post_ptr[j]));
                }
            }
            x_trace[j] = std::min(x_trace[j] + 1.0f, 4.0f);
            y_trace[j] = std::min(y_trace[j] + 1.0f, 4.0f);
            t_last_spike[j] = spike_t;
            t_last[j] = spike_t;

            spike_count[j] += 1;
            if (first_spike_time[j] < 0.0) {
                first_spike_time[j] = spike_t;
            }

            // 4. Post-synaptic spike causal STDP + heterosynaptic competition (active-group fast-skip)
            if (enable_learning && !is_inhibitory[j]) {
                int32_t r_start = in_grp_ptr[j];
                int32_t r_end = in_grp_ptr[j + 1];
                for (int32_t r = r_start; r < r_end; ++r) {
                    int32_t g = in_grp_id[r];
                    if (g < 0 || g >= n_groups) continue;
                    float lr = g_eff_lr_ptr[g];
                    if (lr <= 0.0f) continue;

                    int32_t idx_end = in_grp_end[r];
                    for (int32_t idx = in_grp_start[r]; idx < idx_end; ++idx) {
                        int32_t s = in_syn_idx[idx];
                        int32_t pre_i = syn_pre[s];
                        float w = syn_weight[s];
                        float dw = 0.0f;

                        bool causal_hit = false;
                        if (t_last_spike[pre_i] > -1e8 && x_trace[pre_i] > 0.02f) {
                            double t_arr = t_last_spike[pre_i] + static_cast<double>(syn_delay[s]);
                            double dt_causal = spike_t - t_arr;
                            if (dt_causal >= -0.25 && dt_causal < 4.5 * tau_trace_pre[pre_i]) {
                                float x_now = (dt_causal <= 0.0)
                                    ? x_trace[pre_i]
                                    : x_trace[pre_i] * std::exp(static_cast<float>(-dt_causal * inv_pre_ptr[pre_i]));
                                if (x_now > 0.02f) {
                                    // Multiplicative soft-bound causal LTP
                                    dw = lr * a_plus * x_now * (syn_w_max[s] - w);
                                    causal_hit = true;
                                }
                            }
                        }

                        if (!causal_hit && ltd_inactive > 0.0f) {
                            // Heterosynaptic competition: silent pre-synaptic inputs onto a firing
                            // neuron weaken slightly, carving crisp selective receptive fields.
                            dw = -lr * ltd_inactive * (w - syn_w_min[s]);
                        }

                        if (dw != 0.0f) {
                            float new_w = clampf(w + dw, syn_w_min[s], syn_w_max[s]);
                            if (!is_inhibitory[pre_i] && new_w < 0.0f) new_w = 0.0f;
                            if (is_inhibitory[pre_i] && new_w > 0.0f) new_w = 0.0f;
                            syn_weight[s] = new_w;
                        }
                    }
                }
            }

            // 5. Schedule outgoing axonal spikes strictly into the future (spike_t + delay[s])
            const uint64_t seq_base = static_cast<uint64_t>(n_emitted) << 32;
            if (!enable_learning) {
                if (edge_start[j] < 0) {
                    int32_t est = static_cast<int32_t>(active_edges.size());
                    edge_start[j] = est;
                    int32_t r_start = out_grp_ptr[j];
                    int32_t r_end = out_grp_ptr[j + 1];
                    for (int32_t r = r_start; r < r_end; ++r) {
                        int32_t g_s = out_grp_id[r];
                        float tx_g = (g_s >= 0 && g_s < n_groups) ? group_tx_gain[g_s] : 1.0f;
                        if (tx_g == 0.0f) continue;
                        int32_t idx_end = out_grp_end[r];
                        for (int32_t idx = out_grp_start[r]; idx < idx_end; ++idx) {
                            int32_t s = out_syn_idx[idx];
                            float eff_w = syn_weight[s] * tx_g;
                            if (std::fabs(eff_w) <= 0.003f) continue;
                            int32_t post_k = syn_post[s];
                            if (is_lesioned[post_k]) continue;
                            active_edges.push_back(ActiveEdge{syn_delay[s], eff_w, post_k});
                        }
                    }
                    edge_count[j] = static_cast<int32_t>(active_edges.size()) - est;
                }
                int32_t est = edge_start[j];
                int32_t ecnt = edge_count[j];
                const ActiveEdge* __restrict__ eptr = active_edges.data() + est;
                for (int32_t k = 0; k < ecnt; ++k) {
                    int32_t post_k = eptr[k].post_k;
                    double t_arr = spike_t + static_cast<double>(eptr[k].delay);
                    if (t_arr <= t_max && t_arr >= t_ref_end[post_k]) {
                        tq.push(SpikeEvent{t_arr, seq_base + k, post_k, eptr[k].eff_w});
                    }
                }
            } else {
                int32_t r_start = out_grp_ptr[j];
                int32_t r_end = out_grp_ptr[j + 1];
                for (int32_t r = r_start; r < r_end; ++r) {
                    int32_t g_s = out_grp_id[r];
                    const bool valid_g = (g_s >= 0 && g_s < n_groups);
                    float tx_g = valid_g ? group_tx_gain[g_s] : 1.0f;
                    uint8_t plastic_here = valid_g ? g_plastic_ptr[g_s] : 0;
                    if (tx_g == 0.0f && !plastic_here) continue;
                    int32_t idx_end = out_grp_end[r];
                    for (int32_t idx = out_grp_start[r]; idx < idx_end; ++idx) {
                        int32_t s = out_syn_idx[idx];
                        if (!plastic_here && std::fabs(syn_weight[s] * tx_g) <= 0.003f) continue;
                        int32_t post_k = syn_post[s];
                        if (is_lesioned[post_k]) continue;
                        double t_arr = spike_t + static_cast<double>(syn_delay[s]);
                        if (t_arr <= t_max && (plastic_here || t_arr >= t_ref_end[post_k])) {
                            SpikeEvent event{t_arr, seq_base + idx, post_k, {}};
                            event.syn_idx = s;
                            tq.push(event);
                        }
                    }
                }
            }
        }
    }

    *out_n_spikes = n_emitted;
    *out_syn_ops = syn_ops;
    *out_simultaneous_count = simultaneous_count;
    return 0;
}

/**
 * Apply Turrigiano homeostatic synaptic scaling per (post_neuron, plastic_group)
 * and intrinsic firing-rate threshold adaptation.
 */
void apply_homeostasis(
    int32_t n_neurons,
    int32_t n_groups,
    const uint8_t* __restrict__ is_inhibitory,
    const uint8_t* __restrict__ is_lesioned,
    const int32_t* __restrict__ spike_count,
    const int32_t* __restrict__ syn_post,
    const int32_t* __restrict__ group_start_syn,
    const int32_t* __restrict__ group_count,
    const float* __restrict__ syn_w_min,
    const float* __restrict__ syn_w_max,
    float* __restrict__ syn_weight,
    const float* __restrict__ group_target_sum,   // >0 exact scaling target; <0 upper-bound cap (-val); 0 skip
    const uint8_t* __restrict__ group_active,     // [n_groups] 1 if group is undergoing plasticity
    const float* __restrict__ neuron_target_rate, // [n_neurons] <= 0 means skip intrinsic plasticity
    float theta_adapt_lr,
    float theta_min,
    float theta_max,
    float* __restrict__ theta_base
) {
    // 1. Intrinsic excitability homeostasis (target firing rate regulation)
    if (theta_adapt_lr > 0.0f) {
        for (int32_t j = 0; j < n_neurons; ++j) {
            if (is_inhibitory[j] || is_lesioned[j]) continue;
            if (neuron_target_rate[j] > 0.0f) {
                float err = static_cast<float>(spike_count[j]) - neuron_target_rate[j];
                theta_base[j] = clampf(std::fma(theta_adapt_lr, err, theta_base[j]), theta_min, theta_max);
            }
        }
    }

    // 2. Synaptic scaling (exact normalization for >0, upper-bound cap only for <0)
    // Active-group fast-skip: only iterate over synapses in active groups with non-zero target
    thread_local std::vector<float> post_sums;
    if (static_cast<int32_t>(post_sums.size()) < n_neurons) {
        post_sums.resize(n_neurons);
    }

    for (int32_t g = 0; g < n_groups; ++g) {
        if (!group_active[g]) continue;
        float target = group_target_sum[g];
        if (target == 0.0f) continue;

        int32_t s0 = group_start_syn[g];
        int32_t s1 = s0 + group_count[g];
        if (s0 >= s1) continue;

        int32_t j_min = n_neurons;
        int32_t j_max = -1;
        for (int32_t s = s0; s < s1; ++s) {
            int32_t j = syn_post[s];
            if (j < j_min) j_min = j;
            if (j > j_max) j_max = j;
        }
        if (j_min > j_max) continue;

        std::fill(post_sums.begin() + j_min, post_sums.begin() + j_max + 1, 0.0f);
        for (int32_t s = s0; s < s1; ++s) {
            int32_t j = syn_post[s];
            post_sums[j] += syn_weight[s];
        }

        // Test eligibility per post. Contributions to each sum remain in
        // synapse order, including when many edges share a post. A negative
        // sentinel leaves a weight alone. Zero is a valid scale.
        constexpr float unchanged = -1.0f;
        const bool normalize = target > 0.0f;
        const float cutoff = normalize ? 1e-6f : -target;
        const float amount = normalize ? target : -target;
        const auto factor_for = [&](int32_t j) {
            if (is_inhibitory[j] || is_lesioned[j]) return unchanged;
            float sum = post_sums[j];
            if (!(sum > cutoff)) return unchanged;
            float scale = amount / sum;
            return normalize ? 1.0f + 0.5f * (scale - 1.0f) : scale;
        };
        // Sparse tracts can span a large range of post IDs. Cache factors
        // only when that span is shorter than a second pass over the edges.
        const bool cache = (s1 - s0 > j_max - j_min + 1);
        int32_t s = s0;
        if (cache) {
            for (int32_t j = j_min; j <= j_max; ++j) {
                post_sums[j] = factor_for(j);
            }
#if defined(__AVX2__)
            for (; s1 - s >= 8; s += 8) {
                const auto* ids = reinterpret_cast<const __m256i*>(syn_post + s);
                __m256 scales = _mm256_i32gather_ps(post_sums.data(), _mm256_loadu_si256(ids), 4);
                __m256 active = _mm256_cmp_ps(scales, _mm256_set1_ps(unchanged), _CMP_NEQ_UQ);
                __m256 w = _mm256_loadu_ps(syn_weight + s);
                __m256 result = scale_weights(w, scales, active, syn_w_min + s, syn_w_max + s);
                _mm256_storeu_ps(syn_weight + s, result);
            }
#endif
        }
        for (; s < s1; ++s) {
            int32_t j = syn_post[s];
            float factor = cache ? post_sums[j] : factor_for(j);
            if (factor != unchanged) {
                syn_weight[s] = clampf(syn_weight[s] * factor, syn_w_min[s], syn_w_max[s]);
            }
        }
    }
}

/**
 * Sleep Consolidation: Tononi & Cirelli Synaptic Homeostasis (SHY) downscaling + pruning
 * weak noise synapses while preserving strong consolidated memories.
 */
void apply_sleep_downscaling(
    int32_t n_groups,
    const int32_t* __restrict__ group_start_syn,
    const int32_t* __restrict__ group_count,
    const uint8_t* __restrict__ group_consolidate,
    const float* __restrict__ syn_w_min,
    const float* __restrict__ syn_w_max,
    float* __restrict__ syn_weight,
    float downscale_factor,
    float prune_threshold
) {
    const float prune_scale = downscale_factor * 0.65f;
    for (int32_t g = 0; g < n_groups; ++g) {
        if (!group_consolidate[g]) continue;
        int32_t s0 = group_start_syn[g];
        int32_t s1 = s0 + group_count[g];
        int32_t s = s0;
#if defined(__AVX2__)
        for (; s1 - s >= 8; s += 8) {
            __m256 w = _mm256_loadu_ps(syn_weight + s);
            __m256 active = _mm256_cmp_ps(w, _mm256_setzero_ps(), _CMP_NLE_UQ);
            __m256 prune = _mm256_cmp_ps(w, _mm256_set1_ps(prune_threshold), _CMP_LT_OQ);
            __m256 scales = _mm256_blendv_ps(_mm256_set1_ps(downscale_factor), _mm256_set1_ps(prune_scale), prune);
            __m256 result = scale_weights(w, scales, active, syn_w_min + s, syn_w_max + s);
            _mm256_storeu_ps(syn_weight + s, result);
        }
#endif
        for (; s < s1; ++s) {
            float w = syn_weight[s];
            if (w <= 0.0f) continue;
            w *= (w < prune_threshold) ? prune_scale : downscale_factor;
            syn_weight[s] = clampf(w, syn_w_min[s], syn_w_max[s]);
        }
    }
}

/**
 * Post-gamma-cycle local Calcium Covariance LTD (Shouval, Bear & Cooper, PNAS 2002;
 * Stanton & Sejnowski, Nature 1989):
 * Strictly local to each synapse (pre_i -> post_j): if pre_i fired during the perceptual
 * cycle while post_j remained completely silent (and post_j is NOT lesioned/gated),
 * apply associative depression to eliminate cross-talk false positives without disturbing
 * co-active synapses or causing premature refractory depression.
 */
void apply_calcium_covariance_ltd(
    int32_t n_groups,
    const int32_t* __restrict__ group_start_syn,
    const int32_t* __restrict__ group_count,
    const int32_t* __restrict__ syn_pre,
    const int32_t* __restrict__ syn_post,
    const float* __restrict__ syn_w_min,
    const float* __restrict__ syn_w_max,
    float* __restrict__ syn_weight,
    const int32_t* __restrict__ spike_count,
    const uint8_t* __restrict__ is_lesioned,
    const uint8_t* __restrict__ is_inhibitory,
    const float* __restrict__ group_cov_ltd
) {
    for (int32_t g = 0; g < n_groups; ++g) {
        float ltd = group_cov_ltd[g];
        if (ltd <= 0.0f) continue;
        int32_t s0 = group_start_syn[g];
        int32_t s1 = s0 + group_count[g];
        for (int32_t s = s0; s < s1; ++s) {
            int32_t pre_i = syn_pre[s];
            int32_t post_j = syn_post[s];
            if (is_inhibitory[pre_i] || is_inhibitory[post_j] || is_lesioned[post_j]) continue;

            if (spike_count[pre_i] > 0 && spike_count[post_j] == 0) {
                float w = syn_weight[s];
                if (w > syn_w_min[s]) {
                    float new_w = std::fma(-ltd, w - syn_w_min[s], w);
                    syn_weight[s] = clampf(new_w, syn_w_min[s], syn_w_max[s]);
                }
            }
        }
    }
}

}  // extern "C"
