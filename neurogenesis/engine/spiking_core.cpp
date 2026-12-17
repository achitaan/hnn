/*
 * NeuroGenesis Event-Driven Continuous-Time Spiking Neural Kernel (C++17)
 *
 * Implements strictly sequential, asynchronous, one-event-at-a-time spiking dynamics:
 *   - Continuous-time min-heap priority queue of individual spike arrival events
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
#include <queue>
#include <vector>

namespace {

struct SpikeEvent {
    double time;         // Exact continuous time in ms
    int32_t target;      // Target neuron index
    int32_t syn_idx;     // Synapse index (-1 for external sensory spike)
    int32_t source;      // Source pre-synaptic neuron (-1 for external sensory spike)
    float ext_current;   // Current amplitude for external spikes
    uint64_t seq_id;     // Strict deterministic tie-breaker

    // Min-heap comparator (earliest continuous timestamp popped first)
    bool operator>(const SpikeEvent& other) const {
        if (time != other.time) {
            return time > other.time;
        }
        return seq_id > other.seq_id;
    }
};

inline float clampf(float val, float lo, float hi) {
    if (val < lo) return lo;
    if (val > hi) return hi;
    return val;
}

}  // namespace

extern "C" {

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
    const uint8_t* is_inhibitory,
    const uint8_t* is_lesioned,
    const float* tau_m,
    const float* tau_theta,
    const float* tau_ref,
    const float* v_rest,
    const float* v_reset,
    const float* theta_base,
    const float* theta_adapt_inc,
    const float* tau_trace_pre,
    const float* tau_trace_post,
    // Neuron dynamic state [n_neurons] (in/out)
    float* v,
    float* theta,
    double* t_last,
    double* t_ref_end,
    float* x_trace,
    float* y_trace,
    double* t_last_spike,
    int32_t* spike_count,
    double* first_spike_time,
    // Synapse arrays [n_synapses]
    const int32_t* syn_pre,
    const int32_t* syn_post,
    float* syn_weight,           // in/out (modified by STDP if learning enabled)
    const float* syn_delay,
    const int32_t* syn_group,
    const float* syn_w_min,
    const float* syn_w_max,
    // Outgoing CSR [n_neurons + 1], [n_synapses]
    const int32_t* out_row_ptr,
    const int32_t* out_syn_idx,
    // Incoming CSR [n_neurons + 1], [n_synapses]
    const int32_t* in_row_ptr,
    const int32_t* in_syn_idx,
    // External sensory spike train [n_ext]
    int32_t n_ext,
    const double* ext_times,
    const int32_t* ext_neurons,
    const float* ext_currents,
    // Learning & simulation parameters
    double t_max,
    int32_t max_spikes,
    int32_t reset_state,
    int32_t enable_learning,
    const float* group_lr,        // [n_groups]
    const float* group_mod,       // [n_groups] neuromodulator gain
    const float* group_tx_gain,   // [n_groups] cholinergic presynaptic transmission gain (Hasselmo 1999)
    const uint8_t* group_sym,     // [n_groups] 0=causal STDP, 1=symmetric coincidence STDP
    float a_plus,
    float a_minus,
    float ltd_inactive,
    double min_spike_dt_epsilon,  // Biophysical micro-separation (e.g. 1e-4 ms) preventing exact ties
    // Outputs
    double* out_spike_times,      // [max_spikes]
    int32_t* out_spike_neurons,   // [max_spikes]
    int32_t* out_spike_sources,   // [max_spikes]
    float* out_spike_v,           // [max_spikes]
    float* out_spike_theta,       // [max_spikes]
    int32_t* out_n_spikes,
    int64_t* out_syn_ops,
    int32_t* out_simultaneous_count
) {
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

    std::priority_queue<SpikeEvent, std::vector<SpikeEvent>, std::greater<SpikeEvent>> pq;
    uint64_t seq_counter = 0;

    for (int32_t e = 0; e < n_ext; ++e) {
        int32_t target = ext_neurons[e];
        if (target < 0 || target >= n_neurons) continue;
        if (is_lesioned[target]) continue;
        double t_ev = ext_times[e];
        if (t_ev < 0.0 || t_ev > t_max) continue;
        pq.push(SpikeEvent{t_ev, target, -1, -1, ext_currents[e], ++seq_counter});
    }

    int32_t n_emitted = 0;
    int64_t syn_ops = 0;
    int32_t simultaneous_count = 0;
    double last_global_spike_time = -1e9;

    while (!pq.empty()) {
        SpikeEvent ev = pq.top();
        pq.pop();

        double t = ev.time;
        if (t > t_max) break;
        if (n_emitted >= max_spikes) break;

        int32_t j = ev.target;
        if (is_lesioned[j]) continue;

        // 1. Exact analytical exponential decay of neuron j from t_last[j] to t
        double dt = t - t_last[j];
        if (dt > 0.0) {
            float decay_m = std::exp(static_cast<float>(-dt / tau_m[j]));
            float decay_th = std::exp(static_cast<float>(-dt / tau_theta[j]));
            v[j] = v_rest[j] + (v[j] - v_rest[j]) * decay_m;
            theta[j] = theta_base[j] + (theta[j] - theta_base[j]) * decay_th;
            t_last[j] = t;
        }

        // 2. Deliver the single incoming event impulse
        if (ev.syn_idx >= 0) {
            syn_ops += 1;
            int32_t s = ev.syn_idx;
            int32_t g_s = syn_group[s];
            float tx_gain = (g_s >= 0 && g_s < n_groups) ? group_tx_gain[g_s] : 1.0f;
            float w = syn_weight[s];
            float eff_w = w * tx_gain;
            // During the absolute refractory period, high-conductance K+ rectifier channels
            // clamp membrane voltage at V_reset (preventing sub-E_K double-hyperpolarization).
            if (t >= t_ref_end[j]) {
                v[j] += eff_w;
                if (v[j] < -8.0f) v[j] = -8.0f;
            }

            // Pre-synaptic arrival plasticity (anti-causal LTD or Mishra-2016 symmetric coincidence LTP)
            if (enable_learning && !is_inhibitory[j]) {
                int32_t g = syn_group[s];
                if (g >= 0 && g < n_groups) {
                    float lr = group_lr[g] * group_mod[g];
                    if (lr > 0.0f && t_last_spike[j] > -1e8) {
                        double dt_post = t - t_last_spike[j];
                        if (dt_post > 0.05 && dt_post < 4.5 * tau_trace_post[j]) {
                            float y_now = y_trace[j] * std::exp(static_cast<float>(-dt_post / tau_trace_post[j]));
                            if (y_now > 0.03f) {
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
            if (t >= t_ref_end[j]) {
                v[j] += ev.ext_current;
            }
        }

        // 3. Check firing threshold strictly for THIS single neuron j
        if (v[j] >= theta[j] && t >= t_ref_end[j]) {
            // Ensure biophysical strict monotonicity in spike timestamp log
            double spike_t = t;
            if (spike_t <= last_global_spike_time) {
                if (min_spike_dt_epsilon > 0.0) {
                    spike_t = last_global_spike_time + min_spike_dt_epsilon;
                } else {
                    simultaneous_count += 1;
                }
            }
            if (spike_t <= last_global_spike_time) {
                simultaneous_count += 1;
            }
            last_global_spike_time = spike_t;

            float v_before_reset = v[j];
            float th_at_spike = theta[j];

            // Record spike event
            out_spike_times[n_emitted] = spike_t;
            out_spike_neurons[n_emitted] = j;
            out_spike_sources[n_emitted] = ev.source;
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
                    x_trace[j] *= std::exp(static_cast<float>(-dt_sp / tau_trace_pre[j]));
                    y_trace[j] *= std::exp(static_cast<float>(-dt_sp / tau_trace_post[j]));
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

            // 4. Post-synaptic spike causal STDP + heterosynaptic competition
            if (enable_learning && !is_inhibitory[j]) {
                int32_t start_in = in_row_ptr[j];
                int32_t end_in = in_row_ptr[j + 1];
                for (int32_t idx = start_in; idx < end_in; ++idx) {
                    int32_t s = in_syn_idx[idx];
                    int32_t g = syn_group[s];
                    if (g < 0 || g >= n_groups) continue;
                    float lr = group_lr[g] * group_mod[g];
                    if (lr <= 0.0f) continue;

                    int32_t pre_i = syn_pre[s];
                    float w = syn_weight[s];
                    float dw = 0.0f;

                    bool causal_hit = false;
                    if (t_last_spike[pre_i] > -1e8) {
                        double t_arr = t_last_spike[pre_i] + static_cast<double>(syn_delay[s]);
                        double dt_causal = spike_t - t_arr;
                        if (dt_causal >= -0.25 && dt_causal < 4.5 * tau_trace_pre[pre_i]) {
                            float x_now = x_trace[pre_i] *
                                std::exp(static_cast<float>(-std::max(0.0, dt_causal) / tau_trace_pre[pre_i]));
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

            // 5. Schedule outgoing axonal spikes strictly into the future (spike_t + delay[s])
            int32_t start_out = out_row_ptr[j];
            int32_t end_out = out_row_ptr[j + 1];
            for (int32_t idx = start_out; idx < end_out; ++idx) {
                int32_t s = out_syn_idx[idx];
                int32_t g_s = syn_group[s];
                float tx_g = (g_s >= 0 && g_s < n_groups) ? group_tx_gain[g_s] : 1.0f;
                bool plastic_here = enable_learning && g_s >= 0 && g_s < n_groups && (group_lr[g_s] * group_mod[g_s] > 0.0f);
                if (tx_g == 0.0f && !plastic_here) continue;
                if (!plastic_here && std::fabs(syn_weight[s] * tx_g) <= 1e-4f) continue;
                int32_t post_k = syn_post[s];
                if (is_lesioned[post_k]) continue;
                double t_arr = spike_t + static_cast<double>(syn_delay[s]);
                if (t_arr <= t_max) {
                    pq.push(SpikeEvent{t_arr, post_k, s, j, 0.0f, ++seq_counter});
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
    const uint8_t* is_inhibitory,
    const uint8_t* is_lesioned,
    const int32_t* spike_count,
    const int32_t* in_row_ptr,
    const int32_t* in_syn_idx,
    const int32_t* syn_group,
    const float* syn_w_min,
    const float* syn_w_max,
    float* syn_weight,
    const float* group_target_sum,   // >0 exact scaling target; <0 upper-bound cap (-val); 0 skip
    const uint8_t* group_active,     // [n_groups] 1 if group is undergoing plasticity
    const float* neuron_target_rate, // [n_neurons] <= 0 means skip intrinsic plasticity
    float theta_adapt_lr,
    float theta_min,
    float theta_max,
    float* theta_base
) {
    std::vector<float> group_sums(n_groups, 0.0f);

    for (int32_t j = 0; j < n_neurons; ++j) {
        if (is_inhibitory[j] || is_lesioned[j]) continue;

        // 1. Intrinsic excitability homeostasis (target firing rate regulation)
        if (neuron_target_rate[j] > 0.0f && theta_adapt_lr > 0.0f) {
            float err = static_cast<float>(spike_count[j]) - neuron_target_rate[j];
            theta_base[j] = clampf(theta_base[j] + theta_adapt_lr * err, theta_min, theta_max);
        }

        // 2. Synaptic scaling (exact normalization for >0, upper-bound cap only for <0)
        int32_t start_in = in_row_ptr[j];
        int32_t end_in = in_row_ptr[j + 1];
        if (start_in >= end_in) continue;

        std::fill(group_sums.begin(), group_sums.end(), 0.0f);

        for (int32_t idx = start_in; idx < end_in; ++idx) {
            int32_t s = in_syn_idx[idx];
            int32_t g = syn_group[s];
            if (g >= 0 && g < n_groups && group_active[g] && group_target_sum[g] != 0.0f) {
                group_sums[g] += syn_weight[s];
            }
        }

        for (int32_t idx = start_in; idx < end_in; ++idx) {
            int32_t s = in_syn_idx[idx];
            int32_t g = syn_group[s];
            if (g < 0 || g >= n_groups || !group_active[g] || group_target_sum[g] == 0.0f) continue;

            float target = group_target_sum[g];
            if (target > 0.0f) {
                if (group_sums[g] > 1e-6f) {
                    float scale = target / group_sums[g];
                    float blended = 1.0f + 0.5f * (scale - 1.0f);
                    syn_weight[s] = clampf(syn_weight[s] * blended, syn_w_min[s], syn_w_max[s]);
                }
            } else {
                float cap = -target;
                if (group_sums[g] > cap) {
                    float scale = cap / group_sums[g];
                    syn_weight[s] = clampf(syn_weight[s] * scale, syn_w_min[s], syn_w_max[s]);
                }
            }
        }
    }
}

/**
 * Sleep Consolidation: Tononi & Cirelli Synaptic Homeostasis (SHY) downscaling + pruning
 * weak noise synapses while preserving strong consolidated memories.
 */
void apply_sleep_downscaling(
    int32_t n_synapses,
    const int32_t* syn_group,
    const uint8_t* group_consolidate,
    const float* syn_w_min,
    const float* syn_w_max,
    float* syn_weight,
    float downscale_factor,
    float prune_threshold
) {
    for (int32_t s = 0; s < n_synapses; ++s) {
        int32_t g = syn_group[s];
        if (g < 0 || !group_consolidate[g]) continue;
        float w = syn_weight[s];
        if (w <= 0.0f) continue;
        if (w < prune_threshold) {
            // Prune weak noisy cross-talk synapses
            w *= downscale_factor * 0.65f;
        } else {
            // Mild uniform renormalization
            w *= downscale_factor;
        }
        syn_weight[s] = clampf(w, syn_w_min[s], syn_w_max[s]);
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
    int32_t n_synapses,
    const int32_t* syn_pre,
    const int32_t* syn_post,
    const int32_t* syn_group,
    const float* syn_w_min,
    const float* syn_w_max,
    float* syn_weight,
    const int32_t* spike_count,
    const uint8_t* is_lesioned,
    const uint8_t* is_inhibitory,
    const float* group_cov_ltd
) {
    for (int32_t s = 0; s < n_synapses; ++s) {
        int32_t g = syn_group[s];
        if (g < 0) continue;
        float ltd = group_cov_ltd[g];
        if (ltd <= 0.0f) continue;

        int32_t pre_i = syn_pre[s];
        int32_t post_j = syn_post[s];
        if (is_inhibitory[pre_i] || is_inhibitory[post_j] || is_lesioned[post_j]) continue;

        if (spike_count[pre_i] > 0 && spike_count[post_j] == 0) {
            float w = syn_weight[s];
            if (w > syn_w_min[s]) {
                float new_w = w - ltd * (w - syn_w_min[s]);
                syn_weight[s] = clampf(new_w, syn_w_min[s], syn_w_max[s]);
            }
        }
    }
}

}  // extern "C"
