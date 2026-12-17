"""
Event-Driven Continuous-Time Spiking Neural Network Engine.

Wraps the compiled C++17 continuous-time min-heap spiking kernel (libspiking_core.so)
and provides an exact, algorithmically equivalent pure-Python reference engine for
verification and portability.

Every spike event is processed strictly one neuron at a time in exact continuous
chronological order (milliseconds) — zero synchronous layer-wide matrix multiplications.
"""

from __future__ import annotations

import copy
import ctypes
import heapq
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


_ENGINE_DIR = Path(__file__).resolve().parent
_CPP_SRC = _ENGINE_DIR / "spiking_core.cpp"
_SO_PATH = _ENGINE_DIR / "libspiking_core.so"
_LIB_CACHE: Optional[ctypes.CDLL] = None


def _load_cpp_kernel() -> Optional[ctypes.CDLL]:
    """Compile (if needed) and load the C++17 continuous-time spiking kernel."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    if not _SO_PATH.exists() or (_CPP_SRC.exists() and _CPP_SRC.stat().st_mtime > _SO_PATH.stat().st_mtime):
        if _CPP_SRC.exists():
            cmd = [
                "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                str(_CPP_SRC), "-o", str(_SO_PATH),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                return None

    if not _SO_PATH.exists():
        return None

    lib = ctypes.CDLL(str(_SO_PATH))

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.run_event_driven_sim.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_u8_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        c_f32_p, c_f32_p, c_f64_p, c_f64_p, c_f32_p, c_f32_p, c_f64_p, c_i32_p, c_f64_p,
        c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_i32_p, c_f32_p, c_f32_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int32, c_f64_p, c_i32_p, c_f32_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_f32_p, c_f32_p, c_u8_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_double,
        c_f64_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p,
        c_i32_p, c_i64_p, c_i32_p,
    ]
    lib.run_event_driven_sim.restype = ctypes.c_int

    lib.apply_homeostasis.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_u8_p, c_i32_p,
        c_i32_p, c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_f32_p,
        c_f32_p, c_u8_p, c_f32_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, c_f32_p,
    ]
    lib.apply_homeostasis.restype = None

    lib.apply_sleep_downscaling.argtypes = [
        ctypes.c_int32, c_i32_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.apply_sleep_downscaling.restype = None

    lib.apply_calcium_covariance_ltd.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_i32_p,
        c_f32_p, c_f32_p, c_f32_p,
        c_i32_p, c_u8_p, c_u8_p, c_f32_p,
    ]
    lib.apply_calcium_covariance_ltd.restype = None

    _LIB_CACHE = lib
    return lib


@dataclass
class NeuronPopulation:
    """Metadata for a named anatomical neuron population."""
    name: str
    region: str
    start_idx: int
    size: int
    is_inhibitory: bool = False
    is_input: bool = False
    target_rate: float = 0.0

    @property
    def end_idx(self) -> int:
        return self.start_idx + self.size

    @property
    def slice(self) -> slice:
        return slice(self.start_idx, self.end_idx)


@dataclass
class SynapseGroup:
    """Metadata for a named anatomical synaptic tract (plastic or fixed)."""
    name: str
    group_id: int
    pre_pop: str
    post_pop: str
    start_syn: int
    count: int
    symmetric_stdp: bool = False
    target_weight_sum: float = 0.0
    w_min: float = 0.0
    w_max: float = 1.0
    is_inhibitory: bool = False

    @property
    def slice(self) -> slice:
        return slice(self.start_syn, self.start_syn + self.count)


@dataclass
class SimulationResult:
    """Complete chronological spike-by-spike trace and summary statistics."""
    spike_times: np.ndarray        # float64 [K], strictly monotonic timestamps (ms)
    spike_neurons: np.ndarray      # int32 [K]
    spike_sources: np.ndarray      # int32 [K], causal pre-synaptic neuron (-1 for external)
    spike_v: np.ndarray            # float32 [K], membrane voltage at spike instant
    spike_theta: np.ndarray        # float32 [K], adaptive threshold at spike instant
    spike_counts: np.ndarray       # int32 [N]
    first_spike_times: np.ndarray  # float64 [N], -1.0 if neuron never fired
    synaptic_ops: int
    simultaneous_count: int
    n_neurons: int
    t_max: float

    @property
    def total_spikes(self) -> int:
        return int(len(self.spike_times))

    @property
    def active_neuron_count(self) -> int:
        return int(np.count_nonzero(self.spike_counts))

    @property
    def active_neuron_fraction(self) -> float:
        return float(self.active_neuron_count) / max(1, self.n_neurons)

    def is_strictly_sequential(self) -> bool:
        """Verify mathematically that no two spikes occurred at the same timestamp."""
        if len(self.spike_times) <= 1:
            return True
        return bool(np.all(np.diff(self.spike_times) > 0.0)) and self.simultaneous_count == 0


class EventDrivenSpikingNetwork:
    """
    Continuous-time, strictly one-spike-at-a-time spiking neural network engine.

    Supports:
      - Arbitrary multi-region cortical topologies with Dale's Law E/I populations
      - Individualized continuous axonal conduction delays per synapse
      - Per-pathway developmental critical period plasticity gates & neuromodulation
      - Both causal asymmetric STDP and hippocampal symmetric coincidence STDP
      - Turrigiano homeostatic synaptic scaling, intrinsic excitability adaptation,
        and Tononi-Cirelli sleep synaptic downscaling (SHY)
      - Fast C++17 kernel + bit-comparable pure-Python reference backend
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.populations: Dict[str, NeuronPopulation] = {}
        self.pop_order: List[str] = []
        self.groups: Dict[str, SynapseGroup] = {}
        self.group_order: List[str] = []

        # Builder lists (compiled into contiguous numpy arrays in compile())
        self._n_neurons: int = 0
        self._is_inhibitory: List[np.ndarray] = []
        self._tau_m: List[np.ndarray] = []
        self._tau_theta: List[np.ndarray] = []
        self._tau_ref: List[np.ndarray] = []
        self._v_rest: List[np.ndarray] = []
        self._v_reset: List[np.ndarray] = []
        self._theta_base: List[np.ndarray] = []
        self._theta_adapt_inc: List[np.ndarray] = []
        self._tau_trace_pre: List[np.ndarray] = []
        self._tau_trace_post: List[np.ndarray] = []
        self._target_rate: List[np.ndarray] = []

        self._syn_pre_parts: List[np.ndarray] = []
        self._syn_post_parts: List[np.ndarray] = []
        self._syn_weight_parts: List[np.ndarray] = []
        self._syn_delay_parts: List[np.ndarray] = []
        self._syn_group_parts: List[np.ndarray] = []
        self._syn_w_min_parts: List[np.ndarray] = []
        self._syn_w_max_parts: List[np.ndarray] = []

        self.compiled: bool = False
        self._lib = _load_cpp_kernel()

        # Compiled arrays (populated by compile())
        self.n_neurons: int = 0
        self.n_synapses: int = 0
        self.n_groups: int = 0

        self.is_inhibitory: np.ndarray = np.empty(0, dtype=np.uint8)
        self.is_lesioned: np.ndarray = np.empty(0, dtype=np.uint8)
        self.tau_m: np.ndarray = np.empty(0, dtype=np.float32)
        self.tau_theta: np.ndarray = np.empty(0, dtype=np.float32)
        self.tau_ref: np.ndarray = np.empty(0, dtype=np.float32)
        self.v_rest: np.ndarray = np.empty(0, dtype=np.float32)
        self.v_reset: np.ndarray = np.empty(0, dtype=np.float32)
        self.theta_base: np.ndarray = np.empty(0, dtype=np.float32)
        self.theta_adapt_inc: np.ndarray = np.empty(0, dtype=np.float32)
        self.tau_trace_pre: np.ndarray = np.empty(0, dtype=np.float32)
        self.tau_trace_post: np.ndarray = np.empty(0, dtype=np.float32)
        self.neuron_target_rate: np.ndarray = np.empty(0, dtype=np.float32)

        # Dynamic state arrays
        self.v: np.ndarray = np.empty(0, dtype=np.float32)
        self.theta: np.ndarray = np.empty(0, dtype=np.float32)
        self.t_last: np.ndarray = np.empty(0, dtype=np.float64)
        self.t_ref_end: np.ndarray = np.empty(0, dtype=np.float64)
        self.x_trace: np.ndarray = np.empty(0, dtype=np.float32)
        self.y_trace: np.ndarray = np.empty(0, dtype=np.float32)
        self.t_last_spike: np.ndarray = np.empty(0, dtype=np.float64)
        self.spike_count: np.ndarray = np.empty(0, dtype=np.int32)
        self.first_spike_time: np.ndarray = np.empty(0, dtype=np.float64)

        # Synapse arrays & CSR
        self.syn_pre: np.ndarray = np.empty(0, dtype=np.int32)
        self.syn_post: np.ndarray = np.empty(0, dtype=np.int32)
        self.syn_weight: np.ndarray = np.empty(0, dtype=np.float32)
        self.syn_delay: np.ndarray = np.empty(0, dtype=np.float32)
        self.syn_group: np.ndarray = np.empty(0, dtype=np.int32)
        self.syn_w_min: np.ndarray = np.empty(0, dtype=np.float32)
        self.syn_w_max: np.ndarray = np.empty(0, dtype=np.float32)
        self.out_row_ptr: np.ndarray = np.empty(0, dtype=np.int32)
        self.out_syn_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.in_row_ptr: np.ndarray = np.empty(0, dtype=np.int32)
        self.in_syn_idx: np.ndarray = np.empty(0, dtype=np.int32)

        # Per-group default tables
        self.group_sym: np.ndarray = np.empty(0, dtype=np.uint8)
        self.group_target_sum: np.ndarray = np.empty(0, dtype=np.float32)

    def __deepcopy__(self, memo: Dict[int, object]) -> "EventDrivenSpikingNetwork":
        cls = self.__class__
        dup = cls.__new__(cls)
        memo[id(self)] = dup
        for k, v in self.__dict__.items():
            if k == "_lib":
                setattr(dup, k, v)
            else:
                setattr(dup, k, copy.deepcopy(v, memo))
        return dup

    def add_population(
        self,
        name: str,
        region: str,
        size: int,
        *,
        is_inhibitory: bool = False,
        is_input: bool = False,
        tau_m: float = 18.0,
        tau_theta: float = 65.0,
        tau_ref: float = 3.0,
        v_rest: float = 0.0,
        v_reset: float = -0.35,
        theta_base: float = 1.0,
        theta_adapt_inc: float = 0.45,
        tau_trace_pre: float = 18.0,
        tau_trace_post: float = 22.0,
        target_rate: float = 0.0,
        heterogeneity: float = 0.04,
    ) -> NeuronPopulation:
        """Add an anatomical population of biological ALIF neurons."""
        assert not self.compiled, "Cannot add populations after compile()"
        assert name not in self.populations, f"Population {name} already exists"

        start_idx = self._n_neurons
        pop = NeuronPopulation(
            name=name,
            region=region,
            start_idx=start_idx,
            size=size,
            is_inhibitory=is_inhibitory,
            is_input=is_input,
            target_rate=target_rate,
        )
        self.populations[name] = pop
        self.pop_order.append(name)
        self._n_neurons += size

        # Slight biological heterogeneity across neurons (breaks symmetry organically!)
        if heterogeneity > 0.0 and not is_input:
            jitter_tau = self.rng.uniform(1.0 - heterogeneity, 1.0 + heterogeneity, size).astype(np.float32)
            jitter_th = self.rng.uniform(1.0 - 0.5 * heterogeneity, 1.0 + 0.5 * heterogeneity, size).astype(np.float32)
        else:
            jitter_tau = np.ones(size, dtype=np.float32)
            jitter_th = np.ones(size, dtype=np.float32)

        self._is_inhibitory.append(np.full(size, 1 if is_inhibitory else 0, dtype=np.uint8))
        self._tau_m.append((tau_m * jitter_tau).astype(np.float32))
        self._tau_theta.append(np.full(size, tau_theta, dtype=np.float32))
        self._tau_ref.append(np.full(size, tau_ref, dtype=np.float32))
        self._v_rest.append(np.full(size, v_rest, dtype=np.float32))
        self._v_reset.append(np.full(size, v_reset, dtype=np.float32))
        self._theta_base.append((theta_base * jitter_th).astype(np.float32))
        self._theta_adapt_inc.append(np.full(size, theta_adapt_inc, dtype=np.float32))
        self._tau_trace_pre.append(np.full(size, tau_trace_pre, dtype=np.float32))
        self._tau_trace_post.append(np.full(size, tau_trace_post, dtype=np.float32))
        self._target_rate.append(np.full(size, target_rate, dtype=np.float32))
        return pop

    def add_projection(
        self,
        name: str,
        pre_pop: str,
        post_pop: str,
        *,
        connectivity: float = 1.0,
        one_to_one: bool = False,
        allow_self: bool = False,
        w_init_range: Tuple[float, float] = (0.05, 0.20),
        w_min: float = 0.0,
        w_max: float = 1.0,
        delay_range: Tuple[float, float] = (1.0, 2.5),
        symmetric_stdp: bool = False,
        target_weight_sum: float = 0.0,
        weights_matrix: Optional[np.ndarray] = None,
    ) -> SynapseGroup:
        """Connect two populations with individualized axonal conduction delays."""
        assert not self.compiled, "Cannot add projections after compile()"
        assert name not in self.groups, f"Projection {name} already exists"

        p_pre = self.populations[pre_pop]
        p_post = self.populations[post_pop]

        # Enforce Dale's Law at construction time
        if p_pre.is_inhibitory:
            if weights_matrix is not None:
                assert float(np.max(weights_matrix)) <= 0.0 and w_max <= 0.0, (
                    f"Dale's Law violation in {name}: inhibitory weights must be <= 0"
                )
            else:
                assert w_max <= 0.0 and w_init_range[1] <= 0.0, (
                    f"Dale's Law violation in {name}: inhibitory pre-population must have weights <= 0"
                )
        else:
            if weights_matrix is not None:
                assert float(np.min(weights_matrix)) >= 0.0 and w_min >= 0.0, (
                    f"Dale's Law violation in {name}: excitatory weights must be >= 0"
                )
            else:
                assert w_min >= 0.0 and w_init_range[0] >= 0.0, (
                    f"Dale's Law violation in {name}: excitatory pre-population must have weights >= 0"
                )

        pre_list: List[int] = []
        post_list: List[int] = []
        w_list: List[float] = []

        if one_to_one:
            assert p_pre.size == p_post.size, f"one_to_one requires equal sizes ({p_pre.size} vs {p_post.size})"
            pre_idx = np.arange(p_pre.start_idx, p_pre.end_idx, dtype=np.int32)
            post_idx = np.arange(p_post.start_idx, p_post.end_idx, dtype=np.int32)
            if weights_matrix is not None:
                weights = np.asarray(weights_matrix, dtype=np.float32).reshape(-1)
            else:
                weights = self.rng.uniform(w_init_range[0], w_init_range[1], size=p_pre.size).astype(np.float32)
        elif weights_matrix is not None:
            mat = np.asarray(weights_matrix, dtype=np.float32)
            assert mat.shape == (p_pre.size, p_post.size)
            nz_i, nz_j = np.nonzero(mat)
            if pre_pop == post_pop and not allow_self:
                mask = nz_i != nz_j
                nz_i, nz_j = nz_i[mask], nz_j[mask]
            pre_idx = (nz_i + p_pre.start_idx).astype(np.int32)
            post_idx = (nz_j + p_post.start_idx).astype(np.int32)
            weights = mat[nz_i, nz_j].astype(np.float32)
        else:
            if connectivity >= 0.999:
                ii, jj = np.meshgrid(
                    np.arange(p_pre.size, dtype=np.int32),
                    np.arange(p_post.size, dtype=np.int32),
                    indexing="ij",
                )
                ii = ii.ravel()
                jj = jj.ravel()
                if pre_pop == post_pop and not allow_self:
                    mask = ii != jj
                    ii, jj = ii[mask], jj[mask]
            else:
                mask = self.rng.random((p_pre.size, p_post.size)) < connectivity
                if pre_pop == post_pop and not allow_self:
                    np.fill_diagonal(mask, False)
                ii, jj = np.nonzero(mask)
                ii = ii.astype(np.int32)
                jj = jj.astype(np.int32)
            pre_idx = ii + p_pre.start_idx
            post_idx = jj + p_post.start_idx
            weights = self.rng.uniform(w_init_range[0], w_init_range[1], size=len(pre_idx)).astype(np.float32)

        count = int(len(pre_idx))
        # Continuous unique axonal conduction delays > 0 (naturally breaks simultaneous arrivals!)
        delays = self.rng.uniform(delay_range[0], delay_range[1], size=count).astype(np.float32)
        delays = np.maximum(delays, 0.15)

        group_id = len(self.group_order)
        start_syn = sum(len(p) for p in self._syn_pre_parts)

        grp = SynapseGroup(
            name=name,
            group_id=group_id,
            pre_pop=pre_pop,
            post_pop=post_pop,
            start_syn=start_syn,
            count=count,
            symmetric_stdp=symmetric_stdp,
            target_weight_sum=target_weight_sum,
            w_min=w_min,
            w_max=w_max,
            is_inhibitory=p_pre.is_inhibitory,
        )
        self.groups[name] = grp
        self.group_order.append(name)

        self._syn_pre_parts.append(pre_idx)
        self._syn_post_parts.append(post_idx)
        self._syn_weight_parts.append(weights)
        self._syn_delay_parts.append(delays)
        self._syn_group_parts.append(np.full(count, group_id, dtype=np.int32))
        self._syn_w_min_parts.append(np.full(count, w_min, dtype=np.float32))
        self._syn_w_max_parts.append(np.full(count, w_max, dtype=np.float32))
        return grp

    def compile(self) -> None:
        """Finalize contiguous arrays and outgoing/incoming CSR adjacency indices."""
        if self.compiled:
            return

        self.n_neurons = self._n_neurons
        self.n_groups = len(self.group_order)

        self.is_inhibitory = np.ascontiguousarray(np.concatenate(self._is_inhibitory), dtype=np.uint8)
        self.is_lesioned = np.zeros(self.n_neurons, dtype=np.uint8)
        self.tau_m = np.ascontiguousarray(np.concatenate(self._tau_m), dtype=np.float32)
        self.tau_theta = np.ascontiguousarray(np.concatenate(self._tau_theta), dtype=np.float32)
        self.tau_ref = np.ascontiguousarray(np.concatenate(self._tau_ref), dtype=np.float32)
        self.v_rest = np.ascontiguousarray(np.concatenate(self._v_rest), dtype=np.float32)
        self.v_reset = np.ascontiguousarray(np.concatenate(self._v_reset), dtype=np.float32)
        self.theta_base = np.ascontiguousarray(np.concatenate(self._theta_base), dtype=np.float32)
        self.theta_adapt_inc = np.ascontiguousarray(np.concatenate(self._theta_adapt_inc), dtype=np.float32)
        self.tau_trace_pre = np.ascontiguousarray(np.concatenate(self._tau_trace_pre), dtype=np.float32)
        self.tau_trace_post = np.ascontiguousarray(np.concatenate(self._tau_trace_post), dtype=np.float32)
        self.neuron_target_rate = np.ascontiguousarray(np.concatenate(self._target_rate), dtype=np.float32)

        # Dynamic state
        self.v = self.v_rest.copy()
        self.theta = self.theta_base.copy()
        self.t_last = np.zeros(self.n_neurons, dtype=np.float64)
        self.t_ref_end = np.full(self.n_neurons, -1e9, dtype=np.float64)
        self.x_trace = np.zeros(self.n_neurons, dtype=np.float32)
        self.y_trace = np.zeros(self.n_neurons, dtype=np.float32)
        self.t_last_spike = np.full(self.n_neurons, -1e9, dtype=np.float64)
        self.spike_count = np.zeros(self.n_neurons, dtype=np.int32)
        self.first_spike_time = np.full(self.n_neurons, -1.0, dtype=np.float64)

        if self._syn_pre_parts:
            self.syn_pre = np.ascontiguousarray(np.concatenate(self._syn_pre_parts), dtype=np.int32)
            self.syn_post = np.ascontiguousarray(np.concatenate(self._syn_post_parts), dtype=np.int32)
            self.syn_weight = np.ascontiguousarray(np.concatenate(self._syn_weight_parts), dtype=np.float32)
            self.syn_delay = np.ascontiguousarray(np.concatenate(self._syn_delay_parts), dtype=np.float32)
            self.syn_group = np.ascontiguousarray(np.concatenate(self._syn_group_parts), dtype=np.int32)
            self.syn_w_min = np.ascontiguousarray(np.concatenate(self._syn_w_min_parts), dtype=np.float32)
            self.syn_w_max = np.ascontiguousarray(np.concatenate(self._syn_w_max_parts), dtype=np.float32)
        else:
            self.syn_pre = np.empty(0, dtype=np.int32)
            self.syn_post = np.empty(0, dtype=np.int32)
            self.syn_weight = np.empty(0, dtype=np.float32)
            self.syn_delay = np.empty(0, dtype=np.float32)
            self.syn_group = np.empty(0, dtype=np.int32)
            self.syn_w_min = np.empty(0, dtype=np.float32)
            self.syn_w_max = np.empty(0, dtype=np.float32)

        self.n_synapses = int(len(self.syn_pre))

        # Build outgoing CSR (sorted by pre neuron)
        out_order = np.argsort(self.syn_pre, kind="stable").astype(np.int32)
        out_counts = np.bincount(self.syn_pre, minlength=self.n_neurons)
        self.out_row_ptr = np.zeros(self.n_neurons + 1, dtype=np.int32)
        self.out_row_ptr[1:] = np.cumsum(out_counts, dtype=np.int32)
        self.out_syn_idx = np.ascontiguousarray(out_order, dtype=np.int32)

        # Build incoming CSR (sorted by post neuron)
        in_order = np.argsort(self.syn_post, kind="stable").astype(np.int32)
        in_counts = np.bincount(self.syn_post, minlength=self.n_neurons)
        self.in_row_ptr = np.zeros(self.n_neurons + 1, dtype=np.int32)
        self.in_row_ptr[1:] = np.cumsum(in_counts, dtype=np.int32)
        self.in_syn_idx = np.ascontiguousarray(in_order, dtype=np.int32)

        self.group_sym = np.array(
            [1 if self.groups[g].symmetric_stdp else 0 for g in self.group_order],
            dtype=np.uint8,
        )
        self.group_target_sum = np.array(
            [self.groups[g].target_weight_sum for g in self.group_order],
            dtype=np.float32,
        )

        # Clear temporary builder buffers
        self._is_inhibitory.clear()
        self._syn_pre_parts.clear()
        self._syn_post_parts.clear()
        self._syn_weight_parts.clear()
        self._syn_delay_parts.clear()
        self._syn_group_parts.clear()
        self._syn_w_min_parts.clear()
        self._syn_w_max_parts.clear()

        self.compiled = True

    def _build_group_arrays(
        self,
        group_lr: Optional[Dict[str, float]],
        group_mod: Optional[Dict[str, float]],
        group_tx_gain: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lr_arr = np.zeros(self.n_groups, dtype=np.float32)
        mod_arr = np.ones(self.n_groups, dtype=np.float32)
        tx_arr = np.ones(self.n_groups, dtype=np.float32)
        if group_lr:
            for name, val in group_lr.items():
                if name in self.groups:
                    lr_arr[self.groups[name].group_id] = float(val)
        if group_mod:
            for name, val in group_mod.items():
                if name in self.groups:
                    mod_arr[self.groups[name].group_id] = float(val)
        if group_tx_gain:
            for name, val in group_tx_gain.items():
                if name in self.groups:
                    tx_arr[self.groups[name].group_id] = float(val)
        return lr_arr, mod_arr, tx_arr

    def run(
        self,
        ext_times: np.ndarray,
        ext_neurons: np.ndarray,
        ext_currents: np.ndarray,
        *,
        t_max: float = 80.0,
        max_spikes: int = 8000,
        reset_state: bool = True,
        enable_learning: bool = False,
        group_lr: Optional[Dict[str, float]] = None,
        group_mod: Optional[Dict[str, float]] = None,
        group_tx_gain: Optional[Dict[str, float]] = None,
        a_plus: float = 1.0,
        a_minus: float = 0.55,
        ltd_inactive: float = 0.14,
        min_spike_dt_epsilon: float = 1e-4,
        backend: str = "cpp",
    ) -> SimulationResult:
        """
        Execute a continuous-time, strictly one-spike-at-a-time simulation.

        Args:
            ext_times: Continuous arrival timestamps (ms) of external sensory spikes.
            ext_neurons: Target input receptor neuron IDs.
            ext_currents: Depolarization amplitudes for each external spike.
            t_max: Simulation horizon in milliseconds.
            max_spikes: Safety cap on total spikes in the window.
            reset_state: Reset membrane/traces to rest before starting.
            enable_learning: Enable local STDP weight plasticity during this run.
            group_lr: Per-pathway learning rates (developmental critical-period gating).
            group_mod: Per-pathway neuromodulator gains (ACh / DA / NE).
            group_tx_gain: Per-pathway cholinergic presynaptic transmission gain (Hasselmo 1999).
            backend: "cpp" (default fast C++17 kernel) or "python" (reference implementation).
        """
        assert self.compiled, "Must call compile() before run()"

        ext_t = np.ascontiguousarray(ext_times, dtype=np.float64)
        ext_n = np.ascontiguousarray(ext_neurons, dtype=np.int32)
        ext_c = np.ascontiguousarray(ext_currents, dtype=np.float32)
        assert len(ext_t) == len(ext_n) == len(ext_c)

        lr_arr, mod_arr, tx_arr = self._build_group_arrays(group_lr, group_mod, group_tx_gain)

        if backend == "python" or self._lib is None:
            return self._run_python_reference(
                ext_t, ext_n, ext_c,
                t_max=t_max,
                max_spikes=max_spikes,
                reset_state=reset_state,
                enable_learning=enable_learning,
                lr_arr=lr_arr,
                mod_arr=mod_arr,
                tx_arr=tx_arr,
                a_plus=a_plus,
                a_minus=a_minus,
                ltd_inactive=ltd_inactive,
                min_spike_dt_epsilon=min_spike_dt_epsilon,
            )

        out_times = np.empty(max_spikes, dtype=np.float64)
        out_neurons = np.empty(max_spikes, dtype=np.int32)
        out_sources = np.empty(max_spikes, dtype=np.int32)
        out_v = np.empty(max_spikes, dtype=np.float32)
        out_theta = np.empty(max_spikes, dtype=np.float32)
        out_n_spikes = ctypes.c_int32(0)
        out_syn_ops = ctypes.c_int64(0)
        out_sim_count = ctypes.c_int32(0)

        p_i32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        p_u8 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        p_f32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        p_f64 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        rc = self._lib.run_event_driven_sim(
            self.n_neurons, self.n_synapses, self.n_groups,
            p_u8(self.is_inhibitory), p_u8(self.is_lesioned),
            p_f32(self.tau_m), p_f32(self.tau_theta), p_f32(self.tau_ref),
            p_f32(self.v_rest), p_f32(self.v_reset),
            p_f32(self.theta_base), p_f32(self.theta_adapt_inc),
            p_f32(self.tau_trace_pre), p_f32(self.tau_trace_post),
            p_f32(self.v), p_f32(self.theta), p_f64(self.t_last), p_f64(self.t_ref_end),
            p_f32(self.x_trace), p_f32(self.y_trace), p_f64(self.t_last_spike),
            p_i32(self.spike_count), p_f64(self.first_spike_time),
            p_i32(self.syn_pre), p_i32(self.syn_post), p_f32(self.syn_weight),
            p_f32(self.syn_delay), p_i32(self.syn_group),
            p_f32(self.syn_w_min), p_f32(self.syn_w_max),
            p_i32(self.out_row_ptr), p_i32(self.out_syn_idx),
            p_i32(self.in_row_ptr), p_i32(self.in_syn_idx),
            len(ext_t), p_f64(ext_t), p_i32(ext_n), p_f32(ext_c),
            float(t_max), int(max_spikes),
            1 if reset_state else 0,
            1 if enable_learning else 0,
            p_f32(lr_arr), p_f32(mod_arr), p_f32(tx_arr), p_u8(self.group_sym),
            float(a_plus), float(a_minus), float(ltd_inactive),
            float(min_spike_dt_epsilon),
            p_f64(out_times), p_i32(out_neurons), p_i32(out_sources),
            p_f32(out_v), p_f32(out_theta),
            ctypes.byref(out_n_spikes), ctypes.byref(out_syn_ops), ctypes.byref(out_sim_count),
        )
        assert rc == 0, f"C++ spiking kernel failed with code {rc}"

        k = int(out_n_spikes.value)
        return SimulationResult(
            spike_times=out_times[:k].copy(),
            spike_neurons=out_neurons[:k].copy(),
            spike_sources=out_sources[:k].copy(),
            spike_v=out_v[:k].copy(),
            spike_theta=out_theta[:k].copy(),
            spike_counts=self.spike_count.copy(),
            first_spike_times=self.first_spike_time.copy(),
            synaptic_ops=int(out_syn_ops.value),
            simultaneous_count=int(out_sim_count.value),
            n_neurons=self.n_neurons,
            t_max=float(t_max),
        )

    def _run_python_reference(
        self,
        ext_t: np.ndarray,
        ext_n: np.ndarray,
        ext_c: np.ndarray,
        *,
        t_max: float,
        max_spikes: int,
        reset_state: bool,
        enable_learning: bool,
        lr_arr: np.ndarray,
        mod_arr: np.ndarray,
        tx_arr: np.ndarray,
        a_plus: float,
        a_minus: float,
        ltd_inactive: float,
        min_spike_dt_epsilon: float,
    ) -> SimulationResult:
        """Pure-Python exact reference implementation of the continuous-time event queue."""
        if reset_state:
            self.v[:] = self.v_rest
            self.theta[:] = self.theta_base
            self.t_last[:] = 0.0
            self.t_ref_end[:] = -1e9
            self.x_trace[:] = 0.0
            self.y_trace[:] = 0.0
            self.t_last_spike[:] = -1e9
            self.spike_count[:] = 0
            self.first_spike_time[:] = -1.0
        else:
            self.spike_count[:] = 0
            self.first_spike_time[:] = -1.0

        pq: List[Tuple[float, int, int, int, int, float]] = []
        seq = 0
        for e in range(len(ext_t)):
            target = int(ext_n[e])
            if target < 0 or target >= self.n_neurons or self.is_lesioned[target]:
                continue
            t_ev = float(ext_t[e])
            if 0.0 <= t_ev <= t_max:
                seq += 1
                heapq.heappush(pq, (t_ev, seq, target, -1, -1, float(ext_c[e])))

        out_times: List[float] = []
        out_neurons: List[int] = []
        out_sources: List[int] = []
        out_v: List[float] = []
        out_theta: List[float] = []
        syn_ops = 0
        sim_count = 0
        last_global_t = -1e9

        while pq:
            t, _, j, syn_idx, source, ext_curr = heapq.heappop(pq)
            if t > t_max or len(out_times) >= max_spikes:
                break
            if self.is_lesioned[j]:
                continue

            dt = t - float(self.t_last[j])
            if dt > 0.0:
                self.v[j] = float(self.v_rest[j]) + (float(self.v[j]) - float(self.v_rest[j])) * math.exp(-dt / float(self.tau_m[j]))
                self.theta[j] = float(self.theta_base[j]) + (float(self.theta[j]) - float(self.theta_base[j])) * math.exp(-dt / float(self.tau_theta[j]))
                self.t_last[j] = t

            if syn_idx >= 0:
                syn_ops += 1
                g_s = int(self.syn_group[syn_idx])
                tx_gain = float(tx_arr[g_s])
                w = float(self.syn_weight[syn_idx])
                eff_w = w * tx_gain
                if t >= float(self.t_ref_end[j]):
                    self.v[j] = max(-8.0, float(self.v[j]) + eff_w)

                if enable_learning and not self.is_inhibitory[j]:
                    g = g_s
                    lr = float(lr_arr[g]) * float(mod_arr[g])
                    if lr > 0.0 and float(self.t_last_spike[j]) > -1e8:
                        dt_post = t - float(self.t_last_spike[j])
                        if 0.05 < dt_post < 4.5 * float(self.tau_trace_post[j]):
                            y_now = float(self.y_trace[j]) * math.exp(-dt_post / float(self.tau_trace_post[j]))
                            if y_now > 0.03:
                                if self.group_sym[g]:
                                    dw = lr * (0.75 * a_plus) * y_now * (float(self.syn_w_max[syn_idx]) - w)
                                else:
                                    dw = -lr * a_minus * y_now * (w - float(self.syn_w_min[syn_idx]))
                                new_w = min(max(w + dw, float(self.syn_w_min[syn_idx])), float(self.syn_w_max[syn_idx]))
                                pre_i = int(self.syn_pre[syn_idx])
                                if not self.is_inhibitory[pre_i] and new_w < 0.0:
                                    new_w = 0.0
                                if self.is_inhibitory[pre_i] and new_w > 0.0:
                                    new_w = 0.0
                                self.syn_weight[syn_idx] = new_w
            else:
                if t >= float(self.t_ref_end[j]):
                    self.v[j] = float(self.v[j]) + ext_curr

            if float(self.v[j]) >= float(self.theta[j]) and t >= float(self.t_ref_end[j]):
                spike_t = t
                if spike_t <= last_global_t:
                    if min_spike_dt_epsilon > 0.0:
                        spike_t = last_global_t + min_spike_dt_epsilon
                    else:
                        sim_count += 1
                if spike_t <= last_global_t:
                    sim_count += 1
                last_global_t = spike_t

                out_times.append(spike_t)
                out_neurons.append(j)
                out_sources.append(source)
                out_v.append(float(self.v[j]))
                out_theta.append(float(self.theta[j]))

                self.v[j] = self.v_reset[j]
                self.theta[j] = float(self.theta[j]) + float(self.theta_adapt_inc[j])
                self.t_ref_end[j] = spike_t + float(self.tau_ref[j])

                if float(self.t_last_spike[j]) > -1e8:
                    dt_sp = spike_t - float(self.t_last_spike[j])
                    if dt_sp > 0.0:
                        self.x_trace[j] *= math.exp(-dt_sp / float(self.tau_trace_pre[j]))
                        self.y_trace[j] *= math.exp(-dt_sp / float(self.tau_trace_post[j]))
                self.x_trace[j] = min(float(self.x_trace[j]) + 1.0, 4.0)
                self.y_trace[j] = min(float(self.y_trace[j]) + 1.0, 4.0)
                self.t_last_spike[j] = spike_t
                self.t_last[j] = spike_t
                self.spike_count[j] += 1
                if float(self.first_spike_time[j]) < 0.0:
                    self.first_spike_time[j] = spike_t

                if enable_learning and not self.is_inhibitory[j]:
                    for idx in range(int(self.in_row_ptr[j]), int(self.in_row_ptr[j + 1])):
                        s = int(self.in_syn_idx[idx])
                        g = int(self.syn_group[s])
                        lr = float(lr_arr[g]) * float(mod_arr[g])
                        if lr <= 0.0:
                            continue
                        pre_i = int(self.syn_pre[s])
                        w = float(self.syn_weight[s])
                        dw = 0.0
                        causal_hit = False
                        if float(self.t_last_spike[pre_i]) > -1e8:
                            t_arr = float(self.t_last_spike[pre_i]) + float(self.syn_delay[s])
                            dt_causal = spike_t - t_arr
                            if -0.25 <= dt_causal < 4.5 * float(self.tau_trace_pre[pre_i]):
                                x_now = float(self.x_trace[pre_i]) * math.exp(-max(0.0, dt_causal) / float(self.tau_trace_pre[pre_i]))
                                if x_now > 0.02:
                                    dw = lr * a_plus * x_now * (float(self.syn_w_max[s]) - w)
                                    causal_hit = True
                        if not causal_hit and ltd_inactive > 0.0:
                            dw = -lr * ltd_inactive * (w - float(self.syn_w_min[s]))
                        if dw != 0.0:
                            new_w = min(max(w + dw, float(self.syn_w_min[s])), float(self.syn_w_max[s]))
                            if not self.is_inhibitory[pre_i] and new_w < 0.0:
                                new_w = 0.0
                            if self.is_inhibitory[pre_i] and new_w > 0.0:
                                new_w = 0.0
                            self.syn_weight[s] = new_w

                for idx in range(int(self.out_row_ptr[j]), int(self.out_row_ptr[j + 1])):
                    s = int(self.out_syn_idx[idx])
                    g_s = int(self.syn_group[s])
                    tx_g = float(tx_arr[g_s])
                    plastic_here = enable_learning and (float(lr_arr[g_s]) * float(mod_arr[g_s]) > 0.0)
                    if tx_g == 0.0 and not plastic_here:
                        continue
                    if not plastic_here and abs(float(self.syn_weight[s]) * tx_g) <= 1e-4:
                        continue
                    post_k = int(self.syn_post[s])
                    if self.is_lesioned[post_k]:
                        continue
                    t_arr = spike_t + float(self.syn_delay[s])
                    if t_arr <= t_max:
                        seq += 1
                        heapq.heappush(pq, (t_arr, seq, post_k, s, j, 0.0))

        return SimulationResult(
            spike_times=np.array(out_times, dtype=np.float64),
            spike_neurons=np.array(out_neurons, dtype=np.int32),
            spike_sources=np.array(out_sources, dtype=np.int32),
            spike_v=np.array(out_v, dtype=np.float32),
            spike_theta=np.array(out_theta, dtype=np.float32),
            spike_counts=self.spike_count.copy(),
            first_spike_times=self.first_spike_time.copy(),
            synaptic_ops=syn_ops,
            simultaneous_count=sim_count,
            n_neurons=self.n_neurons,
            t_max=float(t_max),
        )

    def apply_homeostasis(
        self,
        active_groups: Sequence[str],
        *,
        homeo_pops: Optional[Sequence[str]] = None,
        theta_adapt_lr: float = 0.008,
        theta_min: float = 0.70,
        theta_max: float = 1.55,
    ) -> None:
        """Apply homeostatic synaptic scaling and critical-period intrinsic excitability adaptation."""
        assert self.compiled
        active_arr = np.zeros(self.n_groups, dtype=np.uint8)
        for name in active_groups:
            if name in self.groups:
                active_arr[self.groups[name].group_id] = 1

        if homeo_pops is not None:
            target_rates = np.zeros(self.n_neurons, dtype=np.float32)
            for pname in homeo_pops:
                if pname in self.populations:
                    sl = self.populations[pname].slice
                    target_rates[sl] = self.neuron_target_rate[sl]
        else:
            target_rates = self.neuron_target_rate

        if self._lib is not None:
            p_i32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            p_u8 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            p_f32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._lib.apply_homeostasis(
                self.n_neurons, self.n_groups,
                p_u8(self.is_inhibitory), p_u8(self.is_lesioned), p_i32(self.spike_count),
                p_i32(self.in_row_ptr), p_i32(self.in_syn_idx),
                p_i32(self.syn_group), p_f32(self.syn_w_min), p_f32(self.syn_w_max),
                p_f32(self.syn_weight),
                p_f32(self.group_target_sum), p_u8(active_arr),
                p_f32(target_rates),
                float(theta_adapt_lr), float(theta_min), float(theta_max),
                p_f32(self.theta_base),
            )
            return

        # Pure-Python fallback
        for j in range(self.n_neurons):
            if self.is_inhibitory[j] or self.is_lesioned[j]:
                continue
            if target_rates[j] > 0.0 and theta_adapt_lr > 0.0:
                err = float(self.spike_count[j]) - float(target_rates[j])
                self.theta_base[j] = np.clip(self.theta_base[j] + theta_adapt_lr * err, theta_min, theta_max)
            in_syns = self.in_syn_idx[self.in_row_ptr[j]:self.in_row_ptr[j + 1]]
            if len(in_syns) == 0:
                continue
            for name in active_groups:
                if name not in self.groups:
                    continue
                g = self.groups[name].group_id
                target_sum = float(self.group_target_sum[g])
                if target_sum == 0.0:
                    continue
                mask = self.syn_group[in_syns] == g
                g_syns = in_syns[mask]
                if len(g_syns) == 0:
                    continue
                s_val = float(np.sum(self.syn_weight[g_syns]))
                if target_sum > 0.0:
                    if s_val > 1e-6:
                        scale = target_sum / s_val
                        blended = 1.0 + 0.5 * (scale - 1.0)
                        self.syn_weight[g_syns] = np.clip(
                            self.syn_weight[g_syns] * blended,
                            self.syn_w_min[g_syns],
                            self.syn_w_max[g_syns],
                        )
                else:
                    cap = -target_sum
                    if s_val > cap:
                        scale = cap / s_val
                        self.syn_weight[g_syns] = np.clip(
                            self.syn_weight[g_syns] * scale,
                            self.syn_w_min[g_syns],
                            self.syn_w_max[g_syns],
                        )

    def apply_sleep_downscaling(
        self,
        consolidate_groups: Sequence[str],
        *,
        downscale_factor: float = 0.96,
        prune_threshold: float = 0.04,
    ) -> None:
        """Apply biological sleep synaptic downscaling (SHY) to sharpen memory attractors."""
        assert self.compiled
        arr = np.zeros(self.n_groups, dtype=np.uint8)
        for name in consolidate_groups:
            if name in self.groups:
                arr[self.groups[name].group_id] = 1
        if self._lib is not None:
            p_i32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            p_u8 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            p_f32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._lib.apply_sleep_downscaling(
                self.n_synapses, p_i32(self.syn_group), p_u8(arr),
                p_f32(self.syn_w_min), p_f32(self.syn_w_max), p_f32(self.syn_weight),
                float(downscale_factor), float(prune_threshold),
            )
            return
        for s in range(self.n_synapses):
            g = int(self.syn_group[s])
            if arr[g] and self.syn_weight[s] > 0.0:
                w = float(self.syn_weight[s])
                w *= (downscale_factor * 0.65) if w < prune_threshold else downscale_factor
                self.syn_weight[s] = np.clip(w, self.syn_w_min[s], self.syn_w_max[s])

    def apply_calcium_covariance_ltd(self, group_cov_ltd: Dict[str, float]) -> None:
        """Apply post-cycle local Shouval-Bear-Cooper calcium covariance LTD."""
        assert self.compiled
        if not group_cov_ltd:
            return
        arr = np.zeros(self.n_groups, dtype=np.float32)
        for name, val in group_cov_ltd.items():
            if name in self.groups and val > 0.0:
                arr[self.groups[name].group_id] = float(val)
        if self._lib is not None:
            p_i32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            p_u8 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            p_f32 = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._lib.apply_calcium_covariance_ltd(
                self.n_synapses,
                p_i32(self.syn_pre), p_i32(self.syn_post), p_i32(self.syn_group),
                p_f32(self.syn_w_min), p_f32(self.syn_w_max), p_f32(self.syn_weight),
                p_i32(self.spike_count), p_u8(self.is_lesioned), p_u8(self.is_inhibitory),
                p_f32(arr),
            )
            return
        for s in range(self.n_synapses):
            g = int(self.syn_group[s])
            ltd = float(arr[g])
            if ltd <= 0.0:
                continue
            pre_i = int(self.syn_pre[s])
            post_j = int(self.syn_post[s])
            if self.is_inhibitory[pre_i] or self.is_inhibitory[post_j] or self.is_lesioned[post_j]:
                continue
            if self.spike_count[pre_i] > 0 and self.spike_count[post_j] == 0:
                w = float(self.syn_weight[s])
                if w > float(self.syn_w_min[s]):
                    new_w = w - ltd * (w - float(self.syn_w_min[s]))
                    self.syn_weight[s] = np.clip(new_w, self.syn_w_min[s], self.syn_w_max[s])

    def get_population_activity(
        self,
        result: SimulationResult,
        pop_name: str,
        *,
        latency_weight: float = 0.35,
    ) -> np.ndarray:
        """
        Compute biological firing activity vector for a population, combining spike count
        with first-spike latency precision (earlier spikes carry stronger neural drive).
        """
        pop = self.populations[pop_name]
        counts = result.spike_counts[pop.slice].astype(np.float32)
        first_t = result.first_spike_times[pop.slice]
        fired = counts > 0
        score = counts.copy()
        if np.any(fired) and latency_weight > 0.0:
            # Earlier first-spike within t_max adds a rank-order boost
            latency_boost = np.zeros_like(score)
            latency_boost[fired] = np.clip(1.0 - first_t[fired] / max(1.0, result.t_max), 0.0, 1.0)
            score = score + latency_weight * latency_boost
        return score

    def set_lesion_fraction(
        self,
        pop_names: Sequence[str],
        fraction: float,
        seed: int = 123,
    ) -> int:
        """Randomly silence a fraction of neurons in specified populations (lesion study)."""
        self.clear_lesions()
        if fraction <= 0.0:
            return 0
        rng = np.random.default_rng(seed)
        total_lesioned = 0
        for name in pop_names:
            pop = self.populations[name]
            k = int(round(pop.size * fraction))
            if k > 0:
                chosen = rng.choice(np.arange(pop.start_idx, pop.end_idx), size=min(k, pop.size), replace=False)
                self.is_lesioned[chosen] = 1
                total_lesioned += len(chosen)
        return total_lesioned

    def clear_lesions(self) -> None:
        self.is_lesioned[:] = 0

    def get_group_weights_matrix(self, group_name: str) -> np.ndarray:
        """Return dense [pre_size, post_size] weight matrix view for a projection group."""
        grp = self.groups[group_name]
        p_pre = self.populations[grp.pre_pop]
        p_post = self.populations[grp.post_pop]
        mat = np.zeros((p_pre.size, p_post.size), dtype=np.float32)
        sl = grp.slice
        pre_local = self.syn_pre[sl] - p_pre.start_idx
        post_local = self.syn_post[sl] - p_post.start_idx
        mat[pre_local, post_local] = self.syn_weight[sl]
        return mat

    def verify_dales_law(self) -> bool:
        """Verify strictly that all excitatory synapses >= 0 and inhibitory synapses <= 0."""
        pre_inh = self.is_inhibitory[self.syn_pre]
        exc_ok = bool(np.all(self.syn_weight[pre_inh == 0] >= 0.0))
        inh_ok = bool(np.all(self.syn_weight[pre_inh == 1] <= 0.0))
        return exc_ok and inh_ok

    def neuron_to_population(self, neuron_id: int) -> str:
        for name in self.pop_order:
            pop = self.populations[name]
            if pop.start_idx <= neuron_id < pop.end_idx:
                return name
        raise KeyError(f"Unknown neuron id: {neuron_id}")
