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
import tempfile
from dataclasses import dataclass
from operator import attrgetter, is_
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


_ENGINE_DIR = Path(__file__).resolve().parent
_CPP_SRC = _ENGINE_DIR / "spiking_core.cpp"
_SO_PATH = _ENGINE_DIR / "libspiking_core.so"
_LIB_CACHE: Optional[ctypes.CDLL] = None

# Match std::exp(float) in the C++ kernel. Python's math.exp uses double
# precision, which occasionally rounds to a different final float32 value.
try:
    _EXPF = ctypes.CDLL(None).expf
    _EXPF.argtypes = [ctypes.c_float]
    _EXPF.restype = ctypes.c_float
except (AttributeError, OSError, TypeError):  # systems without a global libm
    _EXPF = None


try:
    _FMAF = ctypes.CDLL(None).fmaf
    _FMAF.argtypes = [ctypes.c_float] * 3
    _FMAF.restype = ctypes.c_float
except (AttributeError, OSError, TypeError):
    _FMAF = None


def _decay(dt: float, inverse_tau: float) -> np.float32:
    exponent = -dt * inverse_tau
    if _EXPF is not None:
        return np.float32(_EXPF(exponent))
    return np.float32(math.exp(np.float32(exponent)))


def _add_scaled(base: float, offset: float, scale: float) -> float:
    # The native kernel uses std::fma(float, float, float). A separate float32
    # multiply can round a subthreshold voltage up to the firing threshold.
    if _FMAF is not None:
        return _FMAF(offset, scale, base)
    # The exact product of two float32 values fits in double precision.
    return float(base) + float(offset) * float(scale)


_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_F64_P = ctypes.POINTER(ctypes.c_double)
_C_I64_P = ctypes.POINTER(ctypes.c_int64)


_NEURON_PARAMETERS = (
    "tau_m", "tau_theta", "tau_ref", "v_rest", "v_reset", "theta_base", "theta_adapt_inc",
    "tau_trace_pre", "tau_trace_post", "neuron_target_rate",
)
_INVERSE_TIMES = ("inv_tau_m", "inv_tau_theta", "inv_tau_trace_pre", "inv_tau_trace_post")
_NEURON_ARRAYS = ("is_lesioned", *_NEURON_PARAMETERS, *_INVERSE_TIMES)
_SYNAPSE_ARRAYS = ("syn_pre", "syn_post", "syn_weight", "syn_delay", "syn_group", "syn_w_min", "syn_w_max")


# The native functions receive bare pointers. Check the layout when a caller
# replaces a vector, including before plasticity between simulation runs.
_LAYOUTS = (
    ("n_neurons", np.uint8, ("is_inhibitory", "is_lesioned")),
    ("n_neurons", np.float32, (*_NEURON_PARAMETERS, "v", "theta", "x_trace", "y_trace")),
    ("n_neurons", np.float64, (*_INVERSE_TIMES, "t_last", "t_ref_end", "t_last_spike", "first_spike_time")),
    ("n_neurons", np.int32, ("spike_count",)),
    ("n_synapses", np.int32, ("syn_pre", "syn_post", "syn_group")),
    ("n_synapses", np.float32, ("syn_delay", "syn_weight", "syn_w_min", "syn_w_max")),
    ("n_groups", np.uint8, ("group_sym",)),
    ("n_groups", np.int32, ("group_start_syn", "group_count")),
    ("n_groups", np.float32, ("group_target_sum",)),
)
# CSR indices are generated together by rebuild_csr().
_vector_refs = attrgetter(
    *(name for _, _, names in _LAYOUTS for name in names),
    *(f"{side}_{key}" for side in ("in", "out") for key in
      ("row_ptr", "syn_idx", "grp_ptr", "grp_id", "grp_start", "grp_end")),
)


def _compatible_kernel(path: Path) -> Optional[ctypes.CDLL]:
    """Timestamps do not identify the equations in an older checkout's binary."""
    try:
        lib = ctypes.CDLL(str(path))
        return lib if lib.neurogenesis_kernel_revision() == 2 else None
    except (AttributeError, OSError):
        return None


def _open_cpp_kernel() -> Optional[ctypes.CDLL]:
    """Try the installed library first, rebuilding once if stale or incompatible."""
    if _SO_PATH.exists() and (not _CPP_SRC.exists() or _SO_PATH.stat().st_mtime_ns > _CPP_SRC.stat().st_mtime_ns):
        lib = _compatible_kernel(_SO_PATH)
        if lib is not None:
            return lib
    if not _CPP_SRC.exists():
        return None
    # Several benchmark workers can import a fresh wheel at once. Publish
    # only complete libraries, and never truncate one already in use.
    try:
        with tempfile.TemporaryDirectory(dir=_SO_PATH.parent) as tmp:
            built = Path(tmp) / _SO_PATH.name
            cmd = [
                "g++", "-O3", "-march=native", "-funroll-loops", "-std=c++17", "-shared", "-fPIC",
                str(_CPP_SRC), "-o", str(built),
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            # Load by the unique build path. dlopen may still have the old
            # library cached under the installed name, even after replacement.
            lib = _compatible_kernel(built)
            if lib is not None:
                built.replace(_SO_PATH)
            return lib
    except (OSError, subprocess.CalledProcessError):
        # Compiler unavailable or read-only installation. Use the reference engine.
        return None


def _load_cpp_kernel() -> Optional[ctypes.CDLL]:
    """Compile (if needed) and load the C++17 continuous-time spiking kernel."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib = _open_cpp_kernel()
    if lib is None:
        return None

    c_i32_p = _C_I32_P
    c_u8_p = _C_U8_P
    c_f32_p = _C_F32_P
    c_f64_p = _C_F64_P
    c_i64_p = _C_I64_P

    lib.run_event_driven_sim.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_u8_p, c_u8_p,
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f32_p, c_f32_p, c_f64_p, c_f64_p, c_f32_p, c_f32_p, c_f64_p, c_i32_p, c_f64_p,
        c_i32_p, c_i32_p, c_f32_p, c_f32_p, c_i32_p, c_f32_p, c_f32_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int32, c_f64_p, c_i32_p, c_f32_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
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
        ctypes.c_int32, c_i32_p, c_i32_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_float, ctypes.c_float,
    ]
    lib.apply_sleep_downscaling.restype = None

    lib.apply_calcium_covariance_ltd.argtypes = [
        ctypes.c_int32, c_i32_p, c_i32_p, c_i32_p, c_i32_p,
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
    # How the synapses were made, so that more can be made when a population grows
    one_to_one: bool = False
    w_init_range: Optional[Tuple[float, float]] = None   # None if made from a given matrix
    delay_range: Tuple[float, float] = (1.0, 2.5)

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

        self._init_runtime_scratch()

    def _init_runtime_scratch(self) -> None:
        self._scratch_cap: int = 0
        self._out_times: Optional[np.ndarray] = None
        self._out_neurons: Optional[np.ndarray] = None
        self._out_sources: Optional[np.ndarray] = None
        self._out_v: Optional[np.ndarray] = None
        self._out_theta: Optional[np.ndarray] = None
        self._out_ptrs: Optional[Tuple[object, object, object, object, object]] = None
        self._out_n_spikes = ctypes.c_int32(0)
        self._out_syn_ops = ctypes.c_int64(0)
        self._out_sim_count = ctypes.c_int32(0)
        self._out_n_spikes_ref = ctypes.byref(self._out_n_spikes)
        self._out_syn_ops_ref = ctypes.byref(self._out_syn_ops)
        self._out_sim_count_ref = ctypes.byref(self._out_sim_count)
        self._lr_arr: Optional[np.ndarray] = None
        self._mod_arr: Optional[np.ndarray] = None
        self._tx_arr: Optional[np.ndarray] = None
        self._group_ptrs: Optional[Tuple[object, object, object]] = None
        self._ptr_cache: Optional[Tuple[object, ...]] = None
        self._ptr_cache_refs: Optional[Tuple[object, ...]] = None

    def __deepcopy__(self, memo: Dict[int, object]) -> "EventDrivenSpikingNetwork":
        cls = self.__class__
        dup = cls.__new__(cls)
        memo[id(self)] = dup
        skip_reset = {
            "_scratch_cap",
            "_out_times", "_out_neurons", "_out_sources", "_out_v", "_out_theta",
            "_out_ptrs",
            "_out_n_spikes", "_out_syn_ops", "_out_sim_count",
            "_out_n_spikes_ref", "_out_syn_ops_ref", "_out_sim_count_ref",
            "_lr_arr", "_mod_arr", "_tx_arr", "_group_ptrs",
            "_ptr_cache", "_ptr_cache_refs",
        }
        for k, v in self.__dict__.items():
            if k == "_lib":
                setattr(dup, k, v)
            elif k in skip_reset:
                continue
            else:
                setattr(dup, k, copy.deepcopy(v, memo))
        dup._init_runtime_scratch()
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
        pairs: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> SynapseGroup:
        """
        Connect two populations with individualized axonal conduction delays. `pairs` lists the
        connected neurons, for projections too sparse for a matrix.
        """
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

        if pairs is not None:
            pre_idx = (np.asarray(pairs[0]) + p_pre.start_idx).astype(np.int32)
            post_idx = (np.asarray(pairs[1]) + p_post.start_idx).astype(np.int32)
            weights = self.rng.uniform(w_init_range[0], w_init_range[1], size=len(pre_idx)).astype(np.float32)
        elif one_to_one:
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
            if connectivity <= 0.0:   # no synapses yet; they are sprouted later (see `sprout`)
                ii = jj = np.empty(0, dtype=np.int32)
            elif connectivity >= 0.999:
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
            one_to_one=one_to_one,
            w_init_range=w_init_range if weights_matrix is None and (one_to_one or connectivity >= 0.999) else None,
            delay_range=delay_range,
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

        self.group_sym = np.array(
            [1 if self.groups[g].symmetric_stdp else 0 for g in self.group_order],
            dtype=np.uint8,
        )
        self.group_target_sum = np.array(
            [self.groups[g].target_weight_sum for g in self.group_order],
            dtype=np.float32,
        )
        self.group_start_syn = np.array(
            [self.groups[g].start_syn for g in self.group_order],
            dtype=np.int32,
        )
        self.group_count = np.array(
            [self.groups[g].count for g in self.group_order],
            dtype=np.int32,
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
        self._ensure_out_scratch(8000)
        self._ensure_group_scratch()
        self.rebuild_csr()

    def grow_populations(self, names: Sequence[str], extra: int, tracts: Sequence[str]) -> None:
        """
        Add `extra` neurons to each population in `names`, after compile(). The neurons are like
        those already there, and get fresh synapses in the given `tracts` only; all existing
        synapses keep their strength and delay. Within a tract, synapses stay ordered
        by pre- and then postsynaptic neuron, so growing in one step or several gives the same layout.
        """
        assert self.compiled, "Before compile(), add larger populations instead"
        if extra <= 0:
            return
        old_n, old_size = self.n_neurons, {n: p.size for n, p in self.populations.items()}
        # For each neuron after growth, the old neuron it is or resembles
        like, is_new, start = [], [], 0
        moved = np.empty(old_n, dtype=np.int32)
        for name in self.pop_order:
            pop = self.populations[name]
            grown = extra if name in names else 0
            old = np.arange(pop.start_idx, pop.end_idx)
            moved[old] = start + np.arange(pop.size)
            like += [old, pop.start_idx + np.arange(grown) % pop.size]
            is_new += [np.zeros(pop.size, dtype=bool), np.ones(grown, dtype=bool)]
            pop.start_idx, pop.size = start, pop.size + grown
            start = pop.end_idx
        like, is_new = np.concatenate(like), np.concatenate(is_new)
        for key, value in list(self.__dict__.items()):
            if isinstance(value, np.ndarray) and value.shape == (old_n,) and not key.startswith(("syn_", "group_", "_")):
                setattr(self, key, np.ascontiguousarray(value[like]))
        # Copy the population's parameters, never a neighbour's firing history.
        self.is_lesioned[is_new] = 0
        self.v[is_new] = self.v_rest[is_new]
        self.theta[is_new] = self.theta_base[is_new]
        self.t_last[is_new] = self.spike_count[is_new] = 0
        self.t_ref_end[is_new] = self.t_last_spike[is_new] = -1e9
        self.x_trace[is_new] = self.y_trace[is_new] = 0
        self.first_spike_time[is_new] = -1.0
        self._n_neurons = self.n_neurons = len(like)

        parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("pre", "post", "weight", "delay")}
        first = 0
        for name in self.group_order:
            grp = self.groups[name]
            sl = grp.slice
            pre, post = moved[self.syn_pre[sl]], moved[self.syn_post[sl]]
            weight, delay = self.syn_weight[sl], self.syn_delay[sl]
            if name in tracts and (grp.pre_pop in names or grp.post_pop in names):
                if grp.w_init_range is None:
                    raise ValueError(f"{name} was not made as an all-to-all or one-to-one tract, so it cannot grow")
                p, q = self.populations[grp.pre_pop], self.populations[grp.post_pop]
                if grp.one_to_one:
                    if p.size != q.size:
                        raise ValueError(f"both ends of the one-to-one tract {name} must grow together")
                    more_pre = np.arange(p.start_idx + old_size[grp.pre_pop], p.end_idx)
                    more_post = np.arange(q.start_idx + old_size[grp.post_pop], q.end_idx)
                else:
                    a, b = (x.ravel() for x in np.meshgrid(
                        np.arange(p.start_idx, p.end_idx), np.arange(q.start_idx, q.end_idx), indexing="ij"))
                    fresh = is_new[a] | is_new[b]
                    if grp.pre_pop == grp.post_pop:
                        fresh &= a != b
                    more_pre, more_post = a[fresh], b[fresh]
                n = len(more_pre)
                pre, post = np.r_[pre, more_pre], np.r_[post, more_post]
                weight = np.r_[weight, self.rng.uniform(*grp.w_init_range, size=n)]
                delay = np.r_[delay, np.maximum(self.rng.uniform(*grp.delay_range, size=n), 0.15)]
                order = np.lexsort((post, pre))
                pre, post, weight, delay = pre[order], post[order], weight[order], delay[order]
            grp.start_syn, grp.count = first, len(pre)
            first += grp.count
            for key, value in zip(parts, (pre, post, weight, delay)):
                parts[key].append(value)
        self.syn_pre = np.concatenate(parts["pre"]).astype(np.int32)
        self.syn_post = np.concatenate(parts["post"]).astype(np.int32)
        self.syn_weight = np.concatenate(parts["weight"]).astype(np.float32)
        self.syn_delay = np.concatenate(parts["delay"]).astype(np.float32)
        groups = [self.groups[g] for g in self.group_order]
        self.group_start_syn = np.array([g.start_syn for g in groups], dtype=np.int32)
        self.group_count = np.array([g.count for g in groups], dtype=np.int32)
        self.syn_group = np.repeat(np.arange(self.n_groups, dtype=np.int32), self.group_count)
        self.syn_w_min = np.repeat(np.array([g.w_min for g in groups], dtype=np.float32), self.group_count)
        self.syn_w_max = np.repeat(np.array([g.w_max for g in groups], dtype=np.float32), self.group_count)
        self.n_synapses = first
        self.rebuild_csr()

    @staticmethod
    def _build_group_runs(
        row_ptr: np.ndarray,
        syn_idx: np.ndarray,
        syn_group: np.ndarray,
        n_neurons: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_syn = int(len(syn_idx))
        if n_syn == 0:
            return (
                np.zeros(n_neurons + 1, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.int32),
            )
        g_ord = syn_group[syn_idx]
        is_start = np.zeros(n_syn, dtype=bool)
        is_start[0] = True
        is_start[1:] = g_ord[1:] != g_ord[:-1]
        row_starts = row_ptr[:-1]
        non_empty = row_starts < row_ptr[1:]
        is_start[row_starts[non_empty]] = True

        run_starts = np.nonzero(is_start)[0].astype(np.int32)
        run_ends = np.empty_like(run_starts)
        run_ends[:-1] = run_starts[1:]
        run_ends[-1] = n_syn
        run_groups = g_ord[run_starts].astype(np.int32)
        grp_ptr = np.searchsorted(run_starts, row_ptr, side="left").astype(np.int32)
        return (
            np.ascontiguousarray(grp_ptr, dtype=np.int32),
            np.ascontiguousarray(run_groups, dtype=np.int32),
            np.ascontiguousarray(run_starts, dtype=np.int32),
            np.ascontiguousarray(run_ends, dtype=np.int32),
        )

    def rebuild_csr(self) -> None:
        """Rebuild adjacency, inverse time constants and native pointers.

        Call after editing a compiled network's time constants or connectivity.
        Ordinary weight updates do not require rebuilding.
        """
        # The two engines use the same derived decay constants.
        self.inv_tau_m = np.ascontiguousarray(1.0 / self.tau_m.astype(np.float64), dtype=np.float64)
        self.inv_tau_theta = np.ascontiguousarray(1.0 / self.tau_theta.astype(np.float64), dtype=np.float64)
        self.inv_tau_trace_pre = np.ascontiguousarray(1.0 / self.tau_trace_pre.astype(np.float64), dtype=np.float64)
        self.inv_tau_trace_post = np.ascontiguousarray(1.0 / self.tau_trace_post.astype(np.float64), dtype=np.float64)

        out_order = np.argsort(self.syn_pre, kind="stable").astype(np.int32)
        out_counts = np.bincount(self.syn_pre, minlength=self.n_neurons)
        self.out_row_ptr = np.zeros(self.n_neurons + 1, dtype=np.int32)
        self.out_row_ptr[1:] = np.cumsum(out_counts, dtype=np.int32)
        self.out_syn_idx = np.ascontiguousarray(out_order, dtype=np.int32)
        (
            self.out_grp_ptr,
            self.out_grp_id,
            self.out_grp_start,
            self.out_grp_end,
        ) = self._build_group_runs(self.out_row_ptr, self.out_syn_idx, self.syn_group, self.n_neurons)

        in_order = np.argsort(self.syn_post, kind="stable").astype(np.int32)
        in_counts = np.bincount(self.syn_post, minlength=self.n_neurons)
        self.in_row_ptr = np.zeros(self.n_neurons + 1, dtype=np.int32)
        self.in_row_ptr[1:] = np.cumsum(in_counts, dtype=np.int32)
        self.in_syn_idx = np.ascontiguousarray(in_order, dtype=np.int32)
        (
            self.in_grp_ptr,
            self.in_grp_id,
            self.in_grp_start,
            self.in_grp_end,
        ) = self._build_group_runs(self.in_row_ptr, self.in_syn_idx, self.syn_group, self.n_neurons)
        self._refresh_ptr_cache()

    def inherit(self, old: "EventDrivenSpikingNetwork") -> None:
        """
        Take over everything `old` has learned. This network must have the same populations and
        tracts, some of them larger: the extra neurons are the last ones of their population and
        keep the synapses they were built with. Everything between older neurons stays as it was,
        down to conduction delays and which synapses exist at all.
        """
        assert self.pop_order == old.pop_order and self.group_order == old.group_order, "not the same network grown"
        for name in self.pop_order:
            new_pop, old_pop = self.populations[name], old.populations[name]
            assert new_pop.size >= old_pop.size, f"{name} would shrink"
            kept = slice(new_pop.start_idx, new_pop.start_idx + old_pop.size)
            for arr in _NEURON_ARRAYS:
                getattr(self, arr)[kept] = getattr(old, arr)[old_pop.slice]

        parts: Dict[str, List[np.ndarray]] = {arr: [] for arr in _SYNAPSE_ARRAYS}
        start = 0
        for name in self.group_order:
            grp, was = self.groups[name], old.groups[name]
            pre, post = self.populations[grp.pre_pop], self.populations[grp.post_pop]
            old_pre, old_post = old.populations[grp.pre_pop], old.populations[grp.post_pop]
            sl = grp.slice
            is_new = (self.syn_pre[sl] >= pre.start_idx + old_pre.size) | (self.syn_post[sl] >= post.start_idx + old_post.size)
            shift = {"syn_pre": pre.start_idx - old_pre.start_idx, "syn_post": post.start_idx - old_post.start_idx}
            both = {
                arr: np.concatenate([getattr(old, arr)[was.slice] + shift.get(arr, 0), getattr(self, arr)[sl][is_new]])
                for arr in _SYNAPSE_ARRAYS
            }
            by_pre = np.argsort(both["syn_pre"], kind="stable")
            for arr in _SYNAPSE_ARRAYS:
                parts[arr].append(both[arr][by_pre])
            grp.start_syn, grp.count = start, was.count + int(is_new.sum())
            start += grp.count
        for arr, pieces in parts.items():
            setattr(self, arr, np.ascontiguousarray(np.concatenate(pieces), dtype=getattr(old, arr).dtype))
        self.n_synapses = start
        self.group_start_syn = np.array([self.groups[g].start_syn for g in self.group_order], dtype=np.int32)
        self.group_count = np.array([self.groups[g].count for g in self.group_order], dtype=np.int32)
        self.rebuild_csr()

    def sprout(
        self, name: str, pre: np.ndarray, post: np.ndarray, weight: np.ndarray | float,
        delay: np.ndarray, w_max: Optional[np.ndarray] = None,
    ) -> None:
        """
        Grow new synapses in the tract `name`, from neurons `pre` to neurons `post` (numbered over the
        whole network). `w_max` limits each new synapse on its own; by default the tract's limit holds.
        Existing synapses keep their weights and delays, but not their index.
        """
        grp = self.groups[name]
        n = len(pre)
        if n == 0:
            return
        limit = np.full(n, grp.w_max, dtype=np.float32) if w_max is None else np.asarray(w_max, dtype=np.float32)
        weight = np.broadcast_to(np.asarray(weight, dtype=np.float32), n)
        assert np.all(weight >= grp.w_min) and np.all(weight <= limit) and np.all(limit <= grp.w_max), "weight out of range"
        for ids, pop in ((pre, self.populations[grp.pre_pop]), (post, self.populations[grp.post_pop])):
            assert np.min(ids) >= pop.start_idx and np.max(ids) < pop.end_idx, f"not neurons of {pop.name}"
        new = {
            "syn_pre": pre, "syn_post": post, "syn_weight": weight, "syn_delay": np.maximum(delay, 0.15),
            "syn_group": np.full(n, grp.group_id), "syn_w_min": np.full(n, grp.w_min), "syn_w_max": limit,
        }
        at = grp.start_syn + grp.count
        self._set_synapses(
            {a: np.concatenate([getattr(self, a)[:at], np.asarray(new[a], dtype=getattr(self, a).dtype), getattr(self, a)[at:]])
             for a in _SYNAPSE_ARRAYS}
        )

    def _set_synapses(self, arrays: Dict[str, np.ndarray]) -> None:
        """Replace all synapses. They must be sorted by tract."""
        for a in _SYNAPSE_ARRAYS:
            setattr(self, a, np.ascontiguousarray(arrays[a], dtype=getattr(self, a).dtype))
        self.n_synapses = len(self.syn_pre)
        counts = np.bincount(self.syn_group, minlength=self.n_groups)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        for g, start, count in zip(self.group_order, starts, counts):
            self.groups[g].start_syn, self.groups[g].count = int(start), int(count)
        self.group_start_syn, self.group_count = starts.astype(np.int32), counts.astype(np.int32)
        self.rebuild_csr()

    def synapse_state(self) -> Dict[str, np.ndarray]:
        """Every synapse, for saving a network that has sprouted new ones."""
        return {a: getattr(self, a).copy() for a in _SYNAPSE_ARRAYS}

    def restore_synapses(self, state: Dict[str, np.ndarray]) -> None:
        self._set_synapses(state)

    def build_group_array(self, values: Optional[Dict[str, float]], default: float = 1.0) -> np.ndarray:
        """Pre-compile a per-group float32 array for zero-overhead repeated run() calls."""
        arr = np.full(self.n_groups, default, dtype=np.float32)
        if values:
            groups_get = self.groups.get
            for name, val in values.items():
                grp = groups_get(name)
                if grp is not None:
                    arr[grp.group_id] = float(val)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def _ensure_out_scratch(self, max_spikes: int) -> None:
        cap = max(8000, int(max_spikes))
        if self._out_times is None or cap > self._scratch_cap:
            self._scratch_cap = cap
            self._out_times = np.empty(cap, dtype=np.float64)
            self._out_neurons = np.empty(cap, dtype=np.int32)
            self._out_sources = np.empty(cap, dtype=np.int32)
            self._out_v = np.empty(cap, dtype=np.float32)
            self._out_theta = np.empty(cap, dtype=np.float32)
            self._out_ptrs = (
                self._out_times.ctypes.data_as(_C_F64_P),
                self._out_neurons.ctypes.data_as(_C_I32_P),
                self._out_sources.ctypes.data_as(_C_I32_P),
                self._out_v.ctypes.data_as(_C_F32_P),
                self._out_theta.ctypes.data_as(_C_F32_P),
            )

    def _ensure_group_scratch(self) -> None:
        n_g = self.n_groups
        if self._lr_arr is None or len(self._lr_arr) != n_g:
            self._lr_arr = np.zeros(n_g, dtype=np.float32)
            self._mod_arr = np.ones(n_g, dtype=np.float32)
            self._tx_arr = np.ones(n_g, dtype=np.float32)
            self._group_ptrs = (
                self._lr_arr.ctypes.data_as(_C_F32_P),
                self._mod_arr.ctypes.data_as(_C_F32_P),
                self._tx_arr.ctypes.data_as(_C_F32_P),
            )

    def _ensure_ptr_cache(self) -> None:
        refs = self._ptr_cache_refs
        if refs is None or not all(map(is_, refs, _vector_refs(self))):
            self._refresh_ptr_cache()

    def _refresh_ptr_cache(self) -> None:
        for size, dtype, names in _LAYOUTS:
            n = getattr(self, size)
            for name in names:
                values = np.require(getattr(self, name), dtype=dtype, requirements=("C", "A", "W"))
                if values.shape != (n,):
                    raise ValueError(f"{name} must have shape ({n},), got {values.shape}")
                setattr(self, name, values)
        self._ptr_cache_refs = _vector_refs(self)
        self._ptr_cache = (
            self.is_inhibitory.ctypes.data_as(_C_U8_P),
            self.is_lesioned.ctypes.data_as(_C_U8_P),
            self.tau_m.ctypes.data_as(_C_F32_P),
            self.tau_theta.ctypes.data_as(_C_F32_P),
            self.tau_ref.ctypes.data_as(_C_F32_P),
            self.v_rest.ctypes.data_as(_C_F32_P),
            self.v_reset.ctypes.data_as(_C_F32_P),
            self.theta_base.ctypes.data_as(_C_F32_P),
            self.theta_adapt_inc.ctypes.data_as(_C_F32_P),
            self.tau_trace_pre.ctypes.data_as(_C_F32_P),
            self.tau_trace_post.ctypes.data_as(_C_F32_P),
            self.inv_tau_m.ctypes.data_as(_C_F64_P),
            self.inv_tau_theta.ctypes.data_as(_C_F64_P),
            self.inv_tau_trace_pre.ctypes.data_as(_C_F64_P),
            self.inv_tau_trace_post.ctypes.data_as(_C_F64_P),
            self.v.ctypes.data_as(_C_F32_P),
            self.theta.ctypes.data_as(_C_F32_P),
            self.t_last.ctypes.data_as(_C_F64_P),
            self.t_ref_end.ctypes.data_as(_C_F64_P),
            self.x_trace.ctypes.data_as(_C_F32_P),
            self.y_trace.ctypes.data_as(_C_F32_P),
            self.t_last_spike.ctypes.data_as(_C_F64_P),
            self.spike_count.ctypes.data_as(_C_I32_P),
            self.first_spike_time.ctypes.data_as(_C_F64_P),
            self.syn_pre.ctypes.data_as(_C_I32_P),
            self.syn_post.ctypes.data_as(_C_I32_P),
            self.syn_weight.ctypes.data_as(_C_F32_P),
            self.syn_delay.ctypes.data_as(_C_F32_P),
            self.syn_group.ctypes.data_as(_C_I32_P),
            self.syn_w_min.ctypes.data_as(_C_F32_P),
            self.syn_w_max.ctypes.data_as(_C_F32_P),
            self.out_row_ptr.ctypes.data_as(_C_I32_P),
            self.out_syn_idx.ctypes.data_as(_C_I32_P),
            self.out_grp_ptr.ctypes.data_as(_C_I32_P),
            self.out_grp_id.ctypes.data_as(_C_I32_P),
            self.out_grp_start.ctypes.data_as(_C_I32_P),
            self.out_grp_end.ctypes.data_as(_C_I32_P),
            self.in_row_ptr.ctypes.data_as(_C_I32_P),
            self.in_syn_idx.ctypes.data_as(_C_I32_P),
            self.in_grp_ptr.ctypes.data_as(_C_I32_P),
            self.in_grp_id.ctypes.data_as(_C_I32_P),
            self.in_grp_start.ctypes.data_as(_C_I32_P),
            self.in_grp_end.ctypes.data_as(_C_I32_P),
            self.group_sym.ctypes.data_as(_C_U8_P),
        )

    def _group_vector(self, values: np.ndarray, name: str) -> np.ndarray:
        """Each group needs one float32 value, in group order, on both backends."""
        if values.shape != (self.n_groups,):
            raise ValueError(f"{name} must have shape ({self.n_groups},), got {values.shape}")
        return np.ascontiguousarray(values, dtype=np.float32)

    def _build_group_arrays(
        self,
        group_lr: Optional[Dict[str, float] | np.ndarray],
        group_mod: Optional[Dict[str, float] | np.ndarray],
        group_tx_gain: Optional[Dict[str, float] | np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._ensure_group_scratch()
        lr_arr = self._lr_arr
        mod_arr = self._mod_arr
        tx_arr = self._tx_arr
        assert lr_arr is not None and mod_arr is not None and tx_arr is not None
        groups_get = self.groups.get

        if isinstance(group_lr, np.ndarray):
            lr_arr = self._group_vector(group_lr, "group_lr")
        else:
            lr_arr.fill(0.0)
            if group_lr:
                for name, val in group_lr.items():
                    grp = groups_get(name)
                    if grp is not None:
                        lr_arr[grp.group_id] = float(val)

        if isinstance(group_mod, np.ndarray):
            mod_arr = self._group_vector(group_mod, "group_mod")
        else:
            mod_arr.fill(1.0)
            if group_mod:
                for name, val in group_mod.items():
                    grp = groups_get(name)
                    if grp is not None:
                        mod_arr[grp.group_id] = float(val)

        if isinstance(group_tx_gain, np.ndarray):
            tx_arr = self._group_vector(group_tx_gain, "group_tx_gain")
        else:
            tx_arr.fill(1.0)
            if group_tx_gain:
                for name, val in group_tx_gain.items():
                    grp = groups_get(name)
                    if grp is not None:
                        tx_arr[grp.group_id] = float(val)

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
        group_lr: Optional[Dict[str, float] | np.ndarray] = None,
        group_mod: Optional[Dict[str, float] | np.ndarray] = None,
        group_tx_gain: Optional[Dict[str, float] | np.ndarray] = None,
        a_plus: float = 1.0,
        a_minus: float = 0.55,
        ltd_inactive: float = 0.14,
        min_spike_dt_epsilon: float = 1e-4,
        backend: str = "cpp",
        reuse_edge_cache: bool = False,
    ) -> SimulationResult:
        """
        Execute a continuous-time, strictly one-spike-at-a-time simulation.

        Args:
            ext_times: Continuous arrival timestamps (ms) of external sensory spikes.
            ext_neurons: Target input receptor neuron IDs.
            ext_currents: Depolarization amplitudes for each external spike.
            t_max: Last allowed arrival or spike emission time in milliseconds, inclusive.
            max_spikes: Safety cap on total spikes in the window.
            min_spike_dt_epsilon: Positive, finite time separation for coincident spikes.
            reset_state: Reset membrane/traces to rest before starting.
            enable_learning: Enable local STDP weight plasticity during this run.
            group_lr: Per-pathway learning rates (developmental critical-period gating).
            group_mod: Per-pathway neuromodulator gains (ACh / DA / NE).
            group_tx_gain: Per-pathway cholinergic presynaptic transmission gain (Hasselmo 1999).
            backend: "cpp" (default fast C++17 kernel) or "python" (reference implementation).
            reuse_edge_cache: Only for successive inference calls on this thread
                with identical connectivity, delays, gains, lesions and weights.
                Start each new sequence with False, including after state edits.
        """
        assert self.compiled, "Must call compile() before run()"

        ext_t = ext_times if (ext_times.dtype == np.float64 and ext_times.flags.c_contiguous) else np.ascontiguousarray(ext_times, dtype=np.float64)
        ext_n = ext_neurons if (ext_neurons.dtype == np.int32 and ext_neurons.flags.c_contiguous) else np.ascontiguousarray(ext_neurons, dtype=np.int32)
        ext_c = ext_currents if (ext_currents.dtype == np.float32 and ext_currents.flags.c_contiguous) else np.ascontiguousarray(ext_currents, dtype=np.float32)
        if ext_t.ndim != 1 or ext_n.shape != ext_t.shape or ext_c.shape != ext_t.shape:
            raise ValueError("external spike times, neurons and currents must be matching vectors")

        lr_arr, mod_arr, tx_arr = self._build_group_arrays(group_lr, group_mod, group_tx_gain)

        # Keep timestamps in double precision even for numpy.float32 arguments.
        t_max, min_spike_dt_epsilon = float(t_max), float(min_spike_dt_epsilon)
        if not math.isfinite(min_spike_dt_epsilon) or min_spike_dt_epsilon <= 0:
            raise ValueError("min_spike_dt_epsilon must be positive and finite")

        self._ensure_ptr_cache()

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

        self._ensure_out_scratch(max_spikes)
        ptrs = self._ptr_cache
        g_ptrs = self._group_ptrs
        out_ptrs = self._out_ptrs
        assert ptrs is not None and g_ptrs is not None and out_ptrs is not None

        lr_p = g_ptrs[0] if lr_arr is self._lr_arr else lr_arr.ctypes.data_as(_C_F32_P)
        mod_p = g_ptrs[1] if mod_arr is self._mod_arr else mod_arr.ctypes.data_as(_C_F32_P)
        tx_p = g_ptrs[2] if tx_arr is self._tx_arr else tx_arr.ctypes.data_as(_C_F32_P)

        rc = self._lib.run_event_driven_sim(
            self.n_neurons, self.n_synapses, self.n_groups,
            *ptrs[:43],
            len(ext_t),
            ext_t.ctypes.data_as(_C_F64_P),
            ext_n.ctypes.data_as(_C_I32_P),
            ext_c.ctypes.data_as(_C_F32_P),
            float(t_max), int(max_spikes),
            1 if reset_state else 0,
            1 if enable_learning else 0,
            1 if reuse_edge_cache else 0,
            lr_p, mod_p, tx_p, ptrs[43],
            float(a_plus), float(a_minus), float(ltd_inactive),
            float(min_spike_dt_epsilon),
            *out_ptrs,
            self._out_n_spikes_ref, self._out_syn_ops_ref, self._out_sim_count_ref,
        )
        assert rc == 0, f"C++ spiking kernel failed with code {rc}"

        k = int(self._out_n_spikes.value)
        out_times = self._out_times
        out_neurons = self._out_neurons
        out_sources = self._out_sources
        out_v = self._out_v
        out_theta = self._out_theta
        assert out_times is not None and out_neurons is not None and out_sources is not None and out_v is not None and out_theta is not None
        return SimulationResult(
            spike_times=out_times[:k].copy(),
            spike_neurons=out_neurons[:k].copy(),
            spike_sources=out_sources[:k].copy(),
            spike_v=out_v[:k].copy(),
            spike_theta=out_theta[:k].copy(),
            spike_counts=self.spike_count.copy(),
            first_spike_times=self.first_spike_time.copy(),
            synaptic_ops=int(self._out_syn_ops.value),
            simultaneous_count=int(self._out_sim_count.value),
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
        """Reference event queue. Keep times in float64 and currents and plasticity in float32."""
        a_plus, a_minus, ltd_inactive = map(np.float32, (a_plus, a_minus, ltd_inactive))
        rates = lr_arr * mod_arr
        cutoff = np.float32(0.003)
        pre_threshold, post_threshold = np.float32(0.02), np.float32(0.03)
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
            if not enable_learning and t < float(self.t_ref_end[j]):
                continue

            dt = t - float(self.t_last[j])
            if dt > 0.0:
                if self.v[j] != self.v_rest[j]:
                    offset = self.v[j] - self.v_rest[j]
                    self.v[j] = _add_scaled(self.v_rest[j], offset, _decay(dt, self.inv_tau_m[j]))
                if self.theta[j] != self.theta_base[j]:
                    offset = self.theta[j] - self.theta_base[j]
                    self.theta[j] = _add_scaled(self.theta_base[j], offset, _decay(dt, self.inv_tau_theta[j]))
                self.t_last[j] = t

            if syn_idx >= 0:
                syn_ops += 1
                g_s = int(self.syn_group[syn_idx])
                w = self.syn_weight[syn_idx]
                if t >= float(self.t_ref_end[j]):
                    # Inference queues an already rounded current. During learning
                    # the weight can change in flight, so C++ scales it at arrival.
                    voltage = (_add_scaled(self.v[j], w, tx_arr[g_s]) if enable_learning
                               else self.v[j] + w * tx_arr[g_s])
                    self.v[j] = max(-8.0, voltage)

                if enable_learning and not self.is_inhibitory[j]:
                    g = g_s
                    lr = rates[g]
                    if lr > 0.0 and float(self.t_last_spike[j]) > -1e8:
                        dt_post = t - float(self.t_last_spike[j])
                        if 0.05 < dt_post < 4.5 * float(self.tau_trace_post[j]):
                            y_now = self.y_trace[j] * _decay(dt_post, self.inv_tau_trace_post[j])
                            if y_now > post_threshold:
                                if self.group_sym[g]:
                                    dw = lr * (np.float32(0.75) * a_plus) * y_now * (self.syn_w_max[syn_idx] - w)
                                else:
                                    dw = -lr * a_minus * y_now * (w - self.syn_w_min[syn_idx])
                                new_w = min(max(w + dw, self.syn_w_min[syn_idx]), self.syn_w_max[syn_idx])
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
                    spike_t = last_global_t + min_spike_dt_epsilon
                    if spike_t <= last_global_t:  # requested separation below the precision of the clock
                        spike_t = math.nextafter(last_global_t, math.inf)
                if spike_t > t_max:  # keep the arrival, with no post-spike effects outside the run
                    continue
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
                        self.x_trace[j] *= _decay(dt_sp, self.inv_tau_trace_pre[j])
                        self.y_trace[j] *= _decay(dt_sp, self.inv_tau_trace_post[j])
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
                        lr = rates[g]
                        if lr <= 0.0:
                            continue
                        pre_i = int(self.syn_pre[s])
                        w = self.syn_weight[s]
                        dw = 0.0
                        causal_hit = False
                        if float(self.t_last_spike[pre_i]) > -1e8:
                            t_arr = float(self.t_last_spike[pre_i]) + float(self.syn_delay[s])
                            dt_causal = spike_t - t_arr
                            if -0.25 <= dt_causal < 4.5 * float(self.tau_trace_pre[pre_i]):
                                x_now = self.x_trace[pre_i] * _decay(max(0.0, dt_causal), self.inv_tau_trace_pre[pre_i])
                                if x_now > pre_threshold:
                                    dw = lr * a_plus * x_now * (self.syn_w_max[s] - w)
                                    causal_hit = True
                        if not causal_hit and ltd_inactive > 0.0:
                            dw = -lr * ltd_inactive * (w - self.syn_w_min[s])
                        if dw != 0.0:
                            new_w = min(max(w + dw, self.syn_w_min[s]), self.syn_w_max[s])
                            if not self.is_inhibitory[pre_i] and new_w < 0.0:
                                new_w = 0.0
                            if self.is_inhibitory[pre_i] and new_w > 0.0:
                                new_w = 0.0
                            self.syn_weight[s] = new_w

                for idx in range(int(self.out_row_ptr[j]), int(self.out_row_ptr[j + 1])):
                    s = int(self.out_syn_idx[idx])
                    g_s = int(self.syn_group[s])
                    tx_g = tx_arr[g_s]
                    plastic_here = enable_learning and (rates[g_s] > 0.0)
                    if tx_g == 0.0 and not plastic_here:
                        continue
                    if not plastic_here and abs(self.syn_weight[s] * tx_g) <= cutoff:
                        continue
                    post_k = int(self.syn_post[s])
                    if self.is_lesioned[post_k]:
                        continue
                    t_arr = spike_t + float(self.syn_delay[s])
                    if t_arr <= t_max and (plastic_here or t_arr >= float(self.t_ref_end[post_k])):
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
        self._ensure_ptr_cache()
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
            self._lib.apply_homeostasis(
                self.n_neurons, self.n_groups,
                self.is_inhibitory.ctypes.data_as(_C_U8_P),
                self.is_lesioned.ctypes.data_as(_C_U8_P),
                self.spike_count.ctypes.data_as(_C_I32_P),
                self.syn_post.ctypes.data_as(_C_I32_P),
                self.group_start_syn.ctypes.data_as(_C_I32_P),
                self.group_count.ctypes.data_as(_C_I32_P),
                self.syn_w_min.ctypes.data_as(_C_F32_P),
                self.syn_w_max.ctypes.data_as(_C_F32_P),
                self.syn_weight.ctypes.data_as(_C_F32_P),
                self.group_target_sum.ctypes.data_as(_C_F32_P),
                active_arr.ctypes.data_as(_C_U8_P),
                target_rates.ctypes.data_as(_C_F32_P),
                float(theta_adapt_lr), float(theta_min), float(theta_max),
                self.theta_base.ctypes.data_as(_C_F32_P),
            )
            return

        # Pure-Python fallback
        active = np.flatnonzero(active_arr)
        theta_adapt_lr, theta_min, theta_max = map(np.float32, (theta_adapt_lr, theta_min, theta_max))
        for j in range(self.n_neurons):
            if self.is_inhibitory[j] or self.is_lesioned[j]:
                continue
            if target_rates[j] > 0.0 and theta_adapt_lr > 0.0:
                err = np.float32(self.spike_count[j]) - target_rates[j]
                self.theta_base[j] = np.clip(_add_scaled(self.theta_base[j], theta_adapt_lr, err), theta_min, theta_max)
            in_syns = self.in_syn_idx[self.in_row_ptr[j]:self.in_row_ptr[j + 1]]
            if len(in_syns) == 0:
                continue
            for g in active:
                target_sum = self.group_target_sum[g]
                if target_sum == 0.0:
                    continue
                mask = self.syn_group[in_syns] == g
                g_syns = in_syns[mask]
                if len(g_syns) == 0:
                    continue
                # Match the sequential native sum instead of NumPy's pairwise reduction.
                s_val = np.cumsum(self.syn_weight[g_syns], dtype=np.float32)[-1]
                if target_sum > 0.0:
                    if s_val > np.float32(1e-6):
                        scale = target_sum / s_val
                        blended = np.float32(1) + np.float32(0.5) * (scale - np.float32(1))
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
        self._ensure_ptr_cache()
        arr = np.zeros(self.n_groups, dtype=np.uint8)
        for name in consolidate_groups:
            if name in self.groups:
                arr[self.groups[name].group_id] = 1
        if self._lib is not None:
            self._lib.apply_sleep_downscaling(
                self.n_groups,
                self.group_start_syn.ctypes.data_as(_C_I32_P),
                self.group_count.ctypes.data_as(_C_I32_P),
                arr.ctypes.data_as(_C_U8_P),
                self.syn_w_min.ctypes.data_as(_C_F32_P),
                self.syn_w_max.ctypes.data_as(_C_F32_P),
                self.syn_weight.ctypes.data_as(_C_F32_P),
                float(downscale_factor), float(prune_threshold),
            )
            return
        downscale_factor, prune_threshold = np.float32(downscale_factor), np.float32(prune_threshold)
        prune_scale = downscale_factor * np.float32(0.65)
        for s in range(self.n_synapses):
            g = int(self.syn_group[s])
            if arr[g] and self.syn_weight[s] > 0.0:
                w = self.syn_weight[s]
                w *= prune_scale if w < prune_threshold else downscale_factor
                self.syn_weight[s] = np.clip(w, self.syn_w_min[s], self.syn_w_max[s])

    def apply_calcium_covariance_ltd(self, group_cov_ltd: Dict[str, float]) -> None:
        """Apply post-cycle local Shouval-Bear-Cooper calcium covariance LTD."""
        assert self.compiled
        self._ensure_ptr_cache()
        if not group_cov_ltd:
            return
        arr = np.zeros(self.n_groups, dtype=np.float32)
        for name, val in group_cov_ltd.items():
            if name in self.groups and val > 0.0:
                arr[self.groups[name].group_id] = float(val)
        if self._lib is not None:
            self._lib.apply_calcium_covariance_ltd(
                self.n_groups,
                self.group_start_syn.ctypes.data_as(_C_I32_P),
                self.group_count.ctypes.data_as(_C_I32_P),
                self.syn_pre.ctypes.data_as(_C_I32_P),
                self.syn_post.ctypes.data_as(_C_I32_P),
                self.syn_w_min.ctypes.data_as(_C_F32_P),
                self.syn_w_max.ctypes.data_as(_C_F32_P),
                self.syn_weight.ctypes.data_as(_C_F32_P),
                self.spike_count.ctypes.data_as(_C_I32_P),
                self.is_lesioned.ctypes.data_as(_C_U8_P),
                self.is_inhibitory.ctypes.data_as(_C_U8_P),
                arr.ctypes.data_as(_C_F32_P),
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
                    new_w = _add_scaled(w, -ltd, self.syn_weight[s] - self.syn_w_min[s])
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
        if np.any(fired) and latency_weight > 0.0:
            # Earlier first-spike within t_max adds a rank-order boost
            inv_tmax = 1.0 / max(1.0, result.t_max)
            counts[fired] += latency_weight * np.clip(1.0 - first_t[fired] * inv_tmax, 0.0, 1.0)
        return counts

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
