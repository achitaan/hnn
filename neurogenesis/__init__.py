"""
NeuroGenesis: Developmental Event-Driven Spiking Brain.

A biologically grounded neuromorphic machine learning architecture featuring:
1. Strictly asynchronous, continuous-time, event-driven one-neuron-at-a-time spiking dynamics
   (Leaky Integrate-and-Fire with adaptive thresholds, refractory periods, Dale's Law E/I microcircuits,
   and continuous axonal conduction delays).
2. Human-inspired developmental sensory-first curriculum:
   Stage 1 (Sight) -> Stage 2 (Touch) -> Stage 3 (Taste & Smell) -> Stage 4 (Sound)
   -> Stage 5 (Words & Language) -> Stage 6 (Sleep Replay Consolidation).
3. Local biologically plausible plasticity (causal STDP, hippocampal symmetric coincidence STDP,
   heterosynaptic competition, homeostatic synaptic scaling, and intrinsic excitability adaptation)
   with zero global backpropagation.
"""

from neurogenesis.brain.connectome import DEVELOPMENTAL_STAGES, NeuroGenesisBrain
from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.world.sensory_world import EmbodiedWorld

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DEVELOPMENTAL_STAGES",
    "EmbodiedWorld",
    "EventDrivenSpikingNetwork",
    "NeuroGenesisBrain",
]
