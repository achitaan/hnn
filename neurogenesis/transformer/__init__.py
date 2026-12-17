"""
NeuroGenesis-GPT: Human-Learning Generative Pretrained Spiking Transformer.

Combines multiple event-driven NeuroGenesis cortical columns into a scalable,
strictly one-neuron-at-a-time, multi-head spiking Transformer architecture trained
through human developmental stages (Sensory-First -> Grounded Words -> Multi-Step
Contextual Attention & Autoregressive Generation -> NREM Sleep -> Online Neurogenesis).
"""

from neurogenesis.transformer.episodes import (
    VOCAB,
    TOKEN_TO_ID,
    ID_TO_TOKEN,
    ReasoningEpisode,
    ParsedPrompt,
    parse_prompt,
    build_reasoning_datasets,
)

__all__ = [
    "VOCAB",
    "TOKEN_TO_ID",
    "ID_TO_TOKEN",
    "ReasoningEpisode",
    "ParsedPrompt",
    "parse_prompt",
    "build_reasoning_datasets",
]
