# NeuroGenesis — Developmental Event-Driven Spiking Brain

**NeuroGenesis** is a biologically grounded neuromorphic machine learning model built from first principles around two core principles of real human cognition:

1. **Strictly Asynchronous, One-Neuron-at-a-Time Spiking Dynamics** — A compiled C++17 continuous-time min-heap priority queue (`std::priority_queue`) processes one individual spike event at a time in exact continuous milliseconds with analytical exponential membrane/threshold decay, delayed-rectifier K⁺ absolute refractory clamping, individualized axonal conduction delays ($d_{ij} > 0$), Dale's Law E/I microcircuits, and zero synchronous all-at-once layer matrix multiplications.
2. **Human Sensory-First Developmental Curriculum** — Instead of learning from words first, the 932-neuron, 297,370-synapse 6-region connectome develops through six biological critical periods using strictly local plasticity (**zero global backpropagation**):
   - **Stage 1 — Sight Awakening (0–3m)**: Retinal + LGN color-opponent + V1 Gabor edge receptors self-organize visual cortex `V_IT` (`120 E + 12 I`).
   - **Stage 2 — Touch & Visuo-Tactile Binding (3–6m)**: Somatosensory cortex `S1_TOUCH` (`80 E + 8 I`) matures and binds with `V_IT` in the Multimodal Association Hub `MAC_HUB` (`160 E + 16 I`).
   - **Stage 3 — Taste, Smell & Oral Grounding (6–10m)**: Gustatory/olfactory cortex `GC_TASTE` (`80 E + 8 I`) grounds flavor, aroma, and edibility/hazard valence onto visuo-tactile engrams.
   - **Stage 4 — Auditory & Acoustic Grounding (10–14m)**: Auditory cortex `A1_SOUND` (`64 E + 6 I`) grounds crunch, splash, crackle, and harmonic acoustics.
   - **Stage 5 — Dual-Stream Language Explosion (14–24m+)**: Object nouns (`LANG_NOUN`: `36 E + 6 I`) bind to `MAC_HUB` engrams while sensory adjectives (`LANG_ATTR`: `28 E + 4 I`) bind directly to primary sensory cortices, enabling naming, word-to-imagery mental simulation, and zero-shot compositional phrase grounding.
   - **Stage 6 — NREM Sleep Replay & Consolidation**: Offline hippocampal replay reactivates episodic memories while Tononi–Cirelli synaptic downscaling (SHY) prunes cross-talk noise.

---

## Verified Scientific Benchmarks (120 Unseen Noisy Held-Out Views)

All spiking models run the identical 932-neuron connectome with matched training budget (1,440 experiences across 24 embodied concepts). Evaluated on 120 unseen noisy multimodal views (`variation=0.90, sensory_noise=0.04`):

| Model / Curriculum | 4-Sense → Word | Vision-Only → Word (Top-1 / Top-3) | Touch+Taste → Word | Word → Vision Imagery (Cos) | Word → Touch Imagery (Cos) | Strictly 1-at-a-Time? | Active Neurons | Synaptic Ops |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| **NeuroGenesis Developmental (Ours)** | **96.7%** | **56.7% / 74.2%** | **96.7%** | **0.847** | **0.919** | **YES (0 ties)** | **19.0%** | **49,561** |
| Simultaneous Flat SNN (No Critical Periods) | 66.7% | 5.0% / 16.7% | 69.2% | 0.811 | 0.858 | YES (0 ties) | 31.2% | 139,360 |
| Word-First SNN (Language Before Senses) | 81.7% | 6.7% / 15.0% | 74.2% | 0.809 | 0.846 | YES (0 ties) | 29.6% | 125,920 |
| Synchronous Dense ANN (Backprop MLP) | 100.0% | 25.8% / 65.8% | 77.5% | N/A | N/A | NO (all-at-once) | 100.0% | 106,720 |

### Additional Verified Findings
- **Emergent Cortical Latency Wave (Vision-Only)**: `vis_in` (`0.55 ms`) → `V_IT` (`5.02 ms`) → `MAC_HUB` (`9.60 ms`) → `S1_TOUCH` (`11.34 ms`) / `A1_SOUND` (`11.73 ms`) / `GC_TASTE` (`12.90 ms`) → `LANG_ATTR` (`11.42 ms`) → `LANG_NOUN` (`13.50 ms`).
- **Online Few-Shot Continual Learning (`orange`, `soup`, `glass` in 6 exposures each)**: **100%** accuracy on all 3 new concepts (4-Sense and Vision-Only, `0.851` Word→Vision cosine) with **91.7%–100.0%** retention of the 24 core concepts, vs **4.2%** retention for a fine-tuned Synchronous Dense ANN (catastrophic forgetting).
- **Zero-Shot Compositional Phrases**: `"cold sweet"` → `watermelon (100%)` (`temp=0.29, sweet=0.83`), `"hot bitter"` → `coffee (84%)`, `"hard loud"` → `bell (79%), coin, rock`, `"wet cold"` → `water (100%)`, `"sharp hazard"` → `cactus (68%), chili (32%)`.
- **Cortical Lesion Graceful Degradation**: Silencing **30%** of `V_IT + MAC_HUB` neurons retains **94.4%** 4-sense naming and **0.860** Word→Vision imagery cosine.
- **Engine Parity & Speed**: C++17 kernel matches the pure-Python reference engine bit-for-bit (`649/649` spikes, `exact_parity=True`) at **31.5×** speedup (`22.1 ms` vs `694.7 ms`).

---

## Quick Start

```bash
# Install editable package
pip install -e . --no-deps

# 1. Train all 6 developmental stages (saves checkpoints/stage_1.npz .. stage_6.npz)
python -m neurogenesis train --seed 42

# 2. Run 4-way scientific ablation & benchmark suite (saves results/benchmark_report.json & benchmarks.png)
python -m neurogenesis benchmark --views 5

# 3. Inspect asynchronous 1-at-a-time inference across developmental ages
python -m neurogenesis infer --concept apple --modalities vision --stage 1
python -m neurogenesis infer --concept apple --modalities vision --stage 6
python -m neurogenesis infer --words "cold sweet" --stage 6

# 4. Teach a brand-new unseen concept live (no retraining)
python -m neurogenesis teach --from-novel orange --exposures 6

# 5. Launch the FastAPI NeuroGenesis Brain Studio server
python -m neurogenesis serve --port 8000

# 6. Run automated test suite
pytest -v
```

---

## Project Architecture

```text
neurogenesis/
├── neurogenesis/
│   ├── engine/
│   │   ├── spiking_core.cpp     # C++17 continuous-time min-heap ALIF + STDP + SHY kernel
│   │   ├── network.py           # Python wrapper + bit-identical pure-Python heap fallback
│   │   └── encoders.py          # 96D Retina/LGN/V1 + Gaussian Touch/Taste/Sound spike encoders
│   ├── world/
│   │   └── sensory_world.py     # 24 core + 6 novel embodied concepts & procedural 24x24 renderer
│   ├── brain/
│   │   └── connectome.py        # 932-neuron 6-region developmental connectome & neurogenesis
│   ├── training/
│   │   └── curriculum.py        # Stages 1–6 curriculum + Word-First & Simultaneous ablations
│   ├── benchmarks/
│   │   └── evaluate.py          # 4-way ablation, phrases, continual learning, lesions & figures
│   ├── server/
│   │   └── app.py               # FastAPI REST backend serving live spike traces & studio UI
│   ├── export_web.py            # Offline pruned connectome bundle exporter
│   └── cli.py                   # Full CLI (`train`, `benchmark`, `infer`, `teach`, `sleep`, `serve`)
├── web/                         # Vanilla HTML/CSS/JS NeuroGenesis Brain Studio frontend
├── checkpoints/                 # Pre-trained checkpoints for Stages 1..6 + training_history.json
├── results/                     # benchmark_report.json, benchmarks.png, exported bundle
└── tests/                       # pytest unit, integration, and FastAPI endpoint tests
```
