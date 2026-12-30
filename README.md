# NeuroGenesis — Developmental Event-Driven Spiking Brain

NeuroGenesis learns to connect sights, touch, taste, sound and words. It can describe objects, answer questions about a scene and learn new names from examples. The larger `Mind` adds conversation, memory, planning and tool use in a simulated home.

The spiking networks learn locally, without backpropagation. A C++17 event queue processes individual spike arrivals in continuous time. Neurons have adaptive thresholds and refractory periods. Axonal delays are positive, and each neuron keeps the same sign for its outgoing connections. There is a [Python reference engine](neurogenesis/engine/network.py) for checking the [native implementation](neurogenesis/engine/spiking_core.cpp).

## Checkpoints in this checkout

| Model | Neurons | Synapses | Measurement |
|---|---:|---:|---|
| [Sensory brain](results/benchmark_report.json) | 1,028 | 304,378 | Named 120 of 120 views with four senses and 119 of 120 with vision alone. |
| [Speech model including the senses](results/gpt_benchmark_report.json) | 3,413 | 366,918 | Grounded answers on 80 of 80 unseen object pairs, with 79 exact sentence matches. |

The object tests use a small simulated world. These results measure specific tasks with a limited vocabulary. `gpt-train --everything` trains a new model with a larger sensory circuit. See [the integration checks](docs/integration.md) for the training comparison, controls for position bias and tests on development data. See [Quick Start](#quick-start) to use the supplied checkpoints.

[CPU benchmarks](docs/engine-performance.md) cover the C++ event queue, vectorized weight updates and [running independent networks on several CPU cores](docs/engine-performance.md#running-independent-networks-in-python). A single network still fires one neuron at a time.

[CPU and GPU experiments](docs/propagation-performance.md) compare sparse multiplication and ordered spike delivery. Large speech practice batches can skip unchanged weights. The simulator still runs on the CPU and needs no CUDA installation.

## Sensory curriculum

The original model had 932 neurons and 297,370 synapses. The six stages introduce one sense at a time, then words and sleep.

- **Stage 1 — Sight Awakening (0–3m)**: Retinal + LGN color-opponent + V1 Gabor edge receptors self-organize visual cortex `V_IT` (`120 E + 12 I`).
- **Stage 2 — Touch & Visuo-Tactile Binding (3–6m)**: Somatosensory cortex `S1_TOUCH` (`80 E + 8 I`) matures and binds with `V_IT` in the Multimodal Association Hub `MAC_HUB` (`160 E + 16 I`).
- **Stage 3 — Taste, Smell & Oral Grounding (6–10m)**: Gustatory/olfactory cortex `GC_TASTE` (`80 E + 8 I`) grounds flavor, aroma, and edibility/hazard valence onto visuo-tactile engrams.
- **Stage 4 — Auditory & Acoustic Grounding (10–14m)**: Auditory cortex `A1_SOUND` (`64 E + 6 I`) grounds crunch, splash, crackle, and harmonic acoustics.
- **Stage 5 — Dual-Stream Language Explosion (14–24m+)**: Object nouns (`LANG_NOUN`: `36 E + 6 I`) bind to `MAC_HUB` engrams while sensory adjectives (`LANG_ATTR`: `28 E + 4 I`) bind directly to primary sensory cortices, enabling naming, word-to-imagery mental simulation, and zero-shot compositional phrase grounding.
- **Stage 6 — NREM Sleep Replay & Consolidation**: Offline hippocampal replay reactivates episodic memories while Tononi–Cirelli synaptic downscaling (SHY) prunes cross-talk noise.

---

The measurements below describe the original sensory and speech models. For the current joined brain, see [the architecture and learning rules](docs/math.md), [the Qwen comparison](docs/against_qwen.md), and [the experiments recovered from earlier branches](docs/integration.md).

## Original sensory benchmarks on 120 noisy views

All three spiking models used the same 932-neuron architecture and training budget of 1,440 experiences with 24 objects. The test used 120 new multimodal views with `variation=0.90` and `sensory_noise=0.04`.

| Model / Curriculum | 4-Sense → Word | Vision-Only → Word (Top-1 / Top-3) | Touch+Taste → Word | Word → Vision Imagery (Cos) | Word → Touch Imagery (Cos) | Strictly 1-at-a-Time? | Active Neurons | Synaptic Ops |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| **NeuroGenesis Developmental (Ours)** | **96.7%** | **56.7% / 74.2%** | **96.7%** | **0.847** | **0.919** | **YES (0 ties)** | **19.0%** | **49,561** |
| Simultaneous Flat SNN (No Critical Periods) | 66.7% | 5.0% / 16.7% | 69.2% | 0.811 | 0.858 | YES (0 ties) | 31.2% | 139,360 |
| Word-First SNN (Language Before Senses) | 81.7% | 6.7% / 15.0% | 74.2% | 0.809 | 0.846 | YES (0 ties) | 29.6% | 125,920 |
| Synchronous Dense ANN (Backprop MLP) | 100.0% | 25.8% / 65.8% | 77.5% | N/A | N/A | NO (all-at-once) | 100.0% | 106,720 |

### Other findings from the original experiment
- **Emergent Cortical Latency Wave (Vision-Only)**: `vis_in` (`0.55 ms`) → `V_IT` (`5.02 ms`) → `MAC_HUB` (`9.60 ms`) → `S1_TOUCH` (`11.34 ms`) / `A1_SOUND` (`11.73 ms`) / `GC_TASTE` (`12.90 ms`) → `LANG_ATTR` (`11.42 ms`) → `LANG_NOUN` (`13.50 ms`).
- **Online Few-Shot Continual Learning (`orange`, `soup`, `glass` in 6 exposures each)**: **100%** accuracy on all 3 new concepts (4-Sense and Vision-Only, `0.851` Word→Vision cosine) with **91.7%–100.0%** retention of the 24 core concepts, vs **4.2%** retention for a fine-tuned Synchronous Dense ANN (catastrophic forgetting).
- **Zero-Shot Compositional Phrases**: `"cold sweet"` → `watermelon (100%)` (`temp=0.29, sweet=0.83`), `"hot bitter"` → `coffee (84%)`, `"hard loud"` → `bell (79%), coin, rock`, `"wet cold"` → `water (100%)`, `"sharp hazard"` → `cactus (68%), chili (32%)`.
- **Cortical Lesion Graceful Degradation**: Silencing **30%** of `V_IT + MAC_HUB` neurons retains **94.4%** 4-sense naming and **0.860** Word→Vision imagery cosine.
- **Engine Parity & Speed**: C++17 and Python produced matching neuron IDs and spike times within the benchmark tolerance (`649/649` spikes, `exact_parity=True`) at **31.5×** speedup (`22.1 ms` vs `694.7 ms`).

---

## Original NeuroGenesis-GPT speech experiment

The first speech model combined the 932-neuron sensory brain with a spiking cortex for a total of 2,443 neurons and 335,738 synapses. The components below describe that version.

- **Prefrontal Working-Memory Columns (`WM_SLOT_0..3`)** + **Hippocampal Time Cells (`TIME_CELL_0..3`)**: Holds up to 4 grounded multimodal objects in working memory with lateral cross-slot sensory contrast normalization (automatically resolving implicit relative physics such as *"red apple next to hot coffee → bite the cold one"* or *"apple next to ice → bite the warmer one"*).
- **Layer 1 — 6-Head Spike-Driven Dendritic Self-Attention + TRN Sparse Softmax**: Parallel Visual, Tactile, Taste, Acoustic, Hippocampal Position, and Action heads compute `Q·K` via biophysical NMDA supralinear coincidence thresholds (`theta = 1.42`) while Topographic Thalamic Reticular Nucleus (`TRN_INH_0..3`) lateral cross-slot inhibition selects the winning memory slot **one spike at a time**.
- **Layer 2 — System-2 Action-Conditioned Thought FFN (`ACTION_MOD_GATE → THOUGHT_FFN`)**: Simulates action-specific sensory consequences (`bite → taste/crunch`, `touch → temp/hardness/sharpness`, `listen → sound`, `safe? → hazard/edible`) learned purely via local STDP before speaking.
- **Layer 3 — Autoregressive Causal Language Generator (`LM_PLAN_HID → LM_OUT`, 132 tokens)**: Generates grounded sentences token-by-token via Broca syntactic-category abstraction and local causal STDP until `<EOS>`.
- **Stage 8 Online Adult Neurogenesis + CLS Episodic Recall**: Teaches unseen concepts (`orange`, `soup`, `glass`) in **6 exposures with 0 Transformer retraining**, immediately enabling zero-shot multi-step coreference reasoning without catastrophic forgetting.

### Original speech benchmarks on 80 unseen object pairs

| Architecture | Entity Coref (Unseen Pairs) | Sensory Attr Hit | Grounded Sentence | Hallucination Rate | Continual Old → New (`orange, soup, glass`) | Strictly 1-at-a-Time? | Active Neurons |
|---|---:|---:|---:|---:|---:|:---:|---:|
| **NeuroGenesis-GPT (spiking)** | **92.5%** | **88.8%** | **72.5%** | **25.0%** | **91.2% → 95.8%** (6-shot, 0 BP) | **YES (0 ties)** | **14.7%** |
| Word-First Spiking GPT (No Stages 1–4) | 61.3% | 28.7% | 2.5% | 91.2% | — | YES (0 ties) | 14.1% |
| Multimodal Mini-GPT (2L 4H, Backprop + AdamW) | 58.8% | 62.5% | 48.8% | 37.5% | 0.0% → 77.8% (forgetting) | NO (sync) | 100.0% |
| Text-Only Mini-GPT (2L 4H, Backprop + AdamW) | 55.0% | 57.5% | 46.2% | 38.8% | 0.0% → 50.0% (forgetting) | NO (sync) | 100.0% |

---

## Quick Start

The checkout and Python package include small datasets for language, pictures and household instructions. See the [data sources and notices](neurogenesis/DATA_SOURCES.md).

```bash
# From this checkout, install the package and the plotting and test dependencies.
# Use Python 3.10+ and g++ with C++17 support for the native engine.
python -m pip install -e ".[dev]"

# Try the included checkpoints immediately.
# Optional training and benchmarking commands follow below.
python -m neurogenesis gpt-think --prompt "I see a red apple next to hot coffee. I bite the cold one."
python -m neurogenesis gpt-think --prompt "I see a cactus next to a pillow. I touch the sharp one."

# Hold a conversation: it follows what is around, counts, knows who did what to whom, understands "are the
# apples cold ?", answers in its own sentences, and learns from
# "in other words , ..." and overnight ("good night"). Tell it what somebody did ("i broke a cup ."), and correct
# it when it says that wrongly ("no , i broke a cup ."). Ask "tell me everything ." or "what happened ?" for the whole story
python -m neurogenesis gpt-talk
# The first time it also listens to real speech to children in the background, to find out how words are used (29 MB, 2.5 minutes; --no-listen skips it)

# Optionally let it look up unfamiliar words in the bundled WordNet dictionary.
python -m neurogenesis gpt-talk --dictionary

# Optional training from scratch in a separate directory.
# The first two commands train and score the six sensory stages.
run=$(mktemp -d)
python -m neurogenesis --checkpoint-dir "$run/senses" train --seed 42
python -m neurogenesis --checkpoint-dir "$run/senses" --results-dir "$run/scores" benchmark --views 5

# --everything includes learned attention, which gpt-talk needs.
# It raises the senses again with close-ups and films.
python -m neurogenesis --checkpoint-dir "$run/gpt" gpt-train --everything --seed 42
python -m neurogenesis --checkpoint-dir "$run/gpt" --results-dir "$run/scores" gpt-benchmark --seed 42
python -m neurogenesis --checkpoint-dir "$run/gpt" gpt-talk --memory "$run/talk.npz"

# Train the experimental word operations separately. Use fresh conversation memory
# so gpt-talk loads this checkpoint even if you already have a saved conversation.
python -m neurogenesis --checkpoint-dir /tmp/hnn-operations gpt-train --everything --learned-operations
python -m neurogenesis --checkpoint-dir /tmp/hnn-operations gpt-talk --memory /tmp/hnn-operations/talk.npz

# Type a sentence and hear how wrong each word sounds to a brain that listened to real speech (6 minutes of listening first)
python -m neurogenesis grammar

# Teach a fresh word store 5,000 real words, then look some up
python -m neurogenesis words lemon elefant "yellow citrus fruit"

# Hear it tell, in sentences it builds itself, what it senses and does
python -m neurogenesis gpt-speak apple*2 coffee bell

# The same brain with every skill: it also foresees events, gives reasons, uses tools, fetches things and keeps a notebook,
# learns from corrections, and picks up words that are said in passing
python -m neurogenesis gpt-talk --every-skill --memory talks/every_skill.npz --notebook talks/notes.json --save

# With an offline encyclopedia: what it does not know it looks up, says where it read it, and still knows it days later
# (needs `pip install -e ".[library]"`)
python -m neurogenesis gpt-talk --every-skill --library --memory talks/every_skill.npz --save

# Watch a brain that knows words but no grammar learn to speak from a parent ("you goed ? yes , you went .")
python -m neurogenesis gpt-parent

# Optional hearing setup. The corpus needs curl and gzip, downloads about 36 GB,
# and keeps about 2 GB of recordings plus the transcripts and trained weights.
python -m pip install -e ".[speech]"
git clone --depth 1 https://github.com/UIUCLearningLanguageLab/AOCHILDES.git /tmp/neurogenesis_speech/AOCHILDES
OPENBLAS_NUM_THREADS=1 python -m neurogenesis.hearing.corpus
OPENBLAS_NUM_THREADS=1 python -m neurogenesis.hearing.benchmark --workers 1 --seeds 1 --conversations 0

# Hear one spoken word per recording with the ear trained above.
python -m neurogenesis hear one.wav two.wav

# Let recorded voices say the words you type, or use _ for each word you say into the microphone.
python -m neurogenesis gpt-talk --voices
python -m neurogenesis gpt-talk --ear /tmp/neurogenesis_speech/ears/ear_1.npz

# 4. Stage 8 Online Continual Teaching + Zero-Shot Reasoning (no Transformer retraining!)
python -m neurogenesis gpt-teach --word soup --exposures 6 --prompt "I see soup next to ice. I taste the hot one."

# 5. Launch the FastAPI NeuroGenesis Brain Studio server (all 4 tabs incl. Spiking GPT)
python -m neurogenesis serve --port 8000

# Save an offline snapshot of the sensory checkpoint and its JSON bundle.
python -m neurogenesis export-web --out /tmp/hnn-snapshot.html

# 6. Run full automated test suite (80 minutes one after the other; see AGENTS.md section 4 for running it in parallel)
pytest -v
```

---

## How it works, and how it compares

- [The math inside the brain](docs/math.md): the calculations, its attention and how it learns, with a worked example and sources.
- [The brain against Qwen](docs/against_qwen.md): the same questions put to the brain and to much larger language models.
- [Research](docs/research/README.md): what was read, planned and tried, what did not help, pitfalls, data sources, and how to make the trained files again.

---

## Project Architecture

```text
neurogenesis/
├── neurogenesis/
│   ├── engine/
│   │   ├── spiking_core.cpp          # C++17 timing wheel and heap for ALIF, STDP and sleep
│   │   ├── network.py                # Python wrapper + pure-Python heap reference engine
│   │   ├── batch.py                  # Independent copies with one learning history each
│   │   └── encoders.py               # 96D Retina/LGN/V1 + Gaussian Touch/Taste/Sound spike encoders
│   ├── world/
│   │   └── sensory_world.py          # 24 core + 6 novel embodied concepts & procedural 24x24 renderer
│   ├── brain/
│   │   └── connectome.py             # Developmental connectome and new neurons
│   ├── transformer/
│   │   ├── episodes.py               # Embodied multi-step sequence, coreference & parser dataset
│   │   ├── spiking_transformer.py    # 2,443-neuron 6-head NeuroGenesis-GPT Spiking Transformer
│   │   ├── gpt_baseline.py           # Matched 2-layer 4-head CausalMiniGPT (NumPy backprop+AdamW)
│   │   ├── curriculum.py             # Stages 1–8 developmental pretraining & Word-First ablation
│   │   └── benchmarks.py             # 4-way GPT ablation, continual reasoning & 4-panel figure
│   ├── training/
│   │   └── curriculum.py             # Stages 1–6 curriculum + Word-First & Simultaneous ablations
│   ├── benchmarks/
│   │   └── evaluate.py               # 4-way ablation, phrases, continual learning, lesions & figures
│   ├── server/
│   │   └── app.py                    # FastAPI REST backend (/api/* + /api/gpt/*) & Studio UI
│   ├── export_web.py                 # Offline pruned connectome bundle exporter
│   └── cli.py                        # CLI (`train`, `benchmark`, `infer`, `gpt-train`, `gpt-think`, `gpt-teach`, `serve`)
├── benchmarks/                       # Native and CUDA experiments using synthetic inputs
├── web/                              # 4-Tab NeuroGenesis Brain Studio frontend (incl. Spiking GPT Lab)
├── checkpoints/                      # Pre-trained checkpoints (Stages 1..6 + gpt_stage_6/7/latest)
├── results/                          # benchmark_report.json, benchmarks.png, gpt_benchmark_report.json, gpt_benchmarks.png
└── tests/                            # Unit, integration, benchmark and FastAPI tests
```

