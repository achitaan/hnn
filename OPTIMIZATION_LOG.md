# NeuroGenesis & NeuroGenesis-GPT — 5-Hour Parallel Optimization Log

This file records every wave of our continuous 5-hour multi-worktree parallel optimization campaign on `achitaan/hnn` (`--retrain-sensory`, `--retrain-gpt`, strict 1-neuron-at-a-time firing `simultaneous_count == 0`, strict Dale's Law, zero backprop, and untouched held-out benchmark evaluators).

## Baseline Champion (Commit `8cfb864`)
- **GPT 80 Held-Out Unseen Pairs**:
  - `entity_coref_acc`: **92.50%**
  - `attr_hit_rate`: **88.75%**
  - `grounded_sentence_acc`: **72.50%**
  - `exact_match_acc`: **26.25%**
  - `hallucination_rate`: **25.00%**
  - `latency_ms_per_ep`: **346.8 ms/ep** (`1,102,966` SynOps/ep, `4,978.4` spikes/ep, `14.72%` active neurons, `0` simultaneous spikes)
- **Stage-8 Online Continual Learning (`orange`, `soup`, `glass`, 6 exposures, 0 Transformer retraining)**:
  - `old_unseen_pair_entity_acc`: **91.25%** / `old_unseen_pair_grounded_acc`: **67.50%**
  - `novel_reasoning_entity_acc`: **95.83%** / `novel_reasoning_grounded_acc`: **37.50%**
- **Sensory Foundation Brain (120 Held-Out Noisy Trials)**:
  - `four_sense_naming_top1`: **96.67%**
  - `vision_naming_top1`: **56.67%** (canonical `66.7%`, `16/24`)
  - `vision_naming_top3`: **74.17%**
  - `touch_taste_naming_top1`: **96.67%**
  - `word_to_vision_cos`: **0.8474**, `word_to_touch_cos`: **0.9189**, `word_to_taste_cos`: **0.8669**, `word_to_sound_cos`: **0.9349**

---

## Wave Progression
*(Updated continuously after each 4-worktree parallel wave)*

## Wave 1 (merged)
Kernel+sensory+attention+arch merged. Latency 366.3 -> 17.95 ms/ep, ops 1.21M -> 57k, grounded 71.25% -> 92.5%, entity coref 90% -> 100%, vision top-1 56.7% -> 96.7%, hard-stress composite 41.8 -> 78.6. Branches: exp/wave1-{kernel,sensory,attention,arch}.

## Checkpoint retrained on the combined brain (2026-12-24)
All checkpoints retrained with `gpt-train --from-scratch`, seed 42, on the combined brain plus told words for sensed objects and descriptions of new objects. Old checkpoint against new, on the same code: hard-stress composite 87.7 -> 97.9, noisy raw senses 75% -> 95%, vision naming 93.3% -> 97.5%, touch-and-taste naming 94.2% -> 95.8%, grounded 98.8% -> 97.5%, hallucination 0% -> 2.5% (2 of 80), exact match 32.5% -> 97.5%.

## Checkpoint retrained with its memories kept (2026-12-24)
Same recipe (`gpt-train --from-scratch`, seed 42) and identical synapses; the files now also hold the brain's 72 stored episodes, so a loaded brain asks about new objects. Loaded old checkpoint against new: hard-stress composite 97.9 -> 98.5, noisy raw senses 95% -> 100%, hallucination 2.5% -> 0%, exact match 97.5% -> 98.75%, old objects kept after 6 new ones 100% -> 95.8% (1 of 24 answers), odd temperature noticed 87% -> 71% (the same brain before saving: 71%).

## Checkpoint raised with everything on (2026-12-24)
`gpt-train --everything`, seed 42: close-ups and films of busy rooms, sight learned from films, learned question words. The sensory brain has 1028 neurons (was 932) because of the direct path from eye to words. Old checkpoint against new: hard-stress composite 98.5 -> 98.4, old objects kept after 6 new ones 95.8% -> 100%, hallucination 0% -> 0%, vision naming 97.5% -> 99.2%, touch-and-taste naming 95.8% -> 94.2%, new objects in the continual-learning test 100% -> 95.8%.

## Checkpoint raised again with more memories (2026-12-24)
`gpt-train --everything`, seed 42. Hard-stress composite 98.4 -> 99.4; imagined touch, taste and sound from sight come to mind for all pictures again (82-87% before).
