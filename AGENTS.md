# AGENTS.md — NeuroGenesis & NeuroGenesis-GPT (`achitaan/hnn`)

Guidance for AI coding agents working on this repository.

---

## 1. Project Overview
This repository implements a biologically grounded, sensory-first, event-driven spiking neural system:
- **NeuroGenesis (`neurogenesis/brain/`)**: A 932-neuron multi-sensory spiking brain trained developmentally (vision → touch → taste → sound → words → sleep consolidation) using local plasticity (STDP, calcium-covariance LTD, homeostasis, NREM synaptic downscaling).
- **NeuroGenesis-GPT (`neurogenesis/transformer/`)**: A multi-column, 6-head **Spiking Cortical Transformer** built on top of the sensory brain, featuring dendritic coincidence attention, query-driven divisive shunting, GABAergic negation (`Q_NEG`), Layer-2 relational cross-slot attention (`REL_ATTN`), multi-turn persistent working memory (`think_turn` / `reset_working_memory`), and spike-driven autoregressive language generation.

---

## 2. Hard Biophysical & Evaluation Guardrails
Every change **must** preserve these invariants:
1. **Zero backpropagation**: No gradient descent, autograd, or global error backprop anywhere in training or inference. Use only local spiking plasticity (STDP, Hebbian/anti-Hebbian, homeostasis, sleep replay/SHY, metaplasticity).
2. **Strictly sequential, 1-neuron-at-a-time firing**: Every simulation run must satisfy `strictly_sequential == True` and `simultaneous_count == 0` (zero timestamp ties in the event-driven priority queue).
3. **Dale's Law**: Excitatory neurons only have non-negative outgoing weights (`>= 0`); inhibitory neurons only have non-positive outgoing weights (`<= 0`). Must hold on both the sensory brain and the transformer cortex.
4. **No label leakage at inference**: Never look up `CONCEPT_SPECS` (ground-truth concept metadata) during inference or decoding.
5. **Exact C++/Python kernel parity**: `tests/test_engine.py::test_cpp_python_exact_parity_and_strict_sequentiality` must always pass. Any math or skip-threshold change in `spiking_core.cpp` must be mirrored identically in `network.py`'s Python reference engine.
6. **Locked evaluators & benchmark datasets**: Do **not** weaken or modify:
   - `build_reasoning_datasets(seed=42)` (80 `test_unseen_pairs`, 24 `test_novel_continual`)
   - `_score_generation()` in `neurogenesis/transformer/benchmarks.py`
   - `neurogenesis/benchmarks/evaluate.py`

---

## 3. Repository Layout
- `neurogenesis/engine/` — Event-driven LIF + STDP engine:
  - `spiking_core.cpp` + compiled `libspiking_core.so` (C++17 hierarchical timing wheel + 4-ary heap, CSR group-run fast-skip).
  - `network.py` — `EventDrivenSpikingNetwork` wrapper, ctypes bridge, and exact Python reference simulator.
  - `encoders.py` — `VisualRetinaEncoder` (96-receptor), asynchronous spike encoders, external spike builders.
- `neurogenesis/brain/` — `connectome.py` (`NeuroGenesisBrain`, sensory modalities, developmental stages, sleep consolidation, `teach_concept`).
- `neurogenesis/brain/exploration.py` — `Explorer`: notices unfamiliar objects by comparing two takes of a thing with remembered episodes, chooses what to sense next, and learns from that one experience.
- `neurogenesis/brain/gaze.py` — Finds the object in a large picture or film (patches of like colour, movement) and cuts out what the centre of gaze sees. Used by `NeuroGenesisBrain.look` when `seeks_objects=True`.
- `neurogenesis/benchmarks/sight_benchmark.py` — Naming from hard pictures (`SceneWorld`): moved, resized, turned, half covered, busy background. Same seeds as `fair_benchmark`.
- `neurogenesis/benchmarks/scaling_benchmark.py` — Naming, imagining, noticing, size and speed while one brain learns 300 objects one after the other. Same seeds as `fair_benchmark`.
- `neurogenesis/transformer/whole_brain_benchmark.py` — One brain with every improvement, tested on every skill, in plain pictures and busy rooms. Same seeds as `fair_benchmark`.
- `neurogenesis/world/room_world.py` — `RoomWorld`: the everyday objects in the hard pictures of `SceneWorld`.
- `neurogenesis/transformer/asking_benchmark.py` — Does the brain ask about objects it was never taught, and learn the answer? Same seeds as `fair_benchmark`.
- `neurogenesis/benchmarks/exploration_benchmark.py` — Curious choice against random experiences and fixed lesson plans, with equal numbers of experiences. Same seeds as `fair_benchmark`.
- `neurogenesis/transformer/` —
  - `spiking_transformer.py` — `SpikingCorticalTransformer` (working memory, 6-head attention, GABAergic negation, Layer-2 relational routing, Thought FFN, LM generation, multi-turn API).
  - `episodes.py` — `ParsedPrompt`, `parse_prompt`, `ReasoningEpisode`, `build_reasoning_datasets`.
  - `benchmarks.py` — 80-episode unseen-pair evaluator and Stage-8 continual-learning benchmark.
  - `stress_benchmark.py` — Hard stress suite (3/4-entity WM, multi-cue conjunction, noisy raw sensory, adversarial swaps, 6-novel continual + old-24 retention, GABAergic negation, relational cross-slot, multi-turn WM, multi-seed stability).
  - `fair_benchmark.py` — Fresh held-out questions on several brains trained from scratch, with the same questions asked before and after learning 6 new objects, plus descriptions of object/action pairs withheld from training (`old_untold`). Tune on `DEV_SEEDS`; use `FINAL_SEEDS` (`--final`) only to report a finished change.
  - `noisy_senses_benchmark.py` — Noun-free questions answered from degraded raw senses (noise, missing senses, half-hidden objects), plus objects never taught and familiar objects at an odd temperature. Same seeds as `fair_benchmark`.
  - `word_learning.py` — Sentences said while an object is pointed at, for learning what the words of a question mean (`gpt-train --learned-attention`), and matching test questions about object pairs never seen in training.
- `neurogenesis/world/` — Synthetic multi-sensory concept stimuli.
- `neurogenesis/training/` — Developmental & GPT training pipelines.
- `neurogenesis/server/` & `web/` — FastAPI server and interactive Brain / Spiking GPT Studio UI.
- `tests/` — Pytest suite (`test_engine.py`, `test_brain.py`, `test_transformer.py`, `test_api.py`, `test_stress_benchmark.py`, `test_relational_and_multiturn.py`, `test_told_descriptions.py`, `test_combined_brain.py`).
- `checkpoints/` — Trained `.npz` weights and training history JSONs (committed on `main` only).
- `results/` — Benchmark JSONs and PNG plots (committed on `main` only).
- `OPTIMIZATION_LOG.md` & `HANDOFF.md` — Campaign progression ledger and resume notes.

---

## 4. Build, Train, Test, and Benchmark Commands

### Recompile C++17 Spiking Kernel (required after any `spiking_core.cpp` edit)
```bash
rm -f neurogenesis/engine/libspiking_core.so && \
g++ -O3 -march=native -funroll-loops -std=c++17 -shared -fPIC \
  neurogenesis/engine/spiking_core.cpp -o neurogenesis/engine/libspiking_core.so
```
**Never use `-ffast-math`** (it breaks exact C++/Python floating-point spike parity).

### Run Tests
```bash
pytest -v
```
*(Note: `tests/test_brain.py` and `tests/test_transformer.py` load `checkpoints/*.npz`; retrain checkpoints on `main` after architectural or plasticity changes.)*

### Train Checkpoints
```bash
python3 -m neurogenesis train       # Sensory brain (Stages 1-6)
python3 -m neurogenesis gpt-train   # Spiking Cortical Transformer (Stages 6-7)
python3 -m neurogenesis gpt-train --everything   # one new brain with every improvement, senses included (3 min); makes the committed checkpoint
```

### Run Benchmarks
```bash
python3 -m neurogenesis benchmark
python3 -m neurogenesis gpt-benchmark
python3 -m neurogenesis.transformer.stress_benchmark
python3 -m neurogenesis.transformer.fair_benchmark           # tuning seeds
python3 -m neurogenesis.transformer.fair_benchmark --several-views  # new objects shown from 6 angles
python3 -m neurogenesis.transformer.fair_benchmark --size 2  # sensory brain grown to double size
python3 -m neurogenesis.transformer.noisy_senses_benchmark
python3 -m neurogenesis.benchmarks.exploration_benchmark --world big   # or original
python3 -m neurogenesis.transformer.asking_benchmark
python3 -m neurogenesis.benchmarks.sight_benchmark           # about 15 min on 4 cores
python3 -m neurogenesis.benchmarks.scaling_benchmark          # 24 to 300 objects; about 6 min on 4 cores
python3 -m neurogenesis.transformer.whole_brain_benchmark    # one brain, every skill; about 25 min on 4 cores
```

---

## 5. Git Worktree & Experiment Branch Workflow
When running parallel optimization tracks in `git worktree`s (e.g., `/home/antigravity/worktrees/wt-{kernel,sensory,attention,architecture}`):
- **Always set `PYTHONPATH=<worktree_path>`** for every `python3` and `pytest` invocation inside a worktree, because the global editable install points at the main repository.
- **Experiment branches (`exp/wave*`)**: Commit **only** source code, tests, JSON reports, and markdown — **never** commit `.npz` checkpoints or `.png` plots on experiment branches.
- **Merging to `main`**:
  1. Merge verified experiment branches onto `main`.
  2. Recompile `neurogenesis/engine/libspiking_core.so` if `spiking_core.cpp` changed.
  3. Retrain `checkpoints/*.npz` (`neurogenesis train` and `neurogenesis gpt-train`).
  4. Verify `pytest -v` (100% pass), `gpt-benchmark`, and `stress_benchmark`.
  5. Update `OPTIMIZATION_LOG.md` and `results/optimization_history.json`, commit, and `git push origin main`.
- **Backward-compatible cortex additions**: Append new cortical populations/projections strictly at the end of `_build_transformer_cortex()` so earlier checkpoints remain index-compatible when loaded.

---

## 6. Current State & Open Optimization Targets
As of Wave 2 (`main` commit `591e962`):
- **80-episode unseen pairs**: `100.0%` entity coreference, `100.0%` grounded sentence accuracy, `0.0%` hallucination, `61.25%` exact match, `8.18 ms/ep` (down from `366.3 ms/ep` baseline), `0` simultaneous spikes, Dale's Law `True`, `20/20` tests passing. Individual failures of this set were used as tuning targets, so it no longer measures generalisation; use `fair_benchmark` for that.
- **Fair benchmark (8 final seeds, `results/fair_final_size{1,2}.json`)**: `86.1%` correct descriptions at size 1, `87.0%` at size 2 (within noise). Growing the sensory brain to size 2 raises vision-only naming from `91.5%` to `95.2%`, and after 6 new objects are taught from `82.4%` to `87.4%`.
- **Everything combined (8 final seeds, `results/fair_final_combined_*.json`, `results/noisy_senses_final_combined.json`)**: the pieces below add up, and none hurts another clearly. Against the growth and look-alike changes alone at size 1: descriptions `89.6%` to `98.8%` (mostly recall of what was told), never-told ones `84.2%` to `85.0%` (within noise), noisy unnamed objects `62.8%` to `90.8%`, very noisy `24.8%` to `85.4%`, old names from sight after 6 new objects `87.4%` to `94.9%`. Leaving pieces out one at a time (`results/combined_leave_one_out_dev.json`, dev seeds) shows that sight naming of new objects needs the slower sight map, and noisy senses need imagining. The slower sight map costs about 1 point of recognition with very noisy senses. The per-feature figures below were each measured on their own.
- **Told words for sensed objects (`results/noisy_senses_final_told.json`, before: `noisy_senses_final_combined.json`)**: an unnamed object recognised by sensing it now recalls what the brain was told, unless `_perceive_with_memory` finds a sensation surprising. On the 8 final seeds correct descriptions rise from `90.8%` to `98.0%` with noisy senses and `85.4%` to `91.0%` with very noisy ones. **That gain is recall too**: for object/action pairs withheld from training they stay at `83.2%` (noisy, dev seeds). Noticing an odd temperature is unchanged.
- **Committed checkpoint**: made by `gpt-train --from-scratch` (seed 42) on this code, so its told memory is filled. Against the Wave 1 checkpoint run on the same code, `stress_benchmark` goes from `87.7` to `97.9` (`results/stress_retrained_checkpoint.json`), its noisy-senses part from 15 to 19 of 20, and noticing an odd temperature from about `62%` to `82%`. Seeds 1 and 2 both score `97.6`. On the 80 locked episodes exact match goes from `32.5%` to `97.5%` (recall), but hallucinations go from 0 to 2 of 80. Relearning only the cortex on the old senses does not help noisy senses.
- **Committed checkpoint keeps its memories**: retrained the same way, its synapses are identical to those of the previous checkpoint, but it now also contains its 72 stored episodes, so it asks about new objects and behaves as it did straight after training. Loaded from disk, against the previous one: `stress_benchmark` `97.9` to `98.5`, hallucinations on the 80 locked episodes 2 to 0. Noticing an odd temperature goes from `87%` to `71%` (432 trials): the higher figure, like the `82%` above, came from a loaded brain without memories, and the previous brain also scores `71%` before saving.
- **Told-description memory** (`TOLD_CONJ`, `ORDER_ATTR*`): the cortex remembers the words it heard for an object and action, and otherwise speaks from the senses in the word order usual for that action. On the 8 final seeds (`results/fair_final_told_memory.json`, before: `fair_final_before_told_memory.json`) correct descriptions go from `89.6%` to `98.3%` and exact wording from `54.1%` to `96.0%`. **That gain is recall**: training describes nearly every object/action pair, so use the `old_untold` and `new_after` rows to judge describing from the senses. There, correct descriptions stay at `84.2%` and `81.4%`, and exact wording rises from `44.8%` to `48.6%` (`old_untold`) and `40.6%` to `47.6%` (`new_after`). Checkpoints trained before this change load with an empty memory; retrain the cortex to fill it.
- **Noisy senses (8 final seeds, `results/noisy_senses_final{_before,}.json`)**: unnamed objects are recognised by imagining each known object and comparing (`_recognise`), and memory cleans up the percept except where a sensation is surprising (`_perceive_with_memory`). Correct descriptions rose from `62.8%` to `88.6%` with noisy senses. The comparison is computed on learned receptor patterns, not by extra spiking neurons.
- **Object choice, learned or wired (8 final seeds, `results/fair_final_learned_attention.json`, `results/fair_final_wired.json`)**: averaged over 7 kinds of question, `95.4%` learned from every word heard, `98.1%` hand-wired. The learned version also learns act words ("bite", "listen to", "safe") from seeing the act: `99.4%`, and `100%` in sentences phrased in ways lessons never use. Known weakness: one of the eight brains took "other" to mean "next to" (`48%`). Still written by hand in the learned version: the names of objects, and how word meanings combine (`_understand`).
- **Query volleys must not repeat within about 4 ms**: two of them add up in the coincidence neurons (`tau_m` 8-10 ms, threshold 1.42) and fire them with no match in memory. That was silencing every object on "the red not soft one".
- **New objects can be described as they are met**: `teach_concept_online(..., descriptions=["it feels cold and hard"])`, or `hear_description` later. One hearing is enough. The fair benchmark describes each new object for half of its actions (`--silent-new` turns this off, and matches how the earlier `fair_final_*` files were measured). On the final seeds of the combined brain (`results/fair_final_{described,undescribed}_new.json`) told descriptions go from `80.6%` to `95.1%` correct (`new_told`). **That gain is recall**: untold ones stay at `86.1%` (`new_untold`). The original 24 are unaffected. The words are also recalled when the new object is only sensed, without its name.
- **"Forgetting" is mostly crowding**: at size 1, brains taught all 30 objects from the start name the original 24 about as well as brains taught 6 of them later.
- **Many look-alikes (`BigWorld`)**: fast learning in the senses' input maps (`*_in->*`) merges similar objects, so those rates are kept low, and `balance_noun_inputs()` evens out each noun's input after sleep and after teaching. With 60 invented objects (seeds 1001-1004, size 1), naming rises from `76.4%` to `95.6%` from all senses, `64.8%` to `88.1%` from touch and taste, and `38.3%` to `46.2%` from sight alone, which is still weak. On the original world (`results/fair_final_lookalikes_size{1,2}.json`), correct descriptions rise from `86.1%` to `89.6%` at size 1; touch-and-taste naming after 6 new objects slips from `89.7%` to `87.0%`. The older `fair_final_*` files predate this change.
- **Sight in a rich world**: `SIGHT_PLASTICITY` spreads a fixed amount of change in `vis_in->V_IT` over all known objects, so more objects means a slower map. With 60 invented objects (seeds 1001-1004), naming from sight alone rises from `54.2%` to `62.0%` at size 1 and `64.2%` to `75.0%` at size 2. After 6 new objects (`results/fair_final_slow_sight_size{1,2}.json`), size 2 names the new ones from sight `87.0%` of the time, up from `65.1%`. Descriptions are unchanged within noise.
- **Naming from active senses (`results/fair_final_active_senses_size{1,2}.json`)**: imagined senses no longer vote on an object's name, and word neurons add up a fixed amount of evidence over a longer time (`_naming_gains`). After 6 new objects are taught at size 1, naming the original 24 rises from `87.4%` to `93.6%` from sight and from `87.0%` to `93.4%` from touch and taste. At size 2, contradictions when describing the *new* objects rose from `13.9%` to `16.5%`. That was single answers flipping, not the naming change: on dev seeds 1-8 they are `15.8%` before and `16.0%` after, and the naming change alone leaves every description identical. Tried without gain: rehearsing old memories between or after lessons, correcting only misnamed memories, raising the new word's threshold, gentler or shorter lessons.
- **Several views (`--several-views`, `results/fair_final_several_views_size{1,2}.json`)**: teaching each new object with 6 different looks instead of one repeated look raises naming of new objects from sight from `65.1%` to `76.0%` at size 2 (`67.7%` to `72.4%` at size 1, within noise), with no clear change for the original 24. With 12 or 24 looks, new names gain more but old ones slip from touch and taste.
- **Recognising by memory in speech (8 final seeds, `results/noisy_senses_final_remembered.json`, before: `noisy_senses_final_imagined.json`)**: an unnamed object is now looked up among stored episodes (`Explorer.closest`, one take is enough) instead of among imagined ones, whose pictures are blurry. Right name from one grainy look (`noisy_sight_only`) rises from `43.3%` to `99.5%`, and with all senses very noisy from `96.6%` to `99.1%`; descriptions with very noisy senses stay at `91%`. The lookup is computed on stored episodes, not by spiking neurons. Brains missing memories of any object still imagine (`_recognise`).
- **Saying what is surprising**: an odd temperature was always noticed but lost to stronger ordinary words, or to "hazard", which is concluded from the heat. Qualities far stronger than remembered are now said first, felt ones before judgements. Mentioning an odd temperature rises from `75.0%` to `100%` (same files), and for the committed checkpoint from `71%` to `100%`. This replaces the figures given for it above.
- **Asking about new objects (8 final seeds, `results/asking_final.json`)**: given two takes of an unnamed object (`raw_stimuli={0: {..., "again": {...}}}`), the brain says "i do not know this . what is it ?" for `98.7%` of new objects, clear or noisy, and for `0.1%` (clear) to `4.3%` (noisy) of known ones; with very noisy senses `17.2%`. `hear_answer("it is a soup . it feels hot and wet .")` teaches it from what it sensed. After one answer it gives the right name `96.5%` of the time with clear senses and `90.8%` with noisy ones. The question is a set phrase, not generated by the language cortex. With a single take it never asks.
- **Exploring (8 final seeds, `results/exploration_final_{big,original}.json`)**: with every known object and 11 new ones around (invented world), 66 self-chosen experiences teach the word neurons to name `89.6%` of new objects from all senses, against `28.0%` for random ones, `44.7%` for the best fixed plan and `71.0%` for random ones among new objects only. In the original world (6 new, 36 experiences): `68.8%`, `5.9%`, `22.2%`, `52.4%`.
- **Saying names learned by exploring**: names that only the sensory brain has picked up are linked to spoken words the next time the brain speaks (`_can_say`, `_learn_to_say`); before, it said `<NEW_0>`. After 36 self-chosen experiences in the original world (8 final seeds, one clear look), it says the right name for `100%` of new and old objects. There are six spare words for names outside the built-in vocabulary.
- **Old names from sight**: learning 11 new objects this way lowers the word neurons' naming of the old 24 from sight from `87.8%` to `81.8%` (`75.7%` before each lesson was limited to the word that is heard). The rest is crowding: on dev seeds a brain raised with all 35 objects names the 24 `77%` of the time, and rehearsal or sleep did not beat that. `Explorer.name`, which recalls what each thing looked like from two glances, stays at `96-98%`. It is computed on stored episodes, not by spiking neurons.
- **Noticing new objects** needs two takes: with one, any fixed threshold calls every known object new once the senses are noisy. It also needs stored episodes, which checkpoints now contain.
- **Hard pictures (8 final seeds, `results/sight_final.json`)**: 30 invented objects moved, resized, turned, half covered and on a busy background (`SceneWorld`). Guessing names `3.3%`, pixel comparison with 60 stored looks per object `5.3%`, the default brain `3.2%`. A brain made with `NeuroGenesisBrain(eye_to_words=True, seeks_objects=True)` names `68.4%` from five-frame films and `38.2%` from still pictures (`98.3%` with all senses, before: `93.4%`), and 6 new objects taught from 6 films each `54.2%` and `30.4%`. **Both parts are needed** (dev seeds, `results/sight_ablation_dev.json`): from films, seeking alone gives `12.8%`; from stills, the eye path alone `6.2%`. **It is worse on easy pictures**: `67.1%` against `76.1%` for the default brain raised on them, while pixels alone reach `98.8%`. (Superseded in part by the next entry.)
- **Objects learned from films (8 final seeds, `results/sight_final_learned.json`; PR 11 as it was: `sight_final.json`)**: while growing up on films, the brain counts which general cues (`gaze.CUES`: size, outline, shading, ...) go with moving and which with standing still, and uses that to choose where to look. Naming from hard still pictures rises from `38.2%` to `61.8%`; films stay level (`68.4%` to `67.0%`, within noise). The figures above for a loss on easy pictures no longer hold: raised on them, the new sight names `95.2%` against `76.1%` for the old one, and on `BigWorld`'s ready-centred pictures `98.0%` against `82.2%` (new objects `95.4%` against `62.5%`). Six new objects in hard pictures: `44.6%` from stills (was `30.4%`), `47.9%` from films (was `54.2%`, within noise).
- **The new sight is now the default** for new brains. On the fair and noisy-senses benchmarks (dev seeds) every description score is identical with either sight; only naming from sight changes, for the better (`results/fair_final_new_sight.json`).
- **Plain pictures won back (8 final seeds, `results/whole_brain_final_more_memories.json`)**: the losses described in the next item came mostly from keeping 3 memories per object, too few for things that look different each time. Brains with the direct path from eye to words now keep 12 (`memories_per_word`; sleep still replays the newest 3). They are also curious earlier (`CURIOUS_ABOVE_PICTURED`), imagine the other senses through the word that sight found (`NAMED_TO_SENSES`), and recall a named object by its most typical memory. Question words now evoke the meaning with the strongest synapse; before, a shorter axon could win. Right object by sight on plain pictures `92.6%` to `99.0%`, busy films `64.1%` to `66.8%`, new objects explored alone `76.8%` to `94.9%`. Still lower than the old sight: "the red not soft one" `89.5%` (`95.9%`), very noisy senses `96.4%` (`99.1%`), new objects named after one answer `90.8%` (`96.5%`).
- **One brain with everything on (8 final seeds, `results/whole_brain_final.json`)**: `gpt-train --everything` raises it on one third close-ups and two thirds films of busy rooms (`RoomWorld`, the everyday objects it can speak about), with learned question words. The same brain does every test. Against a brain with the old sight and wired words ("separate"): right object by sight in busy films `4.7%` to `64.1%`, busy stills `4.7%` to `54.0%`; with all senses known objects in busy films are no longer taken for new (`83.6%` to `0.1%`). **The price is on plain pictures**: right object by sight `99.7%` to `92.6%`, very noisy senses `99.1%` to `95.2%`, "the red not soft one" `95.9%` to `88.2%`, new objects learned by exploring alone `96.2%` to `76.8%` (varies widely between brains). Never-told descriptions do not improve (`85.0%` to `82.6%`).
- **One way of looking**: close-ups (24x24) are now cut out, centred and turned upright like everything else (`gaze.on_bare_ground`), and speech looks at each thing once (`_look_at`). Without this, a brain raised in busy rooms named `54%` of close-ups (one dev seed). Raised on `BigWorld`'s centred pictures (`results/sight_final_one_look.json`, before: `sight_final_learned.json`): grainy ones `26.7%` to `94.6%`, clear ones `98.0%` to `95.4%`, new objects `95.4%` to `91.7%`; which way up a thing stands no longer helps to tell it apart.
- **One way of recognising**: `Explorer.closest` weighs a word's average picture (`PICTURE_SHARE`) against single memories, for speech, asking and curiosity alike. Curiosity has its own, lower threshold (`CURIOUS_ABOVE`): lower still meets every new object but spreads practice too thin for the word neurons.
- **Hundreds of objects (8 final seeds, `results/scaling_final.json`)**: a brain raised with 24 invented objects is taught 276 more, six looks each, never seeing earlier ones again. "Before" is the previous brain given room for all words from birth (as it was, it stopped at 12 new words). At 300 objects it names `74.0%` from sight, `0.0%` from touch and taste, `94.4%` from all senses and `74.9%` from noisy ones; now `90.4%`, `100%`, `100%` and `99.9%` (sight `84.8%` before `_tune_eye`, see the next item). The 24 oldest are still named from sight `93.1%` of the time (`74.1%`). Two changes did it:
  - `senses_to_words`: touch, taste and sound have the direct path to the word neurons that sight had. A word's synapses from the receptors hold the average of what it felt like, and only hearing that word changes them. The sensory cortices answer with about five neurons, too few to tell hundreds of things apart. Read backwards (`NeuroGenesisBrain.recall`), the same synapses tell what a named thing feels like: right for `99.2%` of 300 words (`3.2%`).
  - Word neurons grow 12 at a time (`_grow_word_neurons`), at 493 synapses per word. Those beyond the first 12 new ones connect to the receptors only; teaching them leaves cortex and hub as they are, so later objects no longer wear out the early ones there. The brain goes from 1172 to 1700 neurons and 315k to 445k synapses.
  - A lesson takes about 40 to 50 ms at any number of objects. Naming from all senses takes 8 ms with 24 and 22 ms with 300, mostly the push to speak that every word neuron gets.
  - `EYE_TO_WORD_DRIVE` went from 0.8 to 0.6: with hundreds of words the best ones fired before the look was over (`70.7%` against `81.7%` from sight at 300 objects, 4 dev seeds). Looking up the average picture as numbers gives `88.0%`; some invented objects look the same.
  - A sense not yet met with a word counts as slightly more than usual (`UNMET_SHARE`); counting it as nothing made half-known things lose to well-known look-alikes. After 66 self-chosen experiences (8 final seeds, `results/exploration_final_big_{before_direct_senses,direct_senses}.json`) new objects are named from all senses `94.1%` of the time (`84.5%`), after 33 `82.0%` (`51.5%`). At 1.35 instead of 1.2 noisy old objects suffer.
  - `whole_brain_benchmark` gives the same scores with and without this, to the last digit (8 final seeds before PR 12 kept 12 memories per object, 2 dev seeds after): speech recognises things through memories and average pictures, not through these word neurons.
- **Many objects in films of busy rooms (8 final seeds, `results/scaling_final_busy_films.json`, made with `scaling_benchmark --hard --brains after` on the code before and after)**: sight alone goes from `69.7%` to `82.3%` of 24 objects, `54.2%` to `70.7%` of 60 and `43.2%` to `61.3%` of 100; all senses together `99.5%` or more. Three changes did it:
  - `_tune_eye`: the brain learns how looks at the same thing vary (`look_spread`, a covariance between receptors shared by all words) and discounts that when words compete, a linear discriminant put into the excitatory and inhibitory synapses from the eye. The averages themselves are now kept in `looks_like`, not in the synapses. The inverse is computed in one step, not by spiking neurons. About 10 points at 100 objects (4 dev seeds). Until 200 looks have been compared, and in older checkpoints, naming works as before.
  - Finer patches (`FINE_EDGE`): a candidate covering the object well (overlap above 0.7) exists in 87% of films instead of 80%.
  - `glimpses`: the eyes follow the object through the film, and the receptors report the average over the frames. About 3 points. Only the words get the average: the cortex learns from the first glimpse alone. Fed averages, it learned to choose objects by their qualities about a point worse (12 extra dev brains).
  - What still goes wrong (dev seeds): even with the object cut out perfectly, 6 looks per object name only about 80% of 100; the rest is lost by flawed cut-outs, in learning and in naming. Sharper movement estimates, letting the heard word guide the eyes while learning, weighing several candidates together and averaging the cut-outs as pictures gave nothing or made it worse.
  - Something half covered on an otherwise bare ground is named only about 26% of the time (dev seeds, the same before): whatever stands out there is taken for one thing, cover included.
  - Speech and curiosity use it too: `Explorer.closest` compares by `likeness` once `eye_is_tuned`, with constants of its own (`TUNED_PICTURE_SHARE`, `TUNED_PICTURE_ERROR`, `CURIOUS_ABOVE_TUNED`, set on 4 dev seeds). Without the allowed error, very grainy looks at known things seemed new (`56.9%` of them on final seeds, which is how it was found). Being unlike the average of only a few looks counts for less.
  - Whole brain (8 final seeds, `results/whole_brain_final_tuned_eye.json` against `whole_brain_final_more_memories.json`): right object by sight in busy films `66.8%` to `76.6%`, in busy stills `57.6%` to `61.2%`. Choosing with "not" `96.4%` to `95.5%`, with two qualities `97.1%` to `96.8%`, with a quality and "not" `89.5%` to `86.0%` (one brain learned that kind badly, `45%`; the other seven average `91.9%`). New objects explored alone hardly change (`94.9%` to `93.4%`, in busy films `74.7%` to `74.2%`); both vary widely between brains, and an earlier `83.9%` there did not last.
  - Exploring (`results/exploration_final_big_tuned_eye.json`): new objects named from all senses after 66 experiences `94.1%` to `98.9%`. By clear sight alone new objects are noticed less often (`84.8%` to `80.0%`) and known ones less often mistaken for new (`1.6%` to `0.5%`); with very noisy sight `82.7%` to `77.1%` and `23.7%` to `28.0%`.
  - Limits: speech still has room for 36 objects and six new spoken names, and says so when asked for more. Words that grew later do not wake the cortex when heard, so qualities like "hot" are not brought to mind by the name alone, only by sensing the thing. Up to 12 memories per object are kept as pictures; with 300 objects they take several times more room than the synapses (about 13 MB against 4 MB). The invented senses of touch, taste and sound are easy to tell apart (24 numbers with little noise).
- **What limits hard pictures**: splitting a picture into patches, pairing them, and the list of cues are fixed rules (`gaze.py`), computed on the picture rather than by spiking neurons, and assume objects of one or two flat colours.
- **High-priority next targets** (see `HANDOFF.md` for full details):
  1. **Sensory recovery & metaplasticity**: Raise `touch_taste_naming_top1` back to `>=97%` (from `92.5%`), `word_to_vision_cos >= 0.90`, and add synaptic-tagging consolidation in `NeuroGenesisBrain.teach_concept` so old-24 retention on `stress_benchmark` reaches `>=92%`.
  2. **Exact-match & multi-seed stability**: Push `exact_match_acc` toward `>=85%` and verify 5-seed stability (`[42, 7, 101, 202, 999]`).
  3. **Sparsity / SynOps Pareto**: Reduce active neuron fraction (`<10%`), spikes/episode (`<650`), and SynOps (`<35k`) via sleep-SHY pruning and kernel refinements.
