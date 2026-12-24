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
- `neurogenesis/conversation/` — Holding a conversation (`gpt-talk`):
  - `sorting.py` — `Sorter`, a separate spiking circuit that sorts any number of cues into a few kinds and learns only from mistakes.
  - `lessons.py` — sentences with what they want and the part each word plays. `held_out_wordings.py` — test wordings: DEV for tuning, FINAL only for reporting. Never copy either into the lessons.
  - `conversation.py` — `Listener` (learned: what is wanted, which word does what) and `Conversation` (fixed rules: what to do about it).
  - `benchmark.py` — ten-turn conversations in unheard wordings. Same seeds as `fair_benchmark`.
- `neurogenesis/speaking/` — Building sentences word by word (`gpt-speak`, and the replies of `gpt-talk`):
  - `meaning.py` — `Message`: what is meant, without words. `lessons.py` — what a grown-up says about it; `withheld` kinds of message are kept out to test for composition.
  - `speaker.py` — `Speaker`: a `Sorter` that chooses the next word, ending, thing or quality; learned by listening. `narrator.py` — `Narrator` (fixed rules: what is worth saying about what is sensed) and `learn_to_speak`.
  - `judge.py` — strict English grammar that reads sentences back, for scoring only. **Never use it in lessons or while speaking.**
  - `benchmark.py` — grammar, meaning and truth, in fresh scenes and in conversation. Same seeds as `fair_benchmark`.
  - `real_speech.py` — learning to build sentences from real speech to children instead of the lessons' grammar: `Reader` (fixed rules: what an utterance means, from the kinds of words of `WordKinds`) and `RealSpeaker` (learned: order, little words, endings). `real_benchmark.py` — says unheard real utterances again and describes made-up scenes, against a trigram model with search. Same seeds as `fair_benchmark`.
- `neurogenesis/language/` — Learning from real speech:
  - `childes.py` — downloads speech to children (AO-CHILDES, to listen to) and speech with linguists' tags (UD English-CHILDES, only for scoring) to `~/.cache/neurogenesis`. Neither may be committed.
  - `word_kinds.py` — `WordKinds`, a separate spiking circuit that finds kinds of words from the common words around them, and places new words. `Listener` uses it to hear a word no lesson had as the known word used most alike.
  - `benchmark.py` — agreement with the tags, new words, and k-means for comparison. Same seeds as `fair_benchmark`.
- `neurogenesis/world/` — Synthetic multi-sensory concept stimuli.
- `neurogenesis/training/` — Developmental & GPT training pipelines.
- `neurogenesis/server/` & `web/` — FastAPI server and interactive Brain / Spiking GPT Studio UI.
- `tests/` — Pytest suite (`test_engine.py`, `test_brain.py`, `test_transformer.py`, `test_api.py`, `test_stress_benchmark.py`, `test_relational_and_multiturn.py`, `test_told_descriptions.py`, `test_combined_brain.py`, `test_conversation.py`, `test_word_kinds.py`, `test_speaking.py`, `test_real_speech.py`).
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
python3 -m neurogenesis.conversation.benchmark               # raises brains first (3 min each, kept in /tmp), then about 1 min
python3 -m neurogenesis.speaking.benchmark                   # same brains, then about 3 min per brain; install link-grammar for a second opinion
python3 -m neurogenesis.speaking.real_benchmark              # learned from real speech; about 30 min per brain and speaker, 1.6 GB each (--workers)
python3 -m neurogenesis.conversation.benchmark --usage       # conversations with and without kinds of words
python3 -m neurogenesis.language.benchmark                   # kinds of words, about 4 min on 4 cores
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
- **Saying names learned by exploring**: names that only the sensory brain has picked up are linked to spoken words the next time the brain speaks (`_can_say`, `_learn_to_say`); before, it said `<NEW_0>`. After 36 self-chosen experiences in the original world (8 final seeds, one clear look), it says the right name for `100%` of new and old objects. There are six spare words for names outside the built-in vocabulary, and more grow when those are used up.
- **Old names from sight**: learning 11 new objects this way lowers the word neurons' naming of the old 24 from sight from `87.8%` to `81.8%` (`75.7%` before each lesson was limited to the word that is heard). The rest is crowding: on dev seeds a brain raised with all 35 objects names the 24 `77%` of the time, and rehearsal or sleep did not beat that. `Explorer.name`, which recalls what each thing looked like from two glances, stays at `96-98%`. It is computed on stored episodes, not by spiking neurons.
- **Noticing new objects** needs two takes: with one, any fixed threshold calls every known object new once the senses are noisy. It also needs stored episodes, which checkpoints now contain.
- **Hard pictures (8 final seeds, `results/sight_final.json`)**: 30 invented objects moved, resized, turned, half covered and on a busy background (`SceneWorld`). Guessing names `3.3%`, pixel comparison with 60 stored looks per object `5.3%`, the default brain `3.2%`. A brain made with `NeuroGenesisBrain(eye_to_words=True, seeks_objects=True)` names `68.4%` from five-frame films and `38.2%` from still pictures (`98.3%` with all senses, before: `93.4%`), and 6 new objects taught from 6 films each `54.2%` and `30.4%`. **Both parts are needed** (dev seeds, `results/sight_ablation_dev.json`): from films, seeking alone gives `12.8%`; from stills, the eye path alone `6.2%`. **It is worse on easy pictures**: `67.1%` against `76.1%` for the default brain raised on them, while pixels alone reach `98.8%`. (Superseded in part by the next entry.)
- **Objects learned from films (8 final seeds, `results/sight_final_learned.json`; PR 11 as it was: `sight_final.json`)**: while growing up on films, the brain counts which general cues (`gaze.CUES`: size, outline, shading, ...) go with moving and which with standing still, and uses that to choose where to look. Naming from hard still pictures rises from `38.2%` to `61.8%`; films stay level (`68.4%` to `67.0%`, within noise). The figures above for a loss on easy pictures no longer hold: raised on them, the new sight names `95.2%` against `76.1%` for the old one, and on `BigWorld`'s ready-centred pictures `98.0%` against `82.2%` (new objects `95.4%` against `62.5%`). Six new objects in hard pictures: `44.6%` from stills (was `30.4%`), `47.9%` from films (was `54.2%`, within noise).
- **The new sight is now the default** for new brains. On the fair and noisy-senses benchmarks (dev seeds) every description score is identical with either sight; only naming from sight changes, for the better (`results/fair_final_new_sight.json`).
- **One brain with everything on (8 final seeds, `results/whole_brain_final.json`)**: `gpt-train --everything` raises it on one third close-ups and two thirds films of busy rooms (`RoomWorld`, the everyday objects it can speak about), with learned question words. The same brain does every test. Against a brain with the old sight and wired words ("separate"): right object by sight in busy films `4.7%` to `64.1%`, busy stills `4.7%` to `54.0%`; with all senses known objects in busy films are no longer taken for new (`83.6%` to `0.1%`). **The price is on plain pictures**: right object by sight `99.7%` to `92.6%`, very noisy senses `99.1%` to `95.2%`, "the red not soft one" `95.9%` to `88.2%`, new objects learned by exploring alone `96.2%` to `76.8%` (varies widely between brains). Never-told descriptions do not improve (`85.0%` to `82.6%`).
- **One way of looking**: close-ups (24x24) are now cut out, centred and turned upright like everything else (`gaze.on_bare_ground`), and speech looks at each thing once (`_look_at`). Without this, a brain raised in busy rooms named `54%` of close-ups (one dev seed). Raised on `BigWorld`'s centred pictures (`results/sight_final_one_look.json`, before: `sight_final_learned.json`): grainy ones `26.7%` to `94.6%`, clear ones `98.0%` to `95.4%`, new objects `95.4%` to `91.7%`; which way up a thing stands no longer helps to tell it apart.
- **One way of recognising**: `Explorer.closest` weighs a word's average picture (`PICTURE_SHARE`) against single memories, for speech, asking and curiosity alike. Curiosity has its own, lower threshold (`CURIOUS_ABOVE`): lower still meets every new object but spreads practice too thin for the word neurons.
- **Conversations (8 final seeds, `results/conversation_final.json`)**: in ten-turn conversations whose wordings no lesson uses, `84.2%` of turns are right, against `24.0%` for the same brain without the lessons (`think_turn`, which can only describe a thing and never say yes or no). `20%` of conversations have no mistake at all. In the wordings of the lessons it is `96.7%`, and in the DEV wordings that were used for tuning `97.8%`, so what is missing is variety in the lessons. Weakest: "what of the bell ?" after another question (`35%`) and things leaving (`54%`). All earlier skills measured there stay as they were. These wordings were used twice (the first run gave `84.0%`, then a fix for "is the coffee glimmy ?", found by a unit test, gave `84.2%`). They are now SECOND, for tuning.
- **More varied lessons (8 final seeds, one run on a fresh FINAL set)**: 530 sentence forms instead of 146, and readings that the words cannot support are ruled out (`Listener._may_want`: nothing leaves in a sentence without a thing). Turns right `85.2%` to `90.7%` (`results/conversation_final_fewer_lessons.json`, `results/conversation_final_varied.json`), flawless conversations `24.8%` to `40.4%`, the same question about another thing `55.6%` to `75.4%`, things leaving `58.4%` to `85.3%`. **Not better**: new words being explained (`69.1%` to `70.0%`) and then used (`41.5%` to `47.2%`), although on SECOND, used for tuning, they reached `100%`. In lesson wordings the same question about another thing went from `86.6%` to `80.4%`. Twice as many lessons did not help. FINAL has now been used: tune further only with a new set.
- **Its own sentences (8 final seeds, one run, `results/speaking_final.json`)**: `learn_to_speak` hears 8,000 sentences together with what is meant and learns to choose each next word, ending, thing or quality. About new scenes sensed clearly, `98.3%` of its sentences are well formed by the strict `judge` (`99.3%` by link-grammar) and `95.8%` true, in about 90 sentence shapes per brain; the set phrases are true `93.0%` of the time in 6 shapes. The two do not say the same things, so compare truth loosely. Very noisy senses: `89.2%` true against `84.7%`. **Kinds of message kept out of the lessons** (any two features were heard together, never all): `88.7%` well formed, `77.5%` say what was meant; swapping words into the most similar lesson gives `15.4%`. With names that never came up: `91.7%`, mostly failing on "a" against "some". In conversation it is level with the set phrases (`90.5%` against `90.7%` of turns); describing falls from `94.6%` to `92.5%`, on the tuning brain looked into because `_score_generation` calls sentences of five words ("the mint looks green .") ungrammatical.
- **Shared language test with its own sentences** (`results/language_test_final_own_sentences.json`, final items as they were at commit d93be60, taken once): overall `70.1%`, speaking `98.7%`. PR 14's set phrases also score `98.7%` on speaking (final items as revised since), so that test does not tell the two apart.
- **What is learned and what is fixed in speaking**: learned are word order, articles, agreement, tense, negation, endings and which words need which. Fixed are what is worth saying (`Narrator`), spelling (`spell`), how many of a thing there are (given, not counted from the picture), and that meaning comes ready-made in features such as "not" and "before", in lessons too. The lessons come from a hand-written grammar (`GrownUp`), not from real speech, so no sentence type outside it can come out.
- **What is learned and what is fixed there**: what a sentence wants, which word does what, word meanings and the reply sentences are learned by local plasticity, from lessons that state the kind of sentence and the part of each word. Fixed are what to do for each kind, how yes and no are decided, that a yes-or-no question has exactly one quality in question, and the phrases `what does X mean ?`, `okay , X means Y .` and `i do not understand .`.
- **Vocabulary without a limit**: `NeuroGenesisBrain.grow_vocabulary` and `SpikingCorticalTransformer.grow` add word neurons when all are taken. `EventDrivenSpikingNetwork.inherit` keeps every older neuron, synapse and delay, so old answers are identical. Networks are rebuilt in the same steps on loading (`growths`), since new random synapses depend on the sizes. After 40 new names the brain says all 40 (invented objects, all senses) and still picks the right old object `97.1%` of the time (before: `97.8%`).
- **Kinds of words from real speech (8 final seeds, `results/word_kinds_final.json`, `results/word_kinds_conversation_final.json`)**: after 4.3 million words said to children, without labels, `87.0%` of the words in speech from four other families are in a kind that agrees with the linguists' tags on thing, action, quality or other (`76.4%` averaged over the four). k-means on the same remembered uses gets `85.7%`, one answer for everything `64.4%`, one tag per word at best `90.9%`. Words left out of what was heard are placed right `57.6%` of the time after 1 use, `68.5%` after 3, `78.1%` after 10; always saying "thing" gets `63.4%`, so one use is not enough. In conversations in wordings full of words no lesson had (FRESH), hearing such a word as the known one used most alike raises turns right from `90.2%` to `92.7%` (better in 8 of 8 brains) and flawless conversations from `39.2%` to `52.1%`. In wordings with few such words it changes nothing (practice, 4 seeds). **It costs** understanding on the shared language test (`57.8%` to `55.2%`, overall `70.1%` to `69.4%`, worse in 8 of 8 brains): "all of them" falls from `61%` to `31%`, because a little word that does matter is taken for one that does not. So it is off unless asked for (`gpt-talk --listen`). Giving the lessons themselves the kinds of the words as extra cues did not help (3 tuning seeds, tried with an earlier version of the kinds). FRESH has been used: tune further only with a new set.
- **What limits hard pictures**: splitting a picture into patches, pairing them, and the list of cues are fixed rules (`gaze.py`), computed on the picture rather than by spiking neurons, and assume objects of one or two flat colours.
- **High-priority next targets** (see `HANDOFF.md` for full details):
  1. **Sensory recovery & metaplasticity**: Raise `touch_taste_naming_top1` back to `>=97%` (from `92.5%`), `word_to_vision_cos >= 0.90`, and add synaptic-tagging consolidation in `NeuroGenesisBrain.teach_concept` so old-24 retention on `stress_benchmark` reaches `>=92%`.
  2. **Exact-match & multi-seed stability**: Push `exact_match_acc` toward `>=85%` and verify 5-seed stability (`[42, 7, 101, 202, 999]`).
  3. **Sparsity / SynOps Pareto**: Reduce active neuron fraction (`<10%`), spikes/episode (`<650`), and SynOps (`<35k`) via sleep-SHY pruning and kernel refinements.
