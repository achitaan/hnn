> **History only.** These are notes from the first speed-up campaign (18 December). Its paths, branches and next steps no longer hold. The current state is in `AGENTS.md`, section 6.

# NeuroGenesis / NeuroGenesis-GPT — 5-Hour Optimization Campaign Handoff

**Repository:** https://github.com/achitaan/hnn (`main` at `bccafc1` prior to this handoff commit)  
**Local Repo:** `/home/antigravity/neurogenesis`  
**Worktrees:** `/home/antigravity/worktrees/` (`wt-kernel`, `wt-sensory`, `wt-attention`, `wt-architecture`)

---

## 1. Campaign Timeline & Status
- **Campaign window:** `start_epoch = 1797564931`, `deadline_epoch = 1797582931` (18,000s / 5 hours).
- **Last checked time:** `1797571312` (~1h 46m elapsed; ~3h 14m remaining at handoff time). Check `date -u +%s` on resume.
- **Completion rule:** Do **not** emit `<!-- GOAL_COMPLETE -->` until `date -u +%s >= 1797582751` (≥4h 57m elapsed) and final benchmarks, artifact updates, and `git push origin main` are complete.
- **Why paused:** Wave 2 subagent `Wave2 Architecture (wt-architecture)` (`487e7fedc794db0f17f2fac0fe14e3ce`) hit `resource_exhausted` (5-hour third-party quota limit).

---

## 2. Current Repository & Worktree State

### Main Repo (`/home/antigravity/neurogenesis`)
- **Branch:** `main`, clean and pushed to `origin/main`.
- **No background Python/C++ jobs** are currently running.

### Worktrees (`/home/antigravity/worktrees/`)
All 4 worktrees were reset to `bccafc1` on `exp/wave2-*` branches:
| Worktree | Branch | Status | Notes |
|---|---|---|---|
| `/home/antigravity/worktrees/wt-kernel` | `exp/wave2-kernel` | **Dirty** (`M neurogenesis/engine/encoders.py`) | Inspect/keep or finish kernel vectorization |
| `/home/antigravity/worktrees/wt-sensory` | `exp/wave2-sensory` | Clean at `bccafc1` | Ready to run Wave 2 sensory |
| `/home/antigravity/worktrees/wt-attention` | `exp/wave2-attention` | Clean at `bccafc1` | Ready to run Wave 2 attention |
| `/home/antigravity/worktrees/wt-architecture` | `exp/wave2-arch` | Clean at `bccafc1` | Stopped on quota error; ready to run Wave 2 arch |

---

## 3. Baseline vs. Wave 1 Merged Results
Reports are in `/home/antigravity/opt_campaign/reports/` (`wave1_merged.json`, `wave1_merged_stress.json`):

| Metric | Baseline (`0f76c8d` / `8cfb864`) | Wave 1 Merged (`bccafc1`) |
|---|---|---|
| `latency_ms_per_ep` | 366.3 ms | **17.95 ms** |
| `mean_ops_per_episode` | 1,213,987 | **57,254** |
| `mean_spikes_per_episode` | 5,402 | **906.7** |
| `entity_coref_acc` | 90.0% | **100.0%** |
| `grounded_sentence_acc` | 71.25% | **92.5%** |
| `hallucination_rate` | 23.75% | **6.25%** |
| `exact_match_acc` | 20.0% | **25.0%** |
| `sensory vision_naming_top1` | 56.67% | **96.67%** |
| `sensory touch_taste_naming_top1` | 96.67% | 92.5% *(needs recovery)* |
| `stress_benchmark` composite | 41.83 | **78.56** |
| `pytest` | — | **15/15 passed** |

> **Note:** `/home/antigravity/opt_campaign/state.json` has `"wave": 2`, but its `champion_commit` (`8cfb864`) and `champion_metrics` were not yet updated to `bccafc1` / `wave1_merged.json` — update those on the next merge.

**Known remaining Wave 1 failure cases (6 unseen items):**
- `te_0023`, `te_0056` (apple, listen) & `te_0051` (watermelon, listen): `crunchy and quiet` instead of `crunchy and loud`.
- `te_0041` (rock, look): `white` instead of `hard rough`.
- `te_0072` (pillow, touch): `hazard and soft` instead of `dry, soft`.
- `te_0078` (chocolate, taste): `crunchy and edible` instead of `bitter, sweet`.

---

## 4. Key Files & Tooling
- **Evaluator:** `/home/antigravity/opt_campaign/eval_candidate.py` — run with `--repo <path> [--retrain-sensory] [--retrain-gpt] [--eval-sensory] [--skip-tests] --out <json>`.
- **Core engine & encoders:** `neurogenesis/engine/spiking_core.cpp`, `neurogenesis/engine/encoders.py`, `neurogenesis/brain/connectome.py`.
- **Transformer & stress suite:** `neurogenesis/transformer/spiking_transformer.py`, `neurogenesis/transformer/stress_benchmark.py`.
- **Logs & UI artifact:** `OPTIMIZATION_LOG.md`, `results/optimization_history.json`, and `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/509384af-91d4-4f49-9656-20bf6aa5c564/neurogenesis_gpt_studio.html` (still has old pre-Wave-1 numbers; refresh at final consolidation).

---

## 5. Hard Guardrails & Environment Rules
- **Zero backprop**, `simultaneous_count == 0`, `strictly_sequential == True`, **Dale's Law `True`** on both sensory brain and cortex, **no `CONCEPT_SPECS` lookup at inference**.
- **Locked evaluators:** Do **not** alter `build_reasoning_datasets(seed=42)`, `_score_generation()` in `neurogenesis/transformer/benchmarks.py`, or `neurogenesis/benchmarks/evaluate.py`.
- **Exact C++/Python parity:** `tests/test_engine.py::test_cpp_python_exact_parity_and_strict_sequentiality` must pass.
- **Worktree `PYTHONPATH`:** Always pass `PYTHONPATH=/home/antigravity/worktrees/<wt>` when running Python or `pytest` in a worktree (the editable install points at `/home/antigravity/neurogenesis`).
- **C++ recompile after `.cpp` edits:**
  ```bash
  rm neurogenesis/engine/libspiking_core.so && g++ -O3 -march=native -funroll-loops -std=c++17 -shared -fPIC neurogenesis/engine/spiking_core.cpp -o neurogenesis/engine/libspiking_core.so
  ```
  (Never use `-ffast-math`.)
- **Git hygiene:** On `exp/wave*` branches, commit source/JSON/markdown only (never `.npz` or `.png`). Commit retrained `checkpoints/*.npz` and `results/*.png` on `main` only.

---

## 6. Immediate Next Steps on Resume
1. **Run Wave 2** across the 4 worktrees (`exp/wave2-{kernel,sensory,attention,arch}`), pushing each branch to `origin`:
   - **`wt-kernel`**: Inspect existing diff in `neurogenesis/engine/encoders.py`; vectorize `encode_to_asynchronous_spikes`, `build_external_spikes`, and `VisualRetinaEncoder`; reduce `perceive` overhead in `encode_scene_to_working_memory`; add C++ active-group fast-skip. Target `<9 ms/ep`.
   - **`wt-sensory`**: Recover `touch_taste_naming_top1` ≥97%, vision ≥97%, 4-sense ≥99%, `word_to_vision_cos` ≥0.90; add synaptic-tagging metaplastic consolidation in `NeuroGenesisBrain.teach_concept` for old-24 retention ≥92% on `stress_benchmark`.
   - **`wt-attention`**: Fix the 6 unseen failures (`te_0023`, `te_0056`, `te_0051`, `te_0041`, `te_0072`, `te_0078`) with seed-agnostic biophysical calibration; raise `exact_match_acc` ≥60%; add query-driven divisive shunting for multi-cue conjunction (≥90%); add GABAergic negation (`ParsedPrompt.negated_cues`, `Q_NEG`) + tests.
   - **`wt-architecture`**: Add Layer-2 relational cross-slot attention and multi-turn persistent working memory (`think_turn`, `reset_working_memory`) + tests and stress cases.
2. **Judge & merge Wave 2 into `main`**: Recompile `.so`, retrain checkpoints, verify `pytest -v` (100% pass), `eval_candidate.py --eval-sensory`, and `stress_benchmark`; update `state.json` (`champion_commit`, `champion_metrics`, `wave: 3`), `OPTIMIZATION_LOG.md`, and `results/optimization_history.json`; commit & `git push origin main`; reset worktrees to `exp/wave3-*`.
3. **Continue Waves 3..N+** until `date -u +%s >= 1797581731` (exact-match ≥85%, 0 hallucination, sleep-SHY SynOps pruning, 5-seed stability, noise/comparative robustness, sparsity Pareto `<6 ms/ep` / `<35k` ops, multi-turn/open-vocab polish).
4. **Final 20-minute consolidation** (`>= 1797581731` through `>= 1797582751`): Final retrain, full benchmark + stress reports, `results/optimization_progression.png`, Tab 4 UI verification via browser subagent, update `neurogenesis_gpt_studio.html` and `README.md`/`OPTIMIZATION_LOG.md`, `pytest -v`, final `git push origin main`, and conclude with `<!-- GOAL_COMPLETE -->`.
