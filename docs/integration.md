# Experiments recovered from earlier branches

The starting point was [main at bbf9b65](https://github.com/achitaan/hnn/commit/bbf9b65). The heads of [#25](https://github.com/achitaan/hnn/pull/25) (grammar), [#30](https://github.com/achitaan/hnn/pull/30) (photos) and [#32](https://github.com/achitaan/hnn/pull/32) (hearing) were already ancestors of that commit. The other branches had changes that had never reached main, even where earlier versions of the same experiments had landed.

## What came across

| PR and head at review | What to review |
|---|---|
| [#20](https://github.com/achitaan/hnn/pull/20) `6d01df4` | Acting on new verbs, tests, earlier event scores and four records of test use. Only the final experiment files were carried over. The verb table on main is unchanged. |
| [#21](https://github.com/achitaan/hnn/pull/21) `33f04a6` | Fourth grounding and conversation reports. The earlier `grounding_final.json` is still available. |
| [#23](https://github.com/achitaan/hnn/pull/23) `a5b97fc` | Two missing records of shared test use. |
| [#27](https://github.com/achitaan/hnn/pull/27) `20ddb41` | Finding word boundaries in continuous speech. The circuit now connects only adjacent candidates. See [the measurements and data requirements](early-experiments.md). |
| [#31](https://github.com/achitaan/hnn/pull/31) `0e4ede0` | Next-word prediction in books, tests and historical scores. [The book report](../results/book_reader_final.json) has a distinct name so the library's report survives. A seventh record of test use belongs to this reader. |
| [#34](https://github.com/achitaan/hnn/pull/34) `5b0973a` | The local learning experiment for negation and relations is opt-in. The JAX/Optax comparison, changes to default routing and old scores stay on that branch for separate review. |
| [#35](https://github.com/achitaan/hnn/pull/35) `7d71cf0` | The remaining notes on grammatical agreement and restoring the sentence circuit are in [AGENTS.md](../AGENTS.md). |
| [#59](https://github.com/achitaan/hnn/pull/59) `83ddb53` | Sentence and listener capacity experiments. The wider listener now receives scene context. Reports distinguish training budgets and record paired comparisons for matching seeds. |

The [test usage log](../results/language_test_final_uses.jsonl) includes runs against two different versions of the locked test. Compare runs only when the lock and scoring procedure match. All recovered final scores are historical. The new experiments use development seeds and practice material.

## Reproducing the checks

Run these commands from a checkout with the development dependencies installed. Save new checkpoints separately from the reference ones.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_engine.py tests/test_shared.py tests/test_paired_home.py
python -m neurogenesis.against_llm.paired_home
python -m neurogenesis.transformer.stress_benchmark --out /tmp/hnn-stress.json
```

The [Qwen analysis](against_qwen.md) uses saved marks. A single unpaired baseline can no longer be silently repeated to produce a confidence interval. The photo loader checks image IDs across cached splits. In an offline fixture, changing training sizes and reusing the original cache put training images into the fresh set. This test does not establish overlap in historical COCO runs.

### Native and reference engines

Run `python -m pytest -qs tests/test_engine.py -k across_seeds` with the native library available. For seeds 1–1,000, two copies of the same small network received identical randomly chosen sensory inputs for 60 ms with learning enabled. All 40,618 spike IDs and timestamps matched exactly, with zero ties. Both networks satisfied Dale’s law. The largest absolute difference in a synaptic weight was 5.96 × 10⁻⁸. Only 7 of 1,000 final weight arrays were identical. C++ uses single precision for several intermediate operations where Python uses double precision. This check covers one short run per network.

### Learning what words do

```bash
python -m pytest -q tests/test_operations.py
python -m neurogenesis.transformer.operations_benchmark --workers 2 --out /tmp/operations-dev.json
python -m neurogenesis --checkpoint-dir /tmp/hnn-operations gpt-train --everything --learned-operations
```

The last command explicitly enables learning from pointing. The same command without `--learned-operations` retains the existing list of effects. For a question like “the one left of the one left of the hot one”, the experimental rule works backward through the words, combining changes to a map of objects. The updates are local. The map calculation runs in NumPy and selects a position for spiking attention. The kinds of changes and the order in which they apply are hand-written.

Conversation and causal reasoning can select a target before the question reaches attention. Those choices now take priority. A regression test asks whether fire is hot in a scene containing fire and ice. Applying the old branch directly selected ice. Each withheld-combination trial also gets its own copy of the learned weights.

### Reading and capacity

```bash
python -m neurogenesis.reading.benchmark --workers 1 --out /tmp/books-dev.json
python -m neurogenesis.language.size_benchmark --sizes 1 2 --heard 100000 --workers 2 --out /tmp/grammar-dev.json
```

Both commands fetch their corpora on first use. See [the paired book-reader results](book_reader.md) for the two-seed rerun and the effect on rankings. The book reader allows inhibition from the preceding prediction to decay before the next one. Its probability calibration excludes positions reserved for unknown words and the start of a sentence.

In the [offline instruction experiment](../results/instruction_sizes_practice.json), four seeds each learned word classes from 2,000 commands. With 500 versus 2,000 of those commands for learning order, accuracy on 285 adjacent swaps rose from 95.4% to 98.2% at the default size (+2.81 points, paired 95% interval +2.02 to +3.60). The larger circuit reached 97.5% (−0.61 points against default, −1.32 to +0.09). A trigram model reached 98.6%. This test measures word order in short commands. Reproduce it with `python -m neurogenesis.language.instruction_sizes --out /tmp/instructions.json`.

The historical grammar trials used four practice seeds. Increasing exposure from 100,000 to 300,000 utterances changed accuracy by +0.82 percentage points at the default size (95% paired interval −0.54 to +2.18) and +1.67 points at five times the requested capacity (−0.79 to +4.14). Both intervals include zero. The earlier [listener trial](../results/gist_sizes_practice.json) used a previous version of the listener. These results do not justify changing the default sizes.
