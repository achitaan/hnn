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
| [#34](https://github.com/achitaan/hnn/pull/34) `5b0973a` | Learning negation and relations from pointing is opt-in. The [historical comparison](research/against_a_transformer.md) with an ordinary transformer came through #64. Only the separate comparison needs JAX and Optax. |
| [#35](https://github.com/achitaan/hnn/pull/35) `7d71cf0` | The remaining notes on grammatical agreement and restoring the sentence circuit are in [AGENTS.md](../AGENTS.md). |
| [#59](https://github.com/achitaan/hnn/pull/59) `83ddb53` | Sentence and listener capacity experiments. The wider listener now receives scene context. Reports distinguish training budgets and record paired comparisons for matching seeds. |
| [#64](https://github.com/achitaan/hnn/pull/64) `1d3a4db` | Follow-up questions, optional WordNet lookup, earlier comparisons, [research notes](research/README.md) and [archives](../research/README.md). The scripts are preserved as text. The archive of scored replies omits intermediate model reasoning. |

The [test usage log](../results/language_test_final_uses.jsonl) has 43 distinct records. Four came from #20, two from #23, one from #31 and one from the dictionary work in #64. Two versions of the locked test are represented. Compare runs only when the lock and scoring procedure match. All recovered final scores are historical. The new experiments use development seeds and practice material.

Of 71 remote branch heads at review, 58 were ancestors of the starting commit and another ten were included by ancestry in this integration. Three have separate histories. The [Wave 1 integration](https://github.com/achitaan/hnn/commit/bccafc1) combined work from `exp/wave1-arch` and `exp/wave1-attention`, both superseded by later revisions. For #20 the final experiment was selected separately to avoid importing a superseded verb table with unresolved redistribution terms.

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

Run `python -m pytest -qs tests/test_engine.py` with a C++17 compiler. For seeds 1–1,000, two copies of the same small network received identical randomly chosen sensory inputs for 60 ms with learning enabled. All 40,618 spike IDs and timestamps matched, but only 7 of 1,000 final weight arrays agreed exactly. The largest absolute weight difference was 5.96 × 10⁻⁸.

After matching the Python decay, current and learning calculations to the native kernel, **all 1,000 weight arrays matched exactly**. A second test used non-unit transmission gains for ten consecutive rounds on each of 100 seeds per condition.

| Condition | Matching spikes | Identical weight arrays after each round |
|---|---:|---:|
| Inference | 41,590 | 1,000/1,000 |
| Learning | 42,210 | 1,000/1,000 |
| Learning with depression, homeostasis and sleep | 42,434 | 1,000/1,000 |

Both engines obeyed Dale’s law and produced zero timestamp ties. These results describe the Linux build tested here. Floating-point contraction and the system exponential function can differ across machines. The tests require exact spike IDs and times and separately check the numerical error in the state.

### Learning what words do

```bash
python -m pytest -q tests/test_operations.py
python -m neurogenesis.transformer.operations_benchmark --workers 1 --out /tmp/operations-dev.json
python -m neurogenesis --checkpoint-dir /tmp/hnn-operations gpt-train --everything --learned-operations
```

The last command explicitly enables learning from pointing. The same command without `--learned-operations` retains the existing list of effects. For a question like “the one left of the one left of the hot one”, the experimental rule works backward through the words, combining changes to a map of objects. The updates are local. The map calculation runs in NumPy and selects a position for spiking attention. The kinds of changes and the order in which they apply are hand-written.

Conversation and causal reasoning can select a target before the question reaches attention. Those choices now take priority. A regression test asks whether fire is hot in a scene containing fire and ice. Applying the old branch directly selected ice. Each withheld-combination trial also gets its own copy of the learned weights.

The [development comparison](../results/operations_dev.json) pairs two brains for each of seeds 1–4. Both see the same lessons. For the invented words, both get a further 300 examples followed by 200 questions per seed. Scores measure the object selected, even if the rest of the answer is wrong.

| Question | Listed effects | Learned effects | Difference in percentage points, paired 95% interval |
|---|---:|---:|---:|
| Two steps left or two steps right | 11.42% | 94.63% | +83.20 [+64.15, +102.25] |
| New words for two steps, “blick” and “wug” | 33.12% | 94.50% | +61.38 [+15.84, +106.91] |
| Direction with a quality and negation | 82.17% | 91.67% | +9.50 [+0.28, +18.72] |
| A single relation | 97.00% | 97.50% | +0.50 [−2.55, +3.55] |
| A single negation | 97.50% | 96.25% | −1.25 [−4.78, +2.28] |
| Two qualities | 94.75% | 94.00% | −0.75 [−4.28, +2.78] |

The intervals use Student’s t with four seed pairs. They can extend past the possible range of a score difference. The report includes all 16 comparisons with no adjustment for multiple tests. The strongest evidence concerns two-step directions. The small losses on simpler questions and the limited number of seeds warrant keeping the feature optional.

### Conversation and the dictionary

Follow-up questions are enabled by default. A repeated question must have a plausible referent and two competing interpretations. Replies such as “yes” apply only to the immediately preceding prompt. Regression tests cover corrections, interruptions, requests for clarification and the cases where a different skill answers.

Use `gpt-talk --dictionary` to look up unfamiliar words in the bundled [WordNet 3.0 dictionary](../neurogenesis/language/WORDNET-LICENSE.txt). Its 35,055 entries are an external reference. The lookup and comparison of definitions happen outside the spiking model. The word store and the dictionary can be used together.

### Comparing with an ordinary transformer

Install `python -m pip install -e ".[baseline]"` only for this separate comparison. In the [historical run](research/against_a_transformer.md), packing a batch into fixed-size arrays could omit targets. In a seed-1 development check of 100 batches of 64 examples before and after adding description lessons, the old code dropped targets in 23 and 226 rows respectively. The corrected code kept every target in all 12,800 rows. The sampling and replay streams are now separate. This check measures data coverage. The historical accuracy figures have not been recomputed with the correction.

### Reading and capacity

```bash
python -m neurogenesis.reading.benchmark --workers 1 --out /tmp/books-dev.json
python -m neurogenesis.language.size_benchmark --sizes 1 2 --heard 100000 --workers 2 --out /tmp/grammar-dev.json
```

Both commands fetch their corpora on first use. See [the paired book-reader results](book_reader.md) for the two-seed rerun and the effect on rankings. The book reader allows inhibition from the preceding prediction to decay before the next one. Its probability calibration excludes positions reserved for unknown words and the start of a sentence.

In the [offline instruction experiment](../results/instruction_sizes_practice.json), four seeds each learned word classes from 2,000 commands. With 500 versus 2,000 of those commands for learning order, accuracy on 285 adjacent swaps rose from 95.4% to 98.2% at the default size (+2.81 points, paired 95% interval +2.02 to +3.60). The larger circuit reached 97.5% (−0.61 points against default, −1.32 to +0.09). A trigram model reached 98.6%. This test measures word order in short commands. Reproduce it with `python -m neurogenesis.language.instruction_sizes --out /tmp/instructions.json`.

The historical grammar trials used four practice seeds. Increasing exposure from 100,000 to 300,000 utterances changed accuracy by +0.82 percentage points at the default size (95% paired interval −0.54 to +2.18) and +1.67 points at five times the requested capacity (−0.79 to +4.14). Both intervals include zero. The earlier [listener trial](../results/gist_sizes_practice.json) used a previous version of the listener. These results do not justify changing the default sizes.
