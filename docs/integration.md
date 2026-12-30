# Experiments recovered from earlier branches

The starting point was [main at bbf9b65](https://github.com/achitaan/hnn/commit/bbf9b65). The heads of [#25](https://github.com/achitaan/hnn/pull/25) (grammar), [#30](https://github.com/achitaan/hnn/pull/30) (photos) and [#32](https://github.com/achitaan/hnn/pull/32) (hearing) were already ancestors of that commit. The other branches had changes that had never reached main, even where earlier versions of the same experiments had landed.

## Where to start a review

| Question | Implementation and checks | Evidence |
|---|---|---|
| Are spikes and updates still sequential? | [C++ engine](../neurogenesis/engine/spiking_core.cpp), [Python reference](../neurogenesis/engine/network.py), [timing](../tests/test_engine_scheduling.py) and [scaling tests](../tests/test_engine_scaling.py) | [CPU measurements](engine-performance.md), [record sizes](engine-locality.md) and [arrival times](arrival-timing.md) |
| Which computations run in parallel? | [Independent networks](../neurogenesis/engine/batch.py) and [isolation tests](../tests/test_engine_batch.py), [speech update](../neurogenesis/hearing/sound_update.py) and [rounding tests](../tests/test_hearing_update.py) | [Native workers](engine-performance.md#independent-networks-on-multiple-workers), [Python batches](engine-performance.md#choosing-a-worker-count), [CPU and GPU projections](propagation-performance.md) and [their limits](../tests/test_propagation.py) |
| Can a lesson resume exactly? | [Speech checkpoints](../neurogenesis/transformer/spiking_transformer.py), [memory handling](../neurogenesis/cli.py) and [CLI tests](../tests/test_cli.py) | [Restart comparisons](#resuming-a-lesson-from-disk) and [fresh training](engine-performance.md#full-training-from-scratch) |
| Does HNN understand a new way to ask and remember earlier facts? | [Corrections](../neurogenesis/conversation/conversation.py), [recall](../neurogenesis/mind/recalling.py), [tests](../tests/test_recalling.py) and [paired scoring](../neurogenesis/against_llm/paired_talk.py) | [Eight ten-day replays against Qwen](talk-replay.md) and [per-question results](../results/talk_replay_dev.json) |
| Which language changes affect normal use? | [Conversation](../neurogenesis/conversation/conversation.py) and [follow-up tests](../tests/test_conversation.py), [optional word lookup](../neurogenesis/language/dictionary.py) and [dictionary tests](../tests/test_dictionary.py) | [Saving, follow-ups and clarifications](#conversation-and-the-dictionary), [recorded speech](early-experiments.md#matching-word-prefixes-in-recorded-speech) |
| How strong is the evidence for learned word effects? | [Word effects](../neurogenesis/transformer/operations.py), [balanced questions](../tests/test_directions.py) and [different distances](../tests/test_distances.py) | [Position bias](#can-a-direction-alone-give-away-the-answer), [teaching new words](directions-and-familiar-words.md) and [other skills](#comparing-the-same-minds-across-skills) |
| Are the models compared on equal terms? | [Paired scoring](../neurogenesis/transformer/paired_models.py), [model comparison tests](../tests/test_paired_models.py) and [capacity checks](../tests/test_sizes.py) | [Ordinary transformer](#comparing-with-an-ordinary-transformer), [rehearsal](#does-the-last-name-take-over) and [capacity](#reading-and-capacity) |

The [source PRs](#what-came-across) are listed below. Start with the [reproduction instructions](#reproducing-the-checks) to run the checks. Files under [results](../results/) include both development measurements and historical scores. The [research archive](../research/README.md) preserves earlier work separately from the executable package.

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

Use a separate directory for new checkpoints. The development runs here used Linux x86-64, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and GCC 14.2.0. The optional comparison used JAX 0.12.2 and Optax 0.2.9 on CPU. Jobs shared four cores. Wall times in the reports include contention.

```bash
python -m pip install -e ".[dev,speech,library,baseline]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q tests/test_engine.py tests/test_shared.py tests/test_paired_home.py
python -m neurogenesis.against_llm.paired_home
python -m neurogenesis.transformer.stress_benchmark --out /tmp/hnn-stress.json
```

The `benchmark` and `gpt-benchmark` commands require Matplotlib to draw their reports. Installing the dev extra supplies it. Studio (`serve`) uses local checkpoints and results when present, otherwise it looks for the bundled data in a source checkout. Explicit directory arguments take priority. Training continues to write to the working directory by default.

The [Qwen analysis](against_qwen.md) uses saved marks. A single unpaired baseline can no longer be silently repeated to produce a confidence interval. The photo loader checks image IDs across cached splits. In an offline fixture, changing training sizes and reusing the original cache put training images into the fresh set. This test does not establish overlap in historical COCO runs.

### Native and reference engines

Run `python -m pytest -qs tests/test_engine.py` with a C++17 compiler. For seeds 1–1,000, two copies of the same small network received identical randomly chosen sensory inputs for 60 ms with learning enabled. All 40,618 spike IDs and timestamps matched, but only 7 of 1,000 final weight arrays agreed exactly. The largest absolute weight difference was 5.96 × 10⁻⁸.

After matching the Python decay, current and learning calculations to the native kernel, **all 1,000 weight arrays matched exactly**. A second test used non-unit transmission gains for ten consecutive rounds on each of 100 seeds per condition.

| Condition | Matching spikes | Identical weight arrays after each round |
|---|---:|---:|
| Inference | 41,590 | 1,000/1,000 |
| Learning | 42,210 | 1,000/1,000 |
| Learning with depression, homeostasis and sleep | 42,434 | 1,000/1,000 |

Both engines obeyed Dale’s law and produced zero timestamp ties. The tests require exact spike IDs and times and separately check the numerical error in the state. Both GCC builds on Linux, `-march=native` and `-march=x86-64 -ffp-contract=off`, reproduced all four measurements. Explicit fused multiply-adds kept a voltage just below threshold in a case where generic x86 previously fired one extra spike. Results on systems without `expf` or `fmaf` may differ near a rounding boundary.

A restored checkout can give an old binary a newer timestamp than the source. The loader checks a kernel revision before using a library. The previous binary logged two simultaneous spikes at 2,100 ms when the requested minimum step was smaller than one representable tick. The current kernel advances by at least one tick. Separating coincident spikes used to push 11 of 12 spikes past the end of a 5 ms run when all 12 neurons were triggered at exactly 5 ms. Both engines now keep an arriving current but allow only spikes at or before the last instant to reset the neuron, begin a refractory period or trigger post-spike learning.

A further [burst test](../tests/test_engine.py) sends 84 currents through a 32-neuron network with 287 synapses. Two bursts overlap across the native queue’s 16 ms boundary, and all 12 currents in the last burst arrive at 64 ms, exactly at the end. The network starts each episode at rest, retaining any learned weights. Run `python -m pytest -qs tests/test_engine.py -k bursts` to compare with the Python heap.

| Mode | Episodes | Spikes | Delivered synaptic events |
|---|---:|---:|---:|
| Inference | 512 | 49,811 | 302,742 |
| Learning | 512 | 53,702 | 427,532 |

A standalone x86-64 program with the same synthetic inputs ran locally and on a two-vCPU RunPod instance. Both used glibc 2.41. For each mode the digest of the complete output matched the local Python and native runs. This includes the count, times, neuron and source IDs, voltage, threshold and all 287 weights after each episode. The test found no timestamp ties, late spikes or violations of Dale’s law. The hosts shared a math library version, so this leaves portability across different libraries open.

Replacing a neuron or synapse vector also refreshes the layout and native pointers before either engine runs or applies plasticity. Call `rebuild_csr()` after changing connectivity or time constants.

The wheel was installed in both a target directory and a separate installation prefix. Each installation located the same Studio assets from `web/`. To select the training data and reports for Studio, put the directory options before the command, e.g. `python -m neurogenesis --checkpoint-dir my-run --results-dir my-scores serve`. Reference checkpoints stay in the source checkout.

### Where the native kernel saves time

The [CPU measurements and commands](engine-performance.md) compare the same two builds on EPYC 7713 and 4564P hosts. The revised queue keeps delayed external inputs in time order and consults the spike log to recover each source. It still resolves ties in enqueue order and reads plastic weights on arrival. Homeostasis reuses one scale per target where that helps. AVX2 applies independent updates while preserving each sum's order.

At the same worker count the revised kernel was faster in 1,031 of 1,080 cases. The median speedup was 1.061× overall, 1.863× on probe-heavy inputs and 2.302× on coincident inputs. Of 240 scaling cases, 12 were slower. With 64 synapses per target the median speedups were 1.99× for normalization, 1.86× for capping and 3.66× for sleep. In [seven HNN tasks](../results/engine_workloads_dev.json), sorting practice on 32 items reached 1.62× and sensory learning came in at 0.99×. Both kernels made the same 35,076 sensory weight changes.

A [separate test of the vector instructions](engine-performance.md#how-much-did-explicit-avx2-add) compared the original code, the revised code with explicit AVX2 disabled and the full revision across seven fan-ins. On the two additional processors at fan-in 64, normalization reached 1.51× with the compiler alone and 2.01× with explicit AVX2. Sleep came in at 1.00× and 4.38× respectively.

A [batch of independent networks](engine-performance.md#running-independent-networks-in-python) can use several workers without changing the order of spikes within any member. On eight 4,096-cell networks, eight workers gave 3.88× the median throughput of one worker in the native harness. At 128 cells with fan-out 8 and 5% activity, that ratio dropped to 0.29×. For the [public Python call](engine-performance.md#choosing-a-worker-count), four workers beat one in 18 of 21 recorded cases in both runs. The three losses were all one-item Sorter calls. Timing starts after copying the template and warming up the workers. Measure both setup and execution when choosing a worker count.

### Which work benefits from sparse multiplication?

The [CPU and GPU comparison](propagation-performance.md) times frozen projections separately from simulation. Six sweeps crossed three network sizes, three edge densities, two layouts, three activity levels and three batch sizes. Across all ten methods the GPU won 107–119 of the 162 cases per sweep with device-resident inputs, or 55–70 with packing and transfers. Requiring the same float32 addition order left 51–70 GPU wins with those costs. No GPU is needed for HNN.

There are two reasons to leave the spiking loop sequential. One pair of [networks with the same sum](../tests/test_propagation.py) fires differently when a single inhibitory delay changes. The excitatory weight ends at 1.21875 in one and 1.125 in the other. In a [separate threshold check](../results/propagation_threshold_dev.json), even with no delays, each ordinary matrix product lost half the decisions because it could not distinguish two input orders.

The practical gain is in the ear. A large speech lesson changes a small number of words. Updating only those synapses in the original order preserved the learned weights, cues and word races. On two EPYC processors a batch of 256 synthetic examples took about 73% of the previous time at the median, including scoring and ranking. See [the regimes that lost time](propagation-performance.md#speech-practice-experiments) before applying the cutoffs elsewhere.

### Comparing like training runs

The [matched runs](../results/training_control_dev.json) predate the checkpoint changes below. They compare the supplied checkpoint, a fresh run on `main` at `bbf9b65`, and fresh runs of this integration on the same seed 42 test cases. The weights supplied with the repository predate the larger sensory circuit. To compare code revisions, start each run with a separate, empty directory.

```bash
run=$(mktemp -d)
python -m neurogenesis --checkpoint-dir "$run" gpt-train --everything --seed 42
python -m neurogenesis --checkpoint-dir "$run" --results-dir "$run/scores" gpt-benchmark --seed 42
python -m neurogenesis.transformer.stress_benchmark --checkpoint "$run/gpt_latest.npz" --seed 42 --out "$run/stress.json"
```

| Speech checkpoint | Neurons | Grounded answers | Exact sentences | Stress, out of 100 | Six newly taught objects | Old objects retained |
|---|---:|---:|---:|---:|---:|---:|
| Bundled reference | 3,413 | 80/80 | 79/80 | 99.374 | 23/24 | 24/24 |
| Fresh on main | 3,557 | 80/80 | 79/80 | 97.929 | 24/24 | 24/24 |
| Fresh on this branch, default | 3,557 | 80/80 | 79/80 | 97.929 | 24/24 | 24/24 |
| Fresh on this branch, learned operations | 3,557 | 80/80 | 79/80 | 98.929 | 24/24 | 24/24 |

The two fresh models with default word rules made the same three errors in the 188 stress cases. When asked for the yellow sour object, both chose the banana instead of the lemon. Both chose the watermelon in the two orders of the apple and watermelon question. Both objects are described as crunchy in the simulated world, with intensities 0.86 for the apple and 0.78 for the watermelon. The test requires the apple. All 14 pairs produced the same choice when reversed, with 13 correct in both orders. The reference model instead missed a question about a newly learned orange and peach. All scores use the unchanged evaluators.

Adding `--learned-operations` to the training command got the yellow sour object right and still gave watermelon in both orders. The extra point on the composite comes from one case. These 80 unseen pairs and 188 stress cases have been used repeatedly during development. The score differences on this seed do not estimate performance on new questions.

The default and main runs matched on every numerical array across six sensory stages and the three final speech checkpoint files (160 arrays). With intermediate speech stages and copies marked latest, the count is 238 across 15 files. Metadata differed only in training times and a new `operations` field set to `null`. Two independent training runs on this branch reproduced the metrics and weights for each mode, including the 24 learned operation vectors stored in the metadata. A command-line conversation retained all 24 through a save and reload.

The word-first spiking, multimodal Mini-GPT and text-only Mini-GPT controls gave 40/80, 39/80 and 37/80 grounded answers on the same pairs. These are the small controls in `gpt-benchmark`. A separate [ordinary transformer comparison](#comparing-with-an-ordinary-transformer) uses another architecture and protocol.

For the fresh sensory benchmark, each spiking curriculum named 120/120 noisy views using all four senses and 120/120 using touch and taste. With vision alone the developmental and word-first brains named 119/120, and simultaneous training gave 120/120. The three were close on these tasks. Earlier comparisons of sensory training in the README used a different architecture.

### Resuming a lesson from disk

A save used to keep the seed but lose the position of each random generator. Loading a trained model also recalculated the mean and standard deviation used to interpret the senses. A learner that carries on without a restart still uses its original calibration after sleep and new experiences. Those two differences can change the **next** lesson even if all weights were saved correctly.

| Check | Earlier behavior | New save and reload |
|---|---|---|
| Second sensory lesson after a save | 326 spikes on reload, 330 without interruption | Same spike IDs and times, same weights |
| Save after 8 of 24 pointing lessons | 406 different cortical weights and a different meaning for “blick” | All weights and both invented meanings matched |
| Teach “soup”, reload, teach “orange” with varied views and sleep | 44,647 visual memory entries differed | Visual memories and sensory weights matched |
| Reload after teaching both objects, then give 50 relation lessons | Restoring random draws alone left 59 profile entries and 5 cortical weights different | All profiles and weights matched |

The last check used the bundled speech model, six views per object and sleep after “orange”. At that point the model had 26 named objects. Compare their 28-element profiles with `encode_scene_to_working_memory`, then apply `teach_invented` to each copy with 50 lessons from training seed 1 and lesson seed 3. Run the regression tests with

```bash
python -m pytest -q tests/test_brain.py tests/test_learned_attention.py tests/test_transformer.py \
  -k 'test_resume or test_checkpoint_preserves_absent_calibration'
```

New files keep the random streams for sensory and speech learning, the default `EmbodiedWorld` sampler and the speech cortex’s sensory calibration, including the case where calibration never ran. Existing files still load with their old behavior. The first load cannot recover state absent from an old file. Keep the full set of companion files together.

This covers the two learners and the built-in sampler. An externally supplied world, including the film world used during `--everything` training, stays separate. On reload the default world supplies new views. To repeat an experiment with a custom world, restore its sampling state separately or pass identical `views` to `teach_concept_online`. Other skills keep their own state and generators. The tests do not establish that every part of an ongoing conversation can resume identically.

#### Which parts of the last training stage survive a restart?

The [training and restart check](../results/checkpoint_continuation_dev.json) repeated the seed 42 commands above in fresh directories, twice with each setting of `--learned-operations`. At `2257606`, the default still matched main on all 238 numerical arrays across 15 files. For both modes, the two runs reproduced all training arrays. The training history, stress results and GPT benchmark reports also agreed after excluding file paths and timings. The new fields are in the metadata.

A further [comparison with the optimized kernel](engine-performance.md#full-training-from-scratch) repeated both training modes at `961c73f`. Each matched both runs at `2257606` on all 238 numeric arrays, any learned word effects and all scored outputs. See [the per-file digests](../results/engine_training_dev.json) for the two settings.

To interrupt training, load `gpt_stage_6.npz`, supply the original type of world with `everything_on(42)["world"]`, run `consolidate_sleep` on the training episodes with `n_replay=36`, then `play_with_things(model, 42)` and save. No film samples are needed in these steps. Compare the three files against the uninterrupted run. Load each final copy and compare the sensory profiles of all 24 named objects, four at a time in noun-slot dictionary order. The two word-learning modes gave the same counts.

| Information retained on restart | Matching numerical arrays out of 29 | Different sensory profile entries |
|---|---:|---:|
| Earlier format | 27 | 341 |
| Also keep random streams | 29 | 46 |
| Also keep sensory calibration | 29 | 0 |

With the new format the composite scores stayed at 97.929 and 98.929, and both models still had 24/24 grounded answers about newly learned objects. Exact sentences fell from 14 to 10 with fixed word rules and from 19 to 15 with learned effects. Both models substituted “smooth” for “sharp” once when describing glass and for “dry” three times when describing a feather. Restoring random streams alone reproduced those losses. Each reply still included one correct quality. The composite does not capture that loss of detail.

#### Does the restart effect generalize to other seeds?

We repeated the six-object lesson on development seeds 1–4 at `2257606`, before the engine optimization. Each model had identical starting weights across three loads. The old format restarted the random sequence. An intermediate format saved those draws. The current format also saved calibration. The [per-seed comparison](../results/novel_checkpoint_dev.json) lists every changed sentence. Each column below counts correct answers out of 96, with 24 per seed.

| Word rules | Test after teaching | Old load | Saved draws | Saved draws and calibration |
|---|---|---:|---:|---:|
| Listed | New objects, grounded | 95 | 94 | 94 |
| Listed | New objects, exact | 59 | 54 | 54 |
| Learned | New objects, grounded | 95 | 94 | 94 |
| Learned | New objects, exact | 54 | 49 | 49 |
| Listed | Familiar objects, exact | 90 | 90 | 90 |
| Learned | Familiar objects, exact | 95 | 96 | 96 |

In each mode, restoring the draws changed 12 sentences about new objects. Eight exact matches became misses and three misses became exact. The difference was −5.21 percentage points with a paired 95% interval of −17.76 to +7.34 across the four seeds. For example, on seed 3 the fixed-rule model improved three descriptions of the feather but lost four of the orange. The intermediate and current formats always produced the same sentences here. These are differences between checkpoint histories. The revised C++ kernel was tested separately with matching histories.

We also compared familiar questions before and after teaching six names with the current format. With listed word rules, the same 92 of 96 remained grounded and exact matches fell from 92 to 90. With learned rules, all 96 were exact both times.

To repeat, use the three copies described in the next section for each word-rule mode. Build the two question lists with `build_continual_6_novel_suite(seed=s)`. For each `nw` in `NOVEL_CONCEPTS`, call `model.teach_concept_online(nw, n_exposures=6, run_sleep=False)`. Use `evaluate_stress_suite` on each list and compare the generated text at the same question index. Use a separate, untouched load to measure familiar answers before teaching.

#### Can a restart change which object a new word selects?

Yes. We [repeated the fixed-rule direction lessons](../results/direction_checkpoint_dev.json) on seeds 1–4. All three copies of each model agreed on the network arrays before teaching. Each saw the same 300 examples of “wug” and “blick”. With the old reload behavior the learner started its random draws over. Saving the draws and calibration changed 2,224 choices in 3,024 questions, counting switches between two wrong choices as well.

| Development seed | Old reload | Saved draws and calibration | Changed choices |
|---|---:|---:|---:|
| 1 | 248/848 | 52/848 | 848 |
| 2 | 32/624 | 259/624 | 608 |
| 3 | 80/784 | 198/784 | 768 |
| 4 | 36/768 | 36/768 | 0 |

Saving only the random streams preserved all 3,024 choices from the new format. It still left nine cortical weights different after the lessons on seed 1 and five on seed 2. Per-seed scores with the new format agreed with independent runs that went straight from training into the lessons. Averaging the seeds equally, accuracy moved from 12.32% to 19.40%, a change of +7.08 points (paired 95% interval −32.79 to +46.95). The reason to save this state is reproducibility. The direction of the accuracy change varied by seed.

To repeat the comparison, make three copies of each fixed-rule base model from the [mixed-skill commands](#comparing-the-same-minds-across-skills). Keep every filename and companion file. In one copy remove `rng_state`, `world_rng_state` and `sensory_calibration` from the speech file’s `meta_json`, and `rng_state` from the sensory file’s `meta_json`. In another remove only `sensory_calibration`. Leave the third copy untouched. These fields are optional on load. Use the [same invented-word procedure](directions-and-familiar-words.md#reproduce-the-comparison) and record `answers["invented"]` from `direction_benchmark.score`. Compare the copies’ `cortex.syn_weight` arrays after the lessons.

#### What if a save falls in the middle of adding new words?

A second check used the bundled model and both newly trained seed 42 models. Each started with 24 names and 36 slots. The test added 27 names for familiar objects under different views, with three views per name and sleep after every sixth name starting with the first. One copy kept running. The other was saved and loaded once before the new lessons and eight times during training, including just before and after the vocabulary expanded to 48 and then 60 slots.

The two copies agreed on all 16 network arrays checked after each name, including connections, weights, delays and firing thresholds. On the 24 questions about the original objects they agreed on every generated sentence, selected position and spike count. Agreement checks reproducibility. It does not imply that every answer was right.

### Generating a sentence without the world’s answer table

During training and generation the previous token goes into a class such as noun, quality or function word. The original decoder read the names from the simulator’s `CONCEPT_SPECS` table as well as the brain’s noun slots. It used the keys only. The revised decoder consults the brain's noun slots alone. A token reserved for a new object such as “soup” joins the noun class when the brain learns its name. See [the regression test](../tests/test_transformer.py).

The replay used 372 prompts on each of two checkpoints, the bundled reference and a new `--everything` model at seed 42. The prompts included the 80 unseen pairs, 24 novel trials after teaching three objects, the 80 pairs again, and 188 stress cases including 20 conversation turns. The second pass disabled access to the concept table during every answer. All 744 replies, attention scores, attended objects, generated token traces, counts of active cells, spikes and synaptic operations matched their original runs. Together the two models produced 712,114 spikes per pass with zero ties. The world still supplies training stimuli and benchmark labels outside inference.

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

The intervals use Student’s t with four seed pairs. They can extend past the possible range of a score difference. The report includes all 16 comparisons with no adjustment for multiple tests. The small losses on simpler questions and the limited number of seeds warrant keeping the feature optional.

### Can a direction alone give away the answer?

Yes. Three-object scenes account for 192 of 228 two-step questions and 676 of 800 invented-word questions. Two steps right always ends at the last object in such a scene. A rule that looks only at the direction reached 92.98% and 92.75% respectively. Its English directions are supplied. For each invented word it picked the endpoint pointed to more often in the same 300 training examples. The learned advantage over this rule was +1.64 points [−5.20, +8.49] and +1.75 [−2.01, +5.51]. The original comparison alone leaves open whether the brain tracks the reference.

```bash
python -m neurogenesis.transformer.direction_benchmark --workers 2 --out /tmp/directions.json
```

The original “next to” combinations have a second shortcut. Always picking the second position gets 240/247 questions with negation and 586/600 with a quality and negation. The split holds out pairs involving the original reference. After applying the extra step, the final target had appeared with another object from the scene on 1,455 of the 1,929 combined questions. This counts co-occurrence in training, not repetitions of a question. Add `--counts-only` to inspect these counts without training.

In the new check, two candidate answers occupy one side of a four-object scene. Neither was seen in a training pair with any of the other three. Each of the two reference objects has a distinguishing quality. Ask about each quality, swap the two reference objects, then repeat both questions. Each change requires a different answer. The trials also reverse the two candidate answers and mirror left and right. Across four development seeds, 189 choices of roles give 3,024 trials per condition. Every position is correct equally often. A direction-only answer gets half the trials and no complete group of four. Intervals use independent seeds as the unit of comparison.

The [four-seed results](../results/directions_dev.json) show that the learned model can follow the reference when the direction alone is insufficient. “Direct” means asking for the reference itself by the same quality, without moving. Each percentage averages the four seed rates, giving each brain equal weight. The paired intervals use the four brains, even though each row has 3,024 questions.

| Question | Fixed word rules | Learned | Direction alone | Learned gain over direction alone, points (95% interval) |
|---|---:|---:|---:|---:|
| Direct | 88.16% | 89.35% | — | — |
| Two steps in English | 10.42% | 92.70% | 50.00% | +42.70 (39.77 to 45.63) |
| Invented direction words | 19.40% | 91.31% | 50.00% | +41.31 (38.97 to 43.66) |

For the two-step questions the learned model got 92.43% at the endpoints and 92.98% in the interior. With invented words it got 88.99% and 93.64% respectively. The shortcut was perfect at the endpoints and never right in the interior. The direct comparison between learned and fixed word rules was +1.19 points (−0.14 to 2.51). These tests measure object selection in four-place scenes with distinctive cues. They leave sentence generation and less distinctive references untested.

[Testing familiar questions again](directions-and-familiar-words.md) exposed a failure in the fixed-rule model. After teaching “wug” and “blick”, “i” acquired the meaning “other” on seed 2 and “the” did so on seed 3. Restoring one word’s weights on each seed restored every original choice on familiar direct and two-step questions. The linked experiment gives the individual counts and a way to repeat the comparison.

#### Did the same questions succeed?

The rerun matched every earlier score and counted paired outcomes on the same scenes. The learned model was correct on 2,700 direct questions, and on every one of those trials the corresponding two-step answers were also right. The two-step questions recovered some individual answers the direct question missed.

| Compared with the direct question | Both right | Direct only | Two steps only | Both wrong |
|---|---:|---:|---:|---:|
| Two steps in English | 2,700 | 0 | 103 | 221 |
| Invented direction words | 2,700 | 0 | 61 | 263 |

The mean gains over direct selection were +3.36 points in English (paired 95% interval +0.91 to +5.81) and +1.97 with invented words (−1.02 to +4.96). For all three forms the **same 576 of 756 groups** passed all four trials. That is 76.19% pooled or 76.41% when each seed gets equal weight. Every incomplete group still had at least one miss. The overlap identifies where performance is limited but cannot establish which part of the model causes those misses.

#### Does a fixed movement explain the scores?

The stronger control, `reference_steps`, starts at the learned model’s answer to the **direct** question. It moves exactly two positions in the direction predicted by the endpoint rule, stopping at the edge. The control is given the distance even for invented words. It uses the same 300 lessons to infer which way each invented word points. It receives no reference labels at test time. For both comparisons the reference comes from the original model. The invented questions go to a separate copy after the 300 lessons, which can also affect other words in the sentence. The paired trials hold the scene and cue constant while both training and wording change.

| Wording | Fixed movement | Learned minus fixed movement, points (paired 95% interval) | Same choice out of 3,024 | Only learned right | Only control right |
|---|---:|---:|---:|---:|---:|
| English | 92.98% | −0.28 (−0.99 to +0.44) | 2,968 | 18 | 27 |
| Invented | 92.98% | −1.67 (−2.55 to −0.78) | 2,866 | 28 | 79 |

On 224 trials, moving twice from the predicted reference would go past the edge. **All** 103 and 61 extra correct answers in the previous table occurred on those trials. The fixed movement also completed 76.41% of groups. These data show sensitivity to the reference. A simple rule with the distance supplied explains much of the performance, and this experiment cannot tell how the brain represents the distance internally.

The invented-word result also conceals a cost. In a [follow-up on the same starting models](directions-and-familiar-words.md#what-if-the-brain-learns-what-each-word-does), the usual pointing lessons gave 91.31% on the new directions, while familiar two-step English accuracy fell from 92.70% to 3.19%. We checked each choice before and after the lesson.

#### Can the same word switch from one step to two?

The previous experiment gave the movement control the distance. This [test](../neurogenesis/transformer/distance_benchmark.py) varies the distance while keeping the words, scenes and lesson order the same.

```bash
python -m neurogenesis.transformer.distance_benchmark --out /tmp/distances.json
```

Each brain starts with the visual and pointing lessons of `whole_brain_benchmark`. Two copies then see the same 300 demonstrations. In one copy “wug” and “blick” mean two places left and right, “zup” and “dax” one. In the other, the teacher points one place away for the first two words and two places away for the others. Each word occurs 75 times. The lessons exclude eating and safety questions, since changing the object can make those actions inappropriate.

Test both copies with the same question, such as “i touch the one wug the hot one”. Put two possible answers next to the reference. Neither answer has appeared in a training pair with any of the other three objects. A **correct pair** requires choosing the right object in both copies. Now move the fourth object from one end to the other. The reference and the answers move one position together. A **complete group** requires both pairs to be correct.

A rule that learns a separate position for every word in each copy can get at most half the pairs and no complete groups. The position control takes the most frequent slot in the four-object demonstrations. A second control knows which phrase to remove. It asks the unmodified operations model about the reference alone, then counts how far the teacher pointed from that prediction. At test time it moves by the most common signed distance for the word and stops at the edge. It gets no correct reference positions or distances as labels.

The experiment measures which object attracts attention. All four word assignments change together. The learned model has channels for signed movements built in, and the control has an explicit movement rule. The question is whether pointing changes what the brain does with the words.

The [four development seeds](../results/distance_dev.json) gave 6,048 question pairs, or 12,096 choices. Every pair used the same scene and wording across copies. The tests used separate prompts from the demonstrations. Both possible targets were absent from training pairs with the other objects in their test scene. We repeated the calculation using separately saved base models, grouping by wording and object identities. Every score and inferred movement matched the run with freshly trained models.

| How a target was chosen | One step | Two steps | Different choices across copies | Both copies correct | Complete groups |
|---|---:|---:|---:|---:|---:|
| Frequent position per word | 50.00% | 50.00% | 100.00% | 50.00% | 0.00% |
| Fixed word rules | 84.44% | 6.54% | 96.00% | 0.53% | 0.23% |
| Learned word effects | 92.36% | 91.21% | 96.72% | 89.78% | 86.86% |
| Fitted movement from the predicted reference | 89.35% | 92.98% | 92.86% | 89.35% | 86.86% |

A change of answer alone is weak evidence. The position rule switched every time and got **no complete groups**. The learned model got 5,428 pairs correct versus 30 with fixed word rules. The fitted movement rule learned all four offsets in both copies on every seed and got 5,400 pairs correct. The difference between the learned model and this rule was +0.44 percentage points (paired 95% interval −0.30 to +1.17). The learned model did better on one step (+3.01 points, +1.36 to +4.66) but worse on two (−1.77, −3.65 to +0.10). The percentages give each seed equal weight. Counts pool the questions.

The [choice-by-choice comparison](../results/distance_choices_dev.json) found that the learned model and the fitted rule disagreed on 770 of the 12,096 individual choices. Relative to the rule, the learned model gained 281 correct answers and lost 208. Both were wrong in different ways on the other 281 disagreements. The learned model got all 5,400 pairs that the fitted rule got right, plus 28 others. However, both got **exactly the same 2,624 of 3,024 complete groups** right. Holding familiar word effects fixed [during the lessons](directions-and-familiar-words.md#can-we-keep-the-familiar-effects-during-every-lesson) recovered another 24 pairs in total (52 gains, 28 losses) and still left the same 400 incomplete groups.

To check the grouping, keep each method’s two rows of predictions in `questions(seed)` order. Mark a column correct only if both entries match the target for their respective copy. Combine consecutive pairs of columns by requiring both to be correct. On each seed, the three complete-group masks matched byte for byte. The report gives a SHA-256 digest for each prediction array and mask. This test distinguishes learning a movement from always choosing the same position. It provides no evidence for an advantage over the fitted movement rule on complete groups.

### What happens after learning conversation?

A word such as “next” could be retrained to mean the second position because in three-object scenes that answer often worked. Learning how “not” changes a sentence could also switch off its effect on the object map. A listener with learned operations now reads one-step movements and suppression from the learned weights for words it recognizes as content. The correspondence to the conversation circuit’s roles is hand-written. More than one step still has no dedicated conversation role.

In a diagnostic on seed 1, the same checkpoint received 6,000 initial pointing lessons and 3,000 further lessons followed by 24,000 conversation examples, without word forms or event lessons. After saving and reloading, a negated cue picked the correct object in 6/60 cases before the fix and 58/60 after. With two or four objects, “next to” and “beside” together improved from 64/128 to 128/128. With three, both versions got 64/64. Directly naming an object stayed at 96/96. The check used manually tagged references and sampled objects with the named reference at an end. It measures attention only. The diagnostic had no sentence pretraining and could not generate complete replies.

In a separate check on the same pointing model, varying the reference and direction in four-object follow-ups improved from 14/40 to 40/40. After three rounds of event lessons, the 16 follow-ups after cooling one of four objects went from 10 to 16 correct. The rule binding “it” to the last object is explicit. See `tests/test_operations.py` for the cases involving negation, pronouns and the object of the last event.

### Comparing the same minds across skills

Start with an empty directory. The first command saves two versions of each of four brains. The later commands reuse them and leave the checkpoints alone. Training requires the public language corpora. Use a fresh directory to compare a different training revision.

```bash
minds=$(mktemp -d)
python -m neurogenesis.mind.operations_benchmark --dir "$minds" --workers 1 --out /tmp/mixed-dev.json
python -m neurogenesis.mind.operations_benchmark --dir "$minds" --directions-only --workers 1 --out /tmp/after-skills-dev.json
python -m neurogenesis.mind.added_benchmark --dir "$minds/together" --workers 1 --out /tmp/added-dev.json
python -m neurogenesis.mind.gist_size_benchmark --dir "$minds/together" --ways 1 2 wide1 --workers 1 --out /tmp/listener-dev.json
```

Both versions of each brain learn from the same films with close-ups, pointing lessons and descriptions. The `together` version uses fixed word effects and can get extra pointing lessons on weak relations. The `operations` version learns the effects and skips that refresher. Both are then taught conversation, events and the other skills. The comparison covers these complete training paths. In the earlier `--everything` experiment, the brain also played with objects during pretraining.

For the current `--directions-only` comparison, both fixed-rule copies start the 300 invented word lessons at the **same** point in the pre-skill random stream. This prevents prior consumption of random draws by the relation refresher from changing the initial draw. Which words still need to be learned can itself differ. The 300 lessons are identical in both conditions. In contrast, the original training compares two complete paths. Word learning can consume different numbers of draws before sleep, so the replay samples can differ even for the same seed.

#### Do the same objects attract attention?

The [attention check on the current checkpoints](../results/directions_after_skills_dev.json) uses the speech cortex before and after the other skills are taught. It bypasses dialogue and scores the position of the selected object. The original episode and pointing lessons excluded certain pairs. Later skill lessons have no such restriction. At each stage a separate copy gets 300 lessons with “wug” and “blick”. This measures whether the model can still learn these words. It does not test how long it remembers them after learning.

Training and scoring used `2257606`, which preserves random draws and sensory calibration on reload. Across the two stages we matched 18,144 individual choices, including mistakes. Each cell averages the rates from four development seeds. The last column compares the two paths **after** skill training. The intervals use the paired differences across seeds and can extend beyond the limits of a percentage.

| Question | Fixed before | Fixed after | Learned before | Learned after | Learned minus fixed after, points (paired 95% interval) |
|---|---:|---:|---:|---:|---:|
| Direct | 88.16% | 88.16% | 89.35% | 89.35% | +1.19 (−0.14 to +2.51) |
| Two steps in English | 10.42% | 4.63% | 92.70% | 92.70% | +88.07 (+83.59 to +92.55) |
| Invented direction words | 19.40% | 19.40% | 91.31% | 91.31% | +71.92 (+43.12 to +100.72) |

With learned effects, all 9,072 choices stayed the same. Fixed rules changed 370 choices. On repeated English directions 181 went from right to wrong, three from wrong to right and 184 from one wrong position to another. Seed 4 accounted for 367 of these 368 changes. The mean change was −5.79 points (−24.10 to +12.51). No fixed-rule model got a complete group of four right on these questions at either stage. The two remaining changes involved invented words on seed 3. One answer improved and one got worse.

In a [second comparison](../results/invented_draws_dev.json) we held the post-skill fixed-rule network and the 300 invented-word lessons constant. Using the post-skill random stream in `teach_invented` instead of passing `rng=before.rng` changed all 848 choices on seed 1, from 52 correct to 248. Nothing changed on the other seeds. Averaging the four rates gave 25.17% instead of 19.40% (+5.78 points, paired 95% interval −12.61 to +24.17). This difference comes from the starting draws for the additional lessons, so the table uses matched draws.

The [earlier check](../results/directions_after_skills_legacy_dev.json) used files that restarted their random draws at the seed. The direct and two-step scores were the same. For invented words the fixed-rule models scored 12.32% both times with no switches, compared with 91.31% for learned effects. The [restart comparison](#can-a-restart-change-which-object-a-new-word-selects) reproduced both 12.32% and 19.40% from the same initial network arrays. Those earlier models were trained at `97f0ff1`. Skill training used `6e64c3c` for fixed rules and `86f80d8` for learned effects on seeds 1 and 2, and `e18aedf` for both on seeds 3 and 4. Both stages were scored at `99b0765`.

#### What changed on seed 4?

A [separate check](../results/direction_refresher_dev.json) isolated the short refresher on weak relations, using the current checkpoints. The per-seed results, including changed choices, reproduced the [earlier check](../results/direction_refresher_legacy_dev.json) exactly. For each two-step question in `direction_benchmark.blocks`, keep the scene, order and cue. Take out one occurrence of “the one left of” or “the one right of” and move the target one place back toward the reference. Score both questions before skill training, after calling `revisit_relations(model, seed)` alone on a fresh reload, and after full skill training. The single step ends in the two middle positions equally often. Two steps end in all four positions equally often. Compare each row across training stages.

On seed 4 the fixed model initially read “left” as the first position. The refresher changed this to the relation “one place left”. The fixed parser keeps only the first relation in a question. This helps explain why learning the intended single step cost it a shortcut on repeated steps.

| Correct on seed 4 | Before | Refresher alone | After all skills |
|---|---:|---:|---:|
| One place left, out of 384 | 20 | 353 | 354 |
| Two places left, out of 384 | 183 | 6 | 6 |
| One place right, out of 384 | 340 | 340 | 340 |
| Two places right, out of 384 | 24 | 24 | 24 |

Across four seeds, fixed one-step accuracy rose from 76.66% to 87.56% (+10.90 points, paired 95% interval −23.66 to +45.47). The learned model stayed at 92.17%. On seed 4, the refresher alone and complete training agreed on 767 of 768 answers at each distance. The large effects on this one seed point to a specific failure of the fixed parser. The four-seed uncertainty gives little support for removing the refresher.

#### Do the gains carry into a mixed conversation?

The [eight-mind comparison](../results/mind_operations_dev.json) tested the `2257606` models on development seeds 1–4. The table gives mean accuracy across seeds, with paired differences in percentage points computed before rounding. Of 81 comparisons, four had 95% intervals entirely above zero, all on combined object questions. The remaining 77 included zero. These are exploratory intervals without adjustment for multiple comparisons. The first five rows use the original combined questions, which have [strong position shortcuts](#can-a-direction-alone-give-away-the-answer).

| Task | Fixed | Learned | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|
| Two moves in the same direction | 6.25% | 94.63% | +88.37 | +79.62 to +97.13 |
| Next to an object described by a quality and a negation | 86.50% | 93.67% | +7.17 | +5.58 to +8.76 |
| Left or right of a quality and a negation | 85.50% | 92.17% | +6.67 | +1.40 to +11.94 |
| Left or right of a negated description | 92.80% | 96.79% | +3.98 | +2.39 to +5.57 |
| Next to a negated description | 94.33% | 97.35% | +3.02 | −1.21 to +7.25 |
| One negation | 97.50% | 96.50% | −1.00 | −3.91 to +1.91 |
| Same question about another object | 71.03% | 71.10% | +0.08 | −1.42 to +1.57 |
| All turns, second set of wordings | 96.99% | 97.56% | +0.57 | −1.26 to +2.40 |
| All turns, third set | 95.17% | 94.89% | −0.28 | −1.03 to +0.46 |
| Acknowledging a removal, third set | 72.64% | 67.64% | −5.00 | −20.91 to +10.91 |
| Comparing objects during mixed conversation | 91.62% | 95.19% | +3.57 | −7.79 to +14.94 |
| Fetching the desired object | 98.12% | 97.50% | −0.63 | −2.61 to +1.36 |

On each set of wordings, each model had 40 conversations. With the second set, 118 of 160 conversations were flawless with fixed word effects, compared with 124 of 160 with learned effects. On the third set the counts went from 107 to 105. The follow-up row comes from a separate test of repeating a question about another object.

During mixed conversation, **15 of the 18 answer categories had identical accuracy on every seed**. The differences in object comparisons were concentrated on seed 4. Correct choices rose from 125 to 130 out of 137 overall, and from 42 to 43 out of 43 for just-named objects. The learned model missed one more fetch on seed 1.

The file records how many trials contributed to each answer rate in `one_talk_trials`. The examiner asks what happened to an object only after the model has fetched it. Both versions answered every such follow-up correctly, but the fixed models had 157 opportunities and the learned ones had 156. A separate temperature question also requires a clear hot or cold case. Across all mixed trials, including these conditional questions, the totals were 2,569/2,643 and 2,573/2,642. When the brain itself asked what an unfamiliar object was, both versions got 48/48. That item has no user request to route to a skill, so only its answer is graded.

#### Does a larger listener understand more?

The [listener comparison](../results/gist_sizes_dev.json) at `2257606` starts from four saved `together` minds. Each time we retrain the part that guesses the intent of an utterance. The usual lesson setting is about 1,400 examples per kind. We doubled the setting to 2,800 or kept it at 1,400 and added triples of words and more distant pairs. All three listeners have access to the scene.

Each listener faced the same 488 development items as the other two at that seed. The table gives equal weight to each of 23 kinds of request, then averages across the four seeds. “Asks” includes saying it does not know. The last two columns allow up to two replies to a request for clarification. The counts give each item equal weight, so the rates and counts use different denominators.

| Listener | Mean synapses used | Right at first | Asks | Wrong | Right in the end | Correct items in the end |
|---|---:|---:|---:|---:|---:|---:|
| Default | 1,198,536 | 71.93% | 3.31% | 24.76% | 73.47% | 1,597/1,952 |
| More lessons | 1,590,696 | 71.49% | 1.69% | 26.82% | 72.08% | 1,582/1,952 |
| Wider | 2,567,502 | 70.93% | 2.38% | 26.69% | 71.73% | 1,576/1,952 |

Against the default, accuracy after clarification changed by −1.39 percentage points with more lessons (paired 95% interval −5.10 to +2.31) and −1.74 with the wider listener (−4.80 to +1.31). Both intervals include zero. The wider listener scored lower on all four seeds. None of the three clearly led on the six groups of real utterances, which averaged between 89.13% and 89.40% after clarification. The timing fields include different amounts of contention, so they do not establish which variant trains fastest.

The default got 53 out of 64 “how” questions right immediately, compared with 42 with more lessons. On “make” requests, correct first attempts rose from 32 to 42. These groups were selected after seeing the scores. The [scorer](../neurogenesis/mind/free_talk_benchmark.py) checks whether “how” selects the right skill and object while leaving the scene alone. It does not grade the explanation itself. For “make” it checks the selected skill, the object, the story and the requested quality in the reply.

A [paired replay](../results/listener_replay_dev.json) matched the same prompts and scenes before comparing the two lesson settings. On “how”, extra practice lost 12 previously correct first attempts and gained one. Of those 12 losses, eight went to general conversation and four went to “make”. On “make” it kept all 32 previously correct first attempts, gained eight from general conversation and two from “how”. Once clarification was allowed, “how” fell from 58 to 45 correct and “make” rose from 38 to 42. The [kernel comparison](engine-performance.md#does-listener-training-also-reproduce-the-same-spikes) reproduced these choices under both builds.

### Conversation and the dictionary

A conversation uses the model saved under `--memory` if present. Use a new name when switching checkpoints and a separate file for `--every-skill`. The command adds `.npz` to a new name if needed. Copy the entire set of files that share the memory’s stem. A basic conversation can include `.talk.npz`, `.sensory.npz`, `.consequences.npz`, `.family.npz` and `.happenings.json`. A full mind also saves `.mind.npz`, a diary and its other skills. The command checks the selected archive before downloading speech and refuses to overwrite companions left behind when the main archive is missing. On a resumed save it also checks the enabled story, library and photo files before rebuilding a skill. For example, keep both `.teller.npz` and `.request.npz` for stories. Photo names live in `.photos.asking.npz` alongside `.photos.npz` and an optional `.photos.talker.npz`. The background speech learner fills in missing knowledge without replacing a session’s saved word classes.

In a command-line check, a save without `--every-skill` refused to overwrite the full mind and left all 14 files unchanged. In the correct mode the mind heard “i soak the pillow” and “the girl kicked the bell”. After saving and starting a new process without the training checkpoints, it recalled who kicked the bell and that the pillow was wet. A read-only session left all 16 files, including the new family and event records, unchanged.

Follow-up questions are enabled by default. A repeated question must have a plausible referent and two competing interpretations. A request for confirmation expires when another skill answers. If the listener asks whether to remove an object, “yes” followed by an event can confirm the removal. Reversing the order leaves the object alone. An explicit correction beginning “in other words” can restore the pending question. Regression tests cover interruptions by the photo, event, story and library skills. The experimental training that asks whether an unfamiliar verb removed something is off in the normal CLI.

Use `gpt-talk --dictionary` to look up unfamiliar words in the bundled [WordNet 3.0 dictionary](../neurogenesis/language/WORDNET-LICENSE.txt). Its 35,055 entries are an external reference. The lookup and comparison of definitions happen outside the spiking model. The word store and the dictionary can be used together.

In the original meaning test, a word with no sensory quality could earn credit from a guessed yes, no or object. In current runs the desired outcome for these items is “asked”. Only a clarification about the actual word counts. An arbitrary answer is wrong. Keep these scores separate from the historical dictionary reports.

#### When should the brain ask again?

In the [four-seed comparison](../results/added_dev.json) at `2257606`, enabling follow-ups raised accuracy from 70.99% to 80.14% on questions that repeat a request about a different object (+9.15 points, paired 95% interval +7.70 to +10.60). With every skill enabled, the effect on all conversation turns was much smaller. Accuracy stayed at 97.35% on the second set of wordings and rose from 94.92% to 95.08% on the third. Each set used 30 conversations per model. Dictionary lookup left these aggregate scores unchanged.

The [word-by-word comparison](../results/dictionary_senses_dev.json) uses the conversation part of each saved mind with follow-ups and the word store enabled. It skips words the listener already recognizes. For each remaining word we score three questions, each on a fresh copy. The percentages average seeds equally. The counts below pool questions.

| Desired outcome | No dictionary | Dictionary | Strict majority |
|---|---:|---:|---:|
| Correct answer for a known kind of sensory quality | 48.90% | 57.83% | 53.67% |
| Clarification for a word with no matching quality | 74.82% | 70.66% | 72.45% |

On 963 questions about sensory qualities, lookup turned 75 clarifications and 11 wrong answers into correct responses. Four clarifications became wrong answers. The net accuracy change was +8.93 points (+7.78 to +10.09). On 381 questions with no matching quality, lookup replaced 16 useful clarifications with errors, nine for “gray” and seven for “rare” (−4.17 points in clarification rate, −6.41 to −1.93). These words are marked as having no suitable quality in this test.

The usual lookup chooses the quality with the most votes when there is a unique leader. To test a stricter rule, apply `Dictionary._pointed_to` to each eligible sense individually. Require a single quality to win more than half the senses, counting unresolved senses in the denominator. Apply the rule again if the usual lookup tries a stem. This recovered seven clarifications for “rare” but lost 40 correct answers on sensory questions. Of those 40, 35 became clarifications and five became errors. The loss was 4.15 points (−4.71 to −3.60), while the change in appropriate clarifications was +1.79 (−0.34 to +3.92). The strict rule remains experimental.

A separate lookup with no conversation used all 124 development words. The dictionary directly identified the expected quality for 43 of 83 sensory words. Removing definition text and keeping the links between senses gave 33. Using the first eligible sense gave 32, and the strict majority rule gave 26. A conversation can also answer using knowledge in the word store, so these isolated counts measure a different ability.

### Comparing with an ordinary transformer

Install `python -m pip install -e ".[baseline]"` only for this separate comparison. In the [historical run](research/against_a_transformer.md), packing a batch into fixed-size arrays could omit targets. In a [four-seed check](../results/ordinary_batch_coverage_dev.json), the old code dropped targets from 69 of 25,600 rows in the pointing stage and 789 of 25,600 with descriptions. The corrected code kept all 51,200 rows. For each seed the two packers received the same 100 batches of 64 examples per stage. Each started a batch at the same random state. The original sampler advanced the data stream for the next batch. The sampling and replay streams are now separate. This check measures data coverage. The historical accuracy figures have not been recomputed with the correction.

The models get the same number of sensory examples per stage, pointing sentences and descriptions. Their sensory draws differ. The ordinary transformer can reuse stored sensations from before naming lessons as examples of the named object. This adds supervision beyond what the spiking learner gets at the time of the original encounter.

The ordinary transformer also restarted the random generator between the plain and busy rooms. The spiking brain continued from the preceding draw. Over four development seeds the two learners consequently heard different descriptions in 22 of the 24 object and seed combinations in the busy room. Both now use the original spiking brain’s sequence.

The historical `only_new` condition retained 12.8% of old names after practicing the six new objects in succession. It changed the number of updates per object from 400 to 60 and the peak learning rate from 0.001 to 0.0002, in addition to changing replay. The new `current_target` comparison keeps both settings equal to `rehearsing` while targeting only the latest object. Either condition can use a familiar object as a distractor. This compares explicit replay at a fixed update budget. It does not measure learning without access to previous examples.

For novelty detection, a response containing no name now has zero name confidence. An equal-confidence pair earns half credit. To print a side-by-side comparison, supply a whole-brain report with a matching set of seeds via `--brain-results`. The separate baseline only needs JAX and Optax when run.

To compare the saved development runs, read their scores by seed. The analysis works without JAX and checks for missing seeds and inconsistent measurements. Positive differences mean more of the named quantity, including contradictions. The interval describes differences across training seeds on these questions. It does not account for trying multiple metrics.

```bash
python -m neurogenesis.transformer.whole_brain_benchmark --brains operations together --workers 1 --out /tmp/whole.json
python -m neurogenesis.transformer.ordinary_benchmark --workers 1 --out /tmp/ordinary.json
python -m neurogenesis.transformer.paired_models --brain-results /tmp/whole.json --ordinary-results /tmp/ordinary.json
```

#### Where do the models differ?

The [two spiking conditions](../results/whole_brain_dev.json) were trained and scored at `a261086`. Both learned to point at objects. “Fixed” assigns words to a fixed set of effects, while “learned” fits the effects of words such as “not” and “next to”. Neither run included the event lessons of `gpt-train --everything`. The [ordinary transformer](../results/ordinary_transformer_dev.json) ran at `e059a18` with the corrected batches and room assignments. It had 383,512 parameters. The [paired comparison](../results/models_paired_dev.json) reports all 178 contrasts from unrounded scores on four development seeds. Run `python -m neurogenesis.transformer.paired_models` without arguments to recompute it from the checked-in files.

| Task | Fixed HNN | Learned HNN | Ordinary | Learned minus ordinary, points (paired 95% interval) |
|---|---:|---:|---:|---:|
| Action choice | 99.54% | 99.54% | 100.00% | −0.46 (−0.58 to −0.35) |
| Object specified by a single quality | 97.50% | 98.00% | 99.00% | −1.00 (−2.30 to +0.30) |
| Object specified by “not” | 97.75% | 96.50% | 52.00% | +44.50 (+33.14 to +55.86) |
| One quality and a negated second quality | 89.25% | 90.75% | 35.50% | +55.25 (+30.18 to +80.32) |
| Object specified by a relation | 97.25% | 97.75% | 63.75% | +34.00 (+31.75 to +36.25) |
| Correct description, taught combinations | 99.22% | 99.35% | 87.24% | +12.11 (+1.42 to +22.80) |
| Correct description, withheld combinations | 84.98% | 85.42% | 49.74% | +35.68 (+24.73 to +46.62) |
| Right object, very noisy senses | 96.48% | 96.88% | 88.54% | +8.33 (−5.35 to +22.02) |
| Right object, vision alone in a busy film | 73.18% | 73.44% | 21.88% | +51.56 (+35.69 to +67.43) |
| New descriptions after an answer, plain room | 76.56% | 79.43% | 53.91% | +25.52 (+11.69 to +39.36) |
| New descriptions after an answer, busy film | 78.65% | 82.29% | 40.62% | +41.67 (+32.29 to +51.04) |
| Familiar names after new lessons, plain room | 99.09% | 99.61% | 96.09% | +3.52 (−1.91 to +8.94) |

The ordinary transformer was slightly ahead on action choice. The two spiking models did better on negation and on vision in busy films. For withheld descriptions, each object and action combination was omitted from the description lessons once across four folds. Giving the ordinary transformer the action-specific list of possible qualities raised its score from 49.74% to 53.04%. Its contradiction rate also rose, from 33.42% to 36.02%. These comparisons involve different ways of representing objects, attending to parts of a picture and deciding what can be said about an action. They cannot isolate the effect of spiking.

Both spiking models asked about all six new objects in each room on every seed. The comparison model was set to ask on each demonstration and then answer without asking again. The table uses its rehearsal schedule. A correct description must name the object in a grammatical answer with at least one expected attribute and no false attributes. The naming score only requires that the object's name occur in the response.

When we compared learned with fixed effects directly, only two of the 90 intervals excluded zero, both for saying a true attribute about an unfamiliar object without inventing another. The gains were +3.26 points (+0.43 to +6.08) with clear senses and +2.21 (+0.80 to +3.63) with noise. Single negation fell by 1.25 points (−4.78 to +2.28). These intervals are exploratory given the number of comparisons. We kept learned effects opt-in.

#### Does the last name take over?

After the [ordinary transformer](../results/ordinary_transformer_dev.json) learned the six new objects, we scored its replies to 192 familiar and 96 new-object questions in a plain room on each of four development seeds. A correct name anywhere in the reply earned credit. Before the six lessons the model named 93.10% of familiar objects correctly.

| Practice per object | Familiar names | New names | Familiar descriptions | New descriptions |
|---|---:|---:|---:|---:|
| Latest target only, 60 updates, peak rate 0.0002 | 9.51% | 17.19% | 2.47% | 9.11% |
| Latest target only, 400 updates, peak rate 0.001 | 0.00% | 16.67% | 0.00% | 9.38% |
| With rehearsal, 400 updates, peak rate 0.001 | 96.09% | 75.78% | 90.23% | 53.91% |

With the update count and peak rate held constant, rehearsal raised familiar naming by 96.09 points (paired 95% interval +91.01 to +101.18) and new naming by 59.11 points (+44.45 to +73.78). In a batch of 64, rehearsal uses 16 examples targeting the latest object, 16 targeting earlier new objects when available, and the remainder from the original lessons. With rehearsal the latest object is still a target in every update, but in fewer examples.

The [order check](../results/ordinary_order_dev.json) helps explain the 16.67%. With only the latest target and 400 updates, “ember” was the last name taught and the sole object name in **all 1,152 replies**. Only 64 of the 384 questions about new objects had that answer. Reversing the lessons made “orange” the last object. It became the first object name in 1,141 replies. The other 11 had no object name. Again, the model named only the last object correctly, and got none of the 768 familiar-object questions right. With rehearsal in reverse order, familiar and new naming reached 96.22% and 77.60%. The intervals for the effects of reversing the order with rehearsal included zero.

To repeat this check, start a new copy of each model after its original 5,000 updates. Follow `ordinary_benchmark.after_answers` in the plain room for both 400-update schedules. For each schedule make a second copy with the same parameters and random state. Reverse the loop over `NOVEL_CONCEPTS` only when teaching. Keep the two views and descriptions per object, the questions and their order fixed. Count tokens in `ordinary_transformer.NOUNS` before scoring the generated reply. The original-order naming and description results at `b50e19c` matched the full benchmark at `e059a18` on every seed.

### Reading and capacity

```bash
python -m neurogenesis.reading.benchmark --workers 1 --out /tmp/books-dev.json
python -m neurogenesis.language.size_benchmark --sizes 1 2 --heard 100000 --workers 2 --out /tmp/grammar-dev.json
```

Both commands fetch their corpora on first use. See [the paired book-reader results](book_reader.md) for the two-seed rerun and the effect on rankings. The book reader allows inhibition from the preceding prediction to decay before the next one. Its probability calibration excludes positions reserved for unknown words and the start of a sentence.

#### Do more connections help with word order?

Each [sentence circuit](../results/grammar_sizes_dev.json) used 400,000 utterances from AO-CHILDES to group words and find frequent cues. It learned order from the first 100,000. The size setting changes both the number of available cues and the limits on frequent words. For comparison, [a trigram model](../results/grammar_trigram_dev.json) counted word sequences in the first 100,000 or all 400,000 utterances. Its estimates fall back to shorter contexts when a longer sequence was absent.

| Method | Grammar | Vocabulary | Adjacent swaps |
|---|---:|---:|---:|
| Default circuit, 0.81 million synapses in use | 73.00% | 52.58% | 91.33% |
| Size 2 circuit, 1.50 million in use | 71.98% | 54.24% | 91.23% |
| Trigrams, 100,000 utterances | 63.75% | 53.52% | 91.50% |
| Trigrams, 400,000 utterances | 65.43% | 60.42% | 92.77% |

The larger circuit lost 1.02 grammar points (paired 95% interval −2.01 to −0.03). The largest change was on sentences about the simulated world (−2.12, −3.30 to −0.94). Its vocabulary gain of 1.66 points was uncertain (−4.16 to +7.47). The default circuit beat the longer trigram run by 7.57 points on grammar (+6.26 to +8.88) and trailed it by 7.84 on vocabulary (−13.64 to −2.03). A high score on neighboring word swaps did not predict which model judged the broader grammar pairs best.

In a [check for whole sentences repeated from training](../results/grammar_overlap_dev.json), we removed a practice pair for every model if either token sequence occurred in any seed's 400,000 utterances. This removed one of 1,880 grammar pairs and seven of 117 vocabulary pairs. We also removed one of 2,400 swap pairs, using each seed's own training sample. Grammar changed by at most 0.05 points. The default circuit still led the longer trigram run on grammar (+7.58 points) and trailed on vocabulary (−8.54). This check leaves shared phrases and patterns in place.

To reproduce, use the size command above with a fresh `--dir`. The eight circuits were trained at `2e4d5bc`. For each seed, call `corpus.split_childes(seed, 400000)` and fit `grammar_benchmark.ThreeWords` on each prefix of the training split. Pass the `Pair` entries of `dev_items()` to `language_test.scoring.evaluate`. Scores average topics within each source, then sources within each section. For swaps, use the first 600 held-out utterances, calling `corpus.swapped` with one `np.random.default_rng(seed)` in order. Award half credit for a tie. All intervals compare four paired seeds, with no adjustment for multiple comparisons.

#### Earlier instruction and grammar trials

In the [offline instruction experiment](../results/instruction_sizes_practice.json), four seeds each learned word classes from 2,000 commands. With 500 versus 2,000 of those commands for learning order, accuracy on 285 adjacent swaps rose from 95.4% to 98.2% at the default size (+2.81 points, paired 95% interval +2.02 to +3.60). The larger circuit reached 97.5% (−0.61 points against default, −1.32 to +0.09). A trigram model reached 98.6%. This test measures word order in short commands. Reproduce it with `python -m neurogenesis.language.instruction_sizes --out /tmp/instructions.json`.

The historical grammar trials used four practice seeds. Increasing exposure from 100,000 to 300,000 utterances changed accuracy by +0.82 percentage points at the default size (95% paired interval −0.54 to +2.18) and +1.67 points at five times the requested capacity (−0.79 to +4.14). Both intervals include zero. The earlier [listener trial](../results/gist_sizes_practice.json) used a previous version of the listener. These results do not justify changing the default sizes.
