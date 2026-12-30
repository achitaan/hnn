# Pitfalls: what goes wrong without an error message

Each of these cost somebody time. They were seen in December 2026; check that the code still looks as described.

## The spiking engine
- It reads `net.inv_tau_m`, not `net.tau_m`. Changing `tau_m` on a built network does nothing.
- Plasticity ignores traces below about 0.03. Expectations fainter than that were never corrected and every synapse inflated, until faint ones were replayed now and then at the smallest strength.
- Inputs of 0.003 or less are dropped, and C++ and Python round differently right at that limit. Circuits that add up many weak spikes then give different results in the two.
- Query spikes repeated within about 4 ms add up in coincidence neurons and fire them without a match in memory.
- When neurons compete, pushing them to threshold faster than the inhibition arrives (about 0.05 ms) lets dozens fire and learn at once. The kinds of words fell from 87% to 40% that way, without any error.
- Very short synaptic delays arrive later than asked for, so counts of pushes from spike times are wrong unless delays differ by at least about 0.25 ms.
- Slightly different delays on the synapses of a projection make a run take about twice as long as one shared delay (142 against 74 ms at 505,000 synaptic events).
- Neurons held near a high threshold lose evidence to leak while they are being pushed, so weakly supported words never fire unless each push makes up for it.
- A forced spike with learning on scans all incoming synapses of that neuron, so replay time grows with the number of cue neurons. 4,096 cue neurons scored the same as 16,384 and were about three times faster.
- One long run costs more than several short ones: 4.6 ms for each of 256 words in a run, 1.3 ms with 64.

## Sorters and growing circuits
- A `Sorter` without `ROOMY` lets a kind win that is not even allowed once a sentence has more than about 40 cues.
- Each cue fails to get through 30% of the time in practice, so with a single cue a fixed small number of repeats may teach nothing. Repeat until the answer is clear.
- `Sorter` and `Expecting` grow by doubling. Just past a power of two, half the synapses are unused, and growing from 65,536 to 131,072 cue neurons takes several GB. Sizing once from a counting pass keeps it near 1.6 GB.
- Learning moves synapses towards their limits. At start 0.5 and limit 4 strengthening was 7 times faster than weakening, and speech collapsed until both were made equal at the start.
- `SentenceSorter` starts pushing from the most cues in the batch, so a circuit with few but strong cues was 99% right in batches and 35% one sentence at a time. A fixed ceiling mended it.
- Cues with a tuple inside a tuple come back from a saved `Sorter` as lists, and crash on loading.

## Saving, loading and chance
- The cortex's delays are redrawn from the seed on loading. One random draw more or less while it is built changes every saved brain slightly.
- `SpikingCorticalTransformer` cannot be pickled; use `save_checkpoint`. The `.npz` stores the name of its `.sensory.npz`, so renaming that file breaks loading.
- A listener's random state is not saved, so relearning something on a loaded brain gives other weights than in upbringing. Differences of a few points before and after are chance.
- Neurons assigned in the order of a Python set made the same seed give 79% to 87% in different processes.
- The saved everyday listener fits only the code it was taught with. With older code about 1% of questions were heard; learning it again takes about 4 minutes.
- Each brain gives one fixed description for each object and action, so with about 22 combinations one flipped answer moves its score by 4 to 5 points.

## The one brain
- `Mind` is a subclass of `Conversation`. A new private method with a name already in use silently replaces the older one.
- `Talk` keeps its own list of events beside the diary, so a control wiped only in `Mind` still remembers.
- Judged by one quiet day, stove and freezer pass for one thing, since only cold things were heated. The whole diary has to be asked.
- `Consequences.go_over` once added the day's episodes to the workbench memories in place, and plans tried there fell from 91% to 73% within four tries.
- A brain that moves to a new home must not bring the old home's doings, or it looks for the stove in the old room.
- `LivingHome(seed)` draws how tool dials run. With another seed than the brain's workbench they may run backwards, and errands that need a tool fell to 48%.
- Which sense a quality is about can't be read off what the word brings to mind (hot came out as a taste); the shared `Meanings` know it.

## Measuring
- **Practice wordings flatter.** They overstate fresh ones by 7 to 8 points, and new kinds of wordings cost 10 to 25. The practice sets hid most of the losses that joining skills caused.
- **One set of wordings says little about one kind of question.** The same brains got 79.6% on "where is" in one fresh set and 98.1% in the next.
- **Test sentences written as fresh are sometimes in the lessons word for word.** `test_mind.py`, `test_recalling.py` and `test_test_wordings_are_not_lessons` find such ones.
- **Shuffle the choices.** With the right one always first, ties counted as right and gave 93% where shuffled ones gave 87%.
- **Yes-or-no questions give themselves away** through the quality asked about, unless yes and no are equally likely for each quality. A trigram model scored 90% on "are all of them wet ?" without looking.
- "is it cold ?" about a photo is poorly controlled: always thinking of one thing scores 64.1%. `feel_right_thing` is the fair score.
- `_score_generation` calls any sentence under six words ungrammatical.
- link-parser given many lines at once can lose count of its verdicts, and rejects good sentences with a lower-case "i".
- `explored_plain` and `explored_busy_film` swing by about 10 points from chance even over 8 seeds, and single rounds of curiosity against random play say little.
- Scores of the shared language test compare only under the same lock in `results/language_test_final_uses.jsonl`.

## Running things
- Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` with several processes; otherwise numpy's own threads make them many times slower.
- A brain with stories takes about 2.9 GB, one with an ear 3.7 GB, and teaching an ear 3.4 to 4.3 GB. Three at once fit in 15 GB.
- Raised brains must lie in `<dir>/minds/`. Elsewhere the benchmarks silently raise new ones.
- `mind.benchmark` first raises the brains with a single skill too, over 10 minutes; `run_job` for one part avoids that. `learn_skill(mind, "tools", 0)` takes over 5 minutes.
- A language model and brain jobs at the same time slow each other 10 to 50 times.
- For a language model playing at home through text, a scripted player who knows everything and acts only through that text shows where the text misleads.
- llama-cpp-python 0.3.38 could not load Qwen4 (unknown pre-tokenizer type); llama.cpp's master of 25 December 2026 could.
