# Early language and action experiments

The reports linked here came from earlier branches. They record the model and test items used at the time. A later run with the current brain can give different scores. The standalone experiments below do not change how `gpt-talk --every-skill` handles a conversation.

## Grounding and the shared language test

[PR 21](https://github.com/achitaan/hnn/pull/21) revised the sensory thresholds to distinguish events such as shrinking and disappearing. It also taught the brain again when it mixed up two verbs. Commit `fb8c624` brought those changes into the joined brain. The final report arrived later in `33f04a6`.

* [Grounding](../results/grounding_fourth_final.json) keeps that report's `grounding_final.json` under a separate name. It reuses the questions from the [first report](../results/grounding_final.json). On eight seeds, accuracy on new combinations went from 94.0% to 94.7%, and accuracy on reworded questions went from 90.3% to 92.0%.
* [Conversation](../results/grounded_talk_fourth_final.json) compares the third and fourth versions on the same set of fresh questions. Overall accuracy rose from 88.7% to 90.5% across 30 kinds of questions. Identifying who acted in a reported event fell from 47.4% to 40.2%. Without hearing the question, the fourth version scored 15.8%.

The [usage log](../results/language_test_final_uses.jsonl) includes six historical measurements recovered from two branches. Four came from `results/language_test_final_uses_verbs.jsonl` in [PR 20](https://github.com/achitaan/hnn/pull/20) (`6d01df4`). They cover a baseline and three runs with the event listener on the earlier test (`d9a4f790384e`). Two came from [PR 23](https://github.com/achitaan/hnn/pull/23) (`a5b97fc`). They record the second and third tests of the grounded talker on the later items (`9a7cdd955153`). Topic scores informed further work on each branch. Treat these as repeated uses. The [test guide](../neurogenesis/language_test/README.md) explains which items to use for development.

## Acting on an invented verb

[PR 20](https://github.com/achitaan/hnn/pull/20) also included a second experiment. In the six-room home, a [person](../neurogenesis/world/home_people.py) does three things and describes one using a new verb. The [Doer](../neurogenesis/brain/doing.py) then gets a command such as “gorp the lemon” on a new day. It has 40 actions. The brain learns which event the verb describes and how its own actions change the world. A hand-written rule treats the observed change as a goal and uses the same vocabulary of effects for the other person and the brain.

The [original report](../results/doing_final.json) used eight independently trained brains and eight verbs. With one demonstration per verb, success was 40.9% with the whole sentence and 45.1% with names alone. After ten demonstrations the scores were 77.3% and 65.9%. With the correct goal supplied, success was 85.9%. These scores used the earlier `Actor`. The recovered code comes from the final files at `6d01df4` and uses the hand-written verb table already on the main branch.

The earlier benchmark reused an actor across conditions. Even with learning disabled, actions update its counts of prior attempts. Each condition now starts each trial with the same post-play experience and the same random seed for that trial. Its attempt counts, diary and plans are private to the trial.

For the [current development run](../results/doing_independent_dev.json), four freshly trained brains each played for 800 steps. Each was then tested on eight verbs on six new days, with a limit of 40 actions per command. This gives 192 trials per condition, paired by brain and day.

| Demonstrations per verb | Whole sentence | Names alone | Verb alone | Copy the observed steps |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 59.4% | 36.5% | 38.5% | 6.3% |
| 3 | 73.4% | 51.0% | 41.7% | 9.4% |
| 10 | 94.8% | 68.2% | 42.2% | 9.4% |

After ten demonstrations, whole sentences gave 182 successes against 131 for names alone, a gain of 26.56 percentage points (95% paired interval 17.84 to 35.28 across seeds). Supplying the correct goal gave the same success count for every verb on every seed. Random actions succeeded 13.0% of the time. After one demonstration, whole-sentence results varied from 37.5% to 87.5% across brains. The estimated gain from one to ten demonstrations has a wide interval (−0.59 to 71.43 points). These are development results on four brains. The earlier final report used different seeds, actor code and evaluation conditions.

To run the current [benchmark](../neurogenesis/benchmarks/doing_benchmark.py) on development seeds 1–4, use

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m neurogenesis.benchmarks.doing_benchmark \
  --workers 1 --brains "$(mktemp -d)" --out /tmp/doing-dev.json
```

The separate event-listener experiment used different question sets in each report. In order, the [first](../results/events_final_fewer_wordings.json), [second](../results/events_final_before_reminding.json), [third](../results/events_final_fewer_questions.json) and [fourth](../results/events_final.json) measured 54.6%, 67.7%, 96.3% and 96.9% across all questions. The first three sets became development material.

## Finding words in continuous speech

The [listening package](../neurogenesis/listening/) from [PR 27](https://github.com/achitaan/hnn/pull/27) (`20ddb41`) starts with an uninterrupted sequence of sounds. `WordFinder` learns from pauses and unexpected transitions. A pair of spiking neurons decides whether each sound ends a word. `WordMemory` counts plausible words and adjacent pairs. `WordRace` uses conduction delays to choose a sequence of words. For audio, `RunningEar` estimates sound probabilities from recordings and `WordHearer` matches them to words. These two acoustic stages run on numerical features and counts. The separate `neurogenesis.hearing` package handles isolated words in spoken conversation.

The [original results](../results/word_finding_final.json) and [comparison with word competition](../results/word_finding_final_compete.json) report word F1 over eight seeds. Both ends of a word must be correct. Word competition used these held-out examples for the third time. On syllables it hurt performance in development, so the final comparison used individual sounds only.

| Input | WordFinder | With word competition | Competition without vowel information |
| --- | ---: | ---: | ---: |
| Child-directed speech, dictionary sounds | 70.6% | 83.8% | 79.0% |
| Books read aloud, aligned sounds | 47.0% | 65.0% | 61.1% |

[Recorded speech](../results/word_finding_recordings_final.json) was harder. Word F1 on ten readers was 23.2% with a labelled ear and 9.1% with an unlabelled ear. In a [second run](../results/word_finding_recordings_final_words.json), giving the labelled ear a vocabulary learned with 150,000 extra story phrases brought F1 to 37.5% on the same readers and 28.3% on sixteen new speakers. A boundary counted as correct within 30 ms. This comparison changes the amount of training data as well as the method.

### What counts as a boundary

The recording benchmark keeps pauses found by the ear. Inside each stretch it judges predicted boundaries against the original times, matching each at most once within 30 ms. The new “pauses alone” control leaves every such stretch intact. For the simple transition counters, the benchmark tunes a threshold on the training readers. It needs to move the word endings onto boundaries between the sounds it heard. Previously one ending could mark every nearby sound boundary, even when the sounds were perfectly aligned. It now matches in time order, choosing the largest number of distinct pairs and then the smallest total timing error. This avoids using the only available boundary for the next word. The random control alone receives the test set’s average rate of breaks. All tuned controls get only sound identities and lengths for the test recordings.

To isolate that conversion, take the aligned sounds of each utterance, use their end times as candidate boundaries, and keep word ends that coincide at millisecond precision. As in `read_aloud()`, split at 100 ms pauses and at the end of the recording. Exclude each utterance’s final boundary. The [loader](../neurogenesis/listening/speech.py) retained 115,139 sounds in the training pool and 30,112 in development. The [conversion](../neurogenesis/listening/recordings_benchmark.py) produced these counts with perfect input.

| Readers | Utterances | Word ends | Old marks | Corrected marks |
|---|---:|---:|---:|---:|
| Training pool of 24 | 4,564 | 27,215 | 28,890 | 27,215 |
| Six development readers | 970 | 7,059 | 7,518 | 7,059 |

Each development seed uses 19 of the 24 available training readers. These counts cover the whole pool. They measure label conversion only. Neither the scoring of the actual timestamps nor the spiking learner depends on these converted labels.

### Checking both ends of each word

The original `words` score assumes that every stretch begins and ends at a word boundary. It omits speech the ear skipped and can count a short silence as a third word between two real words. The benchmark keeps that score for comparison. The separate `ordered_words` score changes only how nearby breaks are paired. For example, with true breaks at 100 and 140 ms, guesses at 127.5 and 157.5 ms can both be correct. Matching the nearest break first loses one.

The new `word_spans` score compares each pair of consecutive predicted boundaries, including the start and end of the stretch, with non-silent word intervals in that recording. Both times have to be within 30 ms. Each interval gets at most one match. A missed recording still contributes every word to the recall denominator. With two correct words and an extra prediction for the silence between them, precision is 2/3, recall is 2/2 and F1 is 80%. The historical measure gives 100% in this example.

The development set has 8,029 word intervals in 389 recordings from six readers. Its 400 interior gaps shorter than 100 ms are excluded from the reference words. Every ear and method uses the same set of intervals. The alignments are automatic, and normalization uses the full set of recordings for each reader. This tests offline segmentation, with no assessment of whether the words were identified correctly.

### Results on recordings from six readers

The [recorded-speech comparison](../results/word_finding_recordings_dev.json) ran at `8f65dcb` on four development seeds. Each seed used 19 training readers. A labelled ear learned which sounds occurred when. The word finder paired with it first heard dictionary pronunciations of speech addressed to children, unless indicated. The unlabelled ear learned its own sound groups and started without this preparation. It could listen again to its training readers. The labelled system used separate folds to produce sound estimates for the word finder's lessons. The two paths therefore differ in several ways.

| Ear and method | Historical F1 | Span precision | Span recall | Span F1 |
|---|---:|---:|---:|---:|
| Labelled, pauses alone | 0.58% | 2.24% | 0.28% | 0.49% |
| Labelled, PUDDLE | 15.47% | 11.84% | 22.15% | 15.43% |
| Labelled, no prior clear speech | 15.27% | 11.87% | 22.24% | 15.37% |
| Labelled, best sound guess only | 19.72% | 19.06% | 20.73% | 19.85% |
| Labelled, several sound guesses | 21.17% | 20.36% | 22.57% | 21.38% |
| Labelled, learned vocabulary | 34.00% | 31.32% | 36.59% | 33.75% |
| Unlabelled, best sound guess only | 7.93% | 5.17% | 4.78% | 4.88% |
| Unlabelled, several sound guesses | 8.44% | 4.46% | 10.75% | 6.26% |

The table gives the mean of the four scores for each column. Using several guesses increased span F1 on the labelled path by 1.53 points (paired 95% interval +1.10 to +1.96) and on the unlabelled path by 1.38 (−1.14 to +3.90). On the latter path recall increased but precision fell. Matching a whole vocabulary raised the labelled result another 12.37 points (+11.32 to +13.41). This version also heard 150,000 story utterances in dictionary sounds. All four seeds reused the six development readers, so the intervals describe variation across training draws on this set.

### Reproducing the speech experiments

The [development scores](../results/word_finding_dev.json) show sensitivity to sound errors. On books, replacing 10% of aligned sounds at random lowered word F1 from 42.4% to 26.4%. On the final test, automatically choosing the initial bias for a break scored 9.5% on books compared with 47.0% for a bias chosen on development speech.

Run these synthetic tests offline from the repository root.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -q tests/test_doing.py tests/test_listening_benchmark.py tests/test_running_ear.py tests/test_word_finder.py tests/test_word_memory.py tests/test_word_race.py
```

For the real-speech development benchmarks, install the speech extra. The [data loader](../neurogenesis/listening/speech.py) fetches corpora on first use into `~/.cache/hnn-speech` or `$HNN_SPEECH`. Allow space for hundreds of MB of recordings. The optional final recording test also uses the TIMIT sample, which has non-commercial terms. The repository stores only scores.

```bash
python3 -m pip install -e '.[speech]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m neurogenesis.listening.benchmark --processes 1
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m neurogenesis.listening.recordings_benchmark --processes 1
```

### Does competition help on new utterances?

In this [development run](../results/word_finding_competition_dev.json), each of four brains heard 16,000 utterances from the Brent corpus without word boundaries. All four were tested on the same 4,000 other utterances. After converting both sets to the readers' phoneme alphabet, 41.6% of those test utterances repeated a complete sound sequence from that brain's training set. The remaining 58.4% could still contain familiar words and phrases.

Both variants of word competition start with the same `WordFinder` decisions. The table gives mean word F1 across seeds. The last column shows the change from `WordFinder` to competition with the vowel rule, in percentage points.

| Utterances | WordFinder | Competition without vowel rule | Competition with vowel rule | Paired change (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| All 4,000 | 69.33% | 78.03% | 84.13% | +14.80 (12.52 to 17.08) |
| New sequence, 2,333–2,339 | 69.66% | 79.54% | 85.05% | +15.39 (13.81 to 16.97) |
| Repeated sequence, 1,661–1,667 | 68.19% | 72.58% | 80.76% | +12.58 (6.15 to 19.00) |

The gain persists on new sound sequences. The hand-written vowel rule also matters. On the full set, adding it to competition raised F1 by 6.10 points (3.01 to 9.20). The intervals use [paired differences](../neurogenesis/shared/scoring.py) across the four training draws. They describe variation on this development set, with the same dictionary pronunciations and bias of 2.3 for a break. They do not establish accuracy on new speakers or raw recordings.

To repeat this check on development seeds 1–4, use

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m neurogenesis.listening.benchmark \
  --processes 1 --settings 'sounds to babies' \
  --only 'then its words compete' 'then its words compete, any sound may be a word' \
  --out /tmp/word-finding-dev.json
```

### Matching word prefixes in recorded speech

The optional `words in mind` comparison uses a vocabulary learned from sound sequences. Each sound has three successive parts. The decoder used to repeat the same work separately for prefixes and for unfamiliar sounds. It now stores the scores for one part side by side, advances all candidates in one pass and reuses the previous frame’s ending scores. It keeps each candidate’s start frame and the original rule for ties. This change is confined to [the vocabulary search](../neurogenesis/listening/word_memory.py).

The table times `WordHearer._may_end` only. It excludes acoustic training, feature extraction and the final search over sequences of words. These are single-thread CPU times on Linux, using the median of five alternating runs of 120 frames after one warm-up. The previous code is at `1a41ac3`.

| Vocabulary | Distinct prefixes | Previous | Updated |
|---|---:|---:|---:|
| 64 | 269 | 17.1 ms | 7.5 ms |
| 2,000 | 7,017 | 105.8 ms | 46.7 ms |
| 10,000 | 32,193 | 511.7 ms | 244.3 ms |
| 20,000 | 64,297 | 947.2 ms | 471.9 ms |

In the largest case, peak allocations traced by Python fell from 19.6 to 15.6 MiB. For each row, use `random.Random(47)` to draw a length from 1 through 8, that many symbols with replacement using `choices` on the strings “0” through “38”, then an occurrence count from 4 through 50. Assign the count to the word, overwriting any duplicate, until the requested vocabulary size is reached. Symbol “39” is silence. Use `np.random.default_rng(47)` to draw a 120 by 120 transition matrix as the log of uniform draws between 0.05 and 0.95, then 120 by 120 frame scores from a normal distribution with mean −6 and standard deviation 5.

The candidate IDs, starting frames and scores agreed exactly on all four sizes and in another 350 small tests, half of them with tied scores. A separate check used seed 1, the first three of the 19 training readers, 10,000 story utterances and the first two recordings from each development reader. The vocabulary contained 2,572 words. On 12,916 frames the two searches took 7.51 and 3.33 CPU seconds. Every candidate score, ID and start frame matched, as did all 519 intervals after choosing a sequence, including unknown speech and pauses.

With the full training set of 19 readers and 150,000 story utterances, the [four-seed comparison](../results/word_prefix_search_dev.json) used the same 12 development recordings for timing. Each row times 12,916 frames. We called the earlier and updated search in alternating order by recording. All three candidate arrays agreed in shape, dtype and values. The last column gives the time for the updated search over all 288,965 development frames.

| Seed | Previous, 12 recordings | Updated, 12 recordings | Updated, 389 recordings |
|---|---:|---:|---:|
| 1 | 26.35 s | 11.93 s | 271.98 s |
| 2 | 28.11 s | 12.51 s | 288.04 s |
| 3 | 31.43 s | 13.95 s | 323.03 s |
| 4 | 32.77 s | 13.55 s | 294.16 s |

Mean CPU time on the 12 recordings fell from 29.67 to 12.99 seconds, a **2.28×** speedup. For each seed we checked the 12 aggregate measurements over all 389 recordings against the original evaluation at `8f65dcb`. They agreed exactly, including the counts of proposed, matched and reference words. Mean F1 for matching both ends of a word was 33.75%. This check does not compare every candidate on the remaining 377 recordings.

### Memory used to connect the word neurons

The original construction compared every possible word with every other one. The sparse construction connects each word directly to candidates starting where it ends. Both have exactly the same ordered pairs of neurons. At a maximum word length of 14 sounds, peak traced allocations during construction changed as follows on Python 3.12.

| Positions | Synapses | Original | Sparse |
| ---: | ---: | ---: | ---: |
| 200 | 43,225 | 37.60 MiB | 3.83 MiB |
| 500 | 110,425 | 234.14 MiB | 9.33 MiB |

These are `tracemalloc` peaks around `WordRace(14)._build(positions)` after imports. The retained arrays took the same space. A separate check trained both implementations on the same 1,000 synthetic utterances and compared 200 new utterances (random seed 125, the eight words in `tests/test_word_memory.py`, one to seven words per utterance, 15% of training boundaries flipped). Both emitted 85,298 spikes across training and testing and returned the same boundaries. Each segmented 196 of 200 test utterances exactly.

### Preparing spike events

`WordFinder` now prepares the input times for a batch of decisions together and keeps a numeric array of learning rates as its vocabulary grows. The event engine still processes individual spikes. On a single CPU thread, median process time over five alternating runs went from 2.22 s to 0.96 s for training and inference together. All runs returned the same boundaries, learned identical weights and emitted 215,223 spikes. This measurement excludes downloads, data conversion and word competition.

For that comparison, use `speech_for("sounds to babies", 1, False)` with the first 1,800 training and 400 development utterances, map each set through `named_like_readers`, and pass their sound sequences to `WordFinder(seed=1, head_start=2.3, n_cues=64)`. Time construction, `listen` on the training set and `breaks` on the development set with `time.process_time()`.
