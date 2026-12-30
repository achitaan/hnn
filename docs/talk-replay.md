# Learning question patterns and recalling earlier facts

**HNN gained 30 correct answers in one practice set and 17 in the other, with no losses.** It answered 22 of 24 unfamiliar questions and all 48 dated questions correctly in each set. It outscored Qwen4 answering directly. Thinking-enabled Qwen4 finished four answers ahead in the first set and ten ahead in the second.

This is a development comparison with [the previous PR build](https://github.com/achitaan/hnn/commit/a206fd01511d150a476aa3fe04854b5bb023eb38). We used the same four fixed-rule HNN checkpoints and the same speakers throughout. Each life lasts ten days. We asked all 121 questions on independent copies of the resulting memory. Each Qwen call saw a written history of the same life and the same question, with the benchmark's usual instructions and descriptions of the things in view. HNN experienced each conversation in turn and slept each night. The scoring functions were used only for evaluation.

## What changed

* A speaker can introduce an unfamiliar question and restate it with “in other words”. The [listener](../neurogenesis/conversation/conversation.py) records up to 100 explicit question corrections. It aligns the nouns and qualities shared by the two questions. If different examples show that each position can vary and all corrections agree on the new wording, the listener substitutes the current words. It still has to find the answer in the current scene or memory. The corrections survive a save and reload. Old checkpoints start with an empty list.
* A question about the past could be heard as a request to act. In one replay the user asked about the water’s previous temperature. HNN offered to heat it. [Mind](../neurogenesis/mind/mind.py) now checks whether the question asks about an earlier state before choosing an action. A first clause can supply the time for a following “then”. The [two readings](../neurogenesis/mind/readings.py) can also recognize a fact following a short aside before asking an unrelated clarification.
* [Diary lookup](../neurogenesis/mind/recalling.py) searches back from the requested date, stopping at a removal. To report what someone said on a particular day, it resolves conflicting statements within that day. A later correction cannot erase the evidence for an earlier answer.

These changes affect question interpretation and memory lookup. They leave the spiking kernel, synaptic learning rules, task generator and scorer unchanged.

## How to read the results

We kept the two practice wording sets separate. Both use seeds 1–4. The same 24 invented questions appear in both sets, with different surrounding conversations. They are **24 distinct probes**. We used the first set to diagnose failures. The alternate set tests sensitivity to other phrasings and histories. Both sets are development material. Neither is a new final evaluation.

Each set has 484 answers across 16 types of question. The benchmark averages accuracy across types, giving a six-question type and a twelve-question type equal weight. We also report the raw count correct. Intervals use [paired differences](../neurogenesis/shared/scoring.py) across the four lives. The small sample and the use of these tasks for development limit what the intervals can establish.

## Scores on the same questions

The percentage gives each question type equal weight. The three columns on the right are counts within that type. A dated question can be about the time before a change or the time after it. “Current” asks about the latest state of a changed object.

| Practice set | Model | Correct /484 | Mean by type | Unfamiliar /24 | Dated /48 | Current /24 |
|---|---|---:|---:|---:|---:|---:|
| SECOND | HNN before | 435 | 90.82% | 13 | 35 | 22 |
| SECOND | **HNN updated** | **465** | **96.16%** | **22** | **48** | **24** |
| SECOND | Qwen4-35B-A3B direct | 425 | 88.15% | 14 | 38 | 24 |
| SECOND | Qwen4-35B-A3B thinking | 469 | 96.35% | 16 | 48 | 24 |
| SECOND | Qwen3.5-9B direct | 385 | 81.38% | 13 | 35 | 20 |
| SECOND | Qwen3.5-9B thinking | 380 | 78.19% | 13 | 44 | 20 |
| THIRD | HNN before | 440 | 91.21% | 13 | 40 | 24 |
| THIRD | **HNN updated** | **457** | **94.60%** | **22** | **48** | **24** |
| THIRD | Qwen4-35B-A3B direct | 409 | 85.29% | 15 | 42 | 23 |
| THIRD | Qwen4-35B-A3B thinking | 467 | 96.35% | 20 | 48 | 24 |
| THIRD | Qwen3.5-9B direct | 390 | 82.36% | 11 | 30 | 20 |
| THIRD | Qwen3.5-9B thinking | 378 | 76.63% | 11 | 40 | 18 |

HNN corrected 30 answers in `SECOND` and 17 in `THIRD`. **No previously correct answer became wrong** in either set. The first set improved by 4, 16, 6 and 4 answers across the four seeds. The second improved by 5, 4, 6 and 2. In `SECOND`, eight gains came from the same life, two each on current state, date, reporting a fact and whether it was said. All other gains in both sets concerned unfamiliar questions or past states.

### Where HNN and Qwen differ

Each cell is the updated HNN score minus the comparator’s score in percentage points, averaged equally across question types. Parentheses show the paired 95% Student t interval across lives. Differences use unrounded scores.

| Comparator | SECOND | THIRD |
|---|---:|---:|
| Previous HNN | +5.34 (−0.34 to +11.02) | +3.39 (+1.30 to +5.47) |
| Qwen4 direct | +8.01 (+3.83 to +12.18) | +9.31 (+1.75 to +16.87) |
| Qwen4 thinking | −0.20 (−5.22 to +4.83) | −1.76 (−6.30 to +2.79) |
| Qwen3.5 direct | +14.78 (+10.55 to +19.01) | +12.24 (+8.71 to +15.77) |
| Qwen3.5 thinking | +17.97 (+11.63 to +24.31) | +17.97 (+10.00 to +25.94) |

HNN answered more unfamiliar questions than thinking-enabled Qwen4 and matched it on both measures of changed facts. Qwen4 answered more questions correctly overall. The intervals for that comparison include zero. In `SECOND`, HNN alone answered 12 questions correctly and Qwen4 alone answered 16. In `THIRD`, those counts were 16 and 26. On that set, **whether somebody ever said a fact** (`did`) was the largest gap. HNN got 35/48 and thinking-enabled Qwen4 got 46/48. This question asks about a statement in the history, which differs from establishing a state at a particular time.

### What each change contributed

We ran the same four `SECOND` lives again with just one change applied at a time. Each row shows changes from the previous PR build, paired question by question.

| Changes enabled | Correct /484 | Mean by type | Gained | Lost |
|---|---:|---:|---:|---:|
| Neither | 435 | 90.82% | 0 | 0 |
| Question phrasing | 444 | 93.16% | 9 | 0 |
| Memory and dated questions | 456 | 93.82% | 21 | 0 |
| Both | 465 | 96.16% | 30 | 0 |

The nine and 21 gains were disjoint. The combined build kept all 30, with no additional differences in correctness. All nine gains from wording were on the invented questions. The memory changes corrected 13 past states and the eight other answers on seed 2.

After scoring the two isolated builds we took separate copies of each life, replayed the scene, checked the listener’s normalization and asked the familiar version of the question. The phrasing change yielded the expected wording for all 24 questions, up from zero. Using the familiar questions directly got 21/24 answers right in each isolated build. The same two taste questions that failed with the new wording also failed with the familiar wording. A selection question on seed 2 succeeded only with the invented form. Recognizing the wording is one part of answering. The entire conversation can still follow another path.

## Independent checks

* The [word order probe](../benchmarks/talk/transfer.py) used six different arrangements of two invented words, a quality and an object. After two different corrections, the trained listener put **576/576** questions into the expected familiar form (four seeds × six arrangements × six other nouns × four other qualities). It did this 0 times before teaching, after one example or after the same example twice. Replacing one invented word with a different word produced zero unintended rewrites at every stage. The original listener made zero exact rewrites at every stage. This measures wording alone. Answering still requires interpreting the familiar question.
* A [forward simulation](../tests/test_temporal_history.py) tracked the temperature of one object in 64 saved and reloaded diaries. Over 24 dates, it tested hot and cold questions in both positive and negative form, with corrections, denials, heating, cooling, removals and changes to another object. Where a state was known, both versions got the polarity and source day right on 4,496/4,496 queries. After a removal with no new evidence, the original lookup used stale facts in all 1,648 cases. The new lookup said it did not know in all 1,648. This isolates retrieval. The [conversation](../tests/test_conversation.py) and [recall](../tests/test_recalling.py) tests separately exercise routing, disagreement, updating the scene and saving.

## Qwen settings and limitations

We served the published [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) weights on RunPod with vLLM 0.36.0, default dtype, no added quantization, seed 1 and a 12,288-token context. The 35B runs used an H200 SXM. The 9B runs used an A40 for direct answers and an H100 SXM with thinking enabled. Direct answers were greedy with a 320-token limit. The thinking runs allowed 4,096 additional tokens at temperature 1, top-p 0.95 and top-k 20. We used the [repository's Qwen4 settings](../neurogenesis/against_llm/behind_vllm.py) for high reasoning effort, and enabled thinking with the [recommended 1.5 presence penalty](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md) for the smaller model. An earlier 9B pilot without the penalty reached the limit on 22/121 questions in the first life. We stopped the pilot after that life and excluded it from all scores.

Each of the four Qwen runs returned 968 responses. We kept all responses in the denominator, including clipped and empty replies. The scorer used just the answer following the notes. Qwen4 hit the limit once when answering directly and never with thinking enabled. Qwen3.5 hit it five times when answering directly. With thinking enabled, **164/968** of its responses hit the limit. Of those, 12/83 in `SECOND` and 18/81 in `THIRD` earned credit. If every incorrect clipped answer became correct and everything else stayed fixed, the 9B thinking counts would rise to 451 and 441. This is a sensitivity check. A different budget could change other answers too.

These comparisons measure task accuracy under the stated prompts and budgets. HNN has task-specific rules, perception and persistent state. Qwen gets explicit background rules, descriptions of objects and a complete text history at each call. The runs do not match computational cost or training exposure. The [earlier Qwen report](against_qwen.md) uses different lives and settings. Its results stand separately.

## Reproduce the comparison

The [archive](../results/talk_replay_dev.json) contains prompt and checkpoint digests, per-question marks as bit strings in the original order within each type, and generation settings. Run these commands from the repository root. The first two require no GPU or saved minds.

```bash
python -m neurogenesis.against_llm.paired_talk > /tmp/talk-pairs.json
python -m pytest -q tests/test_paired_talk.py tests/test_temporal_history.py
python -m benchmarks.talk.transfer "$minds/together" --output /tmp/transfer.json
python -m benchmarks.talk.replay updated --brains "$minds/together" --output /tmp/updated.json
```

Use the [mixed skills training procedure](integration.md#comparing-the-same-minds-across-skills) for the `together` minds. Keep the four speakers in `$minds/together/speakers`. The runner trains any missing speaker once. Reuse the same files for all HNN variants. The saved file hashes identify the inputs to this comparison. Retraining may produce different checkpoints.

The setting selects which saved marks to compare against. To change HNN revisions, run the same script by **absolute path** with `PYTHONPATH` set to the other checkout. Use `original` for `a206fd0`, `phrasing` for `ffc71ef` and `updated` for `22878f4`. For `recall`, apply just the change from `22878f4` to `a206fd0`. Use `--seed 1 --wordings SECOND` for a single run.

For Qwen, use separate vLLM servers in turn, binding to localhost. Set `model` and `rev` to the pinned identifier and revision in the archive, `parser` to `qwen4` or `qwen3`, and `seqs` to 128 (64 for 9B direct). The 35B tokenizer requires the code from the pinned Qwen4 revision. Review that code before enabling it.

```bash
extra=()
if [ "$parser" = qwen4 ]; then
    extra=(--trust-remote-code --code-revision "$rev")
fi
vllm serve "$model" --revision "$rev" --tokenizer-revision "$rev" \
  --host 127.0.0.1 --port 9846 --served-model-name eval \
  --max-model-len 12288 --max-num-seqs "$seqs" --max-num-batched-tokens 8192 \
  --enable-prefix-caching --generation-config vllm --disable-log-requests --seed 1 \
  --reasoning-parser "$parser" --language-model-only --disable-flashinfer-autotune "${extra[@]}"
```

With the matching server running, use `python -m benchmarks.talk.replay thinking --output /tmp/thinking.json` or substitute `direct`, `small_direct` or `small_thinking` and a fresh output path. The [runner](../benchmarks/talk/replay.py) uses the [practice generator and scorer](../neurogenesis/against_llm/days_of_talk.py). It prints whether each life reproduced its recorded marks. Sampling and batching can affect the result even with the same seed.
