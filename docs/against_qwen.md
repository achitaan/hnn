# The brain against Qwen

26 December 2026. The aim is a small brain that beats much larger language models at what it does. This is how far that is, tested on Qwen, a family of open language models by Alibaba. The test is `neurogenesis/against_llm`; every mark is in `results/against_qwen_new_world.json` and `results/against_qwen_known_world.json`.

**In short:** the brain (11 to 20 million connections, depending on its parts) beats Qwen4-35B-A3B (35 billion parameters) at remembering ten days of talk as long as Qwen answers straight away, and loses once Qwen may think first. In errands in a strange home it is far ahead of Qwen without thinking and probably ahead of Qwen with it. In general knowledge it is far behind.

## A new world: ten days of talk, twenty days in a strange home

Both sides go through the same things in the same order and are then asked the same. The brain lives through it. Qwen gets it as text in its prompt: all of it, only the last three days, or nothing (to see what can be guessed).

- **Talk.** People tell facts, change them, do things with things, name new things and use invented words, some once and some three times. Then come 121 questions.
- **Home.** It has nine tools nobody explains. The brain lives there for twenty days and tries things out; all it does and feels is written down as a journal, which is what Qwen reads. Then come errands of ten kinds, most of which need a change to a thing, a measurement, a name, or one of the unknown tools.

### Talk

Right answers in %, 8 lives with 121 questions each unless noted. The test wordings changed twice while PR 60 was made, so each column has its own questions, named after the commit they are from. **Compare within a column only.**

| | `65f522e` | `df37be6`, the brain before PR 60 |
|---|---|---|
| Brain | **93.1** | **91.3** |
| Qwen4-35B, thinking, whole history | 96.3 | 96.9 |
| Qwen4-35B, no thinking, whole history | 87.0 | 85.5 |
| Qwen4-35B squeezed to 2 bits, no thinking, whole history | 87.0 (4 lives) |  |
| Qwen3.5-4B, no thinking, whole history |  | 69.0 (1 life) |
| Qwen4-35B, thinking, last three days | 36.1 | 36.6 |
| Qwen4-35B, no thinking, last three days | 34.9 | 35.0 |
| Qwen4-35B, thinking, no history | 7.4 | 7.6 |
| Qwen4-35B, no thinking, no history | 9.6 | 9.5 |

The brain against Qwen4 with the whole history, as differences with 95% intervals over the 8 lives: without thinking the brain leads by 6.1 points (+3.1 to +9.0) on `65f522e` and 5.9 (+3.0 to +8.7) on `df37be6`. With thinking Qwen leads by 3.2 (0.6 to 5.7) and 5.5 (3.2 to 7.9).

The newest wordings (`286fc2a`, in `main` now) replaced some that the brain's lessons already held. Both sides are being asked again with those.

By kind of question (wordings of `65f522e`):

| | Brain | Qwen4-35B, thinking | no thinking |
|---|---|---|---|
| A fact that stayed the same | 100 | 100 | 94 |
| A fact that changed: how it is now | 100 | 100 | 92 |
| ... and how it was before | 100 | 100 | 65 |
| Something said not to be so | 100 | 96 | 83 |
| What became of a thing somebody did something to | 91 | 88 | 75 |
| When it was said | 100 | 100 | 88 |
| What was said about a thing | 100 | 98 | 81 |
| "Did I ever tell you that ..." | 82 | 94 | 96 |
| To what somebody did it | 90 | 100 | 98 |
| Who did it | 94 | 100 | 98 |
| What was said on an earlier day | 97 | 78 | 72 |
| Never told: does it say so? | 91 | 100 | 79 |
| Open wordings | 88 | 100 | 100 |
| A new thing | 100 | 100 | 100 |
| An invented word | 98 | 96 | 94 |
| New ways to ask | 60 | 92 | 79 |

### Errands: Qwen's part is not finished

One errand of each of ten kinds in 8 homes, so 80 for each row, the same ones. The brain is the one before PR 60 (`df37be6`). More errands with Qwen are still running, so its scores here are **partial**.

| | Right |
|---|---|
| Brain | **92.5%** (74 of 80; 90.9% of all 800 it was given) |
| Qwen4-35B, thinking, whole journal | 81.2% (65 of 80) |
| Qwen4-35B, no thinking, whole journal | 40.0% (32 of 80) |
| Qwen4-35B, no thinking, last three days | 37.5% (30 of 80) |

The brain's lead is +52.5 points without thinking (95% interval over the homes +37.8 to +67.2). With thinking it is +11.2 (-2.5 to +25.0), which could still be chance. Thinking Qwen does everything asked in five kinds; it loses on `gauge` (1 of 8: finding out what an unknown measuring tool tells) and `measure` (4 of 8).

## General knowledge

Qwen4-35B-A3B without thinking, 100 questions of each kind, one run. The brain knows none of this itself; it looks things up in its library.

| Right, % | From its head | With pages |
|---|---|---|
| Quiz: Qwen4 | 66 | 71 |
| Quiz: brain | 0 | 36 |
| School science: Qwen4 | 99 | 93 |
| School science: brain | 25 (guessing) | 54 |

The two do not see quite the same. In the quiz both start from the same 12 passages in the same order, but the brain looks its ten best candidates up again. In science the brain goes through up to 150 short passages for each option; Qwen gets the best three for each option from the encyclopedia and the best three from 14 million science sentences. The brain's numbers are from [PR 58](https://github.com/achitaan/hnn/pull/58).

## The brain's own small world, against Qwen3.5

The brain of `main` at 339dc3f and three smaller Qwen models, without long thinking. Qwen was told in its prompt what every thing in this world is like, how to answer, and got examples of good answers.

| Right answers, % | Brain | Qwen3.5 0.8B | Qwen3.5 4B | Qwen3.5 9B |
|---|---|---|---|---|
| Parameters | 11 million connections | 752 million | 4,206 million | 8,954 million |
| Ten-turn conversations, each turn | **95.6** | 50.3 | 87.2 | 86.4 |
| Conversations without any mistake | **64.6** | 3.1 | 18.8 | 21.9 |
| Which thing is meant ("not", "next to", and both) | 87.5 | 50.0 | 76.1 | 84.1 |
| Descriptions nobody ever told them | 86.3 | 43.8 | 85.9 | 87.5 |
| Shared language test | 89.6 | 76.7 | 93.6 | **94.1** |
| Errands in a strange home | **90.6** | not run | not run | 50.0 |
| School science, easy | 28 (guessing) | 78.0 | 99.5 | **99.5** |
| School science, hard | 25 (guessing) | 52.0 | 89.0 | **91.0** |

Bold marks a clear lead of the brain over the 9B model or the other way round. Qwen wins the language test mostly on grammar (88.7 against 72.4). The brain gets "left of the one left of the hot one" right 2% of the time (9B: 81%); the version in PR 34 learned this and gets 98%, but it is not in this brain. These errands are of older kinds and were given in an earlier text version of the home, which is not in the repository.

## What to keep in mind

- **The world is the brain's own kind of world.** It was raised for these tasks and Qwen was not. This shows that a small model can win at home, not that it is smarter in general.
- **Part of the brain's skill is written by hand**, above all how it carries out an errand. In return Qwen has walking, retries after slips, and the names of everyday things done for it. A perfect player who acts only through the text does 120 of 120 practice errands.
- **What to try in the home was the brain's choice.** Qwen reads about it but could not choose.
- **Marks were changed after looking at Qwen's answers.** Several true answers in other words had counted as wrong, for instance "no, you never said it is hard". The changes only help Qwen; the brain's score stayed the same.
- **The wordings are not all fresh for the brain.** `df37be6`'s had been used once to report on its memory (PR 54). Some of `65f522e`'s turned out to be in its lessons, which flatters it; `286fc2a` replaced those.
- **The compressed Qwen4 was asked before one sentence was added to its instructions**, on what heating and cooling also do.
- **"New ways to ask" and "never told" can partly be guessed:** without any history Qwen gets about 45% and 100% there.
- **The runs are not all alike.** Each was done once, except Qwen's talk on `df37be6`, done twice: 85.5 and 85.7 without thinking, 96.9 and 96.3 with it.

## Running it

`python3 -m neurogenesis.against_llm.benchmark --help` explains the test. Models run here with llama.cpp (`--gguf`), on a graphics card with vLLM (`neurogenesis.against_llm.behind_vllm`; the full-size runs above, thinking up to a set number of tokens before each reply), or behind an API that costs money (`--url`, which needs a spending limit). No paid API has been called. Qwen4-35B-A3B at 2 bits needs a llama.cpp from 25 December 2026 or later.

For Qwen4 Max I estimate $23 without thinking and about $90 with 1,500 tokens of thinking for each reply, for everything on this page, at $1.50 for a million tokens read and $4.50 written ([Alibaba's prices](https://www.alibabacloud.com/help/en/model-studio/qwen4-max.md)).
