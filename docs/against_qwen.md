# The brain against Qwen

The [new conversation comparison](talk-replay.md) covers learning an unfamiliar question and recalling a fact after it changes. It includes fresh runs of Qwen4-35B-A3B and Qwen3.5-9B on the same development histories as HNN. The earlier evaluation below used different lives.

26 December 2026. The aim is a small brain that beats much larger language models at what it does. This is how far that is, tested on Qwen, a family of open language models by Alibaba. The test is `neurogenesis/against_llm`; every mark is in `results/against_qwen_new_world.json` and `results/against_qwen_known_world.json`.

**In short:** the brain (11 to 20 million connections, depending on its parts) beats Qwen4-35B-A3B (35 billion parameters) at remembering ten days of talk as long as Qwen answers straight away, and loses once Qwen may think first. In errands in a strange home it beats Qwen both ways, though with thinking the lead comes from two kinds that need measuring. In general knowledge it is far behind.

## A new world: ten days of talk, twenty days in a strange home

Both sides go through the same things in the same order and are then asked the same. The brain lives through it. Qwen gets it as text in its prompt: all of it, only the last three days, or nothing (to see what can be guessed).

- **Talk.** People tell facts, change them, do things with things, name new things and use invented words, some once and some three times. Then come 121 questions.
- **Home.** It has nine tools nobody explains. The brain lives there for twenty days and tries things out; all it does and feels is written down as a journal, which is what Qwen reads. Then come errands of ten kinds, most of which need a change to a thing, a measurement, a name, or one of the unknown tools.

### Talk

Right answers in %, 8 lives with 121 questions each unless noted. The test wordings changed twice while PR 60 was made, so each column has its own questions, named after the commit they are from. **Compare within a column only.**

| | `286fc2a`, newest | `65f522e` | `df37be6`, the brain before PR 60 |
|---|---|---|---|
| Brain | **89.1** | **93.1** | **91.3** |
| Qwen4-35B, thinking, whole history | 95.2 | 96.3 | 96.9 |
| Qwen4-35B, no thinking, whole history | 84.4 | 87.0 | 85.5 |
| Qwen4-35B squeezed to 2 bits, no thinking, whole history |  | 87.0 (4 lives) |  |
| Qwen3.5-4B, no thinking, whole history |  |  | 69.0 (1 life) |
| Qwen4-35B, thinking, last three days |  | 36.1 | 36.6 |
| Qwen4-35B, no thinking, last three days |  | 34.9 | 35.0 |
| Qwen4-35B, thinking, no history |  | 7.4 | 7.6 |
| Qwen4-35B, no thinking, no history |  | 9.6 | 9.5 |

The first column counts most: its wordings are in `main` now, and none of them is in the brain's lessons. Some of `65f522e`'s were, which may have flattered the brain. Differences with the whole history, with 95% intervals over the 8 lives:

| Brain minus Qwen4, points | `286fc2a` | `65f522e` | `df37be6` |
|---|---|---|---|
| Qwen not thinking | +4.6 (+2.4 to +6.8) | +6.1 (+3.1 to +9.0) | +5.9 (+3.0 to +8.7) |
| Qwen thinking | -6.1 (-8.6 to -3.6) | -3.2 (-5.7 to -0.6) | -5.5 (-7.9 to -3.2) |

By kind of question (wordings of `286fc2a`):

| | Brain | Qwen4-35B, thinking | no thinking |
|---|---|---|---|
| A fact that stayed the same | 100 | 100 | 98 |
| A fact that changed: how it is now | 100 | 100 | 90 |
| ... and how it was before | 84 | 94 | 59 |
| Something said not to be so | 100 | 96 | 83 |
| What became of a thing somebody did something to | 91 | 84 | 84 |
| When it was said | 96 | 100 | 79 |
| What was said about a thing | 69 | 90 | 70 |
| "Did I ever tell you that ..." | 82 | 96 | 96 |
| To what somebody did it | 90 | 100 | 98 |
| Who did it | 94 | 100 | 96 |
| What was said on an earlier day | 97 | 75 | 50 |
| Never told: does it say so? | 77 | 97 | 79 |
| Open wordings | 88 | 100 | 100 |
| A new thing | 100 | 100 | 100 |
| An invented word | 98 | 96 | 92 |
| New ways to ask | 60 | 96 | 77 |

The brain's misses in the newest wordings are mostly phrasings that it does not understand: "is there any news of the honey that came from me ?" (it asks what "news" means), and asked how a thing was before a change, it answers how it is now.

### Errands

Three errands of each of ten kinds in 8 homes, 240 for each row, the same ones, with the whole journal in Qwen's prompt. An errand ends after 50 turns. The brain is the one before PR 60 (`df37be6`).

| | Right | Brain's lead, points |
|---|---|---|
| Brain | **90.0%** (216; 90.9% of all 800 it was given) | |
| Qwen4-35B, thinking | 82.1% (197) | +7.9 (+2.0 to +13.9) |
| Qwen4-35B, no thinking | 35.4% (85) | +54.6 (+49.0 to +60.1) |

How much the journal helps Qwen, on 80 of these errands (one of each kind and home; the brain has 74 of them, 92.5%):

| | Whole journal | Last three days | No journal |
|---|---|---|---|
| Qwen4-35B, thinking | 81.2% | 64.6% (79 errands) | not run |
| Qwen4-35B, no thinking | 40.0% | 37.5% | 42.5% |

The last-three-days run with thinking lacks the first `reach` errand in home 1003. On the same 79 errands, Qwen with thinking got 64 right with the whole journal and 51 with the last three days. Giving each home equal weight, the difference was +16.4 percentage points (95% paired interval +12.2 to +20.6). Without thinking, the difference over 80 errands was +2.5 points (−7.2 to +12.2).

Right, of 24:

| | Brain | Thinking | No thinking |
|---|---|---|---|
| `gadget`: needs one unknown tool | 22 | 20 | 5 |
| `gadget_two`: an unknown tool and one more change | 22 | 22 | 1 |
| `gauge`: compare things with an unknown measuring tool | 22 | 6 | 3 |
| `reach`: get at something locked away | 18 | 22 | 0 |
| `fetch` | 21 | 19 | 13 |
| `change` | 22 | 22 | 16 |
| `two_changes` | 22 | 24 | 8 |
| `measure`: compare things with a known tool | 22 | 14 | 12 |
| `ask`: a name only the person knows | 22 | 24 | 12 |
| `look_up`: a name from the notebook | 23 | 24 | 15 |

**With thinking, Qwen loses clearly only on the two kinds that need measuring.** On the other eight together it gets 177 of 192, the brain 172. The brain’s lead was +50.0 points on measuring (95% paired interval +21.2 to +78.8) and −2.6 on the rest (−10.3 to +5.1). This breakdown was chosen after seeing the scores. The intervals describe variation across the eight homes.

Run `python -m neurogenesis.against_llm.paired_home` from the repository root to reproduce the comparisons from saved marks. The script pairs the first errands of each kind in each home. It makes no model or API calls.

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
- **The wordings are not all fresh for the brain.** `df37be6`'s had been used once to report on its memory (PR 54). Some of `65f522e`'s turned out to be in its lessons, which may flatter it; `286fc2a` replaced those, and the brain gets 89.1 there instead of 93.1 (Qwen also gets less, by 1 to 3 points).
- **The compressed Qwen4 was asked before one sentence was added to its instructions**, on what heating and cooling also do.
- **"New ways to ask" and "never told" can partly be guessed:** without any history Qwen gets about 45% and 100% there.
- **The runs are not all alike.** Each was done once, except Qwen's talk on `df37be6`, done twice: 85.5 and 85.7 without thinking, 96.9 and 96.3 with it.

## Running it

`python3 -m neurogenesis.against_llm.benchmark --help` explains the test. Models run here with llama.cpp (`--gguf`), on a graphics card with vLLM (`neurogenesis.against_llm.behind_vllm`; the full-size runs above, thinking up to a set number of tokens before each reply), or behind an API that costs money (`--url`, which needs a spending limit). No paid API has been called. Qwen4-35B-A3B at 2 bits needs a llama.cpp from 25 December 2026 or later.

For Qwen4 Max I estimate $23 without thinking and about $90 with 1,500 tokens of thinking for each reply, for everything on this page, at $1.50 for a million tokens read and $4.50 written ([Alibaba's prices](https://www.alibabacloud.com/help/en/model-studio/qwen4-max.md)).
