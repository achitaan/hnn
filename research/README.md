# Scripts and raw scores of the experiments

Kept for reference. What they showed is in `docs/research/` and section 6 of `AGENTS.md`. The maintained code is in `neurogenesis/`, with its scores in `results/`.

## `scripts/`
Throwaway scripts, as they were run. Nobody maintains them: they are terse, expect files in `/tmp` that are gone, and fit the code of their day.

| Folder | What for | Became |
|---|---|---|
| `word_boundaries/recorded-sound` | cutting recorded speech into sounds and words; `output.txt` has one run | PR 27, `neurogenesis/listening/` |
| `word_boundaries/word-memory` | hearing recordings with known words in mind | PR 27, `neurogenesis/listening/` |
| `nights` | do names and words survive days without sleep? | PR 29, `conversation/nights_benchmark.py` |
| `overhearing` | the shared language test for a brain that only overheard | PR 28 |
| `carry_over` | what is learned in one skill and used in another, first look | PR 42, `benchmarks/carry_over_benchmark.py` |
| `round_3_join` | finding and mending what joining PRs 51 to 58 broke | PR 60 |
| `against_qwen` | the first comparison with Qwen3.5 | PR 61, `neurogenesis/against_llm/` |

## `raw/`
Unpack with `tar xJf <file>`.
- `qwen4_new_world_replies.tar.xz` (23 MB unpacked): every reply of Qwen4-35B-A3B, with and without thinking, and the brain's, in the new-world test. In summary: `results/against_qwen_new_world.json` and `docs/against_qwen.md`.
- `earlier_scores.tar.xz` (3.5 MB): scores per brain that newer versions in `results/` replaced or summarise. They cover hearing with the whole brain, steps of the round 3 join, the first tasks for Qwen, the smaller Qwen models in the new world, the language test for the overhearing brain, and the first version of learning from real speech.
