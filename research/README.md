# Scripts and raw scores of the experiments

Kept for reference. What they showed is in `docs/research/` and section 6 of `AGENTS.md`. The maintained code is in `neurogenesis/`, with its scores in `results/`.

## `scripts/`
The links below show earlier scripts as text. Use the maintained modules for reproduction. Several old scripts evaluated input, loaded local pickles or depended on temporary files. Running them on other data could execute untrusted code.

Each folder's notes preserve the source at [1d3a4db](https://github.com/achitaan/hnn/tree/1d3a4dbf188e417809a8451a3c89d5898a463aaf/research/scripts), with trailing whitespace removed.

| Folder | What for | Became |
|---|---|---|
| [`word_boundaries/recorded-sound`](scripts/word_boundaries/recorded-sound/README.md) | cutting recorded speech into sounds and words; `output.txt` has one run | PR 27, `neurogenesis/listening/` |
| [`word_boundaries/word-memory`](scripts/word_boundaries/word-memory/README.md) | hearing recordings with known words in mind | PR 27, `neurogenesis/listening/` |
| [`nights`](scripts/nights/README.md) | do names and words survive days without sleep? | PR 29, `conversation/nights_benchmark.py` |
| [`overhearing`](scripts/overhearing/README.md) | the shared language test for a brain that only overheard | PR 28 |
| [`carry_over`](scripts/carry_over/README.md) | what is learned in one skill and used in another, first look | PR 42, `benchmarks/carry_over_benchmark.py` |
| [`round_3_join`](scripts/round_3_join/README.md) | finding and mending what joining PRs 51 to 58 broke | PR 60 |
| [`against_qwen`](scripts/against_qwen/README.md) | the first comparison with Qwen3.5 | PR 61, `neurogenesis/against_llm/` |

## `raw/`
Unpack with `tar xJf <file>`.
- `qwen4_new_world_replies.tar.xz` holds the replies and scores of Qwen4-35B-A3B in both modes and of the brain in the new-world test. The archive omits the model’s intermediate `thoughts` fields. All other JSON values match the original. See the [report](../results/against_qwen_new_world.json) and [analysis](../docs/against_qwen.md).
- `earlier_scores.tar.xz` (3.5 MB): scores per brain that newer versions in `results/` replaced or summarise. They cover hearing with the whole brain, steps of the round 3 join, the first tasks for Qwen, the smaller Qwen models in the new world, the language test for the overhearing brain, and the first version of learning from real speech.
