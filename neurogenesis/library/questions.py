"""
Questions from outside the brain's world, written by people who never heard of it.

  science     ARC (Clark et al. 2018, CC BY-SA 4.0): American school tests, three to five answers to choose from
  general     TriviaQA (Joshi et al. 2017): quiz questions by people who write quizzes, answered in one's own words

(WebQuestions was tried first, on its practice questions only: too many have no answer that stays right, such as
"what going on in afghanistan right now?".)

`practice` is for lessons, `tuning` for choices, `spare` for questions that a brain never had before, `final` only for reporting: it was fixed here before anything was
tuned, and nobody has looked at it. The 300 science questions of `final` are the ones the Qwen models were asked.
The questions are downloaded on first use and must not be committed.
"""

from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from typing import List, NamedTuple, Sequence, Tuple

import numpy as np

from neurogenesis.library.encyclopedia import CACHE

ARC = "https://ai2-public-datasets.s3.amazonaws.com/arc/ARC-V1-Feb2018.zip"
QUIZ = "https://huggingface.co/datasets/mandarjoshi/trivia_qa/resolve/main/rc.nocontext/{}-00000-of-00001.parquet"
PARTS = ("practice", "tuning", "final")
FINAL_SCIENCE = (("Easy", 200), ("Challenge", 100))
FINAL_GENERAL, TUNING_GENERAL, PRACTICE_GENERAL, SPARE_GENERAL = 400, 600, 12000, 400


class Choice(NamedTuple):
    question: str
    options: Tuple[str, ...]
    answer: int
    level: str


class Open(NamedTuple):
    question: str
    answers: Tuple[str, ...]


def _fetched(url: str, name: str):
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def arc_file():
    return _fetched(ARC, "arc.zip")


def _arc(level: str, part: str) -> List[Choice]:
    with zipfile.ZipFile(arc_file()) as z:
        rows = [json.loads(line) for line in z.read(f"ARC-V1-Feb2018-2/ARC-{level}/ARC-{level}-{part}.jsonl").splitlines()]
    out = []
    for row in rows:
        q = row["question"]
        out.append(Choice(q["stem"], tuple(c["text"] for c in q["choices"]), [c["label"] for c in q["choices"]].index(row["answerKey"]), level))
    return out


def science(part: str) -> List[Choice]:
    if part != "final":
        return [q for level, _ in FINAL_SCIENCE for q in _arc(level, {"practice": "Train", "tuning": "Dev"}[part])]
    out = []
    for level, n in FINAL_SCIENCE:
        rows = _arc(level, "Test")
        out += [rows[int(i)] for i in np.random.default_rng(0).permutation(len(rows))[:n]]     # as in the comparison with Qwen
    return out


def general(part: str) -> List[Open]:
    import pyarrow.parquet as parquet

    name = "validation" if part == "final" else "train"
    table = parquet.read_table(_fetched(QUIZ.format(name), f"quiz_{name}.parquet"), columns=["question", "answer"])
    order = np.random.default_rng(20261225).permutation(table.num_rows)
    here = {"final": slice(FINAL_GENERAL), "tuning": slice(TUNING_GENERAL), "practice": slice(TUNING_GENERAL, TUNING_GENERAL + PRACTICE_GENERAL),
            "spare": slice(-SPARE_GENERAL, None)}[part]
    return [Open(row["question"].strip(), tuple(dict.fromkeys(plain(a) for a in (row["answer"]["value"], *row["answer"]["aliases"]) if plain(a))))
            for row in table.take(order[here]).to_pylist()]


# -- Marking ------------------------------------------------------------------------
def plain(text: str) -> str:
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("'s", "")).split() if w not in ("a", "an", "the"))


def is_right(said: str, answers: Sequence[str]) -> bool:
    """Whether it is one of the names the answer goes by, give or take "the", as TriviaQA marks it."""
    return plain(said) in answers
