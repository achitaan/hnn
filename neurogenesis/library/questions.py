"""
Questions from outside the brain's world, written by people who never heard of it.

  science     ARC (Clark et al. 2018, CC BY-SA 4.0): American school tests, three to five answers to choose from
  general     WebQuestions (Berant et al. 2013, CC BY 4.0): what people typed into a search box, answered in their own words

`practice` is for lessons, `tuning` for choices, `final` only for reporting: it was fixed here before anything was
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
WEB = "https://huggingface.co/datasets/stanfordnlp/web_questions/resolve/main/data/{}-00000-of-00001.parquet"
PARTS = ("practice", "tuning", "final")
FINAL_SCIENCE = (("Easy", 200), ("Challenge", 100))
FINAL_GENERAL = 400
TUNING_GENERAL = 600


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


def _arc(level: str, part: str) -> List[Choice]:
    with zipfile.ZipFile(_fetched(ARC, "arc.zip")) as z:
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

    name = "test" if part == "final" else "train"
    rows = parquet.read_table(_fetched(WEB.format(name), f"web_{name}.parquet")).to_pylist()
    order = np.random.default_rng(20261225).permutation(len(rows))
    chosen = {"final": order[:FINAL_GENERAL], "tuning": order[:TUNING_GENERAL], "practice": order[TUNING_GENERAL:]}[part]
    return [Open(rows[int(i)]["question"], tuple(rows[int(i)]["answers"])) for i in chosen]


# -- Marking ------------------------------------------------------------------------
def plain(text: str) -> str:
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("'s", "")).split() if w not in ("a", "an", "the"))


def is_right(said: str, answers: Sequence[str]) -> bool:
    """Whether it is one of the answers, give or take "the" and words that only say what sort of thing it is ("Yiddish Language")."""
    said = plain(said)
    sorts = r" (language|languages|time zone|city|county|state)$"
    return bool(said) and any(said == plain(a) or re.sub(sorts, "", said) == re.sub(sorts, "", plain(a)) for a in answers)
