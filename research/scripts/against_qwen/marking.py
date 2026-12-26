"""Marks an answer to a line of questions_*.jsonl, the same way as for the brain (neurogenesis/library/questions.py)."""
import re


def plain(text):
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("'s", "")).split() if w not in ("a", "an", "the"))


def is_right(row, said):
    """`said`: for a quiz question the answer alone, in words; for a science question the number of the option, from 0."""
    return said == row["answer"] if row["kind"] == "science" else plain(said) in row["answers"]
