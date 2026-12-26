"""
General knowledge, from the head and with pages to look at.

A file has one question on each line, as JSON: quiz questions with all answers that count, and school science questions with
options. With each come the passages that the brain's search found for it, so that both sides can read the same. The brain
goes through many more short passages for a science question than fit in a prompt; there a language model gets the best three for each option.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from neurogenesis.against_llm.chat import Chats, ask_each

QUIZ = "Answer the quiz question with the answer alone: a name, a word or a number, without a sentence around it. Always give an answer, also if you are not sure."
SCIENCE = "Answer the school science question with the letter of the right answer only."
PAGES = " Before the question you see passages that a search has found. They may or may not help."


def plain(text: str) -> str:
    return " ".join(w for w in re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("'s", "")).split() if w not in ("a", "an", "the"))


def looked_up(row: Dict[str, Any]) -> str:
    found = [*row["passages"], *row.get("passages_more_books", ())]
    return "\n\n".join((f"{p['title']}: " if p["title"] else "") + p["text"] for p in found) + "\n\nQuestion: "


def run(chats: Chats, questions: Path, kind: str, pages: bool, n: int) -> Dict[str, List[bool]]:
    """`n` questions of this kind: the first ones of "quiz", and of "science" evenly from all."""
    rows = [row for line in questions.read_text().splitlines() if (row := json.loads(line))["kind"] == kind]
    if kind == "science":                                            # these come sorted from easy to hard
        rows = rows[::max(1, len(rows) // n)]
    rows = rows[:n]
    chats.share((QUIZ if kind == "quiz" else SCIENCE) + (PAGES if pages else ""))
    options = lambda row: "\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(row["options"])) if kind == "science" else ""
    replies = ask_each(chats, [(looked_up(row) if pages else "") + row["question"] + options(row) for row in rows], 24, "\n")
    marks: Dict[str, List[bool]] = {}
    for row, reply in zip(rows, replies):
        if kind == "quiz":
            marks.setdefault("quiz", []).append(plain(reply) in row["answers"])
        else:
            letter = re.search(r"\b([A-H])\b", reply)
            marks.setdefault(row["level"], []).append(letter is not None and ord(letter[1]) - 65 == row["answer"])
    return marks
