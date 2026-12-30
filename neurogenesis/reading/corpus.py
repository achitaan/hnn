"""
Real children's books to read: public-domain texts from Project Gutenberg, in the copy that the
NLTK project distributes. They are fetched once and kept outside the repository.

A book is cut into its stories or chapters, and whole stories are set aside: every fifth one for
testing and the one after it for tuning, so nothing is ever tested on a story the brain has read.
"""

from __future__ import annotations

import io
import os
import re
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SOURCE = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"
BOOKS: Dict[str, str] = {
    "bryant-stories": "Stories to Tell to Children, Sara Cone Bryant, 1918",
    "burgess-busterbrown": "The Adventures of Buster Bear, Thornton W. Burgess, 1920",
    "carroll-alice": "Alice's Adventures in Wonderland, Lewis Carroll, 1865",
}
UNKNOWN = "<unk>"
START = "<s>"

_HEADING = {
    "bryant-stories": re.compile(r"^[A-Z][A-Z ,'.\-]{6,}$"),
    "burgess-busterbrown": re.compile(r"^[IVX]+$"),
    "carroll-alice": re.compile(r"^CHAPTER [IVX]+\."),
}
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,?!;:\"]")


@dataclass
class Story:
    book: str
    title: str
    words: List[str]


def folder() -> Path:
    return Path(os.environ.get("HNN_BOOKS", Path.home() / ".cache" / "hnn-books"))


def fetch() -> Path:
    """The folder with the books, downloading them the first time."""
    where = folder()
    if not all((where / f"{b}.txt").exists() for b in BOOKS):
        where.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=120) as reply:
            archive = zipfile.ZipFile(io.BytesIO(reply.read()))
        for b in BOOKS:
            (where / f"{b}.txt").write_bytes(archive.read(f"gutenberg/{b}.txt"))
    return where


def words_of(text: str) -> List[str]:
    """Lower-case words and punctuation marks; every sentence is followed by the start mark."""
    text = text.replace("_", " ").replace("--", " , ").replace("\u2019", "'").lower()
    out: List[str] = []
    for w in _WORD.findall(text):
        out.append(w)
        if w in ".?!":
            out.append(START)
    return out


def stories_of(book: str, text: str) -> List[Story]:
    stories: List[Story] = []
    title, lines = None, []
    for line in text.splitlines()[1:]:
        if _HEADING[book].match(line.strip()):
            if title is not None:
                stories.append(Story(book, title, words_of("\n".join(lines))))
            title, lines = line.strip(), []
        else:
            lines.append(line)
    if title is not None:
        stories.append(Story(book, title, words_of("\n".join(lines))))
    return [s for s in stories if len(s.words) >= 150]


def load() -> Tuple[List[Story], List[Story], List[Story]]:
    """Stories to read, to tune on, and to test on."""
    where = fetch()
    read, tune, test = [], [], []
    for book in BOOKS:
        text = (where / f"{book}.txt").read_text(encoding="latin-1")
        for i, story in enumerate(stories_of(book, text)):
            (test if i % 5 == 3 else tune if i % 5 == 4 else read).append(story)
    return read, tune, test


def vocabulary(stories: Sequence[Story], size: int) -> List[str]:
    """The most frequent words, with the unknown word first and the sentence start second."""
    counts = Counter(w for s in stories for w in s.words if w != START)
    return [UNKNOWN, START] + [w for w, _ in counts.most_common(size - 2)]


def as_numbers(stories: Sequence[Story], vocab: Sequence[str]) -> List[List[int]]:
    index = {w: i for i, w in enumerate(vocab)}
    return [[1] + [index.get(w, 0) for w in s.words] for s in stories]
