"""
Real speech to children, as heard and as written down with the kind of every word.

`heard_speech` is what the brain listens to: AO-CHILDES, everything said to American children up to
six in the CHILDES archive, about 4.3 million words. `tagged_speech` is only for finding out how
well it did: speech from eleven other or partly the same families in which linguists marked the
kind of every word (UD English-CHILDES). Its test families are Eve, Violet, Emma and Thomas.

Every tagged development and test utterance of four or more words is left out of what is heard.

Both are downloaded when first needed and kept outside the repository, because of their licences
(UD English-CHILDES: CC BY-SA 4.0; AO-CHILDES comes with BabyBERTa, Huebner et al. 2021).
"""

from __future__ import annotations

import os
import re
import shutil
import urllib.request
from pathlib import Path
from typing import List, Tuple

FOLDER = Path(os.environ.get("NEUROGENESIS_TEXTS", Path.home() / ".cache" / "neurogenesis"))
_SOURCES = {
    "aochildes.txt": "https://raw.githubusercontent.com/phueb/BabyBERTa/{AO}/data/corpora/aochildes.txt",
    **{f"ud_{split}.conllu": f"https://raw.githubusercontent.com/UniversalDependencies/UD_English-CHILDES/{{UD}}/en_childes-ud-{split}.conllu"
       for split in ("train", "dev", "test")},
}
_VERSIONS = {"AO": "050688b914afd998d44e5101dbecf9e2d0ff7acc", "UD": "e37d8fafcf99dbb58e49316977790c820b6b50e0"}
PATIENCE = 30.0     # seconds without any answer after which a download is given up

Tagged = List[Tuple[str, str]]     # words with their kinds
_SHORT = re.compile(r"^(.+?)(n't|'s|'re|'ll|'ve|'d|'m)$")
_TWO = {"gonna": ("gon", "na"), "wanna": ("wan", "na"), "gotta": ("got", "ta"), "gimme": ("gim", "me"), "lemme": ("lem", "me"), "cannot": ("can", "not")}
_PAUSES, _MARKS = frozenset(".?!;"), frozenset(",:\"()-")


def _file(name: str) -> Path:
    path = FOLDER / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{name}.{os.getpid()}")
        try:
            with urllib.request.urlopen(_SOURCES[name].format(**_VERSIONS), timeout=PATIENCE) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target)
                size = source.headers.get("Content-Length")
            if size is not None and partial.stat().st_size != int(size):
                raise OSError(f"{name} arrived only in part")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return path


def split_word(word: str) -> Tuple[str, ...]:
    """ "don't" is heard as "do n't", "it's" as "it 's". """
    if word in _TWO:
        return _TWO[word]
    m = _SHORT.match(word)
    return (*split_word(m[1]), m[2]) if m else (word,)


def tagged_speech(split: str, children_too: bool = False) -> List[Tagged]:
    """Utterances of the grown-ups, each word with its universal part of speech."""
    out: List[Tagged] = []
    words: Tagged = []
    speaker = ""
    for line in _file(f"ud_{split}.conllu").read_text(encoding="utf-8").splitlines():
        if line.startswith("# speaker_role = "):
            speaker = line.split(" = ")[1]
        elif not line:
            if words and (children_too or speaker != "Target_Child"):
                out.append(words)
            words = []
        elif not line.startswith("#"):
            i, word, _, kind = line.split("\t")[:4]
            word = word.lower()
            if not i.isdigit() or kind in ("PUNCT", "SYM"):
                continue
            if word == "'t" and words:     # they write "don 't", where we hear "do n't"
                before, its_kind = words[-1]
                words[-1] = (before.removesuffix("n"), its_kind)
                word = "n't"
            words.append((word, kind))
    return out


def said_to_children() -> List[str]:
    """The same utterances as they were written down."""
    return _file("aochildes.txt").read_text(encoding="utf-8").splitlines()


def heard_speech() -> List[List[str]]:
    """Utterances in the order in which children of growing age heard them, one list of words each."""
    tested = {tuple(w for w, _ in u) for split in ("dev", "test") for u in tagged_speech(split) if len(u) >= 4}
    out: List[List[str]] = []
    for line in _file("aochildes.txt").read_text(encoding="utf-8").splitlines():
        utterance: List[str] = []
        for token in (*line.lower().split(), "."):
            if token in _PAUSES:
                if utterance and tuple(utterance) not in tested:
                    out.append(utterance)
                utterance = []
            elif token not in _MARKS:
                utterance.extend(split_word(token))
    return out
