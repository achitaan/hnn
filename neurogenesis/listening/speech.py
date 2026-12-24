"""
Real speech without spaces, for finding words in it. Nothing of it is stored in this repository:
`python3 -m neurogenesis.listening.speech` fetches it into ~/.cache/hnn-speech (or $HNN_SPEECH).

- What parents and others said to babies (the Brent corpus, 28,391 utterances), written as sounds and
  syllables from a pronouncing dictionary, as prepared by Phillips and Pearl. Every word is therefore
  always pronounced the same way.
- LibriSpeech test-clean (40 people reading books aloud), as the sounds that a forced aligner heard in the
  recordings. An utterance ends wherever the reader was silent for a tenth of a second.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

ROOT = Path(os.environ.get("HNN_SPEECH", Path.home() / ".cache" / "hnn-speech"))
SOURCES = {   # repository, commit, folder
    "babies": ("https://github.com/alecristia/cdswordseg", "5d61dfccbb7331a8408a9ec40b2437fb4659b0e4", "algoComp/algos/phillips-pearl2014/syllable-conversion/original"),
    "books": ("https://github.com/MontrealCorpusTools/aligned-librispeech", "5143690d1a6ebcd37b7f4d1b0f9fa8c83944aba5", "librispeech_aligned"),
    "recordings": ("https://github.com/MontrealCorpusTools/aligned-librispeech", "5143690d1a6ebcd37b7f4d1b0f9fa8c83944aba5", "librispeech_test_clean"),
}
SILENT = ("sil", "sp", "")
TUNING_FROM, FINAL_FROM = 20000, 24000   # utterances to babies: learn from those before, test on those after


class Heard(NamedTuple):
    sounds: Tuple[str, ...]
    ends: Tuple[bool, ...]   # whether a word ends after each sound but the last; for scoring only


def fetch(name: str) -> Path:
    url, commit, folder = SOURCES[name]
    to = ROOT / name
    if not (to / folder).exists():
        to.mkdir(parents=True, exist_ok=True)
        git = ["git", "-C", str(to)]
        if not (to / ".git").exists():
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "remote", "add", "origin", url], check=True)
        subprocess.run([*git, "sparse-checkout", "set", "--no-cone", f"/{folder}/"], check=True)
        subprocess.run([*git, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit], check=True)
        subprocess.run([*git, "checkout", "-q", commit], check=True)
    return to / folder


def _joined(words: List[List[str]]) -> Heard:
    sounds = tuple(x for w in words for x in w)
    ends = [i == len(w) - 1 for w in words for i in range(len(w))]
    return Heard(sounds, tuple(ends[:-1]))


def said_to_babies(unit: str) -> List[Heard]:
    """All utterances, in order, as runs of "sound"s or "syllable"s."""
    folder = fetch("babies")
    syllable: Dict[str, str] = {}
    for line in (folder / "unicode-dict.txt").read_text(encoding="utf8").split("\n"):
        if "\t" in line:
            spelled, sign = line.split("\t")
            syllable[sign] = spelled
    out = []
    for line in (folder / "brent9mos-unicode.txt").read_text(encoding="utf8").split("\n"):
        words = [[syllable[sign] for sign in w] for w in line.split(" ") if w]
        if words:
            out.append(_joined(words if unit == "syllable" else [list("".join(w)) for w in words]))
    return out


def _tiers(path: Path) -> List[List[Tuple[float, float, str]]]:
    """Words and sounds of one recording, each with its start and end in seconds."""
    pattern = re.compile(r'xmin = ([\d.]+) *\n\s*xmax = ([\d.]+) *\n\s*text = "(.*?)"')
    return [[(float(a), float(b), x) for a, b, x in pattern.findall(tier)] for tier in path.read_text(encoding="utf8").split("item [")[2:4]]


class Recording(NamedTuple):
    path: Path                                # 16 kHz
    word_ends: List[float]                    # seconds; for scoring only
    sounds: List[Tuple[float, float, str]]    # start, end, sound; for a taught ear only


def recordings(names: List[str]) -> Dict[str, List[Recording]]:
    """What these readers read, as recorded."""
    audio, times = fetch("recordings"), fetch("books")
    out: Dict[str, List[Recording]] = {}
    for name in names:
        for path in sorted((times / name).glob("*.TextGrid")):
            words, sounds = _tiers(path)
            ends = [b for (_, b, x), (_, _, y) in zip(words, words[1:]) if x != "<eps>" or y != "<eps>"]
            sounds = [(a, b, "silence" if x in SILENT else re.sub(r"\d", "", x)) for a, b, x in sounds]
            out.setdefault(name, []).append(Recording(audio / name / f"{path.stem}.wav", ends, sounds))
    return out


def read_aloud() -> Dict[str, List[Heard]]:
    """For each reader, everything read, as sounds."""
    out: Dict[str, List[Heard]] = {}
    for path in sorted(fetch("books").glob("*/*.TextGrid")):
        words, sounds = _tiers(path)
        word_ends = {round(b, 3) for _, b, x in words if x != "<eps>"}
        run: List[Tuple[str, bool]] = []
        for a, b, x in sounds + [(0.0, 9.0, "sil")]:
            if x not in SILENT:
                run.append((re.sub(r"\d", "", x), round(b, 3) in word_ends))
            elif b - a >= 0.1 and run:
                out.setdefault(path.parent.name, []).append(Heard(tuple(s for s, _ in run), tuple(e for _, e in run[:-1])))
                run = []
    return out


def readers(names: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """The readers to learn from, to tune on, and for the final test."""
    names = sorted(names)
    random.Random(0).shuffle(names)
    return names[16:], names[10:16], names[:10]


# The dictionary of the speech to babies writes sounds in one letter; the readers' sounds are named as here.
_NAMES = dict(zip("iIEe@acoUuRx^YWOptkbdgCJsSzZfTvDhnmGlrwyj", (
    "IY IH EH EY AE AA AO OW UH UW ER AH AH AY AW OY P T K B D G CH JH S SH Z ZH F TH V DH HH N M NG L R W Y Y"
).split()))


def named_like_readers(heard: List[Heard]) -> List[Heard]:
    """Speech to babies in the readers' names for sounds."""
    return [Heard(tuple(_NAMES[x] for x in h.sounds), h.ends) for h in heard]


def misheard(heard: List[Heard], share: float, seed: int) -> List[Heard]:
    """The same utterances with a share of the sounds replaced by any other sound."""
    rng = random.Random(seed)
    every = sorted({x for h in heard for x in h.sounds})
    return [Heard(tuple(rng.choice(every) if rng.random() < share else x for x in h.sounds), h.ends) for h in heard]


if __name__ == "__main__":
    print(len(said_to_babies("sound")), "utterances to babies,", sum(map(len, read_aloud().values())), "read aloud")
