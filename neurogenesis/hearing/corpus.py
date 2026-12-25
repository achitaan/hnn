"""
Recordings of real people saying single words, cut out of sentences they read aloud.

From the Multilingual Spoken Words Corpus (Mazumder et al., 2021, https://mlcommons.org/en/multilingual-spoken-words/,
CC-BY 4.0), which was cut from Mozilla Common Voice. Preparing downloads 36 GB, keeps about 2 GB of it, and
takes about 25 minutes:

    pip install soundfile
    OPENBLAS_NUM_THREADS=1 python -m neurogenesis.hearing.corpus --folder /tmp/neurogenesis_speech

Kept are what the inner ear reports for each recording (`loudness.npy`) and who said which word
(`clips.json`). The corpus has no words of one or two letters.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation import goals, held_out_goals, held_out_wordings as held_out
from neurogenesis.conversation.lessons import build_lessons
from neurogenesis.hearing import held_out_spoken
from neurogenesis.hearing.cochlea import BANDS, MOMENTS, cochlea
from neurogenesis.language.childes import heard_speech
from neurogenesis.mind import held_out_wordings as skills_held_out, lessons as skills
from neurogenesis.world.events import EVENTS
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS
from neurogenesis.world.workbench import WORDS as COMPARING

SOURCE = "https://storage.googleapis.com/public-datasets-mswc"
FOLDER = Path("/tmp/neurogenesis_speech")
MOST = 500            # recordings kept of each word

# Words that no lesson and no conversation uses, for learning new words by ear
NEW_WORDS: Tuple[str, ...] = (
    "accepted", "accustomed", "actors", "afraid", "alice", "answer", "argentina", "arrest", "attorney", "average", "aware",
    "basis", "boarding", "boots", "bridge", "business", "calculator", "challenges", "christian", "clumsily", "colorado",
    "consequence", "creative", "customs", "debut", "depend", "digging", "distance", "drug", "edward", "effect", "election",
    "evolution", "extinguished", "file", "finger", "flock", "focus", "folk", "free", "governor", "grace", "grave", "hatch",
    "hill", "hungary", "java", "knife", "lands", "lane", "latin", "loss", "medium", "metropolitan", "mouse",
    "nervous", "numerous", "opening", "oregon", "pages", "pakistan", "parking", "particles", "plus", "pool", "practice",
    "president", "privately", "quick", "race", "reaction", "reception", "regular", "request", "rose", "santiago",
    "ship", "shorts", "significant", "smile", "soul", "spend", "stripes", "tales", "toilet", "transform", "transport", "tribe",
    "vessels", "vice", "virus", "wins",
)


ERRANDS = ("bring", "that", "than", "the", "others", "something", "but", "not")        # what people at home say on errands (`world.living_home`)
COMMON = 300          # words that adults say to children most often, which the ear learns whether a lesson has them or not
STRANGE = 600         # and those after them, to try how it takes words that it does not know
FEW = 150             # recordings kept of words that it is not taught


def _words(texts: Iterable[str]) -> Set[str]:
    """Those that the corpus can have."""
    return {w for text in texts for w in re.sub(r"\{\w+\}s?", " ", text).split() if w.isalpha() and len(w) >= 3}


def _in(*sets: Mapping[str, Sequence[str]]) -> Set[str]:
    return _words(wording for wordings in sets for group in wordings.values() for wording in group)


@lru_cache(maxsize=1)
def _often_heard() -> List[str]:
    heard = Counter(w for words in heard_speech() for w in words)
    return [w for w, _ in heard.most_common(4 * (COMMON + STRANGE)) if w in _words([w])]


@lru_cache(maxsize=1)
def vocabulary() -> Tuple[str, ...]:
    """
    What the ear learns: the words of three letters or more in the lessons of every skill, except about who did what to
    whom, and the most common ones. Words that only test wordings have are not among them.
    """
    words = {w for seed in range(4) for lesson in build_lessons(6000, seed) for w in lesson.words}
    lessons = _in(goals.LESSONS, goals.VERBS, skills.LESSONS) | _words([*words, *CORE_CONCEPTS, *ATTRIBUTE_WORDS, *COMPARING, *EVENTS, *ERRANDS])
    return tuple(sorted(lessons | {*_often_heard()[:COMMON]}))


def strange_words() -> List[str]:
    """Common words that it is not taught."""
    known = {*vocabulary(), *NEW_WORDS}
    return [w for w in _often_heard()[:COMMON + STRANGE] if w not in known]


def said_in_tests() -> Set[str]:
    sets = [v for module in (held_out, held_out_goals, skills_held_out) for k, v in vars(module).items() if k.isupper() and isinstance(v, dict)]
    return _in(*sets, *held_out_spoken.FINAL.values())


class SpokenWords:
    """
    The prepared recordings. People are split once and for all: `learn` (64%) and `sentences` (6%) are
    for learning, `tuning` (10%) for choosing between variants, `final` (20%) only for reporting.
    """

    GROUPS = (("learn", 64), ("sentences", 70), ("tuning", 80), ("final", 100))

    def __init__(self, folder: str | Path = FOLDER):
        folder = Path(folder)
        if not (folder / "clips.json").exists():
            raise FileNotFoundError(f"no recordings in {folder}; run python -m neurogenesis.hearing.corpus --folder {folder}")
        clips = json.loads((folder / "clips.json").read_text())
        self.loudness = np.load(folder / "loudness.npy", mmap_mode="r")
        self.word = np.array([c[0] for c in clips])
        self.person = np.array([c[1] for c in clips])
        self.voice = np.array([c[2] for c in clips])      # as people described themselves
        percent = np.array([int(p, 16) % 100 for p in self.person])
        self.group = np.array([g for g, _ in self.GROUPS])[np.searchsorted([b for _, b in self.GROUPS], percent, side="right")]

    def of(self, words: Sequence[str], group: str, most: int, rng: np.random.Generator) -> np.ndarray:
        """Up to `most` recordings of each word by this group of people."""
        rows = np.flatnonzero(self.group == group)
        by_word: Dict[str, List[int]] = {}
        for i, w in zip(rows, self.word[rows]):
            by_word.setdefault(str(w), []).append(int(i))
        picked = [rng.permutation(by_word[w])[:most] for w in words if w in by_word]
        return np.sort(np.concatenate(picked)).astype(np.int64)


# -- Preparing ------------------------------------------------------------------------------
def _download(url: str, start: int, end: int) -> bytes:
    for attempt in range(6):
        got = subprocess.run(["curl", "-sSf", "-r", f"{start}-{end - 1}", url], capture_output=True).stdout
        if len(got) == end - start:
            return got
        time.sleep(2 ** attempt)
    raise OSError(f"could not download bytes {start} to {end} of {url}")


def _unpacked(url: str) -> io.BufferedReader:
    """The contents of a gzip file on the web, fetched in several parts at once and read in order."""
    head = subprocess.run(["curl", "-sSfI", url], capture_output=True, text=True, check=True).stdout
    size, step = int(re.findall(r"(?im)^content-length: (\d+)", head)[-1]), 64 << 20
    gzip = subprocess.Popen(["gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def feed() -> None:
        with ThreadPoolExecutor(8) as pool, gzip.stdin as pipe:
            starts, waiting = deque(range(0, size, step)), deque()
            while starts or waiting:
                while starts and len(waiting) < 12:
                    a = starts.popleft()
                    waiting.append(pool.submit(_download, url, a, min(a + step, size)))
                pipe.write(waiting.popleft().result())

    threading.Thread(target=feed, daemon=True).start()
    return io.BufferedReader(gzip.stdout, 1 << 22)


def _files(tar: io.BufferedReader):
    """(name, size) of each file; read exactly `size` rounded up to 512 bytes before going on."""
    while True:
        head = tar.read(512)
        if len(head) < 512 or head[0] == 0:
            return
        yield head[:100].split(b"\0")[0].decode(), int(head[124:135].split(b"\0")[0] or b"0", 8)


def _choose(most: Mapping[str, int]) -> List[Tuple[str, str, str, str]]:
    """(file, word, person, voice), at most `most[word]` of each, and two of a word by the same person."""
    rows: Dict[str, List[Tuple[str, str, str, str]]] = {w: [] for w in most}
    tar = _unpacked(f"{SOURCE}/splits/en.tar.gz")
    for name, size in _files(tar):
        data = tar.read((size + 511) // 512 * 512)[:size]
        if name.endswith(("en_train.csv", "en_dev.csv", "en_test.csv")):
            for link, word, valid, person, voice in csv.reader(io.StringIO(data.decode())):
                if word in rows and valid == "True":
                    rows[word].append((link, word, hashlib.sha1(person.encode()).hexdigest()[:12], voice))
    chosen = []
    for word, options in rows.items():
        options.sort()
        order = np.random.default_rng(int(hashlib.sha1(word.encode()).hexdigest()[:8], 16)).permutation(len(options))
        takes: Counter = Counter()
        kept = []
        for clip in (options[i] for i in order):
            takes[clip[2]] += 1
            if takes[clip[2]] <= 2 and len(kept) < most[word]:
                kept.append(clip)
        chosen += kept
    return chosen


def _hear_files(job: Tuple[str, List[Tuple[int, int]]]) -> np.ndarray:
    import soundfile

    path, places = job
    out = np.zeros((len(places), MOMENTS, BANDS), np.float16)
    with open(path, "rb") as f:
        for i, (start, size) in enumerate(places):
            f.seek(start)
            wave, rate = soundfile.read(io.BytesIO(f.read(size)), dtype="float32")
            out[i] = cochlea(wave, rate)
    return out


def prepare(folder: str | Path = FOLDER) -> None:
    import soundfile  # noqa: F401  (needed later; better to fail before the download)

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    most = {**dict.fromkeys([*said_in_tests(), *strange_words()], FEW), **dict.fromkeys([*vocabulary(), *NEW_WORDS], MOST)}
    chosen = {c[0]: c for c in _choose(most)}
    print(f"{len(chosen)} recordings to fetch", flush=True)
    clips, places, end = [], [], 0
    with tempfile.NamedTemporaryFile(dir=folder) as sounds:
        tar = _unpacked(f"{SOURCE}/audio/en.tar.gz")
        for name, size in _files(tar):
            data = tar.read((size + 511) // 512 * 512)
            clip = chosen.get(name.removeprefix("en/clips/"))
            if clip is not None:
                sounds.write(data[:size])
                clips.append(clip[1:])
                places.append((end, size))
                end += size
                if len(clips) % 20_000 == 0:
                    print(f"{len(clips)} fetched", flush=True)
        sounds.flush()
        loudness = np.lib.format.open_memmap(folder / "loudness.npy", "w+", np.float16, (len(clips), MOMENTS, BANDS))
        jobs = [(sounds.name, places[i:i + 500]) for i in range(0, len(places), 500)]
        with ProcessPoolExecutor(os.cpu_count()) as pool:
            for k, part in enumerate(pool.map(_hear_files, jobs)):
                loudness[500 * k:500 * k + len(part)] = part
        loudness.flush()
    (folder / "clips.json").write_text(json.dumps(clips))
    print(f"{len(clips)} recordings of {len({c[0] for c in clips})} words by {len({c[1] for c in clips})} people in {folder}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=FOLDER)
    prepare(ap.parse_args().folder)
