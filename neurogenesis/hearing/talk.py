"""
Talking with the brain out loud: it hears the words, asks about those it did not catch, and answers.

It only asks where it matters. If the other words it may have heard would leave the sentence with
the same gist (`gist_of`), it does not bother.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.io import wavfile
from scipy.sparse import csr_matrix

from neurogenesis.conversation.conversation import STOPS, Conversation, Reply
from neurogenesis.hearing.cochlea import RATE, cochlea
from neurogenesis.hearing.corpus import SpokenWords
from neurogenesis.hearing.ear import Ear
from neurogenesis.brain.tool_use import NotUnderstood
from neurogenesis.mind.lessons import COMPARE, HAPPEN, HOW, MAKE, TALK, WHY, WISH
from neurogenesis.mind.mind import Mind
from neurogenesis.mind.readings import YES
from neurogenesis.mind.recalling import ELSE, time_in
from neurogenesis.photos.asking import OTHER
from neurogenesis.speaking.recount import Telling
from neurogenesis.transformer.episodes import tokenize_text

UNSURE = 20.0        # lead below which it asks what somebody said, more readily than `Ear` by itself
Said = Union[str, csr_matrix]     # a typed word, or what the ear's cells made of a spoken one


class SpokenTalk:
    """
    `SpokenTalk(ear, conversation).say(words, repeat)`: a conversation in which words may be spoken. The
    conversation may be a `Conversation` or something around one that has a `say` (`family.talk.Talk`).
    """

    def __init__(self, ear: Ear, conversation: Any):
        self.ear, self.conversation = ear, conversation
        self.heard: List[str] = []      # what it made of the last sentence

    @property
    def mind(self) -> Conversation:
        return getattr(self.conversation, "conversation", self.conversation)

    def gist(self, words: Sequence[str]) -> object:
        """As `gist_of`, but it may also be asked to tell all it knows (`speaking.recount.Telling`)."""
        asked = self.conversation.asked_for(words) if isinstance(self.conversation, Telling) else None
        return asked, gist_of(self.mind, words)

    def say(self, said: Sequence[Said], repeat: Callable[[int, str], Optional[Said]], spiking: bool = True) -> Reply:
        """`repeat(i, question)` answers its question about word i: the word again, or None for never mind."""
        def again(i: int, words: List[str]) -> Optional[Said]:
            return repeat(i, question(words, i))
        self.heard = self.ear.hear_sentence(said, spiking=spiking, again=again, gist=self.gist, there=in_view(self.mind))
        return self.conversation.say(" ".join(self.heard))


def in_view(mind: Conversation) -> List[str]:
    """The things that somebody is likely to speak of."""
    things = [mind.name(t) for t in mind.scene if "#" not in t or mind.name(t) in mind._nouns]
    return things if mind.last is None or mind.name(mind.last) in things else [*things, mind.name(mind.last)]


def gist_of(mind: Conversation, words: Sequence[str]) -> object:
    """
    What these words come down to for the brain as it is now: which skill they call for, and what that skill would
    go by. Changes nothing. A brain that can only talk has `Conversation.gist`.
    """
    if not isinstance(mind, Mind):
        return mind.gist(words)
    words = [mind.listener.own_name(w) for w in words]
    if mind.photos is not None and mind.photos.fits is not None and mind.puzzle is None:
        about_photo = [mind.photos._wants(mind, sentence) for sentence in mind._sentences(words)]
        if any(kind != OTHER for kind, _ in about_photo):
            return about_photo
    if mind.unknown and "?" not in words:
        return [w for w in words if w not in mind.listener.little]          # it waits for a name, and what the thing is like
    if mind.guess is not None and mind._answers(words):
        return next(w for w in words if w.isalnum()) in YES                 # to a question of its own
    kind = mind._kind_of_recall(words)
    if kind != ELSE:
        return kind, time_in(words)[0], [w for w in words if w in mind._nouns], mind._qualities(words)
    chosen = mind._choose(mind.listener.plain(words))
    if chosen is not None and chosen[0] not in (None, WISH):
        return chosen, mind._thing_in(words), mind._qualities(words)        # the looser way of listening has its say
    if mind.actor is not None and mind.wishes is not None and mind.puzzle is None and (
            chosen == (WISH,) or mind._calls_for(words, wish=True) == WISH):
        goal = mind.wishes.understand(" ".join(words))
        if goal is not None:
            return WISH, goal
    out: List[object] = []
    for sentence in mind._sentences(words):
        sentence = [mind._deed(w) for w in mind.listener.plain(sentence)]
        call = mind._calls_for(sentence) if mind.puzzle is None else TALK
        if call == HAPPEN:
            out.append((call, mind._which(sentence), [w for w in sentence if w in mind.model.consequences.words]))
        elif call in (HOW, WHY, MAKE):
            out.append((call, mind._about(sentence)))
        elif call == COMPARE:
            out.append((call, compared(mind, sentence)))
        else:
            out.append((TALK, mind.gist(sentence)))
    return out


def errand_of(mind: Mind, words: Sequence[str]) -> object:
    """What it would take an errand at home to be about."""
    return mind.wishes.understand(" ".join(words)), compared(mind, words), [w for w in words if w in mind._nouns]


def compared(mind: Mind, words: Sequence[str]) -> Optional[Tuple[int, int]]:
    try:
        return mind.tools.tools.understand(" ".join(words))[1:] if mind.tools is not None else None
    except NotUnderstood:
        return None


def question(words: Sequence[str], i: int) -> str:
    """Asks for word i by repeating what came before it: "there is a what ?"."""
    start = max((k + 1 for k in range(i) if words[k] in STOPS), default=0)
    before = words[max(start, i - 4):i]
    return " ".join([*before, "what ?"]) if before else "what was the first word ?"


# -- Where spoken words come from ------------------------------------------------
def middle(wave: np.ndarray, rate: int) -> np.ndarray:
    """One second with the loud part, the word, in its middle, as in the recordings the ear learned from."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    step = rate // 100
    n = len(wave) // step
    if n == 0:
        return wave
    loud = (wave[:n * step].reshape(n, step) ** 2).mean(axis=1)
    loud = np.maximum(0.0, loud - np.median(loud))
    centre = int((np.average(np.arange(n), weights=loud) + 0.5) * step) if loud.any() else len(wave) // 2
    return np.pad(wave, rate)[centre + rate // 2:centre + rate // 2 + rate]


def read_wav(path: str | Path) -> Tuple[np.ndarray, int]:
    rate, wave = wavfile.read(path)
    if np.issubdtype(wave.dtype, np.integer):
        top = np.iinfo(wave.dtype).max
        wave = (wave - (128.0 if wave.dtype == np.uint8 else 0.0)) / (127.0 if wave.dtype == np.uint8 else top)
    return wave, rate


def microphone(seconds: float = 2.0) -> Tuple[np.ndarray, int]:
    import sounddevice     # only needed here: pip install -e ".[speech]"

    print("  (say the word now)", flush=True)
    wave = sounddevice.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="float32")
    sounddevice.wait()
    return wave, RATE


class Mouth:
    """
    Turns a typed line into words said out loud: `_` is recorded with the microphone, `word.wav` is a
    recording, and with `voices` strangers from the corpus say every word that they have a recording of.
    """

    def __init__(self, ear: Ear, voices: Optional[SpokenWords] = None, record: Callable[[], Tuple[np.ndarray, int]] = microphone, seed: Optional[int] = None):
        self.ear, self.voices, self.record = ear, voices, record
        self.rng = np.random.default_rng(seed)

    def _fire(self, wave: np.ndarray, rate: int) -> csr_matrix:
        return self.ear.fire(cochlea(middle(wave, rate) if len(wave) > rate else wave, rate)[None])

    def say(self, line: str) -> Tuple[List[Said], List[str]]:
        """What the ear gets, and the words as they were typed."""
        typed: List[str] = []
        for token in line.split():
            typed += [token] if token == "_" or token.lower().endswith(".wav") else tokenize_text(token)
        return [self.word(w) for w in typed], typed

    def word(self, typed: str) -> Said:
        if typed == "_":
            return self._fire(*self.record())
        if typed.lower().endswith(".wav"):
            return self._fire(*read_wav(typed))
        if self.voices is not None:
            rows = np.flatnonzero((self.voices.word == typed) & (self.voices.group == "final"))   # nobody it learned from
            if len(rows):
                return self.ear.fire(self.voices.loudness[[int(self.rng.choice(rows))]])
        return typed
