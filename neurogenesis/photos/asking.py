"""
Talking about photos that are in view, inside the conversation of the brain that has every skill.

`PhotoTalk` is what `mind.Mind` holds as `photos`. While photos are in view, every sentence comes here first:

  "is there a dog ?"  "is it a dog or a cat ?"  "which one has a dog ?"     asked of the word neurons of `PhotoWords`
  "what do you see ?"                                                      a sentence by `Talker`
  "this is a zorp ."                                                       a new word, learned from what is in view
  "a zorp is a dog ."                                                      another word for one it knows

Anything else goes on to the conversation. That one finds the things in view that it knows from touching and
tasting them, so "is it cold ?" about a photo of snow is answered from what snow felt like.

Learned: what a sentence wants and which word it is about (two `Sorter`s, from LESSONS), how unusually well a word has to
fit before the brain says that the thing is there (one threshold per word, from being told yes or no), and new
words. Fixed rules: what to do for each kind of sentence, and the replies around the words.

A new word is not tied to the eye's cells, of which there are far too many for a few examples, but to the words that
the brain already has: a zorp is what looks somewhat like a "giraffe", a "tall" one, and nothing like a "kitchen".
How well that has to fit it learns from photos it remembers.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.conversation import LOST, NEW, Listener, Reply, spelled_out
from neurogenesis.conversation.lessons import THING, build_lessons
from neurogenesis.conversation.sorting import Sorter
from neurogenesis.photos.deep_eye import DeepEye
from neurogenesis.photos.talking import Talker
from neurogenesis.photos.words import AnyEye, PhotoWords
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.spiking_transformer import _HEAD_OF
from neurogenesis.world.photo_world import words_of

THERE, EITHER, WHICH, SAY, CALLED, MEANS, OTHER = KINDS = ("there", "either", "which", "say", "called", "means", "other")
ASKED, LITTLE = "asked", "little"
SEEN = "<seen>"
PLACES = ("first", "second", "third", "fourth")
_PHOTO = frozenset({"photo", "photos", "photograph", "picture", "pictures", "image"})
_STOPS = frozenset(".?!;")
_HOLD = ("a {n}", "a {n}", "a {n}", "an {n}", "the {n}", "any {n}", "some {n}", "{n}")


_OPENERS = (*[""] * 12, "please", "well ,", "zorp ,", "zorp zorp ,", "okay ,", "now", "so", "tell me ,")      # "zorp" is anything it does not know


def _frames(starts: Sequence[str], ends: Sequence[str]) -> Tuple[str, ...]:
    return tuple(" ".join(f"{a} {b}".split()) for a in starts for b in ends)


_WHERE = ("", "in the picture", "in this photo", "in it", "there", "here", "on the picture", "somewhere")
LESSONS: Dict[str, Tuple[str, ...]] = {
    THERE: (
        *_frames(("is there {a}", "do you see {a}", "can you find {a}", "is that {a}", "is this {a}", "is it {a}", "have you seen {a}",
                  "does it have {a}", "does this have {a}", "do you think there is {a}", "was there {a}", "could there be {a}", "is {a} to be seen", "am i right that there is {a}",
                  "would you say there is {a}", "did they photograph {a}", "are those {a}"), tuple(f"{w} ?" for w in _WHERE)),
        *_frames(("i think i see {a}", "say whether there is {a}", "i want to know if you see {a}", "find out if there is {a}", "let me know whether it has {a}"),
                 tuple(f"{w} ." for w in _WHERE)),
        *_frames(("tell me whether", "check whether", "see if", "please say if", "do you know if", "look whether", "can you tell if", "i ask you if"),
                 ("there is {a}", "you see {a}", "it has {a}", "{a} is there", "you can find {a}")),
        *_frames(("can you make out", "can you recognise", "could you find", "do you notice", "do we see", "will i find", "can we see", "can one see"), tuple(f"{{a}} {w} ?" for w in _WHERE)),
        "are there {a} ?", "are there {a} in it ?", "are there {a} in this photo ?", "are there {a} there ?", "does {a} show up ?", "can {a} be seen ?", "is {a} there ?", "there is {a} , right ?", "you see {a} , do you not ?", "{a} ?", "what about {a} ?", "and {a} ?",
        "i do not see {a} , do you ?", "you can not see {a} , or can you ?", "there is no {a} , is there ?", "it does not have {a} , does it ?", "are you sure there is no {a} ?",
        "look for {a} .", "try to find {a} .", "look closely for {a} .", "search it for {a} .", "find {a} in it .",
    ),
    EITHER: (
        "is it {l} ?", "is that {l} ?", "do you see {l} ?", "is there {l} ?", "what do you see , {l} ?", "what is it , {l} ?", "{l} ?", "is it more like {l} ?",
        "tell me whether it is {l} .", "which of these is it , {l} ?", "do you believe this to be {l} ?", "does this show {l} ?", "what could it be , {l} ?",
        "choose one , {l} .", "well , is this {l} ?", "did they photograph {l} ?", "say if it is {l} .", "what do they show here , {l} ?", "is what you see {l} ?",
    ),
    WHICH: (
        *_frames(("which one has", "which photo has", "which of these has", "which one shows", "which picture shows", "where is", "where can i see", "in which one is",
                  "in which picture do you see", "on which photo is there", "which of the pictures is of", "what photo has"), ("{a} ?", "{a} in it ?", "{a} on it ?")),
        *_frames(("show me", "find", "look for", "give me the one with", "pick the one with", "i want to see", "tell me which one has", "choose the photo with",
                  "get me the picture with", "i would like the one that has", "search for", "one has", "i need the picture that shows"), ("{a} .", "{a} please .")),
        "{a} is in one of them , in which ?", "do you know which one has {a} ?", "where did you see {a} ?", "there is {a} in one of these , where ?",
        *_frames(("say", "tell me", "do you know", "can you tell", "i forgot", "explain"), ("where {a} is .", "where {a} can be seen .", "in which one {a} is .", "on which photo {a} is .", "which one shows {a} .")),
        *_frames(("bring me", "lead me to", "get me", "hand me", "i need", "could you show me", "will you find", "can i see", "let me see", "where would i find"), ("{a} .", "{a} please .", "{a} ?")),
        "is {a} in this one or in that one ?", "is {a} on the left photo or on the other ?", "is it the first or the last one that has {a} ?", "which of them would you call {a} ?",
    ),
    SAY: (
        *_frames(("what do you see", "what is", "what is there", "what is to be seen", "what have we got", "what do we have"), tuple(f"{w} ?" for w in _WHERE)),
        "what is this ?", "what is that ?", "what is it ?", "what happens here ?", "what is this a picture of ?", "what is this photo about ?", "tell me what you see .", "what are they doing ?",
        "describe it .", "describe this picture .", "tell me about the picture .", "tell me something about this photo .", "say what you see .", "what does the picture show ?",
        "what does this look like ?", "and what is this ?", "can you describe what you see ?", "what would you say about this picture ?", "how would you describe it ?",
        "please tell me what happens in the photo .", "what do you think this is ?", "do you know what this is ?", "what else ?", "look at this picture .", "look at it , what do you see ?",
        "do you see anything ?", "is there anything to see ?", "say something about it .", "put it into words .", "what was photographed ?", "who or what is in it ?", "i want to hear about this photo .",
    ),
    CALLED: (
        "this is {a} .", "it is {a} .", "this one is {a} .", "here is {a} .", "that there is {a} .", "you see {a} .", "it is called {a} .", "this is called {a} .", "its name is {a} .",
        "what you see is {a} .", "in this picture there is {a} .", "the thing in the picture is {a} .", "they call it {a} .", "one calls that {a} .", "look at {a} .", "there is {a} in the picture .",
        "the word for this is {a} .", "this is what we call {a} .", "such a thing is {a} .", "that was {a} .", "you are looking at {a} .", "well , this is {a} .", "this shows {a} .", "here we have {a} .",
        "learn this , it is {a} .", "now this is {a} .", "another one , this is {a} too .", "it says {a} here , that is what this is .", "somebody took a picture of {a} here .",
    ),
    MEANS: (
        "{a} is {b} .", "{a} is the same as {b} .", "{a} means {b} .", "{b} is called {a} .", "{a} is what i call {b} .", "by {a} i mean {b} .", "{a} is just {b} .", "they say {a} for {b} .",
        "{a} and {b} are the same .", "if i say {a} , think of {b} .", "{b} is {a} in my language .", "some people call {b} {a} .", "{a} , that is {b} .", "{a} is my name for {b} .",
        "do you know that {a} is {b} ?", "have you heard that {a} is {b} ?", "remember that {a} is {b} .", "{a} is a short word for {b} .", "{a} is an old word for {b} .", "{a} is a funny name for {b} .",
        "{a} is really {b} .", "{a} is only {b} .", "imagine {b} , that is {a} .", "at home we say {a} for {b} .",
        "{a} stands for {b} .", "one can say {a} instead of {b} .", "for {b} we have the word {a} .", "you know {b} , that is {a} .",
        "i call {b} {a} .", "one calls {b} {a} .", "they named {b} {a} .", "where i live {b} is called {a} .", "my family calls {b} {a} .", "you may call {b} {a} .",
    ),
}


class PhotoEar:
    """What a sentence said about photos wants, and which words it is about."""

    LR = (0.10, 0.01)
    UNFAMILIAR = 0.12        # share of little words that it practises not to know, since people use others than those in the lessons

    def __init__(self, ear: Listener, seen: FrozenSet[str], seed: int):
        self.ear, self.seen, self.seed = ear, seen, seed
        self.little: set = set()
        self.wants = Sorter(KINDS, seed + 21, n_cues=2048, use_cpp=ear.model.backend == "cpp")
        self.plays = Sorter((ASKED, LITTLE), seed + 22, n_cues=1024, use_cpp=ear.model.backend == "cpp")

    def _class(self, word: str) -> str:
        if not word.isalnum() or word in self.little:
            return word
        if word in self.seen:
            return SEEN
        sort = self.ear.sort_of(word)
        return word if sort is None and not self.ear.familiar(word) else NEW if sort in (None, NEW) else f"<{sort}>"

    @staticmethod
    def _short(shape: Sequence[str]) -> List[str]:
        """A list, however long, as one piece."""
        out: List[str] = []
        for w in shape:
            w = "<content>" if w in (SEEN, NEW) else w
            if w == "<content>" and len(out) > 2 and out[-1] in (",", "or", "a", "an") and "<content>" in out[-4:] and "or" not in out:
                while out[-1] != "<content>":
                    out.pop()
                out[-1:] = ["<several>"] if out[-1] == "<content>" else []
                continue
            if w == "<content>" and "<several>" in out[-4:]:
                while out[-1] != "<several>":
                    out.pop()
                continue
            out.append(w)
        return out

    def _cues(self, shape: Sequence[str]) -> List[Tuple[str, ...]]:
        short = self._short(shape)
        content = sum(w.startswith("<") for w in short)
        return [*self.ear._sentence_cues(shape, short), ("n", str(min(content, 3))), ("ends", shape[-1]), ("starts", *short[:2])]

    def _word_cues(self, shape: Sequence[str], i: int) -> List[Tuple[str, ...]]:
        cues = self.ear._word_cues(["<content>" if w in (SEEN, NEW, "<thing>") else w for w in shape], i, "photo")
        return [c for c in cues if c[0] != "nth"]       # lists can be of any length

    def learn(self, seed: int, n: int = 14_000) -> None:
        rng = np.random.default_rng([seed, 23])
        self.little = {w for ways in LESSONS.values() for t in ways for w in t.split() if w.isalnum()} | {"a", "an", "the", "any", "some", "or"}
        names, things = sorted(self.seen - self.little), sorted(self.ear.model.sensory_brain.noun_word_to_slot)
        pick = lambda options: options[int(rng.integers(len(options)))]
        heard: List[Tuple[str, List[str], List[bool]]] = []
        for kind, ways in LESSONS.items():
            for _ in range(n // len(KINDS)):
                hold = lambda x: pick(_HOLD).format(n=x)
                a, b = ("*zorp" if rng.random() < 0.5 else "*" + pick(names)) if kind in (CALLED, MEANS) else "*" + ("zorp" if rng.random() < 0.5 else pick(things) if rng.random() < 0.1 else pick(names)), "*" + pick(names)
                several = [hold("*" + pick(names)) for _ in range(int(rng.integers(2, 11)))]
                text = pick(ways).format(a=hold(a), b=hold(b), l=f"{' , '.join(several[:-1])} or {several[-1]}")
                words = [*pick(_OPENERS).split(), *text.split()]
                heard.append((kind, [w.lstrip("*") for w in words], [w[0] == "*" for w in words]))
        heard += [(OTHER, list(x.words), [False] * len(x.words)) for x in build_lessons(2 * n // len(KINDS), seed + 24)]
        order = rng.permutation(len(heard))
        for i, lr in zip(order, np.geomspace(*self.LR, len(order))):
            kind, words, asked = heard[int(i)]
            shape = [NEW if w == "zorp" else SEEN if x and w in self.seen else self._class(w) for w, x in zip(words, asked)]
            shape = [pick((SEEN, NEW)) if s in self.little and s.isalnum() and rng.random() < self.UNFAMILIAR else s for s in shape]
            self.wants.practise([self._cues(shape)], [kind], lr)
            open_ = [j for j, s in enumerate(shape) if s.startswith("<")]
            if kind != OTHER and open_:
                self.plays.practise([self._word_cues(shape, j) for j in open_], [ASKED if asked[j] else LITTLE for j in open_], lr)

    def understand(self, words: Sequence[str], several: bool, talk: bool = True, learned: Collection[str] = ()) -> Tuple[str, List[str]]:
        """
        The kind of sentence, and the words it is about. `several`: whether more than one photo is in view. `talk`: whether
        there is anything else to talk about. If not, a sentence with a word that only photos taught it is about the photos.
        `learned`: words that it learned from photos since it grew up.
        """
        shape = [SEEN if w in learned else self._class(w) for w in words]
        open_ = [i for i, s in enumerate(shape) if s in (SEEN, NEW, "<thing>", "<quality>")]
        may = {SAY, OTHER} | ({THERE, CALLED} if open_ else set()) | ({MEANS} if len(open_) > 1 else set()) | ({WHICH} if open_ and several else set())
        if len(open_) > 1 and {",", "or"} & {*words}:
            may.add(EITHER)
        if not talk and SEEN in shape and not {"<thing>", "<quality>", "<act>"} & {*shape}:
            may -= {OTHER}
        if words[-1] == "?":
            may -= {CALLED}
        if several:
            may -= {CALLED, EITHER}
        kind = self.wants.sort([self._cues(shape)], [frozenset(may)])[0][0] or OTHER
        if kind in (SAY, OTHER):
            return kind, []
        found = self.plays.sort([self._word_cues(shape, i) for i in open_])
        sure = self.plays.sort([self._word_cues(shape, i) for i in open_], [frozenset({ASKED})] * len(open_))
        best = [open_[j] for j in np.argsort([-s for _, s in sure], kind="stable")]
        need = {MEANS: 2, EITHER: 2}.get(kind, 1)
        asked = [i for i, (k, _) in zip(open_, found) if k == ASKED]
        if len(asked) < need or kind != EITHER and len(asked) > need:
            asked = sorted(best[:need])
        return kind, [words[i] for i in asked]


class NewWords:
    """
    Word neurons for words that somebody says of a few photos. Each hears from cells that stand for the words it had before: which
    of them fit a photo best, and which worst. Those that fire while the new word is said strengthen their synapses to its neuron.
    """

    ROOM = 64
    TELLING = 40          # so many words that fit best, and so many that fit worst, have a say
    STRENGTHEN = 0.1

    def __init__(self, n_words: int, seed: int, use_cpp: bool = True):
        self.names: List[str] = []
        self.n_words, self.telling = n_words, max(1, min(self.TELLING, n_words // 4))
        self.net = PhotoWords([str(i) for i in range(self.ROOM)], 2 * n_words, 2 * self.telling, seed, use_cpp)
        self.net.net.syn_weight[:] = 0.0
        self.settled = False

    def _cells(self, fits: np.ndarray) -> np.ndarray:
        order = np.argsort(fits, axis=1, kind="stable")
        return np.concatenate([np.sort(order[:, :self.telling], axis=1), self.n_words + np.sort(order[:, -self.telling:], axis=1)], axis=1).astype(np.int32)

    def hear(self, name: str, fits: np.ndarray) -> bool:
        """The word is said while these photos are in view. False if there is no room for another word."""
        if name not in self.names:
            if len(self.names) >= self.ROOM:
                return False
            self.names.append(name)
        for cells in self._cells(fits):
            self.net.strengthen(cells, self.names.index(name), self.STRENGTHEN)
        self.settled = False
        return True

    def fits(self, fits: np.ndarray, remembered: np.ndarray) -> np.ndarray:
        if not self.settled:        # only when it is asked, so that hearing a word is quick
            self.net.settle(self._cells(remembered))
            self.settled = True
        return self.net.fits(self._cells(fits))[:, :len(self.names)]


class PhotoTalk:
    REMEMBERED = 200          # photos it remembers, by how well each word fitted them
    PRACTICE = 4000           # photos on which it is told whether it was right to say that something is there
    UNLIKELY, STEP = 0.5, (0.05, 0.005)     # how well a word has to fit before that, and how much this changes each time
    GUESS = 1.0               # so much better than that must something fit to be taken for a thing it knows by touch

    def __init__(self, words: PhotoWords, eye: AnyEye, ear: PhotoEar, needed: np.ndarray, remembered: np.ndarray, talker: Optional[Talker] = None):
        """`needed`: how well each word has to fit before the brain says that the thing is there."""
        self.words, self.eye, self.ear, self.talker = words, eye, ear, talker
        self.needed, self.remembered = needed, remembered
        self.new = NewWords(len(words.words), ear.seed)
        self.stands_for: Dict[str, str] = {}            # other words for those it knows
        self.fits: Optional[np.ndarray] = None          # of the photos in view, (photos, words)
        self.fits_new: Optional[np.ndarray] = None
        self._several: Optional[Dict[str, str]] = None
        self.guessed: Optional[str] = None              # what it took to be in the photo, of the things it knows by touch
        self._passed_on = False          # while the conversation answers instead

    def __deepcopy__(self, memo: Dict[int, Any]) -> "PhotoTalk":
        """A brain that can go its own way from here. What talking never changes is shared, since it is large."""
        new = copy.copy(self)
        memo[id(self)] = new
        for part in ("ear", "new", "stands_for"):
            setattr(new, part, copy.deepcopy(getattr(self, part), memo))
        return new

    # -- Growing up -------------------------------------------------------------
    @classmethod
    def raised_on(cls, brain: Path, listener: Listener, seed: int) -> "PhotoTalk":
        """
        Teach a brain saved by `tell --raise` or `benchmark --keep` to talk about photos. How well a word has to fit it learns from
        photos that its words were not learned from.
        """
        from neurogenesis.photos.words import said_about
        from neurogenesis.world.photo_world import load

        words, eye = PhotoWords.load(brain)
        ear = PhotoEar(listener, frozenset(words.words), seed)
        ear.learn(seed)
        photos = load("talk").pick(range(cls.PRACTICE))
        fits = words.fits(eye.look(photos.pictures))
        needed = learn_when_to_say_yes(fits, said_about(photos.captions, words.words), seed)
        talker = brain.with_name(brain.stem + ".talker.npz")
        return cls(words, eye, ear, needed, fits[:cls.REMEMBERED], Talker.load(talker) if talker.exists() else None)

    # -- Seeing -----------------------------------------------------------------
    def look(self, pictures: np.ndarray) -> None:
        """`pictures`: (photos, SIDE, SIDE, 3), as `photo_world.shrink` gives them."""
        self.fits = self.words.fits(self.eye.look(pictures))
        self.fits_new = self.guessed = None

    def look_away(self) -> None:
        self.fits = self.fits_new = self.guessed = None

    def _known(self, word: str) -> Optional[str]:
        """The word of its own that this one stands for, also if this one is only its plural."""
        for w in (word, self.stands_for.get(word), self.ear.ear.meaning(word)):
            if w is None:
                continue
            if w in self.words.index or w in self.new.names:
                return w
            if self._several is None:
                forms = self.ear.ear.forms
                said = forms.say([(x, "many") for x in self.words.words]) if forms is not None else []
                self._several = {s: x for x, s in zip(self.words.words, said) if s}
            if w in self._several:
                return self._several[w]
        return None

    def fit(self, word: str) -> Optional[np.ndarray]:
        """For each photo in view, by how much this fits better than it has to; None if it has no idea what that looks like."""
        w = self._known(word)
        if w is None or self.fits is None:
            return None
        if w in self.words.index:
            i = self.words.index[w]
            return self.fits[:, i] - self.needed[i]
        if self.fits_new is None or self.fits_new.shape[1] < len(self.new.names):
            self.fits_new = self.new.fits(self.fits, self.remembered)
        return self.fits_new[:, self.new.names.index(w)] - float(np.median(self.needed))

    # -- Talking ----------------------------------------------------------------
    def answer(self, mind: Any, text: str) -> Optional[Any]:
        """What it says to this, or None if the conversation of `mind` should take it as if there were no photo."""
        if self.fits is None or mind.puzzle is not None or self._passed_on:
            return None
        sentences: List[List[str]] = [[]]
        for word in tokenize_text(spelled_out(text).replace("!", ".")):
            sentences[-1].append(word)
            if word in _STOPS:
                sentences.append([])
        sentences = [x for x in sentences if any(w not in _STOPS for w in x)]
        wants = [self._wants(mind, x) for x in sentences]
        if all(kind == OTHER for kind, _ in wants) and not (len(sentences) == 1 and self._may_mean_photo(mind, sentences[0])):
            return None
        said, kind, ties = [], OTHER, 0
        for words, (kind, asked) in zip(sentences, wants):
            if kind == OTHER:
                meant = self._may_mean_photo(mind, words)
                guess = self._guess(mind) if meant else None
                if guess is not None:
                    self.guessed = mind.last = guess
                    mind.scene = [guess]
                    said.append(f"i think i see {guess} .")
                self._passed_on = True
                try:
                    reply = mind.say(" ".join(words))
                finally:
                    self._passed_on = False
                # Nothing that it touched is there or was spoken of
                said.append("i can not tell from the photo ." if meant and reply.text == LOST and mind.last is None else reply.text)
                ties += reply.simultaneous_count
            else:
                mind.begin_turn(words)
                said.append(self._respond(kind, asked, words))
        return Reply(" ".join(said), kind, mind.last, ties)

    def _wants(self, mind: Any, words: List[str]) -> Tuple[str, List[str]]:
        """What the sentence wants and which words it is about; OTHER if the conversation has more to say about that."""
        words = words if words[-1] in _STOPS else [*words, "."]
        kind, asked = self.ear.understand(words, several=len(self.fits) > 1, talk=bool(mind.scene) and mind.scene != [self.guessed],
                                          learned={*self.new.names, *self.stands_for})
        listener = self.ear.ear
        shared = [listener.sort_of(w) not in (None, NEW) for w in asked]        # words that mean something in talk too
        if kind in (THERE, WHICH) and _HEAD_OF.get(listener.meaning(asked[0]) or "", "visual") != "visual":
            return OTHER, []          # nobody sees whether it is cold
        if kind == CALLED and shared[0]:
            return OTHER, []
        if kind == MEANS and (any(shared) or sum(self._known(w) is None for w in asked) != 1):
            return OTHER, []          # "a zorp is a bell ." is for all of talk, and `_known` hears of it from there
        # Once other things were spoken of, only what names something from photos, or the photo, is about it
        others = [t for t in mind.scene if t != self.guessed]
        if others and kind in (SAY, THERE, EITHER) and all(shared) and not _PHOTO & {*words}:
            return OTHER, []
        return kind, asked

    def _may_mean_photo(self, mind: Any, words: Sequence[str]) -> bool:
        """Whether something is asked about a quality or a way of sensing, but nothing was named yet that it could be about."""
        sorts = {mind.listener.sort_of(w) for w in words}
        return len(self.fits) == 1 and not mind.scene and mind.last is None and not sorts & {THING, NEW} and bool(sorts & {"quality", "act"})

    def _guess(self, mind: Any) -> Optional[str]:
        """The likeliest of the things that it knows by touch and that may be in the photo."""
        likely = {}
        for w, i in self.words.index.items():
            thing = mind.listener.plain([w])[0]
            if thing in mind._nouns and self.fits[0, i] - self.needed[i] > self.GUESS:
                likely[thing] = max(likely.get(thing, -np.inf), self.words.belief(self.fits[0])[i])
        return max(likely, key=likely.get) if likely else None

    def _respond(self, kind: str, asked: List[str], words: List[str]) -> str:
        if kind == SAY:
            if self.talker is None:
                return " ".join(f"i see {self.words.words[int((f - self.needed).argmax())]} ." for f in self.fits)
            return " ".join(" ".join(self.talker.say(f)) + " ." for f in self.fits)
        called = [f"{words[words.index(w) - 1]} {w}" if words.index(w) and words[words.index(w) - 1] in ("a", "an") else w for w in asked]
        if kind == CALLED and (self._known(asked[0]) is None or asked[0] in self.new.names):      # else it says whether it sees that too
            if not self.new.hear(asked[0], self.fits):
                return "i can not learn any more words ."
            self.fits_new = None
            return f"okay , this is {called[0]} ."
        if kind == MEANS:
            new, old = sorted(asked, key=lambda w: self._known(w) is not None)
            self.stands_for[new] = self._known(old)
            return f"okay , {new} means {old} ."
        fits = [self.fit(w) for w in asked]
        if all(f is None for f in fits):
            return self._no_idea(called[0])
        if kind == WHICH:
            return f"the {PLACES[int(fits[0].argmax())]} one ."
        best = max((i for i, f in enumerate(fits) if f is not None), key=lambda i: fits[i].max())
        if kind == EITHER:
            return f"i see {called[best]} ."
        return f"yes , i see {called[0]} ." if fits[0].max() > 0 else f"no , i do not see {called[0]} ."

    @staticmethod
    def _no_idea(called: str) -> str:
        return f"i do not know what {called} looks like ."

    # -- Saving -----------------------------------------------------------------
    def save(self, path: Path) -> None:
        """Everything but the photos in view, in up to three files next to each other."""
        self.words.save(path, self.eye)
        if self.talker is not None:
            self.talker.save(path.with_name(path.stem + ".talker.npz"))
        with open(path.with_name(path.stem + ".asking.npz"), "wb") as f:
            np.savez_compressed(
                f, needed=self.needed, remembered=self.remembered, wants=self.ear.wants.net.syn_weight, plays=self.ear.plays.net.syn_weight,
                new=self.new.net.net.syn_weight,
                meta=json.dumps({"seed": self.ear.seed, "little": sorted(self.ear.little), "wants": self.ear.wants.state(), "plays": self.ear.plays.state(),
                                 "names": self.new.names, "stands_for": self.stands_for}))

    @classmethod
    def load(cls, path: Path, listener: Listener) -> "PhotoTalk":
        words, eye = PhotoWords.load(path)
        talker = path.with_name(path.stem + ".talker.npz")
        with np.load(path.with_name(path.stem + ".asking.npz"), allow_pickle=False) as d:
            meta = json.loads(str(d["meta"]))
            ear = PhotoEar(listener, frozenset(words.words), meta["seed"])
            ear.little = set(meta["little"])
            ear.wants.restore(meta["wants"], d["wants"])
            ear.plays.restore(meta["plays"], d["plays"])
            out = cls(words, eye, ear, d["needed"], d["remembered"], Talker.load(talker) if talker.exists() else None)
            out.new.names, out.stands_for = meta["names"], meta["stands_for"]
            out.new.net.net.syn_weight[:] = d["new"]
        return out


def learn_when_to_say_yes(fits: np.ndarray, said: np.ndarray, seed: int, n: int = 400) -> np.ndarray:
    """
    For every word, how well it has to fit for "yes , i see one". The brain is asked about a photo where somebody used the
    word and one where nobody did, in turn. A wrong yes makes it a little more careful, a wrong no a little less.
    """
    rng = np.random.default_rng([seed, 25])
    needed = np.full(fits.shape[1], PhotoTalk.UNLIKELY)
    for w in range(fits.shape[1]):
        sides = [np.flatnonzero(said[:, w] == yes) for yes in (True, False)]
        if min(map(len, sides)) == 0:
            continue
        for k, step in enumerate(np.geomspace(*PhotoTalk.STEP, n)):
            yes = k % 2 == 0
            sees = fits[rng.choice(sides[k % 2]), w] > needed[w]
            needed[w] += step * (int(sees and not yes) - int(yes and not sees))
    return needed
