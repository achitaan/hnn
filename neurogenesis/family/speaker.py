"""
Learning to say things in English, from hearing it.

To say something, the brain goes from word to word. Whatever it wants to mention (who, what is
done, to what, what it is like) is waiting to be said, together with every little word, ending and
special form it has ever heard; a spiking circuit (`Sorter`) picks which of them comes next, from
what was just said and what it wants to say. It learns that by listening: at each point of a
sentence it expects a word, hears another one, and learns from the difference.

It splits "walked" into a word it knows and an ending. What can't be split like that, such as
"went", is a word of its own. So nothing here knows that English has a past tense, that "went"
belongs to "go", or that verbs come before objects.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, FrozenSet, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.family.english import ENDINGS, VOWELS, WHEN, Happening, Mention, spell

Cue = Tuple[Hashable, ...]
TWO_BACK = ("form", "when", "left", "acts")     # cues that also count together with the last two pieces
STOPS = (".", "?")
# What can be waiting to be said
WHO, WHO_LIKE, DOES, WHAT, WHAT_LIKE, LIKE, PLACE, TIME = CONTENT = (
    "<who>", "<who like>", "<does>", "<what>", "<what like>", "<like>", "<place>", "<time>",
)


def waiting(h: Happening) -> Dict[str, str]:
    """The words for what is to be mentioned. Pronouns are not among them: which one fits has to be learned."""
    out = {}
    for m, name, like in ((h.who, WHO, WHO_LIKE), (h.what, WHAT, WHAT_LIKE)):
        if m is not None and not m.is_pronoun and not (name == WHAT and h.form == "ask_what"):
            out[name] = m.noun
            if m.quality:
                out[like] = m.quality
    if h.does:
        out[DOES] = h.does
    if h.like:
        out[LIKE] = h.like
    if h.place:
        out[PLACE] = h.place
    if h.timed:
        out[TIME] = WHEN[h.when]
    return out


def known_words(h: Happening) -> FrozenSet[str]:
    return frozenset(waiting(h).values())


class _NextPiece(Sorter):
    """
    A `Sorter` whose synapses settle with use: the more often a cue was there, the less one lesson
    changes what it leads to. So a surprise teaches most about what is rare in it: hearing "went"
    says something about going, and little about the past.
    """
    LAPSES, MARGIN = 0.0, 0.5
    SETTLING = 0.7     # lessons change a cue heard n times in proportion to n ** -SETTLING

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.uses: Counter = Counter()     # by cue neuron

    def practise(self, items, right, lr, allowed=None):
        for cues in items:
            self.uses.update(self._neurons(cues, learning=True).tolist())
        return super().practise(items, right, lr, allowed)

    def _run(self, events, n, **kw):
        if not kw.get("enable_learning"):
            return super()._run(events, n, **kw)
        net = self.net
        kinds = net.populations["KIND"].start_idx
        cues = np.unique(np.concatenate([neurons for _, neurons, _ in events]))
        cues = cues[cues < kinds]
        rows = [net.out_syn_idx[net.out_row_ptr[c]:net.out_row_ptr[c + 1]] for c in cues]
        before = [net.syn_weight[row].copy() for row in rows]
        sim = super()._run(events, n, **kw)
        for c, row, old in zip(cues, rows, before):
            net.syn_weight[row] = old + (net.syn_weight[row] - old) * max(self.uses[int(c)], 1) ** -self.SETTLING
        return sim


class Speaker:
    LONGEST = 16     # pieces in a sentence
    STRANDS = 4      # cells for the very word that is still to be said, so that it can outweigh the many general cues
    SPARE = 100      # neurons for little words, endings and special forms, taken when one is first heard

    def __init__(self, seed: int = 0, lr: float = 0.3, use_cpp: bool = True):
        self.seed, self.lr = seed, lr
        self.next = _NextPiece([*CONTENT, *(f"spare {i}" for i in range(self.SPARE))], seed + 11, n_cues=4096, use_cpp=use_cpp)
        self.pieces: Dict[str, str] = {}      # every little word, ending and special form heard, and its neuron
        self.times: Dict[str, int] = {}       # how often each was heard
        self.instead: Dict[Tuple[str, str], int] = {}   # and how often while a word one would expect was missing
        self.stands_for: Dict[str, str] = {}     # special forms: words that almost always came instead of the same other word
        self.heard = 0

    # -- What bears on the next word --------------------------------------------------
    @staticmethod
    def _about(h: Happening, speaker: str) -> List[Cue]:
        """What the brain has in mind, as far as it can bear on how to say it."""
        person, acts = h.who.person(speaker), h.does is not None
        cues: List[Cue] = [
            ("form", h.form), ("when", h.when, h.form), ("person", person), ("acts", acts),
            ("person_when", person, h.when, h.form, acts), ("when_acts", h.when, h.form, acts),
        ]
        if acts:
            cues += [("verb", h.does, h.when, h.form), ("verb_person", h.does, h.when, h.form, person)]
        for name, m in (("who", h.who), ("what", h.what)):
            if m is None or name == "what" and h.form == "ask_what":
                cues.append((name, None))
            elif m.is_pronoun:
                cues.append((name, person if m.noun in ("brain", "parent") else m.noun))
            else:
                vowel = (m.quality or m.noun)[0] in VOWELS
                cues += [
                    (name, "noun"), (name, m.known, m.many, m.mass), (name, m.known, m.many, m.mass, vowel),
                    (name, "quality", m.quality is not None), (name, m.noun, m.many), (name, "many", m.many),
                ]
        return cues

    def _cues(self, about: Sequence[Cue], h: Happening, said: Sequence[str]) -> List[Cue]:
        """`said` is what was said so far, by the part it plays (see `_plays`)."""
        b2, b1 = ["<start>", "<start>", *said][-2:]
        left = tuple(s for s in waiting(h) if s not in said and s + " special" not in said)
        cues: List[Cue] = [*about, ("left", left)]
        # A word still to be said bears on what comes next wherever the sentence has got to
        words, nouns = waiting(h), {s: m for s, m in ((WHO, h.who), (WHAT, h.what)) if m is not None}
        waits = [("still", *c) for c in about if c[0] == "verb"] if DOES in left else []
        waits += [("still", s, words[s], nouns[s].many) for s in (WHO, WHAT) if s in left]
        # and the next noun in the same way before and after the verb, so that "mice" has to be learned only once
        waits += [("still", words[s], nouns[s].many) for s in (WHO, WHAT) if s in left][:1]
        if b1 in words and b1 in nouns and nouns[b1].many:
            waits.append(("just", words[b1]))         # whether several take an ending: "bells", but "sheep"
        waits = [(*c, i) for c in waits for i in range(self.STRANDS)]
        return [*waits, ("after", b1), ("after2", b2, b1), *[(b1, *c) for c in cues], *[(b2, b1, *c) for c in cues if c[0] in TWO_BACK]]

    def _plays(self, piece: str, h: Happening, said: Sequence[str]) -> str:
        """The part a piece plays. "went" plays the part of the word that was waiting to be said, "go"."""
        if piece in CONTENT or piece in ENDINGS or piece in STOPS:
            return piece
        word = self.stands_for.get(piece)
        return next((s + " special" for s, w in waiting(h).items() if w == word and s not in said), piece)

    # -- Listening ----------------------------------------------------------------------
    @staticmethod
    def split(words: Sequence[str], h: Happening) -> List[Tuple[str, Optional[str]]]:
        """The sentence in pieces: what was waiting to be said, endings, and all else as it was heard."""
        left = waiting(h)
        out: List[Tuple[str, Optional[str]]] = []
        for w in words:
            for slot, known in left.items():
                ending = next((e for e in ENDINGS if spell(known, e) == w), None)
                if w == known or ending:
                    del left[slot]
                    out += [(slot, None)] + ([(ending, None)] if ending else [])
                    break
            else:
                out.append((w, None))
        return out

    def guess(self, words: Sequence[str], going_on: Sequence[Happening], rng: np.random.Generator) -> Tuple[Happening, int]:
        """Which of the things going on a sentence is about, by the words it knows, and how many of those fit."""
        def fits(h: Happening) -> int:
            return sum(1 for p, _ in self.split(words, h) if p in CONTENT)
        score = [fits(h) + 0.5 * rng.random() for h in going_on]
        best = int(np.argmax(score))
        return going_on[best], int(score[best])

    def _allowed(self, h: Happening, said: Sequence[str]) -> FrozenSet[str]:
        """
        What could come next: what is still waiting, and anything heard before, except special forms
        of something else ("went" does not come to mind for sleeping).
        """
        mind = waiting(h).values()
        return frozenset([
            *(s for s in waiting(h) if s not in said),
            *(n for p, n in self.pieces.items() if p not in self.stands_for or self.stands_for[p] in mind),
        ])

    def hear(self, words: Sequence[str], h: Happening, speaker: str = "parent") -> int:
        """Listen to a sentence, taking it to be about `h`. Returns how many of its words came unexpected."""
        pieces = [p for p, _ in self.split(words, h)]
        missing = [w for s, w in waiting(h).items() if s not in pieces]
        for p in dict.fromkeys(p for p in pieces if p not in CONTENT):      # in the order heard, so that brains are repeatable
            if p not in self.pieces and len(self.pieces) < self.SPARE:
                self.pieces[p] = f"spare {len(self.pieces)}"
            self.times[p] = self.times.get(p, 0) + 1
            for w in missing:
                self.instead[p, w] = self.instead.get((p, w), 0) + 1
            if p not in ENDINGS and p not in STOPS:
                usual = max(missing, key=lambda w: self.instead[p, w], default=self.stands_for.pop(p, None))
                if usual and self.times[p] >= 2 and self.instead.get((p, usual), 0) > 0.8 * self.times[p]:
                    self.stands_for[p] = usual
                else:
                    self.stands_for.pop(p, None)
        items, right, allowed = self._points(pieces, h, speaker)
        self.heard += 1
        return self.next.practise(items, right, self.lr, allowed)

    def learn_form(self, form: str, word: str) -> None:
        """Be told that a word is a form of another."""
        self.times[form] = self.instead[form, word] = 2
        self.stands_for[form] = word
        if form not in self.pieces and len(self.pieces) < self.SPARE:
            self.pieces[form] = f"spare {len(self.pieces)}"

    def _points(self, pieces: Sequence[str], h: Happening, speaker: str):
        """For every piece it knows in a sentence: what bears on it there, which it is, and which it could have been."""
        about, said = self._about(h, speaker), []
        items, right, allowed = [], [], []
        for p in pieces:
            if p in CONTENT or p in self.pieces:
                items.append(self._cues(about, h, said))
                right.append(p if p in CONTENT else self.pieces[p])
                allowed.append(self._allowed(h, said) | {right[-1]})
            said.append(self._plays(p, h, said))
        return items, right, allowed

    def surprise(self, heard: Sequence[Tuple[Sequence[str], Happening]], speaker: str = "parent") -> List[float]:
        """For each sentence, taken to be about something, the share of its pieces it would not have expected. Nothing is learned."""
        items, right, allowed, shares = [], [], [], []
        for words, h in heard:
            pieces = [p for p, _ in self.split(words, h)]
            points = self._points(pieces, h, speaker)
            shares.append((len(items), len(items) + len(points[0]), len(pieces)))
            for all_, new in zip((items, right, allowed), points):
                all_ += new
        wrong = [a != b for (a, _), b in zip(self.next.sort(items, allowed), right)]
        return [(sum(wrong[a:b]) + n - (b - a)) / max(n, 1) for a, b, n in shares]

    # -- Speaking -----------------------------------------------------------------------
    def say(self, h: Happening, speaker: str = "brain") -> List[str]:
        """Put it into words."""
        names = {n: p for p, n in self.pieces.items()}
        about, left = self._about(h, speaker), waiting(h)
        said: List[str] = []
        words: List[str] = []
        while len(said) < self.LONGEST:
            kind = self.next.sort([self._cues(about, h, said)], [self._allowed(h, said)])[0][0]
            if kind is None:
                break
            piece = names.get(kind, kind)
            if piece in CONTENT:
                words.append(left[piece])
            elif piece in ENDINGS and words:
                words[-1] = spell(words[-1], piece)
            elif piece not in ENDINGS:
                words.append(piece)
            if piece in STOPS:
                break
            said.append(self._plays(piece, h, said))
        return words

    def hesitation(self, h: Happening, held_back: float = 1.5) -> int:
        """At how many points of saying it another word would do nearly as well."""
        about, said, items, chosen, allowed = self._about(h, "brain"), [], [], [], []
        names = {n: p for p, n in self.pieces.items()}
        while len(said) < self.LONGEST:
            cues, may = self._cues(about, h, said), self._allowed(h, said)
            kind = self.next.sort([cues], [may])[0][0]
            if kind is None:
                return self.LONGEST
            items.append(cues), chosen.append(kind), allowed.append(may)
            piece = names.get(kind, kind)
            if piece in STOPS:
                break
            said.append(self._plays(piece, h, said))
        again = self.next.sort(items, allowed, chosen, held_back)
        return sum(a != b for (a, _), b in zip(again, chosen))

    # -- Saving -------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        np.savez_compressed(path, weights=self.next.net.syn_weight, meta_json=json.dumps({
            "seed": self.seed, "lr": self.lr, "heard": self.heard, "sorter": self.next.state(), "uses": sorted(self.next.uses.items()),
            "pieces": self.pieces, "times": self.times, "stands_for": self.stands_for, "instead": [[*k, n] for k, n in self.instead.items()],
        }))

    @classmethod
    def load(cls, path: Path, use_cpp: bool = True) -> "Speaker":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        out = cls(meta["seed"], meta["lr"], use_cpp)
        out.next.restore({"growths": meta["sorter"]["growths"], "cues": [_cue(c) for c in meta["sorter"]["cues"]]}, data["weights"])
        out.next.uses = Counter(dict(meta["uses"]))
        out.heard, out.pieces, out.times, out.stands_for = meta["heard"], meta["pieces"], meta["times"], meta["stands_for"]
        out.instead = {(p, w): n for p, w, n in meta["instead"]}
        return out


def _cue(c):
    """Lists as saved back into the tuples they were."""
    return tuple(_cue(x) for x in c) if isinstance(c, list) else c
