"""
Telling the brain what happened, and correcting how it says it.

`Talk` goes around the conversation of `gpt-talk`. Sentences about the things in view go on to that
conversation unchanged. What somebody did ("the dog ate the bread ."), which it has no use for, is
understood as the meaning that makes the sentence least surprising (`make_sense`), remembered, and
said back in the brain's own words. When the person then says the same thing in other words, the
brain takes that as a correction and practises until it says it that way:

    > some mice open some doors .          the mouses open some doors .
    > no , some mice open some doors .     some mice open some doors .
    > i am painting some knives .          you are painting some knifes .
    > no , i am painting some knives .     you are painting some knives .

Which sentences are about events, that a rephrased sentence is a correction, and how a question is
matched with what it remembers are fixed rules. How things are said is learned.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from neurogenesis.conversation.conversation import AGAIN, LOST, Conversation, Reply
from neurogenesis.conversation.events import EVENT as DONE_BY_THINGS
from neurogenesis.conversation.events import OTHER
from neurogenesis.conversation.lessons import ADD, REMOVE, TELL
from neurogenesis.family.english import ENDINGS, NOUNS, PLACES, QUALITIES, VERBS, WHEN, Happening, Mention, spell
from neurogenesis.family.judge import _known, make_sense, words_of
from neurogenesis.family.parent import Child
from neurogenesis.family.speaker import CONTENT, STOPS, Speaker, waiting

EVENT, UNKNOWN = "event", "i do not know ."
_OPENERS = (("no",), ("yes",), ("okay",), ("oh",), ("well",), ("you", "mean"), ("i", "mean"), ("you", "say"), ("we", "say"), ("say",), AGAIN, (",",), (":",))
_SENSING = ("bite", "taste", "touch", "hold", "smell", "see", "hear")     # done to things in view, these are for the conversation
_PEOPLE = ("i", "you", "he", "she", "we", "they")
_TURNED = {"i": "you", "you": "i", "am": "are", "are": "am", "was": "were", "were": "was"}


@dataclass
class _Said:
    """The last thing it said about an event."""
    about: Happening
    words: List[str]


class Talk:
    PRACTICE = 8        # times it goes over a correction at most, until it says it right

    def __init__(self, conversation: Conversation, speaker: Speaker):
        self.conversation, self.speaker = conversation, speaker
        self.told: List[Happening] = []
        self.last: Optional[_Said] = None
        self.puzzle: Optional[Tuple[str, Tuple[str, ...]]] = None    # a form of a word it asked about, and where it was

    # -- One utterance -----------------------------------------------------------------
    def say(self, text: str) -> Reply:
        sentences: List[Tuple[str, ...]] = [()]
        for w in words_of(text.replace("!", ".")):
            sentences[-1] += (w,)
            if w in STOPS:
                sentences.append(())
        sentences = [s for s in sentences if any(w not in STOPS for w in s)]
        answers = [self._about_events(s) for s in sentences]
        if all(a is None for a in answers):
            self.last = self.puzzle = None
            return self.conversation.say(text)
        said = [a if a is not None else self.conversation.say(" ".join(s)).text for a, s in zip(answers, sentences)]
        return Reply(" ".join(said), EVENT)

    def _about_events(self, words: Tuple[str, ...]) -> Optional[str]:
        """A reply to a sentence about something that happened, or None if it is about something else."""
        if self.conversation.puzzle is not None:
            return None      # it has just asked what a word means
        if words[-1] not in STOPS:
            words += (".",)
        if words[:len(AGAIN)] == AGAIN and self.last is None or self._among_things(words):
            return None
        if self.puzzle is not None:
            answer = self._be_told(words)
            if answer is not None:
                return answer
        corrected = self._as_correction(words)
        if corrected is not None:
            return self._learn(corrected)
        denied, words = words[0] == "no", self._without_opener(words)
        if "happened" in words and words[-1] == "?" or words[:4] == ("tell", "me", "what", "happened"):
            return " ".join(self._tell(h) for h in self.told[-3:]) if self.told else UNKNOWN
        asks_who = words[:1] == ("who",) and words[-1] == "?"
        if asks_who:
            words = ("he", *words[1:-1], ".")
        h = self._understand(words)
        if h is None:
            return self._ask(words) if not asks_who else None
        if asks_who or h.form in ("ask", "ask_what"):
            answer = self._answer(h, who=asks_who)
            # Nothing remembered about something in view: "what is the pillow like ?"
            return None if answer == UNKNOWN and h.who.noun in self.conversation._nouns else answer
        if denied and self.last is not None and self.last.about in self.told:
            self.told.remove(self.last.about)      # "no , the girl did"
        self.told = [t for t in self.told if t != h] + [h]
        kind = self.conversation.listener.understand(words, False)[0]
        if kind in (ADD, REMOVE, TELL) and any(w in self.conversation._nouns for w in words):
            reply = self.conversation.say(" ".join(words)).text      # it changes what is in view too
            return f"{reply} {self._tell(h)}" if reply != LOST else self._tell(h)
        if self.conversation.events is not None and self.conversation.events.wants_what(words) == DONE_BY_THINGS:
            self.conversation.say(" ".join(words))      # so that it can be asked in passive ways as well
        return self._tell(h)

    def _among_things(self, words: Sequence[str]) -> bool:
        """Whether this is about what one thing in view did to another ("the bell hit the coin ."), or asks about that."""
        talk = self.conversation
        if talk.events is None or "happened" in words and self.told:
            return False
        named = [w for w in words if _known(self.speaker, w, "nouns") or w in talk._nouns]
        if words[-1] != "?":
            return len(set(named)) > 1 and all(w in talk.scene for w in named)
        ours = any(h.does and any(_known(self.speaker, w, "verbs") == h.does or self.speaker.stands_for.get(w) == h.does for w in words) for h in self.told)
        return bool(talk.happened) and not ours and talk.events.wants_what(words, talk.happened) != OTHER

    # -- Understanding -----------------------------------------------------------------
    def _is_event(self, h: Happening) -> bool:
        """Done by somebody, and not by sensing something in view, which the conversation is for."""
        if h.does is None:
            return h.who.noun in ("brain", "parent", "he", "she", "we", "they") or not h.who.is_pronoun and h.who.noun not in self.conversation._nouns
        in_view = h.what is not None and h.what.noun in self.conversation.scene
        return h.does not in _SENSING or not in_view and (h.when == "past" or h.who.noun not in ("brain", "parent", "we", "they"))

    def _understand(self, words: Sequence[str]) -> Optional[Happening]:
        """What a sentence says, if every word in it has a place in that."""
        sure = {"form": ("ask_what" if words[0] == "what" else "ask") if words[-1] == "?" else "deny" if "not" in words else "say"}
        if any(self.speaker.stands_for.get(w) in VERBS for w in words):
            sure["when"] = "past"      # forms like "went"
        h, _ = make_sense(self.speaker, words, lambda i: self._unplaced(words, i), **sure)
        if h.does is None and h.like is None and h.place is None or h.does and h.what is None and VERBS[h.does][1] and h.form != "ask_what":
            return None
        return h if self._unplaced(words, h) == 0 and self._is_event(h) else None

    def _unplaced(self, words: Sequence[str], h: Happening) -> int:
        """Words that have no place in this meaning, and parts of it that the sentence does not mention."""
        pieces = [p for p, _ in self.speaker.split(words, h)]
        stands = [self.speaker.stands_for.get(p) for p in pieces]
        mind = waiting(h)
        lost = sum(p not in CONTENT and (p not in self.speaker.pieces or w is not None and w not in mind.values()) for p, w in zip(pieces, stands))
        # "mice" are several
        one = sum(m is not None and not m.many and m.noun in stands for m in (h.who, h.what))
        # Somebody only called "he" has to be mentioned
        pronoun = {"brain": "you", "parent": "i"}.get(h.who.noun, h.who.noun)
        # It has no place for "you" in "i gave you a book"
        others = sum(w in _PEOPLE and not (h.who.is_pronoun and w == pronoun) for w in words)
        # "The wet wood" is something else than "i made the wood wet"
        apart = sum(m is not None and m.quality is not None and not any(
            w == m.quality and self._word_for(then) == m.noun for w, then in zip(words, words[1:])) for m in (h.who, h.what))
        return lost + one + others + apart + (h.who.is_pronoun and pronoun not in words) + sum(s not in pieces and w not in stands for s, w in mind.items())

    # -- Speaking ----------------------------------------------------------------------
    def _tell(self, h: Happening) -> str:
        words = self.speaker.say(h)
        self.last = _Said(h, words)
        return " ".join(words)

    def _answer(self, asked: Happening, who: bool = False) -> str:
        """What it remembers about that, latest first."""
        def same(a: Optional[Mention], b: Optional[Mention]) -> bool:
            return (a and a.noun) == (b and b.noun)
        fits = [h for h in reversed(self.told) if h.does == asked.does and h.place == asked.place and (who or same(h.who, asked.who))]
        exact = [h for h in fits if (asked.form == "ask_what" or same(h.what, asked.what)) and (asked.does or h.like == asked.like)]
        exact.sort(key=lambda h: h.when != asked.when)
        if exact:
            opener = "" if who or asked.form == "ask_what" else "no , " if exact[0].form == "deny" else "yes , "
            return opener + self._tell(exact[0])
        return "no , " + self._tell(fits[0]) if fits and not who else UNKNOWN

    # -- Being corrected ---------------------------------------------------------------
    @staticmethod
    def _without_opener(words: Tuple[str, ...]) -> Tuple[str, ...]:
        while True:
            opener = next((o for o in _OPENERS if words[:len(o)] == o and len(words) > len(o) + 1), None)
            if opener is None:
                return words
            words = words[len(opener):]

    def _as_correction(self, words: Tuple[str, ...]) -> Optional[Tuple[str, ...]]:
        """How the person would have said what it said last, if this tells."""
        if self.last is None:
            return None
        about, said = self.last.about, self.last.words
        short = self._without_opener(words)
        body = [w for w in short if w not in (".", ",")]
        if len(body) >= 3 and body[-2] == "not" and body[-1] in said and body[-1] != body[-3]:     # "went , not goed ."
            return tuple(body[-3] if w == body[-1] else w for w in said)
        if len(body) == 1 and short != words:                                                      # "no , went ."
            changed = [w for w in said if any(w == spell(x, e) for x in waiting(about).values() for e in ENDINGS)]
            return tuple(body[0] if w == changed[0] else w for w in said) if len(changed) == 1 and body[0] not in said else None
        if short[-1] != "." or list(short) == said:
            return None
        pieces = [p for p, _ in self.speaker.split(short, about)]
        missing = [s for s in waiting(about) if s not in pieces]
        mind = waiting(about).values()
        others = [p for p in pieces if p not in CONTENT and p not in ENDINGS and self._word_for(p) not in (None, *mind)]
        new = [p for p in pieces if p not in CONTENT and p not in ENDINGS and (self.speaker.times.get(p, 0) < 3 or self._word_for(p) in mind)]
        pronoun = {"brain": ("i", "you"), "parent": ("i", "you")}.get(about.who.noun, (about.who.noun,)) if about.who.is_pronoun else None
        if others or len(new) != len(missing) or len(missing) > 1 or pronoun and short[0] not in pronoun:
            return None       # something else is said, or something about somebody else
        h = self._understand(short)
        if h is not None and (h.when, h.form, h.who.noun) != (about.when, about.form, about.who.noun) and not (h.who.is_pronoun and about.who.is_pronoun and h.form == about.form and h.when == about.when):
            return None       # another time, or denied: that is a new fact, not another way to say this one
        return short

    def _word_for(self, piece: str) -> Optional[str]:
        """The noun or verb a word is a form of, if any."""
        return _known(self.speaker, piece, "nouns") or _known(self.speaker, piece, "verbs")

    def _learn(self, words: Tuple[str, ...]) -> str:
        """Go over a correction until it comes out like that. Said about "i" or "you", it is turned around first."""
        assert self.last is not None
        about = self.last.about
        mine = {"brain": "i", "parent": "you"}.get(about.who.noun)
        if mine is not None and mine not in words:
            words = tuple(_TURNED.get(w, w) for w in words)
        for _ in range(self.PRACTICE):
            self.speaker.hear(words, about, "brain")
            if tuple(self.speaker.say(about)) == words:
                break
        return self._tell(about)

    # -- Forms of words it does not know -------------------------------------------------
    def _ask(self, words: Tuple[str, ...]) -> Optional[str]:
        """Ask about the only word it does not know in a sentence that is otherwise about somebody doing something."""
        listener, nouns = self.conversation.listener, self.conversation._nouns
        strange = [w for w in words if w.isalpha() and self._word_for(w) is None and self.speaker.times.get(w, 0) < 3 and w not in (*QUALITIES, *PLACES, *WHEN.values())]
        does = [v for w in words if (v := _known(self.speaker, w, "verbs")) and v not in _SENSING]
        people = [w for w in words if w in _PEOPLE or (n := _known(self.speaker, w, "nouns")) and n not in nouns]
        if "means" in words or not (people or does) or listener.understand(words, False)[0] in (ADD, REMOVE, TELL) and any(w in nouns for w in words):
            return None
        if not strange:
            return LOST if does and words[-1] != "?" else None
        verb = any(_known(self.speaker, w, "verbs") for w in words)
        if len(strange) > 1 or strange[0] in nouns or words[-1] == "?" or verb and strange[0] in listener.little:
            return None
        self.puzzle = (strange[0], words)
        return f"what does {strange[0]} mean ?"

    def _be_told(self, words: Tuple[str, ...]) -> Optional[str]:
        """What the word it asked about means."""
        assert self.puzzle is not None
        (form, sentence), self.puzzle = self.puzzle, None
        # "it means break .", "broke means break .", "to break ." or "break .", but not another try at the whole sentence
        told = words[words.index("means") + 1:] if "means" in words else words if len(words) <= 3 else ()
        verb = next((w for w in told if w in VERBS), None)
        noun = next((w for w in told if w in NOUNS), None)
        if verb is None and noun is None:
            return None
        meant = verb or noun
        self.speaker.learn_form(form, meant)
        h = self._understand(sentence)
        if h is None:
            return f"okay , {form} means {meant} ."
        if verb and h.when == "always":      # a form of its own, without "will" or "did", is about the past
            h = replace(h, when="past")
        self.told.append(h)
        self.last = _Said(h, [])
        return f"okay , {form} means {meant} . {self._learn(sentence)}"

    def start_over(self) -> None:
        self.told, self.last, self.puzzle = [], None, None
        self.conversation.start_over()

    def judge(self, sentences: Sequence[str]) -> Optional[List[float]]:
        return self.conversation.judge(sentences)

    def sleep(self) -> None:
        """The day is over. What it was told stays, and what it was corrected in was practised at once."""
        self.last = self.puzzle = None
        self.conversation.sleep()

    # -- Saving --------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        self.conversation.save(path)
        self.speaker.save(Path(path).with_suffix(".family.npz"))

    @classmethod
    def load(cls, path: str | Path) -> "Talk":
        family = Path(path).with_suffix(".family.npz")
        # Conversations saved before it could speak about events have no speaker yet
        return cls(Conversation.load(path), Speaker.load(family) if family.exists() else raise_speaker())


def raise_speaker(seed: int = 0, sentences: int = 1600) -> Speaker:
    """A brain that a parent has talked with, pointing at what is meant."""
    child = Child(seed, "shown")
    for _ in range(sentences):
        child.exchange()
    return child.speaker
