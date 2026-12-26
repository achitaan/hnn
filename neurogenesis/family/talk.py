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

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.conversation import AGAIN, LOST, Conversation, Reply
from neurogenesis.conversation.events import EVENT as DONE_BY_THINGS
from neurogenesis.conversation.events import OTHER
from neurogenesis.conversation.lessons import ADD, REMOVE, TELL
from neurogenesis.family.english import ENDINGS, NOUNS, PLACES, QUALITIES, VERBS, WHEN, Happening, Mention, spell
from neurogenesis.family.judge import _known, make_sense, words_of
from neurogenesis.family.parent import Child
from neurogenesis.family.speaker import CONTENT, DOES, STOPS, WHAT, WHO, Speaker, waiting
from neurogenesis.mind.recalling import Recall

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


@dataclass
class _SharedEvent:
    """An event the family remembers that also changes the things in view."""
    words: Tuple[str, ...]
    answer: str
    include_reply: bool

    def tell(self, conversation: Conversation) -> str:
        reply = conversation.say(" ".join(self.words)).text
        if self.include_reply and reply != LOST:
            return f"{reply} {self.answer}"
        return self.answer


class Talk:
    PRACTICE = 8        # times it goes over a correction at most, until it says it right
    IMAGINED = 6        # sentences of its own in which it then tries the word that was corrected

    def __init__(self, conversation: Conversation, speaker: Speaker):
        self.conversation, self.speaker = conversation, speaker
        self.told: List[Happening] = []      # on any day
        self._here = 0                       # how many of them before this conversation
        self.last: Optional[_Said] = None
        self.rng = np.random.default_rng(speaker.seed)      # for what it imagines
        self.puzzle: Optional[Tuple[str, Tuple[str, ...]]] = None    # a form of a word it asked about, and where it was

    # -- One utterance -----------------------------------------------------------------
    def say(self, text: str) -> Reply:
        sentences, answers, heard = self._consider(text)
        if all(a is None for a in answers):
            return self.conversation.say(text)
        said = []
        for sentence, answer, passed_on in zip(sentences, answers, heard):
            if answer is None:
                answer = self.conversation.say(" ".join(sentence)).text
            elif isinstance(answer, _SharedEvent):
                answer = answer.tell(self.conversation)
            elif not passed_on:
                self.conversation.begin_turn(sentence)
            said.append(answer)
        return Reply(" ".join(said), EVENT)

    def consider(self, text: str) -> Tuple[List[Tuple[str, ...]], List[Optional[str]]]:
        """The sentences in it, and what it says to each that is about something that happened."""
        sentences, events, heard = self._consider(text)
        answers = [event.tell(self.conversation) if isinstance(event, _SharedEvent) else event for event in events]
        if answers and all(a not in (None, LOST, UNKNOWN) for a in answers) and not heard[-1]:
            self.conversation.begin_turn(sentences[-1])
        return sentences, answers

    def _consider(self, text: str) -> Tuple[List[Tuple[str, ...]], List[Optional[str | _SharedEvent]], List[bool]]:
        sentences: List[Tuple[str, ...]] = [()]
        for w in words_of(text.replace("!", ".")):
            sentences[-1] += (w,)
            if w in STOPS:
                sentences.append(())
        sentences = [s for s in sentences if any(w not in STOPS for w in s)]
        answers, heard = [], []
        for s in sentences:
            before = self.conversation._before
            answers.append(self._about_events(s))
            # Forward shared events in sentence order, after any earlier answer
            # to a pending question. Do not consume a fresh prompt a second time.
            heard.append(isinstance(answers[-1], _SharedEvent) or self.conversation._before is not before)
        if all(a is None for a in answers):
            self.last = self.puzzle = None
        return sentences, answers, heard

    def _about_events(self, words: Tuple[str, ...]) -> Optional[str | _SharedEvent]:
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
        if not self._of_others(words) and self.conversation.takes(" ".join(words)):
            return None      # "i heat the bread ." is done here and now, and "i want something cold ." asks for something
        if "happened" in words and words[-1] == "?" or words[:4] == ("tell", "me", "what", "happened"):
            return " ".join(self._tell(h) for h in self.told[self._here:][-3:]) if self.told[self._here:] else UNKNOWN
        asks_who = words[:1] == ("who",) and words[-1] == "?"
        if asks_who:
            words = ("he", *words[1:-1], ".")
        h = self._understand(words)
        if h is None:
            return self._ask(words, insists=denied) if not asks_who else None
        if asks_who or h.form in ("ask", "ask_what"):
            answer = self._answer(h, who=asks_who)
            # Nothing remembered about something in view: "what is the pillow like ?"; or the conversation may remember who did it
            return None if answer == UNKNOWN and (h.who.noun in self.conversation._nouns or asks_who and isinstance(self.conversation, Recall)) else answer
        if denied and self.last is not None and self.last.about in self.told:
            self._forget(self.last.about)      # "no , the girl did"
        self._keep(h)
        kind = self.conversation.listener.understand(words, False)[0]
        if kind in (ADD, REMOVE, TELL) and any(w in self.conversation._nouns for w in words):
            return _SharedEvent(words, self._tell(h), include_reply=True)
        if self.conversation.events is not None and self.conversation.events.wants_what(words) == DONE_BY_THINGS:
            # The conversation must hear this to answer passive questions later.
            return _SharedEvent(words, self._tell(h), include_reply=False)
        if isinstance(self.conversation, Recall):
            self.conversation.remember_said(words)      # so that it can be asked what was said on a day
        return self._tell(h)

    def _keep(self, h: Happening) -> None:
        if h in self.told:
            self._forget(h, everywhere=False)
        self.told.append(h)

    def _forget(self, h: Happening, everywhere: bool = True) -> None:
        self._here -= self.told.index(h) < self._here
        self.told.remove(h)
        if everywhere and isinstance(self.conversation, Recall):
            self.conversation.take_back()

    def _of_others(self, words: Sequence[str]) -> bool:
        """Whether somebody other than the two who talk has a part in it."""
        people = {"he", "she", "we", "they"}
        return any(w in people or (n := _known(self.speaker, w, "nouns")) is not None and n not in self.conversation._nouns for w in words)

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
        about, wrong = self.last.about, self.last.words
        mine = {"brain": "i", "parent": "you"}.get(about.who.noun)
        if mine is not None and mine not in words:
            words = tuple(_TURNED.get(w, w) for w in words)
        for _ in range(self.PRACTICE):
            self.speaker.hear(words, about, "brain")
            if tuple(self.speaker.say(about)) == words:
                break
        for slot, form in self._forms_in(words, about):
            if form not in wrong:
                self._mull_over(slot, form, about)
        return self._tell(about)

    def _forms_in(self, words: Sequence[str], about: Happening) -> List[Tuple[str, str]]:
        """How a sentence says the past of its verb and several of its nouns."""
        mind, pieces = waiting(about), [p for p, _ in self.speaker.split(words, about)]
        new = [p for p in pieces if p not in CONTENT and p not in ENDINGS and self.speaker.times.get(p, 0) <= self.PRACTICE and self._word_for(p) in (None, *mind.values())]
        out = []
        for slot, changes in ((DOES, about.when == "past" and about.form == "say"), (WHO, about.who.many), (WHAT, about.what is not None and about.what.many)):
            if slot in mind and changes:
                forms = self._said_as(words, mind[slot]) or (new if slot not in pieces and len(new) == 1 else [])
                out += [(slot, forms[0])] if len(forms) == 1 else []
        return out

    def _said_as(self, words: Sequence[str], word: str) -> List[str]:
        return [w for w in words if w == word or self.speaker.stands_for.get(w) == word or any(w == spell(word, e) for e in ENDINGS)]

    def _mull_over(self, slot: str, form: str, about: Happening) -> None:
        """Say the same word in sentences it makes up, and where it comes out differently there, learn from the difference."""
        def pick(options: Sequence[str]) -> str:
            return options[int(self.rng.integers(len(options)))]

        word = waiting(about)[slot]
        for _ in range(self.IMAGINED):
            does = about.does if slot == DOES else pick([v for v, (_, done_to) in VERBS.items() if done_to])
            thing = Mention(pick([n for n, (several, _) in NOUNS.items() if several]), known=bool(self.rng.integers(2)))
            somebody = Mention(pick(("he", "she", "we", "they", "brain", "parent")))
            it = Mention(word, many=True, known=bool(self.rng.integers(2)))
            h = Happening(
                it if slot != DOES and self.rng.integers(2) else somebody, does, (thing if slot == DOES else it) if VERBS[does][1] else None,
                when="past" if slot == DOES else pick(("past", "now", "always", "later")),
            )
            if h.who == h.what:
                h = replace(h, what=thing)
            for _ in range(self.PRACTICE):
                said = self.speaker.say(h)
                as_before = self._said_as(said, word)
                if len(as_before) != 1 or as_before[0] == form:
                    break
                self.speaker.hear([form if w == as_before[0] else w for w in said], h, "brain")

    # -- Forms of words it does not know -------------------------------------------------
    def _ask(self, words: Tuple[str, ...], insists: bool = False) -> Optional[str]:
        """Ask about the only word it does not know in a sentence that is otherwise about somebody doing something.
        "They threw the flower" can pass for the flower leaving, until the person says it again with "no ,"."""
        listener, nouns = self.conversation.listener, self.conversation._nouns
        strange = [w for w in words if w.isalpha() and self._word_for(w) is None and self.speaker.times.get(w, 0) < 3 and w not in (*QUALITIES, *PLACES, *WHEN.values())]
        does = [v for w in words if (v := _known(self.speaker, w, "verbs")) and v not in _SENSING]
        people = [w for w in words if w in _PEOPLE or (n := _known(self.speaker, w, "nouns")) and n not in nouns]
        if "means" in words or not (people or does) or not insists and listener.understand(words, False)[0] in (ADD, REMOVE, TELL) and any(w in nouns for w in words):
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
        self._keep(h)
        self.last = _Said(h, [])
        return f"okay , {form} means {meant} . {self._learn(sentence)}"

    def start_over(self) -> None:
        """Another conversation. What it was told in earlier ones it can still be asked for."""
        self._here, self.last, self.puzzle = len(self.told), None, None
        self.conversation.start_over()

    def forget_told(self) -> None:
        """Lose all that was told, on any day."""
        self.told = []
        if isinstance(self.conversation, Recall):
            self.conversation.forget_told()
        self.start_over()

    def judge(self, sentences: Sequence[str]) -> Optional[List[float]]:
        return self.conversation.judge(sentences)

    def sleep(self) -> None:
        """The day is over. What it was told stays, and what it was corrected in was practised at once."""
        self._here, self.last, self.puzzle = len(self.told), None, None
        self.conversation.sleep()

    # -- Saving --------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        self.conversation.save(path)
        self.speaker.save(Path(path).with_suffix(".family.npz"))
        Path(path).with_suffix(".happenings.json").write_text(json.dumps([asdict(h) for h in self.told]))

    @classmethod
    def load(cls, path: str | Path, conversation: Optional[Conversation] = None) -> "Talk":
        """`conversation`: the one kept at `path`, if it is of another kind (`mind.Mind`) and already there."""
        family = Path(path).with_suffix(".family.npz")
        # Conversations saved before it could speak about events have no speaker yet
        talk = cls(conversation or Conversation.load(path), Speaker.load(family) if family.exists() else raise_speaker())
        told = Path(path).with_suffix(".happenings.json")
        if told.exists():
            talk.told = [Happening(**{k: Mention(**x) if isinstance(x, dict) else x for k, x in h.items()}) for h in json.loads(told.read_text())]
            talk._here = len(talk.told)
        return talk


def raise_speaker(seed: int = 0, sentences: int = 1600) -> Speaker:
    """A brain that a parent has talked with, pointing at what is meant."""
    child = Child(seed, "shown")
    for _ in range(sentences):
        child.exchange()
    return child.speaker
