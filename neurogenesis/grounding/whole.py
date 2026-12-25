"""
One brain for both ways of talking.

The talking brain of `neurogenesis.conversation` speaks well about the 24 things it grew up with, and knows
word forms, thousands of descriptions and what usually comes next. The `GroundedBrain` knows 185 everyday
things and 45 doings by seeing and feeling them. `Whole` holds both:

  - What it is shown (`look`, `watch`), it sees with the grounded senses, and talks about that way.
  - When somebody only tells it things, the talking brain answers. As soon as a thing or quality comes up that
    only the other one knows, the other one thinks the conversation through again and goes on.
  - What somebody did ("the dog found a coin yesterday .") goes to `family.Talk` as long as nothing is in view, if
    the brain has it and it understands every word. That one says it back and can be corrected ("no , ...").
  - Before the grounded half asks what a word means, it looks in the talking half's `WordStore`.
  - Whether a sentence is good English, the talking half judges.

Which half speaks and when one asks the other is a fixed list. All else either half has learned.

To talk with it (the first time it is raised, which takes about 40 minutes):

    python -m neurogenesis.grounding.whole [--every-skill]

With `--every-skill` the talking half also foresees what happens, makes plans, fetches things and learns from its days.
"""

from __future__ import annotations

import copy
import sys
from typing import Any, Dict, List, Optional, Sequence

from neurogenesis.conversation.conversation import LOST, Conversation
from neurogenesis.family.talk import UNKNOWN
from neurogenesis.family.talk import Talk as Teller
from neurogenesis.grounding.first_lessons import DESCRIBE, IDENTIFY, LITTLE, THING as NOUN
from neurogenesis.grounding.first_listener import NEW
from neurogenesis.grounding.talk import Talk, spelled_out
from neurogenesis.grounding.talking_lessons import SO
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.world.everyday_world import ACTING, PLACES, Scene, Thing
from neurogenesis.world.verb_world import PERSONS

_STOPS = frozenset(".?!;")


class Whole:
    def __init__(self, conversation: Conversation, talk: Talk, teller: Optional[Teller] = None):
        """The `teller`, if any, goes around the same conversation."""
        assert teller is None or teller.conversation is conversation
        self.conversation, self.talk, self.teller = conversation, talk, teller
        self.start_over()

    def __deepcopy__(self, memo: dict) -> "Whole":
        """A brain that can go its own way from here, if what the grounded half is taught is taken back with `Talk.forget_since`."""
        new = Whole.__new__(Whole)
        new.__dict__.update(self.__dict__, conversation=copy.deepcopy(self.conversation, memo), teller=copy.deepcopy(self.teller, memo), heard=list(self.heard))
        return new

    def start_over(self) -> None:
        (self.teller or self.conversation).start_over()
        self.talk.start_over()
        self.heard: List[str] = []            # what was said, as long as nothing was shown and the talking brain answers
        self.told_everyday = False            # whether the teller took something that the rest of the talking half has no idea of
        self.everyday = False                 # whether the grounded half is the one that talks

    def meet(self, stimuli: Sequence[Dict[str, Any]], **more: Any) -> str:
        """Come upon things of the talking half's own world, if that half has every skill (`mind.Mind.meet`)."""
        self.start_over()
        return self.conversation.meet(stimuli, **more).text

    def look(self, things: Sequence[Thing]) -> None:
        self.start_over()
        self.talk.look(things)
        self.everyday = True

    def watch(self, film: Scene) -> None:
        self.start_over()
        self.talk.watch(film)
        self.everyday = True

    def say(self, text: str) -> str:
        if not self.everyday:
            self.heard.append(text)
            other = self.told_everyday or self._only_grounded(text)
            told = self._told(text, other)
            if told is not None:
                self.told_everyday = other
                return told
            if not other:
                reply = self.conversation.say(text).text
                if LOST not in reply or not self._named(text):
                    return reply
            self.everyday = True
            return [self._say(x) for x in self.heard][-1]
        return self._say(text)

    def judge(self, sentences: Sequence[str]) -> Optional[List[float]]:
        return self.conversation.judge(sentences)

    def _told(self, text: str, other: bool) -> Optional[str]:
        """What the teller says, if all of this is about what somebody did, and it knows what to say. `other`: the grounded half could take it."""
        if self.teller is None:
            return None
        _, answers = self.teller.consider(text)
        puzzle, self.teller.puzzle = self.teller.puzzle, None
        if not answers or any(a is None or a in (LOST, UNKNOWN) for a in answers):
            return None
        if other and puzzle is not None and self.talk.ear.sort_of(puzzle[0]) not in (None, NEW):
            return None       # the grounded half knows that word
        self.teller.puzzle = puzzle
        return " ".join(answers)

    def _named(self, text: str) -> List[str]:
        """The things and people in it that the talking half cannot name."""
        ear, other = self.talk.ear, self.conversation
        return [w for w in ear.apart(tokenize_text(spelled_out(text))) if ear.sort_of(w) == NOUN and other.listener.own_name(w) not in other._nouns]

    def _only_grounded(self, text: str) -> bool:
        """
        Whether it speaks of a thing or quality that only the grounded half knows. People do not count, since
        the talking half can hear of them too ("the baby ate the apple").
        """
        ear, other = self.talk.ear, self.conversation.listener
        words = ear.apart(tokenize_text(spelled_out(text)))         # marks names that are none here ("watch the apple")
        return any(
            ear.sort_of(w) in (NOUN, "quality") and w not in PERSONS and other.own_name(w) not in self.conversation._nouns
            and w not in other.little and other.meaning(w) is None for w in words
        )

    def _say(self, text: str) -> str:
        sentences: List[List[str]] = [[]]
        for token in tokenize_text(spelled_out(text).replace("!", ".")):
            sentences[-1].append(token)
            if token in _STOPS:
                sentences.append([])
        said = [self._respond(words) for words in sentences if any(w not in _STOPS for w in words)]
        return " ".join(said)

    def _respond(self, words: List[str]) -> str:
        talk, ear, other = self.talk, self.talk.ear, self.conversation.listener
        apart = ear.apart(words)
        kind, parts, sorts = ear.understand(apart, talk.puzzle is not None)
        # The one that matters most is a word that the talking half hardly ever heard, and one that seems to play a part
        new = [(other.familiar(w), p == LITTLE, w) for w, p, s in zip(apart, parts, sorts) if s == NEW and w not in other.little]
        word = min(new, key=lambda x: x[:2])[2] if new else None
        if word and kind in (IDENTIFY, DESCRIBE, SO) and {*sorts} <= {None, NEW, NOUN}:       # then it must hang on that word
            thought = self._think_of(word)
            if thought:
                return f"{thought} {talk.say(' '.join(words))}"
        reply = talk.say(" ".join(words))
        if word and kind == IDENTIFY and {*sorts} <= {None, NEW} and talk.puzzle is None and not talk.met:       # it just named something
            talk.puzzle = word, words
            return talk.voice.say("ask", {"<word>": [word]})
        if talk.puzzle is not None and talk.puzzle[1]:
            asked = talk.puzzle[1]
            thought = self._think_of(word or talk.puzzle[0])
            if thought:
                talk.puzzle = None
                return f"{thought} {talk.say(' '.join(asked))}"
        return reply

    def _think_of(self, word: str) -> Optional[str]:
        """Take a new word to mean the one quality in its description, and say so; None if there is not exactly one."""
        store, ear = self.conversation.words, self.talk.ear
        if store is None or not (word.isascii() and word.isalpha()):
            return None
        qualities = [w for w in store.describe([word])[0] if ear.sort_of(w) == "quality" and w in self.talk.lexicon.ids]
        if len(qualities) != 1:
            return None
        ear.told(word, qualities[0])
        return f"i think {word} means {qualities[0]} ."


def main() -> None:
    from neurogenesis.grounding.whole_benchmark import whole_brain

    whole = whole_brain(42, skills="--every-skill" in sys.argv[1:])
    world = whole.talk.brain.world
    print("Say something. \"/look cat box\" shows it things, \"/film\" shows it a film, \"/again\" starts over and \"/bye\" ends the talk.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        command, *words = text.split() or [""]
        if command == "/bye":
            break
        if command == "/look":
            unknown = [w for w in words if w not in world.words]
            if unknown or not words:
                print(f"It can be shown any of these: {' '.join(sorted(world.words))}")
            else:
                whole.look([world.thing(w) for w in words])
        elif command == "/film":
            place = bool(world.rng.random() < 0.5)
            choice = str(world.rng.choice(PLACES if place else ACTING))
            whole.watch(world.scene(world.thing(), world.thing(), **{"place" if place else "verb": choice}))
        elif command == "/again":
            whole.start_over()
        elif text:
            print(whole.say(text))


if __name__ == "__main__":
    main()
