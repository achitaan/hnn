"""
What a model has to be able to do to take the test, and the two brains that take it.

A model is anything with these three methods (subclass `Model` and fill in what it can do):

  judge(sentences)   how acceptable each sentence is, higher is better; None if it cannot say
  choose(item)       the index of the answer it picks for a `Choice`
  speak(item)        its reply to a `Speak` prompt, as words separated by spaces

A model that answers in words only needs `reply(scene, context, text)`: `choose` then takes the one
option it mentions. The scene is seen, not told: each model is shown `item.scene` in its own way.
"""

from __future__ import annotations

import copy
import re
from typing import Any, List, Optional, Sequence

import numpy as np

from neurogenesis.language_test import world as w
from neurogenesis.language_test.items import Choice, Speak


def words_of(text: str) -> List[str]:
    """Lower-case words and punctuation marks; "isn't" stays one word, as in child-directed speech corpora."""
    return re.findall(r"[a-z0-9_]+(?:'[a-z]+)?|[.,?;!]", text.lower())


def said_option(reply: str, options: Sequence[str]) -> Optional[int]:
    """The one option that the reply mentions, if it mentions exactly one."""
    said = set(words_of(reply))
    found = [i for i, option in enumerate(options) if option in said]
    return found[0] if len(found) == 1 else None


class Model:
    name = "model"

    def judge(self, sentences: Sequence[str]) -> Optional[List[float]]:
        return None

    def choose(self, item: Choice) -> Optional[int]:
        return said_option(self.reply(item.scene, item.context, item.question), item.options)

    def speak(self, item: Speak) -> str:
        return self.reply(item.scene, item.context, item.prompt)

    def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
        raise NotImplementedError


class Chance(Model):
    """Guesses. Its replies are a few random words about the scene."""
    name = "chance"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def judge(self, sentences: Sequence[str]) -> List[float]:
        return [float(x) for x in self.rng.random(len(sentences))]

    def choose(self, item: Choice) -> int:
        return int(self.rng.integers(len(item.options)))

    def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
        pool = [*scene, *w.QUALITIES, "yes", "no", "the", "is", "it", "not"]
        return " ".join(str(x) for x in self.rng.choice(pool, int(self.rng.integers(2, 7)))) + " ."


# ---------------------------------------------------------------------------
# The brains. They were raised on "i see a apple , a bell and a coin .", so that is how they are shown a scene.
# ---------------------------------------------------------------------------
def shown(scene: Sequence[str]) -> str:
    named = [f"a {t}" for t in scene]
    return "i see " + (" , ".join(named[:-1]) + " and " if len(named) > 1 else "") + named[-1] + " ."


class Describer(Model):
    """A brain as `gpt-train --everything` raises it (PR 12): it answers through `think_turn`."""
    name = "pr12"

    def __init__(self, brain: Any):
        self.brain = brain

    def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
        brain = copy.copy(self.brain)
        brain.reset_working_memory()
        said = ""
        for sentence in (shown(scene), *context, text):
            try:
                said = " ".join(brain.think_turn(sentence).generated_tokens)
            except ValueError:
                said = ""
        return said


class Talker(Model):
    """The same brain after its conversation lessons (PR 14): it answers through `Conversation.say`."""
    name = "pr14"

    def __init__(self, conversation: Any):
        self.conversation = conversation

    def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
        talk = copy.deepcopy(self.conversation)     # what one question teaches does not leak into the next
        talk.say(shown(scene))
        said = ""
        for sentence in (*context, text):
            said = talk.say(sentence).text
        return said


class Reader(Talker):
    """
    The same with a dictionary at hand: it looks up words it does not know, and tells how much sense
    a sentence makes by reading what its words mean. It knows no grammar.
    """
    name = "dictionary"

    def judge(self, sentences: Sequence[str]) -> List[float]:
        return [self.conversation.dictionary.fits(words_of(s)) for s in sentences]


class TalkerProbe(Talker):
    """
    The same, with a guess at grammar that it was never built for: a sentence counts as better the
    sooner its listening circuit settles on what the sentence wants.
    """
    name = "pr14_probe"

    def judge(self, sentences: Sequence[str]) -> List[float]:
        from neurogenesis.transformer.episodes import tokenize_text

        ear = self.conversation.listener
        out = []
        for sentence in sentences:
            words = tokenize_text(sentence)
            sorts = [ear.sort_of(x) for x in words]
            shape = ear._shape(words, sorts)
            short = ear._in_short(shape, ear._parts(shape, sorts, "?"))
            out.append(float(ear.wants.sort([ear._sentence_cues(shape, short)], [ear._may_want(sorts, True)])[0][1]))
        return out


class Joined(Talker):
    """
    The talking brain with every language skill (`learn_to_converse` with `word_kinds`, `words` and
    `own_sentences`), which also judges sentences.
    """
    name = "joined"

    def judge(self, sentences: Sequence[str]) -> Optional[List[float]]:
        return self.conversation.judge(sentences)
