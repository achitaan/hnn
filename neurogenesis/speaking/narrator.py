"""
Telling what one senses and does.

`Narrator` turns what is in the brain's working memory (which things it recognises, how they look,
feel, taste and sound to it, and what it has done with them) into things worth saying
(`Message`), and `Speaker` finds the words. What is worth saying is a fixed list; how it is
said is learned. Nothing here knows the true qualities of a thing, only what the brain perceives.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.speaking.lessons import SENSES, build_lessons
from neurogenesis.speaking.meaning import ADVICE, BE, DO, HERE, KNOWN, MORE, NEW, Fact, Message, Thing
from neurogenesis.speaking.speaker import Speaker
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX, _OPP_MAP, SpikingCorticalTransformer
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS

SENSED_BY: Dict[str, str] = {"touch": "feel", "hold": "feel", "bite": "taste", "taste": "taste", "look": "look", "listen": "sound"}
_PAIRS = tuple((a, _OPP_MAP[a]) for a in _OPP_MAP if a < _OPP_MAP[a] and ATTRIBUTE_WORDS[a] != "edible")
_BAD = ("hazard", "sharp", "hot")


def learn_to_speak(model: SpikingCorticalTransformer, seed: int = 0, n_lessons: int = 8000, keep_out: bool = False) -> Speaker:
    """Teach a brain that knows words and things to build sentences, by listening to someone who talks about them."""
    if dict(model.hear(["dangerous"])).get("dangerous") != "hazard":
        model.learn_meaning("dangerous", "hazard")
    meanings: Dict[str, Optional[str]] = {}

    def evokes(word: str) -> Optional[str]:
        if word in _ATTR_TO_IDX:
            return word
        if word not in meanings:
            meanings[word] = dict(model.hear([word])).get(word)
        return meanings[word]

    speaker = Speaker(evokes, seed, model.backend == "cpp")
    nouns = set(model.sensory_brain.noun_word_to_slot)
    speaker.learn(build_lessons(n_lessons, seed, keep_out=keep_out), nouns)
    return speaker


class Narrator:
    """What the brain has to say about a scene it senses."""
    SURE = 0.6       # how strong a quality must be to be mentioned
    APART = 0.35     # how far apart two things must be to be compared

    def __init__(self, model: SpikingCorticalTransformer, speaker: Speaker):
        self.model, self.speaker = model, speaker

    def look_around(self, sensed: Sequence[Mapping[str, Any]]) -> None:
        """Sense up to four groups of things. Each is what one of its things feels like, and how many there are of it."""
        stimuli = {i: {k: v for k, v in s.items() if k != "count"} for i, s in enumerate(sensed)}
        slots = self.model.encode_scene_to_working_memory([f"object_{i}" for i in stimuli], raw_stimuli=stimuli)
        words = {slot: word for word, slot in self.model.sensory_brain.noun_word_to_slot.items()}
        self.things = [(words[s.noun_slot], int(x.get("count", 1))) for s, x in zip(slots, sensed)]
        self.felt = [np.asarray(s.sensory_profile, dtype=np.float32) for s in slots]

    def _thing(self, i: int, how: str = KNOWN) -> Thing:
        return Thing(*self.things[i], how)

    def _strongest(self, i: int, sense: str, n: int = 2) -> Tuple[str, ...]:
        """What a sense tells most clearly about a thing, if anything (a coin has no taste)."""
        felt = self.felt[i]
        best = sorted(SENSES[sense], key=lambda q: -felt[_ATTR_TO_IDX[q]])[:n]
        return tuple(q for q in best if felt[_ATTR_TO_IDX[q]] >= self.SURE)

    def thoughts(self, deeds: Sequence[Tuple[str, int, bool]] = ()) -> List[Message]:
        """What there is to say. `deeds`: what it does with which thing, and whether that was before."""
        out: List[Message] = []
        n = len(self.things)
        for i in range(n - 1):
            out.append(Message((self._thing(i, NEW), self._thing(i + 1, NEW)), (Fact(HERE, 0, other=1),)))
        for i in range(n):
            looks = self._strongest(i, "look", 1)
            out.append(Message((self._thing(i, NEW),), (Fact(HERE, 0), Fact(BE, 0, looks)) if looks else (Fact(HERE, 0),)))
            out += self._advice(i)
        for act, i, before in deeds:
            did, sense = Fact(DO, 0, (), act, before=before), SENSED_BY[act]
            felt = self._strongest(i, sense)
            out.append(Message((self._thing(i),), (did, Fact(BE, 0, felt, sense, before=before)) if felt else (did,)))
        for i in range(n):
            for j in range(i + 1, n):
                out += self._compare(i, j)
        return out

    def _advice(self, i: int) -> List[Message]:
        felt = self.felt[i]
        q = max(_BAD, key=lambda q: felt[_ATTR_TO_IDX[q]])
        level = float(felt[_ATTR_TO_IDX[q]])
        if 0.4 < level < 0.75:
            return []     # not sure enough to advise anyone
        return [Message((self._thing(i),), (Fact(ADVICE, 0, (), "touch", no=level >= 0.75), Fact(BE, 0, (q,), no=level < 0.75)))]

    def _compare(self, i: int, j: int) -> List[Message]:
        """How two things differ most, and what they share."""
        a, b = self.felt[i], self.felt[j]
        two = (self._thing(i), self._thing(j))
        gaps = {q: float(a[q] - b[q]) for pair in _PAIRS for q in pair}
        q = max(gaps, key=lambda q: gaps[q])
        word, opposite = ATTRIBUTE_WORDS[q], ATTRIBUTE_WORDS[_OPP_MAP[q]]
        out: List[Message] = []
        if gaps[q] >= self.APART:
            out.append(Message(two, (Fact(MORE, 0, (word,), other=1),)))
            if a[q] >= self.SURE and b[q] <= 1 - self.SURE:
                out.append(Message(two, (Fact(BE, 0, (word,)), Fact(BE, 1, (opposite,)))))
                out.append(Message(two, (Fact(BE, 0, (word,)), Fact(BE, 1, (word,), no=True))))
        both = max((x for pair in _PAIRS for x in pair), key=lambda x: min(a[x], b[x]))
        if min(a[both], b[both]) >= self.SURE:
            out.append(Message(two, tuple(Fact(BE, k, (ATTRIBUTE_WORDS[both],)) for k in (0, 1))))
        return out

    def tell(self, deeds: Sequence[Tuple[str, int, bool]] = ()) -> List[str]:
        return self.speaker.say_all(self.thoughts(deeds))
