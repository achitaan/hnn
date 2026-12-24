"""
Which of two sentences sounds right? A brain that learned to speak from a parent can tell, a little.

It looks for the thing the sentence could mean that would make it least surprising, and counts how
many of the words it then still would not have expected (`Speaker.surprise`). Words it does not
know surprise it in any sentence. Finding the nouns and verbs in a sentence, and the list of what it
could mean, are fixed; what is expected is learned.
"""

from __future__ import annotations

import re
from dataclasses import replace
from functools import lru_cache
from typing import Any, Dict, Iterator, List, Optional, Sequence

from neurogenesis.family.english import ENDINGS, NOUNS, PLACES, QUALITIES, VERBS, WHEN, Happening, Mention, spell
from neurogenesis.family.speaker import Speaker

_THINGS = {"nouns": tuple(NOUNS), "verbs": tuple(VERBS)}


def _known(speaker: Speaker, word: str, kind: str) -> Optional[str]:
    """The noun or verb that a word is a form of, as far as this brain has found out."""
    special = speaker.stands_for.get(word, word)
    return next((w for w in _THINGS[kind] if w in (word, special) or any(spell(w, e) == word for e in ENDINGS)), None)


def _first_idea(speaker: Speaker, words: Sequence[str]) -> Happening:
    nouns = [n for w in words if (n := _known(speaker, w, "nouns"))]
    verbs = [v for w in words if (v := _known(speaker, w, "verbs")) and v not in nouns]
    qualities = [w for w in words if w in QUALITIES and w not in nouns]
    place = next((w for w in words if w in PLACES), None)
    pronoun = next((p for w, p in (("he", "he"), ("she", "she"), ("it", "it"), ("we", "we"), ("they", "they"), ("i", "parent"), ("you", "brain")) if w in words), None)
    mentions = ([Mention(pronoun)] if pronoun else []) + [Mention(n) for n in nouns[:2]]
    who = mentions[0] if mentions else Mention("it")
    what = mentions[1] if len(mentions) > 1 and (verbs or place) else None
    return Happening(who, verbs[0] if verbs else None, what, like=qualities[0] if qualities and not verbs else None,
                     place=place if what is not None and not verbs else None, when="now",
                     timed=any(w in WHEN.values() for w in words))


def _other_ideas(h: Happening, words: Sequence[str]) -> Iterator[List[Happening]]:
    """The same idea with one respect changed at a time, for every respect that can be told from a sentence."""
    yield [replace(h, when=w) for w in WHEN]
    yield [replace(h, form=f) for f in ("say", "deny", "ask", "ask_what")]
    qualities = [w for w in words if w in QUALITIES]
    for name in ("who", "what"):
        m = getattr(h, name)
        if m is not None and not m.is_pronoun:
            yield [replace(h, **{name: replace(m, many=many, known=known)}) for many in ((False,) if m.mass else (False, True)) for known in (True, False)]
            if qualities:
                yield [h, replace(h, **{name: replace(m, quality=qualities[0])}, like=None), replace(h, **{name: replace(m, quality=qualities[0])})]


def surprise(speaker: Speaker, sentence: str) -> float:
    """The share of words that are unexpected, whatever it takes the sentence to mean."""
    words = tuple(re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[.,?;!]", sentence.lower()))
    idea = _first_idea(speaker, words)
    least = speaker.surprise([(words, idea)])[0]
    for _ in range(2):
        before = least
        for step in range(8):
            options = next((o for i, o in enumerate(_other_ideas(idea, words)) if i == step), None)
            if options is None:
                break
            found = speaker.surprise([(words, o) for o in options])
            best = min(range(len(options)), key=found.__getitem__)
            if found[best] < least:
                idea, least = options[best], found[best]
        if least == before:
            break
    return least


def take_shared_test(final: bool = False, sentences: int = 1600, note: str = "") -> Dict[str, Any]:
    """
    The shared language test (`neurogenesis.language_test`, a separate change) for the conversation
    brain of `gpt-talk`, with sentences judged by a brain of the same seed that was corrected by a parent.
    """
    from neurogenesis.family.parent import Child
    from neurogenesis.language_test.models import TalkerProbe
    from neurogenesis.language_test.run import DEV_SEEDS, FINAL_SEEDS, _talking, take_test

    class Corrected(TalkerProbe):
        name = "parent"

        def __init__(self, seed: int):
            super().__init__(_talking(seed))
            child = Child(seed, "corrected")
            for _ in range(sentences):
                child.exchange()
            self.judged = lru_cache(None)(lambda sentence: -surprise(child.speaker, sentence))

        def judge(self, sentences: Sequence[str]) -> List[float]:
            return [self.judged(s) for s in sentences]

    return take_test(Corrected, FINAL_SEEDS if final else DEV_SEEDS, final, note=note)


if __name__ == "__main__":
    import json
    import sys

    from neurogenesis.language_test.run import show

    result = take_shared_test("--final" in sys.argv, note="learned sentences from a parent's corrections")
    print(show([result]))
    if "--out" in sys.argv:
        with open(sys.argv[sys.argv.index("--out") + 1], "w") as f:
            json.dump(result, f, indent=1)
