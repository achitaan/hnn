"""
Sentences heard in conversations while growing up, for learning what a sentence wants.

A lesson is a sentence together with what the grown-up shows by how they react: what kind of
answer it wants, and which part each word plays in it. Nothing here says how the brain should
decide that; it has to find cues that also hold for sentences it never heard.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

# What a sentence wants
DESCRIBE, CONFIRM, IDENTIFY, SAME, ADD, REMOVE, TELL, DEFINE = KINDS = (
    "describe", "confirm", "identify", "same", "add", "remove", "tell", "define",
)
# What a word does in it: names a thing, helps to pick one out, is asked or said of it, says what
# is done, is a word being explained, is the explanation, or is a little word: one that belongs to
# the phrase for a thing ("the", "one"), or any other
THING, PICKS, SAID, ACT, DEFINED, MEANS, PHRASE, LITTLE = PARTS = (
    "thing", "picks", "said", "act", "defined", "means", "phrase", "little",
)

SENSE_VERBS: Dict[str, str] = {
    "taste_bite": "taste", "touch_feel": "feel", "look_see": "look", "listen_hear": "sound",
}
ACT_VERBS: Dict[str, Tuple[str, ...]] = {
    "taste_bite": ("bite", "taste"), "touch_feel": ("touch", "hold"), "look_see": ("look at",), "listen_hear": ("listen to",),
}

Tagged = List[Tuple[str, str]]   # words with the part each one plays

LESSONS: Dict[str, Tuple[str, ...]] = {
    "scene": (
        "i see a {a}", "there is a {a}", "here is a {a}", "you see a {a}", "i have a {a}", "this is a {a}",
        "now you see a {a}", "here we have a {a}",
    ),
    "describe": (
        "what does {r} {s} like ?", "how does {r} {s} ?", "tell me how {r} {s}s .", "i {v} {r} .", "now i {v} {r} .",
        "i want to {v} {r} .", "please {v} {r} .", "you {v} {r} .", "let me {v} {r} .", "can you {v} {r} ?",
        "do you know how {r} {s}s ?", "what do you feel when you {v} {r} ?", "and how does {r} {s} ?",
        "now {v} {r} .", "she wants to {v} {r} .", "say how {r} {s}s .", "will you {v} {r} ?", "what is it like when i {v} {r} ?",
        "if i {v} {r} , how does it {s} ?", "tell me what {r} {s}s like .",
    ),
    "safe": (
        "is {r} safe ?", "and is {r} safe ?", "do you think {r} is safe ?", "tell me if {r} is safe .", "i want to know if {r} is safe .",
        "is it true that {r} is safe ?", "{r} is safe , is it ?",
    ),
    "confirm": (
        "is {r} {q} ?", "and is {r} {q} ?", "do you think {r} is {q} ?", "tell me if {r} is {q} .", "is {r} very {q} ?",
        "does {r} feel {q} ?", "can {r} be {q} ?", "i want to know if {r} is {q} .", "{r} is {q} , yes ?", "is {r} {q} now ?",
        "will {r} be {q} ?", "do you know if {r} is {q} ?", "is {r} still {q} ?", "but is {r} {q} ?", "{r} is {q} , no ?",
        "{r} is not {q} , is it ?",
    ),
    "identify": (
        "which one is {q} ?", "what is {q} ?", "which is the {q} one ?", "what is the {q} one ?", "what is {r} ?", "which one is {r} ?",
        "tell me which one is {q} .", "find the {q} one .", "show me {r} .", "and which one is {q} ?", "do you see the {q} one ?",
        "where is the {q} one ?", "which of them is {q} ?", "what is {r} called ?", "can you find something {q} ?", "is there something {q} ?",
        "give me the {q} one .", "do you know which one is {q} ?", "tell me what {r} is .", "something is {q} , what is it ?",
    ),
    "same": (
        "and {r} ?", "what about {r} ?", "and what about {r} ?", "now {r} .", "how about {r} ?", "no , {r} .", "no , i mean {r} .",
        "{r} ?", "and now {r} ?", "but what about {r} ?", "i mean {r} .", "and then {r} ?", "not that , {r} .",
    ),
    "add": (
        "now there is a {n} too .", "there is also a {n} .", "here is a {n} .", "i put a {n} next to it .", "now i have a {n} .",
        "look , there is a {n} .", "and a {n} comes .", "i give you a {n} .", "she brings a {n} too .", "here comes a {n} .",
        "now we get a {n} .", "i also see a {n} .", "someone puts a {n} here .", "i found a {n} .",
    ),
    "remove": (
        "the {n} is gone .", "i take the {n} away .", "now the {n} is gone .", "she took the {n} .", "the {n} goes away .",
        "there is no {n} now .", "i eat up the {n} .", "we lost the {n} .", "the {n} is not here now .", "put the {n} away .",
        "i throw the {n} away .", "i give the {n} to her .", "the {n} went away .", "bye , {n} .",
    ),
    "tell": (
        "now the {n} is {q} .", "the {n} is {q} now .", "the {n} is {q} .", "look , the {n} is {q} .", "the {n} gets {q} .",
        "i make the {n} {q} .", "this {n} is {q} .", "the {n} was not {q} , but now it is {q} .", "oh , the {n} feels {q} .",
        "she makes the {n} {q} .", "the {n} is very {q} today .", "the {n} is getting {q} .", "your {n} is {q} .",
    ),
    "define": (
        "{w} means {m} .", "{w} is {m} .", "{w} is the same as {m} .", "it means {m} .", "that means {m} .", "{m} .",
        "the word {w} means {m} .", "to be {w} is to be {m} .", "{w} is a word for {m} .", "we say {w} , it means {m} .",
        "{w} ? that is {m} .", "something {w} is {m} .", "i mean {m} .", "it is the same as {m} .", "if it is {w} , it is {m} .",
    ),
    "new_thing": (
        "a {w} is {q} and {q2} .", "the {w} is {q} and {q2} .", "this is a {w} , it is {q} and {q2} .", "a {w} is a thing that is {q} and {q2} .",
        "i know a {w} , it is {q} and {q2} .", "a {w} feels {q} and {q2} .",
    ),
}

REFERENCES: Dict[str, Tuple[str, ...]] = {
    "quality": ("the {q} one", "the {q} one", "the one that is {q}", "this {q} one", "something {q}", "a {q} one"),
    "name": ("the {n}", "the {n}", "this {n}", "a {n}", "the other thing , the {n}"),
    "place": ("the {p} one", "the {p}", "this {p} one"),
    "beside": ("the one next to the {n}", "the one beside the {n}", "what is next to the {n}"),
    "it": ("it",),
    "other": ("the other one", "the other", "this other one"),
}
PLACES = ("first", "second", "third", "last")
# Words of references that help to pick the object out; the rest are little words
_PICKING = frozenset({*PLACES, "next", "beside", "other", "it", "not"})


def tag_reference(form: str, **slots: str) -> Tagged:
    parts = {"{q}": PICKS, "{n}": THING, "{p}": PICKS}
    return [
        (slots[w[1:-1]], parts[w]) if w in parts else (w, PICKS if w in _PICKING else PHRASE) for w in form.split()
    ]


def tag(template: str, reference: Tagged = (), **slots: str) -> Tagged:
    """Fill in a sentence. Slots: n, q, q2, w, m, s (sense verb), v (what is done), a (a list of things)."""
    parts = {
        "n": THING, "q": SAID, "q2": SAID, "s": ACT, "v": ACT, "w": DEFINED, "m": MEANS,
    }
    out: Tagged = []
    for word in template.split():
        slot = re.fullmatch(r"\{(\w+)\}(s?)", word)
        if slot is None:
            out.append((word, ACT if word == "safe" else LITTLE))
        elif slot[1] == "r":
            out += reference
        elif slot[1] == "a":
            things = slots["a"].split()
            for i, thing in enumerate(things):
                if i:
                    out += [("and", LITTLE), ("a", LITTLE)] if i == len(things) - 1 else [(",", LITTLE), ("a", LITTLE)]
                out.append((thing, THING))
            out.append((".", LITTLE))
        else:
            first, *rest = slots[slot[1]].split()   # "look at"
            out += [(first + slot[2], parts[slot[1]])] + [(w, LITTLE) for w in rest]
    return out


@dataclass(frozen=True)
class Lesson:
    kind: str
    words: Tuple[str, ...]
    parts: Tuple[str, ...]
    act: str = ""     # what the grown-up is seen doing, if anything


def build_lessons(n: int, seed: int, wordings: Mapping[str, Sequence[str]] = LESSONS,
                  references: Mapping[str, Sequence[str]] = REFERENCES, things: Sequence[str] = CORE_CONCEPTS) -> List[Lesson]:
    rng = np.random.default_rng(seed + 61_000)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    def reference(but: Optional[str] = None) -> Tagged:
        kind = pick([k for k in references if k != but])
        return tag_reference(pick(references[kind]), q=pick(ATTRIBUTE_WORDS), n=pick(things), p=pick(PLACES))

    out: List[Lesson] = []
    groups = list(wordings)
    for i in range(n):
        group = groups[i % len(groups)]
        act = pick(list(SENSE_VERBS))
        q, q2 = (str(x) for x in rng.choice(ATTRIBUTE_WORDS, 2, replace=False))
        # Mostly it is a quality that gets explained, sometimes something one does
        w, m = (q, q2) if rng.random() < 0.7 else (pick(ACT_VERBS[act]).split()[0], SENSE_VERBS[act])
        if group == "new_thing":
            w = pick(things)
        template = pick(wordings[group])
        words = tag(
            template, reference("quality" if group == "identify" else None), n=pick(things), q=q, q2=q2, w=w, m=m, s=SENSE_VERBS[act],
            v=pick(ACT_VERBS[act]), a=" ".join(str(x) for x in rng.choice(things, int(rng.integers(1, 5)), replace=False)),
        )
        if group == "identify":   # there the quality is what picks the object out
            words = [(x, PICKS if p == SAID else p) for x, p in words]
        if group == "new_thing":
            words = [(x, THING if p == DEFINED else p) for x, p in words]
        kind = {"scene": ADD, "safe": DESCRIBE, "new_thing": TELL}.get(group, group)
        out.append(Lesson(kind, tuple(x for x, _ in words), tuple(p for _, p in words), "safety_check" if group == "safe" else act))
    return out
