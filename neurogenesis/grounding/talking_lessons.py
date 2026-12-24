"""
What people say to and around the brain while it learns to talk (`talk.py`).

The wordings of PR 14's conversation lessons are kept (`conversation/lessons.py`). Added are
questions about several things at once, about what is not so and about what happens, and the
answers that grown-ups give, from which the brain learns to form its own.

None of these wordings may come from the shared language test (`tests/test_grounded_talk.py` checks
the practice ones). `DEV_ASKED` and `FINAL_ASKED` are for testing and appear in no lesson.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.lessons import (
    ACT, CONFIRM, DESCRIBE, IDENTIFY, KINDS, LESSONS, LITTLE, PARTS, PHRASE, PICKS, REFERENCES, SAID, TELL, THING, Lesson,
    build_lessons, tag_reference,
)
from neurogenesis.grounding.sentences import does, doing, done
from neurogenesis.world.everyday_world import ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING

# Further things a sentence can want, and further parts a word can play: saying how something
# happens or where it is, and turning what is said into its opposite
EITHER, EVERY, COUNT, WHO, WHERE_IS, DOING, SO, HAPPENS, EVENT = MORE_KINDS = (
    "either", "every", "count", "who", "where is", "doing", "so", "happens", "event",
)
WAY, DENIES = MORE_PARTS = ("way", "denies")
ALL_KINDS, ALL_PARTS = KINDS + MORE_KINDS, PARTS + MORE_PARTS

# {r} a phrase for a thing, {q} {q2} qualities; the rest as in `sentences.py`: {A} {B} are "the dog",
# {p} a place, {does} {doing} {done} {do} forms of a verb
ASKED: Dict[str, Tuple[str, ...]] = {
    EITHER: (
        "would you say {r} is {q} or {q2} ?", "{q} or {q2} , what do you think {r} is ?", "tell me if {r} is {q} or {q2} .",
        "does {r} feel {q} or {q2} ?", "i can not tell if {r} is {q} or {q2} .", "what is {r} , {q} or {q2} ?",
        "do you call {r} {q} or {q2} ?", "well , is {r} more {q} or more {q2} ?", "{r} , is that {q} or {q2} ?",
        "does {r} seem {q} , or does it seem {q2} ?", "is it {q} that {r} is , or {q2} ?", "you say {r} is {q} , or did you say {q2} ?",
    ),
    EVERY: (
        "are they all {q} ?", "is each of them {q} ?", "is everything here {q} ?", "all of these are {q} , right ?",
        "is every one of them {q} ?", "would you say they are all {q} ?", "are all these things {q} ?", "tell me if everything is {q} .",
        "do all of them look {q} ?", "all {q} , are they ?", "is it true that all these are {q} ?", "are both of them {q} ?",
    ),
    COUNT: (
        "how many {q} ones are there ?", "count the {q} ones .", "how many things here are {q} ?", "tell me how many are {q} .",
        "can you count what is {q} ?", "how many {q} things do you see ?", "of these , how many are {q} ?", "say how many {q} ones we have .",
        "what is the number of {q} things ?", "how many would you call {q} ?",
    ),
    "not so": (
        "is {r} not {q} ?", "so {r} is not {q} ?", "you mean {r} is not {q} ?", "do you agree that {r} is not {q} ?",
        "is it so that {r} is not {q} ?", "they say {r} is not {q} , are they right ?", "tell me if {r} is not {q} .",
        "am i right that {r} is not {q} ?", "could it be true that {r} is not {q} ?", "{r} is not {q} , true ?",
        "i think {r} is not {q} , am i right ?", "is it right to say that {r} is not {q} ?",
    ),
    "not that": (
        "which of them is not {q} ?", "show me something not {q} .", "what here is not {q} ?", "give me the one which is not {q} .",
        "point at whatever is not {q} .", "i want something that is not {q} .", "which thing is not {q} ?", "tell me what is not {q} .",
        "choose one that is not {q} .", "do you see anything not {q} ?",
    ),
    "both": (
        "which one is both {q} and {q2} ?", "what is {q} and {q2} ?", "show me the {q} and {q2} one .", "find something {q} that is {q2} too .",
        "which of them is {q} and {q2} ?", "i want the one that is {q} but not {q2} .", "what here is {q} but not {q2} ?",
        "show me the {q} {q2} one .", "tell me which is {q} as well as {q2} .", "which thing is {q} and {q2} at once ?",
    ),
    "what is it": (
        "something here is {q} , what do you call it ?", "one of them is {q} , what is its name ?", "i think of a thing that is {q} , what is it ?",
        "the {q} one , what is its name ?", "you see the {q} thing , what is it called ?", "what is the thing called that is {q} ?",
        "that {q} one , which is it ?", "the thing which is {q} , what do we call it ?",
    ),
    "in the row": (
        "which one is {p} ?", "what comes {p} here ?", "what is the {p} one ?", "name the {p} one .", "which thing is the {p} one ?",
        "tell me what comes {p} .", "who is {p} in the row ?", "what stands {p} ?", "what is {p} ?",
    ),
    DESCRIBE: (
        "say something about {r} .", "what can you tell me about {r} ?", "describe {r} .", "what kind of thing is {r} ?",
        "what do you know about {r} ?", "tell us about {r} .", "what is special about {r} ?", "talk about {r} .",
        "how is {r} ?", "what sort of thing is {r} , what is it like ?",
    ),
    WHO: (
        "who {does} {B} ?", "who is {doing} {B} ?", "what is {doing} {B} ?", "which of them is {doing} {B} ?", "who {did} {B} ?",
        "what is {A} {doing} ?", "who is {A} {doing} ?", "who does {A} {do} ?", "what does {A} {do} ?", "who is {done} by {A} ?",
        "what is {done} by {A} ?", "which of them is {done} ?", "who was {done} ?", "who gets {done} by {A} ?", "what got {done} ?",
        "who is {doing} ?", "what is {doing} ?", "which of them is {doing} ?", "who did the {doing} ?", "who is doing the {doing} ?",
        "tell me who {does} {B} .", "tell me who is {done} .", "who {does} here ?", "the one who is {done} , who is it ?",
        "the one who is {doing} , who is it ?", "by whom is {B} {done} ?",
    ),
    "who goes": (
        "who is {doing} {p} {B} ?", "what {does} {p} {B} ?", "{p} what is {A} {doing} ?", "what is {A} {doing} {p} ?", "who is {doing} ?",
        "which of them {does} {p} {B} ?", "tell me who is {doing} {p} {B} .",
    ),
    "who is there": (
        "what is {p} {B} ?", "who is {p} {B} ?", "what stands {p} {B} ?", "which of them is {p} {B} ?", "what is {A} {p} ?",
        "what do you see {p} {B} ?", "{p} what is {A} ?", "tell me what is {p} {B} .", "is there something {p} {B} ?",
    ),
    WHERE_IS: (
        "where is {A} ?", "tell me where {A} is .", "where do you see {A} ?", "do you know where {A} is ?", "and where is {A} now ?",
        "where can i find {A} ?", "i am looking for {A} , where is it ?", "where does {A} stand ?", "say where {A} is .",
        "here is {A} , but where is it ?", "look for {A} , where is it now ?",
    ),
    DOING: (
        "what is {A} doing ?", "tell me what {A} is doing .", "what does {A} do ?", "do you see what {A} is doing ?", "what is {A} up to ?",
        "say what {A} does .", "and what is {A} doing now ?", "what do you see {A} do ?",
        "here is {A} , what does it do ?", "you see {A} , what is it doing there ?", "watch {A} , what does it do ?", "look at {A} and tell me what it does .", "now look at {A} , what does it do there ?", "see {A} , tell me what it does .",
    ),
    SO: (
        "is {A} {p} {B} ?", "do you see {A} {p} {B} ?", "is it so that {A} is {p} {B} ?", "do you think {A} is {p} {B} ?", "{A} is {p} {B} , right ?",
        "is {A} {doing} {B} ?", "is {B} {done} by {A} ?", "does {A} {do} {B} ?", "do you think {A} is {doing} {B} ?", "did {A} {do} {B} ?",
        "tell me if {A} is {doing} {B} .", "{A} {does} {B} , right ?", "was {B} {done} by {A} ?", "is it so that {B} is {done} by {A} ?",
    ),
    "goes so": (
        "is {A} {doing} {p} {B} ?", "does {A} {do} {p} {B} ?", "is {A} {doing} ?", "does {A} {do} ?", "do you see {A} {doing} {p} {B} ?",
        "tell me if {A} is {doing} .", "{A} {does} {p} {B} , right ?",
    ),
    HAPPENS: (
        "what happens ?", "what do you see ?", "tell me what you see .", "what is going on ?", "say what happens .", "what is happening here ?",
        "what can you see now ?", "tell me what is going on .", "describe what you see .", "and what happens now ?",
    ),
    EVENT: (
        "{A} {does} {B} .", "{B} is {done} by {A} .", "{A} is {doing} {B} .", "{A} is {p} {B} .", "{A} {did} {B} .", "{B} was {done} by {A} .",
        "look , {A} {does} {B} .", "now {A} is {p} {B} .", "i saw that {A} {did} {B} .", "yesterday {B} was {done} by {A} .",
        "{A} stands {p} {B} .", "oh , {B} gets {done} by {A} .",
    ),
    "events": (
        "{A} is {doing} and {B} is {doing} .", "{A} {does} and {B} {does} .", "{A} is {p} me and {B} is {p} you .", "{A} is {p} us .",
        "{A} is up there and {B} is down here .", "{A} was {p} me , {B} was {p} him .", "{A} stands {p} here and {B} stands {p} there .",
    ),
    "event of one": ("{A} {does} .", "{A} is {doing} .", "{A} {does} {p} {B} .", "{A} is {doing} {p} {B} .", "now {A} {does} .", "{A} was {doing} ."),
}
# Which kind each of these is, what they are about, and whether qualities pick the thing out
_AS = {
    "not so": CONFIRM, "not that": IDENTIFY, "both": IDENTIFY, "what is it": IDENTIFY, "in the row": IDENTIFY,
    "who goes": WHO, "who is there": WHO, "goes so": SO, "event of one": EVENT, "events": EVENT,
}
_PICKED = frozenset({"not that", "both", "what is it"})
_GOES = frozenset({"who goes", "goes so", "event of one"})
ORDER_WORDS = ("first", "second", "third", "last")

# Like PR 14's, plus some with "not"
POINTERS = {**REFERENCES, "not": ("something not {q}", "whichever one is not {q}", "the thing which is not {q}", "that one , not the {q} one")}

DEV_ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: ("hey , is {A} {q} at all ?", "can you say if {A} is {q} ?"),
    "not so": ("so is it true , {A} is not {q} ?",),
    EITHER: ("now is {A} {q} , or is it {q2} ?",),
    IDENTIFY: ("i need the {q} one , which is it ?", "what in here is {q} ?"),
    "not that": ("one of these is not {q} , which one ?",),
    COUNT: ("so how many are {q} here ?",),
    EVERY: ("are all three of these {q} ?",),
    "in the row": ("who stands {p} here ?",),
    WHO: ("can you see who is {doing} {B} ?", "and who is {done} by {A} ?"),
    "who is there": ("now what do we have {p} {B} ?",),
    WHERE_IS: ("so where did {A} go ?", "where is {A} standing ?"),
    DOING: ("look at {A} , what is it doing ?",),
    SO: ("so is {A} {p} {B} now ?", "is {A} really {doing} {B} ?"),
    HAPPENS: ("and what do you see here ?",),
}
FINAL_ASKED: Dict[str, Tuple[str, ...]] = {
    CONFIRM: ("please tell me , is {A} {q} ?", "i ask you if {A} is {q} .", "is that right , {A} is {q} ?"),
    "not so": ("you think that {A} is not {q} , right ?", "is it a fact that {A} is not {q} ?"),
    EITHER: ("what would you call {A} , {q} or {q2} ?", "is that {A} {q} or is it {q2} ?"),
    IDENTIFY: ("please find me the {q} one .", "what do you see that is {q} ?", "name one thing that is {q} ."),
    "not that": ("find me one thing that is not {q} .", "what do you see that is not {q} ?"),
    COUNT: ("how many of these things are {q} ?", "please count all the {q} ones ."),
    EVERY: ("is every thing you see {q} ?", "all three are {q} , is that so ?"),
    "in the row": ("which of these is the {p} ?", "now what is the {p} one here ?"),
    WHO: ("who do you see {doing} {B} ?", "please tell me who is {done} by {A} .", "which thing {does} {B} ?"),
    "who is there": ("which thing is {p} {B} ?", "can you see what is {p} {B} ?"),
    WHERE_IS: ("i can not find {A} , where is it ?", "please say where {A} is now ."),
    DOING: ("what do you think {A} is doing here ?", "can you tell me what {A} is doing ?"),
    SO: ("would you say that {A} is {p} {B} ?", "do you believe {A} is {doing} {B} ?", "is it true that {B} is {done} by {A} ?"),
    HAPPENS: ("now tell me what is happening .", "what are you looking at ?"),
}


def did(verb: str) -> str:
    return {
        "throw": "threw", "eat": "ate", "bite": "bit", "break": "broke", "catch": "caught", "hold": "held", "hit": "hit", "fall": "fell",
        "spin": "spun", "shake": "shook", "rise": "rose", "sleep": "slept", "sing": "sang", "grow": "grew", "shrink": "shrank",
        "run": "ran", "fly": "flew", "slide": "slid",
    }.get(verb) or done(verb)


def verb_slots(verb: str) -> Dict[str, str]:
    return {"does": does(verb), "doing": doing(verb), "done": done(verb), "do": verb, "did": did(verb)}


_PART = {"q": SAID, "q2": SAID, "p": WAY, "does": WAY, "doing": WAY, "done": WAY, "do": WAY, "did": WAY}


def asked(template: str, slots: Mapping[str, str], reference: Sequence[Tuple[str, str]] = (), part=_PART) -> Tuple[List[str], List[str]]:
    """The words of a sentence with the part of each. {A} and {B} come from `slots` as "red dog"."""
    words: List[str] = []
    parts: List[str] = []
    for token in template.split():
        name = token.strip("{}") if token[0] == "{" else ""
        if name == "r":
            found = list(reference)
        elif name in ("A", "B"):
            *qualities, noun = slots[name].split()
            found = [("the", PHRASE), *((q, PICKS) for q in qualities), (noun, THING)]
        elif name:
            said = slots[name].split()
            found = [(w, LITTLE if len(said) > 1 and w in ("the", "of", "to", "from") else part[name]) for w in said]
        else:
            found = [(token, DENIES if token == "not" else LITTLE)]
        words += [w for w, _ in found]
        parts += [p for _, p in found]
    return words, parts


def talking_lessons(n: int, seed: int, things: Sequence[str]) -> List[Lesson]:
    """PR 14's lessons, as far as they are about something in this world, mixed with the new ones."""
    rng = np.random.default_rng(seed + 62_000)
    adjectives = list(ADJECTIVES)

    def pick(options):
        return options[int(rng.integers(len(options)))]

    old = build_lessons(n, seed, {k: v for k, v in LESSONS.items() if k != "safe"}, things=things)
    known = {*adjectives}
    from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS      # some of these are unknown in this world

    strange = {a: pick(adjectives) for a in ATTRIBUTE_WORDS if a not in known}
    out = []
    for lesson in old:
        swap = {a: pick(adjectives) for a in strange}
        words = tuple(swap.get(w, w) for w in lesson.words)
        # What is denied of a thing is not said of it
        parts = tuple(DENIES if w == "not" and p == LITTLE and SAID in lesson.parts[i:i + 3] else p for i, (w, p) in enumerate(zip(words, lesson.parts)))
        out.append(Lesson(lesson.kind, words, parts, lesson.act))
    groups = list(ASKED)
    for i in range(n):
        group = groups[i % len(groups)]
        kind = _AS.get(group, group)
        place = pick(PATHS) if group in _GOES else pick(ORDER_WORDS) if group == "in the row" else pick(PLACES)
        verb = pick(GOING if group in _GOES and rng.random() < 0.7 else STAYING if group in _GOES else ACTING)
        a, b = (str(x) for x in rng.choice(things, 2, replace=False))
        q, q2 = (str(x) for x in rng.choice(adjectives, 2, replace=False))
        dressed = [f"{pick(adjectives)} {x}" if rng.random() < 0.15 else x for x in (a, b)]
        refer = pick([k for k in POINTERS if k != "beside"])
        reference = tag_reference(pick(POINTERS[refer]), q=pick(adjectives), n=pick(things), p=pick(ORDER_WORDS))
        part = {**_PART, **({"q": PICKS, "q2": PICKS} if group in _PICKED else {}), **({"p": PICKS} if group == "in the row" else {})}
        words, parts = asked(pick(ASKED[group]), {"A": dressed[0], "B": dressed[1], "q": q, "q2": q2, "p": place, **verb_slots(verb)}, reference, part)
        if group in _PICKED:
            parts = [PICKS if p == DENIES else p for p in parts]
        out.append(Lesson(kind, tuple(words), tuple(parts)))
    # "an apple", which PR 14's wordings leave at "a"
    out = [replace(x, words=tuple("an" if w == "a" and n[0] in "aeiou" else w for w, n in zip(x.words, (*x.words[1:], ".")))) for x in out]
    return [out[int(i)] for i in rng.permutation(len(out))]


# What grown-ups answer. Slots stand for what is on their mind: 1 and 2 are the things, "act" is how
# it was sensed, "how" what happens, "where" the place, "n" how many of them, "word" one they do not know.
ANSWERS: Dict[str, Tuple[str, ...]] = {
    "name": ("it is the <1> .",),
    "yes quality": ("yes , the <1> is <q> .",),
    "no quality": ("no , the <1> is not <q> .",),
    "no quality other": ("no , the <1> is <q> .",),
    "yes not": ("yes , the <1> is not <q> .",),
    "quality": ("the <1> is <q> .", "the <1> is <q> and <q> ."),
    "sensed": ("the <1> <act> <q> .", "the <1> <act> <q> and <q> ."),
    "count": ("<n> is <q> .", "<n> are <q> ."),
    "count none": ("no , they are not <q> .",),
    "yes all": ("yes , all of them are <q> .",),
    "place": ("the <1> is <where> the <2> .",),
    "doing": ("the <1> is <how> .", "the <1> is <how> the <2> .", "the <1> is <how> <where> the <2> ."),
    "yes place": ("yes , the <1> is <where> the <2> .",),
    "no place": ("no , the <1> is <where> the <2> .",),
    "yes doing": ("yes , the <1> is <how> .", "yes , the <1> is <how> the <2> .", "yes , the <1> is <how> <where> the <2> ."),
    "no doing": ("no , the <1> is <how> .", "no , the <1> is <how> the <2> .", "no , the <1> is <how> <where> the <2> ."),
    "no": ("no .",),
    "yes": ("yes .",),
    "see": ("i see the <1> .",),
    "noted": ("okay , the <1> is <q> .",),
    "okay": ("okay .",),
    "gone": ("okay , the <1> is gone .",),
    "means": ("okay , <word> means <q> .",),
    "ask": ("what does <word> mean ?",),
    "lost": ("i do not know .",),
}
