"""
Sentences that call for thinking events through, comparing, or making something happen, as heard
while growing up. Test wordings are in `held_out_wordings`; none of those is used here.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

# What an utterance calls for
TALK, WISH, HAPPEN, HOW, WHY, MAKE, COMPARE = CALLS = ("talk", "wish", "happen", "how", "why", "make", "compare")

LESSONS: Dict[str, Tuple[str, ...]] = {
    HAPPEN: (
        "i {e} {r} .", "now i {e} {r} .", "we {e} {r} .", "then i {e} {r} .", "first i {e} {r} .", "and i {e} {r} .",
        "please {e} {r} .", "you {e} {r} .", "i want to {e} {r} .", "let us {e} {r} .", "they {e} {r} .",
        "can you {e} {r} ?", "she wants to {e} {r} .", "what if i {e} {r} ?", "{e} {r} .", "now {e} {r} .",
        "i {e} {r} again .", "you may {e} {r} .", "i just had to {e} {r} .", "if you {e} {r} , what then ?",
        "i am about to {e} {r} .", "he likes to {e} {r} .", "oh no , i {e} {r} .", "this time i {e} {r} .",
        "my sister and i {e} {r} .", "could you {e} {r} for me ?", "after that i {e} {r} .", "well , {e} {r} then .",
    ),
    HOW: (
        "how do i make {r} {q} ?", "how do we make {r} {q} ?", "how does {r} get {q} ?", "how do i get {r} {q} ?",
        "what do i have to do to make {r} {q} ?", "how could {r} become {q} ?", "do you know how to make {r} {q} ?",
        "i want to know how to make {r} {q} .", "show me how to get {r} {q} .", "what should i do if i want {r} to be {q} ?",
        "what makes {r} {q} ?", "tell me how to make {r} {q} .", "how can one make {r} {q} ?", "how is {r} made {q} ?",
        "what does it take to make {r} {q} ?", "what do you do to get {r} {q} ?", "i wonder how to make {r} {q} .",
        "how will {r} ever be {q} ?", "by doing what will {r} be {q} ?", "what do people do so that {r} becomes {q} ?",
        "which way could i make {r} {q} ?", "in what way does {r} become {q} ?",
    ),
    WHY: (
        "why ?", "why is that ?", "how come ?", "and why ?", "but why ?", "why is it so ?", "tell me why .",
        "why is {r} {q} ?", "why did {r} get {q} ?", "why has {r} become {q} ?", "what is the reason that {r} is {q} ?",
        "tell me why {r} is {q} .", "how did {r} get {q} ?", "i wonder why {r} is {q} .", "why would {r} be {q} ?",
        "can you say why {r} is {q} ?", "what did i do that {r} is {q} ?", "why do you think {r} is {q} ?",
        "how did {r} become {q} ?", "what has been done to {r} , it is {q} ?", "because of what is {r} {q} ?",
        "i want to know why {r} is {q} .", "why is {r} suddenly {q} ?", "what could have made it so that {r} is {q} ?",
    ),
    MAKE: (
        "make {r} {q} .", "can you make {r} {q} ?", "you should make {r} {q} .", "i want you to make {r} {q} .",
        "get {r} {q} .", "could you make {r} {q} for me ?", "now make {r} {q} .", "let {r} become {q} .",
        "will you make {r} {q} ?", "make {r} {q} for me .", "find out how and make {r} {q} .", "you have to make {r} {q} .",
        "would you make {r} {q} please ?", "turn {r} into something {q} .", "i want {r} to be {q} , make it so .",
        "do what it takes to make {r} {q} .", "see if you can make {r} {q} .", "i ask you to make {r} {q} .",
        "{r} should be {q} , do something .", "your job is to make {r} {q} .",
    ),
    COMPARE: (
        "which one is {c} ?", "which is {c} ?", "which of the two is {c} ?", "do you know which one is {c} ?",
        "show me the {c} one .", "find the {c} one .", "what is {c} , this one or that one ?", "and which one is {c} ?",
        "tell me which is {c} .", "is the first or the second one {c} ?", "where is the {c} one ?", "give me the {c} one .",
        "now which one is {c} ?", "i want the {c} one .", "which one would you say is {c} ?", "point at the {c} one .",
        "of these two , which one is {c} ?", "can you find out which one is {c} ?", "one is {c} , which one is it ?",
        "compare them , which one is {c} ?",
    ),
}


def _frames(starts: Sequence[str], ends: Sequence[str]) -> Tuple[str, ...]:
    return tuple(f"{a} {b}" for a in starts for b in ends)


# The same thing is asked for in many ways, so most of these are put together from two halves
_BECOME = ("{r} become {q} ?", "{r} get {q} ?", "{r} turn {q} ?", "{r} be made {q} ?", "{r} grow {q} ?")
_CAUSE = ("make {r} {q}", "get {r} {q}", "turn {r} {q}")
LESSONS[HOW] += (
    *_frames(("how would", "how could", "how can", "how should"), _BECOME),
    *_frames(("how might i", "how would one", "how can we", "how should i", "how are you going to"), [f"{c} ?" for c in _CAUSE]),
    *_frames(("i need a way to", "find a way to", "give me a way to", "think of a way to", "say how to"), [f"{c} ." for c in _CAUSE]),
    *_frames(("is there any way to", "do you know a way to", "what is the best way to", "what must i do to", "what has to be done to"),
             [f"{c} ?" for c in _CAUSE]),
    *_frames(("what must happen for", "what has to happen for", "what would have to be done for", "what is needed for"),
             ("{r} to become {q} ?", "{r} to get {q} ?", "{r} to be {q} ?")),
    *_frames(("what would help", "what can"), [f"{c} ?" for c in _CAUSE]),
)
LESSONS[WHY] += (
    *_frames(("how come", "how is it that", "how come that", "why is it that", "what is the cause that", "what happened , that"),
             ("{r} is {q} ?", "{r} is so {q} ?", "{r} is {q} today ?", "{r} got {q} ?", "{r} has become {q} ?")),
    *_frames(("explain to me why", "please explain why", "say why", "i do not understand why", "let me know why", "remind me why"),
             ("{r} is {q} .", "{r} got {q} .", "{r} became {q} .")),
    *_frames(("what has made", "what just made", "who made", "what could have made", "what was it , that made"),
             ("{r} {q} ?", "{r} so {q} ?", "{r} become {q} ?", "{r} get {q} ?")),
    *_frames(("what caused", "what happened to", "what did i do to", "what was done to"),
             ("{r} , it is {q} ?", "{r} , that it is {q} ?", "{r} , why is it {q} ?")),
    "{r} is {q} , why ?", "{r} is {q} , how come ?", "{r} is {q} , what happened ?", "it is {q} , but why ?", "what happened ?",
)
LESSONS[MAKE] += (
    *_frames(("now please", "try and", "you must", "i would like you to", "could you please", "go and", "come on ,",
              "well then ,", "i want you to try to", "help me to", "it is your job to", "start to", "let us"),
             [f"{c} ." for c in _CAUSE]),
    *_frames(("see that", "take care that", "make sure that", "make it so that", "arrange that"),
             ("{r} is {q} .", "{r} gets {q} .", "{r} becomes {q} .", "{r} turns {q} .")),
    *_frames(("i want", "i would like", "i need", "she wants"), ("{r} to be made {q} .", "{r} to become {q} .", "{r} made {q} .", "{r} to get {q} .")),
    "{r} has to be made {q} .", "{r} must become {q} , go on .", "{r} is to be made {q} now .",
)
LESSONS[HOW] += (
    *_frames(("how do you go about", "how would i go about", "what about ways of"), ("making {r} {q} ?", "getting {r} {q} ?")),
    *_frames(("is it possible to", "would it be possible to"), [f"{c} , and in what way ?" for c in _CAUSE]),
    *_frames(("by which means could", "by what way does"), _BECOME),
)
LESSONS[MAKE] += (
    *_frames(("how about making", "what about making", "how about getting"), ("{r} {q} ?", "{r} {q} for me ?")),
    *_frames(("can you", "could you", "are you able to"), ("get {r} {q} for me ?", "turn {r} {q} ?", "go and make {r} {q} ?")),
    *_frames(("{r} is not {q} yet ,", "{r} is not {q} enough ,", "{r} is too little {q} ,"), ("make it {q} .", "get it {q} .", "go and make it {q} .")),
    *_frames(("i would be glad if you", "it would help if you", "how nice if you"), ("made {r} {q} .", "got {r} {q} .", "turned {r} {q} .")),
)

# Plain talk with the same words in it: somebody tells what became of a thing, or asks whether it is so
LESSONS[TALK] = (
    *(f"{who} {did} {{r}} {{q}} ." for who in ("i", "you", "my brother", "the rain", "someone", "the sun", "our teacher")
      for did in ("made", "has made", "just made", "had made", "got", "turned") if (who, did) != ("i", "made")),
    *_frames(("{r}",), [f"{v} {{q}} ." for v in ("got", "has become", "became", "turned", "has turned", "is getting", "has got", "gets", "turns", "had become")]),
    *_frames(("should", "must", "could", "would", "might"), ("{r} really be {q} ?", "{r} still be {q} ?", "{r} always be {q} ?")),
    *_frames(("does {r}",), ("have to be {q} ?", "need to be {q} ?", "get {q} ?", "turn {q} ?")),
    "will {r} be {q} ?", "did {r} get {q} ?", "did {r} become {q} ?", "has {r} become {q} ?", "can {r} be {q} ?",
)


def build(call: str, n: int, words: Dict[str, Sequence[str]], rng: np.random.Generator) -> List[List[str]]:
    """`words` holds the options for each slot: `n` things, `q` qualities, `e` events, `c` comparing words."""
    templates = LESSONS[call]
    out = []
    for i in range(n):
        slots = {k: str(v[int(rng.integers(len(v)))]) for k, v in words.items() if len(v)}
        slots["r"] = "it" if rng.random() < 0.35 else f"the {slots['n']}"
        out.append(templates[i % len(templates)].format(**slots).split())
    return out
