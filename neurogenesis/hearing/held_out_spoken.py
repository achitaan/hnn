"""
What strangers say to the brain with every skill, in ways that no lesson uses.

Written before the ears that know the words of every skill, and before anything here was tuned. Everything in
this file is only for reporting a finished change: never tune on it, and never copy from it into the lessons.
For tuning there are the older sets (`conversation.held_out_wordings`, `mind.held_out_wordings`, `conversation.held_out_goals`).

The slots are those of the older sets. An ear does not learn the words that are only in here (`corpus.vocabulary`),
as nobody can know what strangers will say.
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

TALK: Wordings = {
    "scene": (
        "on the desk you will find a {a}", "today we play with a {a}", "in front of us lies a {a}", "i brought along a {a}",
        "let me show you a {a}",
    ),
    "describe": (
        "what would happen if i {v} {r} ?", "try to {v} {r} and report back .", "how would {r} {s} to a stranger ?", "go ahead , {v} {r} .",
        "say in a few words how {r} {s}s .", "have you ever wondered how {r} {s}s ?", "we could {v} {r} together .", "just quickly {v} {r} for me .",
    ),
    "safe": ("should i worry about {r} or is it safe ?", "did you hear whether {r} is safe ?", "would you say {r} is safe for a baby ?"),
    "confirm": (
        "honestly , is {r} {q} ?", "my neighbour asks if {r} is {q} .", "correct me if i am wrong , {r} is {q} ?", "is {r} usually {q} ?",
        "quick question , is {r} {q} ?", "does it seem to you that {r} is {q} ?", "i was told {r} is {q} , is it ?", "please check , is {r} {q} ?",
    ),
    "identify": (
        "point out the {q} one .", "i am looking for the {q} one , where is it ?", "what did you find that is {q} ?", "which of them would be {q} ?",
        "name the one that is {q} .", "there should be something {q} , what is it called ?", "hand over the {q} one .",
    ),
    "same": (
        "please do the same for {r} .", "okay , then what about {r} ?", "and is that also so for {r} ?", "tell me that about {r} as well .",
        "moving on to {r} .", "i see , and {r} ?",
    ),
    "add": (
        "hey , somebody left a {n} here .", "i just got hold of a {n} .", "we bought a {n} as well .", "a {n} came in the post today .",
        "a friend handed me a {n} .", "i put a {n} next to them .",
    ),
    "remove": (
        "i am taking the {n} away .", "a stranger ran off with the {n} .", "the {n} has left us .", "i put the {n} back in the drawer .",
        "we gave the {n} to the neighbours .", "the {n} rolled away and is gone .",
    ),
    "tell": (
        "careful , the {n} is {q} now .", "before you ask , the {n} is {q} .", "it turns out the {n} is {q} .", "look , the {n} became {q} .",
        "the {n} is {q} after all .", "i noticed that the {n} is {q} .",
    ),
    "define": (
        "if i say {w} then i am talking about {m} things .", "{w} is how my family says {m} .", "people here say {w} instead of {m} .", "if something is {w} then it is {m} .",
    ),
    "new_thing": ("you do not know a {w} yet , it is {q} and {q2} .", "imagine a {w} , it is {q} and {q2} .", "every {w} is {q} and {q2} ."),
}
REFERENCES: Wordings = {
    "quality": ("the {q} thing over there", "the one that got called {q}", "your {q} one"),
    "name": ("the {n} over here", "that nice {n}", "the {n} you showed me"),
    "place": ("the {p} thing over there", "the {p} one in the row"),
    "beside": ("the thing waiting next to the {n}", "the one put beside the {n}"),
    "it": ("it",),
    "other": ("the other thing here", "the other one of the two"),
}
CALLS: Wordings = {
    "happen": (
        "right now i {e} {r} .", "okay , i will {e} {r} .", "in the morning i {e} {r} .", "my mother and i {e} {r} .", "carefully i {e} {r} .",
        "just for you i {e} {r} .",
    ),
    "how": (
        "how can somebody make {r} {q} ?", "what is the easiest way to make {r} {q} ?", "could you explain how to make {r} {q} ?",
        "what should i try to make {r} {q} ?", "i would like to know how {r} can become {q} .", "what do you need to make {r} {q} ?",
    ),
    "why": (
        "why is {r} {q} all of a sudden ?", "do you remember why {r} is {q} ?", "why did {r} turn {q} ?", "what is the reason for {r} being {q} ?",
        "tell us why {r} is so {q} .", "i was wondering why {r} is {q} .",
    ),
    "make": (
        "please go and make {r} {q} .", "would you please make {r} {q} ?", "i really want you to make {r} {q} .", "it is time to make {r} {q} .",
        "somebody has to make {r} {q} , can you ?", "make {r} {q} as fast as you can .",
    ),
    "compare": (
        "which one feels {c} to you ?", "check both of them , which one is {c} ?", "guess which one is {c} .", "out of these two , which one is {c} ?",
        "i forgot which one is {c} .", "tell your friend which one is {c} .",
    ),
}
WISHES: Wordings = {
    "qualities": (
        "right now i would love to {v} something {q} .", "could you help me {v} something {q} ?", "i am in the mood to {v} something {q} .",
        "show me something {q} that i can {v} .", "how about we {v} something {q} ?", "for once i want to {v} something really {q} .",
    ),
    "unspoken": (
        "could you bring me something {q} ?", "i could use something {q} .", "please look around for something {q} .", "do you have something {q} for us ?",
        "all i want is something {q} .",
    ),
    "avoid": (
        "i want to {v} something {q} , but please nothing {x} .", "let us {v} something {q} which is not {x} .", "help me {v} something {q} , it should not be {x} .",
        "{v} something {q} and make sure it is not {x} .",
    ),
    "named": ("could you help me {v} the {n} ?", "it is my turn to {v} the {n} .", "please let us {v} the {n} .", "i have always wanted to {v} a {n} ."),
    "named_warmth": ("i want to {v} the {n} while it is {t} .", "please {v} the {n} , it must be {t} .", "could we {v} a {t} {n} ?"),
}
FINAL: Dict[str, Wordings] = {"talk": TALK, "references": REFERENCES, "calls": CALLS, "wishes": WISHES}
