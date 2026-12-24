"""
Fresh ways of saying what is not wanted, for testing whether the brain understands "not".

FINAL was written before anything was changed about how wishes are understood, and is only for reporting:
never tune on it, and never copy from it into the lessons. DEV may be used while tuning.
Placeholders as in `held_out_goals`; {r} is one more wanted quality that stands apart from {q}.

  avoid     something wanted and something unwanted
  apart     two wanted qualities with words between them: nothing is unwanted
  harmless  "not", "never" and the like, though nothing is unwanted
"""

from __future__ import annotations

from neurogenesis.conversation.held_out_goals import Wordings

DEV: Wordings = {
    "avoid": (
        "{v} something {q} , provided it is not {x} .", "i could {v} something {q} , though nothing {x} .",
        "i need to {v} something {q} which must on no account be {x} .", "{v} any {q} thing , not a {x} one .",
        "{v} something {q} without it being {x} .", "i do not care for {x} things , i will {v} a {q} one .",
        "{x} things are no good , {v} something {q} .", "anything but {x} , i want to {v} something {q} .",
        "choose something {q} to {v} , avoid what is {x} .", "a {q} one to {v} , hold the {x} ones back .",
        "it has to be {q} , it can hardly be {x} , now {v} it .", "{v} something {q} rather than something {x} .",
    ),
    "apart": (
        "{v} something {q} that is also {r} .", "i want to {v} a {q} thing , a {r} one .",
        "find something {q} , it should be {r} too , and {v} it .", "{v} what is both {q} and rather {r} .",
    ),
    "harmless": (
        "not a day goes by that i do not {v} something {q} .", "why not {v} something {q} ?",
        "i can not wait to {v} something {q} .", "never mind the rest , {v} something {q} .",
    ),
}

FINAL: Wordings = {
    "avoid": (
        "my doctor says i must {v} {q} things and leave out {x} ones .",
        "{v} something {q} ; the {x} ones are for somebody else .",
        "get hold of something {q} to {v} , but skip anything {x} .",
        "i am fed up with {x} things , so i will {v} something {q} instead .",
        "no {x} things today , i would sooner {v} a {q} one .",
        "{v} a {q} thing for once , not yet another {x} one .",
        "is there a {q} thing that i can {v} and that is not in the least {x} ?",
        "{v} something {q} , and if it turns out {x} , put it back .",
        "what i {v} has to be {q} , and {x} it must never be .",
        "i could not stand anything {x} now , but i would love to {v} something {q} .",
        "{v} whichever one is {q} , only please none of the {x} ones .",
        "something {q} to {v} , please , free of anything {x} .",
        "it does not matter what i {v} so long as it is {q} and isnt {x} .",
        "nobody here likes {x} things , we all want to {v} something {q} .",
        "{v} something {q} instead of something {x} .",
        "i will {v} anything {q} except the {x} ones .",
    ),
    "apart": (
        "{v} something {q} , and make it {r} while you are at it .", "is there a {q} one that is {r} as well for me to {v} ?",
        "{r} is how i like the {q} things that i {v} .", "it must be {q} , it must be {r} , and i must {v} it .",
        "i will {v} the thing if it is {q} , provided it is {r} .", "among the {q} things there is a {r} one to {v} .",
    ),
    "harmless": (
        "there is nothing i would rather {v} than something {q} .", "do not forget to {v} something {q} .",
        "if it is not too much trouble , {v} something {q} .", "you have never let me {v} something {q} , so now i will .",
        "no doubt you can {v} something {q} .", "i have not had the chance to {v} something {q} yet .",
    ),
}
