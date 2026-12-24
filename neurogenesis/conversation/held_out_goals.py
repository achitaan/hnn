"""
Ways of asking for something that no lesson uses, for testing whether the brain understands goals.

Written before the code that understands them. DEV may be used while tuning. FINAL is only for
reporting a finished change: never tune on it, and never copy from it into the lessons.

  {v}  bite, touch, listen to ...    {q}  one or more qualities ("cold and wet")
  {x}  a quality it must not have    {n}  an object's name    {t}  hot or cold
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    "qualities": (
        "it would be nice to {v} something {q} .", "could we find something {q} to {v} ?", "go and {v} a {q} thing .",
        "my wish is to {v} something {q} .",
    ),
    "unspoken": ("i would like something {q} .", "please get me something {q} .", "is there anything {q} for me ?"),
    "avoid": (
        "i would like to {v} something {q} that is not {x} .", "go and {v} something {q} , only not {x} .",
        "could you {v} something {q} but never {x} ?",
    ),
    "named": ("i would like to {v} the {n} .", "go and {v} the {n} please .", "it is time to {v} the {n} ."),
    "named_warmth": ("i would like to {v} the {n} , but {t} .", "go and {v} the {n} once it is {t} ."),
}

FINAL: Wordings = {
    "qualities": (
        "how lovely it would be to {v} something {q} .", "today i feel like i could {v} something {q} .",
        "would you mind if i asked you to {v} something {q} ?", "whatever you do , {v} something {q} .",
        "all i need is to {v} anything {q} .", "your task is to {v} an object that is {q} .",
        "search the house until you can {v} something {q} .", "somewhere there must be something {q} , so {v} it .",
    ),
    "unspoken": (
        "i am dying for something {q} .", "do we have anything {q} at home ?", "surprise me with something {q} .",
        "fetch whatever is {q} .", "hurry , i need a {q} thing .",
    ),
    "avoid": (
        "{v} something {q} , as long as it is not {x} .", "i fancy something {q} to {v} , though not {x} .",
        "see if you can {v} something {q} that is by no means {x} .", "{v} whatever is {q} and not at all {x} .",
        "anything {q} will do to {v} , except if it is {x} .",
    ),
    "named": (
        "would you kindly {v} the {n} ?", "i dream of a {n} that i can {v} .", "the {n} is what you should {v} .",
        "somebody ought to {v} that {n} .", "off you go , {v} your {n} .",
    ),
    "named_warmth": (
        "make sure the {n} is {t} , then {v} it .", "i only {v} the {n} if it is really {t} .",
        "a {t} {n} is what i long to {v} .", "do {v} the {n} , and have it {t} please .",
    ),
}
