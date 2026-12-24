"""
Ways of asking a brain with every skill to use one of them, which no lesson uses.

Written before the code that understands them. DEV and SECOND may be used while tuning. FINAL is only for
reporting a finished change: never tune on it, and never copy from it into the lessons.
Wordings for talking about things and for wishes are in `conversation.held_out_wordings` and
`conversation.held_out_goals`.

  {r}  "the pillow" or "it"    {q}  a quality    {e}  heat, cool, soak or drop    {c}  hotter, heavier ...
"""

from __future__ import annotations

from typing import Dict, Tuple

Wordings = Dict[str, Tuple[str, ...]]

DEV: Wordings = {
    "happen": ("look how i {e} {r} .", "you and i {e} {r} .", "watch me {e} {r} ."),
    "how": ("how can i make {r} {q} ?", "what can i do to make {r} {q} ?"),
    "why": ("why is {r} {q} now ?", "so why did {r} become {q} ?"),
    "make": ("please make {r} {q} .", "try to make {r} {q} ."),
    "compare": ("which of them is {c} ?", "please tell me which one is {c} ."),
}

# Were FINAL for the first report (`results/joined_final.json`), and may be used while tuning since
SECOND: Wordings = {
    "happen": (
        "suppose we {e} {r} .", "let me {e} {r} for you .", "next i {e} {r} .", "in the kitchen i {e} {r} .",
        "somebody had to {e} {r} .",
    ),
    "how": (
        "how would you get {r} {q} ?", "tell me a way to make {r} {q} .", "is there a way to make {r} {q} ?",
        "what must happen so that {r} gets {q} ?", "how might {r} turn {q} ?",
    ),
    "why": (
        "how come {r} is {q} now ?", "what made {r} {q} ?", "do you know why {r} is {q} ?",
        "what happened that {r} is {q} ?", "explain why {r} got {q} .",
    ),
    "make": (
        "can you get {r} {q} ?", "i need you to make {r} {q} .", "see to it that {r} gets {q} .",
        "go on , make {r} {q} .", "i would love {r} to be made {q} .",
    ),
    "compare": (
        "of the two , which is {c} ?", "say which of these is {c} .", "can you tell which one is {c} ?",
        "i wonder which one is {c} .", "one of them must be {c} , but which ?",
    ),
}

FINAL: Wordings = {
    "happen": (
        "quickly i {e} {r} .", "here , i {e} {r} for a while .", "my friend asks me to {e} {r} .", "what a day , i {e} {r} .",
        "it is time to {e} {r} .",
    ),
    "how": (
        "in which way can {r} be made {q} ?", "what would make {r} {q} ?", "any idea how {r} could get {q} ?",
        "how to make {r} {q} ?", "teach me how to turn {r} {q} .",
    ),
    "why": (
        "what is it that made {r} so {q} ?", "for what reason did {r} turn {q} ?", "why on earth is {r} {q} ?",
        "who or what made {r} {q} ?", "{r} is {q} , how did that happen ?",
    ),
    "make": (
        "just make {r} {q} already .", "it would be nice if you made {r} {q} .", "be so kind and make {r} {q} .",
        "do something to make {r} {q} .", "your turn , get {r} {q} .",
    ),
    "compare": (
        "between these , which one is {c} ?", "one last question , which one is {c} ?", "do tell , which is the {c} one ?",
        "if you had to say , which one is {c} ?", "one of the two is {c} , which one ?",
    ),
}
