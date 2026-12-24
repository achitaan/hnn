"""
Ways of asking a brain with every skill to use one of them, which no lesson uses.

Written before the code that understands them. DEV may be used while tuning. FINAL is only for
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

FINAL: Wordings = {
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
