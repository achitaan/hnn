"""
What the brain is asked to say for `fuller_benchmark`: accounts of several parts, never those of its lessons.

  heard      one to three parts, joined in ways its lessons joined them
  kept out   one to three parts, joined in at least one way that no lesson used (`account.withheld`)
  longer     four to six parts; no lesson has more than three
  new words  one to three parts about things and deeds whose words no lesson used

Written before anything was tuned on it. Tune on `DEV_SEEDS` only.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from neurogenesis.speaking.account import DEEDS, NEW_NAMES, NEW_VERBS, PEOPLE, VERBS, Account, make_up_account, withheld
from neurogenesis.speaking.lessons import ACTS
from neurogenesis.world.sensory_world import CORE_CONCEPTS

NOUNS = frozenset({*CORE_CONCEPTS, *PEOPLE, *NEW_NAMES})
ALL_VERBS = tuple(sorted({*VERBS, *NEW_VERBS, *ACTS, "see", *DEEDS}))
KINDS = ("heard", "kept out", "longer", "new words")


def items(seed: int, n: int = 200) -> Dict[str, List[Account]]:
    rng = np.random.default_rng(seed + 295_000)
    out: Dict[str, List[Account]] = {k: [] for k in KINDS}
    while min(len(out["heard"]), len(out["kept out"])) < n:
        a = make_up_account(rng, int(rng.integers(1, 4)))
        out["kept out" if withheld(a, seed) else "heard"].append(a)
    out["longer"] = [make_up_account(rng, int(rng.integers(4, 7))) for _ in range(n)]
    while len(out["new words"]) < n:
        a = make_up_account(rng, int(rng.integers(1, 4)), NEW_NAMES, NEW_VERBS)
        if not withheld(a, seed):
            out["new words"].append(a)
    return {k: v[:n] for k, v in out.items()}


# -- Asking for all of it, in wordings that no lesson (`recount.ASKING`) uses -------------------
ASKING_DEV: Dict[str, List[str]] = {
    "all": [
        "tell me every single thing you know .", "what do you notice around here ?", "go on , tell me all of it .", "what is there to see ?",
        "i would love to hear everything about {n} .", "is there anything else you can say about {n} ?", "give me a full description .",
        "now describe all that you see .", "tell me the whole story .", "tell me everything there is to know about {n} .",
    ],
    "happened": [
        "so tell me , what happened ?", "what happened just now ?", "tell me what has happened to {n} .", "what have you done with {n} ?",
        "what did we do today ?", "explain what happened .",
    ],
    "told": [
        "what did i tell you just now ?", "which things did i tell you ?", "tell me what you were told .", "what have i said about {n} ?",
        "do you still remember what i told you ?", "what did i say to you ?",
    ],
}
ASKING_SECOND: Dict[str, List[str]] = {
    "all": [
        "tell me absolutely everything .", "what can you see around you ?", "say everything that comes to mind .", "what all do you see ?",
        "let me know everything about {n} .", "i want to hear all about {n} .", "describe it all to me .", "talk me through everything you see .",
        "what more can you tell me about {n} ?", "tell me as much as you can about {n} .", "what is in front of you ?", "please describe everything around you .",
    ],
    "happened": [
        "what went on here ?", "what happened today , tell me .", "tell me everything that happened .", "what did you do just now ?",
        "can you say what happened to {n} ?", "what have i done to {n} ?", "what all has happened ?", "remind me what happened .",
    ],
    "told": [
        "what was it i told you ?", "tell me all that i told you .", "what do you remember of what i said ?", "what did i tell you before ?",
        "say back what i told you .", "what have i told you about {n} ?", "what did i say earlier ?", "which things have you been told ?",
    ],
}
# Written when the pieces of round 3 were joined, before they were scored together; `ASKING_SECOND` was final before
ASKING_FINAL: Dict[str, List[str]] = {
    "all": [
        "give me a rundown of everything .", "what have we got here ?", "what does it look like where you are ?", "fill me in on everything .",
        "tell me whatever you know about {n} .", "what is the story with {n} ?", "take a look around , what is there ?", "i am curious , tell me everything .",
        "could you describe {n} in full ?", "what do you make of all this ?", "tell me what you know so far .", "go ahead and describe everything here .",
    ],
    "happened": [
        "what has been going on ?", "did anything happen ?", "walk me through what happened .", "what became of {n} ?",
        "what were we doing ?", "what did i just do ?", "how did {n} get this way ?", "tell me what went on .",
    ],
    "told": [
        "what have you heard from me ?", "repeat everything i told you .", "what do you know from me ?", "what did i say about {n} again ?",
        "which things did i mention ?", "what information did i give you ?", "tell me what i let you know .", "what did you learn from me ?",
    ],
}
