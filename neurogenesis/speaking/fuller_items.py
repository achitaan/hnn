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
