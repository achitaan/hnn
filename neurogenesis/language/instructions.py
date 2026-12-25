"""
What real people say when they tell somebody what to do in a household, and what then became of the thing.

`heard("train")` is for learning, `heard("valid_seen")` for tuning, and `heard("valid_unseen")` (other people's
sentences about films from kitchens that are in neither of the others) only for reporting. `heard("set_aside")` is
for reporting too: sentences from the same films as "train" that the brain has never heard, for when the others are used up.
See `build_instructions` for where they come from.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import List, Tuple

FILE = Path(__file__).with_name("instructions.tsv.gz")
NOTHING, TAKE = "nothing", "take"


def heard(split: str) -> List[Tuple[str, str]]:
    """
    (what became of the thing, the sentence with the thing as {a}). `TAKE`, somebody only took it in their hand, is
    told apart in "train" alone.
    """
    rows = (line.split("\t") for line in gzip.decompress(FILE.read_bytes()).decode().splitlines())
    return [(what, text) for part, what, text in rows if part == split]
