"""
Small word-count models to compare the spiking reader with: how often each word occurs, how
often it follows the word before, and how often it follows the two words before (backing off
to the shorter count where the longer one was never seen). No neurons and no learning rule;
they only count.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np


class Counts:
    def __init__(self, n_words: int, order: int, discount: float = 0.75):
        self.n_words, self.order, self.discount = n_words, order, discount
        self.tables: List[Dict[Tuple[int, ...], Counter]] = [defaultdict(Counter) for _ in range(order)]

    def read(self, stories: Sequence[Sequence[int]]) -> None:
        for story in stories:
            for i in range(1, len(story)):
                for k in range(self.order):
                    if i - k >= 0:
                        self.tables[k][tuple(story[i - k: i])][story[i]] += 1

    def chances(self, story: Sequence[int], i: int) -> np.ndarray:
        """How likely each word is as word i of the story (absolute discounting, interpolated)."""
        p = np.full(self.n_words, 1.0 / self.n_words)
        for k in range(self.order):
            if i - k < 0:
                break
            seen = self.tables[k].get(tuple(story[i - k: i]))
            if not seen:
                break
            total = sum(seen.values())
            kept = self.discount * len(seen) / total
            q = p * kept
            for w, c in seen.items():
                q[w] += (c - self.discount) / total
            p = q
        return p
