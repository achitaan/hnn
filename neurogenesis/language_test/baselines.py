"""
Text-only baselines: a trigram model and a small transformer trained by backpropagation.

Both read child-directed speech (AO-CHILDES, fetched on first use) and the world textbook of
`lessons.world_text`: the trigram model all 5 million words of speech, the transformer the first
600,000, since it is slow to train. They judge a sentence by how probable they find it, pick the
answer they find most probable after the question, and speak by going on from the prompt one
most-probable word at a time. They are yardsticks, not part of the brain: the transformer breaks
the repository's rule against backpropagation on purpose.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from neurogenesis.language_test import world as w
from neurogenesis.language_test.items import Choice
from neurogenesis.language_test.lessons import answer_text, world_text
from neurogenesis.language_test.models import Model, words_of

AOCHILDES = "https://raw.githubusercontent.com/phueb/BabyBERTa/050688b914afd998d44e5101dbecf9e2d0ff7acc/data/corpora/aochildes.txt"
UNK, START = 0, 1


def cache_folder() -> Path:
    folder = Path(os.environ.get("NEUROGENESIS_CACHE", Path.home() / ".cache" / "neurogenesis"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def child_directed_speech(max_words: Optional[int] = None) -> List[str]:
    """Utterances said to children, youngest first. Kept in ~/.cache/neurogenesis (or $NEUROGENESIS_CACHE)."""
    path = cache_folder() / "aochildes.txt"
    if not path.exists():
        with urllib.request.urlopen(AOCHILDES, timeout=120) as response:
            data = response.read()
        path.write_bytes(data)
    lines, n = [], 0
    with path.open() as f:
        for line in f:
            lines.append(line.strip())
            n += line.count(" ") + 1
            if max_words is not None and n >= max_words:
                break
    return lines


def reading_matter(seed: int = 0, speech_words: Optional[int] = None, world_lines: int = 30_000) -> List[str]:
    return [*child_directed_speech(speech_words), *world_text(world_lines, seed)]


class LanguageModel(Model):
    """Shared by both baselines; a subclass says how probable words are after other words."""

    max_reply = 14

    def _set_vocabulary(self, lines: Sequence[Sequence[str]], size: Optional[int], min_count: int) -> None:
        counts: Dict[str, int] = {}
        for line in lines:
            for x in line:
                counts[x] = counts.get(x, 0) + 1
        kept = [x for x, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= min_count][:size]
        self.words = ["<unk>", "<s>", *kept]
        self.ids = {x: i for i, x in enumerate(self.words)}

    def encode(self, text: str) -> List[int]:
        return [self.ids.get(x, UNK) for x in words_of(text)]

    def log_probability(self, ids: Sequence[int], start: int = 0) -> float:
        """Of the words from `start` on, given all that comes before each."""
        raise NotImplementedError

    def next_word(self, ids: Sequence[int]) -> int:
        raise NotImplementedError

    def judge(self, sentences: Sequence[str]) -> List[float]:
        return [self.log_probability(self.encode(s)) for s in sentences]

    def choose(self, item: Choice) -> int:
        asked = self.encode(" ".join((w.scene_sentence(item.scene), *item.context, item.question)))
        return int(np.argmax([self.log_probability(asked + self.encode(answer_text(o)), len(asked)) for o in item.options]))

    def reply(self, scene: Sequence[str], context: Sequence[str], text: str) -> str:
        ids = self.encode(" ".join((w.scene_sentence(scene), *context, text)))
        said: List[int] = []
        while len(said) < self.max_reply and (not said or self.words[said[-1]] != "."):
            said.append(self.next_word(ids + said))
        return " ".join(self.words[i] for i in said)


class NGram(LanguageModel):
    """Trigrams with absolute discounting, backing off to pairs and single words."""
    name = "trigram"
    DISCOUNT = 0.75

    def __init__(self, lines: Sequence[str], min_count: int = 2):
        split = [words_of(x) for x in lines]
        self._set_vocabulary(split, None, min_count)
        v = self.v = len(self.words)
        stream = np.array([i for line in split for i in (START, START, *(self.ids.get(x, UNK) for x in line))], dtype=np.int64)
        self.n1 = np.bincount(stream, minlength=v).astype(np.float64)
        self.total = float(len(stream))
        self.k2, self.n2 = np.unique(stream[:-1] * v + stream[1:], return_counts=True)
        self.k3, self.n3 = np.unique((stream[:-2] * v + stream[1:-1]) * v + stream[2:], return_counts=True)
        # For each context: how often it was followed by anything, and by how many different words
        self.c2, first = np.unique(self.k3 // v, return_index=True)
        self.c2_n, self.c2_kinds = np.add.reduceat(self.n3, first).astype(np.float64), np.diff(np.append(first, len(self.k3)))
        self.c1, first = np.unique(self.k2 // v, return_index=True)
        self.c1_n, self.c1_kinds = np.add.reduceat(self.n2, first).astype(np.float64), np.diff(np.append(first, len(self.k2)))

    @staticmethod
    def _find(keys: np.ndarray, values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
        return np.where(keys[at] == wanted, values[at], 0)

    def _probabilities(self, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        v, d = self.v, self.DISCOUNT
        p = (self.n1[c] + 1.0) / (self.total + v)
        n, kinds = self._find(self.c1, self.c1_n, b), self._find(self.c1, self.c1_kinds, b)
        seen = n > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(seen, (np.maximum(self._find(self.k2, self.n2, b * v + c) - d, 0) + d * kinds * p) / n, p)
            n, kinds = self._find(self.c2, self.c2_n, a * v + b), self._find(self.c2, self.c2_kinds, a * v + b)
            seen = n > 0
            p = np.where(seen, (np.maximum(self._find(self.k3, self.n3, (a * v + b) * v + c) - d, 0) + d * kinds * p) / n, p)
        return p

    def log_probability(self, ids: Sequence[int], start: int = 0) -> float:
        x = np.array([START, START, *ids], dtype=np.int64)
        return float(np.log(self._probabilities(x[:-2], x[1:-1], x[2:])[start:]).sum())

    def next_word(self, ids: Sequence[int]) -> int:
        a, b = ([START, START, *ids])[-2:]
        every = np.arange(2, self.v, dtype=np.int64)      # never <unk> or <s>
        return int(every[np.argmax(self._probabilities(np.full_like(every, a), np.full_like(every, b), every))])


class SmallTransformer(LanguageModel):
    """The repository's two-layer `CausalMiniGPT`, trained to predict the next word."""
    name = "transformer"

    def __init__(self, lines: Sequence[str], seed: int = 0, vocabulary: int = 4000, width: int = 96, length: int = 64,
                 epochs: int = 4, batch: int = 64, lr: float = 3e-3, answer_weight: float = 1.0, verbose: bool = False):
        """`answer_weight`: how much more the last sentence of a line of several counts, which in the textbook is the answer."""
        from neurogenesis.transformer.gpt_baseline import CausalMiniGPT

        split = [words_of(x) for x in lines]
        self._set_vocabulary(split, vocabulary, 1)
        self.length = length
        self.net = CausalMiniGPT(vocab_size=len(self.words), d_model=width, n_heads=4, n_layers=2, d_ff=2 * width, max_len=length, seed=seed)
        rng = np.random.default_rng(seed)
        # Lines are packed into rows of `length` words; a scene and its question are never torn apart
        rows: List[List[int]] = [[]]
        weights: List[List[float]] = [[]]
        for line in split:
            ids = [START, *(self.ids.get(x, UNK) for x in line)][:length + 1]
            stops = [i for i, x in enumerate(line[:length - 1]) if x in ".?!"]
            weight = [1.0] * len(ids)
            if len(stops) > 1:
                weight[stops[-2] + 2:] = [answer_weight] * (len(ids) - stops[-2] - 2)
            if len(rows[-1]) + len(ids) > length + 1:
                rows.append([])
                weights.append([])
            rows[-1] += ids
            weights[-1] += weight
        data = np.zeros((len(rows), length + 1), dtype=np.int32)
        mask = np.zeros((len(rows), length), dtype=np.float32)
        for i, (row, weight) in enumerate(zip(rows, weights)):
            data[i, :len(row)] = row
            mask[i, :len(row) - 1] = weight[1:]      # the weight of a word is that of predicting it
        steps = epochs * (len(rows) // batch)
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(rows))
            for at in range(0, len(order) - batch + 1, batch):
                rows_now = order[at:at + batch]
                x, y = data[rows_now, :-1], data[rows_now, 1:]
                logits, cache = self.net.forward(x, return_cache=True)
                rate = lr * min(1.0, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * step / steps)))
                loss = self.net._backward_and_step(logits, y, mask[rows_now], cache, lr=float(rate))
                step += 1
                if verbose and step % 100 == 0:
                    print(f"step {step}/{steps} loss {loss:.3f}", flush=True)

    def _log_distribution(self, ids: Sequence[int]) -> np.ndarray:
        """For each position of START + ids, the log probabilities of the word after it."""
        x = np.array([[START, *ids][-self.length:]], dtype=np.int32)
        logits = self.net.forward(x)[0][0].astype(np.float64)
        logits -= logits.max(axis=-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))

    def log_probability(self, ids: Sequence[int], start: int = 0) -> float:
        dropped = max(0, len(ids) - (self.length - 1))      # only the end of a very long text fits
        ids, start = list(ids)[dropped:], max(0, start - dropped)
        logp = self._log_distribution(ids[:-1])
        return float(sum(logp[i, ids[i]] for i in range(start, len(ids))))

    def next_word(self, ids: Sequence[int]) -> int:
        logp = self._log_distribution(ids)[-1]
        logp[[UNK, START]] = -np.inf
        return int(np.argmax(logp))
