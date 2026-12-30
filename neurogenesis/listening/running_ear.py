"""
An ear for running speech: from a recording to an unbroken run of sounds, each with how likely it is to be what.

  recording -> loudness per pitch every 10 ms -> many remembered moments, each belonging to a sound -> runs of sounds

`RunningEar.learn` is told which sound is spoken when, so it is a taught ear: a baby has no such teacher.
`learn_untold` is told nothing. It sorts moments into groups that are alike, takes those for the sounds,
and then listens again and again, each time with the sounds as it last heard them.

None of this is done by spiking neurons, and nothing uses gradients: it is averages, counts and nearest
remembered moments. Which sound may follow which is counted, and a whole utterance is weighed together
(forwards and backwards), so that a sound is not decided from one moment alone.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import dct

RATE = 16000
STEP = 0.01                 # seconds between moments
CENTRE = 0.0125             # where the first moment's window has its middle
AROUND = (-10, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 10)   # moments heard together
SHAPES = 16                 # numbers that describe one moment
SILENCE = "silence"
PAUSE = 10                  # moments of silence that end an utterance


class Stretch(NamedTuple):
    """Speech between two pauses."""
    sounds: List[Dict[str, float]]   # for each sound heard, what it may be
    guess: List[str]                 # the single best guess for each
    edges: List[float]               # seconds: start of the first sound, borders between sounds, end of the last


def _bands(n: int = 24) -> np.ndarray:
    high = lambda f: 2595 * np.log10(1 + f / 700)
    edge = 700 * (10 ** (np.linspace(high(80), high(7600), n + 2) / 2595) - 1)
    f = np.linspace(0, RATE / 2, 257)
    return np.array([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(edge, edge[1:], edge[2:])])


_BANDS = _bands()


def shapes(wave: np.ndarray) -> np.ndarray:
    """The shape of the sound at every moment: (moments, SHAPES)."""
    if len(wave) < 400:
        raise ValueError("at least 25 ms of 16 kHz audio is needed for one frame")
    x = np.append(wave[0], wave[1:] - 0.97 * wave[:-1])
    at = np.arange(400)[None] + int(STEP * RATE) * np.arange((len(x) - 400) // int(STEP * RATE) + 1)[:, None]
    power = np.abs(np.fft.rfft(x[at] * np.hamming(400), 512)) ** 2
    return dct(np.log(power @ _BANDS.T + 1e-8), norm="ortho", axis=1)[:, :SHAPES].astype(np.float32)


def used_to(voice: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Everything one person said, relative to how that person usually sounds, with what is heard around each moment."""
    every = np.concatenate(voice)
    mean, sd = every.mean(axis=0), every.std(axis=0)
    sd[sd == 0] = 1.0   # a constant feature carries no variation, e.g. during silence
    out = []
    for x in voice:
        at = np.clip(np.arange(len(x))[:, None] + np.array(AROUND), 0, len(x) - 1)
        out.append(((x - mean) / sd)[at].reshape(len(x), -1))
    return out


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return np.concatenate([((centres ** 2).sum(axis=1) - 2 * p @ centres.T).argmin(axis=1) for p in np.array_split(x, len(x) // 20000 + 1)])


def _typical(x: np.ndarray, k: int, rng: np.random.Generator, rounds: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """k typical moments, and the share of moments nearest to each."""
    centres = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(rounds):
        near = _nearest(x, centres)
        for c in range(k):
            if (near == c).any():
                centres[c] = x[near == c].mean(axis=0)
    return centres, np.bincount(near, minlength=k) / len(x)


def _thirds(sound: np.ndarray) -> np.ndarray:
    """Beginning, middle and end of each sound count as different."""
    starts = np.flatnonzero(np.r_[True, sound[1:] != sound[:-1]])
    long = np.diff(np.r_[starts, len(sound)])
    return sound * 3 + np.minimum((np.arange(len(sound)) - np.repeat(starts, long)) * 3 // np.repeat(long, long), 2)


class RunningEar:
    TRUST = 0.6      # in a single moment, since neighbouring ones say nearly the same

    def __init__(self, seed: int = 0, moments: int = 300, directions: int = 80, change: float = 0.0):
        """`moments` remembered per third of a sound, compared along `directions`; `change` makes going to the next sound easier."""
        self.rng = np.random.default_rng(seed)
        self.moments, self.directions, self.change = moments, directions, change
        self.sounds: List[str] = []

    def learn(self, heard: Sequence[np.ndarray], sounds: Sequence[Sequence[str]]) -> None:
        """Learn from recordings (`used_to`) with the sound spoken at each moment."""
        names = sorted({s for u in sounds for s in np.unique(u)} - {SILENCE}) + [SILENCE]
        index = {s: i for i, s in enumerate(names)}
        self._learn(heard, [np.array([index[s] for s in u]) for u in sounds], names)

    def _learn(self, heard: Sequence[np.ndarray], sounds: Sequence[np.ndarray], names: List[str]) -> None:
        self.sounds, n = names, 3 * len(names)
        parts = [_thirds(u) for u in sounds]
        x, part = np.concatenate(heard), np.concatenate(parts)
        size = np.bincount(part, minlength=n)
        middle = x.mean(axis=0)
        mean = np.stack([x[part == c].mean(axis=0) if size[c] else middle for c in range(n)])
        # directions along which sounds differ most, compared with how much each varies in itself
        within = np.zeros((x.shape[1], x.shape[1]))
        for c in range(n):
            if size[c]:
                away = x[part == c] - mean[c]
                within += away.T @ away
        narrow = np.linalg.inv(np.linalg.cholesky(within / len(x) + 0.01 * np.eye(len(within))))
        _, _, best = np.linalg.svd((mean - middle) @ narrow.T * np.sqrt(size[:, None] / len(x)), full_matrices=False)
        self.view = (best[: self.directions] @ narrow).T.astype(np.float32)
        seen = x @ self.view
        self.remembered, self.share, self.belongs = [], [], []
        for c in range(n):
            mine = np.flatnonzero(part == c)
            if len(mine) >= 3 * self.moments:
                k = self.moments
            elif len(mine) >= 48:
                k = 16
            else:
                continue
            centres, share = _typical(seen[self.rng.choice(mine, min(len(mine), 12000), replace=False)], k, self.rng)
            self.remembered.append(centres); self.share.append(np.log(share + 1e-6)); self.belongs.append(c)
        follows = np.full((n, n), 1e-3)
        for u in parts:
            np.add.at(follows, (u[:-1], u[1:]), 1)
        self.follows = np.log(follows / follows.sum(axis=1, keepdims=True))
        other = np.arange(n)[:, None] // 3 != np.arange(n)[None] // 3
        self.follows[other] += self.change

    def learn_untold(self, heard: Sequence[np.ndarray], groups: int = 50, rounds: int = 3) -> None:
        """Learn from recordings alone. The quietest sixth of the moments is taken for silence."""
        x = np.concatenate(heard)
        now = AROUND.index(0) * SHAPES
        loud = x[:, now]
        quiet = loud < np.quantile(loud, 0.17)
        near = x[:, now - 2 * SHAPES: now + 3 * SHAPES]
        some = self.rng.choice(np.flatnonzero(~quiet), min(30000, int((~quiet).sum())), replace=False)
        group = _nearest(near, _typical(near[some], groups, self.rng, 15)[0])
        group[quiet] = groups
        # Drop the concatenated recordings and their views before _learn
        # joins the same frames again. A full training split is nearly 1 GB.
        del x, near, loud
        names = [f"group {g}" for g in range(groups)] + [SILENCE]
        ends = np.cumsum([len(u) for u in heard])[:-1]
        sounds = np.split(group, ends)
        for r in range(rounds):
            self._learn(heard, sounds, names)
            if r < rounds - 1:
                sounds = [self._weigh(u, best_only=True)[0] // 3 for u in heard]

    def fits(self, heard: np.ndarray) -> np.ndarray:
        """How well each third of each sound fits every moment (logarithm, up to a constant for each moment)."""
        seen = heard @ self.view
        fit = np.full((len(seen), len(self.follows)), -1e3)
        for centres, share, c in zip(self.remembered, self.share, self.belongs):
            d = share + seen @ centres.T - 0.5 * (centres ** 2).sum(axis=1)
            top = d.max(axis=1)
            fit[:, c] = top + np.log(np.exp(d - top[:, None]).sum(axis=1))
        return fit

    def _weigh(self, heard: np.ndarray, best_only: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The best path through the thirds of sounds, and how likely each sound is at every moment."""
        n = len(self.follows)
        fit = self.TRUST * self.fits(heard)
        came = np.zeros((len(fit), n), dtype=np.int16)
        v, every, turned = fit[0], np.arange(n), self.follows.T.copy()
        for t in range(1, len(fit)):
            ways = turned + v
            came[t] = ways.argmax(axis=1)
            v = ways[every, came[t]] + fit[t]
        path = np.zeros(len(fit), dtype=int)
        path[-1] = v.argmax()
        for t in range(len(fit) - 1, 0, -1):
            path[t - 1] = came[t, path[t]]
        if best_only:
            return path, None
        p, fits = np.exp(self.follows), np.exp(fit - fit.max(axis=1, keepdims=True))
        before, after = np.zeros_like(fits), np.ones_like(fits)
        before[0] = fits[0] / fits[0].sum()
        for t in range(1, len(fit)):
            before[t] = (before[t - 1] @ p) * fits[t]
            before[t] /= before[t].sum()
        for t in range(len(fit) - 2, -1, -1):
            after[t] = p @ (fits[t + 1] * after[t + 1])
            after[t] /= after[t].sum()
        both = before * after
        return path, (both / both.sum(axis=1, keepdims=True)).reshape(len(fit), -1, 3).sum(axis=2)

    def hear(self, heard: np.ndarray, possible: int = 6) -> List[Stretch]:
        """What was said in a recording (`used_to`), cut at pauses, with the few likeliest sounds at each place."""
        if possible < 1:
            raise ValueError("at least one candidate sound is required")
        path, likely = self._weigh(heard)
        sound, silence = path // 3, len(self.sounds) - 1
        new = np.flatnonzero(np.r_[True, (sound[1:] != sound[:-1]) | (path[1:] < path[:-1])])
        runs = [(a, b, int(sound[a])) for a, b in zip(new, np.r_[new[1:], len(path)])] + [(len(path), len(path) + PAUSE, silence)]
        out, now = [], []
        for a, b, s in runs:
            if s != silence:
                now.append((a, b, s))
            elif b - a >= PAUSE:
                if now:
                    out.append(self._stretch(now, likely, possible))
                now = []
        return out

    def _stretch(self, runs: List[Tuple[int, int, int]], likely: np.ndarray, possible: int) -> Stretch:
        sounds = []
        for a, b, _ in runs:
            p = likely[a:b, :-1].mean(axis=0) + 1e-9
            p /= p.sum()
            best = np.argsort(-p)[:possible]
            # A nearly uniform distribution over 50+ sounds can fall entirely below the cutoff.
            sounds.append({self.sounds[k]: float(p[k]) for k in best if p[k] > 0.02 or k == best[0]})
        at = lambda m: CENTRE + (m - 0.5) * STEP
        edges = [at(runs[0][0])] + [at((x[1] + y[0]) / 2) for x, y in zip(runs, runs[1:])] + [at(runs[-1][1])]
        return Stretch(sounds, [self.sounds[s] for *_, s in runs], edges)
