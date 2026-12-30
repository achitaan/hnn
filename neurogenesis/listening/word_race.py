"""
Which row of words fits an utterance best, decided by which spike arrives first.

One neuron stands for every stretch of the utterance that could be a word. When it fires, its spike travels to
the neurons of all words that could come next, sooner to those that are familiar there: the delay of a
connection is the logarithm of how unlikely that word is after this one. A neuron fires for the first spike
that reaches it and then stays silent. So a wave runs through the utterance, and the neuron at its end is
woken along the most familiar row of words. Going back from there, from each neuron to the one that woke it,
gives the words. All of them were tried, one spike at a time, and no neuron had to compare anything.

This is the contest between overlapping words of Shortlist (Norris 1994), run as a race. Delays that shorten
with use are known from the growth of myelin; here they are set from what `WordMemory` has counted.
"""

from __future__ import annotations

from typing import List, NamedTuple, Sequence

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork


class Contest(NamedTuple):
    """One utterance of `size` sounds."""
    size: int
    before: np.ndarray    # for every pair of words that may follow each other: where the first starts, -1 for the pause before
    middle: np.ndarray    # where the second starts, or `size` for the pause after
    after: np.ndarray     # where the second ends, or `size` + 1
    unlikely: np.ndarray  # minus the logarithm of the chance of the second after the first


class WordRace:
    MS = 1.0             # delay for each unit of "unlikely"
    AT_ONCE = 200        # sounds of several utterances that are weighed at the same time, side by side

    def __init__(self, longest: int, backend: str = "cpp"):
        self.longest, self.backend = longest, backend
        self.places, self.spikes, self.runs = 0, 0, 0
        self.net = None

    def _build(self, places: int) -> None:
        """Neurons for words of every length at every place, one that starts each place and one that ends it."""
        net = EventDrivenSpikingNetwork(seed=0)
        k = self.longest
        self.places, words = places, places * k
        once = dict(tau_m=5.0, theta_base=0.9, theta_adapt_inc=0.0, heterogeneity=0.0, tau_ref=1e6)   # fires for the first spike only
        net.add_population("PAUSE", "HEARING", places, is_input=True, **once)
        net.add_population("WORD", "HEARING", words, **once)
        net.add_population("DONE", "HEARING", places, **once)
        indices = np.arange(words)
        start, long = np.divmod(indices, k)
        end = start + long + 1
        # Each possible word connects only to the k words starting at its end.
        # List those pairs directly so storage grows linearly with the utterance.
        before = indices[end < places]
        middle = end[before]
        following = (middle[:, None] * k + np.arange(k)).ravel()
        net.add_projection("PAUSE->WORD", "PAUSE", "WORD", pairs=(start, indices), w_init_range=(1.0, 1.0))
        net.add_projection("WORD->WORD", "WORD", "WORD", pairs=(np.repeat(before, k), following), w_init_range=(1.0, 1.0))
        net.add_projection("WORD->DONE", "WORD", "DONE", pairs=(before, middle), w_init_range=(1.0, 1.0))
        net.compile()
        self.net = net
        self._pause0, self._word0, self._done0 = (net.populations[p].start_idx for p in ("PAUSE", "WORD", "DONE"))
        # where each connection is, so that delays can be set quickly
        size = net.n_neurons
        key = net.syn_pre.astype(np.int64) * size + net.syn_post
        self._order = np.argsort(key)
        self._keys = key[self._order]

    def run(self, contests: Sequence[Contest]) -> List[List[int]]:
        """For each utterance, where its words end."""
        out: List[List[int]] = []
        side_by_side: List[Contest] = []
        for c in [*contests, None]:
            if c is None or (side_by_side and sum(x.size + 2 for x in side_by_side) + c.size + 2 > max(self.places, self.AT_ONCE)):
                out += self._race(side_by_side)
                side_by_side = []
            side_by_side.append(c)
        return out

    def _race(self, contests: Sequence[Contest]) -> List[List[int]]:
        if not contests:
            return []
        need = sum(c.size + 2 for c in contests)
        if need > self.places:
            self._build(max(need, self.AT_ONCE))
        net, k = self.net, self.longest
        offsets = np.cumsum([0] + [c.size + 2 for c in contests])
        pre, post = [], []
        for c, at in zip(contests, offsets):
            pre.append(np.where(c.before < 0, self._pause0 + at, self._word0 + (at + c.before) * k + (c.middle - c.before - 1)))
            post.append(np.where(c.after > c.size, self._done0 + at + c.size, self._word0 + (at + c.middle) * k + (c.after - c.middle - 1)))
        used = self._order[np.searchsorted(self._keys, np.concatenate(pre).astype(np.int64) * net.n_neurons + np.concatenate(post))]
        net.syn_weight[:] = 0.0      # words that cannot be there are not connected
        net.syn_weight[used] = 1.0
        unlikely = np.concatenate([c.unlikely for c in contests])
        # no connection is instant; time for each sound adds the same to every row of words
        sounds = np.concatenate([c.after - c.middle for c in contests])
        net.syn_delay[used] = self.MS * unlikely + 0.2 * sounds
        starts = np.arange(len(contests))
        sim = net.run(
            ext_times=1.0 + 0.013 * starts, ext_neurons=(self._pause0 + offsets[:-1]).astype(np.int32),
            ext_currents=np.full(len(contests), 1.0, dtype=np.float32), t_max=1e5, max_spikes=net.n_neurons + 10, backend=self.backend,
        )
        if not sim.is_strictly_sequential():
            raise AssertionError("simultaneous spikes while words compete")
        self.spikes += sim.total_spikes
        self.runs += len(contests)
        woken_by = np.full(net.n_neurons, -1)
        woken_by[sim.spike_neurons] = sim.spike_sources
        out = []
        for c, at in zip(contests, offsets):
            n, ends = woken_by[self._done0 + at + c.size], []
            if n < 0:
                raise AssertionError("no row of words reached the end")
            while n >= self._word0:
                start, long = divmod(int(n - self._word0), k)
                ends.append(start + long + 1 - int(at))
                n = woken_by[n]
            out.append(ends[::-1])
        return out
