"""
The same finding as in `families` ("went" belongs to "go"), made by spiking neurons.

Every word has a cell. While the word is heard, the cells for its neighbours fire just before it, so
their synapses onto it strengthen, and those of absent neighbours weaken a little (STDP). In the end a
synapse says how usual a neighbour is, less than proportionally. Later the sentences around a form that
nobody explained are heard again without the form itself. The cells for the words it could belong to add
up what reaches them, are pushed towards their threshold together, and the first to fire silences the
others. Cells for very common neighbours tire, so they do not drown the rest.

A match is believed if it holds in both directions: sentences with "went" make "go" fire, and sentences
with "go" make "went" fire. Which words are used like "walked" is found in the same way, by a cell for each kind of
word that learned from regular ones. Computed rather than spiking: which words are candidates at all
(the same conditions as in `families`), and checking that both directions agree.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.word_forms.families import AROUND, NEIGHBOURS, OFTEN, Company, Match, with_ending

KIND_GAINS = (0.5, 1.5, 1.0, 0.3)      # how much each place around the word counts, for its kind ...
SAME_GAINS = (0.0, 0.15, 1.0, 0.5)     # ... and for which word it is, as in `families`
Hearings = np.ndarray                  # one row per sentence: which neighbour stood in each place


def hearings(sentences: Iterable[Sequence[str]], company: Company, most: int = 400, seed: int = 0) -> Dict[str, Hearings]:
    """
    For each word heard often enough, the neighbours in `most` of the sentences it was in, drawn at random. Those
    of a rarer word are heard several times.
    """
    near = {w: i for i, (w, _) in enumerate(company.heard.most_common(NEIGHBOURS))}
    rng = np.random.default_rng(seed)
    kept: Dict[str, List[Tuple[int, ...]]] = defaultdict(list)
    seen: Dict[str, int] = defaultdict(int)
    for s in sentences:
        ids = [near.get(w, NEIGHBOURS) for w in s]
        for i, w in enumerate(s):
            if company.heard[w] < OFTEN or w not in company.index:
                continue
            seen[w] += 1
            at = len(kept[w]) if len(kept[w]) < most else int(rng.integers(seen[w]))
            if at < most:
                around = tuple(ids[i + k] if 0 <= i + k < len(s) else NEIGHBOURS + 1 for k in AROUND)
                kept[w][at:at + 1] = [around]
    return {w: np.resize(np.array(rows), (most, len(AROUND))) for w, rows in kept.items()}


class CompanyCells:
    LR = 0.1
    FADE = 0.01          # how much an absent neighbour weakens, against how much a present one strengthens
    TIRED = 40           # for how many sentences a neighbour's cell rests after firing, when hearing them again
    GAP_MS = 40.0        # between sentences while learning
    AGAIN_MS = 10.0      # and while hearing them again
    THETA = 1000.0
    SPREAD = 10.0        # how much what a cell receives is scaled to differ from word to word
    MOST = 150.0         # further than this above the usual nothing gets
    PUSH = 0.5
    PUSH_MS = 0.1

    def __init__(self, names: Sequence[str], gains: Sequence[float], seed: int = 0, use_cpp: bool = True):
        self.names = list(names)
        self.index = {w: i for i, w in enumerate(self.names)}
        self.backend = "cpp" if use_cpp else "python"
        self.rng = np.random.default_rng(seed)
        self.places = [i for i, g in enumerate(gains) if g > 0]
        net = self.net = EventDrivenSpikingNetwork(seed=seed)
        self.size = NEIGHBOURS + 2
        for i in self.places:
            net.add_population(f"NEAR{i}", "WORDS", self.size, is_input=True, tau_m=5.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.0, tau_trace_pre=6.0, heterogeneity=0.0)
        net.add_population("LETTER", "WORDS", 26, is_input=True, tau_m=5.0, tau_ref=2.0, theta_base=1.0, theta_adapt_inc=0.0, tau_trace_pre=6.0, heterogeneity=0.0)
        net.add_population("WORD", "WORDS", len(self.names), tau_m=1e8, tau_ref=3.0, v_reset=0.0, theta_base=self.THETA, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("WORD_INH", "WORDS", 1, is_inhibitory=True, tau_m=5.0, tau_ref=1.0, theta_base=0.7, theta_adapt_inc=0.0, heterogeneity=0.0)
        for i in self.places:
            net.add_projection(f"NEAR{i}->WORD", f"NEAR{i}", "WORD", w_init_range=(0.0, 0.0), w_max=1.0, delay_range=(1.0, 1.25))
        net.add_projection("LETTER->WORD", "LETTER", "WORD", w_init_range=(0.0, 0.0), w_max=1.0, delay_range=(1.0, 1.25))
        net.add_projection("WORD->INH", "WORD", "WORD_INH", w_init_range=(0.9, 0.9), delay_range=(0.02, 0.03))
        net.add_projection("INH->WORD", "WORD_INH", "WORD", w_init_range=(-2 * self.THETA, -2 * self.THETA), w_min=-2 * self.THETA, w_max=0.0, delay_range=(0.02, 0.03))
        net.compile()
        self._from_neighbours = {f"NEAR{i}->WORD": g for i, g in enumerate(gains) if g > 0}

    def _cells(self, heard: Hearings) -> np.ndarray:
        """The neighbours' cells, one row per sentence."""
        return np.stack([self.net.populations[f"NEAR{i}"].start_idx + heard[:, i] for i in self.places], axis=1)

    def _run(self, events: List[Tuple[np.ndarray, np.ndarray, float]], t_max: float, **kw):
        t = np.concatenate([e[0].ravel() for e in events])
        order = np.argsort(t, kind="stable")
        sim = self.net.run(
            ext_times=t[order].astype(np.float64), ext_neurons=np.concatenate([e[1].ravel() for e in events])[order].astype(np.int32),
            ext_currents=np.concatenate([np.full(e[0].size, e[2]) for e in events])[order].astype(np.float32),
            t_max=t_max, max_spikes=sum(e[0].size for e in events) + 1000, backend=self.backend, **kw,
        )
        if sim.simultaneous_count:
            raise AssertionError("simultaneous spikes while matching words")
        return sim

    def learn(self, heard: Mapping[str, Hearings], letters: bool = False) -> None:
        """Hear sentences in which each word (or kind of word) occurs, in random order."""
        who = np.concatenate([np.full(len(rows), self.index[w]) for w, rows in heard.items()])
        cells = self._cells(np.concatenate(list(heard.values())))
        order = self.rng.permutation(len(who))
        who, cells = who[order], cells[order]
        word0, letter0 = self.net.populations["WORD"].start_idx, self.net.populations["LETTER"].start_idx
        lr = {name: self.LR for name in [*self._from_neighbours, "LETTER->WORD"]}
        first = np.array([ord(w[0]) - ord("a") for w in self.names])
        for start in range(0, len(who), 5000):
            part = slice(start, start + 5000)
            t = np.arange(len(who[part])) * self.GAP_MS
            events = [
                (t[:, None] + 1.0 + 0.003 * np.arange(cells.shape[1]), cells[part], 1.85),
                (t + 4.0, word0 + who[part], 3 * self.THETA),
            ]
            if letters:
                events.append((t + 1.5, letter0 + first[who[part]], 1.85))
            self._run(
                events, t[-1] + self.GAP_MS, enable_learning=True, group_lr=lr, group_tx_gain=self.net.build_group_array({}, default=0.0),
                a_plus=1.0, a_minus=0.0, ltd_inactive=self.FADE,
            )

    def _again(self, heard: Hearings) -> Tuple[np.ndarray, np.ndarray, float]:
        t = self.rng.permutation(len(heard))[:, None] * self.AGAIN_MS + 1.0 + 0.003 * np.arange(len(self.places))
        return t, self._cells(heard), 1.85

    def _tiring(self, on: bool) -> None:
        for i in self.places:
            pop = self.net.populations[f"NEAR{i}"]
            self.net.tau_ref[pop.start_idx:pop.start_idx + pop.size] = self.TIRED * self.AGAIN_MS if on else 2.0

    def even_out(self, heard: Iterable[Hearings]) -> None:
        """
        Hear all kinds of words, and let each cell settle: it scales its synapses until words differ equally
        much in what they bring it, and sets its threshold as far above the usual as every other cell.
        """
        self._tiring(True)
        word = self.net.populations["WORD"]
        cells = slice(word.start_idx, word.start_idx + word.size)
        got = []
        for rows in heard:
            self._run([self._again(rows)], (len(rows) + 1) * self.AGAIN_MS, group_tx_gain=self.net.build_group_array(self._from_neighbours, default=0.0))
            got.append(self.net.v[cells].copy())
        self._tiring(False)
        scale = np.ones(self.net.n_neurons, dtype=np.float32)
        scale[cells] = self.SPREAD / np.maximum(np.std(got, axis=0), 1e-6)
        self.net.theta_base[cells] = self.THETA + np.mean(got, axis=0) * scale[cells]
        mine = np.isin(self.net.syn_group, [self.net.groups[g].group_id for g in self._from_neighbours])
        self.net.syn_w_max[mine] *= scale[self.net.syn_post[mine]]
        self.net.syn_weight[mine] *= scale[self.net.syn_post[mine]]

    def excite(self, by: Mapping[str, float]) -> None:
        """Make some cells easier to fire than others."""
        word0 = self.net.populations["WORD"].start_idx
        for w, x in by.items():
            self.net.theta_base[word0 + self.index[w]] -= x

    def who(self, heard: Hearings, could: Sequence[str], first: Optional[str] = None, letter: float = 0.0) -> Tuple[Optional[str], float]:
        """Whose cell fires first after hearing these sentences, and how far above the usual that was."""
        if not could:
            return None, 0.0
        word0 = self.net.populations["WORD"].start_idx
        end = (len(heard) + 1) * self.AGAIN_MS
        cells = np.array([word0 + self.index[w] for w in could])
        steps = np.arange(int(self.MOST / self.PUSH) + 1)
        at = end + steps[:, None] * self.PUSH_MS + 0.0001 * np.arange(len(cells))
        everyone = np.broadcast_to(cells, at.shape)
        events = [self._again(heard), (at[:1], everyone[:1], self.THETA - self.MOST), (at[1:], everyone[1:], self.PUSH)]
        if first is not None:
            events.append((np.array([0.5]), np.array([self.net.populations["LETTER"].start_idx + ord(first) - ord("a")]), 1.85))
        gains = {**self._from_neighbours, "LETTER->WORD": letter, "WORD->INH": 1.0, "INH->WORD": 1.0}
        self._tiring(True)
        sim = self._run(events, end + (len(steps) + 1) * self.PUSH_MS, group_tx_gain=self.net.build_group_array(gains, default=0.0))
        self._tiring(False)
        fired = np.flatnonzero((sim.spike_neurons >= word0) & (sim.spike_neurons < word0 + len(self.names)))
        if not len(fired):
            return None, 0.0
        waited = (float(sim.spike_times[fired[0]]) - end) / self.PUSH_MS * self.PUSH
        return self.names[int(sim.spike_neurons[fired[0]]) - word0], self.MOST - waited


LETTER = 15.0        # how much it counts that a form begins like its word (compare `SPREAD`)
FAMILIAR = 4.0       # how much easier a word's cell fires for being heard ten times as often


def find_past_spiking(company: Company, heard: Mapping[str, Hearings], seed: int = 0, use_cpp: bool = True) -> Tuple[List[Tuple[str, str]], List[Match]]:
    """The regular pairs and the exceptions the brain believes in, surest first."""
    rng = np.random.default_rng(seed)
    has = {w: {e: [f for f in with_ending(w, e) if f in company.index and f != w] for e in ("s", "ing", "ed")} for w in company.words if len(w) > 1}
    doing = [w for w in has if len(w) > 2 and has[w]["ing"] and has[w]["ed"]]
    things = [w for w in has if len(w) > 2 and has[w]["s"] and not has[w]["ing"] and not has[w]["ed"]]
    known = {
        "do": doing, "did": [f for w in doing for f in has[w]["ed"]], "doing": [f for w in doing for f in has[w]["ing"]],
        "does": [f for w in doing for f in has[w]["s"]], "thing": things, "things": [f for w in things for f in has[w]["s"]],
    }
    explained = {f for w in has for fs in has[w].values() for f in fs}
    # Whatever takes no endings: mostly little words, though "went" is among them too
    known["else"] = [w for w in has if w not in explained and not any(has[w].values())]

    known = {k: [w for w in words if w in heard] for k, words in known.items()}
    known = {k: words for k, words in known.items() if words}

    # How words of each kind are used, from the regular ones
    kinds = CompanyCells(list(known), KIND_GAINS, seed + 1, use_cpp)
    examples = {k: np.concatenate([heard[w] for w in words]) for k, words in known.items()}
    kinds.learn({k: rows[rng.choice(len(rows), min(2000, len(rows)), replace=False)] for k, rows in examples.items()})
    kinds.even_out([heard[w] for words in known.values() for w in words])
    used_as = {w: kinds.who(rows, kinds.names)[0] for w, rows in heard.items() if w in has}

    regular = [(w, f) for w in has for f in has[w]["ed"] if used_as.get(w) == "do" and used_as.get(f) == "did"]
    forms = [w for w, k in used_as.items() if k == "did" and w not in explained and not any(has[w].values())]
    bases = [w for w, k in used_as.items() if k == "do" and has[w]["ing"] and 20 * sum(company.heard[f] for f in has[w]["ed"]) <= company.heard[w]]
    if not forms or not bases:
        return regular, []

    words = CompanyCells([*bases, *forms], SAME_GAINS, seed + 2, use_cpp)
    words.learn({w: heard[w] for w in words.names}, letters=True)
    words.even_out([heard[w] for w in words.names])
    words.excite({w: FAMILIAR * float(np.log10(company.heard[w])) for w in words.names})
    back = {w: words.who(heard[w], forms, w[0], LETTER)[0] for w in bases}
    found = []
    for form in forms:
        base, strength = words.who(heard[form], bases, form[0], LETTER)
        if base is not None and back[base] == form:
            found.append(Match(base, form, strength))
    return regular, sorted(found, key=lambda m: -m.strength)
