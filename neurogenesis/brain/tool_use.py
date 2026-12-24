"""
Using tools: finding out what they tell, and when they are worth the trouble.

Three things are learned, each with a local rule, and none is told:

1. Playing. The brain changes something about a thing and watches a tool's dial. Dial and
   feeling that change together get linked (Hebbian covariance), so each tool comes to
   stand for a quality, whichever way its dial runs.
2. Hearing. "this one is hotter" is said about one of two things. Every word gets linked to the
   qualities in which the thing meant exceeds the other.
3. Being right or wrong. Before answering, the brain considers its options one by one: trust its
   senses, or fetch a tool. A small spiking circuit (`VALUE` neurons) says how good each
   seems, by how soon it fires. Afterwards dopamine, the difference between what was hoped
   for and what came, changes the synapses that were just active (three-factor rule).

The circuit does not see which tool or word it is about, only how clearly the senses tell the
two things apart, and how closely a tool goes with what is asked. So what it learns also holds
for tools and words it meets later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.engine.network import EventDrivenSpikingNetwork

Take = Mapping[str, np.ndarray]

SENSE_SIZES: Dict[str, int] = {"touch": 8, "taste": 10, "sound": 6, "crowd": 1}
SENSE_OF: np.ndarray = np.repeat(np.arange(len(SENSE_SIZES)), list(SENSE_SIZES.values()))
N_QUALITIES = len(SENSE_OF)

CLEAR_AT = np.array([0.0, 0.7, 1.4, 2.4, 4.0, 7.0])   # how many times the usual wobble two things differ
HELP_AT = np.linspace(0.0, 1.0, 6)                    # how closely a dial goes with a quality
DIAL_AT = np.linspace(0.0, 1.0, 9)                    # positions of a dial
_SPIKES, _GAP_MS = 160, 0.5                           # one spike train per option considered


def _tuned(x: float, centres: np.ndarray) -> np.ndarray:
    """Activity of cells that each prefer one value; neighbours share, and it adds up to 1."""
    return np.array([np.interp(x, centres, row) for row in np.eye(len(centres))])


@dataclass
class Choice:
    """What the brain did with one question."""

    tool: Optional[str]                 # None: it trusted its senses
    answer: int                         # 0 the first thing, 1 the second
    hopes: Dict[Optional[str], float]   # how good each option seemed
    word: str                           # the word that told what is asked
    clearness: float                    # how many times their wobble the senses told the things apart
    active: np.ndarray                  # the cells that were active for the option taken
    simultaneous_count: int = 0

    @property
    def sentence(self) -> str:
        return f"the {('first', 'second')[self.answer]} one is {self.word} ."


class NotUnderstood(ValueError):
    """The question holds no word that compares anything the brain knows."""


class ValueCircuit:
    """
    Spiking neurons that say how good an option seems, by how soon they fire. Dopamine, the
    difference between what was hoped for and what came, changes the synapses that were active.
    """

    MIN_RATE = 0.02     # synapses never settle completely

    def __init__(self, n_cells: int, seed: int = 0):
        self.n_cells, self.seed = n_cells, seed
        self.times_used = np.zeros(n_cells)
        self.net = net = EventDrivenSpikingNetwork(seed=seed)
        net.add_population("OPTION", "PFC", n_cells, is_input=True, tau_ref=0.2, theta_adapt_inc=0.0)
        # Neurons with different thresholds, so together they tell time finely
        net.add_population("VALUE", "Striatum", 24, tau_m=4000.0, theta_base=24.0, heterogeneity=0.6)
        net.add_projection("OPTION->VALUE", "OPTION", "VALUE", w_init_range=(0.7, 0.7), w_max=1.25)
        net.compile()

    def hope(self, cells: np.ndarray) -> Tuple[float, int]:
        """Let the option's cells fire in turn, as often as they are active, and time the VALUE neurons."""
        due = np.floor(np.cumsum(cells / cells.sum()) * _SPIKES + 1e-6).astype(int)
        order = np.searchsorted(due, np.arange(_SPIKES), side="right")
        mix = (np.arange(_SPIKES) * 0.6180339887) % 1.0     # interleaves the cells evenly
        neurons = order[np.argsort(np.argsort(mix))].astype(np.int32)
        times = 0.5 + _GAP_MS * np.arange(_SPIKES)
        sim = self.net.run(times, neurons, np.full(_SPIKES, 1.65, dtype=np.float32), t_max=times[-1] + 3.0)
        value = self.net.populations["VALUE"].slice
        first = sim.first_spike_times[value]
        fired = np.isfinite(first) & (first > 0)
        # Synapses take 1.75 ms on average; the last spike needed overshoots by half a spike on average
        spikes_needed = np.where(fired, (first - 1.75) / _GAP_MS + 0.5, 4.0 * _SPIKES)
        return float(np.mean(self.net.theta_base[value] / np.maximum(spikes_needed, 1.0))), sim.simultaneous_count

    def learn(self, active: np.ndarray, surprise: float) -> None:
        self.times_used += active
        rate = np.maximum(1.0 / (2.0 + self.times_used), self.MIN_RATE)
        change = rate * active / (active ** 2).sum() * surprise
        net, group = self.net, self.net.groups["OPTION->VALUE"].slice
        net.syn_weight[group] = np.clip(
            net.syn_weight[group] + change[net.syn_pre[group]], 0.0, net.syn_w_max[group])


class ToolUser:
    MIN_RATE = 0.02         # synapses never settle completely, so a tool that breaks is noticed
    DIAL_RATE = 0.3         # how fast dial positions take on a feeling
    UNDERSTOOD = 0.4        # link strength from which a word means something

    def __init__(self, brain: NeuroGenesisBrain, seed: int = 0):
        self.brain, self.seed = brain, seed
        self.rng = np.random.default_rng(seed)
        self.words: Dict[str, np.ndarray] = {}
        self.times_heard: Dict[str, int] = {}
        # Per tool: how dial and qualities vary, alone and together
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.usual_change = np.full(N_QUALITIES, 0.25)
        # Clearness of each quality, clearness whatever the quality, and help from a tool
        self.values = ValueCircuit((N_QUALITIES + 1) * len(CLEAR_AT) + len(HELP_AT), seed)

    @property
    def net(self) -> EventDrivenSpikingNetwork:
        return self.values.net

    def learn(self, choice: Choice, reward: float) -> None:
        """Hear how it went, from 0 (wrong) to 1 (right), less what fetching a tool cost."""
        self.values.learn(choice.active, reward - choice.hopes[choice.tool])

    # -- Sensing ------------------------------------------------------------

    def _receive(self, takes: Sequence[Take]) -> np.ndarray:
        """All qualities in each take, as they reach the body. A sense that is missing says 0.5."""
        seen = np.full((len(takes), N_QUALITIES), 0.5)
        for row, take in zip(seen, takes):
            for s, sense in enumerate(SENSE_SIZES):
                if sense == "crowd" and "image" in take:
                    row[SENSE_OF == s] = self._crowd(take["image"])
                elif sense in take:
                    row[SENSE_OF == s] = take[sense]
        return seen

    def feel(self, takes: Sequence[Take]) -> Tuple[np.ndarray, np.ndarray]:
        """
        What the brain's receptors make of a thing, averaged over the takes, and how much each
        sense wobbles between them.
        """
        seen = self._receive(takes)
        wobble = np.zeros(len(SENSE_SIZES))
        for s, sense in enumerate(SENSE_SIZES):
            own = SENSE_OF == s
            if sense != "crowd":
                receptors = getattr(self.brain, f"{sense}_encoder")
                seen[:, own] = [receptors.decode(receptors.encode(row)) for row in seen[:, own]]
            wobble[s] = np.sqrt(np.mean(seen[:, own].var(axis=0, ddof=1)))
        return seen.mean(axis=0), np.maximum(wobble, 0.02)[SENSE_OF]

    @staticmethod
    def _crowd(view: np.ndarray) -> float:
        """How much of the view stands out from the ground: a rough sense of how many there are."""
        ground = np.median(np.concatenate([view[0], view[-1], view[:, 0], view[:, -1]]), axis=0)
        return float(np.mean(np.abs(view - ground).max(axis=-1) > 0.2))

    # -- 1. Playing with a tool ----------------------------------------------

    def play(self, tool: str, before: Sequence[Take], after: Sequence[Take], dial: Tuple[float, float]) -> None:
        """The same thing before and after something about it changed, and what the dial showed."""
        (was, wobble_was), (now, wobble_now) = self.feel(before), self.feel(after)
        self._link(tool, now - was, (wobble_was ** 2 + wobble_now ** 2) / 2, dial[1] - dial[0])
        link = self.tools[tool]
        for takes, shown in zip((before, after), dial):
            feeling, cells = self._receive(takes).mean(axis=0), _tuned(shown, DIAL_AT)
            link["feels"][(link["seen"] == 0) & (cells > 0)] = feeling
            link["seen"] += cells
            # Each cell learns from what all active ones together got wrong
            link["feels"] += self.DIAL_RATE * cells[:, None] * (feeling - cells @ link["feels"])

    def imagine(self, tool: str, shown: float) -> Tuple[int, float]:
        """The quality this tool tells most about, and how strong it usually feels when the dial shows this."""
        quality = int(np.argmax(np.abs(self.tells(tool))))
        link, cells = self.tools[tool], _tuned(shown, DIAL_AT)
        cells = cells * (link["seen"] > 0)
        if not cells.any():     # the dial never stood there: take the nearest position where it did
            met = np.flatnonzero(link["seen"])
            cells = np.eye(len(DIAL_AT))[met[np.argmin(np.abs(DIAL_AT[met] - shown))]]
        return quality, float(cells @ link["feels"][:, quality] / cells.sum())

    def _link(self, tool: str, change: np.ndarray, noise: np.ndarray, moved: float) -> None:
        """
        `noise` is how much of the squared change is only the wobble of two averaged takes. It is
        taken off, or a good tool would seem to fail whenever the hand that checks it is unsure.
        """
        link = self.tools.setdefault(tool, {
            "times": 0, "dial": 0.0, "felt": np.zeros(N_QUALITIES), "both": np.zeros(N_QUALITIES),
            "seen": np.zeros(len(DIAL_AT)), "feels": np.full((len(DIAL_AT), N_QUALITIES), 0.5),
        })
        link["times"] += 1
        rate = max(1.0 / link["times"], self.MIN_RATE)
        link["dial"] += rate * (moved ** 2 - link["dial"])
        link["felt"] = link["felt"] + rate * (change ** 2 - noise - link["felt"])
        link["both"] = link["both"] + rate * (change * moved - link["both"])

    def tells(self, tool: str) -> np.ndarray:
        """How closely the dial goes with each quality, from -1 (runs backwards) to 1."""
        link = self.tools[tool]
        return np.clip(link["both"] / np.sqrt(link["dial"] * np.maximum(link["felt"], 1e-3) + 1e-9), -1.0, 1.0)

    def with_reading(self, stimulus: Mapping[str, Any], tool: str, shown: float) -> Dict[str, Any]:
        """
        What was sensed, with the quality the tool tells about replaced by how strong the dial
        says it is. `SpikingCorticalTransformer` can speak about the result (`raw_stimuli`).
        """
        quality, value = self.imagine(tool, shown)
        sense = list(SENSE_SIZES)[SENSE_OF[quality]]
        if sense not in stimulus:
            raise ValueError(f"{tool} tells something about {sense}, which was not sensed")
        index = quality - int(np.argmax(SENSE_OF == SENSE_OF[quality]))
        felt = stimulus[sense].copy()
        felt[index] = value
        return {**stimulus, sense: felt, "measured": {sense: (index,)}}

    # -- 2. Hearing words that compare ---------------------------------------

    def hear(self, sentence: str, this: Sequence[Take], other: Sequence[Take]) -> None:
        """A sentence about `this`, said while both things are there."""
        differs = self.feel(this)[0] - self.feel(other)[0]
        self.usual_change += 0.02 * (np.abs(differs) - self.usual_change)
        seen = np.tanh(2.0 * differs / self.usual_change)
        for word in dict.fromkeys(w for w in sentence.split() if w.isalnum()):
            self.times_heard[word] = self.times_heard.get(word, 0) + 1
            old = self.words.get(word, np.zeros(N_QUALITIES))
            self.words[word] = old + max(1.0 / self.times_heard[word], self.MIN_RATE) * (seen - old)

    def understand(self, sentence: str) -> Tuple[str, int, int]:
        """The word with the strongest link decides: that word, the quality it is about, and which way."""
        known = [w for w in sentence.split() if w in self.words]
        word = max(known, key=lambda w: np.abs(self.words[w]).max(), default=None)
        if word is None or np.abs(self.words[word]).max() < self.UNDERSTOOD:
            raise NotUnderstood(f"no word in {sentence!r} compares anything the brain knows")
        quality = int(np.argmax(np.abs(self.words[word])))
        return word, quality, int(np.sign(self.words[word][quality]))

    # -- 3. Choosing ----------------------------------------------------------

    def tool_for(self, word: str, bench: Iterable[str]) -> str:
        """The tool whose dial goes most closely with what `word` is about."""
        quality = self.understand(word)[1]
        return max((t for t in bench if t in self.tools), key=lambda t: abs(self.tells(t)[quality]))

    def _cells(self, quality: int, clearness: float, helps: Optional[float]) -> np.ndarray:
        cells = np.zeros(self.values.n_cells)
        if helps is None:
            for at in (quality * len(CLEAR_AT), N_QUALITIES * len(CLEAR_AT)):
                cells[at:at + len(CLEAR_AT)] = _tuned(clearness, CLEAR_AT) / 2
        else:
            cells[-len(HELP_AT):] = _tuned(helps, HELP_AT)
        return cells

    def answer(
        self, question: str, first: Sequence[Take], second: Sequence[Take], bench: Mapping[str, Any],
        *, curiosity: float = 0.0, only: Optional[Sequence[Optional[str]]] = None,
    ) -> Choice:
        """
        Answer a question that compares two things, each sensed at least twice. `bench` holds the
        tools within reach: for each a function that uses it on thing 0 or 1 and gives the dial.
        With `curiosity` the brain sometimes tries any option, to learn from it. `only` leaves it
        just these options (for comparison).
        """
        word, quality, direction = self.understand(question)
        (a, wobble_a), (b, wobble_b) = self.feel(first), self.feel(second)
        felt = b - a
        clearness = abs(felt[quality]) / np.sqrt((wobble_a[quality] ** 2 + wobble_b[quality] ** 2) / 2)
        options: List[Optional[str]] = [None, *(t for t in bench if t in self.tools)]
        if only is not None:
            options = [o for o in options if o in only]
        cells = {
            o: self._cells(quality, clearness, None if o is None else abs(self.tells(o)[quality])) for o in options
        }
        considered = {o: self.values.hope(c) for o, c in cells.items()}
        hopes = {o: hope for o, (hope, _) in considered.items()}
        if self.rng.random() < curiosity:
            tool = options[int(self.rng.integers(len(options)))]
        else:
            tool = max(options, key=hopes.get)
        if tool is None:
            leans = felt[quality]
        else:
            moved = bench[tool](1) - bench[tool](0)
            leans = moved * self.tells(tool)[quality]
            # Every use also shows whether the tool still works
            self._link(tool, felt, (wobble_a ** 2 + wobble_b ** 2) / 2, moved)
        return Choice(tool, int(direction * leans > 0), hopes, word, clearness, cells[tool],
                      sum(n for _, n in considered.values()))

    # -- Keeping what was learned ----------------------------------------------

    def save(self, path: str | Path) -> None:
        arrays = {
            f"tool{i}_{k}": np.asarray(v) for i, link in enumerate(self.tools.values()) for k, v in link.items()
        }
        np.savez_compressed(
            path, weights=self.net.syn_weight, theta_base=self.net.theta_base, times_used=self.values.times_used,
            usual_change=self.usual_change, words=np.array(list(self.words.values())).reshape(-1, N_QUALITIES),
            meta_json=json.dumps({
                "seed": self.seed, "tools": list(self.tools), "words": list(self.words),
                "times_heard": self.times_heard,
            }),
            **arrays,
        )

    @classmethod
    def load(cls, path: str | Path, brain: NeuroGenesisBrain) -> "ToolUser":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        user = cls(brain, int(meta["seed"]))
        user.net.syn_weight[:], user.net.theta_base[:] = data["weights"], data["theta_base"]
        user.values.times_used, user.usual_change = data["times_used"], data["usual_change"]
        user.words = dict(zip(meta["words"], data["words"]))
        user.times_heard = meta["times_heard"]
        for i, tool in enumerate(meta["tools"]):
            link = {k: data[f"tool{i}_{k}"] for k in ("times", "dial", "felt", "both", "seen", "feels")}
            user.tools[tool] = {**link, "times": int(link["times"]), "dial": float(link["dial"])}
        return user
