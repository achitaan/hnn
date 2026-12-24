"""
Exploring like a baby: notice what is unfamiliar, choose what to sense next, learn from it.

`Explorer` compares what is sensed now with remembered episodes (hippocampal recognition
memory). Something is new when it differs from every memory by more than two takes of the
thing itself differ from each other, so noisy senses are not mistaken for novelty.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any, Dict, Hashable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.engine.network import SimulationResult
from neurogenesis.world.sensory_world import SensorySample

SENSES: Tuple[str, ...] = ("image", "touch", "taste", "sound")
_CORTEX = {"image": "V_IT", "touch": "S1_TOUCH", "taste": "GC_TASTE", "sound": "A1_SOUND"}
_MODALITY = {"image": "vision", "touch": "touch", "taste": "taste", "sound": "sound"}

Take = Mapping[str, np.ndarray]


class Explorer:
    NEW_ABOVE = 1.5         # times the expected mismatch at which a thing counts as new
    CURIOUS_ABOVE = 1.1     # the same for wanting a closer look, which costs less than a needless question
    CURIOUS_ABOVE_PICTURED = 0.8    # that for brains with pictures of words, to which known things look less strange
    BLUR = 1.0              # pixels; graininess would otherwise swamp the edge detectors
    PICTURE_SHARE = 2 / 3   # say of a word's average picture, against single memories, in what is seen
    PICTURE_ERROR = 0.018   # mismatch always allowed for, so that a grainy look at a well-known thing is not strange
    # The same once the brain knows how looks vary (then mismatch is in units of `NeuroGenesisBrain.likeness`)
    TUNED_PICTURE_SHARE = 0.75
    TUNED_PICTURE_ERROR = 10.0
    CURIOUS_ABOVE_TUNED = 0.9
    UNKNOWN_SENSE = 3.0     # strangeness of a sense never met with a word, when choosing between words
    MEMORIES_PER_WORD = 8   # at least: room for two of each sense, enough to know how much it varies

    def __init__(self, brain: NeuroGenesisBrain, rng: Optional[np.random.Generator] = None):
        self.brain = brain
        self.rng = rng if rng is not None else brain.rng
        self._codes: Dict[int, Tuple[Dict[str, Any], Dict[str, np.ndarray]]] = {}
        self.memories_per_word = max(self.MEMORIES_PER_WORD, brain.memories_per_word)
        self._make_room()
        self.curious_above = self.CURIOUS_ABOVE_PICTURED if brain.eye_to_words else self.CURIOUS_ABOVE
        self._averages: Dict[str, Tuple[List[Any], np.ndarray]] = {}   # of sketches in a notebook, by name
        if brain.eye_is_tuned:
            self.curious_above = self.CURIOUS_ABOVE_TUNED
        self.times_sensed: Counter = Counter(
            (e["concept"], sense) for e in brain.episodic_buffer for sense in SENSES if e[sense] is not None
        )
        self.usual_mismatch = self._usual_mismatch()
        own = [
            self._picture_mismatch([e["image"]]).get(e["concept"])
            for e in brain.episodic_buffer if e["image"] is not None
        ]
        self.usual_picture_mismatch = max(float(np.mean([m for m in own if m is not None] or [1.0])), 1e-3)

    def _make_room(self) -> None:
        """Several memories per word must fit without pushing out the objects learned first."""
        brain = self.brain
        brain.max_episodic_buffer = max(
            brain.max_episodic_buffer, self.memories_per_word * brain.N_NOUN_SLOTS
        )

    # -- Recognition memory -------------------------------------------------

    def _encode(self, sense: str, value: np.ndarray) -> np.ndarray:
        if sense == "image":
            code = self.brain.vis_encoder.encode(
                gaussian_filter(self.brain.look(value), (self.BLUR, self.BLUR, 0))
            )
        else:
            code = getattr(self.brain, f"{sense}_encoder").encode(value)
        return code / (np.linalg.norm(code) + 1e-9)

    def _code(self, episode: Dict[str, Any]) -> Dict[str, np.ndarray]:
        cached = self._codes.get(id(episode))
        if cached is None or cached[0] is not episode:  # ids change when a brain is copied
            cached = (episode, {s: self._encode(s, episode[s]) for s in SENSES if episode[s] is not None})
            self._codes[id(episode)] = cached
        return cached[1]

    def _memories(self) -> Dict[str, List[Dict[str, np.ndarray]]]:
        out: Dict[str, List[Dict[str, np.ndarray]]] = {}
        for episode in self.brain.episodic_buffer:
            out.setdefault(episode["concept"], []).append(self._code(episode))
        return out

    def _usual_mismatch(self) -> Dict[str, float]:
        """How much two memories of the same object typically differ, for each sense."""
        found: Dict[str, List[float]] = {s: [] for s in SENSES}
        for memories in self._memories().values():
            for sense in SENSES:
                codes = [m[sense] for m in memories if sense in m]
                for i, code in enumerate(codes):
                    others = [float(code @ c) for j, c in enumerate(codes) if j != i]
                    if others:
                        found[sense].append(1.0 - max(others))
        missing = [s for s, v in found.items() if not v]
        if missing:
            raise ValueError(
                f"recognising needs several memories of the same objects, none for {missing}; "
                "checkpoints saved before memories were kept have none"
            )
        return {s: max(float(np.mean(v)), 1e-3) for s, v in found.items()}

    def recognise(self, takes: Sequence[Take]) -> Tuple[str, float]:
        """
        The remembered object most like what is sensed, and how strange it is for that object
        (about 1 when familiar, above `NEW_ABOVE` when new). `takes` are two or more
        sensations of the same thing, through any senses.
        """
        if len(takes) < 2:
            raise ValueError("sense the thing at least twice, to tell noise from novelty")
        return self.closest(takes)

    def closest(
        self, takes: Sequence[Take], among: Optional[Mapping[str, Sequence[Dict[str, Any]]]] = None
    ) -> Tuple[str, float]:
        """
        Like `recognise`, but one take is enough. The word is then still a good guess, while the
        strangeness says little: a single noisy take of a known thing looks as strange as a new one.

        A few memories say little about things that look different every time, so what is seen is
        also compared with the average picture that goes with each word, if the brain keeps those.

        `among` replaces the brain's own memories by others to choose from, such as the sketches
        in a notebook, whose average look then stands in for a word's picture. The word is "" when nothing can be compared.
        """
        codes = {s: [self._encode(s, t[s]) for t in takes] for s in SENSES if all(s in t for t in takes)}
        if not codes:
            raise ValueError("the takes have no sense in common")
        expected = {}
        for sense, seen in codes.items():
            pairs = [1.0 - float(a @ b) for i, a in enumerate(seen) for b in seen[:i]]
            wobble = np.mean(pairs) if pairs else 0.0
            usual = self.usual_mismatch[sense]
            expected[sense] = max(usual, (usual + wobble) / 2)
        # With other senses to go by, two sketches tell more than an average look does
        by_picture = "image" in codes and (among is None or len(codes) == 1)
        pictured = self._picture_mismatch([t["image"] for t in takes], among) if by_picture else {}
        if among is None:
            remembered = self._memories()
        else:
            remembered = {word: [self._code(m) for m in memories] for word, memories in among.items()}
        share, error = (self.PICTURE_SHARE, self.PICTURE_ERROR)
        if self.brain.eye_is_tuned:
            share, error = self.TUNED_PICTURE_SHARE, self.TUNED_PICTURE_ERROR
        best_word, best, least = "", float("inf"), float("inf")
        for word, memories in remembered.items():
            strangeness = []
            for sense, seen in codes.items():
                known = [m[sense] for m in memories if sense in m]
                if known:
                    mismatch = np.mean([1.0 - max(float(code @ k) for k in known) for code in seen])
                    strange = mismatch / expected[sense]
                    if sense == "image" and word in pictured:
                        # Senses noisier than usual blur the comparison with pictures just as much
                        unlike = (pictured[word] + error) / (self.usual_picture_mismatch + error)
                        unlike *= self.usual_mismatch[sense] / expected[sense]
                        strange = (1.0 - share) * strange + share * unlike
                    strangeness.append(strange)
            if not strangeness:
                continue
            unknown = len(codes) - len(strangeness)
            doubt = (sum(strangeness) + unknown * self.UNKNOWN_SENSE) / len(codes)
            if doubt < least:
                best_word, best, least = word, float(np.mean(strangeness)), doubt
        return best_word, best

    def average_looks(self, among: Mapping[str, Sequence[Dict[str, Any]]]) -> Dict[str, np.ndarray]:
        """The average look of each thing in `among` that was seen; empty for a brain that keeps no such pictures."""
        if not self.brain.eye_to_words:
            return {}
        out = {}
        for name, memories in among.items():
            looks = [m["image"] for m in memories if m.get("image") is not None]
            if not looks:
                continue
            known = self._averages.get(name)
            if known is None or len(known[0]) != len(looks) or any(a is not b for a, b in zip(known[0], looks)):
                known = self._averages[name] = (looks, self.brain.average_look([self.brain.look(x) for x in looks]))
            out[name] = known[1]
        return out

    def _picture_mismatch(
        self, views: Sequence[np.ndarray], among: Optional[Mapping[str, Sequence[Dict[str, Any]]]] = None
    ) -> Dict[str, float]:
        """
        How unlike each word's average picture, or the average look of each thing in `among`,
        these views are; empty without such pictures.
        """
        brain = self.brain
        if not brain.eye_to_words or not brain.times_pictured.any():
            return {}
        looks = [brain.look(v) for v in views]
        if among is None:
            pictures, slots = None, {w: s for w, s in brain.noun_word_to_slot.items() if brain.times_pictured[s]}
            times = np.maximum(brain.times_pictured, 1)
        else:
            averages = self.average_looks(among)
            if not averages:
                return {}
            pictures, slots = np.stack(list(averages.values()), axis=1), {w: i for i, w in enumerate(averages)}
            times = np.array([len(self._averages[w][0]) for w in averages])
        if brain.eye_is_tuned:
            # An average of few looks is itself uncertain, so being unlike it says less
            mismatch = -brain.likeness(looks, pictures) * times / (times + 1.0)
        else:
            mismatch = 1.0 - brain.match_pictures(looks, pictures)
        mismatch = mismatch.mean(axis=0)
        return {w: float(mismatch[i]) for w, i in slots.items()}

    def is_new(self, takes: Sequence[Take]) -> bool:
        return self.recognise(takes)[1] > self.NEW_ABOVE

    def name(self, takes: Sequence[Take]) -> Optional[str]:
        """
        What the thing is called, from memories of having met it, or None if it is new. Unlike
        the word neurons, which get crowded, this does not get worse as more objects are learned.
        """
        word, strangeness = self.recognise(takes)
        return None if strangeness > self.NEW_ABOVE else word

    # -- Curiosity ----------------------------------------------------------

    def choose(self, in_view: Mapping[Hashable, Sequence[Take]]) -> Tuple[Hashable, str]:
        """
        Pick a thing and a sense to explore it with. Unfamiliar things come first; after
        that, whatever the brain has sensed least often about the things it recognises.
        `in_view` holds two or more glances at each thing.
        """
        interest = {}
        for thing, glances in in_view.items():
            word, strangeness = self.recognise(glances)
            for sense in SENSES:
                if strangeness > self.curious_above:
                    interest[thing, sense] = 2.0 + min(strangeness, 20.0) / 20.0
                else:
                    interest[thing, sense] = 1.0 / (1 + self.times_sensed[word, sense])
        most = max(interest.values())
        best = [option for option, value in interest.items() if value == most]
        return best[int(self.rng.integers(len(best)))]

    def explore(self, sample: SensorySample, sense: str) -> SimulationResult:
        """
        One experience: see the thing, sense it with `sense`, hear its name, and learn.
        The other senses in `sample` are not used. A new name gets its own word neuron.
        """
        if sense not in SENSES:
            raise ValueError(f"unknown sense {sense!r}")
        brain, word = self.brain, sample.concept
        if word not in brain.noun_word_to_slot:
            brain.allocate_word_slot(word)
            self._make_room()
            if brain.in_cortex(word):
                brain.recruit_hub_neurons()
        sample = replace(sample, image=brain.look(sample.image, learning=True))
        used = ("image",) if sense == "image" else ("image", sense)
        tracts = {"MAC_HUB->LANG_NOUN": 0.24, "LANG_NOUN->MAC_HUB": 0.28}
        for s in used:
            area = _CORTEX[s]
            tracts.update({
                f"{area}->MAC_HUB": 0.14, f"MAC_HUB->{area}": 0.16,
                f"{area}->LANG_NOUN": 0.14, f"LANG_NOUN->{area}": 0.18,
            })
        net = brain.net
        word_neuron = net.populations["LANG_NOUN"].start_idx + brain.noun_word_to_slot[word]
        naming = [net.groups[f"{area}->LANG_NOUN"].slice for area in ("MAC_HUB", *_CORTEX.values())]
        before = [net.syn_weight[sl].copy() for sl in naming]
        result = brain.experience(
            sample, stage_id=5, plastic_tracts=tracts,
            active_modalities=["language"] + [_MODALITY[s] for s in used], record_episode=False,
        )
        # Only the word that was heard learns; the others keep their links to the senses
        for sl, old in zip(naming, before):
            net.syn_weight[sl] = np.where(net.syn_post[sl] == word_neuron, net.syn_weight[sl], old)
        brain.balance_noun_inputs()
        self.times_sensed.update((word, s) for s in used)
        self._store(sample, used)
        return result

    def _store(self, sample: SensorySample, used: Sequence[str]) -> None:
        """Keep the experience, forgetting the oldest one whose senses two other memories also cover."""
        buffer = self.brain.episodic_buffer
        buffer.append({
            "concept": sample.concept, "words": tuple(sample.words),
            **{s: getattr(sample, s).copy() if s in used else None for s in SENSES},
        })
        mine = [e for e in buffer if e["concept"] == sample.concept]
        if len(mine) > self.memories_per_word:
            held = Counter(s for e in mine for s in SENSES if e[s] is not None)
            spare = [e for e in mine if all(held[s] > 2 for s in SENSES if e[s] is not None)]
            gone = (spare or mine)[0]
            buffer[:] = [e for e in buffer if e is not gone]
            self._codes.pop(id(gone), None)
