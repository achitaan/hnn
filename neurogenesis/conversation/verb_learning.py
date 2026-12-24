"""
Guessing what a new verb means from the sentence it sits in and from what is seen meanwhile.

"The girl gorped the ball to the boy", and three things are going on. From verbs that it already
knows, the brain has learned what sentences built like this tend to be about: somebody has a thing
and somebody else gets it. That tells it which of the three is meant, and it remembers what it saw
of that one as the meaning of "gorp". Children do the same ("syntactic bootstrapping").

`VerbLearner` keeps two kinds of memory in one circuit. Neurons for the build of a sentence (its
nouns, their order, its prepositions) and neurons for verbs both reach neurons for what can be
seen. Each of those comes as a pair, one for "this is there" and one for "this is missing". While the
brain attends to one happening, whatever does not apply to it is silenced. The rest pass their
excitement on to one neuron that adds it all up, and the happening for which that one fires
earliest is the one that is meant.

Learning uses only what the two ends of a synapse did: how often something was seen when the word or
the build of sentence was heard, compared with how often it is seen anyway.

Fixed by hand: that nouns are found by their place around the verb, which people "she" can be, and which
kinds of sights exist. Which word of a sentence is the verb is learned (`Sorter`).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.engine.network import EventDrivenSpikingNetwork
from neurogenesis.world.verb_world import OBJECT_FORM, PERSONS, PRONOUNS, Happening, Participant, Scene

PREPOSITIONS = frozenset("to into in on at from off with across after for".split())
_STANDS_FOR = {**PRONOUNS, **{OBJECT_FORM[p]: whom for p, whom in PRONOUNS.items()}}
SENTENCE, NAMES, WORD = HEEDS = ("sentence", "names", "word")
Sight = Tuple[Hashable, ...]
ANYWHERE = ("way", "some", "same")      # sights that do not depend on the sentence


class VerbLearner:
    """
    `heeds` says how much of a sentence is used: all of it, only which nouns are in it, or nothing
    but the verb. In the last two cases whoever acts is taken to be the one the verb is about.
    """

    ROUNDS = 20            # spikes of a verb neuron while one happening is attended to
    SENTENCE_SHARE = 2     # spikes from the build of the sentence for each one from the verb
    SCALE = 0.05           # evidence to synaptic strength
    THETA = 0.3            # of the neurons for sights
    ENOUGH = 3000.0        # threshold of the neuron that adds up
    CAUTION = 2.0          # hearings after which a verb is trusted half
    FLOOR = 0.02           # keeps what was never seen from counting without limit
    MEMORY = 2000          # happenings over which it keeps track of what is usual

    def __init__(self, model: Any, seed: int = 0, heeds: str = SENTENCE, use_cpp: bool = True):
        if heeds not in HEEDS:
            raise ValueError(f"heeds must be one of {HEEDS}")
        self.heeds, self.backend = heeds, "cpp" if use_cpp else "python"
        self.nouns = {*model.sensory_brain.noun_word_to_slot, *PERSONS}
        self.explorer = model._explorer()
        if self.explorer is None:
            raise ValueError("learning verbs needs a brain with memories of the objects it knows")
        self.which_is_verb = Sorter(("verb", "other"), seed + 11, use_cpp=use_cpp)
        self.rng = np.random.default_rng(seed + 180_000)
        self.little: set = set()
        self.sights: Dict[Sight, int] = {}
        self.cues: Dict[Hashable, int] = {}
        self.usual = np.zeros(0)               # how often each sight is there in any happening
        self.often = np.zeros((0, 0))          # and when a cue is heard
        self.heard = np.zeros(0)
        self.happenings = 0
        self.last_seen: Optional[Happening] = None
        self._grow(128, 512)

    # -- The circuit ---------------------------------------------------------------
    def _grow(self, n_cues: int, n_sights: int) -> None:
        usual, often, heard = np.zeros(n_sights), np.zeros((n_cues, n_sights)), np.zeros(n_cues)
        usual[:len(self.usual)], heard[:len(self.heard)] = self.usual, self.heard
        often[:self.often.shape[0], :self.often.shape[1]] = self.often
        self.usual, self.often, self.heard = usual, often, heard
        self.net = net = EventDrivenSpikingNetwork(seed=0)
        patient = dict(tau_m=1e6, v_reset=0.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        net.add_population("CUE", "LANGUAGE", n_cues, is_input=True, tau_ref=0.5, theta_base=1.0, theta_adapt_inc=0.0, heterogeneity=0.0)
        for name in ("THERE", "MISSING"):
            net.add_population(name, "PFC", n_sights, tau_ref=0.01, theta_base=self.THETA, **patient)
        net.add_population("MEANT", "PFC", 1, tau_ref=1e5, theta_base=self.ENOUGH, **patient)
        for name in ("THERE", "MISSING"):
            net.add_projection(f"CUE->{name}", "CUE", name, w_max=1.0, delay_range=(0.1, 0.2), weights_matrix=np.ones((n_cues, n_sights), np.float32))
            net.add_projection(f"{name}->MEANT", name, "MEANT", w_max=1.0, delay_range=(0.1, 0.2), weights_matrix=np.ones((n_sights, 1), np.float32))
        net.compile()
        for name in ("THERE", "MISSING"):
            net.syn_weight[net.groups[f"CUE->{name}"].slice] = 0.0

    def _set_synapses(self, cue: Hashable) -> None:
        """What was there more often than usual with this cue excites "there", what was less often "missing"."""
        i = self.cues[cue]
        p = (self.often[i] * self.heard[i] + self.usual) / (self.heard[i] + 1.0)
        says = np.log((p + self.FLOOR) / (self.usual + self.FLOOR)) - np.log((1 - p + self.FLOOR) / (1 - self.usual + self.FLOOR))
        if cue[0] == "verb":
            says *= self.heard[i] / (self.heard[i] + self.CAUTION)
        for name, w in (("THERE", says), ("MISSING", -says)):
            weights = self.net.syn_weight[self.net.groups[f"CUE->{name}"].slice].reshape(self.often.shape)
            weights[i] = np.clip(self.SCALE * w, 0.0, 1.0)

    def _volleys(self, cues: Sequence[Hashable]) -> Tuple[np.ndarray, np.ndarray]:
        """The sentence and the verb speak in turn, and the parts of the sentence share its turns."""
        verb = [c for c in cues if c[0] == "verb" and c in self.cues]
        build = [c for c in cues if c[0] != "verb" and c in self.cues]
        for c in (*verb, *build):
            self._set_synapses(c)
        speakers = verb * self.ROUNDS
        speakers += [build[k % len(build)] for k in range(self.SENTENCE_SHARE * self.ROUNDS)] if build else []
        return 1.0 + 1.0 * np.arange(len(speakers)), np.array([self.cues[c] for c in speakers], np.int32)

    def _run(self, cues: Sequence[Hashable], silenced: np.ndarray, steps: int):
        """`silenced`: which neurons of the pairs do not apply, as (2, number of sights)."""
        net, pops = self.net, self.net.populations
        t, ids = self._volleys(cues)
        off = np.concatenate([pops[n].start_idx + np.flatnonzero(s) for n, s in zip(("THERE", "MISSING"), silenced)])
        start = 2.0 + (t[-1] if len(t) else 0.0) + 0.5
        push = start + 0.01 * np.arange(steps)
        result = net.run(
            np.concatenate([np.full(len(off), 0.1), t, push]),
            np.concatenate([off, ids, np.full(steps, pops["MEANT"].start_idx)]).astype(np.int32),
            np.concatenate([np.full(len(off), -1e4), np.full(len(ids), 2.0), np.full(steps, 2.0)]).astype(np.float32),
            t_max=float(start + 0.01 * steps + 1.0), max_spikes=100_000, backend=self.backend,
        )
        if result.simultaneous_count:
            raise AssertionError("simultaneous spikes while judging a happening")
        return result, start

    def _fits(self, cues: Sequence[Hashable], seen: Sequence[Sight], heeded=lambda sight: True) -> float:
        """How early (0 to 1) the brain is satisfied that this is what is meant. Only `heeded` sights count."""
        there = np.zeros(len(self.usual), bool)
        there[[self.sights[s] for s in seen if s in self.sights]] = True
        unheeded = np.ones(len(self.usual), bool)
        unheeded[[i for s, i in self.sights.items() if heeded(s)]] = False
        steps = int(self.ENOUGH / 2) + 1
        result, start = self._run(cues, np.stack([~there | unheeded, there | unheeded]), steps)
        fired = result.first_spike_times[self.net.populations["MEANT"].start_idx]
        return 1.0 if fired < start and fired >= 0 else 1.0 - (fired - start) / (0.01 * steps)

    # -- Hearing and seeing ----------------------------------------------------------
    def _call(self, p: Participant) -> str:
        """People and places are told apart as they are; a thing is recognised with the brain's own eyes."""
        if p.person or p.taken_for is not None:
            return p.taken_for or p.word
        if p.picture is None:
            raise ValueError("a thing can only be recognised from a picture")
        p.taken_for = self.explorer.closest([{"image": p.picture}])[0]
        return p.taken_for

    def _class(self, word: str) -> str:
        if word in _STANDS_FOR:
            return "<thing>" if word == "it" else "<person>"
        return "<person>" if word in PERSONS else "<thing>" if word in self.nouns else word

    def _is_noun(self, word: str) -> bool:
        return word in self.nouns or word in _STANDS_FOR

    @staticmethod
    def _place_cues(shape: Sequence[str], i: int) -> List[Tuple[str, ...]]:
        framed = ["<start>", "<start>", *shape, "<end>", "<end>"]
        b2, b1, _, a1, a2 = framed[i:i + 5]
        return [("before", b1), ("after", a1), ("around", b1, a1), ("before2", b2, b1), ("after2", a1, a2)]

    def find_verb(self, words: Sequence[str]) -> Optional[str]:
        """The word that is about doing something: one that is no noun and no little word, in a verb's place."""
        could = [i for i, w in enumerate(words) if w.isalpha() and not self._is_noun(w) and w not in self.little]
        if not could:
            return None
        shape = [self._class(w) for w in words]
        early = self.which_is_verb.sort([self._place_cues(shape, i) for i in could], [frozenset({"verb"})] * len(could))
        return words[could[int(np.argmax([e for _, e in early]))]]

    def _nouns_around(self, words: Sequence[str], verb: str) -> Dict[str, str]:
        """The noun before the verb, those right after it, and those after a preposition."""
        at, out, prep = list(words).index(verb), {}, None
        for i, w in enumerate(words):
            if self._is_noun(w):
                if i < at:
                    out["before"] = w
                else:
                    out[prep or ("second" if "after" in out else "after")] = w
                prep = None
            elif i > at and w in PREPOSITIONS:
                prep = w
        return out

    def _build_of(self, nouns: Dict[str, str]) -> List[Hashable]:
        if self.heeds == WORD:
            return []
        cues: List[Hashable] = [("how_many", len(nouns))]
        if self.heeds == SENTENCE:
            cues += [("order", *nouns), *(("has", place) for place in nouns)]
            cues += [("sort", place, self._class(w)) for place, w in nouns.items()]
            cues += [] if "after" in nouns else [("without", "after")]
        return cues

    def _sights_of(self, h: Happening, nouns: Dict[str, str]) -> List[Sight]:
        """All that is seen of a happening, and how it links to the nouns of the sentence."""
        out: List[Sight] = [("way", m) for m in h.manner]
        for p in h.who:
            out += [("some", s) for s in p.seen]
            out += [("same", *pair) for pair in combinations(sorted(p.seen), 2)]
        called = [self._call(p) for p in h.who]

        def is_meant(noun: str, i: int) -> bool:
            if noun == "it":
                return not h.who[i].person
            return called[i] in _STANDS_FOR[noun] if noun in _STANDS_FOR else called[i] == noun

        links: Dict[str, int] = {}
        if self.heeds == SENTENCE:
            for place in sorted(nouns, key=lambda k: nouns[k] in _STANDS_FOR):   # names first, then "she"
                one = next((i for i in range(len(called)) if i not in links.values() and is_meant(nouns[place], i)), None)
                if one is None:
                    out.append(("lacks", place))
                else:
                    links[place] = one
        else:
            named = [i for i in range(len(called)) if any(is_meant(n, i) for n in nouns.values())] if self.heeds == NAMES else []
            missing = sum(not any(is_meant(n, i) for i in range(len(called))) for n in nouns.values())
            if self.heeds == NAMES and missing:
                out.append(("lacks", missing))
            links["before"] = max(named or range(len(called)), key=lambda i: ("acts" in h.who[i].seen, "moves" in h.who[i].seen))
        return list(dict.fromkeys(out + [(place, s) for place, i in links.items() for s in h.who[i].seen]))

    # -- Learning --------------------------------------------------------------------
    def _get_used_to(self, h: Happening, seen: Sequence[Sight], nouns: Dict[str, str]) -> None:
        """
        Keep track of what is usual. That the one named first is acting says something only because most
        others are not, so links to nouns are compared with anybody who takes part. That someone named is
        not there is compared with what the brain saw last, which this sentence was not about.
        """
        self.happenings += 1
        there = np.zeros(len(self.usual))
        there[[self.sights[s] for s in seen]] = 1.0
        elsewhere = self._sights_of(self.last_seen, nouns) if self.last_seen is not None else []
        for s, i in self.sights.items():
            if s[0] == "lacks":
                there[i] = s in elsewhere
            elif s[0] not in ANYWHERE:
                there[i] = sum(s[1] in p.seen for p in h.who) / len(h.who)
        self.usual += (there - self.usual) / min(self.happenings, self.MEMORY)

    def _remember(self, cues: Sequence[Hashable], seen: Sequence[Sight]) -> None:
        there = np.zeros(len(self.usual))
        there[[self.sights[s] for s in seen]] = 1.0
        for c in cues:
            i = self.cues[c]
            self.heard[i] += 1
            self.often[i] += (there - self.often[i]) / self.heard[i]

    def _make_room(self, cues: Sequence[Hashable], sights: Sequence[Sequence[Sight]]) -> None:
        for c in cues:
            self.cues.setdefault(c, len(self.cues))
        for s in (s for seen in sights for s in seen):
            self.sights.setdefault(s, len(self.sights))
        n_cues, n_sights = self.often.shape
        if len(self.cues) > n_cues or len(self.sights) > n_sights:
            while n_cues < len(self.cues):
                n_cues *= 2
            while n_sights < len(self.sights):
                n_sights *= 2
            self._grow(n_cues, n_sights)

    def _listen(self, words: Sequence[str], verb: Optional[str]) -> Tuple[Dict[str, str], List[Hashable]]:
        verb = verb or self.find_verb(words)
        if verb is None:
            raise ValueError("no word in it could be a verb")
        nouns = self._nouns_around(words, verb)
        return nouns, [("verb", verb), *self._build_of(nouns)]

    def _choose(self, cues: Sequence[Hashable], seen: Sequence[Sequence[Sight]]) -> int:
        return 0 if len(seen) == 1 else int(np.argmax([self._fits(cues, s) for s in seen]))

    def meant(self, words: Sequence[str], happenings: Sequence[Happening]) -> int:
        """Which happening a sentence is about, without learning from it."""
        nouns, cues = self._listen(words, None)
        return self._choose(cues, [self._sights_of(h, nouns) for h in happenings])

    def hear(self, scene: Scene, *, verb: Optional[str] = None) -> int:
        """
        Hear a sentence, decide which happening it is about, and learn from that one. Returns which.
        `verb` tells which word is the verb, as in the first lessons.
        """
        nouns, cues = self._listen(scene.words, verb)
        seen = [self._sights_of(h, nouns) for h in scene.happenings]
        choice = self._choose(cues, seen)
        self._make_room(cues, seen)
        for h, s in zip(scene.happenings, seen):
            self._get_used_to(h, s, nouns)
        self._remember(cues, seen[choice])
        self.last_seen = scene.happenings[choice]
        return choice

    def hear_unseen(self, words: Sequence[str]) -> None:
        """With nothing to see, whatever the build of the sentence brings to mind is taken for the meaning."""
        _, cues = self._listen(words, None)
        nothing = np.zeros((2, len(self.usual)), bool)
        spikes = self._run([c for c in cues if c[0] != "verb"], nothing, 0)[0].spike_counts[self.net.populations["THERE"].slice]
        self._make_room(cues, [])
        self._remember(cues[:1], [s for s, i in self.sights.items() if spikes[i]])

    def first_lessons(self, lessons: Sequence[Tuple[Scene, str]], lr: Tuple[float, float] = (0.10, 0.01)) -> None:
        """Sentences with familiar verbs, and which word the verb is."""
        self.little |= {w for scene, verb in lessons for w in scene.words if w != verb and not self._is_noun(w)}
        for (scene, verb), rate in zip(lessons, np.geomspace(*lr, len(lessons))):
            shape = [self._class(w) for w in scene.words]
            at = [i for i, w in enumerate(scene.words) if w.isalpha() and not self._is_noun(w)]
            # One of the little words is taken for an unheard one, as may happen later
            others = [i for i in at if scene.words[i] != verb]
            ask = [scene.words.index(verb), others[int(self.rng.integers(len(others)))]]
            self.which_is_verb.practise([self._place_cues(shape, i) for i in ask], ["verb", "other"], rate)
            self.hear(scene, verb=verb)

    def brings_to_mind(self, verb: str) -> Dict[Sight, int]:
        """The sights whose neurons fire on hearing the verb, and how often."""
        nothing = np.zeros((2, len(self.usual)), bool)
        spikes = self._run([("verb", verb)], nothing, 0)[0].spike_counts[self.net.populations["THERE"].slice]
        return {s: int(spikes[i]) for s, i in self.sights.items() if spikes[i]}

    # -- Using a verb ------------------------------------------------------------------
    def which(self, verb: str, happenings: Sequence[Happening]) -> int:
        """"Where is somebody gorping ?" No sentence helps here, so links to its nouns do not count."""
        return int(np.argmax([
            self._fits([("verb", verb)], self._sights_of(h, {}), lambda s: s[0] in ANYWHERE) for h in happenings
        ]))

    def who(self, verb: str, h: Happening) -> int:
        """"Who is gorping ?" The one who looks most like those that stood before this verb, and before any."""
        return int(np.argmax([
            self._fits([("verb", verb), ("has", "before")], [("before", s) for s in p.seen], lambda s: s[0] == "before") for p in h.who
        ]))
