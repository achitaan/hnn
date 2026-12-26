"""
Building a sentence from what is meant, one word at a time.

What to say next is decided by a spiking circuit (`Sorter`): every word so far, every part of the
meaning and every pair of the two that matters has a neuron, and each of those reaches every
possible next step. A step is a little word ("the", "is", "but"), an ending ("+s", "+er"), or one
of the things or qualities in mind, whichever they are ("<thing 1>", "<quality 2>"). So a word
learned a minute ago can be said in every kind of sentence, and no sentence is stored anywhere.

It learns by listening. Hearing a sentence while knowing what is meant, it tries to say each next
step itself, and synapses change only where it would have gone wrong. Which words stand for
something in mind it knows from their meaning; which word parts are endings it finds by noticing
that the same few letters follow many different words.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.sorting import Sorter
from neurogenesis.speaking.lessons import spell
from neurogenesis.speaking.meaning import GIVEN, Message
from neurogenesis.transformer.spiking_transformer import _ATTR_TO_IDX

END = "."
Cue = Tuple[Hashable, ...]
MAX_STEPS = 34


class SentenceSorter(Sorter):
    """Many more cues at once than for understanding, and the few that matter most can come to outweigh the rest."""
    THETA = 200.0
    PUSH = 1.0
    MARGIN = 3.0
    START, STRONGEST = 1.0, 20.0
    SILENCE = -400.0
    LAPSES = 0.0
    LEAST = 0.95

    def _evidence(self, items: Sequence[Any], present: Sequence[np.ndarray]) -> Tuple[float, float]:
        n = max(len(ids) for ids in present) + 1
        return self.LEAST * n, 1.5 * n      # synapses start at 1, and most of the best kind's have gained

    def again(self, items: Sequence[Any], allowed: Sequence[FrozenSet[str]]) -> List[Tuple[Optional[str], float]]:
        """When nothing comes to mind: listen to weaker evidence too."""
        self.LEAST = 0.2
        try:
            return self.sort(items, allowed)
        finally:
            del self.LEAST


class Speaker:
    LR = (0.4, 0.04)      # from the first lesson to the last
    UNFAMILIAR = 0.15       # how often a thing is treated as one never talked about, to practise for new words
    TOGETHER = 4            # sentences practised between changes

    def __init__(self, evokes: Callable[[str], Optional[str]], seed: int = 0, use_cpp: bool = True):
        """`evokes`: the quality a word calls to mind, or None (see `narrator.learn_to_speak`)."""
        self.evokes, self.seed, self.use_cpp = evokes, seed, use_cpp
        self.endings: Tuple[str, ...] = ()
        self.word_for: Dict[str, str] = {}      # quality -> the word usually heard for it
        self.next: Optional[SentenceSorter] = None
        self.familiar: Set[str] = set()         # words for things that came up in lessons
        self.rng = np.random.default_rng(seed + 5)
        self._cache: Dict[str, Tuple[str, ...]] = {}
        self._stems: Set[str] = set()
        self._heard_for: Dict[str, Counter] = {q: Counter() for q in _ATTR_TO_IDX}

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Speaker":
        return self      # it does not change by speaking, so copies of a brain in conversation can share it

    # -- Hearing ------------------------------------------------------------------
    def _find_endings(self, words: Set[str], known: Set[str], least: int = 5) -> None:
        """Letters that follow many different words are an ending."""
        follows: Dict[str, Set[str]] = {}
        stems = [w for w in words | known if len(w) > 2]
        for w in words - known:
            for stem in stems:
                if stem != w and w[:2] == stem[:2] and len(w) - len(stem) <= 3:
                    for k in (1, 2, 3):
                        if spell(stem, w[-k:]) == w:
                            follows.setdefault(w[-k:], set()).add(stem)
                            break
        self.endings = tuple(sorted((e for e, of in follows.items() if len(of) >= least), key=lambda e: -len(follows[e])))
        self._stems = set(stems)

    def _take_apart(self, word: str, known: Set[str]) -> Tuple[str, ...]:
        """The word, or its stem and ending."""
        if word not in self._cache:
            self._cache[word] = (word,)
            if word not in known:
                for e in self.endings:
                    # Of several stems that would fit, the shortest leaves nothing unexplained
                    fits = sorted((s for s in self._stems if s != word and s[:2] == word[:2] and spell(s, e) == word), key=lambda s: (len(s), s))
                    if fits:
                        self._cache[word] = (fits[0], f"+{e}")
                        break
        return self._cache[word]

    def in_steps(self, m: Message, sentence: str, known: Set[str]) -> List[str]:
        """The sentence as steps, with what is in mind in place of the words for it."""
        qualities = m.qualities
        out: List[str] = []
        for word in sentence.split():
            for part in self._take_apart(word, known):
                quality = self.evokes(part) if not part.startswith("+") else None
                thing = next((i for i, t in enumerate(m.things) if t.word == part), None)
                if thing is not None:
                    out.append(f"<thing {thing}>")
                elif quality in qualities:
                    out.append(f"<quality {qualities.index(quality)}>")
                    self._heard_for[quality][part] += 1
                else:
                    out.append(part)
        return out

    # -- What there is to go by --------------------------------------------------------
    def _meant(self, m: Message, unfamiliar: Sequence[str] = ()) -> Tuple[Any, ...]:
        """The meaning, taken apart: its features, those of each fact, what the words for things and qualities are like."""
        kinds = tuple(f.kind for f in m.facts)
        whole: List[Cue] = [("kinds", *kinds), ("reply", m.reply), ("tie", m.tie)]
        facts, roles = [], []
        for i, f in enumerate(m.facts):
            t = m.things[f.about]
            whole += [("way", i, f.way), ("no", i, f.no), ("before", i, f.before)]
            facts.append([
                ("kind", f.kind), ("no", f.no), ("before", f.before), ("way", f.way), ("way, before", f.way, f.before),
                ("many", t.count > 1), ("how", t.how, t.count > 1), ("beside", f.other is not None), ("qualities", len(f.qualities)),
                ("verb", f.way, f.no, f.before, t.count > 1, m.tie == "same"),
            ])
            about = {f"<thing {k}>" for k in (f.about, f.other) if k is not None}
            roles.append(about | {f"<quality {m.qualities.index(q)}>" for q in f.qualities})
        words = [(f"<thing {i}>", [
            ("how", t.how, t.count > 1), ("count", t.how, t.count), ("word", t.how, t.count > 1, t.word if t.word in self.familiar and t.word not in unfamiliar else "<new>"), ("sound", t.how, t.count > 1, t.word[0] in "aeiou"),
        ]) for i, t in enumerate(m.things)]
        words += [(f"<quality {i}>", [("quality", q), ("quality sound", self.word_for.get(q, q)[0] in "aeiou")]) for i, q in enumerate(m.qualities)]
        return whole, facts, roles, words, [t.count > 1 for t in m.things]

    def _cues(self, meant: Tuple[Any, ...], so_far: Sequence[str]) -> List[Cue]:
        whole, facts, roles, words, many = meant
        framed = ["<start>", "<start>", *so_far]
        two, one = (s if s[:2] not in ("<t", "<q") else s[:-3] + ">" for s in framed[-2:])
        said = {s for s in so_far if s.startswith("<")}
        left = [role for role, _ in words if role not in said]
        kinds = whole[0]
        # What is being put into words now: the first fact with something still unsaid
        now = next((i for i, r in enumerate(roles) if not r <= said), len(facts) - 1)
        state = (now, tuple(left))
        due = tuple(r for r in left if r in roles[now])
        last = next((s for s in reversed(so_far) if s.startswith("<t")), None)
        cues: List[Cue] = [
            ("1", one), ("2", two, one), ("left", one, tuple(left)), ("left, kinds", one, kinds, tuple(left)),
            ("due", one, due), ("said last", one, last is not None and many[int(last[-2])]),
            ("little words", one, tuple(sorted({s for s in so_far if s[0] not in "<+"}))),
        ]
        cues += [("ago", one, s) for s in sorted({s for s in so_far[:-1] if s[0] != "<"})]
        for f in facts[now]:
            if one == "<thing>" and f[0] in ("many", "how", "verb"):
                f = (*f, many[int(last[-2])])     # whether to say "+s" depends on this thing, whatever the sentence is about
            cues += [("0 fact", f), ("1 fact", one, f)]
        for p in whole:
            cues += [("1 whole", one, p), ("state", one, state, p)]
        for role, like in words:
            if role in left[:1] or role == next((r for r in left if r[1] == "q"), None):   # the next thing and the next quality
                cues += [c for w in like for c in (("0 word", w), ("1 word", one, w))]
        return cues

    # -- Learning -----------------------------------------------------------------------
    def learn(self, lessons: Sequence[Tuple[Message, str]], known: Set[str]) -> float:
        """Listen to what is said about what is meant. `known`: words for things. Returns the share of last steps it got right."""
        known = set(known) | set(_ATTR_TO_IDX)
        self._find_endings({w for _, s in lessons for w in s.split()}, known)
        self._cache.clear()
        heard = [(m, self.in_steps(m, s, known)) for m, s in lessons]
        self.familiar = {t.word for m, _ in lessons for t in m.things}
        self.word_for = {q: c.most_common(1)[0][0] for q, c in self._heard_for.items() if c}
        kinds = sorted({s for _, steps in heard for s in steps})
        self.next = SentenceSorter(kinds, self.seed + 4, n_cues=16384, use_cpp=self.use_cpp)
        groups = [heard[i:i + self.TOGETHER] for i in range(0, len(heard), self.TOGETHER)]
        slips = total = 0
        for k, (group, lr) in enumerate(zip(groups, np.geomspace(*self.LR, len(groups)))):
            items, right = [], []
            for m, steps in group:
                meant = self._meant(m, [t.word for t in m.things if self.rng.random() < self.UNFAMILIAR])
                items += [self._cues(meant, steps[:i]) for i in range(len(steps))]
                right += steps
            wrong = self.next.practise(items, right, lr)
            if k >= 0.9 * len(groups):
                slips, total = slips + wrong, total + len(right)
        return 1.0 - slips / max(1, total)

    # -- Speaking ---------------------------------------------------------------------
    def say_all(self, messages: Sequence[Message]) -> List[str]:
        """Say each of these, one word at a time."""
        assert self.next is not None, "it has not learned to speak yet"
        steps: List[List[str]] = [[] for _ in messages]
        meant = [self._meant(m) for m in messages]
        # What is not in mind cannot be said
        can = [
            frozenset(k for k in self.next.kinds if not k.startswith("<")
                      or int(k[-2]) < len(m.things if k.startswith("<thing") else m.qualities)) for m in messages
        ]
        must = [
            {f"<quality {i}>" for i in range(len(m.qualities))} | {f"<thing {i}>" for i, t in enumerate(m.things) if t.how != GIVEN}
            for m in messages
        ]
        open_ = list(range(len(messages)))
        for _ in range(MAX_STEPS):
            if not open_:
                break
            # Nor is it done while something in mind is unsaid ("it" will do for what was talked about just now)
            may = [can[i] - {END} if must[i] - set(steps[i]) else can[i] for i in open_]
            # Nor does it say the same two steps twice over ("look at look at")
            may = [m - {steps[i][-2]} if len(steps[i]) >= 3 and steps[i][-3] == steps[i][-1] else m for m, i in zip(may, open_)]
            chosen = self.next.sort([self._cues(meant[i], steps[i]) for i in open_], may)
            # When nothing comes to mind, it tries harder, at something it has not said yet
            stuck = [j for j, (step, _) in enumerate(chosen) if step is None]
            if stuck:
                fresh = [may[j] - {s for s in steps[open_[j]] if not s.startswith("+")} for j in stuck]
                for j, again in zip(stuck, self.next.again([self._cues(meant[open_[j]], steps[open_[j]]) for j in stuck], fresh)):
                    chosen[j] = again
            for i, (step, _) in zip(open_, chosen):
                steps[i].append(step or END)
            open_ = [i for i in open_ if steps[i][-1] != END]
        return [self._words(m, s) for m, s in zip(messages, steps)]

    def say(self, m: Message) -> str:
        return self.say_all([m])[0]

    def _words(self, m: Message, steps: Sequence[str]) -> str:
        out: List[str] = []
        for s in steps:
            if s.startswith("+") and out:
                out[-1] = spell(out[-1], s[1:])
            elif s.startswith("<thing"):
                out.append(m.things[int(s[-2])].word)
            elif s.startswith("<quality"):
                q = m.qualities[int(s[-2])]
                out.append(self.word_for.get(q, q))
            else:
                out.append(s)
        return " ".join(out)

    # -- Saving ---------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        assert self.next is not None
        np.savez_compressed(path, weights=self.next.net.syn_weight, meta_json=json.dumps({
            "seed": self.seed, "kinds": self.next.kinds, "word_for": self.word_for, "endings": self.endings, "familiar": sorted(self.familiar),
            "state": {"growths": self.next.growths, "cues": [repr(c) for c in self.next.cues]},
        }))

    @classmethod
    def load(cls, path: str | Path, evokes: Callable[[str], Optional[str]], use_cpp: bool = True) -> "Speaker":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        out = cls(evokes, meta["seed"], use_cpp)
        out.word_for, out.endings = meta["word_for"], tuple(meta["endings"])
        out.familiar = set(meta["familiar"])
        first = meta["state"]["growths"][0]
        out.next = SentenceSorter(meta["kinds"], out.seed + 4, n_cues=first, use_cpp=use_cpp)
        out.next.restore({"growths": meta["state"]["growths"], "cues": [ast.literal_eval(c) for c in meta["state"]["cues"]]}, data["weights"])
        return out
