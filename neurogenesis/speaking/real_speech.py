"""
Learning to build sentences from real speech to children, instead of from a grammar written for it.

Recorded speech comes without meanings. So the brain takes what an utterance means to be what is
left of it once word order and little words are gone (`Reader`): the words that stand for
something ("ball", "red", "throw", "you", "and"), each with what its form says (several, "-ing",
before), whether it is the one the sentence is about, which part of the sentence it belongs to,
and for each part whether it says "not", is about before and says something whole. From that, in
no order, it learns to say the utterance again, one word at a time (`RealSpeaker`), with the same
spiking circuit and the same learning as `Speaker`.

What a word stands for comes from the kinds of words that `WordKinds` (PR 24) found by listening:
kinds heard after "the" and "a" and at the end are things, kinds heard after "very" or "is" are
qualities, kinds heard after "to" or "you" are acts. Those statistics, the list of little words,
the four endings and their spelling are fixed rules; everything about order, little words and
agreement is learned. The commonest words are steps of their own; others are said through their
kind ("<kind 28> fell"), so a word heard once can be said wherever its kind can.

To say what it means about a scene, the meaning is put in the same form: `GrownUp` from the lessons
says it in words and `Reader` takes the words apart again, so only the words that stand for
something and the features above carry over, never the order or the little words.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.language.childes import _MARKS, _PAUSES, _file, split_word, tagged_speech
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.speaking.speaker import SentenceSorter

END = "."
LITTLE = frozenset(", the a an is 's are 're am 'm was were be been do does did to of n't not".split())
JOIN = frozenset("and but when that because if so".split())
FINITE = frozenset("is 's are 're am 'm was were do does did can will 'll would could".split())
PERSONS = {
    "me": "i me my mine", "you": "you your yours", "he": "he him his", "she": "she her hers",
    "it": "it its", "they": "they them their", "we": "we us our",
}
PERSON = {form: who for who, forms in PERSONS.items() for form in forms.split()}
FORMS = {**{who: tuple(forms.split()) for who, forms in PERSONS.items()}, **{j: (j,) for j in JOIN}}
ENDINGS = {"many": "s", "ing": "ing", "before": "ed", "more": "er"}
NOT = ("not", "n't")
Utterance = Tuple[Tuple[str, ...], bool]      # the words, and whether it was asked


def spell(stem: str, ending: str) -> str:
    """How a word with an ending is written."""
    vowels = "aeiou"
    if ending == "s":
        return stem[:-1] + "ies" if stem.endswith("y") and stem[-2] not in vowels else stem + ("es" if re.search("(s|x|z|ch|sh)$", stem) else "s")
    if stem.endswith("e") and not stem.endswith("ee"):
        return stem + "d" if ending == "ed" else stem[:-1] + ending
    if ending != "ing" and stem.endswith("y") and stem[-2] not in vowels:
        return stem[:-1] + "i" + ending
    if len(stem) > 2 and stem[-1] not in vowels + "wxy" and stem[-2] in vowels and stem[-3] not in vowels and len(re.findall("[aeiou]+", stem)) == 1:
        return stem + stem[-1] + ending
    return stem + ending


def heard_speech() -> List[Utterance]:
    """AO-CHILDES as heard, youngest children first, with what was asked; tagged test speech left out as in `childes`."""
    tested = {tuple(w for w, _ in u) for split in ("dev", "test") for u in tagged_speech(split) if len(u) >= 4}
    out: List[Utterance] = []
    for line in _file("aochildes.txt").read_text(encoding="utf-8").splitlines():
        words: List[str] = []
        for token in (*line.lower().split(), "."):
            if token in _PAUSES:
                if words and tuple(words) not in tested:
                    out.append((tuple(words), token == "?"))
                words = []
            elif token not in _MARKS:
                words.extend(split_word(token))
    return out


def plain(words: Sequence[str]) -> List[str]:
    """Short forms written out, to compare two sentences: "it 's" is "it is"."""
    return [{"'s": "is", "'re": "are", "'m": "am", "n't": "not"}.get(w, w) for w in words]


# -- What an utterance means ------------------------------------------------------------
@dataclass(frozen=True)
class Item:
    symbol: str                 # the step that says it: the word itself, or its kind
    word: str
    form: Optional[str]         # "many", "ing", "before", "more"
    how: Optional[str]          # "new" or "known", from "a" or "the"
    role: str                   # "who" (what it is about), "other", "on" (said of the next thing), "of", "join"
    thing: Optional[bool]       # None for persons and joining words
    part: int


@dataclass(frozen=True)
class Meaning:
    items: Tuple[Item, ...]
    no: FrozenSet[int] = frozenset()           # parts that say "not"
    before: FrozenSet[int] = frozenset()
    whole: FrozenSet[int] = frozenset()        # parts that say something, rather than name it
    asks: bool = False
    parts: int = 1


class Reader:
    """What an utterance means, by fixed rules on the kinds of words found by listening."""

    def __init__(self, kinds: WordKinds, utterances: Sequence[Utterance], own: int = 100):
        self.kinds = kinds
        heard = [u for u, _ in utterances[::3]]
        total, after = Counter(), {k: Counter() for k in ("the", "to", "very", "end")}
        for u in heard:
            for j, w in enumerate(u):
                k = kinds.kind_of.get(w)
                total[k] += 1
                before = u[j - 1] if j else None
                for name, words in (("the", ("the", "a", "your", "my", "some", "this")), ("to", ("to", "n't", "you", "i", "we", "they", "can", "will")),
                                    ("very", ("very", "so", "too", "really", "is", "are", "was", "'s", "'re"))):
                    after[name][k] += before in words
                after["end"][k] += j == len(u) - 1
        share = {name: {k: c[k] / max(1, total[k]) for k in total} for name, c in after.items()}
        ks = [k for k in total if k is not None]
        self.things = {k for k in ks if share["the"][k] > share["to"][k] and share["very"][k] < 0.1 and share["end"][k] >= 0.3}
        self.qualities = {k for k in ks if k not in self.things and share["to"][k] < 0.05 and (share["very"][k] >= 0.1 or share["the"][k] >= 0.1)}
        self.acts = {k for k in ks if share["to"][k] >= 0.1 and k not in self.things}
        counts = Counter(w for u in heard for w in u)
        self.parts: Dict[str, Tuple[str, str]] = {}
        for stem in [w for w in kinds.kind_of if len(w) > 1 and counts[w] >= 2 and w not in LITTLE and w not in PERSON]:
            for form, ending in ENDINGS.items():
                w = spell(stem, ending)
                if w != stem and w in kinds.kind_of and w not in self.parts and w not in LITTLE and w not in JOIN and len(stem) > 2 and self._alike(w, stem):
                    self.parts[w] = (stem, form)
        stems = Counter()
        for w, n in counts.items():
            if w not in LITTLE and w not in PERSON and w not in JOIN:
                stems[self.parts.get(w, (w,))[0]] += n
        self.own = {w for w, _ in stems.most_common(own)}
        self._looked: Set[str] = set()
        self.counts = counts

    def _alike(self, word: str, stem: str) -> bool:
        """A word with an ending is a thing if its stem is, where both are known well ("news" is not "new" + "s")."""
        if word not in self.kinds.kind_of or stem not in self.kinds.kind_of:
            return True
        return (self.kinds.kind_of[word] in self.things) == (self.kinds.kind_of[stem] in self.things)

    def kind(self, word: str) -> Optional[int]:
        if word not in self.parts and word not in self._looked and word not in LITTLE and word not in JOIN and word not in PERSON:
            self._looked.add(word)
            for form, ending in ENDINGS.items():      # a word heard rarely may be a known one with an ending
                for cut in (1, 2, 3):
                    stem = word[:-cut]
                    for s in (stem, stem + "e", stem[:-1] + "y" if stem.endswith("i") else stem):
                        if len(s) > 2 and s != word and self.counts[s] >= 2 and spell(s, ending) == word and self.kinds.kind(s) is not None and self._alike(word, s):
                            self.parts[word] = (s, form)
                            return self.kinds.kind_of[s]
        k = self.kinds.kind(word)
        if k is None and word not in self.parts:
            for form, ending in ENDINGS.items():
                stem = next((s for s in sorted(self.kinds.kind_of) if s[:2] == word[:2] and s != word and spell(s, ending) == word), None)
                if stem is not None:
                    self.parts[word] = (stem, form)
                    return self.kinds.kind_of[stem]
        return k

    def symbol(self, stem: str) -> str:
        return stem if stem in self.own else f"<kind {self.kind(stem)}>"

    def steps_of(self, words: Sequence[str]) -> List[str]:
        """All steps an utterance could take, for knowing what there is to say."""
        return [s for _, steps in [self.read(tuple(words))] for s, _ in steps]

    def read(self, words: Sequence[str], asks: bool = False) -> Tuple[Meaning, List[Tuple[str, Optional[int]]]]:
        """The meaning, and the utterance as steps, each with the item it says."""
        items: List[Item] = []
        steps: List[Tuple[str, Optional[int]]] = []
        no, before, whole = set(), set(), set()
        part, said_who, acted, how = 0, False, False, None
        for j, w in enumerate(words):
            if w in JOIN and items:
                part, said_who, acted = part + 1, False, False
            if w in JOIN:
                items.append(Item(w, w, None, None, "join", None, part))
                steps.append((w, len(items) - 1))
                continue
            if w in FINITE:
                whole.add(part)
            if w in LITTLE:
                steps.append((w, None))
                no |= {part} if w in NOT else set()
                before |= {part} if w in ("was", "were", "did") else set()
                how = {"the": "known", "a": "new", "an": "new"}.get(w, how)
                continue
            if w in PERSON:
                role = "other" if said_who or acted else "who"
                said_who = said_who or role == "who"
                items.append(Item(PERSON[w], w, None, None, role, None, part))
                steps.append((w, len(items) - 1))
                continue
            k = self.kind(w)
            stem, form = self.parts.get(w, (w, None))
            k = self.kind(stem) if stem != w else k
            thing = k in self.things
            agrees = form == "many" and not thing
            form = None if agrees else form
            before |= {part} if form == "before" else set()
            if thing:
                role = "other" if said_who or acted else "who"
                said_who = said_who or role == "who"
            else:
                after = words[j + 1] if j + 1 < len(words) else None
                role = "on" if after is not None and after not in LITTLE and self.kind(after) in self.things else "of"
                acted = acted or k not in self.qualities
                if k in self.acts:
                    whole.add(part)
            items.append(Item(self.symbol(stem), stem, form, how if thing else None, role, thing, part))
            how = None if thing else how
            steps.append((items[-1].symbol, len(items) - 1))
            if form or agrees:
                steps.append(("+" + ENDINGS[form or "many"], None))
        return Meaning(tuple(items), frozenset(no), frozenset(before), frozenset(whole), asks, part + 1), steps


def may_follow(m: Meaning, done: Sequence[Tuple[str, Optional[int]]], kinds: Set[str]) -> FrozenSet[str]:
    """What can come next: little words, what is left to say, the ending its form needs, and an end once all is said."""
    it = m.items
    if done and done[-1][1] is not None and it[done[-1][1]].form:
        return frozenset({"+" + ENDINGS[it[done[-1][1]].form]})
    # Whether a word for something done takes "-s" is not part of the meaning: it agrees, and that is learned
    agrees = {"+s"} if done and done[-1][1] is not None and it[done[-1][1]].thing is False else set()
    said = {i for _, i in done if i is not None}
    nots = sum(s in NOT for s, _ in done)
    so_far = [x for x, _ in done]
    # Little words go with what is said: none twice in a row, nor the same two again ("a be a be")
    out = {w for w in LITTLE if (w not in NOT or nots < len(m.no)) and so_far[-1:] != [w] and not (len(so_far) >= 3 and so_far[-3] == so_far[-1] and so_far[-2] == w) and so_far.count(w) < 3}
    unsaid = False
    def ways(i: int) -> Set[str]:
        return (set(FORMS[it[i].symbol]) if it[i].thing is None else {it[i].symbol}) & kinds
    # One part of the sentence after another: so each quality is said with what it belongs to
    now = min((it[i].part for i in range(len(it)) if i not in said and ways(i)), default=None)
    # A part starts with the word that joins it on ("but", "when"), as the parts were heard
    joining = [i for i in range(len(it)) if i not in said and it[i].part == now and it[i].role == "join" and ways(i)]
    for i in joining[:1] or range(len(it)):
        if i not in said and it[i].part == now:      # what it has no word for it cannot say
            out |= ways(i)
            unsaid = True
    if not unsaid and done and nots >= len(m.no):
        out.add(END)
    return frozenset((out | agrees) & kinds)


# -- Saying it --------------------------------------------------------------------------
class RealSpeaker:
    LR = (0.6, 0.04)
    TOGETHER = 4
    HEARD = 10         # times a cue must have come up before it gets a neuron of its own
    MAX_STEPS = 24

    def __init__(self, reader: Reader, seed: int = 0, use_cpp: bool = True):
        self.reader, self.seed, self.use_cpp = reader, seed, use_cpp
        self.rng = np.random.default_rng(seed + 6)
        self.next: Optional[SentenceSorter] = None
        self._seen: Counter = Counter()

    # -- What there is to go by --------------------------------------------------------
    @staticmethod
    def _cues(m: Meaning, done: Sequence[Tuple[str, Optional[int]]], topic: Optional[str]) -> List[Cue]:
        it = m.items
        said = {i for _, i in done if i is not None}
        framed = ["<start>", "<start>", "<start>", *(s for s, _ in done)]
        three, two, one = framed[-3:]
        left = [i for i in range(len(it)) if i not in said]
        now = min((it[i].part for i in left), default=m.parts)
        later = any(it[i].part != now for i in left)
        left = [i for i in left if it[i].part == now]
        unsaid = sorted({it[i].symbol for i in left})
        last = next((i for _, i in reversed(done) if i is not None), None)
        first = next((i for _, i in done if i is not None), None)
        nots = sum(s in NOT for s, _ in done)
        state = (now in m.whole, now in m.no, now in m.before, m.asks)
        features = [("whole", state[0]), ("no", state[1], nots), ("before", state[2]), ("asks", m.asks),
                    ("ing", any(x.form == "ing" for x in it)), ("left", min(len(left), 4)), ("part", now, m.parts), ("later", later)]
        little = tuple(s for s, i in done if i is None and s[0] != "+")
        cues: List[Cue] = [
            ("1", one), ("3", three, two, one), ("state", one, *state), ("state 2", two, one, *state),
            ("little", one, little[-2:]), ("so far", tuple(s for s, _ in done)),
            ("word", one, it[last].word if last is not None else "<start>"), ("form", one, (it[last].form, it[last].how, it[last].role) if last is not None else ()),
        ]
        cues += [("0 f", f) for f in features] + [("1 f", one, f) for f in features]
        cues += [("0 u", u) for u in unsaid] + [("1 u", one, u) for u in unsaid]
        cues += [("U", tuple(unsaid)), ("1 U", one, tuple(unsaid))]
        # "a" or "an" goes by the sound of the word that comes after it
        sounds = tuple(sorted({it[i].word[0] in "aeiou" for i in left if it[i].thing is not None and (it[i].how == "new" or it[i].role == "on")}))
        cues.append(("sound", one, sounds))
        cues += [("ago", one, s) for s in sorted({s for s, _ in done[:-1]})]
        if last is not None:
            cues.append(("last", one, it[last].symbol, it[last].form))
        if first is not None:
            cues.append(("first", one, it[first].symbol, it[first].form))
        for i in left:
            x = it[i]
            marks = (x.form, x.how, x.role)
            cues += [("item", x.symbol, marks), ("1 item", one, x.symbol, marks), ("w", x.word), ("1 w", one, x.word)]
            cues += [c for mark in marks if mark for c in (("mark", mark), ("1 mark", one, mark))]
        cues += [("topic", topic), ("1 topic", one, topic, topic not in {s for s, _ in done})]
        return list(dict.fromkeys(cues))

    @staticmethod
    def topic(m: Meaning, steps: Sequence[Tuple[str, Optional[int]]]) -> Optional[str]:
        """What it is about: the first thing or person said, which the speaker knows before speaking."""
        return next((m.items[i].symbol for _, i in steps if i is not None and m.items[i].thing is not False), None)

    def _may(self, m: Meaning, done: Sequence[Tuple[str, Optional[int]]]) -> FrozenSet[str]:
        return may_follow(m, done, set(self.next.kinds))


    @staticmethod
    def _which(m: Meaning, done: Sequence[Tuple[str, Optional[int]]], step: str) -> Optional[int]:
        said = {i for _, i in done if i is not None}
        fits = [i for i, x in enumerate(m.items) if i not in said and (x.symbol == step or (x.thing is None and step in FORMS[x.symbol]))]
        return min(fits, key=lambda i: m.items[i].part) if fits else None      # the part being said now

    def _shuffled(self, m: Meaning, steps: List[Tuple[str, Optional[int]]]) -> Tuple[Meaning, List[Tuple[str, Optional[int]]]]:
        """What is meant comes in no order."""
        order = self.rng.permutation(len(m.items))
        where = np.argsort(order)
        return replace(m, items=tuple(m.items[i] for i in order)), [(s, None if i is None else int(where[i])) for s, i in steps]

    # -- Learning ------------------------------------------------------------------------
    def learn(self, utterances: Sequence[Utterance]) -> float:
        """Hear these, knowing what they mean, and practise saying each next step. Returns the share right at the end."""
        heard = [self._shuffled(*self.reader.read(u, asks)) for u, asks in utterances]
        kinds = sorted({s for _, steps in heard for s, _ in steps} | {END} | LITTLE
                       | {f for x in FORMS.values() for f in x} | {"+" + e for e in ENDINGS.values()})
        # As many cue neurons as will be needed, so that the circuit need not grow (which takes a lot of memory)
        will = Counter(c for m, steps in heard for k in range(len(steps) + 1) for c in self._cues(m, steps[:k], self.topic(m, steps)))
        self.next = SentenceSorter(kinds, self.seed + 4, n_cues=sum(n >= self.HEARD for n in will.values()) + 1024, use_cpp=self.use_cpp)
        del will
        groups = [heard[i:i + self.TOGETHER] for i in range(0, len(heard), self.TOGETHER)]
        slips = total = 0
        for g, (group, lr) in enumerate(zip(groups, np.geomspace(*self.LR, len(groups)))):
            items, right, allowed = [], [], []
            for m, steps in group:
                topic = self.topic(m, steps)
                for k, (step, _) in enumerate([*steps, (END, None)]):
                    may = self._may(m, steps[:k])
                    if step not in may:
                        break          # it cannot say this from what it takes the meaning to be
                    cues = self._cues(m, steps[:k], topic)
                    self._seen.update(cues)
                    items.append([c for c in cues if self._seen[c] >= self.HEARD])
                    right.append(step)
                    allowed.append(may)
            if items:
                wrong = self.next.practise(items, right, lr, allowed)
                if g >= 0.9 * len(groups):
                    slips, total = slips + wrong, total + len(right)
        return 1.0 - slips / max(1, total)

    # -- Speaking ------------------------------------------------------------------------
    def say_all(self, meanings: Sequence[Meaning], topics: Sequence[Optional[str]]) -> List[List[str]]:
        """Say each of these, one step at a time; returns the words."""
        assert self.next is not None, "it has not learned to speak yet"
        done: List[List[Tuple[str, Optional[int]]]] = [[] for _ in meanings]
        open_ = list(range(len(meanings)))
        for _ in range(self.MAX_STEPS):
            if not open_:
                break
            may = [self._may(meanings[i], done[i]) for i in open_]
            chosen = self.next.sort([self._cues(meanings[i], done[i], topics[i]) for i in open_], may)
            stuck = [j for j, (step, _) in enumerate(chosen) if step is None]
            if stuck:
                for j, again in zip(stuck, self.next.again([self._cues(meanings[open_[j]], done[open_[j]], topics[open_[j]]) for j in stuck], [may[j] for j in stuck])):
                    chosen[j] = again
            for i, (step, _) in zip(open_, chosen):
                step = step or END
                done[i].append((step, self._which(meanings[i], done[i], step)))
            open_ = [i for i in open_ if done[i][-1][0] != END]
        return [self.words(m, d) for m, d in zip(meanings, done)]

    @staticmethod
    def words(m: Meaning, done: Sequence[Tuple[str, Optional[int]]]) -> List[str]:
        out: List[str] = []
        for step, i in done:
            if step == END:
                break
            if step.startswith("+") and out:
                out[-1] = spell(out[-1], step[1:])
            else:
                out.append(m.items[i].word if i is not None and m.items[i].thing is not None else step)
        return out

    def say_again(self, utterances: Sequence[Utterance]) -> List[List[str]]:
        """Say each utterance from its meaning alone."""
        read = [self._shuffled(*self.reader.read(u, asks)) for u, asks in utterances]
        return self.say_all([m for m, _ in read], [self.topic(m, s) for m, s in read])


Cue = Tuple[Hashable, ...]
