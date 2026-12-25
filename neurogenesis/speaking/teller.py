"""
Saying several things in one sentence, one word at a time.

`Speaker` learns whole sentences about one or two facts: what it goes by takes in everything that is meant at
once, so three facts are something altogether new to it. `Teller` attends to one part of an account at a time and
goes by what bears on that part: what is still unsaid of it, how it hangs together with the part before, and whether
the thing it is about was mentioned already. Joining a fifth part to a fourth is then no different from
joining a second to a first, and it can say longer sentences than any it has heard.

The next step is chosen by a spiking circuit (`StepSorter`): a little word ("the", "because", ","), or the part's
subject, verb, quality or object, whatever word that is. After each of those, a second small circuit chooses the
form ("+many", "+before"), and `WordForms` knows how that sounds ("bit").

Learned by listening to accounts being told: order, little words, joining words, commas, agreement, tense, when
"it" will do, when to leave out who it is about, and which words are forms of which ("bit" is only ever heard
when biting is meant). Fixed by hand: that parts are said in turn, that nothing meant may be left out, which words can
point back at things (`POINTING`), and the kinds of cues.
"""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, Hashable, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.speaking.account import AS_OBJECT, ME, SETTING, YOU, Account, Clause, early_quality, may_drop, points_back
from neurogenesis.speaking.lessons import spell
from neurogenesis.speaking.meaning import ADVICE, BE, DO, GIVEN, GONE, HERE, KNOWN, MORE, NAME, NEW
from neurogenesis.speaking.speaker import SentenceSorter
from neurogenesis.word_forms.word_forms import Example, WordForms

END = "."
WHO, ALSO, VERB, QUALITY, WHAT, EARLY = ROLES = ("<who>", "<also>", "<verb>", "<quality>", "<what>", "<early>")
FORMS = ("+0", "+many", "+now", "+before", "+more")
USUAL = {"+many": "s", "+now": "s", "+before": "ed", "+more": "er"}
POINTING = frozenset({"it", "they", "he", "she", *AS_OBJECT.values(), ME, YOU})
Cue = Tuple[Hashable, ...]


class StepSorter(SentenceSorter):
    """
    A `SentenceSorter` that does not depend on what else is decided at the same time. That one starts pushing from the
    evidence that the item with the most cues could have; alone, an item with few but strong cues has more than that from
    the start, and then all kinds fire at once.
    """
    MOST = 200.0         # more evidence than any kind ever has

    def _evidence(self, items: Sequence[Any], present: Sequence[np.ndarray]) -> Tuple[float, float]:
        return self.LEAST * min(len(ids) for ids in present), max(self.MOST, 1.5 * max(len(ids) for ids in present))


class _Saying:
    """An account on its way into words: which part it is at, and what of that part has been said."""

    def __init__(self, a: Account):
        self.a = a
        self.steps: List[str] = []
        self.words: List[Tuple[str, str]] = []             # (word, form)
        self.mentioned = [i for i, t in enumerate(a.things) if t.how == GIVEN]
        self.subject: Optional[Tuple[Any, ...]] = None     # who the last part was about
        self.before: Optional[Clause] = None
        self.opened: Optional[str] = None                  # how the last part began, if it set the scene
        self.k = 0
        self.ahead = 0                                     # qualities of the next part that were said early
        self.due: Optional[str] = a.reply                  # what it answers
        self._enter()

    def _enter(self) -> None:
        self.local: List[str] = []
        self.who = self.verb = self.what = False
        self.also, self.n = 0, self.ahead
        self.ahead = 0
        self.waits: Optional[str] = None                   # the role whose form is to be chosen

    @property
    def c(self) -> Optional[Clause]:
        return self.a.clauses[self.k] if self.k < len(self.a.clauses) else None

    @property
    def dropped(self) -> bool:
        """Whether it may go on without saying who this is about."""
        c = self.c
        if self.before is None or self.subject != (c.who, c.also):
            return self.opened == "that" and isinstance(c.who, int) and self.before is not None and self.before.what == c.who and not c.also
        return self.opened == "that" or may_drop(self.before, c)

    def complete(self) -> bool:
        c = self.c
        if c.kind == BE:
            return self.n == len(c.qualities)
        if c.kind == MORE:
            return self.n == 1 and self.what
        if c.kind == HERE:
            return self.who and self.also == len(c.also) and (c.what is None or self.what)
        if c.kind == DO:
            return self.verb and self.what and (self.who or self.dropped)
        if c.kind == ADVICE:
            return self.verb and self.what
        return "gone" in self.local if c.kind == GONE else self.who

    def _go_on(self) -> None:
        while self.c is not None and self.waits is None and self.complete():
            c = self.c
            if self.local:           # otherwise all of it was said early
                self.opened = None if c.link != SETTING else "when" if "when" in self.local else "that" if WHAT in self.local and WHO not in self.local[:self.local.index(WHAT)] and self._what_first else None
                self.before = c
                self.subject = (c.who, c.also) if c.kind in (BE, DO, MORE, GONE) else None
            self.k += 1
            self._enter()

    def _mention(self, i: int) -> None:
        self.mentioned = [*(x for x in self.mentioned if x != i), i]

    def word_of(self, role: str) -> str:
        """The thing, deed or quality that is next in this role."""
        c, things = self.c, self.a.things
        return {
            WHO: lambda: things[c.who].word, ALSO: lambda: things[c.also[self.also]].word, WHAT: lambda: things[c.what].word,
            VERB: lambda: c.does, QUALITY: lambda: c.qualities[self.n], EARLY: lambda: self.a.clauses[self.k + 1].qualities[0],
        }[role]()

    def roles(self) -> Set[str]:
        """What of this part is still to be said."""
        c = self.c
        if c is None:
            return set()
        out = set()
        if isinstance(c.who, int) and not self.who:
            out.add(WHO)
            if self.ahead == 0 and early_quality(self.a.clauses, self.k):
                out.add(EARLY)
        if self.also < len(c.also):
            out.add(ALSO)
        if c.does is not None and not self.verb:
            out.add(VERB)
        if self.n < len(c.qualities) and c.kind in (BE, MORE):
            out.add(QUALITY)
        if c.what is not None and not self.what:
            out.add(WHAT)
        return out

    def take(self, step: str, word: Optional[str] = None) -> None:
        """Say the next step. `word`: for a role, the word used for it."""
        c = self.c
        self.steps.append(step)
        if step in FORMS:
            self.words[-1] = (self.words[-1][0], step)
            self.waits = None
        elif step in ROLES:
            self.words.append((word or self.word_of(step), "+0"))
            if step == WHO:
                self.who = True
                self._mention(c.who)
            elif step == ALSO:
                self._mention(c.also[self.also])
                self.also += 1
            elif step == VERB:
                self.verb = True
            elif step == QUALITY:
                self.n += 1
            elif step == EARLY:
                self.ahead = 1
            else:
                self.what = True
                self._what_first = not self.verb
                self._mention(c.what)
            self.waits = step
            self.local.append(step)
        else:
            self.words.append((step, "+0"))
            self.local.append(step)
            if self.due is not None and step == ",":
                self.due = None
                self._enter()
            elif c is not None and step in POINTING:
                self._point(step)
        self._go_on()

    def _point(self, word: str) -> None:
        """"it", "you": which part of what is meant this says."""
        role = self.would_point(word)
        if role == WHO:
            self.who = True
            if word not in (ME, YOU):
                self._mention(self.c.who)
        elif role == WHAT:
            self.what = True
            self._what_first = False
            self._mention(self.c.what)

    def would_point(self, word: str) -> Optional[str]:
        """Which role that is still to be said such a word would fill here."""
        c, things = self.c, self.a.things
        if word in (ME, YOU):
            return WHO if c.who == word and not self.who and not (c.told and "that" not in self.local) and c.kind != ADVICE else None
        if not self.who and not self.verb and isinstance(c.who, int) and not c.also and c.kind not in (HERE, NAME) and points_back(things[c.who]) == word:
            return WHO
        if (self.verb or c.kind == MORE and self.n) and c.what is not None and not self.what and AS_OBJECT[points_back(things[c.what])] == word:
            return WHAT
        return None

    _what_first = False


class Teller:
    LR = (0.4, 0.04)
    TOGETHER = 4              # sentences practised between changes
    UNFAMILIAR = 0.25         # how often a name is treated as one never talked about, to practise for new ones
    MAX_STEPS = 120
    TIRED = 6.0               # evidence by which a way of saying it that was just used is held back
    STRANDS = 3               # cells for what matters most at one place, so that it can outweigh the many general cues
    ENOUGH = 60               # cells for what is a matter of a single cue
    MATTERS = ("list", "verb", "quality", "vowel", "word", "count", "did")
    OPENS = ("joined", "was")

    def __init__(self, evokes: Callable[[str], Optional[str]], forms: Optional[WordForms] = None, seed: int = 0, use_cpp: bool = True):
        """`evokes`: the quality a word calls to mind, or None. `forms`: how words change, as far as it knows; it learns more here."""
        self.evokes, self.forms, self.seed, self.use_cpp = evokes, forms or WordForms(seed + 9, use_cpp), seed, use_cpp
        self.next: Optional[StepSorter] = None
        self.form: Optional[StepSorter] = None
        self.word_for: Dict[str, str] = {}
        self.familiar: Set[str] = set()
        self.deeds: Set[str] = set()                 # what it heard of somebody doing
        self.form_of: Dict[str, str] = {}            # words that were only ever heard when the same other word was meant
        self.rng = np.random.default_rng(seed + 15)
        self.openers: Set[str] = set()               # little words that were nearly always heard right before a name
        self._said: Dict[Tuple[str, str], str] = {}
        self.ways: Dict[Tuple[Any, ...], FrozenSet[str]] = {}        # places where it heard now this and now that
        self._lately: Dict[Tuple[Any, ...], Optional[str]] = {}      # what it chose last in each place

    def __deepcopy__(self, memo: Dict[int, Any]) -> "Teller":
        return self      # it does not change by speaking

    # -- What there is to go by ---------------------------------------------------------------
    def _name_cues(self, s: _Saying, role: str, i: int, unfamiliar: FrozenSet[str]) -> List[Cue]:
        t, c = s.a.things[i], s.c
        again = i in s.mentioned
        how = "again" if again else KNOWN if t.how == GIVEN else t.how
        back = points_back(t)
        only = again and not any(j != i and points_back(s.a.things[j]) == back for j in s.mentioned)
        word = t.word if t.word in self.familiar and t.word not in unfamiliar else "<new>"
        early = EARLY in s.roles() and s.a.clauses[s.k + 1].qualities[0]
        return [
            ("name", role, how), ("back", role, only, back if again else None), ("same", role, only, s.subject == (i, ()) and not c.also, s.dropped),
            ("count", role, how, t.count), ("word", how, t.count > 1, word if how == NEW else None),
            ("vowel", role, how, t.count > 1, t.word[0] in "aeiou", self.word_for.get(early, early)[0] in "aeiou" if early else None),
        ]

    def _cues(self, s: _Saying, unfamiliar: FrozenSet[str] = frozenset()) -> List[Cue]:
        """For the next word."""
        c, b, cs = s.c, s.before, s.a.clauses
        framed = ["<start>", "<start>", *(x for x in s.steps if x not in FORMS)]
        two, one = framed[-2:]
        local = tuple(s.local)
        features: List[Cue] = []
        if b is not None and not local:         # what may still follow the last part
            features.append(("was", b.kind, b.link, b.before))
            if one == VERB:
                features.append(("did", b.does))
        if s.due is not None:              # first the answer; what comes after has no say in it
            return [("reply", s.due, one, i) for i in range(self.ENOUGH)]
        if c is None:
            features.append(("done",))
        else:
            things = s.a.things
            person = "anyone" if c.kind == ADVICE else c.who if isinstance(c.who, str) else "many" if things[c.who].count > 1 or c.also and c.kind != HERE else "one"
            mode = (c.kind, c.does is not None and c.kind == BE, c.no, c.before)
            left = (*sorted(s.roles()), min(2, len(c.also) - s.also), min(2, len(c.qualities) - s.n))
            first = s.k - 1
            while first > 0 and cs[first].link is None:
                first -= 1
            more = s.k + 1 < len(cs) and cs[s.k + 1].link in (None, SETTING) and c.link != SETTING
            listed = (s.k - first >= 2, more) if c.link in (None, SETTING) else (len(cs) > 2,)
            joined = (b is not None, c.link if c.link != SETTING else None, b is not None and b.link == SETTING, s.opened, *(listed if s.opened is None else ()))
            nxt = cs[s.k + 1] if s.k + 1 < len(cs) else None
            features += [
                ("mode", *mode), ("person", person, *mode), ("left", *left), ("left, kind", c.kind, *left), ("joined", *joined),
                ("link", c.link, s.opened, b is not None), ("told", c.told, b is not None and b.told, "that" in local),
                ("scene", c.link == SETTING, c.what is not None and nxt is not None and nxt.who == c.what and not nxt.also and things[c.what].how == KNOWN and c.what not in s.mentioned),
                ("who", person if isinstance(c.who, str) else "thing", s.who, s.dropped),
            ]
            if s.who and s.also < len(c.also) or s.n and c.kind == BE:
                features.append(("list", s.n > 0, min(2, len(c.qualities) - s.n if s.n else len(c.also) - s.also), one in ROLES))
            if c.kind in (DO, ADVICE):
                features.append(("verb", c.does, s.verb))
            if c.kind == MORE and not s.n:
                features.append(("quality", c.qualities[0], "more" in local))
            if isinstance(c.who, int) and not s.who:
                features += self._name_cues(s, WHO, c.who, unfamiliar)
            elif s.also < len(c.also):
                features += self._name_cues(s, ALSO, c.also[s.also], unfamiliar)
            if c.what is not None and not s.what:
                features += self._name_cues(s, WHAT, c.what, unfamiliar)
        named = one in self.openers
        cues: List[Cue] = [("1", one), ("2", two, one), ("local", local[-3:]), ("all", local), ("little", one, tuple(sorted({x for x in local if x[0] != "<"})))]
        for f in features:
            cues += [("0", *f), ("1", one, *f), ("l", local[-3:], *f)]
            if f[0] in self.MATTERS:
                cues += [("s", i, named, *f) for i in range(self.STRANDS)]
            elif f[0] in self.OPENS:
                cues += [("s", i, local, *f) for i in range(self.STRANDS)] if len(local) < 2 else []
        return list(dict.fromkeys(cues))

    def _form_cues(self, s: _Saying) -> List[Cue]:
        """For the form of the word just said."""
        role, c, things = s.waits, s.c, s.a.things
        word = s.words[-1][0]
        if role in (WHO, ALSO, WHAT):
            many = things[c.who if role == WHO else c.also[s.also - 1] if role == ALSO else c.what].count > 1
            return [("name", many), ("name", role, many), ("name", word, many)]
        if role == VERB:
            person = c.who if isinstance(c.who, str) else "many" if things[c.who].count > 1 or c.also else "one"
            helped = tuple(x for x in s.local[:-1] if x in ("do", "does", "did", "can", "not"))
            return [("verb", helped), ("verb", c.before, person, bool(helped)), ("verb", c.kind, c.no, c.before, person), ("verb", c.before, bool(helped))]
        kind = "early" if role == EARLY else c.kind
        return [("quality", kind), ("quality", kind, word), ("quality", kind, s.local[-2:-1] == ["more"])]

    # -- Hearing ------------------------------------------------------------------------------------
    @staticmethod
    def _meant(a: Account) -> List[Tuple[str, str]]:
        """Every word for something meant, with the form it might take."""
        out = [(t.word, "many") for t in a.things if t.count > 1]
        for c in a.clauses:
            out += [(q, "more" if c.kind == MORE else "") for q in c.qualities]
            if c.does is not None:
                out.append((c.does, "before" if c.before else "now"))
        return out

    def _find_forms(self, lessons: Sequence[Tuple[Account, str]], known: Set[str]) -> List[Example]:
        """
        A word heard almost only when the same thing is meant, while the plain word for that thing is not said, is a form of it.
        """
        times: Counter = Counter()
        with_: Dict[str, Counter] = {}
        for a, sentence in lessons:
            words = set(sentence.split())
            missing = {(b, m) for b, m in self._meant(a) if m and b not in words}
            for w in words - known:
                if w.isalpha():
                    times[w] += 1
                    with_.setdefault(w, Counter()).update(missing)
        out: List[Example] = []
        for w, n in sorted(times.items()):
            (base, meaning), k = max(with_[w].items(), key=lambda x: (x[1], x[0]), default=(("", ""), 0))
            if n >= 2 and k >= 0.8 * n:
                self.form_of[w] = base
                out.append(Example(base, meaning, w))
        return out

    @staticmethod
    def _find_openers(heard: Sequence[Sequence[str]]) -> Set[str]:
        times, named = Counter(), Counter()
        for steps in heard:
            for x, y in zip(steps, steps[1:]):
                times[x] += 1
                named[x] += y in (WHO, ALSO, WHAT, EARLY)
        return {x for x, n in times.items() if x not in ROLES and named[x] > 0.9 * n}

    def in_steps(self, a: Account, sentence: str) -> Optional[List[Tuple[str, Optional[str]]]]:
        """The sentence as steps, each with the word it was said with if that is a role; None if it lost the thread."""
        s = _Saying(a)
        out: List[Tuple[str, Optional[str]]] = []
        for w in sentence.split():
            base = self.form_of.get(w, w)
            quality = None if w in self.form_of else self.evokes(w)       # "softer" brings softness to mind too, but is a form of "soft"
            role = None
            if s.due is None and s.c is not None and w not in POINTING:
                fits = [r for r in s.roles() if (x := s.word_of(r)) == base or r in (QUALITY, EARLY) and x == quality]
                role = min(fits, key=ROLES.index, default=None)
            if role is None:
                out.append((w, None))
                s.take(w)
                continue
            word = w if role in (QUALITY, EARLY) and quality is not None else base
            if quality is not None and role in (QUALITY, EARLY):
                self._heard_for.setdefault(quality, Counter())[w] += 1
            out.append((role, word))
            many = role in (WHO, ALSO, WHAT)
            form = "+0" if w == word else "+many" if many else "+more" if role in (QUALITY, EARLY) else "+before" if s.c.before else "+now"
            if role == VERB and w == word and s.c.before and s.c.kind == DO and s.local[-1:] != ["not"]:
                form = "+before"          # "i cut it" is about before and sounds the same
                self._alike.add(Example(word, "before", w))
            s.take(role, word)
            out.append((form, None))
            s.take(form)
        return out if s.c is None else None

    def learn(self, lessons: Sequence[Tuple[Account, str]], known: Set[str]) -> float:
        """Listen to accounts being told, knowing what is meant. `known`: words for things. Returns the share of last steps it got right."""
        self._heard_for: Dict[str, Counter] = {}
        known = known | {c.does for a, _ in lessons for c in a.clauses if c.does} | {q for a, _ in lessons for c in a.clauses for q in c.qualities}
        examples = self._find_forms(lessons, known)
        for _ in range(6):
            for i in range(0, len(examples), 32):
                self.forms.hear(examples[i:i + 32])
        self._alike: Set[Example] = set()
        heard = [(a, steps) for a, s in lessons if (steps := self.in_steps(a, s)) is not None]
        for _ in range(6):
            self.forms.hear(sorted(self._alike))
        self.lost = 1.0 - len(heard) / max(1, len(lessons))
        self.familiar = {t.word for a, _ in lessons for t in a.things}
        self.deeds = {c.does for a, _ in lessons for c in a.clauses if c.kind == DO and c.does}
        # New names are taken to be like those that come in numbers ("a wug"), not like "honey"
        comes_in_numbers = {t.word for a, _ in lessons for t in a.things if t.count > 1}
        self.word_for = {q: c.most_common(1)[0][0] for q, c in self._heard_for.items()}
        self.openers = self._find_openers([[x for x, _ in steps if x not in FORMS] for _, steps in heard])
        kinds = sorted({x for _, steps in heard for x, _ in steps if x not in FORMS} | {END})
        self.next = StepSorter(kinds, self.seed + 14, n_cues=32768, use_cpp=self.use_cpp)
        self.form = StepSorter(FORMS, self.seed + 16, n_cues=1024, use_cpp=self.use_cpp)
        groups = [heard[i:i + self.TOGETHER] for i in range(0, len(heard), self.TOGETHER)]
        slips = total = 0
        said_at: Dict[Tuple[Any, ...], Counter] = {}
        for g, (group, lr) in enumerate(zip(groups, np.geomspace(*self.LR, len(groups)))):
            words, forms = ([], [], []), ([], [])
            for a, steps in group:
                unfamiliar = frozenset(t.word for t in a.things if t.word in comes_in_numbers and self.rng.random() < self.UNFAMILIAR)
                s = _Saying(a)
                for step, word in steps:
                    if step in FORMS:
                        forms[0].append(self._form_cues(s)), forms[1].append(step)
                    else:
                        said_at.setdefault(self._place(s), Counter())[step] += 1
                        words[0].append(self._cues(s, unfamiliar)), words[1].append(step), words[2].append(self._may(s) | {step})
                    s.take(step, word)
            wrong = self.next.practise(words[0], words[1], lr, words[2]) + self.form.practise(*forms, lr)
            if g >= 0.9 * len(groups):
                slips, total = slips + wrong, total + len(words[1]) + len(forms[1])
        for place, c in said_at.items():
            often = frozenset(x for x, n in c.items() if n >= 3 and n >= 0.15 * sum(c.values()))
            if len(often) > 1:
                self.ways[place] = often
        return 1.0 - slips / max(1, total)

    def hear_form(self, word: str, meaning: str, form: str) -> None:
        """Somebody said a word in a form it never heard of that word."""
        if (word, meaning) not in self.forms.heard:
            for _ in range(6):
                self.forms.hear([Example(word, meaning, form)])
            self._said.clear()

    # -- Speaking ----------------------------------------------------------------------------------
    def _may(self, s: _Saying) -> FrozenSet[str]:
        """What can come next: any little word, and what is meant and not said yet. It is not done before all of that is said."""
        little = {k for k in self.next.kinds if k not in ROLES and k != END}
        c = s.c
        if s.due is not None:
            return frozenset(little)
        if c is None:
            return frozenset((little - POINTING) | {END})
        roles = s.roles()
        if not (s.who or s.dropped or c.kind == ADVICE):
            roles -= {VERB, QUALITY}          # who it is about comes first
        # What is not so must be said with "not", and nothing else is
        if not c.no or "not" in s.local:
            little.discard("not")
        else:
            roles -= {VERB, QUALITY}
        last = [x for x in s.steps if x not in FORMS]
        # Nor does it say the same two steps twice over, or point back at what it has said already
        pairs = Counter((x, y) for x, y in zip(s.local, s.local[1:]) if x == last[-1])
        little -= {y for (_, y), n in pairs.items() if n > 1 or tuple(s.local[-3:-1]) == (last[-1], y)}
        if not (c.told and "that" not in s.local) and c.kind not in (ADVICE, NAME, HERE):
            little -= {w for w in POINTING if not s.would_point(w)}
        return frozenset(little | roles) - set(last[-1:])

    def say_all(self, accounts: Sequence[Account], tired: Optional[float] = None) -> List[str]:
        """
        Say each of these. A choice of words made a moment ago in the same place is held back by `tired`, so that where
        two ways are about equally good it says it the other way next time.
        """
        tired = self.TIRED if tired is None else tired
        assert self.next is not None and self.form is not None, "it has not learned to tell yet"
        all_ = [_Saying(a) for a in accounts]
        open_ = list(all_)
        for _ in range(self.MAX_STEPS):
            if not open_:
                break
            waiting = [s for s in open_ if s.waits]
            ready = [s for s in open_ if not s.waits]
            for group, sorter, cues, may in ((waiting, self.form, self._form_cues, None), (ready, self.next, self._cues, self._may)):
                if not group:
                    continue
                items, allowed = [cues(s) for s in group], None if may is None else [may(s) for s in group]
                if sorter is self.next and tired:
                    places = [self._place(s) for s in group]
                    # Only where it has heard both this and that there is a choice
                    allowed = [a & self.ways[p] or a if p in self.ways else a for p, a in zip(places, allowed)]
                    lately = {p: self._lately.get(p) if p in self.ways else None for p in places}
                    held = [lately[p] or next(k for k in sorter.kinds if k not in a) for p, a in zip(places, allowed)]
                    chosen = [k for k, _ in sorter.sort(items, allowed, held, tired)]
                    self._lately.update((p, k) for p, k in zip(places, chosen) if p in self.ways)
                else:
                    chosen = [k for k, _ in sorter.sort(items, allowed)]
                stuck = [j for j, k in enumerate(chosen) if k is None]
                if stuck:       # nothing comes to mind, so it listens to weaker evidence too
                    for j, (k, _) in zip(stuck, sorter.again([items[j] for j in stuck], [frozenset(sorter.kinds) if allowed is None else allowed[j] for j in stuck])):
                        chosen[j] = k
                for s, step in zip(group, chosen):
                    step = step or ("+0" if s.waits else END)
                    quality = s.word_of(step) if step in (QUALITY, EARLY) else None
                    s.take(step, self.word_for.get(quality, quality))
            open_ = [s for s in open_ if s.steps[-1] != END]
        return [self._in_words(s) for s in all_]

    def say(self, a: Account) -> str:
        return self.say_all([a])[0]

    @staticmethod
    def _place(s: _Saying) -> Tuple[Any, ...]:
        """Where it is in saying something, as far as that decides which ways there are to go on."""
        c, b, things = s.c, s.before, s.a.things
        if c is None or s.due is not None:
            return ()

        def named(i: Any) -> Tuple[Any, ...]:
            if not isinstance(i, int):
                return (i,)
            back = points_back(things[i])
            return (things[i].how, things[i].count, things[i].word if things[i].how == NEW else None, back, i in s.mentioned, any(j != i and points_back(things[j]) == back for j in s.mentioned))
        nxt = s.a.clauses[s.k + 1] if s.k + 1 < len(s.a.clauses) else None
        return (
            tuple(s.local), s.opened, c.kind, c.no, c.before, c.told, c.does if c.kind == BE else None, c.link, s.dropped, len(c.qualities) - s.n,
            b and (b.kind, b.link, b.told), named(c.who), named(c.what), nxt and (c.what is not None and nxt.who == c.what, early_quality(s.a.clauses, s.k)),
        )

    def _in_words(self, s: _Saying) -> str:
        new = sorted({(w, f) for w, f in s.words if f != "+0"} - set(self._said))
        for (w, f), said in zip(new, self.forms.say([(w, f[1:]) for w, f in new])):
            # A word it never heard so gets the usual ending
            self._said[w, f] = said if said and (w, f[1:]) in self.forms.heard else spell(w, USUAL[f])
        return " ".join(w if f == "+0" else self._said[w, f] for w, f in s.words)

    # -- Saving --------------------------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        assert self.next is not None and self.form is not None
        np.savez_compressed(
            path, next=self.next.net.syn_weight, form=self.form.net.syn_weight, forms=self.forms.sorter.net.syn_weight,
            meta_json=json.dumps({
                "seed": self.seed, "kinds": self.next.kinds, "word_for": self.word_for, "familiar": sorted(self.familiar), "deeds": sorted(self.deeds), "form_of": self.form_of, "openers": sorted(self.openers), "ways": [[repr(p), sorted(w)] for p, w in self.ways.items()], "forms": self.forms.state(),
                "circuits": {name: {"growths": x.growths, "cues": [repr(c) for c in x.cues]} for name, x in (("next", self.next), ("form", self.form))},
            }))

    @classmethod
    def load(cls, path: str | Path, evokes: Callable[[str], Optional[str]], use_cpp: bool = True) -> "Teller":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        out = cls(evokes, WordForms.restore(meta["forms"], data["forms"], use_cpp), meta["seed"], use_cpp)
        out.word_for, out.familiar, out.form_of = meta["word_for"], set(meta["familiar"]), meta["form_of"]
        out.deeds = set(meta["deeds"])
        out.openers, out.ways = set(meta["openers"]), {ast.literal_eval(p): frozenset(w) for p, w in meta["ways"]}
        for name, kinds, offset in (("next", meta["kinds"], 14), ("form", FORMS, 16)):
            state = meta["circuits"][name]
            sorter = StepSorter(kinds, out.seed + offset, n_cues=state["growths"][0], use_cpp=use_cpp)
            sorter.restore({"growths": state["growths"], "cues": [ast.literal_eval(c) for c in state["cues"]]}, data[name])
            setattr(out, name, sorter)
        return out
