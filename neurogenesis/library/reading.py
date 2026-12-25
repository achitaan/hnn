"""
What is noticed while reading, so that `Judge` can learn from it which candidate answers a question.

Written by hand here: how a question is searched for, what may be an answer at all (names, numbers, words and short
phrases on the pages found), and what is noticed about each of these candidates, such as "stands next to words of the
question", "the question says who and this is a name", "its own page says it is a city". How much each of these
speaks for or against an answer is not said anywhere: that is learned, in `Judge`.

What is measured (how many of the question's words a sentence holds, how near they stand) is only passed on by rough
size and by place among the candidates (best, second, among the first five ...).
"""

from __future__ import annotations

import re
from typing import Dict, Hashable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.library.encyclopedia import COMMON, Encyclopedia, keys, stem, words_in

Cue = Hashable
ASKING = ("who", "what", "which", "where", "when", "how", "why", "whom", "whose")
MONTHS = frozenset("January February March April May June July August September October November December".split())
LINKS = frozenset(("of", "the", "de", "la", "and", "von", "van", "del", "for", "da", "di", "on", "in", "to", "a"))
PAGES, FEWER = 12, 150      # passages read, and candidates kept after a first look
NEAR = 8                    # words to either side that count as near


def sentences(text: str) -> List[str]:
    return re.split(r"(?<=[a-z0-9\)\"][.!?]) +(?=[A-Z\"])", text)


def stems(words: Sequence[str]) -> List[str]:
    return [stem(w) if w[0].isalnum() else w for w in words]


# -- The question ------------------------------------------------------------------
class Asked(NamedTuple):
    sort: str                 # "who", "how many", "which"
    kind: Tuple[str, ...]     # stems of what is asked for: "which *English county* ..."


def what_is_asked(question: str) -> Asked:
    words = [w.lower() for w in words_in(question)]
    at = [i for i, w in enumerate(words) if w in ASKING]
    if not at:
        return Asked("none", ())
    i = at[0] if at[0] <= 2 else next((k for k in reversed(at) if words[k] in ("what", "which")), at[-1])
    sort, rest = words[i], words[i + 1:]
    if sort == "how":
        return Asked(f"how {rest[0] if rest else ''}", ())
    if sort not in ("what", "which"):
        return Asked(sort, ())
    if rest and rest[0] in COMMON:       # "what is the name of the ..."
        named = [w for w in rest if w not in COMMON and w.isalpha()]
        return Asked("what is", tuple(stem(w) for w in named[:1]))
    kind = []
    for w in rest[:5]:
        if w in COMMON or not w[0].isalpha() or kind and w.endswith("ed"):
            break
        kind.append(stem(w))
    return Asked("which", tuple(kind))


# -- What could be the answer --------------------------------------------------------
def candidates(w: Sequence[str]) -> List[Tuple[int, int, str]]:
    """From where to where in the sentence, and what it looks like."""
    out: List[Tuple[int, int, str]] = []
    n, i = len(w), 0
    name = lambda k: k < n and w[k][0].isupper()
    while i < n:
        if name(i):
            j = i + 1
            while j < n and (name(j) or w[j] in LINKS and (name(j + 1) or j + 1 < n and w[j + 1] == "the" and name(j + 2))
                             or w[j] in ".-'&" and name(j + 1) and (w[j] != "." or len(w[j - 1]) <= 2)):
                j += 1
            if w[i] in MONTHS:
                j = i + 1
                while j < n and (w[j].isdigit() or w[j] == "," and j + 1 < n and w[j + 1].isdigit()):
                    j += 1
                out.append((i, j, "date"))
            else:
                s = i + (w[i].lower() in COMMON)
                if s < j:
                    first = i == 0 and j - s == 1 and s == i          # any word is written like a name there
                    out.append((s, j, "first" if first else f"name {min(j - s, 3)}"))
                    for k in range(s + 1, j - 1):
                        if w[k] in ("and", "of", "in", "&"):
                            out += [(s, k, f"name {min(k - s, 3)}"), (k + 1, j, f"name {min(j - k - 1, 3)}")]
                            break
            i = max(j, i + 1)
            continue
        if w[i][0].isdigit():
            out.append((i, i + 1, "year" if len(w[i]) == 4 and w[i][0] in "12" else "number"))
        elif w[i][0].isalpha() and w[i].lower() not in COMMON:
            out.append((i, i + 1, "word"))
            if i + 1 < n and w[i + 1][0].isalpha() and w[i + 1].islower() and w[i + 1] not in COMMON:
                out.append((i, i + 2, "words"))
        i += 1
    return out


class _Found:
    """Everything seen of one candidate."""
    __slots__ = ("text", "shape", "best", "total", "near", "pages", "rank", "around", "repeats", "title", "gap", "whole", "own")

    def __init__(self, text: str, shape: str):
        self.text, self.shape, self.best, self.total, self.near, self.rank = text, shape, -1.0, 0.0, 0.0, 99
        self.pages: Set[int] = set()
        self.around: Tuple[str, ...] = ()
        self.repeats = self.title = False
        self.gap = 30
        self.whole = self.own = 0.0


class Reading(NamedTuple):
    texts: List[str]
    cues: List[List[Cue]]
    pages: List[int]        # where each candidate was seen best


def _places(name: str, values: Sequence[float]) -> List[List[Cue]]:
    """Each one's place among all, roughly, and how near its value is to the best."""
    v = np.asarray(values, float)
    top = v.max() if len(v) else 0.0
    place = np.array([(v > x).sum() for x in v])
    out = []
    for x, p in zip(v, place):
        where = int(p) if p < 3 else 3 if p < 5 else 4 if p < 10 else 5 if p < 20 else 6 if p < 50 else 7
        out.append([(name, "place", where), (name, "share", int(10 * x / top) if top > 0 else 0)])
    return out


def read_for(question: str, library: Encyclopedia) -> Reading:
    """Search, read what is found, and note what there is to notice about everything that may be the answer."""
    asked = what_is_asked(question)
    said = words_in(question)
    wanted = {k: library.rarity(k) for k in dict.fromkeys(keys(said))}
    total = sum(wanted.values()) or 1.0
    aloud = " ".join(stems(said))
    found: Dict[str, _Found] = {}
    at_best: Dict[str, int] = {}
    hits = library.search(said, PAGES)
    for rank, (number, fit) in enumerate(hits):
        page = library[number]
        relative = fit / hits[0][1]
        title = re.sub(r" \(.*\)$", "", page.title)
        named = set(keys(words_in(title)))
        lines = [words_in(s)[:80] for s in sentences(page.text)]
        for line, w in enumerate([words_in(title)] + lines):
            st = stems(w)
            hit = {i: wanted[s] for i, s in enumerate(st) if s in wanted}
            here = {st[i] for i in hit}
            own = sum(wanted[s] for s in here) / total
            whole = sum(wanted[s] for s in here | (named & set(wanted))) / total
            if line == 0:      # the page is about it, and everything on the page is said of it
                whole = own = sum(wanted[s] for s in set(keys(words_in(page.text))) & set(wanted)) / total
            for i, j, shape in ([(0, len(w), "title")] if line == 0 else candidates(w)):
                if all(s in wanted or s in COMMON or not s[0].isalnum() for s in st[i:j]) or not w:
                    continue
                text = " ".join(w[i:j]).replace(" ' ", "'").replace(" - ", "-").replace(" .", ".")
                key = text.lower()
                f = found.get(key)
                if f is None:
                    f = found[key] = _Found(text, shape)
                gap = min([(i - k if k < i else k - j + 1) for k in hit if not i <= k < j] or [30])
                near = sum(much / (1 + (i - k if k < i else k - j + 1) / NEAR) for k, much in hit.items() if not i <= k < j) / total
                worth = (whole + near) * relative
                f.pages.add(number)
                f.total += worth / (1 + len(f.pages)) if number in f.pages else worth
                f.near = max(f.near, near)
                f.title |= line == 0 or key == title.lower()
                f.repeats |= any(s in wanted for s in st[i:j])
                if shape != "title" and f.shape == "title":
                    f.shape = shape
                if worth > f.best:
                    f.best, f.rank, f.gap, f.whole, f.own = worth, rank, gap, whole, own
                    before = [x.lower() for x in w[max(0, i - 2):i]]
                    after = [x.lower() for x in w[j:j + 1]]
                    f.around = (*(["^"] * (2 - len(before)) + before), *(after or ["$"]))
                    at_best[key] = number
    order = sorted(found, key=lambda k: -found[k].best - 0.5 * found[k].total)[:FEWER]
    if not order:
        return Reading([], [], [])
    few = [found[k] for k in order]
    cues = [_notice(f, asked, aloud) for f in few]
    back = []
    for key, f, c in zip(order, few, cues):
        back.append(_look_at_own_page(key, f, asked, wanted, total, library, c))
    for name, values in (("best", [f.best for f in few]), ("total", [f.total for f in few]), ("near", [f.near for f in few]),
                         ("whole", [f.whole for f in few]), ("back", back), ("both", [b + f.best for b, f in zip(back, few)])):
        for c, more in zip(cues, _places(name, values)):
            c += more
    return Reading([f.text for f in few], cues, [at_best[k] for k in order])


def _notice(f: _Found, asked: Asked, aloud: str) -> List[Cue]:
    sort, kind = asked
    kind = kind[-1] if kind else ""
    two, one, after = f.around or ("^", "^", "$")
    gap = 0 if f.gap <= 1 else 1 if f.gap <= 3 else 2 if f.gap <= 7 else 3
    return [
        ("looks", f.shape), (sort, "looks", f.shape), (sort, kind, "looks", f.shape), ("page", min(f.rank, 5)), ("gap", gap), (sort, "gap", gap),
        (sort, "before", one), (sort, "before", two, one), ("before", one), (sort, "after", after), (kind, "before", one),
        ("pages", min(len(f.pages), 6)), ("repeats", f.repeats), ("title", f.title), (sort, "title", f.title), ("own", int(5 * f.own)),
        ("quoted", " ".join(stems(words_in(f.text))) in aloud),
    ]


def _look_at_own_page(key: str, f: _Found, asked: Asked, wanted: Dict[str, float], total: float, library: Encyclopedia,
                      cues: List[Cue]) -> float:
    """Look the candidate itself up: what does it say it is, and does its page speak of what the question does?"""
    number = library.titles.get(key)
    if number is None:
        cues.append(("no page", f.shape))
        return 0.0
    text = library[number].text
    first = sentences(text)[0]
    said = re.search(r"\b(?:is|was|are|were)\b (.*)", first)
    is_a = list(dict.fromkeys(keys(words_in(said.group(1))[:14]))) if said else []
    sort, kind = asked
    cues += [("has page", f.shape), (sort, "person", bool(re.search(r"\((?:born|[^)]*\d{4})", first)))]
    cues += [(sort, "is a", s) for s in is_a]
    if kind:
        fits = sum(k in is_a for k in kind)
        cues += [("fits kind", min(fits, 2), len(kind) > 1), ("fits last", kind[-1] in is_a)]
        cues += [(kind[-1], "is a", s) for s in is_a]
    return sum(wanted[s] for s in set(keys(words_in(text))) & set(wanted)) / total


# -- Questions with answers to choose from ---------------------------------------------
REFUSES = re.compile(r"\b(?:not|except|least)\b", re.IGNORECASE)     # "which of these is NOT a mammal ?"
HITS, AROUND = 8, 60


def compare_options(question: str, options: Sequence[str], shelves: Sequence[Encyclopedia]) -> Tuple[List[List[Cue]], List[float], List[Tuple[int, int]]]:
    """
    Look the question up together with each option. Returns what is noticed about each option, how well the best
    passage fits it (which is all that plain word search goes by), and that passage (shelf and number).
    """
    turned = bool(REFUSES.search(question))
    cues: List[List[Cue]] = [[("words", min(len(o.split()), 5))] for o in options]
    asked = list(dict.fromkeys(keys(words_in(question))))
    last = list(dict.fromkeys(keys(words_in(re.split(r"(?<=[.?!]) +", question.strip())[-1])))) or asked
    offered = [list(dict.fromkeys(keys(words_in(o)))) for o in options]
    offered = [[k for k in o if k not in asked] or o for o in offered]
    plain_fit, best = [-1.0] * len(options), [(0, -1)] * len(options)
    for number, shelf in enumerate(shelves):
        rare = {k: shelf.rarity(k) for k in dict.fromkeys(asked + [k for o in offered for k in o])}
        much = lambda ks: sum(rare[k] for k in ks)
        about = [set(keys(words_in(f"{shelf[i].title} {shelf[i].text}"))) for i, _ in shelf.search(asked, AROUND)]
        seen: Dict[str, List[float]] = {}
        words = [k for k in dict.fromkeys(k for o in offered for k in o)]
        with_asked = shelf.together(asked, words)
        alone = {k: shelf.times(k) for k in {*asked, *words}}
        tied = {w: [np.log((with_asked[i, j] + 0.2) * len(shelf) / ((alone[a] + 1.0) * (alone[w] + 1.0))) for i, a in enumerate(asked) if a != w] for j, w in enumerate(words)}
        fitting = {name: shelf.search_each(ks, offered, HITS, 1.5) for name, ks in (("all", asked), ("last", last)) if name == "all" or ks != asked}
        for n, option in enumerate(offered):
            add = lambda name, value: seen.setdefault(name, []).append(float(value))
            for name, ks in (("all", asked), ("last", last)):
                if name == "last" and ks == asked:           # the question is one sentence: nothing new to look up
                    for what in ("fit", "fits", "line", "least"):
                        add(f"{what} last", seen[f"{what} all"][n])
                    continue
                hits = fitting[name][n]
                add(f"fit {name}", hits[0][1] if hits else 0.0)
                add(f"fits {name}", sum(s for _, s in hits[:5]))
                if name == "all" and hits and hits[0][1] > plain_fit[n] and number == 0:
                    plain_fit[n] = hits[0][1]
                whole = least = 0.0
                for i, _ in hits:
                    page = shelf[i]
                    title = set(keys(words_in(page.title)))
                    for line in sentences(page.text):
                        held = title | set(keys(words_in(line)))
                        a, o = much(k for k in ks if k in held), much(k for k in option if k in held)
                        both = a / (much(ks) or 1.0) * o / (much(option) or 1.0)
                        if both > whole and (name == "last" or best[n][1] < 0):
                            best[n] = (number, i)
                        whole, least = max(whole, both), max(least, min(a, o))
                add(f"line {name}", whole)
                add(f"least {name}", least)
            near = sorted(x for k in option for x in tied[k])
            add("tied", np.mean(near) if near else 0.0)
            add("tied most", np.mean(near[-3:]) if near else 0.0)
            add("around", sum(much(k for k in option if k in t) / (1 + j) ** 0.5 for j, t in enumerate(about)) / (much(option) or 1.0))
        for name, values in seen.items():
            v = np.asarray(values)
            spread = v.std() or 1.0
            for n, c in enumerate(cues):
                place = "same" if (v == v[n]).sum() > 1 else int((v > v[n]).sum())
                c += [(number, name, "place", place, turned), (number, name, "ahead", int(np.clip(round(2 * (v[n] - v.mean()) / spread), -4, 4)), turned)]
    return cues, plain_fit, best


# -- A second look at the best candidates ---------------------------------------------------
def look_again(question: str, texts: Sequence[str], cues: Sequence[Sequence[Cue]], weights: Sequence[float], shelves: Sequence[Encyclopedia]) -> Tuple[List[List[Cue]], List[Tuple[int, int]]]:
    """
    Look the question up once more together with each of the few best candidates, best first, as with answers to choose
    from. `cues`: what was noticed about each at first, and `weights`: how much spoke for it. Returns what there is to
    notice now, and the passage where the question and the candidate stand together best.
    """
    more, _, pages = compare_options(question, texts, shelves)
    asked = set(keys(words_in(question)))
    kind = what_is_asked(question).kind[-1:]
    new = [[k for k in dict.fromkeys(keys(words_in(t))) if k not in asked] for t in texts]
    is_a = [_says_it_is(t, shelves[0]) for t in texts]
    tied: List[Tuple[Hashable, List[Optional[float]]]] = [(("with", n), [_tie(kind, k, shelf) for k in new]) for n, shelf in enumerate(shelves)]
    tied.append(("is a", [_tie(kind, k, shelves[0]) for k in is_a]))
    out = []
    for i in range(len(texts)):
        here = [*cues[i], *more[i], ("first", i), ("behind", int(np.clip(round(4 * (weights[0] - weights[i])), 0, 12)))]
        for name, values in tied:
            have = [v for v in values if v is not None]
            if values[i] is None:
                here.append(("kind", name, "none", bool(have)))
            else:
                here += [("kind", name, int(np.clip(round(values[i]), -3, 8))), ("kind", name, "place", min(sum(v > values[i] for v in have), 4))]
        out.append(here)
    return out, pages


def _says_it_is(name: str, library: Encyclopedia) -> List[str]:
    """What its own page says that it is."""
    number = library.titles.get(name.lower())
    said = re.search(r"\b(?:is|was|are|were)\b (.*)", sentences(library[number].text)[0]) if number is not None else None
    return list(dict.fromkeys(keys(words_in(said.group(1))[:10]))) if said else []


def _tie(words: Sequence[str], others: Sequence[str], shelf: Encyclopedia) -> Optional[float]:
    """How much more often than by chance the closest two of them stand in one passage."""
    if not words or not others:
        return None
    both, alone = shelf.together(words, others), lambda k: shelf.times(k) + 1.0
    return max(6.0 if a == b else float(np.log((both[i, j] + 0.2) * len(shelf) / (alone(a) * alone(b)))) for i, a in enumerate(words) for j, b in enumerate(others))
