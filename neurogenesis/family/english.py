"""
The English a parent speaks at home: what happens there, and how one says it correctly.

`Happening` is what somebody wants to say (who does what, to what, when, and whether it is said,
denied or asked). `say_it` puts it into words with the irregular forms, agreement, articles and word
order of real English. Only the parent uses `say_it`; the brain never sees it and has to find out
from the sentences it hears. How often each verb and noun comes up follows real English
(`WEIGHTS`, from the frequencies in the `wordfreq` package, rounded).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

VOWELS = "aeiou"

# verb: (past, what it is done to, None for nothing). Everything else about them is regular in English.
VERBS: Dict[str, Tuple[str, Optional[str]]] = {
    "go": ("went", None), "come": ("came", None), "run": ("ran", None), "sleep": ("slept", None), "sit": ("sat", None),
    "fall": ("fell", None), "swim": ("swam", None), "sing": ("sang", None), "fly": ("flew", None), "stand": ("stood", None),
    "cry": ("cried", None), "laugh": ("laughed", None), "jump": ("jumped", None), "play": ("played", None),
    "walk": ("walked", None), "talk": ("talked", None), "dance": ("danced", None), "smile": ("smiled", None),
    "wait": ("waited", None), "work": ("worked", None), "climb": ("climbed", None), "shout": ("shouted", None),
    "eat": ("ate", "food"), "cook": ("cooked", "food"), "taste": ("tasted", "food"), "bake": ("baked", "food"),
    "drink": ("drank", "drink"), "pour": ("poured", "drink"), "spill": ("spilled", "drink"),
    "see": ("saw", "any"), "take": ("took", "thing"), "find": ("found", "any"), "give": ("gave", "thing"),
    "make": ("made", "food"), "break": ("broke", "thing"), "bring": ("brought", "thing"), "buy": ("bought", "thing"),
    "hold": ("held", "any"), "throw": ("threw", "thing"), "catch": ("caught", "any"), "draw": ("drew", "any"),
    "hide": ("hid", "thing"), "lose": ("lost", "thing"), "hear": ("heard", "being"), "feed": ("fed", "being"),
    "cut": ("cut", "food"), "hit": ("hit", "thing"), "put": ("put", None), "bite": ("bit", "food"), "get": ("got", "thing"),
    "keep": ("kept", "thing"), "leave": ("left", "thing"), "sell": ("sold", "thing"),
    "like": ("liked", "any"), "want": ("wanted", "thing"), "need": ("needed", "thing"), "touch": ("touched", "thing"),
    "push": ("pushed", "any"), "pull": ("pulled", "any"), "open": ("opened", "box"), "close": ("closed", "box"),
    "wash": ("washed", "any"), "kick": ("kicked", "thing"), "drop": ("dropped", "thing"), "carry": ("carried", "any"),
    "help": ("helped", "being"), "hug": ("hugged", "being"), "love": ("loved", "any"),
    "clean": ("cleaned", "thing"), "smell": ("smelled", "food"), "watch": ("watched", "being"), "call": ("called", "being"),
    "paint": ("painted", "thing"), "show": ("showed", "thing"),
}
del VERBS["put"]     # nobody just puts

# noun: (plural, None if it can't be counted; what sort of thing it is). Includes the 24 things the brain grew up with.
NOUNS: Dict[str, Tuple[Optional[str], str]] = {
    "apple": ("apples", "food"), "lemon": ("lemons", "food"), "strawberry": ("strawberries", "food"), "banana": ("bananas", "food"),
    "chili": ("chilis", "food"), "honey": (None, "food"), "coffee": (None, "drink"), "bread": (None, "food"),
    "pretzel": ("pretzels", "food"), "mint": (None, "food"), "watermelon": ("watermelons", "food"), "chocolate": (None, "food"),
    "ice": (None, "thing"), "fire": ("fires", "thing"), "water": (None, "drink"), "snow": (None, "thing"), "rock": ("rocks", "thing"),
    "cactus": ("cactuses", "thing"), "wood": (None, "thing"), "flower": ("flowers", "thing"), "pillow": ("pillows", "thing"),
    "bell": ("bells", "thing"), "coin": ("coins", "thing"), "sponge": ("sponges", "thing"),
    "egg": ("eggs", "food"), "orange": ("oranges", "food"), "cookie": ("cookies", "food"), "milk": (None, "drink"), "soup": (None, "food"),
    "box": ("boxes", "box"), "door": ("doors", "box"), "ball": ("balls", "thing"), "book": ("books", "thing"), "cup": ("cups", "thing"),
    "umbrella": ("umbrellas", "thing"), "knife": ("knives", "thing"), "leaf": ("leaves", "thing"), "shelf": ("shelves", "thing"),
    "tooth": ("teeth", "thing"), "foot": ("feet", "thing"),
    "man": ("men", "being"), "woman": ("women", "being"), "child": ("children", "being"), "boy": ("boys", "being"),
    "girl": ("girls", "being"), "baby": ("babies", "being"), "friend": ("friends", "being"), "aunt": ("aunts", "being"),
    "mouse": ("mice", "being"), "goose": ("geese", "being"), "fish": ("fish", "being"), "sheep": ("sheep", "being"),
    "dog": ("dogs", "being"), "cat": ("cats", "being"), "bird": ("birds", "being"), "elephant": ("elephants", "being"), "duck": ("ducks", "being"),
}
QUALITIES = (
    "hot", "cold", "soft", "hard", "wet", "dry", "red", "yellow", "green", "brown", "white", "smooth", "rough", "loud", "quiet",
    "big", "small", "old", "new", "ugly", "empty", "orange", "nice",
)
PLACES = ("in", "on", "under", "behind")

# Words that do not exist, to test whether a rule was learned or only its examples
MADE_UP_VERBS = ("blick", "dax", "plim", "gorp", "zib", "tove", "marn", "florp", "keff", "snid", "vope", "trink")
MADE_UP_NOUNS = ("wug", "zup", "tiv", "modi", "ralt", "gup", "ib", "ank", "ept", "osk", "ulf", "ovik")
MADE_UP = frozenset(MADE_UP_VERBS + MADE_UP_NOUNS)

WHEN = {"past": "yesterday", "now": "now", "always": "every day", "later": "tomorrow"}


@dataclass(frozen=True)
class Mention:
    """Somebody or something: a noun, or one of brain, parent, he, she, it, we, they."""
    noun: str
    many: bool = False
    known: bool = True              # "the" rather than "a"
    quality: Optional[str] = None

    @property
    def is_pronoun(self) -> bool:
        return self.noun in ("brain", "parent", "he", "she", "it", "we", "they")

    @property
    def mass(self) -> bool:
        return not self.is_pronoun and self.noun not in MADE_UP and NOUNS[self.noun][0] is None

    def person(self, speaker: str) -> str:
        if self.noun in ("brain", "parent"):
            return "i" if self.noun == speaker else "you"
        if self.is_pronoun:
            return {"he": "one", "she": "one", "it": "one", "we": "several", "they": "several"}[self.noun]
        return "several" if self.many else "one"


@dataclass(frozen=True)
class Happening:
    who: Mention
    does: Optional[str] = None
    what: Optional[Mention] = None       # what it is done to, or where it is
    like: Optional[str] = None           # what who is like
    place: Optional[str] = None
    when: str = "now"
    form: str = "say"                    # say, deny, ask or ask_what
    timed: bool = False                  # whether to add "yesterday"


# -- Speaking correctly -------------------------------------------------------------
def spell(word: str, ending: str) -> str:
    """How a word with a regular ending is written. The brain uses it too: it learns to speak, not to spell."""
    y = word[-1] == "y" and word[-2:-1] not in tuple(VOWELS)
    double = word in ("swim", "drop") or len(word) == 3 and word[-1] in "bdgmnpt" and word[1] in VOWELS and word[0] not in VOWELS
    if ending == "-s":
        return word[:-1] + "ies" if y else word + ("es" if word.endswith(("s", "x", "ch", "sh", "go")) else "s")
    if ending == "-ed":
        return word[:-1] + "ied" if y else word + ("d" if word[-1] == "e" else word[-1] + "ed" if double else "ed")
    if ending == "-ing":
        return word[:-1] + "ing" if word[-1] == "e" and word[-2:] != "ee" else word + (word[-1] if double else "") + "ing"
    raise ValueError(ending)


ENDINGS = ("-s", "-ed", "-ing")


def past(verb: str) -> str:
    return VERBS[verb][0] if verb in VERBS else spell(verb, "-ed")


def plural(noun: str) -> str:
    return spell(noun, "-s") if noun in MADE_UP else str(NOUNS[noun][0])


def _phrase(m: Mention, speaker: str) -> List[str]:
    if m.is_pronoun:
        return [m.person(speaker) if m.noun in ("brain", "parent") else m.noun]
    words = ([m.quality] if m.quality else []) + [plural(m.noun) if m.many else m.noun]
    if m.known:
        return ["the", *words]
    return ["some" if m.many or m.mass else "an" if words[0][0] in VOWELS else "a", *words]


def say_it(h: Happening, speaker: str = "parent") -> Tuple[str, ...]:
    """The one right way to say it, as words, from the parent's or the brain's point of view."""
    who, person = _phrase(h.who, speaker), h.who.person(speaker)
    be = {"i": ("am", "was"), "one": ("is", "was")}.get(person, ("are", "were"))[h.when == "past"]
    rest = _phrase(h.what, speaker) if h.what is not None and h.form != "ask_what" else []
    deny = ["not"] if h.form == "deny" else []
    if h.when == "later":
        first, tail = "will", [h.does] if h.does else ["be"]
    elif h.does is None:
        first, tail = be, []
    elif h.when == "now":
        first, tail = be, [spell(h.does, "-ing")]
    else:
        first, tail = "did" if h.when == "past" else "does" if person == "one" else "do", [h.does]
        if h.form == "say":
            first, tail = "", [past(h.does) if h.when == "past" else spell(h.does, "-s") if person == "one" else h.does]
    tail = tail + ([h.like] if h.like else []) + ([h.place] if h.place else []) + rest
    if h.timed:
        tail = tail + [WHEN[h.when]]
    if h.form in ("ask", "ask_what"):
        return tuple((["what"] if h.form == "ask_what" else []) + [first, *who, *tail, "?"])
    return tuple([*who, *([first] if first else []), *deny, *tail, "."])


# -- What goes on at home -----------------------------------------------------------
def _weights() -> Dict[str, float]:
    from neurogenesis.family.frequencies import PER_MILLION
    return {w: float(PER_MILLION[w]) for w in (*VERBS, *NOUNS)}


# Never talked about to any brain in this form, though the words are heard in others: only for testing
KEPT_BACK_PAST = frozenset({"jump", "cook", "push", "wash", "climb", "clean", "pour", "smile"})
KEPT_BACK_PLURAL = frozenset({"lemon", "book", "duck", "bell", "cookie", "girl", "pillow", "umbrella"})


def is_kept_back(h: Happening) -> bool:
    return (h.when == "past" and h.form == "say" and h.does in KEPT_BACK_PAST) or any(
        m is not None and m.many and m.noun in KEPT_BACK_PLURAL for m in (h.who, h.what)
    )


class Home:
    """Makes up what happens at home, as often as people talk about such things."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.weights = _weights()

    def pick(self, options: Sequence[str], often: bool = True) -> str:
        if not often:
            return options[int(self.rng.integers(len(options)))]
        w = np.array([self.weights[o] for o in options])
        return options[int(self.rng.choice(len(options), p=w / w.sum()))]

    def mention(self, sorts: FrozenSet[str], often: bool = True, avoid: str = "") -> Mention:
        r = self.rng
        noun = self.pick([n for n, (_, s) in NOUNS.items() if s in sorts and n != avoid], often)
        return Mention(
            noun, many=NOUNS[noun][0] is not None and r.random() < 0.35, known=r.random() < 0.5,
            quality=QUALITIES[int(r.integers(len(QUALITIES)))] if r.random() < 0.25 else None,
        )

    def happens(self, often: bool = True) -> Happening:
        while True:
            h = self._happens(often)
            if not is_kept_back(h):
                return h

    def _happens(self, often: bool) -> Happening:
        r = self.rng
        being, everything = frozenset({"being"}), frozenset(s for _, s in NOUNS.values())
        form = str(r.choice(["say", "deny", "ask", "ask_what"], p=[0.6, 0.14, 0.16, 0.1]))
        when = str(r.choice(["past", "now", "always", "later"], p=[0.4, 0.3, 0.15, 0.15]))
        timed = r.random() < 0.3
        pronoun = Mention(str(r.choice(["brain", "parent", "he", "she", "it", "we", "they"], p=[0.28, 0.2, 0.14, 0.14, 0.08, 0.08, 0.08])))
        if r.random() < 0.25 and form != "ask_what":      # how or where things are
            when = "now" if when == "always" else when
            who = pronoun if r.random() < 0.4 else replace(self.mention(everything, often), known=True, quality=None)
            if r.random() < 0.6:
                return Happening(who, like=QUALITIES[int(r.integers(len(QUALITIES)))], when=when, form=form, timed=timed)
            where = replace(self.mention(frozenset({"box", "thing"}), often, who.noun), quality=None)
            return Happening(who, what=where, place=PLACES[int(r.integers(len(PLACES)))], when=when, form=form, timed=timed)
        does = self.pick(list(VERBS) if form != "ask_what" else [v for v, (_, o) in VERBS.items() if o], often)
        who = pronoun if r.random() < 0.6 else self.mention(being, often)
        target = VERBS[does][1]
        what = None
        if target is not None:
            sorts = {"thing": frozenset({"thing", "food", "box"}), "any": everything, "food": frozenset({"food"})}.get(target, frozenset({target}))
            what = self.mention(sorts, often, who.noun)
        return Happening(who, does, what, when=when, form=form, timed=timed)
