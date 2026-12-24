"""
The questions of the language test, and how they are made.

Three kinds of item cover four sections:

  Pair    two sentences, one of them right            grammar, vocabulary (real words)
  Choice  a scene, a question and a few answers       vocabulary (world words), understanding
  Speak   a scene and a prompt to answer freely       speaking

`dev_items()` makes the practice items from the frames below. The final items were made by the same
functions from other frames and another seed, and exist only in the locked file (see `lock.py`).
"""

from __future__ import annotations

import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from neurogenesis.language_test import world as w

DATA = Path(__file__).parent / "data"
SECTIONS = ("vocabulary", "grammar", "understanding", "speaking")


@dataclass(frozen=True)
class Pair:
    section: str
    topic: str
    good: str
    bad: str


@dataclass(frozen=True)
class Choice:
    section: str
    topic: str
    scene: Tuple[str, ...]          # things in view, introduced by `world.scene_sentence`
    context: Tuple[str, ...]        # sentences said before the question
    question: str
    options: Tuple[str, ...]
    answer: int


@dataclass(frozen=True)
class Speak:
    section: str
    topic: str
    scene: Tuple[str, ...]
    context: Tuple[str, ...]
    prompt: str
    about: str                      # the thing the reply should be about
    wants: str                      # "describe", "confirm" or "name"
    quality: str = ""               # what a yes-or-no question asks about


Item = Union[Pair, Choice, Speak]
_KINDS = {"pair": Pair, "choice": Choice, "speak": Speak}


def to_json(item: Item) -> Dict[str, Any]:
    return {"kind": type(item).__name__.lower(), **asdict(item)}


def from_json(row: Mapping[str, Any]) -> Item:
    row = dict(row)
    cls = _KINDS[row.pop("kind")]
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()})


# ---------------------------------------------------------------------------
# Practice frames. The final frames are different and are not in the repository.
#   {n} {n2}: names   {q} {q2} {q3}: qualities   {s}: feel, taste, look, sound   {w}: an invented word
#   {place}: first, second, last   {side}: left, right
# ---------------------------------------------------------------------------
Frames = Dict[str, Tuple[str, ...]]

DEV_CHOICE_FRAMES: Frames = {
    "word_meaning": ("which one is {q} ?", "show me the one that is {q} ."),
    "new_word": ("{w} means {q} . which one is {w} ?", "when i say {w} i mean {q} . show me the {w} one ."),
    "negation": ("which one is not {q} ?", "find the one that is not {q} ."),
    "two_qualities": ("which one is {q} and also {q2} ?",),
    "relative_clause": ("the one that is {q} , what is it called ?", "i want the thing that is {q} . which one is it ?"),
    "either_or": ("is the {n} {q} or {q2} ?",),
    "yes_no": ("is the {n} {q} ?", "do you think the {n} is {q} ?"),
    "negated_question": ("is it true that the {n} is not {q} ?",),
    "pronoun": ("i touch the {n} . is it {q} ?", "look at the {n} . is it {q} ?"),
    "change": ("the {n} is {q} now . is the {n} {q2} ?",),
    "new_thing": ("a {w} is {q} and {q2} . is the {w} {q3} ?",),
    "order": ("which one comes {place} ?",),
    "place_told": ("the {n} is on the left and the {n2} is on the right . what is on the {side} ?",),
    "who_does": ("the {n} hits the {n2} . which one does the hitting ?", "the {n2} is hit by the {n} . which one does the hitting ?"),
    "who_gets": ("the {n} hits the {n2} . which one gets hit ?", "the {n2} is hit by the {n} . which one gets hit ?"),
    "all_of_them": ("are all of them {q} ?",),
    "how_many": ("how many of them are {q} ?",),
}

DEV_SPEAK_FRAMES: Frames = {
    "describe": ("tell me about the {n} .", "what is the {n} like ?"),
    "sense": ("what does the {n} {s} like ?", "how does the {n} {s} ?"),
    "confirm": ("is the {n} {q} ?",),
    "name": ("which one is {q} ?",),
}

# Carriers put the same contrast into different surroundings
DEV_CARRIERS: Tuple[str, ...] = ("{x}", "i think {x}", "look , {x}")


# ---------------------------------------------------------------------------
# Grammar in the brain's own words
# ---------------------------------------------------------------------------
def _pick(rng: np.random.Generator, options: Sequence[Any]) -> Any:
    return options[int(rng.integers(len(options)))]


def world_grammar(n: int, seed: int, carriers: Sequence[str] = DEV_CARRIERS) -> List[Pair]:
    """`n` pairs per topic. Both sentences have true or neutral content, and only one is English."""
    rng = np.random.default_rng(seed)
    countable = w.COUNTABLE

    def two_true() -> Tuple[str, str, str]:
        while True:
            t = _pick(rng, w.THINGS)
            qs = [q for q in w.true_qualities(t)]
            if len(qs) >= 2:
                a, b = (str(x) for x in rng.choice(qs, 2, replace=False))
                return t, a, b

    def copula():
        t, q, _ = two_true()
        return f"the {t} is {q}", f"the {q} is {t}"

    def question():
        t, q, _ = two_true()
        return f"is the {t} {q}", f"is {q} the {t}"

    def negation():
        t = _pick(rng, w.THINGS)
        q = _pick(rng, w.false_qualities(t))
        return f"the {t} is not {q}", f"the {t} not is {q}"

    def adjective():
        t, q, _ = two_true()
        return f"i see the {q} {t}", f"i see the {t} {q}"

    def plural_verb():
        t = _pick(rng, countable)
        _, q, _ = two_true()
        if rng.random() < 0.5:
            return f"the {w.plural(t)} are {q}", f"the {w.plural(t)} is {q}"
        return f"the {t} is {q}", f"the {t} are {q}"

    def verb_ending():
        t, q, _ = two_true()
        s = w.SENSE_OF[q]
        verb = {"look": "looks", "feel": "feels", "taste": "tastes", "sound": "sounds"}[s]
        return f"the {t} {verb} {q}", f"the {t} {s} {q}"

    def article():
        t = _pick(rng, countable)
        right = w.article(t)
        return f"i have {right} {t}", f"i have {'a' if right == 'an' else 'an'} {t}"

    def coordination():
        t, a, b = two_true()
        return f"the {t} is {a} and {b}", f"the {t} is and {a} {b}"

    def preposition():
        a, b = (str(x) for x in rng.choice(countable, 2, replace=False))
        return f"the {a} is next to the {b}", f"the {a} is next the {b} to"

    def relative():
        t, q, _ = two_true()
        return f"the {t} is the one that is {q}", f"the {t} is the one is that {q}"

    def plural_noun():
        t = _pick(rng, countable)
        return f"i see two {w.plural(t)}", f"i see two {t}"

    topics: Dict[str, Tuple[Callable[[], Tuple[str, str]], str]] = {
        "copula_order": (copula, "."), "question_order": (question, "?"), "negation_place": (negation, "."),
        "adjective_order": (adjective, "."), "plural_verb": (plural_verb, "."), "verb_ending": (verb_ending, "."),
        "article": (article, "."), "coordination": (coordination, "."), "preposition": (preposition, "."),
        "relative_clause": (relative, "."), "plural_noun": (plural_noun, "."),
    }
    out: List[Pair] = []
    for topic, (make, stop) in topics.items():
        made: List[Pair] = []
        for _ in range(50 * n):      # some contrasts have few different examples
            good, bad = make()
            carrier = "{x}" if stop == "?" else _pick(rng, carriers)     # a question does not fit into "i think ..."
            pair = Pair("grammar", f"world/{topic}", *(f"{carrier.format(x=x)} {stop}" for x in (good, bad)))
            if pair not in made:
                made.append(pair)
            if len(made) == n:
                break
        out += made
    return out


# ---------------------------------------------------------------------------
# What common words mean: sentences that a child of about three would call right or silly
# ---------------------------------------------------------------------------
_GROUPS: Dict[str, Tuple[str, ...]] = {
    "animal": ("dog", "cat", "horse", "cow", "duck", "pig"), "clothes": ("shirt", "hat", "sock", "shoe"),
    "furniture": ("table", "chair", "bed"), "vehicle": ("car", "bus", "truck", "train"),
    "food": ("cookie", "egg", "carrot", "cake"), "body": ("hand", "foot", "nose", "ear"),
    "person": ("mother", "father", "baby", "teacher"), "kitchen": ("spoon", "fork", "cup", "bowl"),
    "nature": ("tree", "river", "mountain", "cloud"),
}


def _of(*groups: str, table: Mapping[str, Sequence[str]] = _GROUPS) -> Tuple[str, ...]:
    return tuple(x for g in groups for x in table[g])


# (topic, sentence, words that make it right, words that make it silly). "{ax}" puts "a" or "an" before the word.
WordFacts = Tuple[Tuple[str, str, Tuple[str, ...], Tuple[str, ...]], ...]
DEV_WORD_FACTS: WordFacts = (
    ("category", "{ax} is an animal .", _of("animal"), _of("clothes", "furniture", "vehicle", "kitchen", "body")),
    ("category", "you wear {ax} .", _of("clothes"), _of("animal", "furniture", "vehicle", "food", "nature")),
    ("category", "{ax} is a piece of furniture .", _of("furniture"), _of("animal", "clothes", "food", "body", "nature")),
    ("category", "you can ride in {ax} .", _of("vehicle"), _of("clothes", "food", "body", "kitchen")),
    ("category", "you can eat {ax} .", _of("food"), _of("clothes", "furniture", "vehicle", "body", "nature")),
    ("category", "{ax} is a part of your body .", _of("body"), _of("clothes", "furniture", "vehicle", "food", "kitchen")),
    ("category", "{ax} is a person .", _of("person"), _of("clothes", "furniture", "vehicle", "food", "kitchen", "nature")),
    ("category", "you use {ax} when you eat .", _of("kitchen"), _of("animal", "vehicle", "nature", "clothes")),
    ("action", "you {x} with your eyes .", ("see", "look"), ("hear", "walk", "eat")),
    ("action", "you {x} with your ears .", ("hear", "listen"), ("see", "walk", "eat")),
    ("action", "you {x} with your feet .", ("walk", "run", "kick"), ("see", "hear", "read")),
    ("action", "you {x} a book .", ("read",), ("eat", "drink", "wear")),
    ("action", "you {x} milk .", ("drink",), ("read", "wear", "ride")),
    ("action", "you {x} in a bed .", ("sleep",), ("swim", "drive")),
    ("action", "you {x} a ball .", ("throw", "kick", "catch"), ("drink", "read", "wear")),
    ("action", "you {x} your hands with soap .", ("wash",), ("eat", "read", "throw")),
    ("action", "birds can {x} .", ("fly",), ("read", "drive")),
    ("action", "fish can {x} .", ("swim",), ("fly", "read", "walk")),
    ("opposite", "the opposite of big is {x} .", ("small", "little"), ("hot", "wet", "happy")),
    ("opposite", "the opposite of up is {x} .", ("down",), ("in", "big", "fast")),
    ("opposite", "the opposite of in is {x} .", ("out",), ("up", "sad", "slow")),
    ("opposite", "the opposite of happy is {x} .", ("sad",), ("small", "down", "closed")),
    ("opposite", "the opposite of open is {x} .", ("closed", "shut"), ("sad", "slow", "little")),
    ("opposite", "the opposite of fast is {x} .", ("slow",), ("down", "out", "sad")),
    ("opposite", "the opposite of day is {x} .", ("night",), ("slow", "out", "small")),
    ("property", "grass is {x} .", ("green",), ("blue", "red", "purple")),
    ("property", "the sky is {x} .", ("blue",), ("green", "brown")),
    ("property", "the sun is {x} .", ("hot", "bright", "yellow"), ("cold", "wet", "green")),
    ("property", "at night it is {x} outside .", ("dark",), ("bright", "green")),
    ("property", "a mouse is {x} .", ("small", "little"), ("big", "huge")),
    ("property", "an elephant is {x} .", ("big", "huge"), ("small", "little", "tiny")),
    ("property", "sugar is {x} .", ("sweet",), ("sour", "salty", "bitter")),
    ("property", "a feather is {x} .", ("light", "soft"), ("heavy", "hard")),
)


def real_words(n: int, seed: int, facts: WordFacts = DEV_WORD_FACTS) -> List[Pair]:
    """About `n` pairs per topic that differ in one common word, which makes one right and the other silly."""
    rng = np.random.default_rng(seed)
    out: List[Pair] = []
    for topic in dict.fromkeys(f[0] for f in facts):
        every = [(frame, r, x) for t, frame, right, wrong in facts if t == topic for r in right for x in wrong]
        for i in rng.permutation(len(every))[:n]:
            frame, r, x = every[int(i)]
            good, bad = (frame.format(x=v, ax=f"{w.article(v)} {v}") for v in (r, x))
            out.append(Pair("vocabulary", f"real/{topic}", good, bad))
    return out


# ---------------------------------------------------------------------------
# Questions about a scene
# ---------------------------------------------------------------------------
_NUMBERS = ("none", "one", "two", "three")     # "none" is never right, so it is not offered
_ONSETS, _VOWELS, _CODAS = ("bl", "d", "f", "g", "k", "m", "p", "t", "v", "z", "sn", "gr", "w"), "aeiou", ("ck", "p", "m", "x", "b", "g", "f")


def common_words() -> Tuple[str, ...]:
    """The most frequent words of child-directed speech, most frequent first (see data/SOURCES.md)."""
    return tuple((DATA / "child_words.txt").read_text().split())


def invented_word(rng: np.random.Generator, taken: Sequence[str] = ()) -> str:
    """A word like "blick" or "dax" that is not a common English word."""
    real = {*common_words(), *w.THINGS, *w.QUALITIES, *taken}
    while True:
        word = _pick(rng, _ONSETS) + _pick(rng, _VOWELS) + _pick(rng, _CODAS)
        if word not in real:
            return word


def _scene(rng: np.random.Generator, n: int) -> Tuple[str, ...]:
    return tuple(str(t) for t in rng.choice(w.THINGS, n, replace=False))


def _sentences(text: str) -> List[str]:
    out, words = [], []
    for word in text.split():
        words.append(word)
        if word in (".", "?"):
            out.append(" ".join(words))
            words = []
    return out + ([" ".join(words)] if words else [])


def _choice(rng, section, topic, frame, scene, answer, options, **slots) -> Choice:
    """The last sentence of a frame is the question; what comes before it is context."""
    *context, question = _sentences(frame.format(**slots))
    options = list(options)
    rng.shuffle(options)
    return Choice(section, f"world/{topic}", tuple(scene), tuple(context), question, tuple(options), options.index(answer))


_VOCABULARY_TOPICS = ("word_meaning", "new_word")
# Qualities that some things clearly have and others clearly lack, so that yes and no can be right equally often
_ASKABLE = tuple(q for q in w.QUALITIES if any(w.is_clearly(t, q) for t in w.THINGS) and any(w.is_clearly_not(t, q) for t in w.THINGS))


def _both(thing: str, others: Sequence[str]) -> List[Tuple[str, str]]:
    """Pairs of qualities that the thing has, of which each of the two others has just one, a different one each."""
    mine = w.true_qualities(thing)
    return [(a, b) for a in mine for b in mine if a != b and any(
        w.is_clearly(x, a) and w.is_clearly_not(x, b) and w.is_clearly(y, b) and w.is_clearly_not(y, a)
        for x, y in (others, others[::-1]))]


def scene_questions(n: int, seed: int, frames: Mapping[str, Sequence[str]] = DEV_CHOICE_FRAMES, distinct: bool = True) -> List[Choice]:
    """`n` questions per topic, each with one clearly right answer by `world.profile`. A test asks nothing twice."""
    rng = np.random.default_rng(seed)
    yes_no = ("yes", "no")

    def make(topic: str) -> Optional[Choice]:
        frame = _pick(rng, frames[topic])

        def ask(*a, **k):
            return _choice(rng, "vocabulary" if topic in _VOCABULARY_TOPICS else "understanding", topic, frame, *a, **k)

        if topic in ("word_meaning", "relative_clause", "new_word"):
            scene = _scene(rng, 3 if topic == "relative_clause" else 2)
            t = _pick(rng, scene)
            fits = w.singles_out(t, scene)
            return ask(scene, t, scene, q=_pick(rng, fits), w=invented_word(rng)) if fits else None
        if topic == "negation":
            scene = _scene(rng, 2)
            t = _pick(rng, scene)
            fits = w.singles_out(scene[1 - scene.index(t)], scene)
            return ask(scene, t, scene, q=_pick(rng, fits)) if fits else None
        if topic == "two_qualities":
            # Each of the others has one of the two, so both words matter; and each thing in the
            # scene could have been the one, so that no thing is the answer more often than another
            scene = _scene(rng, 3)
            fits = {t: _both(t, [o for o in scene if o != t]) for t in scene}
            if not all(fits.values()):
                return None
            t = _pick(rng, scene)
            a, b = _pick(rng, fits[t])
            return ask(scene, t, scene, q=a, q2=b)
        if topic == "either_or":        # the word asked about is right as often as wrong, whichever word it is
            right, wrong = _pick(rng, sorted(w.OPPOSITE.items()))
            fits = [t for t in w.THINGS if w.is_clearly(t, right) and w.is_clearly_not(t, wrong)]
            if not fits:
                return None
            a, b = (right, wrong) if rng.random() < 0.5 else (wrong, right)
            t = _pick(rng, fits)
            return ask((t,), right, (a, b), n=t, q=a, q2=b)
        if topic in ("yes_no", "pronoun", "negated_question"):
            q, truth = _pick(rng, _ASKABLE), bool(rng.random() < 0.5)
            t = _pick(rng, [t for t in w.THINGS if (w.is_clearly if truth else w.is_clearly_not)(t, q)])
            scene = [t, _pick(rng, [o for o in w.THINGS if o != t])]
            rng.shuffle(scene)
            says_yes = truth != (topic == "negated_question")
            return ask(scene, "yes" if says_yes else "no", yes_no, n=t, q=q)
        if topic == "change":           # what was just said counts for more than what is usual
            t = _pick(rng, w.THINGS)
            fits = [q for q in w.OPPOSITE if w.is_clearly_not(t, q)]
            if not fits:
                return None
            q = _pick(rng, fits)
            truth = bool(rng.random() < 0.5)
            return ask((t,), "yes" if truth else "no", yes_no, n=t, q=q, q2=q if truth else w.OPPOSITE[q])
        if topic == "new_thing":        # a thing that is only described, never seen
            t = _pick(rng, w.THINGS)
            a, b = (str(x) for x in rng.choice(sorted(w.OPPOSITE), 2, replace=False))
            if w.OPPOSITE[a] == b:
                return None
            asked = _pick(rng, (a, b, w.OPPOSITE[a], w.OPPOSITE[b]))
            return ask((t,), "yes" if asked in (a, b) else "no", yes_no, w=invented_word(rng), q=a, q2=b, q3=asked)
        if topic == "order":
            scene = _scene(rng, 3)
            i = int(rng.integers(3))
            return ask(scene, scene[i], scene, place=("first", "second", "last")[i])
        if topic in ("place_told", "who_does", "who_gets"):
            scene = _scene(rng, 2)
            a, b = scene if rng.random() < 0.5 else scene[::-1]    # so that the order in the scene says nothing
            side = _pick(rng, ("left", "right"))
            right = {"who_does": a, "who_gets": b}.get(topic, b if side == "right" else a)
            return ask(scene, right, scene, n=a, n2=b, side=side)
        if topic in ("all_of_them", "how_many"):    # every count is as likely as any other, whatever the quality
            q = _pick(rng, w.QUALITIES)
            have = [t for t in w.THINGS if w.is_clearly(t, q)]
            lack = [t for t in w.THINGS if w.is_clearly_not(t, q)]
            count = int(rng.integers(1, 4)) if topic == "how_many" else 3 if rng.random() < 0.5 else int(rng.integers(1, 3))
            if len(have) < 3 or len(lack) < 2:
                return None
            scene = [*rng.choice(have, count, replace=False), *rng.choice(lack, 3 - count, replace=False)]
            scene = tuple(str(x) for x in rng.permutation(scene))
            if topic == "how_many":
                return ask(scene, _NUMBERS[count], _NUMBERS[1:], q=q)
            return ask(scene, "yes" if count == 3 else "no", yes_no, q=q)
        raise ValueError(topic)

    out: List[Choice] = []
    for topic in frames:
        made: List[Choice] = []
        while len(made) < n:
            item = make(topic)
            if item is not None and not (distinct and item in made):
                made.append(item)
        out += made
    return out


def speaking_prompts(n: int, seed: int, frames: Mapping[str, Sequence[str]] = DEV_SPEAK_FRAMES, distinct: bool = True) -> List[Speak]:
    """`n` prompts per topic, to be answered in the model's own words."""
    rng = np.random.default_rng(seed)
    out: List[Speak] = []
    for topic in frames:
        made: List[Speak] = []
        while len(made) < n:
            scene = _scene(rng, 2)
            t = _pick(rng, scene)
            slots: Dict[str, str] = {"n": t}
            q = ""
            if topic == "sense":
                q = _pick(rng, ("feel", "taste", "look", "sound"))
                if not any(w.SENSE_OF[x] == q for x in w.true_qualities(t)):
                    continue
                slots["s"] = q
            elif topic == "confirm":      # yes as often as no, whichever quality is asked about
                q, truth = _pick(rng, _ASKABLE), bool(rng.random() < 0.5)
                t = _pick(rng, [x for x in w.THINGS if (w.is_clearly if truth else w.is_clearly_not)(x, q)])
                scene = tuple(str(x) for x in rng.permutation([t, _pick(rng, [o for o in w.THINGS if o != t])]))
                slots.update(n=t, q=q)
            elif topic == "name":
                fits = w.singles_out(t, scene)
                if not fits:
                    continue
                slots["q"] = q = _pick(rng, fits)
            *context, prompt = _sentences(_pick(rng, frames[topic]).format(**slots))
            item = Speak("speaking", f"world/{topic}", scene, tuple(context), prompt, t, "describe" if topic == "sense" else topic, q)
            if not (distinct and item in made):
                made.append(item)
        out += made
    return out


# ---------------------------------------------------------------------------
# The practice test
# ---------------------------------------------------------------------------
DEV_SEED = 20_261
DEV_PER_TOPIC = 30


def published_grammar(name: str = "grammar_dev.json.gz") -> List[Pair]:
    """Pairs sampled from Zorro and BLiMP (see data/SOURCES.md)."""
    rows = json.loads(gzip.decompress((DATA / name).read_bytes()))
    return [Pair("grammar", topic, good, bad) for topic, good, bad in rows]


def dev_items() -> List[Item]:
    n = DEV_PER_TOPIC
    return [
        *real_words(n, DEV_SEED + 1), *scene_questions(n, DEV_SEED + 2),
        *world_grammar(n, DEV_SEED + 3), *published_grammar(), *speaking_prompts(n, DEV_SEED + 4),
    ]
