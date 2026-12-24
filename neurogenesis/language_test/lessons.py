"""
A textbook of the brain's world in plain English, for learners that only read.

The text baselines (n-gram, small transformer) cannot see, touch or taste, so they learn about the
world from these lines: scenes with questions and answers, and plain statements. Any model may be
raised on them. Their wordings differ from those of the practice test and of the locked final test;
keep it that way when adding to them.

    for line in world_text(20_000, seed=0): ...
    i see an apple and some coffee . which of the two is hot ? the coffee .
"""

from __future__ import annotations

from typing import List

import numpy as np

from neurogenesis.language_test import items as it
from neurogenesis.language_test import world as w

CHOICE_FRAMES: it.Frames = {
    "word_meaning": ("which of them is {q} ?", "point to the {q} one .", "what here is {q} ?"),
    "new_word": ("the word {w} means {q} . point to the {w} one .", "{w} is another word for {q} . what here is {w} ?"),
    "negation": ("which of them is not {q} ?", "point to the one that is not {q} ."),
    "two_qualities": ("which of them is both {q} and {q2} ?", "point to the one that is {q} and {q2} ."),
    "relative_clause": ("what do we call the one that is {q} ?", "there is a thing that is {q} . what is it ?"),
    "either_or": ("the {n} , is it {q} or {q2} ?", "would you call the {n} {q} or {q2} ?"),
    "yes_no": ("the {n} is {q} , right ?", "would you call the {n} {q} ?"),
    "negated_question": ("the {n} is not {q} , right ?", "am i right that the {n} is not {q} ?"),
    "pronoun": ("take the {n} . would you call it {q} ?", "here is the {n} . it is {q} , right ?"),
    "change": ("today the {n} is {q} . would you call the {n} {q2} ?", "someone made the {n} {q} . the {n} is {q2} , right ?"),
    "new_thing": ("every {w} is {q} and {q2} . would you call the {w} {q3} ?",),
    "order": ("what comes {place} ?", "name the {place} one ."),
    "place_told": ("on the left is the {n} and on the right is the {n2} . which one is on the {side} ?",),
    "who_does": ("the {n} pushes the {n2} . what is pushing ?", "the {n} bumps into the {n2} . what does the bumping ?",
                 "the {n2} is pushed by the {n} . what is pushing ?", "the {n2} is bumped by the {n} . what does the bumping ?"),
    "who_gets": ("the {n} pushes the {n2} . what is pushed ?", "the {n} bumps into the {n2} . what is bumped into ?",
                 "the {n2} is pushed by the {n} . what is pushed ?", "the {n2} is bumped by the {n} . what is bumped ?"),
    "all_of_them": ("is every one of them {q} ?", "they are all {q} , right ?"),
    "how_many": ("count the {q} ones .", "what number of them is {q} ?"),
}
SPEAK_FRAMES: it.Frames = {
    "describe": ("say something about the {n} .", "describe the {n} ."),
    "sense": ("say how the {n} {s}s .", "the {n} , how does it {s} ?"),
    "confirm": ("the {n} is {q} , right ?", "would you call the {n} {q} ?"),
    "name": ("which of them is {q} ?", "point to the {q} one ."),
}
_VERB = {"look": "looks", "feel": "feels", "taste": "tastes", "sound": "sounds"}


def reference_reply(item: it.Speak, rng: np.random.Generator) -> str:
    """One good answer to a speaking prompt; there are many others."""
    t = item.about
    if item.wants == "name":
        return f"the {t} ."
    if item.wants == "confirm":
        if w.is_clearly(t, item.quality):
            return f"yes , the {t} is {item.quality} ."
        other = w.OPPOSITE.get(item.quality)
        return f"no , the {t} is {other} ." if other and w.is_clearly(t, other) else f"no , the {t} is not {item.quality} ."
    fits = [q for q in w.true_qualities(t) if not item.quality or w.SENSE_OF[q] == item.quality]
    said = [str(q) for q in rng.choice(fits, min(2, len(fits)), replace=False)]
    verb = _VERB[item.quality] if item.quality else "is"
    return f"the {t} {verb} {' and '.join(said)} ."


def _statements(rng: np.random.Generator) -> str:
    t = it._pick(rng, w.THINGS)
    kind = int(rng.integers(6))
    q = it._pick(rng, w.true_qualities(t))
    if kind == 0:
        return f"the {t} is {q} ."
    if kind == 1:
        return f"the {t} {_VERB[w.SENSE_OF[q]]} {q} ."
    if kind == 2:
        return f"the {t} is not {it._pick(rng, w.false_qualities(t))} ."
    if kind == 3:
        return f"here is {w.article(t)} {t} . it is {q} ."
    if t in w.MASS:
        return f"i have some {t} . the {t} is {q} ."
    if kind == 4:
        return f"i see two {w.plural(t)} . the {w.plural(t)} are {q} ."
    return f"this is {w.article(t)} {q} {t} ."


def answer_text(word: str) -> str:
    """How an answer is written in these lessons: "the apple ." for a thing, "yes ." for anything else."""
    return f"the {word} ." if word in w.THINGS else f"{word} ."


def world_text(n: int, seed: int) -> List[str]:
    """`n` lines: half of them questions about a scene with the answer, a quarter free answers, a quarter statements."""
    rng = np.random.default_rng(seed)
    per = max(1, n // (2 * len(CHOICE_FRAMES)))
    lines = [
        " ".join((w.scene_sentence(x.scene), *x.context, x.question, answer_text(x.options[x.answer])))
        for x in it.scene_questions(per, seed + 700_000, CHOICE_FRAMES, distinct=False)
    ]
    per = max(1, n // (4 * len(SPEAK_FRAMES)))
    lines += [
        " ".join((w.scene_sentence(x.scene), *x.context, x.prompt, reference_reply(x, rng)))
        for x in it.speaking_prompts(per, seed + 700_001, SPEAK_FRAMES, distinct=False)
    ]
    lines += [_statements(rng) for _ in range(max(0, n - len(lines)))]
    return [lines[int(i)] for i in rng.permutation(len(lines))][:n]
