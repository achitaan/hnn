"""
Scoring: one number per topic, per section and overall.

A section's score is the mean over its sources (the brain's world, real words, Zorro, BLiMP) of the
mean over each source's topics, so that a source with many topics does not drown the others. The
overall score is the mean of the four sections. A model that cannot judge sentences gets 50% on
sentence pairs, which is what guessing gets, and the result says so.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from neurogenesis.language_test import world as w
from neurogenesis.language_test.items import SECTIONS, Choice, Item, Pair, Speak
from neurogenesis.language_test.models import Model, words_of

_VERBS = frozenset("is are feels tastes looks sounds feel taste look sound see has have".split())
_ALL_QUALITIES = frozenset(w.SENSE_OF)


def claims(words: Sequence[str]) -> List[Tuple[str, bool]]:
    """Each quality the reply mentions, and whether it says the thing has it ("not hot": no)."""
    return [(x, "not" not in words[max(0, i - 2):i]) for i, x in enumerate(words) if x in _ALL_QUALITIES]


def is_sentence(words: Sequence[str], short_is_fine: bool) -> bool:
    """A loose check of form: it ends with a full stop, stutters nowhere, and unless a short answer will do, has a verb."""
    if not words or words[-1] != "." or any("<" in x or "_" in x for x in words) or "?" in words:
        return False
    if any(a == b for a, b in zip(words, words[1:])):
        return False
    return short_is_fine or (len(words) >= 4 and bool(_VERBS & set(words)))


def check_reply(item: Speak, reply: str) -> Dict[str, bool]:
    """Whether a free reply answers the prompt, says only true things, and is a sentence."""
    words = words_of(reply)
    others = [t for t in w.THINGS if t in words and t != item.about]
    said = claims(words)
    false = [q for q, has in said if (w.is_clearly_not if has else w.is_clearly)(item.about, q)]
    true = [q for q, has in said if (w.is_clearly if has else w.is_clearly_not)(item.about, q)]
    if item.wants == "name":
        answers = item.about in words and not others
    elif item.wants == "confirm":
        verdict = [x for x in words if x in ("yes", "no")]
        answers = len(set(verdict)) == 1 and (verdict[0] == "yes") == w.is_clearly(item.about, item.quality) and not others
    else:
        fitting = [q for q in true if not item.quality or w.SENSE_OF[q] == item.quality]
        answers = bool(fitting) and not others
    form = is_sentence(words, short_is_fine=item.wants != "describe")
    return {"answers": bool(answers), "true": not false, "sentence": form, "right": bool(answers and not false and form)}


def _shape(reply: str) -> str:
    return " ".join("N" if x in w.THINGS else "Q" if x in _ALL_QUALITIES else x for x in words_of(reply))


def evaluate(model: Model, items: Sequence[Item], keep_replies: bool = False) -> Dict[str, Any]:
    hits: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    spoken: Dict[str, List[float]] = defaultdict(list)
    replies: List[Tuple[str, str]] = []

    pairs = [x for x in items if isinstance(x, Pair)]
    marks = model.judge([s for x in pairs for s in (x.good, x.bad)]) if pairs else []
    for i, x in enumerate(pairs):
        if marks is None:
            hits[x.section, x.topic].append(0.5)
        else:
            good, bad = marks[2 * i], marks[2 * i + 1]
            hits[x.section, x.topic].append(1.0 if good > bad else 0.5 if good == bad else 0.0)
    for x in items:
        if isinstance(x, Choice):
            hits[x.section, x.topic].append(float(model.choose(x) == x.answer))
        elif isinstance(x, Speak):
            reply = model.speak(x)
            checked = check_reply(x, reply)
            hits[x.section, x.topic].append(float(checked["right"]))
            for k, v in checked.items():
                spoken[k].append(float(v))
            replies.append((x.prompt, reply))

    out = _summed_up({f"{s}/{t}": {"score": float(np.mean(v)), "n": len(v)} for (s, t), v in hits.items()})
    out.update(model=model.name, judges_sentences=marks is not None, pair_topics=sorted({f"{x.section}/{x.topic}" for x in pairs}))
    if replies:
        shapes = {_shape(r) for _, r in replies}
        out["speaking"] = {**{k: float(np.mean(v)) for k, v in spoken.items()}, "different_sentence_shapes": len(shapes), "replies": len(replies)}
        if keep_replies:
            out["examples"] = replies
    return out


def _summed_up(topics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    sources: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for name, topic in topics.items():
        section, source, _ = name.split("/", 2)
        sources[section][source].append(topic["score"])
    parts = {f"{s}/{src}": float(np.mean(v)) for s, by in sources.items() for src, v in by.items()}
    sections = {s: float(np.mean([np.mean(v) for v in sources[s].values()])) for s in SECTIONS if s in sources}
    return {"overall": float(np.mean(list(sections.values()))), "sections": sections, "parts": parts, "topics": topics}


def without_judging(result: Dict[str, Any]) -> Dict[str, Any]:
    """The same result had the model not judged sentence pairs: those count as guessed."""
    topics = {k: {**v, "score": 0.5} if k in result["pair_topics"] else v for k, v in result["topics"].items()}
    return {**result, **_summed_up(topics), "judges_sentences": False}


def averaged(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean and spread over several brains of the same kind."""
    def both(values: Sequence[float]) -> List[float]:
        return [round(float(np.mean(values)), 4), round(float(np.std(values)), 4)]

    first = runs[0]
    out: Dict[str, Any] = {
        "model": first["model"], "brains": len(runs), "judges_sentences": first["judges_sentences"],
        "overall": both([r["overall"] for r in runs]),
        "sections": {k: both([r["sections"][k] for r in runs]) for k in first["sections"]},
        "parts": {k: both([r["parts"][k] for r in runs]) for k in first["parts"]},
        "topics": {k: both([r["topics"][k]["score"] for r in runs]) for k in first["topics"]},
    }
    if "speaking" in first:
        out["speaking"] = {k: both([r["speaking"][k] for r in runs]) for k in first["speaking"]}
    return out
