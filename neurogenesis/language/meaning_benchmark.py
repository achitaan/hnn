"""
Does the brain understand a word it was never taught, from what it knows about words?

Yes-or-no questions ("is the apple scarlet ?") and choices ("which one is scarlet ?") about two
things in view, with the words of `held_out_words` and the wordings SECOND, which no lesson uses.
A reply is right, a question back ("what does scarlet mean ?") or wrong. For words that mean no
quality it can sense, the desired outcome is "asked". There is no correct yes, no or object name.

  with        with the word store: every word learned by heart
  dictionary  without the store, but with a dictionary to look words up in
  both        what the store leaves open is looked up
  without     with neither, so that it can only ask
  told        with neither, but told what the word means (the quality itself is used instead),
              which shows how well the brain does once it understands the word

Seeds follow `fair_benchmark`. Raised brains and the taught word store are kept in /tmp.

    python3 -m neurogenesis.language.meaning_benchmark            # tuning seeds and words
    python3 -m neurogenesis.language.meaning_benchmark --final --out results/words_meaning_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.conversation import held_out_wordings
from neurogenesis.conversation.benchmark import QUALITIES, _Bookkeeper, raised_brain
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.language import held_out_words
from neurogenesis.language.dictionary import Dictionary
from neurogenesis.language.word_store import WordStore, real_words, taught_store
from neurogenesis.transformer.episodes import tokenize_text
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.sensory_world import CORE_CONCEPTS

NONE = "none"


def word_list(final: bool) -> List[Tuple[str, str]]:
    """(word, quality it means or NONE). Qualities that the conversation benchmark leaves out are left out here."""
    out = []
    for group, words in (held_out_words.FINAL if final else held_out_words.DEV).items():
        quality = next((q for q in group.split(" or ") if q in QUALITIES), None)
        if group == NONE or quality is not None:
            out += [(w, quality or NONE) for w in words.split()]
    return out


def _questions(word: str, quality: str, book: _Bookkeeper) -> List[Tuple[str, List[str], str, Optional[str]]]:
    """Question kind, scene, wording and target. An unknown quality has no target."""
    out = []
    for truth in ("yes", "no", "which"):
        for _ in range(200):
            scene = [str(x) for x in book.rng.choice(CORE_CONCEPTS, 2, replace=False)]
            a, b = (1.0, 0.0) if quality == NONE else (book.values[t][quality] for t in scene)
            if truth == "which" and a >= 0.6 and a - b >= 0.45 or truth == "yes" and a >= 0.6 or truth == "no" and (a <= 0.25 or quality == NONE):
                break
        else:
            continue
        thing = scene[0]
        if book.rng.random() < 0.5:
            scene.reverse()
        if truth == "which":
            question = book.pick([w for w in book.wordings["identify"] if "{r}" not in w])
            right = thing
        else:
            question = book.pick(book.wordings["confirm"]).replace("{r}", f"the {thing}")
            right = truth
        out.append((truth, scene, question.replace("{q}", "{w}"), None if quality == NONE else right))
    return out


def _judge(reply: str, kind: str, right: Optional[str], word: str) -> str:
    words = tokenize_text(reply)
    if words[:2] == ["i", "think"]:
        # Conversation can explain a guess before answering. A partial explanation
        # or a guess about a different word cannot stand in for an answer.
        if words[:4] != ["i", "think", word, "means"] or "." not in words or words.index(".") < 5:
            return "wrong"
        words = words[words.index(".") + 1:]
    if words == ["what", "does", word, "mean", "?"]:
        return "asked"
    if right is None or "?" in words:
        return "wrong"
    if kind == "which":
        names = set(words).intersection(CORE_CONCEPTS)
        return "right" if names == {right} and not {"no", "not"}.intersection(words) else "wrong"
    return "right" if words[:1] == [right] else "wrong"


def run_brain(job: Tuple[int, bool, str, str]) -> Dict[str, Any]:
    seed, final, brains, store_path = job
    talk = learn_to_converse(raised_brain(seed, Path(brains)), seed)
    store, book_of_words = WordStore.load(store_path), Dictionary()
    book = _Bookkeeper(seed, held_out_wordings.SECOND, held_out_wordings.SECOND_REFERENCES)
    tally: Dict[str, Dict[str, List[str]]] = {}
    understood: Dict[str, Dict[str, Optional[str]]] = {way: {} for way in ("with", "dictionary", "both")}
    skipped: List[str] = []
    for word, quality in word_list(final):
        if talk.listener.sort_of(word) != "<new>":
            skipped.append(word)    # it came up in the lessons
            continue
        for kind, scene, question, right in _questions(word, quality, book):
            for way in (*understood, "without", "told"):
                if way == "told" and quality == NONE:
                    continue
                fresh: Conversation = copy.deepcopy(talk)     # what one question teaches does not leak into the next
                fresh.words = store if way in ("with", "both") else None
                fresh.dictionary = book_of_words if way in ("dictionary", "both") else None
                fresh.say(" ".join(f"i see a {t} ." for t in scene))
                asked_word = quality if way == "told" else word
                reply = fresh.say(question.replace("{w}", asked_word))
                if reply.simultaneous_count:
                    raise AssertionError("simultaneous spikes")
                group = "no quality" if quality == NONE else kind
                tally.setdefault(way, {}).setdefault(group, []).append(_judge(reply.text, kind, right, asked_word))
                if way in understood:
                    understood[way][word] = fresh.worked_out.get(word, understood[way].get(word))
    share = {
        way: {g: {k: float(np.mean([x == k for x in v])) for k in ("right", "asked", "wrong")} for g, v in groups.items()}
        for way, groups in tally.items()
    }
    return {"seed": seed, "share": share, "taken_to_mean": understood, "not_new": skipped}


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="the final seeds and words, only to report a finished change")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains")
    ap.add_argument("--store", type=Path, default=Path("/tmp/neurogenesis_all_words.npz"), help="where the taught words are kept")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    taught_store(args.store, len(real_words()))    # about 10 minutes the first time
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers) as pool:
        brains = list(pool.map(run_brain, [(s, args.final, args.brains, str(args.store)) for s in seeds]))
    summary: Dict[str, Any] = {}
    for way, groups in brains[0]["share"].items():
        print(way)
        for g in groups:
            row = {k: [float(f([b["share"][way][g][k] for b in brains])) for f in (np.mean, np.std)] for k in ("right", "asked", "wrong")}
            summary.setdefault(way, {})[g] = row
            print(f"  {g:12s}" + "".join(f"{k} {100 * m:5.1f}±{100 * sd:4.1f}   " for k, (m, sd) in row.items()))
    for way, meant in brains[0]["taken_to_mean"].items():
        listed = {w: q for w, q in word_list(args.final) if w in meant}
        real = [w for w in listed if listed[w] != NONE]
        print(f"{way}: {len(real)} words with a quality: worked out rightly {np.mean([meant[w] == listed[w] for w in real]):.1%}, "
              f"wrongly {np.mean([meant[w] not in (None, listed[w]) for w in real]):.1%}; "
              f"{len(listed) - len(real)} without: taken to mean one {np.mean([meant[w] is not None for w in listed if listed[w] == NONE]):.1%}")
    if args.out:
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": brains}, indent=1))


if __name__ == "__main__":
    main()
