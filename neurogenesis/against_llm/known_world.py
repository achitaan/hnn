"""
The brain against language models in the small world that it was raised in, with what it knows of that world in the prompt.

  talk      ten-turn conversations in wordings no lesson uses (`conversation.benchmark`)
  which     which thing is meant: "the soft one", "the one that is not hot", "the one next to the bell" (`transformer.word_learning`)
  untold    descriptions of things that were never told (`fair_benchmark`)
  language  the shared language test (`language_test`), every `EVERY`th question
  science   school science questions (ARC), which the brain cannot know: here a language model should win

What a thing is like is told when it is there, as the brain senses it then. Every kind of question has an example of a good answer, and
the model may think in a few words where that helped it on practice questions. Whatever is chosen, it is chosen in words, so that it
works behind an API as well.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from neurogenesis.against_llm.chat import Chats, ask_each
from neurogenesis.conversation.benchmark import WORDINGS, make_up
from neurogenesis.language_test import lock, scoring
from neurogenesis.language_test.items import Choice, Pair, Speak, dev_items
from neurogenesis.language_test.models import Model
from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.episodes import (
    ReasoningEpisode, build_reasoning_datasets, concept_sensory_profile, expected_action_attributes, format_grounded_response, tokenize_text)
from neurogenesis.transformer.fair_benchmark import _actions_for, build_fair_questions
from neurogenesis.transformer.word_learning import build_word_lessons
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS

PARTS = ("talk", "which", "untold", "language", "science")
EVERY = 4
DONE = {"taste_bite": "taste", "touch_feel": "touch", "look_see": "look", "listen_hear": "listen", "safety_check": "is it safe"}

RULE = ("You are in a small world with a few things in front of you. With each question you get a list of what each thing is like. "
        "What is not in the list of a thing, it is not.")


def as_people_write(sentence: str) -> str:
    sentence = re.sub(r" ([.,?!;])", r"\1", sentence).replace(" i ", " I ").replace(" i'", " I'")
    sentence = re.sub(r"^i\b", "I", sentence)
    return sentence[0].upper() + sentence[1:]


def what_it_is_like(thing: str) -> str:
    level = concept_sensory_profile(CONCEPT_SPECS[thing])
    little = ", ".join(q for q in ATTRIBUTE_WORDS if 0.5 <= level[q] < 0.7)
    return f"{thing}: {', '.join(q for q in ATTRIBUTE_WORDS if level[q] >= 0.7)}" + (f" (a little: {little})" if little else "")


def in_front(things: Sequence[str]) -> str:
    return ("In front of you, from left to right: " + ", ".join(f"{i + 1}. {t}" for i, t in enumerate(things))
            + ".\nWhat you see and feel of them:\n" + "\n".join(what_it_is_like(t) for t in things))


def descriptions(thing: str, without: Sequence[Tuple[str, str]] = ()) -> str:
    return " ".join(f"{DONE[a]}: \"{format_grounded_response(thing, a, expected_action_attributes(CONCEPT_SPECS[thing], a, max_k=2))}\""
                    for a in _actions_for(thing) if (thing, a) not in without)


def _named(reply: str, options: Sequence[str]) -> int:
    """Which option comes first in it; -1 for none."""
    found = [(m.start(), -len(o), i) for i, o in enumerate(options) if (m := re.search(rf"(?<!\w){re.escape(o.lower())}(?!\w)", reply.lower()))]
    return min(found)[2] if found else -1


# -- Conversations ---------------------------------------------------------------------------------

TALK = RULE.replace("With each question you get a list of what each thing is like", "When a thing is there for the first time, you get a list of what it is like, and what you say when you taste, touch, look at or listen to it") + """

You are talking with somebody about a few things in front of you, which stand in a row in the order in which you were told about them. Always reply with one short sentence like in the example, in lower case. What you are told in the talk goes before the lists. If somebody does something with a thing or asks how it tastes, feels, looks or sounds, or if it is safe, say the sentence for that thing and that sense. "The one next to the bell", "the first one", "the soft one", "it" and "the other one" are ways to say which thing is meant: work that out and say its name. If asked the same about another thing, answer the last question again for that thing. "A vag is dry and loud" tells you about a new thing: repeat it. If somebody uses an invented word that you were not told, ask what it means (never ask that about ordinary words such as spicy or crunchy), and when you are told, answer the question from before.

Before each reply write a short note in square brackets: what is here now, in order, and which one is meant. Only the things in the row can be meant, never another one.

Example of a talk:
"here is a rock , a pillow and a lemon ." -> [here: 1 rock, 2 pillow, 3 lemon; all] i see a rock , a pillow and a lemon .
"i touch the soft one ." -> [here: 1 rock, 2 pillow, 3 lemon; soft: pillow] it is the pillow , it feels dry and soft .
"and the one next to the lemon ?" -> [here: 1 rock, 2 pillow, 3 lemon; next to 3: pillow] it is the pillow , it feels dry and soft .
"and the first one ?" -> [here: 1 rock, 2 pillow, 3 lemon; first: rock] it is the rock , it feels hard and dry .
"is the last one sour ?" -> [here: 1 rock, 2 pillow, 3 lemon; last: lemon, sour] yes , the lemon is sour .
"what about the hard dry one ?" -> [here: 1 rock, 2 pillow, 3 lemon; hard and dry: rock, not sour] no , the rock is not sour .
"which one is yellow ?" -> [here: 1 rock, 2 pillow, 3 lemon; yellow: lemon] it is the lemon .
"the pillow is wet now ." -> [here: 1 rock, 2 pillow now wet, 3 lemon; told] the pillow is wet now .
"is the pillow dry ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon; pillow, not dry any more] no , the pillow is not dry .
"is the rock snib ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon; snib: never heard] what does snib mean ?
"it means hard ." -> [snib means hard; rock, hard] yes , the rock is snib .
"dax means yellow ." -> [dax means yellow] dax means yellow .
"which one is dax ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon; yellow: lemon] it is the lemon .
"a vag is loud and dry ." -> [a new thing, told: vag loud, dry] a vag is loud and dry .
"is the vag quiet ?" -> [vag loud, so not quiet] no , the vag is not quiet .
"here comes a bell ." -> [here: 1 rock, 2 pillow now wet, 3 lemon, 4 bell; new] i see a bell .
"is the first one safe ?" -> [here: 1 rock, 2 pillow now wet, 3 lemon, 4 bell; first: rock] the rock is safe , hard and dry .
"the rock went away ." -> [here: 1 pillow now wet, 2 lemon, 3 bell; gone: rock] the rock is gone ."""


def talk(chats: Chats, seeds: Sequence[int], final: bool, conversations: int = 4) -> Dict[str, List[bool]]:
    wordings = WORDINGS["final" if final else "third"]
    talks = [make_up(1000 * s + k + 500_000, *wordings) for s in seeds for k in range(conversations)]
    chats.share(TALK)
    marks: Dict[str, List[bool]] = {}

    def senses(turn: Any) -> str:
        new = [w for w in tokenize_text(turn.text) if w in CORE_CONCEPTS] if turn.kind in ("scene", "thing arrives") else []
        return "".join(f"\n({what_it_is_like(t)}. {descriptions(t)})" for t in new)

    def say(said: Dict[int, str]) -> Dict[int, str]:
        return {i: re.sub(r"\[[^\]]*\]|\[.*$", "", r.lower().replace("*", "")).strip() for i, r in chats.say(said, 90, "\n").items()}

    for start in range(0, len(talks), chats.at_once):
        some = talks[start:start + chats.at_once]
        fine = [True] * len(some)
        for n in range(max(map(len, some))):
            turns = {i: t[n] for i, t in enumerate(some) if n < len(t)}
            replies = say({i: t.text + senses(t) for i, t in turns.items()})
            if asks := {i: t.answer for i, t in turns.items() if t.answer is not None and replies[i].startswith("what does")}:
                replies.update(say(asks))
            for i, t in turns.items():
                ok = bool(t.right(replies[i]))
                fine[i] &= ok
                marks.setdefault("every turn", []).append(ok)
        marks.setdefault("flawless conversations", []).extend(fine)
        for i in range(len(some)):
            chats.over(i)
    return marks


# -- Which one is meant -------------------------------------------------------------------------------

WHICH = RULE + """

Things stand in a row. Somebody says a sentence that points out one of them. Say which thing is meant. "Next to", "beside" and "near" mean directly at its side in the row; "left of" and "before" directly at its left; "right of" and "after" directly at its right. "The hotter one" is the hottest one in the row. Some words mean the same: juicy and liquid mean wet; solid means hard; fluffy means soft; spiky and prickly mean sharp; noisy means loud; silent means quiet; crispy means crunchy; icy, cool and freezing mean cold; warm and burning mean hot; food means edible; dangerous means hazard. The sentence always fits exactly one thing: take the one it fits best."""


def which(chats: Chats, seeds: Sequence[int], per_kind: int = 4) -> Dict[str, List[bool]]:
    kinds = ("quality", "position", "two_qualities", "not", "quality_not", "relation")
    rows = [q for s in seeds for q in build_word_lessons(build_reasoning_datasets(seed=s)["train"], per_kind * len(kinds), s, kinds, held_out=True)]
    chats.share(WHICH)
    replies = ask_each(chats, [
        f"{in_front(q.scene)}\nSentence: \"{as_people_write(q.question + ' .')}\"\nWhich thing is meant? Work it out in one or two short sentences: first check each "
        "thing for the quality, then the place in the row. End with a line \"Answer: \" and the name of the thing." for q in rows], 130)
    marks: Dict[str, List[bool]] = {}
    for q, reply in zip(rows, replies):
        marks.setdefault(q.kind, []).append(_named(reply.lower().rsplit("answer:", 1)[-1], q.scene) == q.target_slot)
    return marks


# -- Descriptions never told ----------------------------------------------------------------------------

def _true_of(thing: str) -> List[str]:
    """The qualities that marking a description accepts."""
    out = []
    for a in ATTRIBUTE_WORDS:
        for act in _actions_for(thing):
            attrs = tuple(expected_action_attributes(CONCEPT_SPECS[thing], act, max_k=2))
            episode = ReasoningEpisode("", act, "", "", (thing,), 0, thing, act, attrs, "")
            if not _score_generation(f"it is the {thing} , {a} .", ["it", "is", "the", thing, ",", a, "."], episode)["hallucinated"]:
                out.append(a)
                break
    return out


def untold(chats: Chats, seeds: Sequence[int], questions: int = 8, folds: int = 4) -> Dict[str, List[bool]]:
    marks: List[bool] = []
    for seed in seeds:
        every = [(c, a) for c in CORE_CONCEPTS for a in _actions_for(c)]
        order = np.random.default_rng(seed + 80_000).permutation(len(every))
        held = [every[int(i)] for i in order[seed % folds::folds]]            # as in `fair_benchmark.untold_learners`
        asked = [q for q in build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS) if (q.target_noun, q.action_mode) in held]
        asked = [asked[int(i)] for i in np.random.default_rng(seed).permutation(len(asked))[:questions]]
        chats.share(
            "You are in a small world with 24 things. This is all that each of them is like:\n" + "\n".join(f"{t}: {', '.join(_true_of(t))}" for t in CORE_CONCEPTS)
            + "\n\nThis is what people say when they do something with them:\n" + "\n".join(f"{t} - {descriptions(t, held)}" for t in CORE_CONCEPTS)
            + "\n\nSomebody does something with one of the things in front of you. First find out which thing is meant, then reply with only the one sentence for that "
              "thing and what is done with it: eating or biting is taste, asking if it is safe is \"is it safe\". For some of them you were never told the sentence: make it in the same "
              "form, from what the thing is like and from the sentences about other things. Use two words from the lists that are true of the thing and fit what is done.\n"
              "Example: \"I see a pillow next to a rock. I touch the soft one.\" -> it is the pillow , it feels dry and soft .")
        replies = ask_each(chats, [
            f"{in_front(q.scene_entities)}\n{as_people_write(q.prompt.split(' . ', 1)[1])}\nReply for the thing that is meant, and for this sense: {DONE[q.action_mode]}." for q in asked], 30, "\n")
        marks += [bool(_score_generation(r.lower(), tokenize_text(r.lower()), q)["grounded_sentence_ok"]) for q, r in zip(asked, replies)]
    return {"never told": marks}


# -- The shared language test ------------------------------------------------------------------------------

def language(chats: Chats, final: bool, every: int = EVERY) -> Dict[str, List[bool]]:
    items = (lock.final_items() if final else dev_items())[::every]
    told = lambda x: "\nYou are told: " + as_people_write(" ".join(x.context)) if x.context else ""
    chats.share(RULE + "\n\nAnswer each question about the things in front of you, or about what you are told. What you are told goes before the list. Answer with one word: one of the options.")
    choices = [x for x in items if isinstance(x, Choice)]
    chosen = ask_each(chats, [f"{in_front(x.scene)}{told(x)}\n{as_people_write(x.question)}\nOptions: {', '.join(x.options)}" for x in choices], 12, "\n")
    chats.share(RULE + "\n\nAnswer in one short full sentence with a full stop. Name the thing you mean, and only that thing. Say only qualities that are in its list not in brackets. If "
                "asked about one sense, name a quality of that sense (hard and wet are felt, colours are seen, sweet is tasted, loud is heard). If asked yes or no, begin with yes or no.\n"
                "Examples of good answers:\nThe pillow is soft and white.\nThe honey tastes sweet.\nNo, the ice is not hot.\nIt is the bell.")
    speaks = [x for x in items if isinstance(x, Speak)]
    said = ask_each(chats, [f"{in_front(x.scene)}{told(x)}\n{as_people_write(x.prompt)}" for x in speaks], 30, "\n")
    chats.share("Two sentences differ a little. One is good English, the other has a mistake in it or makes no sense. Answer with the number of the good one only: 1 or 2.")
    pairs = [x for x in items if isinstance(x, Pair)]
    first = np.random.default_rng(0).random(len(pairs)) < 0.5            # whether the good one comes first
    better = ask_each(chats, ["\n".join(f"{i + 1}. {as_people_write(s)}" for i, s in enumerate((x.good, x.bad) if f else (x.bad, x.good))) for x, f in zip(pairs, first)], 4, "\n")
    liked = {}
    for x, f, reply in zip(pairs, first, better):
        good = _named(reply, ("1", "2")) == (0 if f else 1)
        liked[x.good, x.bad] = [float(good), float(not good)]
    by_id = {**{id(x): max(_named(r, x.options), 0) for x, r in zip(choices, chosen)}, **{id(x): r for x, r in zip(speaks, said)}}

    class Said(Model):
        name = chats.name

        def judge(self, sentences: Sequence[str]) -> List[float]:
            both = zip(sentences[::2], sentences[1::2])
            return [p for good, bad in both for p in liked[good, bad]]

        def choose(self, x: Choice) -> int:
            return by_id[id(x)]

        def speak(self, x: Speak) -> str:
            return by_id[id(x)]

    result = scoring.evaluate(Said(), items)
    if final:
        lock.record_use(chats.name, {"overall": result["overall"], "sections": result["sections"]},
                        "a pretrained language model, given the world's facts in its prompt; prompt written on practice items")
    return {"overall": [result["overall"]], **{k: [v] for k, v in result["sections"].items()}}


# -- School science -----------------------------------------------------------------------------------------

def science(chats: Chats, arc: Path, easy: int = 200, challenge: int = 100) -> Dict[str, List[bool]]:
    """`arc`: the zip file ARC-V1-Feb2018, from the Allen Institute for AI."""
    chats.share("Answer the school science question with the letter of the right answer only.")
    marks = {}
    for name, n in (("Easy", easy), ("Challenge", challenge)):
        rows = [json.loads(line) for line in zipfile.ZipFile(arc).read(f"ARC-V1-Feb2018-2/ARC-{name}/ARC-{name}-Test.jsonl").splitlines()]
        rows = [rows[int(i)] for i in np.random.default_rng(0).permutation(len(rows))[:n]]
        replies = ask_each(chats, [r["question"]["stem"] + "\n" + "\n".join(f"{'ABCDE'[i]}. {c['text']}" for i, c in enumerate(r["question"]["choices"])) for r in rows], 6, "\n")
        marks[name] = [_named(reply, "ABCDE") == [c["label"] for c in r["question"]["choices"]].index(r["answerKey"]) for r, reply in zip(rows, replies)]
    return marks


def run(chats: Chats, part: str, seeds: Sequence[int], final: bool, arc: Path) -> Dict[str, List[bool]]:
    if part == "science":
        return science(chats, arc) if final else science(chats, arc, 20, 20)
    if part == "language":
        return language(chats, final)
    return talk(chats, seeds, final) if part == "talk" else {"which": which, "untold": untold}[part](chats, seeds)
