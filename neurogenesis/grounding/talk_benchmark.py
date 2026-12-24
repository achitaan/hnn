"""
Does the grounded brain answer in words, and rightly?

Each seed is another brain, raised from scratch in its own `EverydayWorld` and then taught to talk.
It looks at three things or watches a film, hears a question and has to say the answer. Every pair
of words that matters (such as "striped" with "cow") was withheld from all lessons, and the questions
are worded as in no lesson. An answer counts if it answers the question, is true throughout and is a
sentence that people would say.

Guessing gets 50% where the answer is yes or no or one of two, about 33% where it is a name of one of three things or a
number, 50% for one of the two things in a film, and next to nothing elsewhere. `deaf` answers the
same questions without the question: it hears another one of the same kind about other things. (For
"name" and "happens" every question is alike, so there it is no comparison.)

    python -m neurogenesis.grounding.talk_benchmark [--final] [--out results/grounded_talk_final.json]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from typing import Dict, List, Optional, Sequence, Tuple

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):     # each process has one core
    os.environ.setdefault(_name, "1")

import numpy as np

from neurogenesis.grounding.first_lessons import CONFIRM, IDENTIFY
from neurogenesis.grounding.brain import GroundedBrain
from neurogenesis.grounding.sentences import doing, withheld
from neurogenesis.grounding.talk import Talk
from neurogenesis.grounding.talking_lessons import (
    COUNT, DEV_ASKED, DEV_TALKS, DOING, EITHER, EVERY, FINAL_ASKED, FINAL_TALKS, HAPPENS, NEW_VERBS, SO, WHERE_IS, WHO, verb_slots,
)
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.world.everyday_world import _SOUND, _TASTE, _TOUCH, ACTING, ADJECTIVES, GOING, PATHS, PLACES, STAYING, EverydayWorld, Scene, Thing, places_alike

OPPOSITES = (("hot", "cold"), ("soft", "hard"), ("smooth", "rough"), ("wet", "dry"), ("heavy", "light"), ("loud", "quiet"), ("big", "small"))
KINDS_ASKED = (
    "name", CONFIRM, "not so", "is not", "false", EITHER, IDENTIFY, "not that", "in the row", COUNT, EVERY, "describe", "sensed", "told quality", "told event",
    WHO, "who is there", WHERE_IS, DOING, SO, HAPPENS, *DEV_TALKS,
)
NEW_WORDS = ("wug", "dax", "blicket", "toma", "fep", "zib", "modi", "tulver", "kiv", "spro")
_TURNED = {
    "on": "under", "under": "on", "below": "above", "above": "below", "over": "below", "in front of": "behind", "behind": "in front of",
    "to the left of": "to the right of", "to the right of": "to the left of", "next to": "next to", "beside": "beside", "near": "near",
    "far from": "far from",
}


def true_of(scene: Scene, words: Sequence[str]) -> bool:
    """Whether "the dog is in front of the box" or "the dog is pushing the box" tells what the film shows."""
    text = " ".join(words)
    for one, two, turned in ((scene.a.word, scene.b.word, False), (scene.b.word, scene.a.word, True)):
        if not text.startswith(f"the {one} is "):
            continue
        rest = text[len(f"the {one} is "):]
        alone = not rest.endswith(f" the {two}")
        rest = rest if alone else rest[: -len(f" the {two}")]
        if scene.place:
            there = _TURNED.get(scene.place) if turned else scene.place
            return not alone and there is not None and rest in PLACES and places_alike(rest, there)
        if turned:
            return False
        if scene.verb in ACTING:
            return rest == doing(scene.verb) and not alone
        if alone:
            return rest == doing(scene.verb)
        return scene.path is not None and rest in (scene.path, f"{doing(scene.verb)} {scene.path}")
    return False


class Interviewer:
    """Makes something to see, a question about it and a check of the answer."""

    def __init__(self, world: EverydayWorld, wordings: Dict[str, Tuple[str, ...]], talks: Dict[str, Tuple[Tuple[Tuple[str, ...], str], ...]]):
        self.world, self.rng, self.wordings, self.talks = world, world.rng, wordings, talks

    def _pick(self, options):
        return options[int(self.rng.integers(len(options)))]

    def _who(self, used: Sequence[str] = (), but: Sequence[str] = ()) -> str:
        return self._pick([w for w in self.world.words if w not in but and all(withheld(u, w) for u in used)])

    def _things(self, q: str, has: Sequence[bool]) -> List[Thing]:
        words: List[str] = []
        for _ in has:
            words.append(self._who([q], words))
        return [self.world.thing(w, [q]) if yes else self.world.thing(w, but=[q]) for w, yes in zip(words, has)]

    def ask(self, kind: str):
        """(things or film, sentences to say, a function that tells whether the last answer is right)."""
        r, world = self.rng, self.world
        if kind in self.talks:
            return self._talk(kind, *self._pick(self.talks[kind]))
        said = self._pick(self.wordings[kind]) if kind in self.wordings else ""

        def fill(form: str, **slots: str) -> str:
            for k, v in slots.items():
                form = form.replace("{" + k + "}", ("the " if k in "AB" else "") + v)
            return form

        def is_name(word: str):
            return lambda x: x == f"it is the {word} ."

        if kind == "name":
            t = world.thing(self._who())
            return [t], ["what is it ?"], is_name(t.word)
        if kind in (CONFIRM, "not so", "is not", "false", IDENTIFY, "not that", "describe"):
            q = self._pick(list(ADJECTIVES))
            at = int(r.integers(3))
            if kind in (IDENTIFY, "not that"):
                things = self._things(q, [(i == at) != (kind == "not that") for i in range(3)])
                return things, [fill(said, q=q)], is_name(things[at].word)
            has = bool(r.random() < 0.5)
            things = self._things(q, [has, not has, not has])[:3]
            t = things[0]
            if kind == "describe":       # something of one colour, so that it is clear which colours are true
                while t.color is None:
                    t = things[0] = world.thing(self._who([q]), [q])
            things = [things[i] for i in r.permutation(3)]
            if kind == "describe":
                return things, [f"tell me something about the {t.word} ."], lambda x: self._describes(x, t)
            yes, no = f"the {t.word} is {q} .", f"the {t.word} is not {q} ."
            answer = f"yes , {yes}" if has else f"no , {no}"
            if kind in ("not so", "false"):
                answer = f"no , {yes}" if has else f"yes , {no}"
            return things, [fill(said, A=t.word, q=q)], lambda x: x == answer
        if kind == "sensed":
            sense = self._pick(("feel", "taste", "sound", "look"))
            felt = {"feel": _TOUCH, "taste": _TASTE, "sound": _SOUND, "look": ("paint", "scale", "pattern")}[sense]
            things = [world.thing(self._who()) for _ in range(2)]
            while not any(a.holds(things[0]) for a in ADJECTIVES.values() if a.about in felt):
                things[0] = world.thing(self._who())       # something that is there to be sensed
            return things, [fill(said, A=things[0].word, sense=sense)], lambda x: self._describes(x, things[0], sense)
        if kind in (EITHER, "told quality"):
            q, o = self._pick(OPPOSITES)[:: 1 if r.random() < 0.5 else -1]
            t = world.thing(self._who([q]), [q] if kind == EITHER else [o])
            things = [t, world.thing(self._who((), [t.word]))]
            things = [things[i] for i in r.permutation(2)]
            if kind == EITHER:
                a, b = (q, o) if r.random() < 0.5 else (o, q)
                return things, [fill(said, A=t.word, q=a, q2=b)], lambda x: x == f"the {t.word} is {q} ."
            about = q if r.random() < 0.5 else o
            answer = f"yes , the {t.word} is {q} ." if about == q else f"no , the {t.word} is not {o} ."
            return things, [f"the {t.word} is {q} now .", fill(self._pick(self.wordings[CONFIRM]), A=t.word, q=about)], lambda x: x == answer
        if kind == "in the row":
            things = self._things("red", [False] * 3)
            at = int(r.integers(4))
            return things, [fill(said, p=("first", "second", "third", "last")[at])], is_name(things[min(at, 2)].word)
        if kind in (COUNT, EVERY):
            q = self._pick(list(ADJECTIVES))
            n = int(r.integers(1, 4)) if kind == COUNT or r.random() < 0.5 else 3
            things = self._things(q, r.permutation([True] * n + [False] * (3 - n)))
            if kind == COUNT:
                answer = f"{('one', 'two', 'three')[n - 1]} of them {'is' if n == 1 else 'are'} {q} ."
                return things, [fill(said, q=q)], lambda x: x == answer
            without = {t.word for t in things if not ADJECTIVES[q].holds(t)}
            answers = {f"no , the {w} is not {q} ." for w in without} or {f"yes , all of them are {q} ."}
            return things, [fill(said, q=q)], lambda x: x in answers

        # Films, and what is only told
        verb = self._pick(ACTING)
        a = self._who([verb])
        b = self._who([verb + " done"], [a])
        c = self._who((), [a, b])
        one, two = world.thing(a), world.thing(b)
        slots = {**verb_slots(verb), "A": a, "B": b}
        if kind in (WHO, "told event"):
            form = self._pick(self.wordings[WHO])
            scene = world.scene(one, two, verb=verb)
            answer = is_name(b if "{A}" in form or "{done}" in form and "{B}" not in form else a)
            if kind == WHO:
                return scene, [fill(form, **slots)], answer
            told = "the {} {} the {} .".format(a, slots["does"], b) if r.random() < 0.5 else "the {} is {} by the {} .".format(b, slots["done"], a)
            return [two, one] if r.random() < 0.5 else [one, two], [told, fill(form, **slots)], answer
        place = self._pick(PLACES)
        a = self._who([place])
        b = self._who([place], [a])
        one, two = world.thing(a), world.thing(b)
        there = world.scene(one, two, place=place)
        if kind in ("who is there", WHERE_IS):
            answer = is_name(a) if kind == "who is there" else lambda x: x.startswith(f"the {a} is ") and x[-2:] == " ." and true_of(there, x[:-2].split())
            return there, [fill(said, A=a, B=b, p=place)], answer
        kindly = r.integers(3)
        if kind in (DOING, HAPPENS):
            if kindly == 0:
                scene = world.scene(one, two, verb=self._pick(STAYING))
            elif kindly == 1:
                scene = world.scene(one, two, verb=self._pick(GOING), path=self._pick(PATHS))
            else:
                scene = world.scene(one, two, verb=verb) if kind == DOING or r.random() < 0.5 else there
            return scene, [fill(said, A=a)], lambda x: x[-2:] == " ." and true_of(scene, x[:-2].split()) and (scene.place or doing(scene.verb) in x)
        assert kind == SO
        so = bool(r.random() < 0.5)
        if "{p}" in said:
            scene, wrong = there, self._pick([p for p in PLACES if not places_alike(p, place) and not (_TURNED.get(place) and places_alike(p, _TURNED[place]))])
        else:
            scene, wrong = world.scene(one, two, verb=verb), self._pick([v for v in ACTING if v != verb])
        swap = not so and r.random() < 0.5 and "beside next to near far from".find(place) < 0
        asked = {"A": b, "B": a} if swap else {"A": a, "B": b}
        about = wrong if not so and not swap else place if "{p}" in said else verb
        text = fill(said, **asked, p=about, **(verb_slots(about) if about not in PLACES else {}))
        return scene, [text], lambda x: x.startswith("yes ," if so else "no ,") and x[-2:] == " ." and true_of(scene, x[:-2].split(" , ", 1)[1].split())

    def _talk(self, kind: str, before: Sequence[str], question: str):
        """A question about what was said just before."""
        r, world = self.rng, self.world
        a = self._who()
        b = self._who((), [a])
        slots = {"A": "the " + a, "B": "the " + b, "x": self._pick(NEW_WORDS)}
        things = [world.thing(a), world.thing(b)]
        (q, no), (q2, _) = (self._pick(OPPOSITES)[:: 1 if r.random() < 0.5 else -1] for _ in range(2))
        while q2 in (q, no):
            q2 = self._pick(OPPOSITES)[int(r.integers(2))]
        so = bool(r.random() < 0.5)
        right = a
        if kind == "it" or kind.startswith("claimed"):       # whoever claims something does not change it: its own view is asked for
            a = self._who([q])
            slots.update(A="the " + a, q=q)
            things = [world.thing(a, [q] if so else [no]), world.thing(self._who((), [a]))]
        elif kind == "new thing":
            things = things[:1]
            a = slots["x"]
            slots.update(q=q, q2=q2)
        elif kind == "new word":
            q = self._pick(list(ADJECTIVES))
            slots["q"], things = q, self._things(q, [True, False])
            right = things[0].word
        elif kind in ("told sides", "told place"):
            slots.update(p=self._pick(PLACES), side="left" if so else "right")
            right = a if so or kind == "told place" else b
        else:
            known = dict(zip(("do", "does", "doing", "did", "done"), self._pick(NEW_VERBS)))
            slots.update(known if r.random() < 0.5 else verb_slots(self._pick(ACTING)))
            right = a if kind == "told doer" else b

        def fill(form: str, **other: str) -> str:
            for k, v in {**slots, **other}.items():
                form = form.replace("{" + k + "}", v)
            return form

        things = [things[i] for i in r.permutation(len(things))]
        asked = fill(question, q=q if so or kind != "new thing" else no)
        answer = f"it is the {right} ."
        if kind == "claimed not":
            answer = f"no , the {a} is {q} ." if so else f"yes , the {a} is not {q} ."
        elif kind in ("it", "new thing", "claimed"):
            answer = f"yes , the {a} is {q} ." if so else f"no , the {a} is not {no if kind == 'new thing' else q} ."
        return things, [*(fill(x) for x in before), asked], lambda x: x == answer

    @staticmethod
    def _describes(x: str, t: Thing, sense: str = "") -> bool:
        words = x.split()
        if words[:3] != ["the", t.word, f"{sense}s" if sense else "is"] or words[-1] != ".":
            return False
        said = [w for w in words[3:-1] if w != "and"]
        if sense:
            felt = {"feel": _TOUCH, "taste": _TASTE, "sound": _SOUND}
            if any(q in ADJECTIVES and (ADJECTIVES[q].about not in felt[sense] if sense in felt else any(ADJECTIVES[q].about in x for x in felt.values())) for q in said):
                return False
        return len(said) in (1, 2) and all(q in ADJECTIVES and nearly(t, q) for q in said)


def nearly(t: Thing, q: str) -> bool:
    """Whether a quality holds, or would for a thing just a little more so (0.1): that much is a matter of opinion."""
    a = ADJECTIVES[q]
    if a.holds(t):
        return True
    if a.about in t.values:
        return any(a.holds(replace(t, values={**t.values, a.about: t.values[a.about] + d})) for d in (-0.1, 0.1))
    return a.about == "scale" and any(a.holds(replace(t, scale=t.scale * f)) for f in (0.87, 1.15))


def answer(talk: Talk, seen, sentences: Sequence[str]) -> str:
    talk.start_over()
    if isinstance(seen, Scene):
        talk.watch(seen)
    else:
        talk.look(seen)
    return [talk.say(s) for s in sentences][-1]


def interview(talk: Talk, world: EverydayWorld, final: bool, n: int, keep: Optional[list] = None) -> Dict[str, Dict[str, float]]:
    asks = Interviewer(world, *((FINAL_ASKED, FINAL_TALKS) if final else (DEV_ASKED, DEV_TALKS)))
    before = talk.remember()
    out: Dict[str, Dict[str, float]] = {"right": {}, "deaf": {}}
    for kind in KINDS_ASKED:
        asked = [asks.ask(kind) for _ in range(n)]
        hits, blind = [], []
        for i, (seen, sentences, check) in enumerate(asked):
            said = answer(talk, seen, sentences)
            hits.append(bool(check(said)))
            if keep is not None:
                film = [seen.a.word, seen.verb or "", seen.path or seen.place or "", seen.b.word] if isinstance(seen, Scene) else [t.word for t in seen]
                keep.append((kind, film, sentences, said, hits[-1]))
            blind.append(bool(check(answer(talk, seen, asked[i - 1][1]))))
            talk.forget_since(before)
        out["right"][kind], out["deaf"][kind] = 100.0 * float(np.mean(hits)), 100.0 * float(np.mean(blind))
    return out


def evaluate(seed: int, final: bool, n: int) -> Dict[str, object]:
    start = time.time()
    world = EverydayWorld(seed)
    brain = GroundedBrain(world, seed).grow_up()
    raised = time.time() - start
    talk = Talk(brain, seed).learn()
    taught = time.time() - start - raised
    keep: list = []
    scores = interview(talk, EverydayWorld(seed + 60_000), final, n, keep)
    return {"seed": seed, "seconds_to_raise": round(raised), "seconds_to_teach": round(taught), "scores": scores,
            "examples": keep[:: max(1, n // 4)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--n", type=int, default=100, help="questions of each kind")
    parser.add_argument("--out")
    args = parser.parse_args()
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(min(len(seeds), os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(evaluate, seeds, [args.final] * len(seeds), [args.n] * len(seeds)))
    summary = {}
    print(f"{'':16s}{'right':>14s}{'deaf':>14s}")
    for kind in (*KINDS_ASKED, "all"):
        row = {}
        for part in ("right", "deaf"):
            values = [np.mean(list(r["scores"][part].values())) if kind == "all" else r["scores"][part][kind] for r in runs]
            row[part] = [round(float(np.mean(values)), 1), round(float(np.std(values)), 1)]
        summary[kind] = row
        print(f"{kind:16s}" + "".join(f"{m:8.1f} ± {s:3.1f}" for m, s in row.values()))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"seeds": list(seeds), "questions_of_each_kind": args.n, "summary": summary, "runs": runs}, f, indent=1)


if __name__ == "__main__":
    main()
