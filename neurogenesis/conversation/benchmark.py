"""
Conversation benchmark: whole conversations about a small scene, in wordings no lesson uses.

Each conversation introduces two or three things and then goes on for ten turns: questions, "and
the other one ?", things that come, go or change, new words and new things. What is true is
followed by a simple bookkeeper that the brain never sees, and only the words the brain says are
scored. Wordings are in `held_out_wordings`; brains come from `gpt-train --everything`.

  before      the same brain without conversation lessons (`think_turn`)
  after       with them, in unheard wordings
  lesson      with them, in the wordings of the lessons, for comparison
  usage       (with --usage) as after, by a brain that first listened to real speech and tells
              kinds of words by how they are used (`language.word_kinds`)

Seeds follow `fair_benchmark`: tune on DEV_SEEDS and the DEV wordings, report on FINAL_SEEDS with
the FINAL wordings.

    python3 -m neurogenesis.conversation.benchmark            # first raises the brains, 3 min each
    python3 -m neurogenesis.conversation.benchmark --final --out results/conversation_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation import held_out_wordings as held_out
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.conversation.lessons import ACT_VERBS, LESSONS, REFERENCES, SENSE_VERBS, tag, tag_reference
from neurogenesis.language.childes import heard_speech
from neurogenesis.language.grammar import SentenceCircuit
from neurogenesis.language.listener import raise_listener
from neurogenesis.language.togetherness import Togetherness
from neurogenesis.language.word_kinds import WordKinds
from neurogenesis.language.word_store import WordStore, real_words, taught_store
from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.curriculum import everything_on, pretrain_neurogenesis_gpt
from neurogenesis.transformer.episodes import (
    ReasoningEpisode, concept_sensory_profile, expected_action_attributes, tokenize_text,
)
from neurogenesis.transformer.fair_benchmark import (
    DEV_SEEDS, FINAL_SEEDS, _actions_for, ask, build_fair_questions, choose_objects,
)
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.big_world import BigWorld
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS

# Qualities that are matters of judgement, or that the senses often get wrong, are not asked about
QUALITIES = tuple(a for a in ATTRIBUTE_WORDS if a not in ("bright", "round", "edible", "hazard", "savory"))
OPPOSITE = {a: b for x, y in (("hot", "cold"), ("soft", "hard"), ("smooth", "rough"), ("wet", "dry"), ("loud", "quiet"))
            for a, b in ((x, y), (y, x))}
_SYLLABLES = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]
Wordings = Mapping[str, Sequence[str]]


@dataclass(frozen=True)
class Turn:
    kind: str
    text: str
    right: Callable[[str], bool]     # whether these words are a right reply
    answer: Optional[str] = None     # what to say if the brain asks the expected question
    again: Optional[str] = None      # the same in the wording of a lesson, to help if it was not understood
    clarification: Optional[str] = None

    def answer_to(self, question: str) -> Optional[str]:
        """Only supply the answer for the intended question about the right word or thing."""
        if self.clarification is not None and tokenize_text(question) == tokenize_text(self.clarification):
            return self.answer
        return None


def _says(*words: str, never: Sequence[str] = ()) -> Callable[[str], bool]:
    return lambda reply: set(words) <= set(tokenize_text(reply)) and not set(never) & set(tokenize_text(reply))


class _Bookkeeper:
    """Makes up a conversation and keeps track of what is true in it."""

    def __init__(self, seed: int, wordings: Wordings, references: Wordings):
        self.rng = np.random.default_rng(seed)
        self.wordings, self.references = wordings, references
        self.values: Dict[str, Dict[str, float]] = {c: concept_sensory_profile(CONCEPT_SPECS[c]) for c in CORE_CONCEPTS}
        self.scene: List[str] = []
        self.altered: Set[str] = set()
        self.last: Optional[str] = None
        self.words: Dict[str, str] = {}   # invented words by the quality they mean
        self.asked: Optional[Tuple[str, Any]] = None
        self.simpler: Optional[Wordings] = None    # wordings to say things again in
        self.again: Optional[str] = None

    def pick(self, options: Sequence[Any]) -> Any:
        return options[int(self.rng.integers(len(options)))]

    def new_word(self) -> str:
        return "".join(self.rng.choice(_SYLLABLES, size=3))

    def fill(self, group: str, reference: Sequence[Tuple[str, str]] = (), **slots: str) -> str:
        text = " ".join(w for w, _ in tag(self.pick(self.wordings[group]), reference, **slots))
        if self.simpler is not None:
            self.again = " ".join(w for w, _ in tag(self.pick(self.simpler[group]), reference, **slots))
        return text

    def singles_out(self, thing: str) -> List[str]:
        """Qualities that clearly set it apart from everything else in the scene."""
        v = self.values
        return [q for q in QUALITIES if v[thing][q] >= 0.6
                and all(v[thing][q] - v[o][q] >= 0.45 for o in self.scene if o != thing)]

    def refer(self, thing: str) -> Optional[List[Tuple[str, str]]]:
        kind = self.pick(list(self.references))
        i, n = self.scene.index(thing), len(self.scene)
        slots: Dict[str, str] = {"n": thing}
        if kind == "quality":
            options = self.singles_out(thing)
            if not options:
                return None
            slots["q"] = self.pick(options)
        elif kind == "place":
            slots["p"] = self.pick([("first", "second", "third", "fourth")[i]] + (["last"] if i == n - 1 else []))
            if slots["p"] == "fourth":
                return None
        elif kind == "beside":
            anchors = [a for j, a in enumerate(self.scene) if abs(j - i) == 1 and (j in (0, n - 1))]
            if not anchors:
                return None
            slots["n"] = self.pick(anchors)
        elif kind == "it" and self.last != thing:
            return None
        elif kind == "other" and not (n == 2 and self.last in self.scene and self.last != thing):
            return None
        return tag_reference(self.pick(self.references[kind]), **slots)

    # -- Questions, with a check of the answer --------------------------------------
    def described(self, thing: str, act: str) -> Callable[[str], bool]:
        attrs = tuple(expected_action_attributes(CONCEPT_SPECS[thing], act, max_k=2))
        episode = ReasoningEpisode("", act, "", "", (thing,), 0, thing, act, attrs, "")
        return lambda reply: bool(_score_generation(reply, tokenize_text(reply), episode)["grounded_sentence_ok"])

    def confirmed(self, thing: str, quality: str) -> Callable[[str], bool]:
        yes = self.values[thing][quality] >= 0.5
        return _says("yes" if yes else "no", thing, never=("no" if yes else "yes", "what"))

    def question_about(self, thing: str) -> Optional[Tuple[str, Any]]:
        if thing in CONCEPT_SPECS and thing not in self.altered and self.rng.random() < 0.55:
            return ("describe", self.pick(_actions_for(thing)))
        yes = self.rng.random() < 0.5
        clear = [q for q in QUALITIES if (self.values[thing][q] >= 0.7 if yes else self.values[thing][q] <= 0.25)]
        return ("confirm", self.pick(clear)) if clear else None

    def still_fits(self, thing: str) -> bool:
        """Whether the last question can be asked about this thing too, with a clear answer."""
        assert self.asked is not None
        kind, x = self.asked
        if kind == "describe":
            return thing in CONCEPT_SPECS and thing not in self.altered and x in _actions_for(thing)
        return not 0.25 < self.values[thing][x] < 0.7

    def check(self, thing: str) -> Callable[[str], bool]:
        assert self.asked is not None
        return (self.described if self.asked[0] == "describe" else self.confirmed)(thing, self.asked[1])

    # -- Turns ------------------------------------------------------------------------
    def begin(self) -> Turn:
        self.scene = [str(c) for c in self.rng.choice(CORE_CONCEPTS, int(self.rng.integers(2, 4)), replace=False)]
        self.last = self.scene[-1]
        return Turn("scene", self.fill("scene", a=" ".join(self.scene)), _says(*self.scene))

    def next(self, kind: str) -> Optional[Turn]:
        thing = self.pick(self.scene)
        if kind in ("ask", "same"):
            if kind == "same" and (self.asked is None or not self.still_fits(thing) or thing == self.last):
                return None
            reference = self.refer(thing)
            asked = self.asked if kind == "same" else self.question_about(thing)
            if reference is None or asked is None:
                return None
            self.asked, self.last = asked, thing
            if kind == "same":
                return Turn("same question, other thing", self.fill("same", reference), self.check(thing))
            what, x = asked
            if what == "confirm":
                return Turn("yes or no", self.fill("confirm", reference, q=x), self.check(thing))
            if x == "safety_check":
                return Turn("describe", self.fill("safe", reference), self.check(thing))
            text = self.fill("describe", reference, s=SENSE_VERBS[x], v=self.pick(ACT_VERBS[x]))
            return Turn("describe", text, self.check(thing))
        if kind == "identify":
            options = self.singles_out(thing)
            if not options:
                return None
            self.last, self.asked = thing, None
            return Turn("which one", self.fill("identify", q=self.pick(options)),
                        _says(thing, never=[t for t in self.scene if t != thing]))
        if kind == "add":
            new = self.pick([c for c in CORE_CONCEPTS if c not in self.scene])
            if len(self.scene) >= 4:
                return None
            self.scene.append(new)
            self.last, self.asked = new, None
            return Turn("thing arrives", self.fill("add", n=new), _says(new, never=("what",)))
        if kind == "remove":
            if len(self.scene) < 3:
                return None
            self.scene.remove(thing)
            self.last = self.asked = None
            return Turn("thing leaves", self.fill("remove", n=thing), _says(thing, "gone", never=("?",)),
                        answer="yes .", clarification=f"is the {thing} gone ?")
        if kind == "tell":
            options = [q for q in OPPOSITE if self.values[thing][q] <= 0.3]
            if not options:
                return None
            q = self.pick(options)
            self.values[thing] = {**self.values[thing], q: 1.0, OPPOSITE[q]: 0.0}
            self.altered.add(thing)
            self.last, self.asked = thing, None
            return Turn("thing changes", self.fill("tell", n=thing, q=q), _says(thing, q))
        if kind in ("define", "puzzle"):
            options = self.singles_out(thing) if kind == "define" else [q for q in QUALITIES if self.values[thing][q] >= 0.7]
            if not options:
                return None
            q, w = self.pick(options), self.new_word()
            self.last, self.asked = thing, ("confirm", q)
            if kind == "define":
                self.words[w] = q
                return Turn("word explained", self.fill("define", w=w, m=q), _says(w, q))
            text = self.fill("confirm", [("the", ""), (thing, "")], q=w)
            return Turn("unknown word", text, _says("yes", thing), answer=self.pick((f"it means {q} .", f"{q} .")),
                        clarification=f"what does {w} mean ?")
        if kind == "use":
            fitting = [w for w, q in self.words.items() if q in self.singles_out(thing)]
            if not fitting:
                return None
            self.last, self.asked = thing, None
            return Turn("new word used", self.fill("identify", q=self.pick(fitting)),
                        _says(thing, never=[t for t in self.scene if t != thing]))
        if kind == "new_thing":
            if len(self.scene) >= 4:
                return None
            w = self.new_word()
            q, q2 = (str(x) for x in self.rng.choice(sorted(OPPOSITE), 2, replace=False))
            if OPPOSITE[q] == q2:
                return None
            self.values[w] = {**{a: 0.5 for a in ATTRIBUTE_WORDS}, q: 1.0, q2: 1.0, OPPOSITE[q]: 0.0, OPPOSITE[q2]: 0.0}
            self.last, self.asked = w, ("told", (w, q, q2))
            return Turn("new thing described", self.fill("new_thing", w=w, q=q, q2=q2), _says(w, q))
        raise ValueError(kind)


_MIX = ("ask",) * 7 + ("same",) * 5 + ("identify",) * 4 + ("add", "remove", "tell", "tell", "define", "puzzle", "new_thing")


def make_up(seed: int, wordings: Wordings, references: Wordings, n_turns: int = 10, simpler: Optional[Wordings] = None) -> List[Turn]:
    book = _Bookkeeper(seed, wordings, references)
    book.simpler = simpler
    turns = [replace(book.begin(), again=book.again)]
    due: Optional[str] = None
    while len(turns) <= n_turns:
        if due == "told":     # ask about what was only described, not seen
            w, q, q2 = book.asked[1]
            quality = book.pick((q, q2, OPPOSITE[q], OPPOSITE[q2]))
            book.asked = ("confirm", quality)
            turns.append(Turn("ask about new thing", book.fill("confirm", [("the", ""), (w, "")], q=quality), book.check(w), again=book.again))
            due = book.asked = None
            book.last = w
            continue
        kind = due or book.pick(_MIX)
        due = None
        turn = book.next(kind)
        if turn is not None:
            turns.append(replace(turn, again=book.again))
            due = {"define": "use", "new_thing": "told"}.get(kind)
    return turns


_POINTING = {k: v for k, v in REFERENCES.items() if k != "unlike"}      # "the one that is not hot" is tested in language_test
WORDINGS: Dict[str, Tuple[Wordings, Wordings]] = {
    # Without the lessons that only make sense as an answer ("it means wet .") or name the thing
    "lesson": ({k: [t for t in v if (k != "define" or "{w}" in t) and (k != "identify" or "{r}" not in t)
                    and (k != "tell" or "{n}" in t and "{q2}" not in t)] for k, v in LESSONS.items()},
               _POINTING),
    "dev": (held_out.DEV, held_out.DEV_REFERENCES),
    "second": (held_out.SECOND, held_out.SECOND_REFERENCES),
    "third": (held_out.THIRD, held_out.THIRD_REFERENCES),
    "final": (held_out.FINAL, held_out.FINAL_REFERENCES),
    "final_2": (held_out.FINAL_2, held_out.FINAL_2_REFERENCES),
    "final_3": (held_out.FINAL_3, held_out.FINAL_3_REFERENCES),
    "watched": (held_out.WATCHED, held_out.WATCHED_REFERENCES),
    "final_4": (held_out.FINAL_4, held_out.FINAL_4_REFERENCES),
    "final_5": (held_out.FINAL_5, held_out.FINAL_5_REFERENCES),
    "nights": (held_out.NIGHTS, held_out.NIGHTS_REFERENCES),
    "fresh": (held_out.FRESH, held_out.FRESH_REFERENCES),
    "talk": (held_out.TALK, _POINTING),
    # For `talk_days_benchmark`: what people say on those days, with the lessons' ways of pointing things out
    "talk_said": ({k: v[::2] for k, v in held_out.TALK.items()}, _POINTING),
    "talk_rest": ({k: v[1::2] for k, v in held_out.TALK.items()}, _POINTING),
    # Chance put a few wordings into NIGHTS and FINAL alike; what FINAL tests is not said
    "nights_said": ({k: tuple(t for t in v if t not in held_out.FINAL.get(k, ())) for k, v in held_out.NIGHTS.items()}, _POINTING),
    "everyday": (held_out.EVERYDAY, held_out.EVERYDAY_REFERENCES),
}


def hold(say: Callable[[str], str], turns: Sequence[Turn], log: Optional[List[Any]] = None) -> List[Tuple[str, bool]]:
    out = []
    for turn in turns:
        reply = say(turn.text)
        if (answer := turn.answer_to(reply)) is not None:
            reply = say(answer)
        ok = turn.right(reply)
        out.append((turn.kind, ok))
        if log is not None:
            log.append((turn.kind, ok, turn.text, reply))
    return out


def evaluate(start: Callable[[], Callable[[str], str]], seed: int, which: str, n: int, log: Optional[List[Any]] = None) -> Dict[str, float]:
    wordings, references = WORDINGS[which]
    hits: Dict[str, List[bool]] = {}
    flawless = []
    for k in range(n):
        rows = hold(start(), make_up(1000 * seed + k + 500_000, wordings, references), log)
        for kind, ok in rows:
            hits.setdefault(kind, []).append(ok)
        flawless.append(all(ok for _, ok in rows))
    every = [ok for v in hits.values() for ok in v]
    return {"every turn": float(np.mean(every)), "flawless conversations": float(np.mean(flawless)),
            **{k: float(np.mean(v)) for k, v in sorted(hits.items())}}


def follow_ups(talk: Conversation, seed: int, final: bool = False, references: str = "lesson", n: int = 20) -> float:
    """
    How often it understands that a question is asked again about another thing: `n` conversations of
    four questions as in the lessons, each followed by two of `SAME_AGAIN`. `references`: whose ways to point things out.
    """
    again = held_out.SAME_AGAIN_FINAL if final else held_out.SAME_AGAIN
    right = []
    for k in range(n):
        book = _Bookkeeper(1000 * seed + k + 700_000, {**WORDINGS["lesson"][0], "same": again}, WORDINGS[references][1])
        say = talker(talk)()
        say(book.begin().text)
        for _ in range(4):
            question = next(t for t in iter(lambda: book.next("ask"), 0) if t is not None)
            say(question.text)
            for _ in range(2):
                turn = next((t for t in (book.next("same") for _ in range(20)) if t is not None), None)
                if turn is not None:
                    right.append(turn.right(say(turn.text)))
    return float(np.mean(right))


def raised_brain(seed: int, folder: Path) -> SpikingCorticalTransformer:
    path = folder / str(seed) / "gpt_latest.npz"
    if not path.exists():
        pretrain_neurogenesis_gpt(checkpoint_dir=path.parent, seed=seed, verbose=False, **everything_on(seed))
    return SpikingCorticalTransformer.load_checkpoint(path)


def learn_many_names(model: SpikingCorticalTransformer, seed: int, n: int = 40) -> Dict[str, float]:
    """Teach many invented objects by name, far more than the 6 names it once had room for, and ask what they are."""
    learner, world = copy.deepcopy(model), BigWorld(n, seed=seed)
    old = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1)
    before = ask(learner, old)
    for name in world.specs:
        learner.teach_concept_online(name, views=[world.sample(name) for _ in range(6)])
    said = []
    for name in world.specs:
        s = world.sample(name)
        res = learner.think_and_generate("i touch it .", raw_stimuli={0: {"image": s.image, "touch": s.touch, "taste": s.taste, "sound": s.sound}})
        said.append(name in res.generated_tokens)
    after = ask(learner, old)
    return {
        "says_new_name": float(np.mean(said)),
        "old_right_object_before": before["right_object"], "old_right_object_after": after["right_object"],
        "old_description_before": before["correct_description"], "old_description_after": after["correct_description"],
    }


def kinds_heard(seed: int, folder: Path) -> WordKinds:
    path = folder / str(seed) / "word_kinds.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        kinds = WordKinds(seed)
        kinds.listen(heard_speech())
        kinds.save(path)
    return WordKinds.load(path)


def _made_once(path: Path, make: Callable[[Path], None]) -> Path:
    """`path`, first made if it is not there; never half written, also when several want it at once."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{os.getpid()}_{path.name}")
        make(partial)
        partial.replace(path)
    return path


def joined_brain(seed: int, folder: Path, model: Optional[SpikingCorticalTransformer] = None) -> Conversation:
    """
    One brain with every language skill, by default the one of `raised_brain`. What it takes from real speech and from the dictionary is kept
    in `folder`; the first time that takes half an hour, most of it for word order and the dictionary.
    """
    def listen(path: Path) -> None:
        heard = Togetherness()
        heard.listen(heard_speech())
        heard.save(path)

    words = _made_once(folder / "all_words.npz", lambda path: taught_store(path, len(real_words())) and None)
    together = _made_once(folder / "together.npz", listen)
    order = _made_once(folder / str(seed) / "order.npz", lambda path: raise_listener(seed).save(path))
    return learn_to_converse(
        model or raised_brain(seed, folder), seed, word_kinds=kinds_heard(seed, folder), words=WordStore.load(words),
        together=Togetherness.load(together), order=SentenceCircuit.load(order), own_sentences=True,
    )


def talker(talk: Conversation) -> Callable[[], Callable[[str], str]]:
    def start() -> Callable[[str], str]:
        fresh = copy.deepcopy(talk)     # what one conversation teaches does not leak into the next

        def say(text: str) -> str:
            reply = fresh.say(text)
            if reply.simultaneous_count:
                raise AssertionError(f"simultaneous spikes on {text!r}")
            return reply.text
        return say
    return start


def run_usage_job(job: Tuple[int, str, int, str]) -> Dict[str, Any]:
    """Only what `--usage` compares: the same brain and lessons, with and without kinds of words."""
    seed, unheard, n, folder = job
    out: Dict[str, Any] = {"seed": seed}
    for column, kinds in (("after", None), ("usage", kinds_heard(seed, Path(folder)))):
        talk = learn_to_converse(raised_brain(seed, Path(folder)), seed, word_kinds=kinds)
        out[column] = evaluate(talker(talk), seed, unheard, n)
        out[f"{column}, lesson"] = evaluate(talker(talk), seed, "lesson", n)
        if not all(net.verify_dales_law() for net in (talk.listener.wants.net, talk.listener.plays.net)):
            raise AssertionError("Dale's law is broken")
    return out


def run_job(job: Tuple[int, str, int, str]) -> Dict[str, Any]:
    seed, unheard, n, folder = job
    model = raised_brain(seed, Path(folder))

    def plain() -> Callable[[str], str]:
        listener = copy.copy(model)
        listener.reset_working_memory()

        def say(text: str) -> str:
            try:
                return " ".join(listener.think_turn(text).generated_tokens)
            except ValueError:
                return ""
        return say

    old = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1)
    out: Dict[str, Any] = {"seed": seed, "before": evaluate(plain, seed, unheard, n)}
    skills = {"before": {**ask(model, old), **choose_objects(model, seed, 40)}}
    talk = learn_to_converse(model, seed)
    skills["after"] = {**ask(model, old), **choose_objects(model, seed, 40)}
    out["after"] = evaluate(talker(talk), seed, unheard, n)
    out["lesson"] = evaluate(talker(talk), seed, "lesson", n)
    out["skills"], out["many_names"] = skills, learn_many_names(model, seed)
    nets = (model.cortex, model.sensory_brain.net, talk.listener.wants.net, talk.listener.plays.net)
    if not all(net.verify_dales_law() for net in nets):
        raise AssertionError("Dale's law is broken")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--conversations", type=int, default=60, help="per brain and column")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--wordings", choices=("dev", "second", "third", "final", "final_2", "final_3", "final_4", "final_5", "fresh", "everyday"), help="use these instead of the usual ones")
    ap.add_argument("--usage", action="store_true", help="only compare with and without kinds of words found in real speech")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(s, args.wordings or ("final" if args.final else "dev"), args.conversations, args.brains) for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_usage_job if args.usage else run_job, jobs))
    columns = ("after", "usage", "after, lesson", "usage, lesson") if args.usage else ("before", "after", "lesson")
    summary = {c: {k: [round(float(f([r[c][k] for r in rows if k in r[c]])), 4) for f in (np.mean, np.std)] for k in rows[0]["after"]} for c in columns}
    print(f"{'':30s}" + "".join(f"{c:>15s}" for c in columns))
    for k in summary["after"]:
        print(f"{k:30s}" + "".join(f"{100 * summary[c][k][0]:8.1f}±{100 * summary[c][k][1]:4.1f} " for c in columns))
    if args.usage:
        if args.out:
            args.out.write_text(json.dumps({"seeds": list(seeds), "wordings": jobs[0][1], "summary": summary, "per_seed": rows}, indent=2) + "\n")
        return 0
    skills = {when: {k: round(float(np.mean([r["skills"][when][k] for r in rows])), 4) for k in rows[0]["skills"]["before"]} for when in ("before", "after")}
    print("earlier skills:", *(f"{k} {100 * skills['before'][k]:.1f}->{100 * v:.1f}" for k, v in skills["after"].items() if k != "n"))
    names = {k: round(float(np.mean([r["many_names"][k] for r in rows])), 4) for k in rows[0]["many_names"]}
    print("40 new names:", *(f"{k} {100 * v:.1f}" for k, v in names.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "earlier_skills": skills, "many_names": names, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
