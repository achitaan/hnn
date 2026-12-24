"""
Speaking benchmark: does the brain build good English sentences, and are they true?

  told       it is handed something to say, of a kind heard in lessons (`heard`), of a kind never heard
             (`unheard`), or about things whose names never came up in lessons (`new words`). A strict
             grammar (`judge`) reads the sentence back: is it well formed, does it say just what was
             meant? The brain that takes this part had a quarter of all kinds kept out of its lessons; the others
             had not. For comparison, the most similar lesson with its words swapped (`copying`).
  scenes     it senses two to four groups of things never seen in that way, does something with them, and
             tells. Every claim is checked against the true qualities. For comparison, the brain's set
             phrases (`think_and_generate`) about the same scenes.
  talk       ten-turn conversations (`conversation.benchmark`) with set phrases and with its own sentences.

If the program `link-parser` is installed (Debian package link-grammar), this parser of English gives a second opinion
that owes nothing to this repository. Seeds follow `fair_benchmark`.

    python3 -m neurogenesis.speaking.benchmark            # first raises the brains, 3 min each
    python3 -m neurogenesis.speaking.benchmark --final --out results/speaking_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.conversation.benchmark import evaluate, raised_brain
from neurogenesis.conversation.conversation import Conversation, learn_to_converse
from neurogenesis.speaking.judge import Claim, judge, read
from neurogenesis.speaking.lessons import ACTS, build_lessons, make_up_message, withheld
from neurogenesis.speaking.meaning import ADVICE, BE, DO, HERE, MORE, Message
from neurogenesis.speaking.narrator import Narrator, learn_to_speak
from neurogenesis.speaking.speaker import Speaker
from neurogenesis.transformer.episodes import concept_sensory_profile
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, sense_object
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS
from neurogenesis.world.sensory_world import EmbodiedWorld

NEW_NOUNS = ("orange", "peach", "feather", "ember", "ubavo", "blick", "imona", "tove", "kiki", "dax", "elipo", "wug")
SAID_WITH = {"touch": "touch", "hold": "hold", "bite": "bite", "taste": "taste", "look": "look at", "listen": "listen to"}


def link_parser(sentences: Sequence[str]) -> Optional[List[bool]]:
    """Whether link-grammar finds a complete parse, or None where it is not installed."""
    if shutil.which("link-parser") is None:
        return None
    lines = [re.sub(r"\bi\b", "I", s).replace(" ,", ",").replace(" .", ".") or "." for s in sentences]
    run = subprocess.run(["link-parser", "en"], input="\n".join(["!graphics=0", "!null=0", "!limit=100", *lines]) + "\n", capture_output=True, text=True, timeout=600)
    out = [line.startswith("Found") for line in run.stdout.splitlines() if line.startswith(("Found", "No complete"))]
    return out if len(out) == len(lines) else None


def shape_of(sentence: str) -> str:
    """The sentence without its things and qualities."""
    names = "|".join(sorted((*CONCEPT_SPECS, *NEW_NOUNS), key=len, reverse=True))
    s = re.sub(rf"\b(?:{names})(?:e?s)?\b|\bstrawberries\b", "N", sentence)
    return re.sub(rf"\b(?:{'|'.join((*ATTRIBUTE_WORDS, 'dangerous'))})\b", "Q", s)


# -- Told what to say -----------------------------------------------------------------
def copying(speaker: Speaker, lessons: Sequence[Tuple[Message, str]], nouns: Set[str], messages: Sequence[Message]) -> List[str]:
    """The most similar thing ever heard, with the words swapped: what set sentences could do at best."""
    def features(m: Message) -> FrozenSet[Any]:
        things = [("thing", i, t.how, t.count > 1) for i, t in enumerate(m.things)] + [("count", i, t.count) for i, t in enumerate(m.things)]
        facts = [(i, k, v) for i, f in enumerate(m.facts) for k, v in (
            ("kind", f.kind), ("no", f.no), ("before", f.before), ("way", f.way), ("other", f.other), ("n", len(f.qualities)))]
        return frozenset([*things, *facts, ("reply", m.reply), ("tie", m.tie), ("facts", len(m.facts)), ("things", len(m.things))])

    known = nouns | set(ATTRIBUTE_WORDS)
    index = [features(m) for m, _ in lessons]
    out = []
    for m in messages:
        mine = features(m)
        i = max(range(len(index)), key=lambda i: len(mine & index[i]) - len(mine ^ index[i]))
        steps = speaker.in_steps(*lessons[i], known)
        fits = [s for s in steps if not s.startswith("<") or int(s[-2]) < len(m.things if s.startswith("<thing") else m.qualities)]
        out.append(speaker._words(m, fits))
    return out


def told(speaker: Speaker, seed: int, n: int = 250) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 95_000)
    kinds: Dict[str, List[Message]] = {"heard": [], "unheard": [], "new words": []}
    while min(len(kinds["heard"]), len(kinds["unheard"])) < n:
        m = make_up_message(rng)
        kinds["unheard" if withheld(m, seed) else "heard"].append(m)
    while len(kinds["new words"]) < n:
        m = make_up_message(rng, NEW_NOUNS)
        if not withheld(m, seed):
            kinds["new words"].append(m)
    nouns = set(CORE_CONCEPTS) | set(NEW_NOUNS)
    lessons = build_lessons(2000, seed, keep_out=True)
    out: Dict[str, Any] = {}
    for name, messages in kinds.items():
        messages = messages[:n]
        for who, said in (("own", speaker.say_all(messages)), ("copying", copying(speaker, lessons, nouns, messages))):
            marks = np.array([judge(s, m, nouns) for s, m in zip(said, messages)])
            out[f"{name}, {who}"] = {"well formed": float(marks[:, 0].mean()), "says what was meant": float(marks[:, 1].mean())}
            if who == "own":
                second = link_parser(said)
                if second is not None:
                    out[f"{name}, {who}"]["link-grammar"] = float(np.mean(second))
                out[f"{name}, {who}"]["_wrong"] = [s for s, ok in zip(said, marks[:, 1]) if not ok][:12]
    return out


# -- Scenes ---------------------------------------------------------------------------------
def holds(claim: Claim, things: Sequence[Tuple[str, int]], deeds: Set[Tuple[str, str, bool]]) -> bool:
    """Whether a claim is true of the scene, by what the things are really like."""
    kind, names = claim[0], [w for w, _ in things]

    def level(word: str, quality: str) -> float:
        return float(concept_sensory_profile(CONCEPT_SPECS[word])[quality])

    if kind == "count":
        return (claim[1], claim[2]) in things
    word, many = claim[1]
    if (word, many) not in [(w, n > 1) for w, n in things]:
        return False
    if kind == BE:
        _, _, quality, way, no, before = claim
        # What it was like is only known of things that something was done with
        return (level(word, quality) >= 0.5) != no and (not before or any(w == word and b for _, w, b in deeds))
    if kind == MORE:
        _, _, quality, no, before, other = claim
        return other[0] in names and (level(word, quality) > level(other[0], quality)) != no and not before
    if kind == DO:
        _, _, act, no, before = claim
        return not no and (act, word, before) in deeds
    if kind == HERE:
        _, _, before, other = claim
        return not before and (other is None or other[0] in names and abs(names.index(word) - names.index(other[0])) == 1)
    if kind == ADVICE:
        return claim[3] == any(level(word, q) >= 0.75 for q in ("hot", "sharp", "hazard"))
    return False


def _set_phrase_is_true(words: Sequence[str], thing: str) -> bool:
    profile = concept_sensory_profile(CONCEPT_SPECS[thing])
    return [w for w in words if w in CONCEPT_SPECS] == [thing] and all(profile[w] >= 0.5 for w in words if w in ATTRIBUTE_WORDS)


def scenes(narrator: Narrator, seed: int, condition: str, n: int = 24) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 96_000)
    world = EmbodiedWorld(seed=seed + 97_000)
    own: List[Tuple[str, bool, bool, bool]] = []
    phrases: List[Tuple[str, bool]] = []
    ties = 0
    for _ in range(n):
        names = [str(c) for c in rng.choice(CORE_CONCEPTS, int(rng.integers(2, 5)), replace=False)]
        # There can be several of anything that comes in pieces
        things = [(c, int(rng.integers(2, 5)) if c in _PIECES and rng.random() < 0.4 else 1) for c in names]
        sensed = [{**sense_object(world, c, CONDITIONS[condition], rng), "count": k} for c, k in things]
        deeds = [(str(rng.choice(ACTS)), i, bool(rng.random() < 0.5)) for i in range(len(names))]
        did = {(act, names[i], before) for act, i, before in deeds}
        narrator.look_around(sensed)
        messages = narrator.thoughts(deeds)
        for m, s in zip(messages, narrator.speaker.say_all(messages)):
            readings = read(s, set(CORE_CONCEPTS))
            own.append((s, bool(readings), any(all(holds(c, things, did) for c in r) for r in readings), judge(s, m, set(CORE_CONCEPTS))[1]))
        for act, i, _ in deeds:
            place = ("first", "second", "third", "last")[i]
            res = narrator.model.think_and_generate(
                f"i see an object next to another object . i {SAID_WITH[act]} the {place} one .",
                raw_stimuli={k: {x: v for x, v in s.items() if x != "count"} for k, s in enumerate(sensed)},
            )
            ties += res.simultaneous_count
            phrases.append((" ".join(res.generated_tokens), _set_phrase_is_true(res.generated_tokens, names[i])))
    if ties:
        raise AssertionError("simultaneous spikes")
    out = {
        "own": {
            "well formed": float(np.mean([o[1] for o in own])), "true": float(np.mean([o[2] for o in own])),
            "true if well formed": float(np.mean([o[2] for o in own if o[1]])),
            "says what was meant": float(np.mean([o[3] for o in own])), "sentences": len(own),
            "different shapes": len({shape_of(o[0]) for o in own if o[1]}),
            "_wrong": [o[0] for o in own if not o[2]][:12], "_said": [o[0] for o in own[:14]],
        },
        "set phrases": {
            "true": float(np.mean([p[1] for p in phrases])), "sentences": len(phrases),
            "different shapes": len({shape_of(p[0]) for p in phrases}), "_said": [p[0] for p in phrases[:6]],
        },
    }
    for name, said in (("own", [o[0] for o in own]), ("set phrases", [p[0] for p in phrases])):
        second = link_parser(said)
        if second is not None:
            out[name]["link-grammar"] = float(np.mean(second))
    return out


_PIECES = frozenset(CORE_CONCEPTS) - {"honey", "coffee", "bread", "chocolate", "ice", "water", "snow", "wood", "fire"}


def run_job(job: Tuple[int, str, int, str]) -> Dict[str, Any]:
    seed, wordings, n, folder = job
    model = raised_brain(seed, Path(folder))
    speaker = learn_to_speak(model, seed)
    narrator = Narrator(model, speaker)
    out: Dict[str, Any] = {"seed": seed, "told": told(learn_to_speak(model, seed, keep_out=True), seed), "scenes": {c: scenes(narrator, seed, c) for c in ("clear", "very_noisy")}}
    talk = learn_to_converse(model, seed)
    for name, voice in (("set phrases", None), ("own", speaker)):
        with_voice = Conversation(model, talk.listener, voice)

        def start() -> Any:
            fresh = copy.deepcopy(with_voice)
            return lambda text: fresh.say(text).text
        out.setdefault("talk", {})[name] = evaluate(start, seed, wordings, n)
    if not all(net.verify_dales_law() for net in (model.cortex, model.sensory_brain.net, speaker.next.net)):
        raise AssertionError("Dale's law is broken")
    return out


def _flat(d: Dict[str, Any], path: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{path}{k} | "))
        elif not k.startswith("_") and k != "seed":
            out[path + k] = v
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds and wordings")
    ap.add_argument("--conversations", type=int, default=60, help="per brain and way of speaking")
    ap.add_argument("--brains", default="/tmp/neurogenesis_brains", help="where raised brains are kept")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    jobs = [(s, "final" if args.final else "dev", args.conversations, args.brains) for s in seeds]
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_job, jobs))
    flat = [_flat(r) for r in rows]
    summary = {k: [round(float(f([r[k] for r in flat if k in r])), 4) for f in (np.mean, np.std)] for k in flat[0]}
    for k, (mean, std) in summary.items():
        print(f"{k:60s}" + (f"{100 * mean:7.1f} ±{100 * std:5.1f}" if not k.endswith(("sentences", "shapes")) else f"{mean:7.1f}"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
