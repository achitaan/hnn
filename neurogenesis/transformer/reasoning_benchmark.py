"""
Reasoning benchmark: questions whose answers were never told but can be worked out.

`fair_benchmark` asks for descriptions of objects that the brain was never told about, but what
counts as right there partly follows from wording rules that nothing in the senses gives away.
Here every answer follows from what an object feels like and what an event does to things that
feel like that (`world.events`). The brain plays with half of the everyday objects. It is then
asked about the others, which it has never seen anything happen to, and about 6 new objects:

  if_1, if_2, if_3   "i soak the pillow . i cool it . is it hard ?"   1, 2 or 3 events
  choose             "i see a bread next to a pillow . i soak the bread . i touch the wet one ." the
                     event decides which object is meant
  describe           "i cool the water . i touch it ."
  how_1, how_2       "how do i make the pillow hard ?"  can be done in 1 step, or needs 2
  why                "the water is hard now . why ?"    exactly one event explains it

"Is it" questions are scored apart for qualities that the events change and for those that stay,
since always saying "as before" gets every one of the latter right. Plans are carried out in the
world to see whether they work. The same questions go to four ways of thinking about events:

  no_change   nothing ever changes anything
  copy        it goes as it went for the most similar thing lived through
  learned     the spiking network of `brain.consequences`
  real        the real world decides, starting from how the brain imagines the object: the most
              that better knowledge of events could bring

Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.reasoning_benchmark
    python3 -m neurogenesis.transformer.reasoning_benchmark --final --out results/reasoning_final.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.consequences import FELT, Consequences, State
from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.fair_benchmark import DEV_SEEDS, FINAL_SEEDS, describe_untold, summarize
from neurogenesis.transformer.episodes import ReasoningEpisode, concept_sensory_profile
from neurogenesis.transformer.reasoning import play_with_things, things_played_with
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.events import EVENTS, happen, happen_in_turn
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CONCEPT_SPECS, CORE_CONCEPTS, NOVEL_CONCEPTS

# quality -> how much of it a thing has
QUALITIES: Dict[str, Callable[[State], float]] = {
    "hot": lambda s: s["touch"][0], "cold": lambda s: 1 - s["touch"][0],
    "hard": lambda s: s["touch"][1], "soft": lambda s: 1 - s["touch"][1],
    "rough": lambda s: s["touch"][2], "smooth": lambda s: 1 - s["touch"][2],
    "wet": lambda s: s["touch"][3], "dry": lambda s: 1 - s["touch"][3],
    "sharp": lambda s: s["touch"][5],
    "loud": lambda s: s["sound"][0], "quiet": lambda s: 1 - s["sound"][0],
}
YES, NO = 0.62, 0.38     # in between, people would disagree, so nothing is asked
PER_KIND = 240


@dataclass(frozen=True)
class Question:
    kind: str
    prompt: str
    right: Callable[[List[str]], bool]   # judges the words that were said
    changed: bool = True


def real_state(concept: str) -> State:
    spec = CONCEPT_SPECS[concept]
    return {k: np.array(getattr(spec, k), dtype=np.float32) for k, _ in FELT}


def has(state: State, quality: str) -> Optional[bool]:
    much = float(QUALITIES[quality](state))
    return True if much >= YES else False if much <= NO else None


def _true_of(state: State, word: str) -> bool:
    if word == "hazard":  # what burns or cuts; the brain concludes it from the heat or the edge
        return float(state["touch"][0]) >= 0.9 or float(state["touch"][5]) >= 0.7
    return word in QUALITIES and float(QUALITIES[word](state)) >= 0.5


def _tell(concept: str, events: Sequence[str]) -> str:
    return " ".join(f"i {e} {'it' if i else 'the ' + concept} ." for i, e in enumerate(events))


def _works(concept: str, quality: str, steps: int) -> Callable[[List[str]], bool]:
    def right(said: List[str]) -> bool:
        plan = [w for w in said if w in EVENTS]
        return 0 < len(plan) <= steps and has(happen_in_turn(real_state(concept), plan), quality) is True
    return right


def build_questions(concepts: Sequence[str], seed: int, per_kind: int = PER_KIND) -> List[Question]:
    rng = np.random.default_rng(seed + 97_000)
    found: Dict[Tuple[str, bool], List[Question]] = {}

    def add(q: Question) -> None:
        found.setdefault((q.kind, q.changed), []).append(q)

    for c in concepts:
        before = real_state(c)
        for n in (1, 2, 3):
            for events in itertools.product(EVENTS, repeat=n):
                after = happen_in_turn(before, events)
                for q in QUALITIES:
                    was, now = has(before, q), has(after, q)
                    if was is None or now is None:
                        continue
                    add(Question(
                        f"if_{n}", f"{_tell(c, events)} is it {q} ?",
                        lambda said, q=q, now=now: q in said and ("not" not in said) == now, was != now,
                    ))
                if n > 2:
                    continue
                felt = [q for q in QUALITIES if q not in ("loud", "quiet")]
                if any(has(before, q) is False and has(after, q) for q in felt):
                    def described(said: List[str], before=before, after=after) -> bool:
                        words = [w for w in said if w in ATTRIBUTE_WORDS]
                        return all(_true_of(after, w) for w in words) and any(not _true_of(before, w) for w in words)
                    add(Question("describe", f"{_tell(c, events)} i touch it .", described))
        for q in QUALITIES:
            if has(before, q) is not False:
                continue
            one = [e for e in EVENTS if has(happen(before, e), q)]
            unsure = [e for e in EVENTS if has(happen(before, e), q) is None]
            two = [p for p in itertools.product(EVENTS, repeat=2) if has(happen_in_turn(before, p), q)]
            if one:
                add(Question("how_1", f"how do i make the {c} {q} ?", _works(c, q, 2)))
            elif two:
                add(Question("how_2", f"how do i make the {c} {q} ?", _works(c, q, 2)))
            if len(one) == 1 and not unsure:
                add(Question("why", f"the {c} is {q} now . why ?", lambda said, e=one[0]: [w for w in said if w in EVENTS] == [e]))
    for a, b in itertools.permutations(concepts, 2):
        for e in EVENTS:
            sa, sb, after = real_state(a), real_state(b), happen(real_state(a), e)
            for q in ("hot", "cold", "hard", "soft", "wet", "dry"):
                # Neither was, until something happened to a
                if has(sa, q) is False and has(sb, q) is False and has(after, q):
                    first, second = (a, b) if rng.random() < 0.5 else (b, a)
                    add(Question(
                        "choose", f"i see a {first} next to a {second} . i {e} the {a} . i touch the {q} one .",
                        lambda said, a=a: next((w for w in said if w in CONCEPT_SPECS), None) == a,
                    ))
    out: List[Question] = []
    for group in found.values():
        out += [group[int(i)] for i in rng.permutation(len(group))[:per_kind]]
    return out


class Untouched(Consequences):
    """Knows the events but expects nothing to change."""

    def foresee(self, state: State, event: str) -> State:
        return state


class Copying(Consequences):
    """Expects what happened to the most similar thing it has lived through."""

    lived: List[Tuple[State, str, State]] = []

    def foresee(self, state: State, event: str) -> State:
        def join(s: State) -> np.ndarray:
            return np.concatenate([s[k] for k, _ in FELT])
        now = join(state)
        before, _, after = min(
            (case for case in self.lived if case[1] == event), key=lambda case: float(np.sum((join(case[0]) - now) ** 2)),
        )
        # Only what changed is copied, so the thing keeps its own nature
        return {k: np.where(np.abs(after[k] - before[k]) >= self.SAME, after[k], state[k]).astype(np.float32) for k in state}


class RealWorld(Consequences):
    def foresee(self, state: State, event: str) -> State:
        return happen(state, event)


def ask(model: SpikingCorticalTransformer, questions: Sequence[Question]) -> Dict[str, float]:
    marks: Dict[str, List[bool]] = {}
    for q in questions:
        res = model.think_and_generate(q.prompt)
        if res.simultaneous_count:
            raise AssertionError(f"simultaneous spikes on {q.prompt!r}")
        name = q.kind + ("" if not q.kind.startswith("if") else "_changes" if q.changed else "_stays")
        marks.setdefault(name, []).append(q.right(res.generated_tokens))
    return {k: float(np.mean(v)) for k, v in sorted(marks.items())}


def sort_descriptions(model: SpikingCorticalTransformer, questions: Sequence[ReasoningEpisode]) -> Dict[str, Any]:
    """What `fair_benchmark` counts as wrong, split by whether it is wrong about the object at all."""
    kinds = ("right", "marked_wrong_but_true", "marked_wrong_and_doubtful", "false", "wrong_object")
    counts = dict.fromkeys(kinds, 0)
    for ep in questions:
        res = model.think_and_generate(ep.prompt)
        mark = _score_generation(res.generated_text, res.generated_tokens, ep)
        much = concept_sensory_profile(CONCEPT_SPECS[ep.target_noun])
        least = min((much[w] for w in res.generated_tokens if w in much), default=0.0)
        counts[
            "right" if mark["grounded_sentence_ok"] else "wrong_object" if not mark["entity_hit"]
            else "marked_wrong_but_true" if least >= 0.5 else "marked_wrong_and_doubtful" if least >= 0.35 else "false"
        ] += 1
    return {"n": len(questions), **{k: v / max(1, len(questions)) for k, v in counts.items()}}


def examine(model: SpikingCorticalTransformer, seed: int, new_objects: bool = True) -> Dict[str, Any]:
    untold = describe_untold(model, seed, score=sort_descriptions)
    lived = play_with_things(model, seed)
    learned = model.consequences
    ways: Dict[str, Consequences] = {"learned": learned}
    for name, kind in (("no_change", Untouched), ("copy", Copying), ("real", RealWorld)):
        ways[name] = kind(seed)
        ways[name].events = dict(learned.events)
    ways["copy"].lived = lived
    played = things_played_with(seed)
    groups = {"others": [c for c in CORE_CONCEPTS if c not in played]}
    if new_objects:
        for word in NOVEL_CONCEPTS:
            model.teach_concept_online(word, n_exposures=6)
        groups["new"] = list(NOVEL_CONCEPTS)
    out: Dict[str, Any] = {"seed": seed, "untold_descriptions": untold}
    for group, concepts in groups.items():
        questions = build_questions(concepts, seed)
        for name, way in ways.items():
            model.consequences = way
            out[f"{group}_{name}"] = ask(model, questions)
    model.consequences = learned
    return out


def run_seed(seed: int) -> Dict[str, Any]:
    from neurogenesis.transformer.whole_brain_benchmark import raise_brain

    return examine(raise_brain("together", seed), seed)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        rows = list(pool.map(run_seed, seeds))
    summary = summarize(rows)
    print_table(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


def print_table(summary: Dict[str, Any]) -> None:
    print("untold descriptions  " + "  ".join(f"{k} {100*v['mean']:.1f}" for k, v in summary["untold_descriptions"].items()))
    ways = ("no_change", "copy", "learned", "real")
    for group in ("others", "new"):
        if f"{group}_learned" not in summary:
            continue
        print(f"{group:20s}" + "".join(f"{w:>14s}" for w in ways))
        for kind in summary[f"{group}_learned"]:
            cells = [summary[f"{group}_{w}"][kind] for w in ways]
            print(f"  {kind:18s}" + "".join(f"{100*c['mean']:8.1f}±{100*c['std']:4.1f} " for c in cells))


if __name__ == "__main__":
    raise SystemExit(main())
