"""
Notebook benchmark: how much more can a small brain do with something to write in and look
things up in, and what happens when a note is wrong?

many objects   The brain meets up to 100 invented objects one after another, in plain pictures or in films
               of busy rooms. It is told what each is only if it asks. Then it senses about 30 of them
               again next to a thing it knows, and is asked about one.
false notes    The same with 30 objects that it only has notes about, a share of them false: they
               describe another object. With two tellers, each errs on their own.
handbook       Everyday objects are only named. A quarter of the object/action combinations were
               withheld from training, each once (as in `fair_benchmark`), and all are in a
               notebook that somebody else wrote, again with a share of false notes. `told` are
               combinations the brain was told itself.

How many objects it can hold:
  six_names    room for six new names in its neurons and no notebook, as up to PR 12
  growing      no notebook, but new neurons for every name
  notebook     room for six new names, the rest on paper
  both         new neurons for every name, and a notebook

How it reads:
  checks       looks things up when unsure, and weighs notes against its senses
  two_tellers  the same, with two people's notes on everything
  gullible     looks things up when unsure, and believes everything
  always       always looks things up, even when sure, and believes everything

Only words spoken are scored. Seeds follow `fair_benchmark`: tune on DEV_SEEDS, report on FINAL_SEEDS.

    python3 -m neurogenesis.transformer.notebook_benchmark
    python3 -m neurogenesis.transformer.notebook_benchmark --final --out results/notebook_final.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

from neurogenesis.brain.notebook import Notebook
from neurogenesis.transformer.asking_benchmark import ask as ask_twice
from neurogenesis.transformer.benchmarks import _score_generation
from neurogenesis.transformer.episodes import (
    ACTION_MODES, ReasoningEpisode, concept_sensory_profile, expected_action_attributes, format_grounded_response,
)
from neurogenesis.transformer.fair_benchmark import (
    _QUERIES, DEV_SEEDS, FINAL_SEEDS, _actions_for, build_fair_questions, summarize, untold_learners,
)
from neurogenesis.transformer.noisy_senses_benchmark import CONDITIONS, Condition, sense_object
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.whole_brain_benchmark import raise_brain
from neurogenesis.world.big_world import _COLORS, BigWorld
from neurogenesis.world.room_world import RoomWorld
from neurogenesis.world.scene_world import SceneWorld
from neurogenesis.world.sensory_world import CONCEPT_SPECS, CORE_CONCEPTS, ConceptSpec, EmbodiedWorld

READERS: Dict[str, Tuple[bool, bool]] = {   # looks things up when sure, checks notes
    "checks": (False, True), "two_tellers": (False, True), "gullible": (False, False), "always": (True, False),
}
HOLDS: Dict[str, Tuple[bool, Optional[int]]] = {   # has a notebook, most names in neurons
    "six_names": (False, len(CORE_CONCEPTS) + 6), "growing": (False, None),
    "notebook": (True, len(CORE_CONCEPTS) + 6), "both": (True, None),
}
MET = (30, 100)
MET_BUSY = (100,)                                   # turning the eyes to things in films is slow
ACTIONS_BUSY = 2                                    # so there is less to ask about each object there
WRONG = (0.0, 0.1, 0.25, 0.5, 1.0)
_COLOUR_WORDS = ("red", "yellow", "green", "blue", "brown", "white")   # the first colours of BigWorld


class InventedWorld(BigWorld):
    """`BigWorld` whose objects have the describing words for what they look like."""

    def __init__(self, n_objects: int, seed: int = 0, **scene: Any):
        super().__init__(n_objects, seed, **scene)
        for name, look in self._looks.items():
            words = [w for w, c in zip(_COLOUR_WORDS, _COLORS) if np.array_equal(look["color"], c)]
            self.specs[name] = replace(
                self.specs[name], attributes=tuple(words + ["round"] * (look["shape"] == "ball"))
            )


class InventedRooms(InventedWorld, SceneWorld):
    """The same objects in busy rooms."""


def reads_like(model: SpikingCorticalTransformer, reader: str, notebook: Optional[Notebook]) -> SpikingCorticalTransformer:
    model.notebook = notebook
    model._trust.clear()
    model.LOOKS_UP_WHEN_SURE, model.CHECKS_NOTES = READERS[reader]
    return model


def describe(spec: ConceptSpec, action: str) -> Tuple[str, ...]:
    """
    What a person would say. The rules for everyday objects fall back on set words where nothing
    stands out ("loud and wet"); for invented objects, a word that is not true of them is left out.
    """
    words = expected_action_attributes(spec, action, max_k=2)
    if spec.category == "invented":
        real = concept_sensory_profile(spec)
        words = [w for w in words if real[w] >= 0.5] or [max(("smooth", "rough"), key=real.get)]
    return tuple(words)


def question(spec: ConceptSpec, action: str) -> ReasoningEpisode:
    words = describe(spec, action)
    return ReasoningEpisode(
        episode_id="", category=action, prompt="", scene_entities=(spec.name,), target_slot=0,
        target_response=format_grounded_response(spec.name, action, words), target_noun=spec.name,
        action_mode=action, expected_attrs=words, primary_head="",
    )


def is_true(words: Sequence[str], spec: ConceptSpec, action: str) -> bool:
    """Whether these words would pass as a description of this object."""
    text = format_grounded_response(spec.name, action, words)
    with mock.patch.dict(CONCEPT_SPECS, {spec.name: spec}):
        return bool(_score_generation(text, text.split(), question(spec, action))["grounded_sentence_ok"])


def with_mistakes(
    notebook: Notebook, specs: Dict[str, ConceptSpec], share: float, seed: int
) -> Notebook:
    """The same notebook, with this share of its notes replaced by false ones that fit another of the objects."""
    out, rng = copy.deepcopy(notebook), np.random.default_rng(seed + 91_000)
    notes = [(name, action) for name, page in out.pages.items() if name in specs for action in page.said]
    for i in rng.permutation(len(notes))[: round(share * len(notes))]:
        name, action = notes[int(i)]
        false = [w for w in (describe(s, action) for s in specs.values()) if not is_true(w, specs[name], action)]
        if false:
            out.write(name, said={action: false[int(rng.integers(len(false)))]})
    return out


def two_tellers(a: Notebook, b: Notebook) -> Notebook:
    """What two people wrote about the same things, side by side."""
    out = copy.deepcopy(a)
    for name, page in out.pages.items():
        page.said = {act: {"a": notes[""], "b": b.pages[name].said[act][""]} for act, notes in page.said.items()}
    return out


def misleading_notebooks(
    right: Notebook, specs: Dict[str, ConceptSpec], share: float, seed: int
) -> Dict[str, Notebook]:
    """A notebook with this share of false notes for each way of reading."""
    one, other = (with_mistakes(right, specs, share, seed + 500_000 * k) for k in (0, 1))
    return {how: two_tellers(one, other) if how == "two_tellers" else one for how in READERS}


# -- Many objects -----------------------------------------------------------------


def meet(model: SpikingCorticalTransformer, world: InventedWorld, name: str, rng: np.random.Generator) -> bool:
    """Show an object; if the brain asks, say what it is. Returns whether it asked."""
    stimulus = sense_object(world, name, CONDITIONS["clear"], rng)
    stimulus["again"] = sense_object(world, name, CONDITIONS["clear"], rng)
    if not model.think_turn("what is it ?", raw_stimuli={0: stimulus}, reset=True).asked:
        return False
    told = [format_grounded_response(name, a, describe(world.specs[name], a)) for a in ACTION_MODES]
    try:
        model.hear_answer(" ".join([f"it is a {name} .", *told]))
    except ValueError as full:
        if "no room" not in str(full):
            raise
    return True


@contextmanager
def looking_once(model: SpikingCorticalTransformer) -> Iterator[None]:
    """Remember where the eyes turned to for each picture. Only while the brain does not learn."""
    look, seen = model.sensory_brain.look, {}

    def remembered(view: np.ndarray, **how: Any) -> np.ndarray:
        key = (view.shape, view.tobytes())
        if key not in seen:
            seen[key] = look(view, **how)
        return seen[key]

    with mock.patch.object(model.sensory_brain, "look", remembered):
        yield


def ask_about(
    model: SpikingCorticalTransformer, world: InventedWorld, names: Sequence[str], condition: Condition, seed: int,
    n_actions: int = len(ACTION_MODES),
) -> Dict[str, float]:
    """`n_actions` questions per object, each about another action, next to a thing it knows."""
    rng = np.random.default_rng(seed + 92_000)
    everyday = RoomWorld(seed, films=True) if isinstance(world, InventedRooms) else EmbodiedWorld(seed=seed)
    rows = []
    for name in names:
        for action in rng.permutation(ACTION_MODES)[:n_actions].tolist():
            place = int(rng.integers(2))
            scene = [(world, name), (everyday, str(rng.choice(CORE_CONCEPTS)))]
            stimuli = {}
            for i, (w, thing) in enumerate(scene if place == 0 else scene[::-1]):
                stimuli[i] = sense_object(w, thing, condition, rng)
                stimuli[i]["again"] = sense_object(w, thing, condition, rng)
            res = model.think_and_generate(
                "i see an object next to another object . "
                + _QUERIES[action].format(ref=f"the {('first', 'second')[place]} one"), raw_stimuli=stimuli,
            )
            if res.simultaneous_count:
                raise AssertionError("simultaneous spikes")
            with mock.patch.dict(CONCEPT_SPECS, world.specs):
                score = _score_generation(res.generated_text, res.generated_tokens, question(world.specs[name], action))
            rows.append((name in res.generated_tokens, score["grounded_sentence_ok"], res.asked))
    right, correct, asked = np.mean(rows, axis=0)
    return {"right_name": float(right), "correct_description": float(correct), "asks": float(asked)}


def many_objects(model: SpikingCorticalTransformer, seed: int, holds: str, busy: bool) -> Dict[str, Any]:
    world = InventedRooms(MET[-1], seed, films=True) if busy else InventedWorld(MET[-1], seed)
    place = "busy" if busy else "plain"
    old = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=1)
    has_notebook, model.max_names = HOLDS[holds]
    model.notebook = Notebook() if has_notebook else None
    rng, asked, out = np.random.default_rng(seed + 90_000), [], {}
    for k, name in enumerate(world.all_concepts, start=1):
        asked.append(meet(model, world, name, rng))
        if k not in (MET_BUSY if busy else MET):
            continue
        met = world.all_concepts[:k][:: max(1, k // 30)]   # about 30 of them, first to last
        senses = {"all_senses": CONDITIONS["clear"], "sight": Condition(senses=("image",))}
        if not busy:
            senses["noisy"] = CONDITIONS["noisy"]
        with looking_once(model):   # the same pictures come up under every condition
            for sensed, condition in senses.items():
                out[f"{place}_{k}_{sensed}_{holds}"] = ask_about(
                    model, world, met, condition, seed, ACTIONS_BUSY if busy else len(ACTION_MODES)
                )
        out[f"{place}_{k}_{holds}"] = {
            "asked_first": float(np.mean(asked)), "thousand_neurons": model.total_neurons / 1000,
            "million_synapses": model.total_synapses / 1e6,
            "old_right_name": ask_twice(model, old, "clear", seed)["right_name"],
        }
        everyday = RoomWorld(seed, films=True) if busy else None
        with looking_once(model):
            out[f"{place}_{k}_sight_{holds}"]["old_right_name"] = ask_twice(
                model, old, "sight_only", seed, world=everyday
            )["right_name"]
    if not (model.cortex.verify_dales_law() and model.sensory_brain.net.verify_dales_law()):
        raise AssertionError("Dale's law is broken")
    return out


def false_notes(model: SpikingCorticalTransformer, seed: int) -> Dict[str, Any]:
    world, out = InventedWorld(30, seed), {}
    model.notebook, model.max_names = Notebook(), len(CORE_CONCEPTS)
    rng = np.random.default_rng(seed + 90_000)
    for name in world.all_concepts:
        meet(model, world, name, rng)
    right = model.notebook
    no_notes = copy.deepcopy(right)
    for page in no_notes.pages.values():
        page.said.clear()
    model.notebook = no_notes
    out["new_only_names_written"] = ask_about(model, world, world.all_concepts, CONDITIONS["clear"], seed)
    for share in WRONG:
        books = misleading_notebooks(right, world.specs, share, seed)
        for how in ("checks", "two_tellers", "gullible"):
            reads_like(model, how, books[how])
            out[f"new_wrong_{share:.2f}_{how}"] = ask_about(model, world, world.all_concepts, CONDITIONS["clear"], seed)
    return out


# -- Handbook ---------------------------------------------------------------------


def handbook() -> Notebook:
    """What somebody else wrote about the everyday objects. No sketches: the brain knows them by name."""
    out = Notebook()
    for name in CORE_CONCEPTS:
        out.write(name, said={a: describe(CONCEPT_SPECS[name], a) for a in _actions_for(name)})
    return out


def ask_named(model: SpikingCorticalTransformer, questions: Sequence[ReasoningEpisode]) -> np.ndarray:
    """For each question: whether the description was right, looked up, and a note was doubted."""
    rows = []
    for ep in questions:
        res = model.think_and_generate(ep.prompt)
        if res.simultaneous_count:
            raise AssertionError("simultaneous spikes")
        ok = _score_generation(res.generated_text, res.generated_tokens, ep)["grounded_sentence_ok"]
        rows.append((ok, res.looked_up, res.doubted_note))
    return np.array(rows, dtype=float)


def use_handbook(model: SpikingCorticalTransformer, seed: int) -> Dict[str, Any]:
    questions = build_fair_questions(seed, CORE_CONCEPTS, CORE_CONCEPTS, per_action=2)
    right = handbook()
    specs = {c: CONCEPT_SPECS[c] for c in CORE_CONCEPTS}
    books = {share: misleading_notebooks(right, specs, share, seed) for share in WRONG}
    found: Dict[str, List[np.ndarray]] = {}
    for learner, withheld in untold_learners(model, seed):
        for kind in ("untold", "told"):
            qs = [q for q in questions if ((q.target_noun, q.action_mode) in withheld) == (kind == "untold")]
            learner.notebook = None
            found.setdefault(f"handbook_{kind}_none", []).append(ask_named(learner, qs))
            for share, book in books.items():
                for reader in READERS:
                    reads_like(learner, reader, book[reader])
                    found.setdefault(f"handbook_{kind}_wrong_{share:.2f}_{reader}", []).append(ask_named(learner, qs))
    return {
        k: dict(zip(("correct_description", "looked_up", "doubted"), np.concatenate(v).mean(axis=0).tolist()))
        for k, v in found.items()
    }


PARTS: Dict[str, Callable[[SpikingCorticalTransformer, int], Dict[str, Any]]] = {
    **{f"many_{h}_{b}": partial(many_objects, holds=h, busy=b) for b in (True, False) for h in HOLDS
       if not (b and h == "six_names")},
    "false_notes": false_notes, "handbook": use_handbook,
}


def grow_up(job: Tuple[str, int]) -> None:
    folder, seed = job
    raise_brain("together", seed).save_checkpoint(Path(folder) / str(seed) / "brain.npz")


def run_part(job: Tuple[str, int, str]) -> Dict[str, Any]:
    folder, seed, part = job
    return PARTS[part](SpikingCorticalTransformer.load_checkpoint(Path(folder) / str(seed) / "brain.npz"), seed)


def _shown(metric: str, s: Dict[str, float]) -> str:
    scale = 1 if metric in ("thousand_neurons", "million_synapses") else 100
    return f"{scale * s['mean']:.1f}±{scale * s['std']:.1f}"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="report on the reserved final seeds")
    ap.add_argument("--brains", type=Path, help="folder to keep the raised brains in, and to take them from")
    ap.add_argument("--parts", nargs="+", choices=tuple(PARTS), default=list(PARTS))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    seeds = FINAL_SEEDS if args.final else DEV_SEEDS
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(args.workers or os.cpu_count() or 1) as pool:
        folder = args.brains or Path(tmp)
        list(pool.map(grow_up, [(folder, s) for s in seeds if not (folder / str(s) / "brain.npz").exists()]))
        jobs = [(folder, s, part) for part in args.parts for s in seeds]
        rows = [{"seed": s} for s in seeds]
        for (_, seed, _), found in zip(jobs, pool.map(run_part, jobs)):
            rows[seeds.index(seed)].update(found)
    summary = summarize(rows)
    for section, metrics in summary.items():
        print(f"{section:40s} " + "  ".join(f"{m} {_shown(m, s)}" for m, s in metrics.items()))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"seeds": list(seeds), "summary": summary, "per_seed": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
