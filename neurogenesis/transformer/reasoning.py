"""
Working out what was never told, by thinking events through.

A brain that has played with a few things (`play_with_things`) knows what heating, cooling,
soaking and dropping do to something that feels a certain way. Here that knowledge is used to
answer questions about any object it can imagine or sense:

  "i soak the pillow . i cool it . is it hard ?"        -> "the pillow is hard ."
  "i cool the water . i touch it ."                     -> "it is the water , it feels cold and hard ."
  "how do i make the pillow hard ?"                     -> "soak it , then cool it ."
  "the water is hard now . why ?"                       -> "cool it ."

It pictures the object, lets the events happen to the picture one after another, and looks at
the result. To find a way of bringing something about, it does so many times over (`brain.planning`).
The answers to "is it", "how" and "why" are set phrases filled in with what it
concluded; descriptions come from the language cortex, reading the changed picture.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from neurogenesis.brain.consequences import FELT, Consequences, State
from neurogenesis.brain.planning import Events, Plan, Planner
from neurogenesis.shared.experience import Moment, join, split
from neurogenesis.transformer.episodes import COMPARATIVE_CUES, parse_prompt, tokenize_text
from neurogenesis.world.events import EVENTS, happen
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS, EmbodiedWorld

if TYPE_CHECKING:
    from neurogenesis.transformer.spiking_transformer import (
        SpikingCorticalTransformer, ThoughtGenerationResult, WorkingMemorySlotState,
    )

_OPPOSITE = {"hot": "cold", "soft": "hard", "smooth": "rough", "wet": "dry", "loud": "quiet"}
_OPPOSITE.update({b: a for a, b in _OPPOSITE.items()})
_IDX = {w: i for i, w in enumerate(ATTRIBUTE_WORDS)}
NEWS = 0.25            # how much stronger a quality must have become to be worth mentioning first
MAX_PLAN = 2           # events tried in a row when looking for a way to change something
PLAY_OBJECTS = 12      # of the 24 everyday things, how many a brain sees anything happen to
PLAY_ROUNDS = 40       # each with one thing and a few events, one after the other
PLAY_EVENTS = 4
REPLAYS = 8            # times it goes over all of it again afterwards, each time slightly differently ...
SETTLE = 0.7           # ... and with this much less change than the time before, so that what fits everything settles


def things_played_with(seed: int, among: Sequence[str] = CORE_CONCEPTS) -> Tuple[str, ...]:
    order = np.random.default_rng(seed + 95_000).permutation(len(among))
    return tuple(among[int(i)] for i in order[:PLAY_OBJECTS])


def play_with_things(model: "SpikingCorticalTransformer", seed: int, rounds: int = PLAY_ROUNDS) -> List[Tuple[State, str, State]]:
    """
    Heat, cool, soak and drop half of the everyday things, feel what becomes of them, and go
    over it again afterwards.
    Returns what was lived through, as the senses delivered it.
    """
    rng = np.random.default_rng(seed + 96_000)
    world = EmbodiedWorld(seed=seed + 96_000)
    things = things_played_with(seed)
    model.consequences = Consequences(seed, backend=model.backend)

    def feel(state: State) -> State:
        return {k: np.clip(v + rng.normal(0.0, 0.03, v.shape), 0.0, 1.0).astype(np.float32) for k, v in state.items()}

    lived = []
    for _ in range(rounds):
        s = world.sample(things[int(rng.integers(len(things)))], variation=0.9, sensory_noise=0.03, rng=rng)
        state = {k: np.asarray(getattr(s, k), dtype=np.float32) for k, _ in FELT}
        for _ in range(PLAY_EVENTS):
            now = feel(state)
            event = EVENTS[int(rng.integers(len(EVENTS)))]
            after = happen(state, event)
            lived.append((now, event, feel(after)))
            model.consequences.watch(*lived[-1])
            state = after
    for again in range(1, REPLAYS + 1):
        for i in rng.permutation(len(lived)):
            before, event, after = lived[int(i)]
            before = {k: np.clip(v + rng.normal(0.0, 0.05, v.shape), 0.0, 1.0).astype(np.float32) for k, v in before.items()}
            model.consequences.watch(before, event, after, calm=SETTLE**again)
    model.consequences.lived = list(lived)
    return lived


def _state_of(slot: "WorkingMemorySlotState") -> Optional[State]:
    state = {k: getattr(slot, f"imagined_{k}") for k, _ in FELT}
    return None if any(v is None for v in state.values()) else state


def profile_of(model: "SpikingCorticalTransformer", state: State, image: Optional[np.ndarray] = None) -> np.ndarray:
    """How much of each quality something has that feels like `state`."""
    from neurogenesis.brain.connectome import BrainPerception

    return model._profile(BrainPerception(
        sim=None, stage_id=model.stage, input_modalities=[], imagined_image=image,
        imagined_touch=state["touch"], imagined_taste=state["taste"], imagined_sound=state["sound"],
        predicted_nouns=[], predicted_attributes=[], region_spike_counts={}, region_first_spike_ms={},
        region_active_fractions={}, activities={},
    ))


def _picture(
    model: "SpikingCorticalTransformer", slot: "WorkingMemorySlotState", state: State, usual: np.ndarray
) -> "WorkingMemorySlotState":
    """The object in `slot` as it would be if it felt like `state`, compared with how it `usual`ly is."""
    profile = profile_of(model, state, slot.imagined_image)
    profile[:8] = slot.sensory_profile[:8]  # none of the events changes what it looks like
    rise = profile - usual
    changed = np.flatnonzero((rise >= NEWS) & (profile >= 0.5))
    return replace(
        slot, sensory_profile=profile, contrast_keys=profile.copy(), felt_now=True,
        surprises=tuple(sorted((int(i) for i in changed), key=lambda i: -rise[i])),  # what is new is said first
        imagined_touch=state["touch"], imagined_taste=state["taste"], imagined_sound=state["sound"],
    )


def certainty(profile: np.ndarray, quality: str) -> float:
    """Above zero if something with this profile has the quality."""
    other = _OPPOSITE.get(quality)
    return float(profile[_IDX[quality]] - (profile[_IDX[other]] if other else 0.5))


def plans_for(known: Consequences, state: State, fit: Callable[[State], float], max_steps: int = MAX_PLAN,
              hopeless: float = Planner.HOPELESS, anywhere: bool = False) -> List[Plan]:
    """
    Ways to make a thing that feels like `state` fit, the most trusted first, without those trusted no more than `hopeless`.
    With `anywhere`, also ways that lead somewhere else first.
    """
    events = Events(known, anywhere)
    planner = Planner(events, events.steps, known.seed)
    return [p for p in planner.rank(Moment(join(state)), lambda m: fit(split(m.felt)), max_steps) if p.trust > hopeless]


def _clauses(prompt: str) -> List[List[str]]:
    parts = re.split(r"[.?;]", prompt.lower())
    return [toks for toks in (tokenize_text(p) for p in parts) if toks]


def think_through(
    model: "SpikingCorticalTransformer", prompt: str,
    raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None, max_gen_tokens: int = 13,
) -> Optional["ThoughtGenerationResult"]:
    """Answer a prompt that needs events to be thought through; None if this one does not."""
    known = model.consequences
    nouns = model.sensory_brain.noun_word_to_slot
    clauses = _clauses(prompt)
    if not clauses:
        return None
    question = clauses[-1]
    asks_how = question[0] == "how" and "make" in question
    asks_why = "why" in question
    asks_if = question[0] == "is" and any(t in COMPARATIVE_CUES for t in question) and "safe" not in question
    story: List[Tuple[Optional[str], str]] = []   # (object, event); None stands for "it"
    scene: List[List[str]] = []
    told_quality: Optional[str] = None
    for clause in clauses[:-1]:
        events = [(i, t) for i, t in enumerate(clause) if t in known.events]
        if events and clause[0] in ("i", "you", "we", "then", "now", "and"):
            for i, event in events:
                story.append((next((t for t in clause[i + 1:] if t in nouns), None), event))
        else:
            scene.append(clause)
            if asks_why and "is" in clause:
                told_quality = next((COMPARATIVE_CUES[t][0] for t in clause if t in COMPARATIVE_CUES), None)
    if not (story or asks_how or asks_why or asks_if):
        return None

    # Everything that is mentioned, in order; the question itself goes last
    if asks_why:
        named = [t for c in clauses for t in c if t in nouns][:1]
    else:
        named = [t for c in clauses for t in c if t in nouns]
    in_scene = [t for c in scene for t in c if t in nouns]
    if named and (asks_how or asks_why or not in_scene):
        scene = [["i", "see", "a", w] for w in dict.fromkeys(named)]
    ending = ["i", "look", "at", "it"] if (asks_how or asks_why or asks_if) else question
    parsed = parse_prompt(" . ".join(" ".join(c) for c in (*scene, ending)) + " .", known_nouns=list(nouns))
    if model.learned_attention:
        parsed = model._understand(parsed)
    entities = parsed.scene_entities or [f"object_{i}" for i in range(len(raw_stimuli or {}))]
    if not entities:
        return None
    slots = model.encode_scene_to_working_memory(entities, parsed.entity_explicit_attrs, raw_stimuli)

    # Let the story happen
    where = {slot.entity_name: i for i, slot in enumerate(slots)}
    at = len(slots) - 1
    usual = [slot.sensory_profile for slot in slots]
    done: List[str] = []
    for word, event in story:
        at = where.get(word, at) if word else at
        state = _state_of(slots[at])
        if state is None:
            return None
        slots[at] = _picture(model, slots[at], known.foresee(state, event), usual[at])
        done.append(event)
    model._compare_slots(slots)

    words: Optional[List[str]] = None
    if asks_if or asks_how or asks_why:
        at = next((where[t] for t in question if t in where), at)
        quality = told_quality or next((COMPARATIVE_CUES[t][0] for t in question if t in COMPARATIVE_CUES), None)
        if quality is None:
            return None
        name = model.sensory_brain.noun_slot_to_word[slots[at].noun_slot] or slots[at].entity_name
        parsed = replace(parsed, position_cue=f"pos_{at}" if at < 3 else "pos_last", query_cues=[], negated_cues=[])
        if asks_if:
            has = certainty(slots[at].sensory_profile, quality) > 0
            words = ["the", name, "is", *(() if has else ("not",)), quality, "."]
        else:
            state = _state_of(slots[at])
            if state is None:
                return None
            plans = plans_for(
                known, state, lambda s: certainty(_picture(model, slots[at], s, usual[at]).sensory_profile, quality),
                MAX_PLAN if asks_how else 1,
            )
            if not plans:
                words = ["i", "do", "not", "know", "."]
            else:
                done = list(plans[0].names)
                words = " , then ".join(f"{e} it" for e in done).split() + ["."]
    if words is None:
        parsed = model._resolve_operations(parsed, slots, previous=at)
    res = model._think_and_generate_with_slots(
        prompt=prompt, parsed=parsed, wm_slots=slots, max_gen_tokens=1 if words else max_gen_tokens,
    )
    if words:
        res = replace(res, generated_tokens=words, generated_text=" ".join(words).replace(" ,", ",").replace(" .", "."))
    return replace(res, imagined_events=tuple(done))
