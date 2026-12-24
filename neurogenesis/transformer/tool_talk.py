"""
Reaching for a tool in the middle of a conversation.

`ToolTalk` puts a `ToolUser` next to a `SpikingCorticalTransformer`. Nobody says when to use a
tool. On every turn the brain works out by itself whether one is worth fetching:

- "which one is hotter ?" compares two things in working memory (`ToolUser.answer`).
- "i touch the first one ." describes one. Before speaking, the brain compares what it feels
  with what it remembers of such a thing. Something that feels odd may be odd, or its hand may
  be unsure. For each quality that a tool tells about, a spiking circuit weighs speaking
  straight away against checking first. Whether that was worth it is learned from hearing
  whether the sentence was right, separately for each act: heat matters to touch, not to look.

What a tool showed stays in working memory, so later turns use it and nothing is measured twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from neurogenesis.brain.exploration import SENSES
from neurogenesis.brain.tool_use import (
    HELP_AT, N_QUALITIES, SENSE_OF, SENSE_SIZES, NotUnderstood, ToolUser, ValueCircuit, _tuned,
)
from neurogenesis.transformer.episodes import ACTION_MODES
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer, ThoughtGenerationResult

ODD_AT = np.array([0.0, 1.5, 2.5, 3.5, 5.0, 8.0, 14.0])   # times the typical mismatch with memory
UNSURE_AT = np.array([0.02, 0.05, 0.09, 0.14])            # that typical mismatch: how unsure the senses are

# For each tool within reach, a function that uses it on the object in a place of the scene
Bench = Mapping[str, Callable[[int], float]]


@dataclass
class Check:
    """One quality that was weighed: speak straight away, or check with this tool first."""

    tool: str
    leave: np.ndarray       # active cells
    fetch: np.ndarray
    hope_leaving: float
    hope_fetching: float


@dataclass
class Turn:
    text: str
    tool: Optional[str]                             # fetched in this turn, if any
    slot: int                                       # the object spoken about
    thought: Optional[ThoughtGenerationResult]      # None when two things were compared
    checks: List[Check] = field(default_factory=list)
    simultaneous_count: int = 0


class ToolTalk:
    def __init__(self, model: SpikingCorticalTransformer, tools: ToolUser, seed: int = 0):
        self.model, self.tools = model, tools
        self.rng = np.random.default_rng(seed)
        # Leaving a quality: how odd it feels, and that together with how unsure the senses are.
        # Checking it: how unsure they are, and how well the tool fits. For each act and quality.
        self._leave = (len(ACTION_MODES) * N_QUALITIES, len(ODD_AT) * (1 + len(UNSURE_AT)))
        self._fetch = (len(ACTION_MODES) * N_QUALITIES, len(UNSURE_AT))
        self.values = ValueCircuit(int(np.prod(self._leave) + np.prod(self._fetch)) + len(HELP_AT), seed)
        self._sensed: Dict[int, Dict[str, Any]] = {}
        self._familiar: Set[int] = set()        # would be taken for new, but only one quality is odd
        self._measured: Set[Tuple[int, int]] = set()

    def turn(
        self, prompt: str, raw_stimuli: Optional[Dict[int, Dict[str, Any]]] = None, bench: Optional[Bench] = None,
        *, curiosity: float = 0.0,
    ) -> Turn:
        """
        One turn, like `think_turn`. `raw_stimuli` starts a new scene; its objects need a second
        take (`again`) to be compared. With `curiosity` it sometimes leaves the choice to chance.
        """
        bench = bench or {}
        if raw_stimuli is not None:
            self._sensed, self._measured = {i: self.model._look_at(s) for i, s in raw_stimuli.items()}, set()
            self._familiar = {i for i, s in self._sensed.items() if self._only_odd(s)}
        compared = self._compare(prompt, bench, new_scene=raw_stimuli is not None)
        if compared is not None:
            return compared

        before = self.model._wm_last_attended_slot if raw_stimuli is None else None
        thought = self._think(prompt, raw_stimuli is not None)
        checks, ties = self._weigh(thought, bench)
        ties += thought.simultaneous_count
        slot, tool = thought.attended_slot, None
        if checks:
            pick, fetch = self.choose(checks, curiosity)
            if fetch:
                tool = pick.tool
                self._read(tool, slot, bench)
                if raw_stimuli is None:
                    self._perceive_again(slot, before)
                thought = self._think(prompt, raw_stimuli is not None)
                ties += thought.simultaneous_count
                checks = [pick]
        return Turn(thought.generated_text, tool, thought.attended_slot, thought, checks, ties)

    def choose(self, checks: Sequence[Check], curiosity: float = 0.0) -> Tuple[Check, bool]:
        """The check that seems most worth it, and whether to go and make it."""
        if self.rng.random() < curiosity:
            return checks[int(self.rng.integers(len(checks)))], self.rng.random() < 0.5
        pick = max(checks, key=lambda c: c.hope_fetching - c.hope_leaving)
        return pick, pick.hope_fetching > pick.hope_leaving

    def learn(self, turn: Turn, reward: float) -> None:
        """Hear whether what was said was right (0 to 1), less what fetching a tool cost."""
        for check in turn.checks:
            if turn.tool is None:
                self.values.learn(check.leave, reward - check.hope_leaving)
            else:
                self.values.learn(check.fetch, reward - check.hope_fetching)

    # -- Comparing two things --------------------------------------------------

    def _compare(self, prompt: str, bench: Bench, new_scene: bool) -> Optional[Turn]:
        question = prompt.strip().split(" . ")[-1]
        if not question.endswith("?") or len(self._sensed) != 2 or any("again" not in s for s in self._sensed.values()):
            return None
        try:
            self.tools.understand(question)
        except NotUnderstood:
            return None
        if new_scene:
            self._remember_scene()
        first, second = ([self._sensed[i], self._sensed[i]["again"]] for i in (0, 1))
        choice = self.tools.answer(question, first, second, bench)
        self.model._wm_last_attended_slot = choice.answer       # so that "it" means this one next
        self.model._wm_last_attended_entity = self.model._wm_slots[choice.answer].entity_name
        return Turn(choice.sentence, choice.tool, choice.answer, None, [], choice.simultaneous_count)

    # -- Speaking about one thing ------------------------------------------------

    def _stimuli(self) -> Dict[int, Dict[str, Any]]:
        """
        What is felt can make a known thing seem new because one quality of it is odd. If it would
        be familiar but for that one, the second take, which is there to tell new things apart, is
        left out, so that the brain says what is odd instead of asking what it is.
        """
        return {i: {k: v for k, v in s.items() if k != "again"} if i in self._familiar else s
                for i, s in self._sensed.items()}

    def _only_odd(self, sensed: Dict[str, Any]) -> bool:
        explorer, again = self.model._explorer(), sensed.get("again")
        if explorer is None or not again:
            return False
        takes = [{k: v for k, v in t.items() if k in SENSES} for t in (sensed, again)]
        word, strangeness = explorer.closest(takes)
        if strangeness <= explorer.NEW_ABOVE:
            return False
        memory = self.model._remember(word)[0]
        off = {
            (sense, i): error for sense in ("touch", "taste", "sound") if all(sense in t for t in takes)
            for i, error in enumerate(np.abs(
                np.mean([t[sense] for t in takes], axis=0) - getattr(memory, f"imagined_{sense}")))
        }
        if not off:
            return False
        sense, i = max(off, key=off.get)
        for take in takes:
            take[sense] = take[sense].copy()
            take[sense][i] = getattr(memory, f"imagined_{sense}")[i]
        return not explorer.is_new(takes)

    def _think(self, prompt: str, new_scene: bool) -> ThoughtGenerationResult:
        if new_scene:
            return self.model.think_turn(prompt, raw_stimuli=self._stimuli(), reset=True)
        return self.model.think_turn(prompt)

    def _remember_scene(self) -> None:
        names = [f"object_{i}" for i in range(len(self._sensed))]
        self.model.reset_working_memory()
        self.model._wm_slots = self.model.encode_scene_to_working_memory(names, raw_stimuli=self._stimuli())

    def _perceive_again(self, slot: int, attended_before: Optional[int]) -> None:
        """Take the reading into working memory, as if the conversation had only just come here."""
        model = self.model
        names = [s.entity_name for s in model._wm_slots]
        stated = {s.slot_idx: list(s.stated_attrs) for s in model._wm_slots}
        model._wm_slots = model.encode_scene_to_working_memory(names, stated, self._stimuli())
        model._wm_turn_count -= 1
        model._wm_last_attended_slot = attended_before
        model._wm_last_attended_entity = None if attended_before is None else names[attended_before]

    def _read(self, tool: str, slot: int, bench: Bench) -> None:
        sensed, shown = self._sensed[slot], bench[tool](slot)
        read = self.tools.with_reading(sensed, tool, shown)
        read["measured"] = {**sensed.get("measured", {}), **{
            s: tuple(sorted({*sensed.get("measured", {}).get(s, ()), *which})) for s, which in read["measured"].items()
        }}
        if "again" in sensed:
            again = self.tools.with_reading(sensed["again"], tool, shown)
            again.pop("measured")
            read["again"] = again
        self._sensed[slot] = read
        self._familiar.add(slot)        # it was recognised before, and a reading does not make it new
        self._measured.add((slot, self.tools.imagine(tool, shown)[0]))

    def _weigh(self, thought: ThoughtGenerationResult, bench: Bench) -> Tuple[List[Check], int]:
        """For every quality that a tool within reach tells about: how good does leaving or checking it seem?"""
        slot = thought.attended_slot
        sensed = self._sensed.get(slot)
        word = self._recognised(slot)
        if thought.asked or sensed is None or word is None:
            return [], 0
        odd, unsure = self._oddness(sensed, word)
        best: Dict[int, Tuple[float, str]] = {}
        for tool in bench:
            if tool in self.tools.tools:
                tells = np.abs(self.tools.tells(tool))
                quality = int(np.argmax(tells))
                best[quality] = max(best.get(quality, (0.0, "")), (float(tells[quality]), tool))
        checks, ties = [], 0
        for quality, (fits, tool) in sorted(best.items()):
            if quality not in odd or (slot, quality) in self._measured:
                continue
            leave, fetch = np.zeros(self._leave), np.zeros(self._fetch)
            at = ACTION_MODES.index(thought.action_mode) * N_QUALITIES + quality
            feels_odd, is_unsure = _tuned(odd[quality], ODD_AT), _tuned(unsure, UNSURE_AT)
            leave[at] = np.concatenate([feels_odd, np.outer(is_unsure, feels_odd).ravel()]) / 2
            fetch[at] = is_unsure / 2
            nothing = np.zeros(len(HELP_AT))
            cells = (
                np.concatenate([leave.ravel(), np.zeros(fetch.size), nothing]),
                np.concatenate([np.zeros(leave.size), fetch.ravel(), _tuned(fits, HELP_AT) / 2]),
            )
            (leaving, t0), (fetching, t1) = (self.values.hope(c) for c in cells)
            ties += t0 + t1
            checks.append(Check(tool, cells[0], cells[1], leaving, fetching))
        return checks, ties

    def _recognised(self, slot: int) -> Optional[str]:
        state = self.model._wm_slots[slot]
        if state.unfamiliar:
            return None
        return next((w for w, s in self.model.sensory_brain.noun_word_to_slot.items() if s == state.noun_slot), None)

    def _oddness(self, sensed: Mapping[str, Any], word: str) -> Tuple[Dict[int, float], float]:
        """
        How far each felt quality is from memory, in units of how far the qualities typically
        are, and that unit.
        """
        memory = self.model._remember(word)[0]
        off: Dict[int, float] = {}
        for s, sense in enumerate(SENSE_SIZES):
            remembered = getattr(memory, f"imagined_{sense}", None)
            if sense in sensed and remembered is not None:
                off.update(zip(np.flatnonzero(SENSE_OF == s).tolist(), np.abs(sensed[sense] - remembered).tolist()))
        typical = max(float(np.median(list(off.values()))), 1e-3) if off else 1.0
        return {quality: error / typical for quality, error in off.items()}, typical

    # -- Keeping what was learned ----------------------------------------------

    def save(self, path: str | Path) -> None:
        """What was learned about checking. `model` and `tools` have their own `save`."""
        np.savez_compressed(
            path, weights=self.values.net.syn_weight, theta_base=self.values.net.theta_base,
            times_used=self.values.times_used, meta_json=json.dumps({"seed": self.values.seed}),
        )

    @classmethod
    def load(cls, path: str | Path, model: SpikingCorticalTransformer, tools: ToolUser) -> "ToolTalk":
        data = np.load(path, allow_pickle=False)
        talk = cls(model, tools, int(json.loads(str(data["meta_json"]))["seed"]))
        talk.values.net.syn_weight[:], talk.values.net.theta_base[:] = data["weights"], data["theta_base"]
        talk.values.times_used = data["times_used"]
        return talk
