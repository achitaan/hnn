"""Finding out by playing what unknown things are good for."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from neurogenesis.benchmarks.gadget_benchmark import Told, exam
from neurogenesis.brain.choosing import Chooser
from neurogenesis.brain.discovering import PLAY, PRY, Discoverer
from neurogenesis.brain.tool_use import ToolUser
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.mind.mind import Mind, learn_skill
from neurogenesis.shared.interfaces import Act
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.transformer.tool_talk import ToolTalk
from neurogenesis.world.gadgets import DOERS, METERS, NEW_KINDS, OPENER, STILL, GadgetHome
from neurogenesis.world.living_home import _usual, fits

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "gpt_latest.npz"


def number(home: GadgetHome, kind: str) -> int:
    return next(i for i, t in home.things.items() if t.kind == kind)


def together(home: GadgetHome, sort: str, kind: str):
    """An everyday thing in the hand, next to the first gadget of this sort."""
    home.new_day()
    gadget = next(g for g in home.gadgets.values() if g.sort == sort)
    tool, thing = number(home, gadget.name), next(i for i, t in home.things.items() if not t.fixed and t.kind not in home.gadgets)
    home.things[thing].state = _usual(kind)
    home.things[thing].place, home.held, home.place = None, thing, home.things[tool].place
    return tool, thing


def test_practice_and_final_tools_share_no_effect():
    changed = {which: {s for d in DOERS[which].values() for s in d.sets} for which in DOERS}
    assert not changed["fresh"] & (changed["practice"] | changed["final"])
    assert not changed["practice"] & changed["final"] and not set(METERS["practice"].values()) & set(METERS["final"].values())


def test_doers_change_things_unless_broken():
    home = GadgetHome(3)
    sort = next(g.sort for g in home.gadgets.values() if g.does is not None and g.sort in ("sweetener", "pepper", "bell"))
    for there, changes in ((home, True), (home.with_help(broken_gadgets=home.gadgets), False)):
        tool, thing = together(there, sort, "rock")
        before = {s: v.copy() for s, v in there.state_of(thing).items()}
        for _ in range(6):
            there.act(Act("use", thing, tool))
        assert any(np.abs(there.state_of(thing)[s] - before[s]).max() > 0.2 for s in before) == changes


def test_only_the_opener_opens_locks():
    home = GadgetHome(3)
    for sort, opens in ((STILL, False), (OPENER, True)):
        home.new_day()
        place = min(home.locked)
        held = number(home, next(g.name for g in home.gadgets.values() if g.sort == sort))
        home.held, home.things[held].place, home.place = held, None, place
        for _ in range(6):
            home.act(Act("open"))
        assert (home.lid(place) == "open") == opens


def test_errands_need_the_new_tools_and_are_the_same_without_them():
    home, without = GadgetHome(4), GadgetHome(4).with_help(gadgets_there=False)
    for kind in NEW_KINDS:
        for n in range(3):
            home.begin(kind, n)
            without.begin(kind, n)
            assert home.task == without.task and len(home.things) - len(without.things) == len(home.gadgets)
            if kind in ("gadget", "gadget_two"):
                loose = [t for t in home.things.values() if not t.fixed]
                assert not any(fits(t.kind, s, home.task.goal) for t in loose for _, s in home._after(t.state, 2, gadgets=False))
            if kind == "reach":
                right = [t for t in home.things.values() if t.kind == home.task.goal.thing]
                assert len(right) == 1 and right[0].inside and right[0].place in home.locked


@pytest.fixture(scope="module")
def mind() -> Mind:
    model = SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)
    mind = Mind(model, learn_to_converse(model, 0).listener)
    learn_skill(mind, "wishes", 0)
    mind.tools = ToolTalk(model, ToolUser(model.sensory_brain, 0), 0)          # it has never held a tool
    mind.model.consequences = None
    mind.chooser = Chooser(5)
    return mind


@pytest.fixture(scope="module")
def lived(mind: Mind) -> Discoverer:
    who = Discoverer(copy.deepcopy(mind), GadgetHome(5), seed=5)
    who.live(8, 200)
    return who


def test_plays_and_finds_out_what_things_do(lived: Discoverer):
    assert {aim.sort for _, aim, _ in lived.log} >= {PLAY, PRY}
    learned = [d for d in lived.mind.model.consequences.doings.values() if d.using in lived.sketches]
    assert learned and all(not any(f[0] == "place" for f in d.needs) for d in learned)      # it works in every room
    assert lived.chooser.ties == 0 and lived.chooser.values.net.verify_dales_law()


def test_knows_strange_things_again_by_their_looks(lived: Discoverer):
    often = [name for name, days in lived.met_on.items() if len(days) >= 4]
    assert len(often) >= len(lived.home.gadgets) // 2
    assert all(name.startswith("strange ") for name in often)


def test_an_exam_teaches_nothing_and_broken_tools_lose_its_trust(lived: Discoverer):
    who = copy.deepcopy(lived)
    diary, plays = len(who.mind.diary), len(who.used_on)
    exam(who, [("gadget", 1), ("gadget", 2)], "broken_gadgets")
    assert len(who.mind.diary) == diary and len(who.used_on) == plays
    trust = [who.chooser.trust.get(k, 1.0) for k in who.sketches]
    assert min(trust) < 1.0


def test_can_be_told(lived: Discoverer):
    who = copy.deepcopy(lived)
    who.__class__ = Told
    who.tell()
    does = [g for g in who.home.gadgets.values() if g.does is not None]
    assert len(who.truth) == len(does) and any(map(any, who.keys.values()))
