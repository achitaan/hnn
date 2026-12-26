"""Living in a home alone: what is unsure is asked, the day ends, the diary teaches, and nothing is learned in an exam."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from neurogenesis.benchmarks.living_benchmark import ACTS, OwnWordsHome, errands, exam, wanted
from neurogenesis.brain.living import DO, GO, MAKE, Aim, Dweller, Resident, Standards
from neurogenesis.brain.choosing import Chooser, Option
from neurogenesis.brain.consequences import Consequences, Doing
from neurogenesis.benchmarks.goal_benchmark import exam as goal_exam
from neurogenesis.conversation.conversation import learn_to_converse
from neurogenesis.mind.mind import Mind, learn_skill
from neurogenesis.shared.experience import Diary, Episode, Moment, split
from neurogenesis.shared.words import Meanings
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer
from neurogenesis.world.living_home import DOES, LivingHome

CHECKPOINT = Path(__file__).resolve().parent.parent / "checkpoints" / "gpt_latest.npz"


def test_answers_shift_what_counts_as_cold():
    standards = Standards(["cold", "hot"], seed=0)
    assert standards.likely("cold", 0.5) > 0.9 and standards.likely("cold", -0.2) < 0.1
    assert 0.5 < standards.likely("cold", 0.2) < 1 - Dweller.UNSURE       # it never asked, so it is not sure
    for _ in range(6):
        standards.learn("cold", 0.2, False)
        standards.learn("cold", 0.4, True)
    assert standards.likely("cold", 0.2) < 0.3 and standards.likely("cold", 0.4) > 0.9
    assert standards.likely("hot", 0.2) > 0.5                     # another word has cells of its own
    assert standards.circuit.net.verify_dales_law()


@pytest.fixture(scope="module")
def mind() -> Mind:
    model = SpikingCorticalTransformer.load_checkpoint(CHECKPOINT)
    mind = Mind(model, learn_to_converse(model, 0).listener)
    learn_skill(mind, "wishes", 0)
    mind.model.consequences = None
    return mind


@pytest.fixture(scope="module")
def lived(mind: Mind) -> Dweller:
    who = Dweller(copy.deepcopy(mind), LivingHome(5), seed=5)
    who.live(6, ACTS)
    return who


def test_finds_its_way_and_what_things_do(lived: Dweller):
    home = lived.home
    assert lived.acts <= 6 * ACTS + 1 and lived.days == 6         # it called out once when it came
    wrong = [door for door, there in lived.doors.items() if home.doors.get(door, door[0]) != there]
    assert len(lived.doors) > 40 and len(wrong) <= 1              # three slips in a row pass for a wall
    assert home.kind_of(lived.person) == "person"
    assert all(not lived.home.things[i].fixed or home.furniture[i][1] == place for i, place in lived.furniture.items())
    used = {d.using for d in lived.mind.model.consequences.doings.values() if d.using}
    assert used and any(home.furniture[int(u.split()[1])][0] in DOES for u in used)
    assert not lived.mind.model.consequences.lived                  # days at home are kept in the diary only
    assert {aim.sort for _, aim, _ in lived.log} >= {GO, DO, MAKE}


def test_an_exam_teaches_nothing(lived: Dweller):
    diary, weights = len(lived.mind.diary), lived.standards.circuit.net.syn_weight.copy()
    acts = lived.acts
    found = exam(lived, errands(5, 1000, 1))
    assert 0 <= found["mean"] <= 1 and lived.acts == acts and len(lived.mind.diary) == diary
    assert np.array_equal(weights, lived.standards.circuit.net.syn_weight)


def test_does_not_do_again_what_came_to_nothing(lived: Dweller):
    """Whatever it calls the act: "drop" from its lessons and dropping here are the same."""
    who = copy.deepcopy(lived)
    known = who.mind.model.consequences
    known._cell_for("drop")
    known.doings.setdefault("drop (9)", Doing("drop"))
    known._cell_for("drop (9)")
    felt = np.full(24, 0.4, np.float32)
    who.tried[1] = [(felt, ("drop", None))]
    assert all(who._has_tried(1, split(felt), e) for e in ("drop", "drop (9)"))
    wet = felt.copy()
    wet[3] = 0.9                                  # one sensation of 24 is enough to make it another thing to try with
    assert not who._has_tried(1, split(wet), "drop")
    assert "drop" not in who._events() and "drop (9)" in who._events()


def test_does_not_set_itself_what_is_kept_for_the_exam(mind: Mind):
    who = Dweller(copy.deepcopy(mind), LivingHome(5), seed=5, barred=[frozenset({"bread", "wet"})])
    assert "wet" not in who._askable("bread") and "wet" in who._askable("apple")


def test_takes_the_worthiest_or_any(lived: Dweller):
    aims = [Aim(GO, 0.1, place=1), Aim(DO, 0.5, thing=1, steps=("drop", None)), Aim(MAKE, 0.2, thing=2)]
    assert lived.most_worth(aims) is aims[1]
    assert {lived.any_of_a_sort(aims).sort for _ in range(30)} == {GO, DO, MAKE}


def test_errands_ask_for_more_than_one_thing():
    home = LivingHome(3)
    listed = errands(3, 0, 2)
    for kind, number in errands(3, 1000, 3):
        home.begin(kind, number)
        asks = wanted(home)
        assert asks is None or len(asks) > 1 or home.task.goal.thing
        assert (kind, number) not in listed


def test_asks_what_an_unheard_word_means(mind: Mind):
    home = OwnWordsHome(5)
    home.own = {"wet": "zorvix"}
    who = Dweller(copy.deepcopy(mind), home, Meanings(), seed=5)
    who._wonder(("something", "zorvix", "."))
    assert list(who.wondering) == ["zorvix"]
    assert who._chance("zorvix", who._usual(next(iter(who.things.values())))) == 0.5
    who.live(6, ACTS)
    assert who.means == {"zorvix": "wet"}
    assert who._wish("bring me something zorvix .").qualities == ("wet",)


def moved(mind: Mind) -> Resident:
    """Somebody who has lived elsewhere before: there, something came of using things in room 1."""
    mind = copy.deepcopy(mind)
    known = mind.model.consequences = Consequences(5)
    before, after = np.full(24, 0.4), np.full(24, 0.4)
    after[0] = 0.95
    there = Episode(Moment(before, frozenset({("place", 1)})), "use", Moment(after), "home")
    mind.diary = Diary([there] * 3)
    for episode in mind.diary:
        known.live(episode)
    assert known.doings
    mind.chooser = Chooser(5)
    return Resident(mind, LivingHome(5), seed=5)


def test_what_worked_in_an_earlier_home_is_not_expected_in_a_new_one(mind: Mind):
    who = moved(mind)
    old, seen = set(who.mind.model.consequences.doings), who.mind.model.consequences.seen
    assert old and who._events() == []
    who.live(3, ACTS)
    known, diary = who.mind.model.consequences, who.mind.diary
    assert old <= set(known.doings) and not old & set(who._events())       # still known, for talking about it
    assert known.doings.keys() - old and known.seen > seen
    assert {e.where for e in diary.episodes[3:]} == {who.where} and who.where != "home"
    assert who.mind._learned_from == len(diary)


def test_a_newcomer_does_not_look_forever(mind: Mind):
    """In a home that it hardly knows there may be nothing left that it can reach."""
    who = moved(mind)
    found = goal_exam(who, [("ask", 1), ("look_up", 1), ("measure", 1)], "all")
    assert found["acts"] <= 150


def test_a_mind_keeps_what_it_learned_about_choosing_help(mind: Mind, tmp_path: Path):
    mind = copy.deepcopy(mind)
    mind.chooser = Chooser(5)
    options = [Option("answer", 0, 0.1), Option("tool", "dial", 0.1)]
    for _ in range(5):
        mind.chooser.hear([mind.chooser.choose("x", options)], False)
    mind.save(tmp_path / "mind.npz")
    again = Mind.load(tmp_path / "mind.npz")
    assert mind.chooser.choose("x", options).hope == again.chooser.choose("x", options).hope
