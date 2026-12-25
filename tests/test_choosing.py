"""Choosing what helps: one circuit that learns which help is worth it."""

import numpy as np
import pytest

from neurogenesis.brain.choosing import ANSWER, Chooser, Comparison, Option, ahead, same_twice
from neurogenesis.benchmarks.choosing_benchmark import NEW_TOOLS
from neurogenesis.benchmarks.choosing_player import PRACTICE_FROM
from neurogenesis.benchmarks.help_benchmark import TASKS


def live(chooser, rounds, help_right, own_right=0.5, seed=0):
    """Answer at once by poor senses, or ask first, at the cost of 20 acts; returns how often it asked in the end."""
    rng, asked = np.random.default_rng(seed), []
    for n in range(rounds):
        chooser.curiosity = max(0.0, 0.5 - n / rounds)
        way = [chooser.choose("x", [Option(ANSWER, 0, 0.1), Option("tool", "dial", 0.1, acts=20)])]
        asked.append(way[0].option.means == "tool")
        if asked[-1]:
            way[0].acts = 20
            way.append(chooser.choose("x", [Option(ANSWER, 0, 0.1, {"tool": 1.0})]))
        chooser.hear(way, bool(rng.random() < (help_right if asked[-1] else own_right)))
    return float(np.mean(asked[-50:]))


def test_it_learns_to_fetch_help_that_helps_and_to_leave_help_that_does_not():
    good, useless = Chooser(1), Chooser(1)
    assert live(good, 300, help_right=1.0) > 0.9
    assert live(useless, 300, help_right=0.5) < 0.1
    assert good.ties == 0 and good.values.net.verify_dales_law()


def test_effort_decides_between_equals():
    chooser = Chooser(0)
    near, far = Option("tool", "a", acts=1), Option("tool", "b", acts=60)
    assert chooser.choose("x", [far, near]).option is near
    chooser.always = ("person",)
    assert chooser.choose("x", [near, Option("person", acts=90)]).option.means == "person"


def test_what_was_learned_survives_being_saved(tmp_path):
    chooser = Chooser(2)
    live(chooser, 60, 1.0)
    chooser.proved("dial", False)
    chooser.save(tmp_path / "c.npz")
    again = Chooser.load(tmp_path / "c.npz")
    options = [Option(ANSWER, 0, 0.1), Option("tool", "dial", 0.1)]
    first, second = (c.choose("x", options) for c in (chooser, again))
    assert first.hope == second.hope and first.option.means == second.option.means
    assert again.trust == chooser.trust and again.toil == chooser.toil


def test_a_choice_is_not_blamed_for_a_later_mistake():
    """What follows a good choice may be done badly; the choice is judged by how good things looked then."""
    chooser = Chooser(0)
    for _ in range(80):                    # with help it knows which is right
        way = [chooser.choose("x", [Option("tool", "t")]),
               chooser.choose("x", [Option(ANSWER, 0, 0.0, {"tool": 1.0}), Option(ANSWER, 1, 0.0, {"tool": -1.0})])]
        chooser.hear(way, way[1].option.what == 0)
    before = chooser.choose("x", [Option("tool", "t")]).hope
    way = [chooser.choose("x", [Option("tool", "t")]),
           chooser.choose("x", [Option(ANSWER, 1, 0.0, {"tool": -1.0})])]
    way[1].others.append((o := Option(ANSWER, 0, 0.0, {"tool": 1.0}), chooser.cells("x", o), 1.0))
    chooser.hear(way, False)
    assert chooser.choose("x", [Option("tool", "t")]).hope > before - 0.02


def test_trust_falls_quickly_and_only_for_those_who_were_wrong():
    chooser = Chooser(0)
    chooser.was({"dial": 3, "person": 4}, 3, True)         # 3 was right
    assert chooser.trust == {"dial": 1.0, "person": 0.75}
    chooser.was({"dial": 3, "person": 4}, 3, False)        # 3 was wrong; nobody knows about 4
    assert chooser.trust == {"dial": 0.75, "person": 0.75}


def test_how_clearly_one_is_ahead():
    lead = ahead([0.2, 0.5, 0.4], 0.05)
    assert lead[1] > 0 > lead[2] > lead[0] and max(np.abs(lead)) < 1
    assert same_twice(0.2, 0.22) == pytest.approx(0.21) and same_twice(0.2, 0.9) is None and same_twice(None, 0.2) is None


def test_the_most_fitting_tool_has_the_last_word():
    chooser = Chooser(0)
    chooser.always = ("tool",)
    dials = {"good": [0.1, 0.9], "poor": [0.9, 0.1], "broken": None}
    c = Comparison(chooser, lambda o: chooser.choose("x", o).option, {"poor": 0.6, "good": 0.95, "broken": 0.9}, lambda t, _: dials[t])
    c.most((0, 1))                         # what to make of it, it has yet to learn
    assert sorted(c.used) == ["broken", "good", "poor"] and c.said[1] > 0 > c.said[0]
    assert c.claim() == {"good": 1} and chooser.trust["broken"] < 1


def test_practice_is_not_a_test():
    assert PRACTICE_FROM > TASKS and "played_broken" in NEW_TOOLS
