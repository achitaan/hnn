"""A home to live in: things that change, tools, a notebook, a person, and tasks."""

import numpy as np
import pytest

from neurogenesis.shared.interfaces import Act
from neurogenesis.world.events import happen
from neurogenesis.world.living_home import (
    ACTIONS, CUPBOARD, HOME_TOOLS, KINDS, NOTEBOOK, PERSON, STOVE, KnowsAll, LivingHome, limits,
)


class Sure(LivingHome):
    SLIP = 0.0


def find(home, kind):
    return next(i for i, t in home.things.items() if t.kind == kind)


def go(home, kind):
    home.place = home.things[find(home, kind)].place


def hold(home, kind):
    i = find(home, kind)
    home.shut.clear()
    go(home, kind)
    assert home.act(Act("grab", i)).held == i
    return i


def layout(home):
    return home.place, [(t.kind, t.place, t.inside) for t in home.things.values() if t.kind not in (*HOME_TOOLS, NOTEBOOK)]


def test_the_plan_does_nearly_all_tasks_and_chance_does_not():
    for kind, row in limits((1, 2), 10).items():
        assert row["plan"] >= 0.95 and row["random"] < 0.2, (kind, row)
        if kind in ("measure", "ask", "look_up"):
            assert row["plan_without_help"] <= 0.7, (kind, row)


@pytest.mark.parametrize("kind", KINDS)
def test_help_changes_nothing_but_the_help(kind):
    home = LivingHome(3)
    alone = home.with_help(tools=False, person=False, notebook=False)
    first = home.begin(kind, 5)
    home.act(Act("east"))
    alone.begin(kind, 5)
    task, was = alone.task, layout(alone)
    again = home.begin(kind, 5)
    assert home.task == task and layout(home) == was
    assert first.place == again.place and all(np.array_equal(first.seen[i], again.seen[i]) for i in first.seen)
    assert not {t.kind for t in alone.things.values()} & {*HOME_TOOLS, NOTEBOOK}


def test_looking_or_not_does_not_change_what_happens():
    a, b = LivingHome(4), LivingHome(4)
    rng = np.random.default_rng(0)
    for _ in range(60):
        act = Act(str(rng.choice(ACTIONS)), int(rng.integers(30)), int(rng.integers(30)))
        s, t = a.act(act), b.act(act)
        [s.seen[i] for i in s.seen]
        assert (s.place, s.held, s.dial) == (t.place, t.held, t.dial)


def test_things_change_as_events_say():
    home = Sure(1)
    ice = hold(home, "ice") if any(t.kind == "ice" for t in home.things.values()) else hold(home, "coin")
    before = home.state_of(ice)
    stove = find(home, STOVE)
    if home.things[stove].place != home.place:
        assert home.act(Act("use", ice, stove)).dial is None and home.state_of(ice) is before
    go(home, STOVE)
    home.act(Act("use", ice, stove))
    hot = happen(before, "heat")
    assert all(np.array_equal(home.state_of(ice)[s], hot[s]) for s in hot)
    home.act(Act("put"))
    assert all(np.array_equal(home.state_of(ice)[s], hot[s]) for s in hot)
    home.act(Act("grab", ice))
    home.act(Act("drop"))
    assert np.array_equal(home.state_of(ice)["sound"], happen(hot, "drop")["sound"])


def test_the_senses_deceive_in_the_same_way_every_time_but_the_scales_do_not():
    home = Sure(2)
    coin = hold(home, "coin")
    felt = [home.look().felt["touch"][4] for _ in range(200)]
    true, off = home.state_of(coin)["touch"][4], home.things[coin].seems_off["touch", 4]
    assert np.mean(felt) == pytest.approx(true + off, abs=0.01)
    home.things[find(home, "scales")].place = home.place
    dial, scales = home.dials["scales"], find(home, "scales")
    shown = np.mean([home.act(Act("use", coin, scales)).dial for _ in range(20)])
    assert shown == pytest.approx(dial.lowest + (dial.highest - dial.lowest) * true ** dial.bend, abs=0.01)


def test_a_dropped_thermometer_is_broken_until_tomorrow():
    home = Sure(2)
    t = hold(home, "thermometer")
    coin = find(home, "coin")
    home.things[coin].place = home.place

    def spread():
        return np.ptp([home.act(Act("use", coin, t)).dial for _ in range(20)])

    assert spread() < 0.1
    home.act(Act("put"))
    home.act(Act("grab", t))
    assert spread() < 0.1
    home.act(Act("drop"))
    home.act(Act("grab", t))
    assert spread() > 0.3
    home.new_day()
    assert not home.spoilt


def test_locked_cupboards_need_a_coin():
    home = Sure(5)
    home.place = next(iter(home.locked))
    assert set(home.look().lids.values()) == {"locked"}
    home.act(Act("open"))
    assert set(home.look().lids.values()) == {"locked"}
    hold(home, "coin")
    home.shut = set(home.cupboards)
    home.place = next(iter(home.locked))
    assert set(home.act(Act("open")).lids.values()) == {"open"}


def test_the_person_names_things_and_knows_the_way():
    home = Sure(6)
    name = home._new_names[0]
    thing = hold(home, name)
    assert home.things[find(home, PERSON)].place == home.place or not home.ask("what is this ?").heard
    go(home, PERSON)
    assert home.ask("what is this ?").heard == ("it", "is", "a", name, ".")
    assert home.ask(["is", "it", "wet", "?"]).heard in (("yes", "."), ("no", "."))
    assert home.ask("where is it going ?").heard == ("i", "do", "not", "understand", ".")
    heard = home.ask("where is the stove ?").heard
    for word in heard:
        if word in ("north", "south", "east", "west"):
            home.act(Act(word))
    assert home.place == home.things[find(home, STOVE)].place
    go(home, PERSON)
    assert home.act(Act("give", thing)).heard == ("thank", "you", ".")
    assert not home.with_help(person=False).ask("what do you want ?").heard


def test_a_person_is_wrong_as_often_as_set_and_sticks_to_it():
    home = Sure(7, wrong=0.25)
    false = []
    for _ in range(300):
        home.new_day()
        thing = find(home, "coin")
        go(home, PERSON)
        home.things[thing].place = home.place
        heard = [home.ask("what is this ?", about=thing).heard for _ in range(3)]
        assert len(set(heard)) == 1
        false.append("coin" not in heard[0])
    assert 0.17 < np.mean(false) < 0.33


def test_only_the_notebook_has_the_name():
    home = Sure(8)
    home.begin("look_up", 0)
    go(home, PERSON)
    assert home.ask(f"where is the {home.task.named} ?").heard == ("i", "do", "not", "know", ".")
    go(home, NOTEBOOK)
    assert home.act(Act("read", using=find(home, NOTEBOOK))).notes.page(home.task.named) is not None
    name = home.task.named
    home.begin("ask", 0)
    assert home.pages.page(name) is None and home.pages.page(home.task.named) is None


def test_only_the_first_gift_counts_and_time_runs_out():
    home = Sure(9)
    home.begin("measure", 0)
    wrong = hold(home, "coin" if home.task.compare[1] != "coin" else "scales")
    go(home, PERSON)
    home.act(Act("give", wrong))
    assert home.done is False
    home.begin("fetch", 0)
    while home.done is None:
        home.act(Act("open"))
    assert home.done is False and home.steps == home.task.budget
    home.begin("fetch", 0)
    assert KnowsAll(home).run() and home.done


def test_moving_the_furniture_keeps_the_rooms():
    home = LivingHome(10)
    other = home.rearranged(1)
    assert other.doors == home.doors
    assert all(a != b for a, b in zip(home.furniture, other.furniture))
    assert sum(k == CUPBOARD for k, _ in other.furniture) == 4
