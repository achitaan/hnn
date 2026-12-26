import numpy as np
import pytest

from neurogenesis.brain.acting import ConsequenceNet
from neurogenesis.brain.consequences import Consequences
from neurogenesis.brain.outcomes import LearnedOutcomes
from neurogenesis.brain.tinkering import Tinkerer
from neurogenesis.shared.experience import Diary, Episode, Moment, join, split
from neurogenesis.world.living_home import DOES, LivingHome

STOVE, FREEZER = 4, 7


def facts(place):
    return frozenset({("place", place), ("thing", "held"), ("hand", "full")})


def a_life(n=240, seed=0):
    """Something is used in every room; in two of them it becomes hot or cold. Only touch is felt."""
    rng, diary = np.random.default_rng(seed), Diary()
    for _ in range(n):
        place, felt = int(rng.integers(10)), rng.uniform(0.1, 0.9, 8)
        after = felt.copy()
        after[0] = {STOVE: 0.92, FREEZER: 0.06}.get(place, felt[0])
        diary.add(Episode(Moment(join({"touch": felt}), facts(place)), "use", Moment(join({"touch": after}), facts(place)), "home"))
    return diary


def learned(diary, seed=0, backend="cpp"):
    known = Consequences(seed, backend)
    for episode in diary:
        known.live(episode)
    known.go_over(diary.episodes, np.random.default_rng(seed))
    return known


@pytest.fixture(scope="module")
def known():
    return learned(a_life())


def places(known):
    return {dict(d.needs).get("place") for d in known.doings.values()}


def test_finds_out_where_an_act_does_something(known):
    assert places(known) == {STOVE, FREEZER}
    thing = {"touch": np.full(8, 0.4), "taste": np.full(10, 0.3), "sound": np.full(6, 0.3)}
    way = known.ways_to(thing, lambda s: s["touch"][0] - 0.6, anywhere=True)
    assert len(way) == 1 and dict(known.step(way[0]).needs)["place"] == STOVE
    assert known.ways_to(thing, lambda s: s["touch"][0] - 0.6) is None        # not here
    assert known.net.verify_dales_law()
    np.testing.assert_allclose(known.foresee(thing, way[0])["taste"], 0.3)    # never tasted, so nothing is claimed


def test_a_quiet_day_does_not_make_two_places_one():
    """Only cold things are heated and only hot ones cooled, so that day alone the feeling before would tell enough."""
    diary = a_life()
    known = learned(diary)
    for day in range(3):
        rng, today = np.random.default_rng(day), []
        for place, felt, then in ((STOVE, 0.2, 0.92), (STOVE, 0.25, 0.92), (FREEZER, 0.8, 0.06)):
            before = rng.uniform(0.1, 0.9, 8)
            before[0] = felt
            after = before.copy()
            after[0] = then
            today.append(Episode(Moment(join({"touch": before}), facts(place)), "use", Moment(join({"touch": after}), facts(place)), "home"))
            known.live(today[-1])
        diary = Diary([*diary, *today])
        known.go_over(today, rng, remembered=diary.episodes)
    assert places(known) == {STOVE, FREEZER}


def test_learns_nothing_true_from_a_shuffled_diary():
    diary = a_life().shuffled(np.random.default_rng(1))
    assert places(learned(diary)) != {STOVE, FREEZER}


def test_both_engines_learn_the_same_from_a_diary():
    diary = a_life(40)
    a, b = (learned(diary, backend=e) for e in ("cpp", "python"))
    np.testing.assert_allclose(a.net.syn_weight, b.net.syn_weight, atol=1e-5)
    assert {n: d.needs for n, d in a.doings.items()} == {n: d.needs for n, d in b.doings.items()}


def test_what_came_from_a_diary_is_saved_and_can_be_forgotten(known, tmp_path):
    known.save(tmp_path / "c.npz")
    again = Consequences.load(tmp_path / "c.npz")
    assert again.doings == known.doings and again.events == known.events
    np.testing.assert_array_equal(again.net.syn_weight, known.net.syn_weight)
    again.forget_doings()
    assert not again.events and np.allclose(again._case_weights(), 0.3)


def test_there_is_always_room_for_more(known):
    grown = learned(a_life())
    state = {"touch": np.full(8, 0.4), "taste": np.full(10, 0.3), "sound": np.full(6, 0.3)}
    for i in range(10):
        grown.watch(state, f"event{i}", state)
    assert grown.room > grown.MAX_EVENTS
    for name in known.events:
        np.testing.assert_allclose(grown._case_weights()[grown._cases(name)], known._case_weights()[known._cases(name)])


def test_one_forecast_of_feelings_and_facts(known):
    net = ConsequenceNet(0)
    outcomes = LearnedOutcomes(known, net)
    for _ in range(4):
        for p in range(9):
            net.live(Episode(Moment(join({}), facts(p)), "east", Moment(join({}), facts(p + 1)), "home"))
    now = Moment(join({"touch": np.full(8, 0.4)}), facts(STOVE - 1))
    after, sure = outcomes.foresee(now, "east")
    assert ("place", STOVE) in after.facts and 0 < sure <= 1
    assert outcomes.foresee(now, "use")[1] == 0.0
    way = outcomes.way_to(now, lambda m: m.felt[0] - 0.6, 3)
    assert [step.action for step in way] == ["east", "use"]


def test_tinkering_finds_what_heats_without_being_told():
    home, diary = LivingHome(3), Diary()
    Tinkerer(home, diary, 3).play(1500)
    known = learned(diary, 3)
    found = {d.using: dict(d.needs)["place"] for d in known.doings.values() if d.using}
    furniture = {f"thing {i}": place for i, (kind, place) in enumerate(home.furniture) if kind in DOES}
    assert furniture.items() <= found.items()
    assert all(e.where == "home" and not {"stove", "heat"} & {e.action, e.using} for e in diary)


def test_a_stove_and_the_word_heat_teach_each_other():
    """What a doing is found to be like is gone over with it, and the word takes over what fits all of it better."""
    rng, known, diary = np.random.default_rng(3), Consequences(3), Diary()

    def heated(low, high):
        before = rng.uniform(0.1, 0.9, 24).astype(np.float32)
        before[1] = rng.uniform(low, high)
        after = before.copy()
        after[0], after[2] = 0.95, 0.95 if before[1] > 0.5 else 0.05        # what is hard gets rough, and soft things smooth
        return before, after

    for _ in range(50):
        before, after = heated(0.1, 0.9)
        known.watch(split(before), "heat", split(after))
        known.lived.append((split(before), "heat", split(after)))
    for _ in range(12):                                                     # here there are only hard things
        before, after = heated(0.7, 0.9)
        diary.add(Episode(Moment(before, facts(STOVE)), "use", Moment(after, facts(STOVE)), "home", "thing 0"))
        known.live(diary.episodes[-1])
    known.go_over(diary.episodes, rng)
    (name, doing), = known.doings.items()
    assert doing.like == "heat"
    soft = [heated(0.1, 0.3)[0] for _ in range(10)]
    assert np.mean([known.foresee(split(s), name)["touch"][2] < 0.3 for s in soft]) >= 0.8    # never seen here
    assert np.mean([known.foresee(split(s), "heat")["touch"][2] < 0.3 for s in soft]) >= 0.8
    assert known.net.verify_dales_law()


def test_wiped_control_forgets_the_elsewhere_trial_even_without_swapped(monkeypatch):
    from types import SimpleNamespace

    from neurogenesis.benchmarks import diary_benchmark as bench

    class Trial:
        def __init__(self, model, listener):
            self.model = model
            self.visited = None
            self.wiped = False

        def forget_shared(self):
            self.wiped = True

    def visit(mind, home, *args):
        mind.visited = home
        mind.model.consequences = SimpleNamespace(doings={}, net=SimpleNamespace(verify_dales_law=lambda: True))

    monkeypatch.setattr(bench, "CONDITIONS", ("elsewhere", "unrelated", "wiped"))
    monkeypatch.setattr(bench, "get_brain", lambda *args: SimpleNamespace())
    monkeypatch.setattr(bench, "learn_to_converse", lambda *args: SimpleNamespace(listener=None))
    monkeypatch.setattr(bench, "learn_what_is_called_for", lambda *args, **kwargs: None)
    monkeypatch.setattr(bench, "Mind", Trial)
    monkeypatch.setattr(bench, "live", visit)
    monkeypatch.setattr(bench, "ask_how", lambda mind, *args: {"home": mind.visited, "wiped": mind.wiped})
    scores = bench.run_seed(1, None, False, 1, False)
    assert scores["unrelated"]["home"] == bench.UselessHome
    assert scores["wiped"] == {"home": bench.HomeWorld, "wiped": True}
    assert not scores["elsewhere"]["wiped"]
