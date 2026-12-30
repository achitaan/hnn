"""Check dated answers against a forward simulation of changes to two objects."""

from random import Random
from types import SimpleNamespace

from neurogenesis.mind.recalling import NOBODY_KNOWS, THEN, Recall
from neurogenesis.shared.experience import Diary, Hearsay


def make_history(seed):
    """Record the bell's temperature and source day at the end of each day."""
    rng = Random(seed)
    diary = Diary(day=24)
    diary.told.append(Hearsay(0, 0, "is", ("hot",), "bell", ("hot",)))
    state = ("hot", 0)
    expected = [state]
    for day in range(1, diary.day):
        for i in range(rng.randrange(4)):
            quality = rng.choice(("hot", "cold"))
            opposite = "cold" if quality == "hot" else "hot"
            target = rng.choice(("bell", "bell", "bell", "honey"))
            mode = rng.choice(("is", "did", "denied", "other", "gone"))
            args = day, day * 10 + i
            if mode == "denied":
                fact = Hearsay(*args, "is", ("not", opposite), target, lacks=(opposite,))
            elif mode == "did":
                deed = "heat" if quality == "hot" else "cool"
                fact = Hearsay(*args, "did", (deed,), target, (deed,), became=(quality,))
            elif mode == "gone":
                fact = Hearsay(*args, "gone", ("gone",), target)
            else:
                said = ("wet",) if mode == "other" else (quality,)
                fact = Hearsay(*args, "is", said, target, said)
            diary.told.append(fact)
            if target == "bell" and mode != "other":
                state = None if mode == "gone" else (quality, day)
        expected.append(state)
    return diary, expected


def test_dated_polarity_and_citation_after_reload(tmp_path):
    # Isolate retrieval from question understanding. Keep just the day of the cited fact.
    reader = SimpleNamespace(_opposite=Recall._opposite, _nouns={"bell", "honey"},
                             _again=lambda entries: str(entries[-1].day))
    for seed in range(64):
        diary, expected = make_history(seed)
        path = tmp_path / "diary.npz"
        diary.save(path)
        reader.diary = Diary.load(path)
        assert reader.diary.told == diary.told
        for day, state in enumerate(expected):
            for quality in ("hot", "cold"):
                for negative in (False, True):
                    reply = Recall._about_quality(reader, THEN, "bell", quality, diary.day - day, negative)
                    if state is None:
                        assert reply == NOBODY_KNOWS
                    else:
                        yes = (state[0] == quality) != negative
                        assert reply == f"{'yes' if yes else 'no'} , {state[1]}"
