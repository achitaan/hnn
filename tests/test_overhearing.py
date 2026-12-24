"""Learning words from talk that nobody explains."""

import numpy as np
import pytest

from neurogenesis.brain.connectome import NeuroGenesisBrain
from neurogenesis.brain.overhearing import NameFinder, Overhearer, receptor_spikes
from neurogenesis.world.overheard_talk import FINAL_FAMILIES, make_scene, moments, read_talk
from neurogenesis.world.sensory_world import CONCEPT_SPECS, EmbodiedWorld

THINGS = ("apple", "fire", "bell", "snow", "rock", "sponge")


@pytest.fixture(scope="module")
def looks():
    brain, world = NeuroGenesisBrain(seed=3), EmbodiedWorld(seed=5)
    return {c: [receptor_spikes(brain, vars(world.sample(c))) for _ in range(12)] for c in THINGS}


def _listen(looks, n=400, use_cpp=True):
    """Talk in which one of two or three things around is named, but nothing says which."""
    rng = np.random.default_rng(0)
    ear = Overhearer({s: len(v) for s, v in looks["apple"][0].items()}, n_words=4, use_cpp=use_cpp)
    for _ in range(n):
        around = [THINGS[i] for i in rng.permutation(len(THINGS))[: rng.integers(2, 4)]]
        ear.overhear(("look", "at", "the", around[0] + "ie", "there"), [looks[c][int(rng.integers(6))] for c in around])
    return ear


def test_learns_names_from_ambiguous_scenes(looks):
    ear = _listen(looks)
    assert len(ear.words) == 10 and len(ear.around) >= 10      # it grew more word cells
    for c in THINGS:
        new = looks[c][8]
        assert ear.names(new) == [c + "ie"]
        others = [looks[o][9] for o in THINGS if o != c]
        assert ear.which(("where", "is", "the", c + "ie"), [*others[:2], new, *others[2:]]) == 2
    assert ear.which(("never", "heard"), [looks["apple"][8]]) is None
    assert ear.net.verify_dales_law()


def test_little_words_mean_little(looks):
    ear = _listen(looks)
    strength = np.abs(ear.meanings()).sum(axis=1)
    assert strength[ear.words["the"]] < 0.2 * min(strength[ear.words[c + "ie"]] for c in THINGS)


def test_rare_words_wait(looks):
    ear = Overhearer.for_brain(NeuroGenesisBrain(seed=3))
    for _ in range(ear.familiar - 1):
        ear.overhear(("zib",), [looks["fire"][0]])
    assert "zib" not in ear.words
    ear.overhear(("zib",), [looks["fire"][0]])
    assert "zib" in ear.words


def test_saved_and_loaded_and_both_engines_agree(looks, tmp_path):
    ear = _listen(looks, n=80)
    ear.save(tmp_path / "ear.npz")
    for use_cpp in (True, False):
        loaded = Overhearer.load(tmp_path / "ear.npz", use_cpp=use_cpp)
        for c in THINGS[:2]:
            assert loaded.names(looks[c][8], 3) == ear.names(looks[c][8], 3)
    loaded.overhear(("look", "here"), [looks["bell"][0]])


def test_tells_names_from_words_said_along():
    finder = NameFinder(["coin", "ice", "bell"])
    for _ in range(2):
        for _ in range(20):
            finder.overhear([["a", "penny"]], ["coin", None])
            finder.overhear([["some", "ice", "cream"]], ["ice"])
            finder.overhear([["look", "a", "bell"]], ["bell"])
            finder.overhear([["the", "soup"]], [None])       # a thing it does not know
        first, found = finder.found == {}, finder.sleep()
        assert first                                        # one day is not enough
    assert found is finder.found
    assert finder.found == {"penny": "coin"}


ROWS = """transcript_id,speaker_role,gloss,part_of_speech
1,Mother,hello there,co adv
1,Mother,look a rock,v det n
1,Target_Child,rock,n
1,Father,come here honey,v adv n
1,Mother,rock the baby,v det n
1,Mother,is it hot,cop pro adj
1,Mother,it's hard to do,pro adj inf v
1,Mother,xxx,
"""


def test_transcripts(tmp_path):
    folder = tmp_path / "aochildes" / "original_transcripts"
    folder.mkdir(parents=True)
    (folder / "Home.csv").write_text(ROWS)
    (folder / f"{FINAL_FAMILIES[0]}.csv").write_text(ROWS)
    talk = read_talk(tmp_path)
    assert len(talk) == 1                                     # the reserved family stays out
    said = [u for u in talk[0]]
    assert ("rock",) not in [u.words for u in said]           # what children say is left out
    assert [tuple(m) for u in said for m in u.mentions] == [("thing", "rock"), ("quality", "hot")]
    with pytest.raises(FileNotFoundError):
        read_talk(tmp_path / "nowhere")


def test_scenes_hold_what_is_talked_about(tmp_path):
    folder = tmp_path / "original_transcripts"
    folder.mkdir()
    (folder / "Home.csv").write_text(ROWS)
    talk = read_talk(tmp_path)[0]
    rng = np.random.default_rng(0)
    scenes = [make_scene(talk, list(CONCEPT_SPECS), rng, present=1.0) for _ in range(50)]
    assert all("rock" in s and len(set(s)) == len(s) for s in scenes)
    without = [c for c in CONCEPT_SPECS if c != "rock"]
    assert not any("rock" in make_scene(talk, without, rng) for _ in range(50))
    assert [len(m) for m in moments([*talk, *talk])] and all(m for m in moments(talk))
