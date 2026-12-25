"""Hearing, tested on made-up sounds: the real recordings are too large to come with the code."""

import numpy as np
import pytest
from scipy.io import wavfile

from neurogenesis.conversation.conversation import Reply
from neurogenesis.conversation import goals as wishes, lessons as conversation_lessons
from neurogenesis.hearing import held_out_spoken
from neurogenesis.hearing.cochlea import BANDS, MOMENTS, RATE, cochlea
from neurogenesis.hearing.corpus import NEW_WORDS, SpokenWords, vocabulary
from neurogenesis.hearing.ear import STRANGE, UNHEARD, Ear
from neurogenesis.hearing.everyday import read_everyday, retell
from neurogenesis.hearing.lessons import lessons_of_every_skill
from neurogenesis.hearing.talk import Mouth, SpokenTalk, middle, question
from neurogenesis.mind import lessons as skill_lessons
from neurogenesis.world.sensory_world import ATTRIBUTE_WORDS, CORE_CONCEPTS

WORDS = ("apple", "bell", "coin", "hot", "cold", "bite", "ring")
_TUNES = {w: np.random.default_rng(i).uniform(300, 3500, 4) for i, w in enumerate((*WORDS, "wug"))}


def say(word: str, rng: np.random.Generator) -> np.ndarray:
    """A 'word': four tones in a row, in a voice that is higher or lower, faster or slower, and noisy."""
    pitch, pace = rng.uniform(0.92, 1.08), rng.uniform(0.9, 1.1)
    t = np.arange(int(0.18 * pace * RATE)) / RATE
    tones = np.concatenate([np.sin(2 * np.pi * f * pitch * t) * np.hanning(len(t)) for f in _TUNES[word]])
    wave = np.zeros(RATE)
    start = int((RATE - len(tones)) / 2 + rng.integers(-1000, 1000))
    wave[start:start + len(tones)] = rng.uniform(0.1, 0.8) * tones
    return wave + 0.01 * rng.normal(size=RATE)


def recordings(words, n: int, seed: int):
    rng = np.random.default_rng(seed)
    said = np.repeat(words, n)
    return np.stack([cochlea(say(w, rng)) for w in said]), said


@pytest.fixture(scope="module")
def ear() -> Ear:
    ear = Ear(WORDS, seed=1, n_cells=60)
    ear.learn(*recordings(WORDS, 12, 0), rounds=3)
    return ear


def test_cochlea_hears_pitch_and_handles_short_and_resampled_sounds():
    t = np.arange(RATE) / RATE
    low, high = (cochlea(np.sin(2 * np.pi * f * t))[20:80].mean(axis=0).argmax() for f in (300, 3000))
    assert low < high
    assert cochlea(np.zeros(100)).shape == (MOMENTS, BANDS)
    slow = cochlea(np.sin(2 * np.pi * 3000 * np.arange(16_000) / 16_000), 16_000)
    assert abs(slow[20:80].mean(axis=0).argmax() - high) <= 1


def test_hears_words_in_new_voices_and_spikes_agree_with_the_sums(ear):
    sounds, said = recordings(WORDS, 5, 99)
    spikes = ear.fire(sounds)
    evidence = ear.evidence(spikes)
    heard = [ear.hear(spikes[i]) for i in range(len(said))]
    assert [h.word for h in heard] == [ear.words[i] for i in evidence.argmax(axis=1)]
    assert np.mean([h.word == w for h, w in zip(heard, said)]) >= 0.8
    assert all(h.simultaneous_count == 0 and h.likely[0] == h.word for h in heard)
    assert ear._network().verify_dales_law()
    twice = spikes[[0, 1]]     # the same word, said by two people
    assert said[0] == said[1] and ear.hear(twice).word == ear.words[int(evidence[:2].sum(axis=0).argmax())]


def test_running_speech_of_any_length(ear):
    rng = np.random.default_rng(3)
    when, cells, drive = ear.hear_running(np.concatenate([say(w, rng) for w in ("bell", "coin", "hot")]), RATE)
    assert len(when) == len(cells) == len(drive) == 291 and when[0] == 50.0


def test_both_engines_hear_the_same(ear, tmp_path):
    ear.save(tmp_path / "ear.npz")
    python, cpp = (Ear.load(tmp_path / "ear.npz", use_cpp=c) for c in (False, True))
    spikes = ear.fire(recordings(WORDS[:3], 1, 5)[0])
    for i in range(3):
        assert python.hear(spikes[i]).likely == cpp.hear(spikes[i]).likely


def test_sentences_help_where_the_sound_does_not(ear):
    sounds, said = recordings(WORDS, 6, 7)
    evidence = ear.evidence(ear.fire(sounds))
    sentences = [["bite", "the", "apple", "."], ["ring", "the", "bell", "."]] * 60
    learner = Ear.__new__(Ear)
    learner.__dict__.update(ear.__dict__, contexts={}, expect=np.zeros((0, len(WORDS)), np.float32), rng=np.random.default_rng(0))
    # Everything sounds the same here, so only the neighbours can tell
    learner.learn_sentences(sentences, {w: np.flatnonzero(said == w) for w in ("apple", "bell")}, np.zeros_like(evidence))
    silence = learner.fire(np.zeros((1, MOMENTS, BANDS), np.float32))[0]
    assert learner.hear(silence, learner.around(["bite", "the", None, "."], 2)).word == "apple"
    assert learner.hear(silence, learner.around(["ring", "the", None, "."], 2)).word == "bell"
    # What is typed is taken as it is
    assert learner.hear_sentence(["bite", "the", "coin"]) == ["bite", "the", "coin"]
    assert len(learner.hear_sentence(["bite", "the", silence, "."])) == 4


def test_asks_again_for_the_words_it_is_unsure_of(ear):
    sounds, said = recordings(WORDS, 2, 21)
    spikes = ear.fire(sounds)
    leads = [ear.hear(spikes[i]).lead for i in range(len(said))]
    for i, lead in enumerate(leads):      # how long the second word takes to fire tells how far ahead the first is
        exact = ear._sum(spikes[i], ()).lead
        assert abs(lead - exact) < 0.5 or lead > ear.UNSURE and exact > ear.UNSURE
    unclear = spikes[[0, 2]]      # two words at once
    lead = ear.hear(unclear).lead
    assert abs(lead - ear._sum(unclear, ()).lead) < 0.5
    asked = []

    def again(i, words):
        asked.append((i, words[0]))
        return spikes[0]

    learner = Ear.__new__(Ear)
    learner.__dict__.update(ear.__dict__, UNSURE=lead + 1.0, PATIENCE=1)
    learner.hear_sentence(["the", unclear, "."], again=again)
    assert asked == [(1, "the")]
    # Not where the answer would change nothing, and not when it is sure
    learner.hear_sentence(["the", unclear, "."], again=again, gist=len)
    learner.UNSURE = 0.0
    learner.hear_sentence(["the", unclear, "."], again=again)
    assert len(asked) == 1
    # Up to PATIENCE times, unless told never mind or given the word in writing
    learner.UNSURE, learner.PATIENCE = float("inf"), 3
    learner.hear_sentence(["the", unclear, "."], again=again, spiking=False)
    assert len(asked) == 4
    replies = iter([None])
    learner.hear_sentence(["the", unclear, "."], again=lambda i, words: next(replies))
    assert learner.hear_sentence(["the", unclear, "."], again=lambda i, words: "ring") == ["the", "ring", "."]


class Parrot:
    scene, last = ["bell"], None

    @staticmethod
    def name(thing):
        return thing

    """Stands in for a conversation: says what it heard, and only things matter to it."""

    def gist(self, words):
        return [w for w in words if w in ("apple", "bell", "coin")]

    def say(self, text):
        return Reply(text, "parrot")


def test_talks_out_loud_and_asks_what(ear, tmp_path):
    rng = np.random.default_rng(8)
    wavfile.write(tmp_path / "bell.wav", RATE, (say("bell", rng) * 32767).astype(np.int16))
    long = np.concatenate([np.zeros(RATE), say("coin", rng), np.zeros(RATE // 3)])
    mouth = Mouth(ear, record=lambda: (long, RATE))
    said, typed = mouth.say(f"There is a {tmp_path / 'bell.wav'} and a _ .")
    assert [w if isinstance(w, str) else None for w in said] == ["there", "is", "a", None, "and", "a", None, "."]
    talk = SpokenTalk(ear, Parrot())
    assert talk.say(said, lambda i, question: None).text == "there is a bell and a coin ."
    questions = []
    eager = Ear.__new__(Ear)
    eager.__dict__.update(ear.__dict__, UNSURE=float("inf"), PATIENCE=1)
    SpokenTalk(eager, Parrot()).say(said, lambda i, question: questions.append((i, question)), spiking=False)
    assert sorted(questions) == [(3, "there is a what ?"), (6, "a bell and a what ?")]
    assert question(["bell", "."], 0) == "what was the first word ?" and question(["hi", ".", "the", "x"], 3) == "the what ?"


def test_puts_the_word_in_the_middle():
    wave = np.zeros(3 * RATE)
    wave[2 * RATE:2 * RATE + 4800] = 0.5
    cut = middle(wave, RATE)
    assert len(cut) == RATE and abs(np.flatnonzero(cut).mean() - RATE / 2) < RATE / 50
    assert len(middle(wave[-RATE // 2:], RATE)) == RATE


def test_reads_and_retells_everyday_sentences(tmp_path):
    folder = tmp_path / "original_transcripts"
    folder.mkdir()
    (folder / "Made.csv").write_text(
        '"gloss","type","speaker_role","part_of_speech"\n'
        '"the truck\'s hot","declarative","Mother","det:art n adj"\n'
        '"don\'t you see the big truck","question","Mother","mod pro:per v det:art adj n"\n'
        '"see the truck","declarative","Target_Child","v det:art n"\n'
    )
    said, gaps = read_everyday(tmp_path, {"the", "you", "see", "not", "hot"})
    assert said == [("do", "not", "you", "see", "the", None, None, "?")][:len(said)]
    assert ("do", "not", "you", "see", "the", "{q}", "{n}", "?") in gaps
    told = retell(gaps, np.random.default_rng(0))[-1]
    assert None not in told and told[5] in ATTRIBUTE_WORDS and told[6] in CORE_CONCEPTS


def test_learns_a_new_word_without_touching_the_old_ones(ear, tmp_path):
    ear.save(tmp_path / "ear.npz")
    learner = Ear.load(tmp_path / "ear.npz")
    learner.add_word("wug", recordings(["wug"], 5, 3)[0])
    np.testing.assert_array_equal(learner.sound[:, :-1], Ear.load(tmp_path / "ear.npz").sound)
    spikes = learner.fire(recordings(["wug"], 6, 4)[0])
    assert np.mean([learner.hear(spikes[i]).word == "wug" for i in range(6)]) >= 0.5


def test_words_and_people_are_kept_apart(tmp_path):
    known = set(vocabulary())
    assert {"apple", "hot", "bite"} <= known and not known & set(NEW_WORDS)
    with pytest.raises(FileNotFoundError):
        SpokenWords(tmp_path)
    people = [f"{i * 37:012x}" for i in range(400)]
    np.save(tmp_path / "loudness.npy", np.zeros((400, MOMENTS, BANDS), np.float16))
    import json
    (tmp_path / "clips.json").write_text(json.dumps([["apple", p, "NAN"] for p in people]))
    speech = SpokenWords(tmp_path)
    rng = np.random.default_rng(0)
    groups = {g: set(speech.person[speech.of(["apple"], g, 1000, rng)]) for g, _ in SpokenWords.GROUPS}
    assert sum(map(len, groups.values())) == 400 and len(set.union(*groups.values())) == 400
    assert all(groups.values())


def test_things_in_view_are_easier_to_hear(ear):
    sounds, said = recordings(WORDS, 6, 7)
    learner = Ear.__new__(Ear)
    learner.__dict__.update(ear.__dict__, contexts={}, expect=np.zeros((0, len(WORDS)), np.float32), rng=np.random.default_rng(0))
    sentences = [["see", "the", w, "."] for w in ("apple", "bell")] * 60
    learner.learn_sentences(sentences, {w: np.flatnonzero(said == w) for w in ("apple", "bell")}, np.zeros((len(said), len(WORDS)), np.float32),
                            there=[[w] for _, _, w, _ in sentences])
    silence = learner.fire(np.zeros((1, MOMENTS, BANDS), np.float32))[0]
    for thing in ("apple", "bell"):
        for spiking in (True, False):
            assert learner.hear_sentence(["see", "the", silence, "."], spiking=spiking, there=[thing])[2] == thing


def test_words_it_was_never_taught_are_only_mumbling():
    ear = Ear((*WORDS[:4], STRANGE), seed=1, n_cells=60)
    sounds, said = recordings(WORDS, 12, 0)
    ear.learn(sounds, [w if w in WORDS[:4] else STRANGE for w in said], rounds=3)
    sounds, said = recordings(WORDS, 5, 98)
    heard = ear.hear_sentence([row for row in ear.fire(sounds)], spiking=False)
    right = [h == (w if w in WORDS[:4] else UNHEARD) for h, w in zip(heard, said)]
    assert STRANGE not in heard and np.mean(right) > 0.7


def test_lessons_of_every_skill_come_with_things_in_view():
    heard = lessons_of_every_skill(1, 40)
    assert len(heard) == 40 * 23 and all(1 <= len(there) <= 4 for _, there in heard)
    words = {w for said, _ in heard for w in said}
    assert {"why", "heavier", "bring", "soak", "make"} <= words
    assert sum(w in there for said, there in heard for w in said if w in CORE_CONCEPTS) > 200


def test_what_the_tests_say_is_in_no_lesson():
    lessons = {" ".join(t.split()) for sets in (conversation_lessons.LESSONS, skill_lessons.LESSONS, wishes.LESSONS) for g in sets.values() for t in g}
    assert not lessons & {t for sets in held_out_spoken.FINAL.values() for g in sets.values() for t in g}
