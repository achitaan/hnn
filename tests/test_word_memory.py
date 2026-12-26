"""Words that were found help to find more, in clear sounds and in made-up recordings of tones."""

import random

import numpy as np
import pytest

from neurogenesis.listening.running_ear import SILENCE, RunningEar, shapes, used_to
from neurogenesis.listening.word_memory import LONGEST, WordHearer, WordMemory

WORDS = [tuple(w.split()) for w in ("B EY B IY", "D AO G", "L UH K", "K IH T IY", "DH AH", "S IY", "M IH L K", "G OW")]


def _talk(seed, n):
    rng = random.Random(seed)
    rows = [[rng.choice(WORDS) for _ in range(rng.randint(1, 4))] for _ in range(n)]
    return [[x for w in r for x in w] for r in rows], [[i == len(w) - 1 for w in r for i in range(len(w))][:-1] for r in rows]


def test_words_compete_until_the_right_ones_win():
    talk, true = _talk(1, 600)
    rng = random.Random(0)
    poor = [[b != (rng.random() < 0.15) for b in row] for row in true]     # breaks to start from, one in seven wrong
    memory = WordMemory()
    memory.listen(talk, poor)
    test, ends = _talk(2, 100)
    right = [a == b for x, y in zip(memory.breaks(test), ends) for a, b in zip(x, y)]
    assert np.mean(right) > 0.97
    assert {w for w, _ in memory.words.most_common(len(WORDS))} == set(WORDS)


def test_counts_stay_true_while_words_are_taken_back():
    talk, true = _talk(3, 200)
    memory = WordMemory()
    rows = memory.listen(talk, true)
    known = [w for r in rows for w in r]
    assert memory.total == len(known) == sum(memory.words.values())
    assert memory.kinds == len(set(known)) == sum(n > 0 for n in memory.words.values())
    assert all(n >= 0 for n in memory.after.values())
    assert all([x for w in r for x in w] == u for r, u in zip(rows, talk))   # no sound is lost


def test_every_word_holds_a_vowel():
    memory = WordMemory()
    memory.listen([["S", "T", "AA", "P"]] * 5, [[True, True, True]] * 5)
    assert memory.cut(["S", "T", "AA", "P", "T"])[-1] != ("T",)
    assert memory.cut(["SH"]) == [("SH",)]      # unless it is all that was said


def test_unsegmentable_or_empty_utterances_do_not_break_the_batch():
    consonants = ["K"] * (LONGEST + 1)
    talk = [[], ["SH"], consonants, ["AH", *consonants], [*consonants, "AH"], ["S", "IY"]]
    memory = WordMemory()
    expected = [memory.cut(u) for u in talk]
    assert memory.cut_all(talk) == expected
    assert memory.listen(talk) == expected
    assert memory.words[()] == 0
    assert memory.total == len(talk) - 1
    assert memory.breaks(talk) == [[False] * (len(u) - 1) for u in talk]


def test_misaligned_initial_boundaries_do_not_train_the_memory():
    memory = WordMemory()
    with pytest.raises(ValueError):
        memory.listen([["SH"]], [])
    with pytest.raises(ValueError):
        memory.listen([["S", "IY"]], [[]])
    assert not memory.sounds and not memory.words


def test_word_hearer_handles_small_vocabularies_and_recordings():
    ear, memory = RunningEar(), WordMemory()
    ear.sounds = ["AH", SILENCE]
    ear.follows = np.log(np.full((6, 6), 1.0 / 6))
    with pytest.raises(ValueError, match="no sufficiently frequent word"):
        WordHearer(ear, memory)
    for i in range(5):
        memory._count([(str(i),), ("AH",)], 1)
    hearer = WordHearer(ear, memory)
    assert not len(hearer.pairs)
    assert np.isfinite(hearer._after(np.array([1]), np.array([0]))).all()
    assert hearer.hear(np.zeros((2, 1))) == []


def test_prefix_scores_keep_unknown_sounds_and_silence_separate():
    ear, memory = RunningEar(), WordMemory(spikes=False)
    ear.sounds = ["AH", "S", SILENCE]
    ear.follows = np.log(np.full((9, 9), 0.5))
    for _ in range(5):
        memory._count([("AH",), ("AH", "S")], 1)
    decoder = WordHearer(ear, memory)
    short, long = decoder.words.index(("AH",)), decoder.words.index(("AH", "S"))

    def endings(parts):
        # Give exactly one third of one sound a good score in each frame.
        fits = np.full((len(parts), 9), -1000.)
        fits[np.arange(len(parts)), parts] = 0.
        names, starts, scores = decoder._may_end(fits)
        return [{(i, j): x for i, j, x in zip(row, start, values) if x > -1000}
                for row, start, values in zip(names, starts, scores)]

    go = decoder.go
    words = endings(range(9))
    assert words[3][short, 0] == pytest.approx(sum(go[:3]))
    assert words[6][long, 0] == pytest.approx(sum(go[:6]))
    assert words[6][-1, 3] == pytest.approx(sum(go[3:6]) - decoder.UNKNOWN[0])
    assert words[9][-2, 6] == pytest.approx(sum(go[6:]) - decoder.PAUSE)

    # Skipping the last third of AH still joins it to S. Two unmatched
    # S sounds form one unknown run which stops at the pause.
    clipped = endings([0, 1, 3, 4, 5])
    assert clipped[5][long, 0] == pytest.approx(go[0] + decoder.SKIP + sum(go[3:6]))
    unknown = endings([3, 4, 5, 3, 4, 5, 6, 7, 8])
    assert unknown[6][-1, 0] == pytest.approx(2 * sum(go[3:6]) - sum(decoder.UNKNOWN))
    assert unknown[9][-2, 6] == pytest.approx(sum(go[6:]) - decoder.PAUSE)


TONES = {"AH": 300.0, "S": 1200.0, "IY": 3500.0}
SAID = [("AH", "S"), ("S", "IY"), ("IY", "S", "AH")]


def _recordings(seed, n):
    rng = np.random.default_rng(seed)
    waves, spoken, ends = [], [], []
    for _ in range(n):
        row = [SAID[rng.integers(3)] for _ in range(4)]
        while any(a[-1] == b[0] for a, b in zip(row, row[1:])):   # two like tones in a row would sound as one
            row = [SAID[rng.integers(3)] for _ in range(4)]
        sounds = [(SILENCE, False)] + [(x, i == len(w) - 1) for w in row for i, x in enumerate(w)] + [(SILENCE, False)]
        wave, tone, here = [], [], []
        for x, last in sounds:
            t = np.arange(int(16000 * (0.2 if x == SILENCE else rng.uniform(0.08, 0.14)))) / 16000
            wave.append((0.0 if x == SILENCE else 0.3) * np.sin(2 * np.pi * TONES.get(x, 0.0) * t))
            tone += [x] * len(t)
            if last:
                here.append(len(tone) / 16000)
        waves.append(shapes(np.concatenate(wave) + 0.001 * rng.standard_normal(len(tone))))
        spoken.append(np.array(tone)[((0.0125 + 0.01 * np.arange(len(waves[-1]))) * 16000).astype(int)])
        ends.append((row, here))
    return used_to(waves), spoken, ends


def test_known_words_are_heard_in_recordings():
    heard, spoken, _ = _recordings(1, 30)
    ear = RunningEar(seed=1, moments=20, directions=8)
    ear.learn(heard, spoken)
    rng = random.Random(1)
    rows = [[rng.choice(SAID) for _ in range(3)] for _ in range(200)]
    memory = WordMemory()
    memory.listen([[x for w in r for x in w] for r in rows], [[i == len(w) - 1 for w in r for i in range(len(w))][:-1] for r in rows])
    hearer = WordHearer(ear, memory)
    heard, _, said = _recordings(2, 10)
    right = every = 0
    for x, (row, ends) in zip(heard, said):
        found = hearer.hear(x)
        assert all(a.end == b.start for a, b in zip(found, found[1:]))
        right += sum(any(p.word == w and abs(p.end - t) < 0.04 for p in found) for w, t in zip(row, ends))
        every += len(row)
    assert right / every > 0.9
