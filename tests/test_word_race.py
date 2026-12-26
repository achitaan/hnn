"""Spiking neurons that let words compete choose the most familiar row of words."""

import numpy as np

from neurogenesis.listening.word_memory import WordMemory
from neurogenesis.listening.word_race import Contest, WordRace
from test_word_memory import _talk


def test_the_race_chooses_what_computing_would():
    talk, true = _talk(1, 300)
    computed, spiking = WordMemory(spikes=False), WordMemory()
    computed.listen(talk, true)
    spiking.TOGETHER = 1        # learn after every utterance, as the computed one does
    spiking.listen(talk, true)
    assert computed.words == spiking.words and computed.after == spiking.after
    test, _ = _talk(2, 60)
    assert [computed.cut(u) for u in test] == spiking.cut_all(test)
    assert spiking.race.net.verify_dales_law()
    assert spiking.race.net.n_neurons > spiking.race.spikes / spiking.race.runs > 0


def _contest(n, seed):
    """All stretches of up to three sounds may be words; how unlikely each is after each is random."""
    rng = np.random.default_rng(seed)
    rows = [(h, i, j) for i in range(n) for h in ([-1] if i == 0 else range(max(0, i - 3), i)) for j in range(i + 1, min(n, i + 3) + 1)]
    rows += [(h, n, n + 1) for h in range(max(0, n - 3), n)]
    h, i, j = np.array(rows).T
    return Contest(n, h, i, j, rng.uniform(0.0, 6.0, len(rows)))


def _best(c):
    price = {(h, i, j): x for h, i, j, x in zip(c.before, c.middle, c.after, c.unlikely)}
    def rows(h, i):
        if i == c.size:
            yield price[h, i, i + 1], []
            return
        for j in range(i + 1, min(c.size, i + 3) + 1):
            for x, ends in rows(i, j):
                yield x + price[h, i, j], [j] + ends
    return min(rows(-1, 0))[1]


def test_the_first_spike_to_arrive_is_the_best_of_all_rows_in_both_engines():
    contests = [_contest(n, n) for n in (2, 5, 8, 10)]
    best = [_best(c) for c in contests]
    assert WordRace(3).run(contests) == best
    assert WordRace(3, backend="python").run(contests) == best


def test_sparse_connections_cover_every_adjacent_pair_in_order():
    places, longest = 9, 3
    race = WordRace(longest)
    race._build(places)
    words = [(i, i + length) for i in range(places) for length in range(1, longest + 1)]
    first = race.net.populations["WORD"].start_idx
    done = race.net.populations["DONE"].start_idx
    expected = [(start, first + j) for j, (start, _) in enumerate(words)]
    expected += [(first + i, first + j) for i, (_, end) in enumerate(words)
                 for j, (start, _) in enumerate(words) if start == end]
    expected += [(first + i, done + end) for i, (_, end) in enumerate(words) if end < places]
    assert list(zip(race.net.syn_pre, race.net.syn_post)) == expected
