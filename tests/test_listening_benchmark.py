"""Small inputs for the speech benchmarks, without downloading any corpora."""

from io import BytesIO
from multiprocessing.pool import ThreadPool

import pytest

from neurogenesis.listening import benchmark, recordings_benchmark, speech
from neurogenesis.listening.word_finder import WordFinder


def test_scores_do_not_silently_discard_unanswered_items():
    heard = [speech.Heard(("B", "IY"), (False,))]
    with pytest.raises(ValueError):
        benchmark.score(heard, [])
    with pytest.raises(ValueError):
        benchmark.score(heard, [[]])
    with pytest.raises(ValueError):
        benchmark.score([speech.Heard(("B", "IY"), ())], [[]])
    assert benchmark.score([speech.Heard((), ())], [[]])["words"] == 0.0
    with pytest.raises(ValueError):
        recordings_benchmark.score([], [[0.1]])


def test_competition_compares_the_same_phonemes(monkeypatch):
    # "y" and "j" denote the same sound after the conversion to the reader alphabet.
    learn = [speech.Heard(tuple("yi"), (False,))] * 8
    test = [speech.Heard(tuple("jiyi"), (False, True, False)), speech.Heard(tuple("ji"), (False,))]
    monkeypatch.setattr(benchmark, "speech_for", lambda *args: (learn, test, []))
    mapped = speech.named_like_readers(test)
    finder = WordFinder(seed=1, head_start=2.3)
    finder.listen([h.sounds for h in speech.named_like_readers(learn)])
    expected = benchmark.score(mapped, finder.breaks([h.sounds for h in mapped]))
    name = "then its words compete"
    _, _, _, scores = benchmark._one(("sounds to babies", "competition", 1, False, 2.3, benchmark.COMPETE, 0.0))
    assert scores.keys() == benchmark.COMPETE.keys()
    assert all(row["words_before_competition"] == expected["words"] for row in scores.values())
    result = scores[name]
    assert result["unseen_utterances"] == result["repeated_utterances"] == 1


def test_unseen_utterance_scores_ignore_repeated_training_sequences():
    test = [speech.Heard(("B", "IY"), (False,)), speech.Heard(("P", "IY"), (False,))]
    scores = benchmark._competition_scores([test[0].sounds], test, [[False], [True]], [[True], [False]])
    assert scores["words_unseen_before_competition"] == scores["words_repeated"] == 0.0
    assert scores["words_unseen"] == scores["words_repeated_before_competition"] == 100.0
    assert scores["words"] == scores["words_before_competition"] == 40.0


def test_fetches_only_requested_corpora_before_starting_workers(monkeypatch):
    calls = []
    monkeypatch.setattr(benchmark, "fetch", calls.append)

    def pool(processes):
        calls.append("pool")
        raise InterruptedError

    monkeypatch.setattr(benchmark, "Pool", pool)
    with pytest.raises(InterruptedError):
        benchmark.run([1, 2], False, ["sounds to babies", "syllables to babies"])
    assert calls == ["babies", "pool"]


def test_competition_job_runs_only_the_requested_variant(monkeypatch):
    learn = [speech.Heard(tuple("yi"), (False,))] * 8
    test = [speech.Heard(tuple("yiyi"), (False, True, False))]
    monkeypatch.setattr(benchmark, "speech_for", lambda *args: (learn, test, []))
    monkeypatch.setattr(benchmark, "fetch", lambda source: None)

    monkeypatch.setattr(benchmark, "Pool", ThreadPool)
    variant = "then its words compete, any sound may be a word"
    setting = "sounds to babies"
    table = benchmark.run([1], False, [setting], processes=1, only=[variant])[setting]
    assert list(table) == [variant]
    assert table[variant]["mean"]["unseen_utterances"] == 1


def test_missing_dictionary_is_reported_before_downloading_audio(monkeypatch):
    monkeypatch.setattr(recordings_benchmark.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(recordings_benchmark, "fetch", lambda name: pytest.fail("unexpected download"))
    with pytest.raises(ModuleNotFoundError, match="cmudict"):
        recordings_benchmark.run([1], False, ["taught"])


def test_all_workers_reuse_the_same_story_files(tmp_path, monkeypatch):
    monkeypatch.setattr(speech, "ROOT", tmp_path)
    monkeypatch.setattr(speech, "STORIES", (1, 2))
    calls = []

    def book(url, timeout):
        calls.append(url)
        return BytesIO(b"*** START OF BOOK *** Hello. *** END OF BOOK ***")

    monkeypatch.setattr(speech.urllib.request, "urlopen", book)
    paths = speech.fetch_stories()
    assert speech.fetch_stories() == paths
    assert len(calls) == len(paths) == 2
    assert all(path.read_bytes().startswith(b"*** START") for path in paths)


def _recorded():
    stretch = recordings_benchmark.Stretch([{}, {}, {}], ["A", "B", "C"], [0.0, 0.10, 0.12, 0.23])
    return recordings_benchmark.Said(stretch, [0.115])


def test_one_annotation_supplies_at_most_one_tuning_boundary():
    phrase = _recorded()
    assert recordings_benchmark._as_heard([phrase])[0].ends == (False, True)
    # A duplicate guess still pays the precision penalty on the real timestamps.
    score = recordings_benchmark.score([phrase], [[0.10, 0.12]])
    assert score["breaks_found"] == 100 and score["breaks_right"] == 50


def test_recorded_controls_count_pauses_and_require_complete_decisions(monkeypatch):
    phrase = _recorded()
    monkeypatch.setattr(recordings_benchmark, "known_ways", lambda *args: {"control": [[True, False]]})
    args = ("untold", 1, "known ways", [phrase], [phrase], [phrase], 0.0)
    controls = recordings_benchmark._find(*args)
    assert controls["pauses alone"] == [[]]
    assert controls["control"] == [[0.10]]
    for incomplete in ([], [[True]], [[True, False, True]]):
        monkeypatch.setattr(recordings_benchmark, "known_ways", lambda *args: {"control": incomplete})
        with pytest.raises(ValueError):
            recordings_benchmark._find(*args)


def test_untold_ear_training_never_consults_sound_labels(monkeypatch):
    class Ear:
        def __init__(self, **kwargs):
            pass

        def learn_untold(self, frames):
            assert frames == ["unlabelled"]

    monkeypatch.setattr(recordings_benchmark, "RunningEar", Ear)
    monkeypatch.setattr(recordings_benchmark, "_voice", lambda name: (["unlabelled"], [None]))
    assert recordings_benchmark._hear(("untold", 1, ["one"], [], False)) == []


def test_recording_jobs_finish_one_seed_before_loading_the_next(monkeypatch):
    b = recordings_benchmark
    heard = []
    monkeypatch.setattr(b, "Pool", lambda n, **kw: ThreadPool(n))
    monkeypatch.setattr(b, "fetch", lambda source: None)
    monkeypatch.setattr(b, "read_aloud", lambda: [str(n) for n in range(40)])

    def hear(job):
        kind, seed, learn, voices, _ = job
        heard.append(("heard", seed))
        return [[v] for v in voices]

    def judge(job):
        kind, seed, what, learn, tests, tune, _ = job
        assert tune == learn and len(learn) == 19
        assert len(tests["readers"]) == 6 and not set(learn).intersection(tests["readers"])
        heard.append(("judged", seed))
        return kind, seed, {what: {"readers": {"words": 5 * seed}}}

    monkeypatch.setattr(b, "_hear", hear)
    monkeypatch.setattr(b, "_judge", judge)
    out = b.run([1, 2], False, ["untold"], processes=1)
    assert out["untold ear, readers"]["brain"]["mean"]["words"] == 7.5
    assert heard.index(("judged", 1)) < heard.index(("heard", 2))


@pytest.mark.parametrize("seeds, kinds, workers", [([], ["taught"], 1), ([1, 1], ["untold"], 1),
                                                   ([1], ["typo"], 1), ([1], ["untold"], 0)])
def test_bad_speech_jobs_stop_before_any_download(monkeypatch, seeds, kinds, workers):
    monkeypatch.setattr(recordings_benchmark, "fetch", lambda _: pytest.fail("unexpected download"))
    with pytest.raises(ValueError):
        recordings_benchmark.run(seeds, False, kinds, processes=workers)
