"""Small inputs for the speech benchmarks, without downloading any corpora."""

from io import BytesIO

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
        recordings_benchmark.score([], [[0.1]])


def test_competition_compares_the_same_phonemes(monkeypatch):
    # "y" and "j" denote the same sound after the conversion to the reader alphabet.
    learn = [speech.Heard(tuple("yi"), (False,))] * 8
    test = [speech.Heard(tuple("jiyi"), (False, True, False))]
    monkeypatch.setattr(benchmark, "speech_for", lambda *args: (learn, test, []))
    mapped = speech.named_like_readers(test)
    finder = WordFinder(seed=1, head_start=2.3)
    finder.listen([h.sounds for h in speech.named_like_readers(learn)])
    expected = benchmark.score(mapped, finder.breaks([h.sounds for h in mapped]))
    name = "then its words compete"
    _, _, _, scores = benchmark._one(("sounds to babies", name, 1, False, 2.3, {}, 0.0))
    assert scores[name]["words_before_competition"] == expected["words"]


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
