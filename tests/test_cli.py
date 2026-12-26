"""The command line should preserve the chosen training and conversation settings."""

from types import SimpleNamespace

import pytest

from neurogenesis import cli
from neurogenesis.language import listening
from neurogenesis.transformer import curriculum
from neurogenesis.transformer.spiking_transformer import SpikingCorticalTransformer


@pytest.mark.parametrize("everything", [False, True])
@pytest.mark.parametrize("operations", [False, True])
def test_training_options_stay_independent(tmp_path, monkeypatch, everything, operations):
    options = {}

    def train(**kwargs):
        options.update(kwargs)
        return {"summary": {}}

    monkeypatch.setattr(curriculum, "pretrain_neurogenesis_gpt", train)
    flags = (["--everything"] if everything else []) + (["--learned-operations"] if operations else [])
    assert cli.main(["--checkpoint-dir", str(tmp_path), "gpt-train", *flags]) == 0
    assert options["checkpoint_dir"] == str(tmp_path)
    assert options.get("learned_operations", False) == operations
    assert options["learned_attention"] == (operations or everything)
    assert options.get("watches_events", False) == everything


def test_talk_checks_the_checkpoint_before_downloading_speech(tmp_path, monkeypatch, capsys):
    args = ["--checkpoint-dir", str(tmp_path), "gpt-talk", "--memory", str(tmp_path / "talk.npz")]
    monkeypatch.setattr(listening, "Listening", lambda: pytest.fail("started an unnecessary download"))
    assert cli.main(args) == 1
    assert str(tmp_path / "gpt_latest.npz") in capsys.readouterr().err
    (tmp_path / "gpt_latest.npz").touch()
    monkeypatch.setattr(SpikingCorticalTransformer, "load_checkpoint", lambda p: SimpleNamespace(learned_attention=False))
    assert cli.main(args) == 1
    assert "--learned-attention" in capsys.readouterr().err
    (tmp_path / "talk.npz").touch()
    assert cli.main(args) == 1
    assert "--memory" in capsys.readouterr().err
    (tmp_path / "talk.talk.npz").touch()
    assert cli.main([*args, "--every-skill"]) == 1
    assert "--every-skill" in capsys.readouterr().err


def test_extensionless_memory_reopens_the_saved_archive(tmp_path, monkeypatch):
    from neurogenesis.family.talk import Talk

    saved = tmp_path / "session.npz"
    saved.touch()
    saved.with_suffix(".talk.npz").touch()
    loaded = []

    def load(path, conversation):
        loaded.append(path)
        return SimpleNamespace(conversation=SimpleNamespace(words=None))

    monkeypatch.setattr(Talk, "load", load)
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    args = ["--checkpoint-dir", str(tmp_path), "gpt-talk", "--no-listen", "--no-stories",
            "--words", "0", "--memory", str(tmp_path / "session")]
    assert cli.main(args) == 0
    assert loaded == [saved]


def test_saving_a_plain_conversation_cannot_overwrite_a_mind(tmp_path, monkeypatch, capsys):
    saved = tmp_path / "session.npz"
    for suffix in (".npz", ".talk.npz", ".mind.npz"):
        saved.with_suffix(suffix).touch()
    monkeypatch.setattr(listening, "Listening", lambda: pytest.fail("started an unnecessary download"))
    assert cli.main(["gpt-talk", "--memory", str(saved), "--save"]) == 1
    assert "--every-skill" in capsys.readouterr().err


def test_missing_ear_and_directory_memory_are_reported_before_training(tmp_path, capsys):
    args = ["--checkpoint-dir", str(tmp_path), "gpt-talk"]
    ear = tmp_path / "no-ear.npz"
    assert cli.main([*args, "--ear", str(ear)]) == 1
    assert str(ear) in capsys.readouterr().err
    assert cli.main([*args, "--memory", str(tmp_path)]) == 1
    assert "--memory" in capsys.readouterr().err
