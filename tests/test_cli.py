"""The command line should preserve the chosen training and conversation settings."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


@pytest.mark.parametrize("command", ["benchmark", "gpt-benchmark"])
def test_benchmarks_check_plot_dependencies_before_training(monkeypatch, capsys, command):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(cli, "cmd_" + command.replace("-", "_"), lambda args: pytest.fail("benchmark started"))
    assert cli.main([command]) == 1
    assert "pip install matplotlib" in capsys.readouterr().err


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


def test_background_listening_keeps_word_kinds_from_the_session(tmp_path, monkeypatch):
    from neurogenesis.family.talk import Talk

    saved = tmp_path / "day.one.npz"
    for suffix in (".talk.npz", ".kinds.npz"):
        saved.with_suffix(suffix).touch()
    saved.touch()
    original, new, together = object(), object(), object()
    conversation = SimpleNamespace(words=None, listener=SimpleNamespace(word_kinds=original), together=None)
    talk = SimpleNamespace(conversation=conversation, say=lambda _: SimpleNamespace(text="okay"))
    monkeypatch.setattr(Talk, "load", lambda *args: talk)
    monkeypatch.setattr(listening, "Listening", lambda: SimpleNamespace(done=True, failed=None, heard=lambda: (new, together)))
    lines = iter(["hello", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    assert cli.main(["gpt-talk", "--no-stories", "--words", "0", "--memory", str(saved)]) == 0
    assert conversation.listener.word_kinds is original
    assert conversation.together is together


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


@pytest.mark.parametrize("suffix", [
    ".talk.npz", ".mind.npz", ".sensory.npz", ".family.npz", ".consequences.npz",
    ".diary.npz", ".happenings.json", ".findings.json", ".photos.asking.npz", ".photos.talker.npz",
])
def test_missing_memory_cannot_overwrite_saved_companions(tmp_path, monkeypatch, capsys, suffix):
    saved = tmp_path / "session.npz"
    companion = saved.with_suffix(suffix)
    companion.touch()
    (tmp_path / "gpt_latest.npz").touch()
    monkeypatch.setattr(SpikingCorticalTransformer, "load_checkpoint", lambda p: pytest.fail("started a new session"))
    monkeypatch.setattr(listening, "Listening", lambda: pytest.fail("started an unnecessary download"))
    assert cli.main(["--checkpoint-dir", str(tmp_path), "gpt-talk", "--memory", str(saved), "--save"]) == 1
    err = capsys.readouterr().err
    assert str(companion) in err and str(saved) in err and "--memory" in err


@pytest.mark.parametrize("flags, suffixes, missing", [
    ([], [".teller.npz"], ".request.npz"),
    ([], [".request.npz"], ".teller.npz"),
    (["--photos", "camera", "--every-skill"], [".photos.asking.npz"], ".photos.npz"),
    (["--photos", "camera", "--every-skill"], [".photos.talker.npz"], ".photos.npz"),
    (["--library"], [".findings.json", ".findings.npz"], ".elsewhere.npz"),
    (["--library"], [".elsewhere.npz", ".findings.npz"], ".findings.json"),
    (["--library"], [".elsewhere.npz", ".findings.json"], ".findings.npz"),
    (["--library"], [".days.json"], ".elsewhere.npz"),
])
def test_resumed_save_protects_partial_skills_before_training(tmp_path, monkeypatch, capsys, flags, suffixes, missing):
    saved = tmp_path / "day.one.npz"
    if "--every-skill" in flags:
        suffixes = [*suffixes, ".mind.npz"]
    for path in (saved, saved.with_suffix(".talk.npz"), *(saved.with_suffix(s) for s in suffixes)):
        path.write_bytes(b"kept")
    monkeypatch.setattr(SpikingCorticalTransformer, "load_checkpoint", lambda *a, **kw: pytest.fail("loaded model"))
    monkeypatch.setattr(listening, "Listening", lambda: pytest.fail("started a download"))
    assert cli.main(["gpt-talk", "--memory", str(saved), "--save", *flags]) == 1
    err = capsys.readouterr().err
    assert str(saved.with_suffix(missing)) in err and "--memory" in err
    assert all(p.read_bytes() == b"kept" for p in tmp_path.iterdir())


def test_older_skill_files_and_unused_skills_do_not_block_a_save(tmp_path):
    saved = tmp_path / "session.npz"
    flags = SimpleNamespace(stories=False, library=True, photos="camera", every_skill=True)
    for suffix in (".teller.npz", ".elsewhere.npz", ".photos.npz", ".photos.asking.npz"):
        saved.with_suffix(suffix).touch()
    # No saved findings, no optional photo talker, no request file for the disabled storyteller.
    assert cli._incomplete_skill(saved, flags) is None
    flags.stories = True
    saved.with_suffix(".request.npz").touch()
    saved.with_suffix(".findings.npz").touch()
    saved.with_suffix(".findings.json").touch()
    assert cli._incomplete_skill(saved, flags) is None


@pytest.mark.parametrize("skills", [False, True])
def test_missing_sensory_archive_is_reported_before_listening(tmp_path, monkeypatch, capsys, skills):
    from neurogenesis.world.home_world import HomeWorld

    saved = tmp_path / "session.npz"
    np.savez(saved, meta_json='{"sensory_path":"original.sensory.npz"}')
    np.savez(saved.with_suffix(".talk.npz"))
    if skills:
        np.savez(saved.with_suffix(".mind.npz"))
        monkeypatch.setattr(HomeWorld, "large", lambda seed: SimpleNamespace(copy=lambda s: None))
    monkeypatch.setattr(listening, "Listening", lambda: pytest.fail("started an unnecessary download"))
    flags = ["--every-skill"] if skills else []
    assert cli.main(["gpt-talk", "--memory", str(saved), *flags]) == 1
    err = capsys.readouterr().err
    assert str(saved) in err and "original.sensory.npz" in err


@pytest.mark.parametrize("resume", [False, True])
def test_broken_archive_is_reported_before_listening(tmp_path, monkeypatch, capsys, resume):
    saved = tmp_path / "session.npz"
    broken = saved if resume else tmp_path / "gpt_latest.npz"
    broken.write_bytes(b"PK\x03\x04truncated")
    if resume:
        saved.with_suffix(".talk.npz").touch()
    monkeypatch.setattr(listening, "Listening", lambda: pytest.fail("started an unnecessary download"))
    assert cli.main(["--checkpoint-dir", str(tmp_path), "gpt-talk", "--memory", str(saved)]) == 1
    assert str(broken) in capsys.readouterr().err


def test_studio_respects_explicit_paths_and_falls_back_only_for_missing_data(tmp_path, monkeypatch):
    import uvicorn
    from neurogenesis.server import app

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").touch()
    for name in ("checkpoints", "results"):
        (checkout / name).mkdir()
        (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "__file__", str(checkout / "neurogenesis" / "cli.py"))
    monkeypatch.setattr(app, "create_app", lambda checkpoint_dir, results_dir: (checkpoint_dir, results_dir))
    launched = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: launched.append(app))

    assert cli.main(["serve"]) == 0
    assert launched.pop() == (None, None)
    # Training in an empty directory must never target the bundled models.
    monkeypatch.setattr(cli, "cmd_gpt_train", lambda args: launched.append((args.checkpoint_dir, args.results_dir)) or 0)
    assert cli.main(["gpt-train"]) == 0
    assert launched.pop() == ("checkpoints", "results")
    assert cli.main(["--checkpoint-dir", "checkpoints", "--results-dir", "results", "serve"]) == 0
    assert launched.pop() == ("checkpoints", "results")
    (tmp_path / "checkpoints" / "gpt_latest.npz").touch()
    assert cli.main(["serve"]) == 0
    assert launched.pop() == ("checkpoints", None)
    (tmp_path / "results" / "benchmark_report.json").touch()
    assert cli.main(["serve"]) == 0
    assert launched.pop() == ("checkpoints", "results")
    # A wheel has no checkout with bundled data.
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "site-packages" / "neurogenesis" / "cli.py"))
    monkeypatch.chdir(checkout)
    assert cli.main(["serve"]) == 0
    assert launched.pop() == ("checkpoints", "results")


@pytest.mark.parametrize("report", [None, {"note": "the closing </script> tag is part of the text"}])
def test_export_web_describes_the_saved_brain_and_preserves_json(tmp_path, report):
    if report is not None:
        (tmp_path / "benchmark_report.json").write_text(json.dumps(report))
    checkpoints = Path(__file__).resolve().parents[1] / "checkpoints"
    out = tmp_path / "snapshot" / "check.html"
    assert cli.main(["--checkpoint-dir", str(checkpoints), "--results-dir", str(tmp_path),
                     "export-web", "--out", str(out)]) == 0
    bundle = json.loads(out.with_suffix(".bundle.json").read_text())
    page = out.read_text(encoding="utf8")
    embedded = page.split('<script id="neurogenesis-bundle" type="application/json">')[1].split("</script>")[0]
    assert json.loads(embedded) == bundle
    assert bundle["benchmarks"] == report
    assert ("A benchmark report is included." in page) == (report is not None)
    count = sum(group["size"] for group in bundle["populations"])
    assert count == bundle["n_neurons"] == bundle["summary"]["n_neurons"]
    assert f"{count:,} neurons" in page.split("</title>")[0]
    assert f"{bundle['n_synapses_exported']:,} synapses" in page
    assert page.count("<tr>") == 1 + len(bundle["populations"])
