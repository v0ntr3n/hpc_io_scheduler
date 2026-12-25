"""Unit tests for pipeline CLI dispatch and main_serve artifact validation."""
from __future__ import annotations

import json

import pytest

from hpc_io_scheduler import pipeline


def test_main_dispatches_train(monkeypatch):
    called = []
    monkeypatch.setattr(pipeline, "main_train", lambda: called.append("train"))
    pipeline.main(["train"])
    assert called == ["train"]


def test_main_dispatches_backtest(monkeypatch):
    called = []
    monkeypatch.setattr(pipeline, "main_backtest", lambda: called.append("backtest"))
    pipeline.main(["backtest"])
    assert called == ["backtest"]


def test_main_dispatches_serve_with_args(monkeypatch):
    received = []
    monkeypatch.setattr(pipeline, "main_serve", lambda argv=None: received.append(argv))
    pipeline.main(["serve", "--artifact-dir", "custom_artifacts", "--port", "9000"])
    assert received == [["--artifact-dir", "custom_artifacts", "--port", "9000"]]


@pytest.mark.parametrize("argv", [[], ["invalid"]])
def test_main_usage_exit_on_invalid_command(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        pipeline.main(argv)
    assert exc.value.code == 2
    assert "Usage:" in capsys.readouterr().err


def test_main_serve_missing_artifact_dir(tmp_path, capsys):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(SystemExit) as exc:
        pipeline.main_serve(["--artifact-dir", str(missing)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "artifact directory not found" in err


def test_main_serve_incomplete_artifacts(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        pipeline.main_serve(["--artifact-dir", str(tmp_path)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "missing model artifacts" in err


def test_main_serve_valid_artifact_dir(tmp_path, capsys):
    (tmp_path / "models").mkdir()
    (tmp_path / "guardrail_config.json").write_text("{}")
    pipeline.main_serve(["--artifact-dir", str(tmp_path), "--host", "127.0.0.1", "--port", "9001"])
    out_lines = capsys.readouterr().out.strip().splitlines()
    payload = json.loads("\n".join(out_lines[1:]))
    assert payload["artifact_dir"] == str(tmp_path)
    assert payload["host"] == "127.0.0.1"
    assert payload["port"] == 9001
    assert payload["status"] == "skeleton"
