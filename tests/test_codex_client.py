import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import codex_client


def _fake_completed(returncode: int = 0):
    return SimpleNamespace(returncode=returncode, stdout="stdout", stderr="stderr")


def test_generate_image_invokes_codex_and_validates_output(tmp_path, monkeypatch):
    out = tmp_path / "generated.png"
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        message_path = Path(command[command.index("--output-last-message") + 1])
        out.write_bytes(b"png")
        message_path.write_text(
            json.dumps({"saved_paths": [str(out)], "notes": "ok"}),
            encoding="utf-8",
        )
        return _fake_completed()

    monkeypatch.setattr(codex_client.subprocess, "run", fake_run)

    paths = codex_client.generate_image(
        prompt="a red square",
        size="1024x1024",
        quality="high",
        background="auto",
        output_format="png",
        n=1,
        output_path=str(out),
    )

    assert paths == [out.resolve()]
    assert seen["command"][:2] == ["codex", "exec"]
    assert "--output-schema" in seen["command"]
    assert "--output-last-message" in seen["command"]
    assert str(tmp_path) in seen["command"]
    assert seen["kwargs"]["timeout"] == codex_client.CODEX_TIMEOUT_SECONDS


def test_edit_image_attaches_source_and_mask(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    out = tmp_path / "edited.png"
    source.write_bytes(b"\x89PNG\r\n\x1a\nsource")
    mask.write_bytes(b"\x89PNG\r\n\x1a\nmask")
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        message_path = Path(command[command.index("--output-last-message") + 1])
        out.write_bytes(b"png")
        message_path.write_text(
            json.dumps({"saved_paths": [str(out)], "notes": "ok"}),
            encoding="utf-8",
        )
        return _fake_completed()

    monkeypatch.setattr(codex_client.subprocess, "run", fake_run)

    paths = codex_client.edit_image(
        prompt="make it blue",
        image_paths=[str(source)],
        mask_path=str(mask),
        size="auto",
        quality="high",
        background="auto",
        output_format="png",
        n=1,
        output_path=str(out),
    )

    assert paths == [out.resolve()]
    image_args = [
        seen["command"][i + 1]
        for i, arg in enumerate(seen["command"])
        if arg == "--image"
    ]
    assert image_args == [str(source), str(mask)]


def test_run_codex_raises_when_file_missing(tmp_path, monkeypatch):
    out = tmp_path / "missing.png"

    def fake_run(command, **kwargs):
        message_path = Path(command[command.index("--output-last-message") + 1])
        message_path.write_text(
            json.dumps({"saved_paths": [str(out)], "notes": "ok"}),
            encoding="utf-8",
        )
        return _fake_completed()

    monkeypatch.setattr(codex_client.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="作成しませんでした"):
        codex_client.generate_image(
            prompt="a red square",
            output_path=str(out),
        )


def test_run_codex_raises_when_notes_missing(tmp_path, monkeypatch):
    out = tmp_path / "generated.png"

    def fake_run(command, **kwargs):
        message_path = Path(command[command.index("--output-last-message") + 1])
        out.write_bytes(b"png")
        message_path.write_text(
            json.dumps({"saved_paths": [str(out)]}),
            encoding="utf-8",
        )
        return _fake_completed()

    monkeypatch.setattr(codex_client.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="notes"):
        codex_client.generate_image(
            prompt="a red square",
            output_path=str(out),
        )


def test_run_codex_raises_when_saved_path_is_not_string(tmp_path, monkeypatch):
    out = tmp_path / "generated.png"

    def fake_run(command, **kwargs):
        message_path = Path(command[command.index("--output-last-message") + 1])
        out.write_bytes(b"png")
        message_path.write_text(
            json.dumps({"saved_paths": [123], "notes": "ok"}),
            encoding="utf-8",
        )
        return _fake_completed()

    monkeypatch.setattr(codex_client.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="文字列配列"):
        codex_client.generate_image(
            prompt="a red square",
            output_path=str(out),
        )


def test_run_codex_raises_when_saved_paths_do_not_match(tmp_path, monkeypatch):
    out = tmp_path / "generated.png"
    other = tmp_path / "other.png"

    def fake_run(command, **kwargs):
        message_path = Path(command[command.index("--output-last-message") + 1])
        out.write_bytes(b"png")
        message_path.write_text(
            json.dumps({"saved_paths": [str(other)], "notes": "ok"}),
            encoding="utf-8",
        )
        return _fake_completed()

    monkeypatch.setattr(codex_client.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="要求パスと一致しません"):
        codex_client.generate_image(
            prompt="a red square",
            output_path=str(out),
        )


def test_run_codex_raises_on_nonzero_exit(tmp_path, monkeypatch):
    out = tmp_path / "generated.png"
    monkeypatch.setattr(
        codex_client.subprocess,
        "run",
        lambda command, **kwargs: _fake_completed(returncode=2),
    )

    with pytest.raises(RuntimeError, match="Codex画像生成に失敗"):
        codex_client.generate_image(
            prompt="a red square",
            output_path=str(out),
        )
