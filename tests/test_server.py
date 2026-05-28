from pathlib import Path
from unittest.mock import MagicMock, patch

import openai
import pytest
from mcp.server.fastmcp import Image
from mcp.types import TextContent


def _write_bytes(path: Path, content: bytes = b"PNGDATA") -> Path:
    path.write_bytes(content)
    return path


def test_generate_image_tool_returns_image_bytes_and_text(tmp_path):
    p1 = _write_bytes(tmp_path / "generated_1.png", b"img1")
    p2 = _write_bytes(tmp_path / "generated_2.png", b"img2")

    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._generate_image", return_value=[p1, p2]),
    ):
        from src.server import generate_image

        result = generate_image(
            prompt="a cat",
            size="1024x1024",
            quality="high",
            background="auto",
            output_format="png",
            n=2,
            output_path=str(tmp_path / "out.png"),
        )

    images = [r for r in result if isinstance(r, Image)]
    texts = [r for r in result if isinstance(r, TextContent)]
    assert len(images) == 2
    assert len(texts) == 1
    # Image should use bytes, not path
    img_content = images[0].to_image_content()
    assert img_content.mimeType == "image/png"
    assert str(p1) in texts[0].text
    assert str(p2) in texts[0].text


def test_generate_image_tool_jpeg_format(tmp_path):
    p = _write_bytes(tmp_path / "x.jpg", b"jpegdata")
    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._generate_image", return_value=[p]),
    ):
        from src.server import generate_image

        result = generate_image(
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="jpeg",
            n=1,
            output_path=str(p),
        )
    images = [r for r in result if isinstance(r, Image)]
    assert images[0].to_image_content().mimeType == "image/jpeg"


def test_edit_image_tool_passes_image_paths(tmp_path):
    p = _write_bytes(tmp_path / "edited.png", b"edit")

    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._edit_image", return_value=[p]) as mock_edit,
    ):
        from src.server import edit_image

        result = edit_image(
            prompt="make it blue",
            image_paths=["/tmp/a.png", "/tmp/b.png"],
            size="auto",
            quality="medium",
            background="auto",
            output_format="png",
            n=1,
            output_path=None,
            mask_path="/tmp/mask.png",
        )
        call_kwargs = mock_edit.call_args.kwargs
        assert call_kwargs["prompt"] == "make it blue"
        assert call_kwargs["image_paths"] == ["/tmp/a.png", "/tmp/b.png"]
        assert call_kwargs["mask_path"] == "/tmp/mask.png"

    images = [r for r in result if isinstance(r, Image)]
    texts = [r for r in result if isinstance(r, TextContent)]
    assert len(images) == 1
    assert len(texts) == 1


def test_generate_image_tool_propagates_errors():
    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._generate_image", side_effect=ValueError("bad prompt")),
    ):
        from src.server import generate_image

        with pytest.raises(ValueError, match="bad prompt"):
            generate_image(
                prompt="x",
                size="auto",
                quality="auto",
                background="auto",
                output_format="png",
                n=1,
                output_path=None,
            )


def test_generate_image_tool_uses_codex_backend(tmp_path, monkeypatch):
    p = _write_bytes(tmp_path / "generated.png", b"img")

    import src.server as srv

    monkeypatch.setattr(srv, "IMAGE_BACKEND", "codex")
    with (
        patch("src.server._get_client") as mock_get_client,
        patch("src.server.codex_client.generate_image", return_value=[p]) as mock_codex,
    ):
        from src.server import generate_image

        result = generate_image(
            prompt="a cat",
            size="1024x1024",
            quality="high",
            background="auto",
            output_format="png",
            n=1,
            output_path=str(p),
        )

    mock_get_client.assert_not_called()
    assert mock_codex.call_args.kwargs["prompt"] == "a cat"
    assert any(isinstance(r, Image) for r in result)


def test_edit_image_tool_propagates_errors():
    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._edit_image", side_effect=ValueError("bad edit")),
    ):
        from src.server import edit_image

        with pytest.raises(ValueError, match="bad edit"):
            edit_image(
                prompt="x",
                image_paths=["/tmp/a.png"],
                size="auto",
                quality="auto",
                background="auto",
                output_format="png",
                n=1,
                output_path=None,
                mask_path=None,
            )


def test_edit_image_tool_uses_codex_backend(tmp_path, monkeypatch):
    p = _write_bytes(tmp_path / "edited.png", b"edit")

    import src.server as srv

    monkeypatch.setattr(srv, "IMAGE_BACKEND", "codex")
    with (
        patch("src.server._get_client") as mock_get_client,
        patch("src.server.codex_client.edit_image", return_value=[p]) as mock_codex,
    ):
        from src.server import edit_image

        result = edit_image(
            prompt="make it blue",
            image_paths=["/tmp/a.png"],
            size="auto",
            quality="high",
            background="auto",
            output_format="png",
            n=1,
            output_path=str(p),
            mask_path=None,
        )

    mock_get_client.assert_not_called()
    assert mock_codex.call_args.kwargs["image_paths"] == ["/tmp/a.png"]
    assert any(isinstance(r, Image) for r in result)


def test_auth_error_resets_client_cache():
    """認証エラーが発生したらグローバルキャッシュがリセットされる。"""
    import src.server as srv

    srv._client = MagicMock()  # simulate cached client

    auth_err = openai.AuthenticationError.__new__(openai.AuthenticationError)
    auth_err.args = ("invalid key",)
    translated = RuntimeError("OpenAI認証エラー")
    translated.__cause__ = auth_err

    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._generate_image", side_effect=translated),
    ):
        from src.server import generate_image

        with pytest.raises(RuntimeError):
            generate_image(
                prompt="x",
                size="auto",
                quality="auto",
                background="auto",
                output_format="png",
                n=1,
                output_path=None,
            )

    assert srv._client is None


def test_non_auth_error_does_not_reset_cache():
    """認証以外のエラーではキャッシュはリセットされない。"""
    import src.server as srv

    sentinel = MagicMock()
    srv._client = sentinel

    with (
        patch("src.server._get_client", return_value=sentinel),
        patch("src.server._generate_image", side_effect=ValueError("bad prompt")),
    ):
        from src.server import generate_image

        with pytest.raises(ValueError):
            generate_image(
                prompt="x",
                size="auto",
                quality="auto",
                background="auto",
                output_format="png",
                n=1,
                output_path=None,
            )

    assert srv._client is sentinel
    srv._client = None  # cleanup


def test_build_response_image_blocks_before_text(tmp_path):
    p = _write_bytes(tmp_path / "x.png")
    from src.server import _build_response

    result = _build_response([p], "png")
    # Images first, text last
    assert isinstance(result[0], Image)
    assert isinstance(result[-1], TextContent)


def test_main_fail_fast_on_missing_api_key(monkeypatch):
    import src.server as srv

    srv._client = None
    monkeypatch.setattr(
        srv, "_get_client", MagicMock(side_effect=RuntimeError("no key"))
    )

    with pytest.raises(SystemExit):
        srv.main()


def test_main_fail_fast_on_invalid_backend(monkeypatch):
    import src.server as srv

    monkeypatch.setattr(srv, "IMAGE_BACKEND", "invalid")

    with pytest.raises(SystemExit):
        srv.main()
