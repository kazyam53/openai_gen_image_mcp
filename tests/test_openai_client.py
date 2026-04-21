import base64
from pathlib import Path
from unittest.mock import MagicMock

import openai
import pytest

from src.openai_client import (
    _translate_openai_error,
    _validate_image_path,
    edit_image,
    generate_image,
)


def _make_response(
    n: int = 1, b64: str | None = None, url: str | None = None
) -> MagicMock:
    response = MagicMock()
    data_items = []
    for _ in range(n):
        item = MagicMock()
        item.b64_json = b64
        item.url = url
        data_items.append(item)
    response.data = data_items
    return response


def _fake_png_b64(content: bytes = b"fake-png-bytes") -> str:
    return base64.b64encode(content).decode("ascii")


def _write_png(path: Path, size_bytes: int = 16) -> Path:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * max(0, size_bytes - 8))
    return path


# ---------- generate_image ----------


def test_generate_image_passes_all_params(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=1, b64=_fake_png_b64())

    out = tmp_path / "out.png"
    paths = generate_image(
        client,
        prompt="a cat",
        size="1024x1024",
        quality="medium",
        background="transparent",
        output_format="png",
        n=1,
        output_path=str(out),
        model="gpt-image-2",
    )

    client.images.generate.assert_called_once()
    kwargs = client.images.generate.call_args.kwargs
    assert kwargs["model"] == "gpt-image-2"
    assert kwargs["prompt"] == "a cat"
    assert kwargs["size"] == "1024x1024"
    assert kwargs["quality"] == "medium"
    assert kwargs["background"] == "transparent"
    assert kwargs["output_format"] == "png"
    assert kwargs["n"] == 1
    assert paths == [out.resolve()]
    assert out.read_bytes() == b"fake-png-bytes"


def test_generate_image_saves_multiple_files(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=3, b64=_fake_png_b64(b"img"))

    out = tmp_path / "result.png"
    paths = generate_image(
        client,
        prompt="landscape",
        size="auto",
        quality="high",
        background="auto",
        output_format="png",
        n=3,
        output_path=str(out),
    )
    assert len(paths) == 3
    assert paths[0].name == "result_1.png"
    assert paths[1].name == "result_2.png"
    assert paths[2].name == "result_3.png"
    for p in paths:
        assert p.exists()


def test_generate_image_auto_output_path_uses_tempdir():
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=1, b64=_fake_png_b64())
    paths = generate_image(
        client,
        prompt="x",
        size="auto",
        quality="auto",
        background="auto",
        output_format="png",
        n=1,
        output_path=None,
    )
    assert len(paths) == 1
    p = paths[0]
    assert p.exists()
    assert "openai_gen_image_" in str(p.parent)


def test_generate_image_downloads_from_url_when_no_b64(tmp_path, monkeypatch):
    client = MagicMock()
    client.images.generate.return_value = _make_response(
        n=1, url="https://example.com/x.png"
    )

    called_with = {}

    def fake_download(url: str) -> bytes:
        called_with["url"] = url
        return b"downloaded"

    import src.openai_client as mod

    monkeypatch.setattr(mod, "_download_url", fake_download)

    out = tmp_path / "out.png"
    paths = generate_image(
        client,
        prompt="x",
        size="auto",
        quality="auto",
        background="auto",
        output_format="png",
        n=1,
        output_path=str(out),
    )
    assert paths == [out.resolve()]
    assert out.read_bytes() == b"downloaded"
    assert called_with["url"] == "https://example.com/x.png"


def test_generate_image_rejects_invalid_size():
    client = MagicMock()
    with pytest.raises(ValueError, match="size"):
        generate_image(
            client,
            prompt="x",
            size="9999x9999",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_rejects_invalid_quality():
    client = MagicMock()
    with pytest.raises(ValueError, match="quality"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="ultra",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_rejects_invalid_n():
    client = MagicMock()
    with pytest.raises(ValueError, match="n"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=0,
        )


def test_generate_image_translates_bad_request():
    client = MagicMock()
    err = openai.BadRequestError.__new__(openai.BadRequestError)
    err.args = ("rejected by moderation",)
    client.images.generate.side_effect = err
    with pytest.raises(ValueError, match="OpenAIがリクエストを拒否"):
        generate_image(
            client,
            prompt="bad",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_translates_rate_limit():
    client = MagicMock()
    err = openai.RateLimitError.__new__(openai.RateLimitError)
    err.args = ("rate limit",)
    client.images.generate.side_effect = err
    with pytest.raises(RuntimeError, match="レート制限"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


# ---------- edit_image ----------


def test_edit_image_opens_files_and_passes_params(tmp_path):
    img1 = _write_png(tmp_path / "a.png")
    img2 = _write_png(tmp_path / "b.png")

    client = MagicMock()
    client.images.edit.return_value = _make_response(n=1, b64=_fake_png_b64(b"edited"))

    out = tmp_path / "edited.png"
    paths = edit_image(
        client,
        prompt="combine",
        image_paths=[str(img1), str(img2)],
        size="1536x1024",
        quality="high",
        background="auto",
        output_format="png",
        n=1,
        output_path=str(out),
        model="gpt-image-2",
    )

    client.images.edit.assert_called_once()
    kwargs = client.images.edit.call_args.kwargs
    assert kwargs["model"] == "gpt-image-2"
    assert kwargs["prompt"] == "combine"
    assert kwargs["size"] == "1536x1024"
    assert kwargs["quality"] == "high"
    assert "image" in kwargs
    image_arg = kwargs["image"]
    assert isinstance(image_arg, list)
    assert len(image_arg) == 2
    assert paths == [out.resolve()]


def test_edit_image_single_image_not_wrapped_in_list(tmp_path):
    img = _write_png(tmp_path / "only.png")
    client = MagicMock()
    client.images.edit.return_value = _make_response(n=1, b64=_fake_png_b64())
    edit_image(
        client,
        prompt="x",
        image_paths=[str(img)],
        size="auto",
        quality="auto",
        background="auto",
        output_format="png",
        n=1,
        output_path=str(tmp_path / "o.png"),
    )
    image_arg = client.images.edit.call_args.kwargs["image"]
    assert not isinstance(image_arg, list)


def test_edit_image_passes_mask(tmp_path):
    img = _write_png(tmp_path / "img.png")
    mask = _write_png(tmp_path / "mask.png")
    client = MagicMock()
    client.images.edit.return_value = _make_response(n=1, b64=_fake_png_b64())
    edit_image(
        client,
        prompt="x",
        image_paths=[str(img)],
        size="auto",
        quality="auto",
        background="auto",
        output_format="png",
        n=1,
        output_path=str(tmp_path / "o.png"),
        mask_path=str(mask),
    )
    assert "mask" in client.images.edit.call_args.kwargs


def test_edit_image_rejects_empty_image_list():
    client = MagicMock()
    with pytest.raises(ValueError, match="image_paths"):
        edit_image(
            client,
            prompt="x",
            image_paths=[],
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


# ---------- _validate_image_path ----------


def test_validate_image_path_not_absolute():
    with pytest.raises(ValueError, match="絶対パス"):
        _validate_image_path("relative/path.png")


def test_validate_image_path_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        _validate_image_path(str(tmp_path / "missing.png"))


def test_validate_image_path_unsupported_extension(tmp_path):
    bad = tmp_path / "x.bmp"
    bad.write_bytes(b"bmp")
    with pytest.raises(ValueError, match="未対応"):
        _validate_image_path(str(bad))


def test_validate_image_path_too_large(tmp_path, monkeypatch):
    big = tmp_path / "big.png"
    big.write_bytes(b"x")
    import src.openai_client as mod

    monkeypatch.setattr(mod, "MAX_INPUT_IMAGE_BYTES", 0)
    with pytest.raises(ValueError, match="上限"):
        _validate_image_path(str(big))


# ---------- _translate_openai_error ----------


def test_translate_bad_request_to_value_error():
    err = openai.BadRequestError.__new__(openai.BadRequestError)
    err.args = ("x",)
    assert isinstance(_translate_openai_error(err), ValueError)


def test_translate_authentication_to_runtime_error():
    err = openai.AuthenticationError.__new__(openai.AuthenticationError)
    err.args = ("x",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "APIキー" in str(result)


def test_translate_rate_limit_to_runtime_error():
    err = openai.RateLimitError.__new__(openai.RateLimitError)
    err.args = ("x",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "レート制限" in str(result)


def test_translate_generic_api_error():
    err = openai.APIError.__new__(openai.APIError)
    err.args = ("x",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)


def test_translate_permission_denied_error():
    err = openai.PermissionDeniedError.__new__(openai.PermissionDeniedError)
    err.args = ("denied",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "権限" in str(result)


def test_translate_connection_error():
    err = openai.APIConnectionError.__new__(openai.APIConnectionError)
    err.args = ("conn",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "ネットワーク" in str(result)


def test_translate_fallback_to_generic_sdk_error():
    err = openai.OpenAIError("raw sdk err")
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "SDKエラー" in str(result)


def test_download_url_rejects_non_https():
    import pytest

    from src.openai_client import _download_url

    with pytest.raises(RuntimeError, match="URLスキーム"):
        _download_url("http://example.com/x.png")


def test_edit_image_translates_bad_request(tmp_path):
    img = _write_png(tmp_path / "a.png")
    client = MagicMock()
    err = openai.BadRequestError.__new__(openai.BadRequestError)
    err.args = ("bad edit",)
    client.images.edit.side_effect = err
    with pytest.raises(ValueError, match="OpenAIがリクエストを拒否"):
        edit_image(
            client,
            prompt="x",
            image_paths=[str(img)],
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
            output_path=str(tmp_path / "o.png"),
        )


def test_edit_image_closes_files_even_on_error(tmp_path):
    img = _write_png(tmp_path / "a.png")
    client = MagicMock()
    err = openai.APIError.__new__(openai.APIError)
    err.args = ("boom",)
    client.images.edit.side_effect = err

    import src.openai_client as mod

    opened = []
    real_open = open

    def tracking_open(path, *args, **kwargs):
        f = real_open(path, *args, **kwargs)
        opened.append(f)
        return f

    # open is used as builtin in the module; patch via builtins
    import builtins

    orig = builtins.open
    builtins.open = tracking_open
    try:
        with pytest.raises(RuntimeError):
            mod.edit_image(
                client,
                prompt="x",
                image_paths=[str(img)],
                size="auto",
                quality="auto",
                background="auto",
                output_format="png",
                n=1,
                output_path=str(tmp_path / "o.png"),
            )
    finally:
        builtins.open = orig

    assert opened, "ファイルが開かれていません"
    assert all(f.closed for f in opened), "ファイルがcloseされていません"
