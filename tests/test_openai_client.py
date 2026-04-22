import base64
import builtins
from pathlib import Path
from unittest.mock import MagicMock

import openai
import pytest

from src.config import SUPPORTED_SIZES_GENERATE
from src.openai_client import (
    _download_url,
    _extract_image_bytes,
    _resolve_output_paths,
    _translate_openai_error,
    _validate_image_path,
    _validate_prompt,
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


def _make_mixed_response(items: list[tuple[str | None, str | None]]) -> MagicMock:
    response = MagicMock()
    data_items = []
    for b64, url in items:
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


# ---------- generate_image: 基本動作 ----------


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


def test_generate_image_n1_keeps_exact_output_path(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=1, b64=_fake_png_b64())
    out = tmp_path / "foo.png"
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
    assert paths[0].name == "foo.png"


def test_generate_image_n1_autocorrects_mismatched_extension(tmp_path):
    """n=1 でも output_path の拡張子と output_format がズレていたら補正される。"""
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=1, b64=_fake_png_b64(b"jpg"))
    out = tmp_path / "foo.png"  # 指定は .png
    paths = generate_image(
        client,
        prompt="x",
        size="auto",
        quality="auto",
        background="auto",
        output_format="jpeg",  # しかし JPEG で保存
        n=1,
        output_path=str(out),
    )
    assert paths[0].name == "foo.jpg"
    assert (tmp_path / "foo.jpg").exists()
    assert not (tmp_path / "foo.png").exists()


def test_generate_image_jpeg_uses_jpg_extension(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=2, b64=_fake_png_b64())
    out = tmp_path / "x.png"
    paths = generate_image(
        client,
        prompt="y",
        size="auto",
        quality="auto",
        background="auto",
        output_format="jpeg",
        n=2,
        output_path=str(out),
    )
    assert [p.name for p in paths] == ["x_1.jpg", "x_2.jpg"]


def test_generate_image_webp_uses_webp_extension(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=2, b64=_fake_png_b64())
    out = tmp_path / "y.png"
    paths = generate_image(
        client,
        prompt="z",
        size="auto",
        quality="auto",
        background="auto",
        output_format="webp",
        n=2,
        output_path=str(out),
    )
    assert [p.name for p in paths] == ["y_1.webp", "y_2.webp"]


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
    assert paths[0].exists()
    assert "openai_gen_image_" in str(paths[0].parent)


def test_generate_image_creates_missing_parent_dirs(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=1, b64=_fake_png_b64())
    out = tmp_path / "a/b/c/out.png"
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
    assert paths[0].exists()
    assert (tmp_path / "a/b/c").is_dir()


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


def test_generate_image_mixed_b64_and_url(tmp_path, monkeypatch):
    client = MagicMock()
    client.images.generate.return_value = _make_mixed_response(
        [(_fake_png_b64(b"b64-bytes"), None), (None, "https://example.com/y.png")]
    )

    import src.openai_client as mod

    monkeypatch.setattr(mod, "_download_url", lambda url: b"url-bytes")

    out = tmp_path / "x.png"
    paths = generate_image(
        client,
        prompt="x",
        size="auto",
        quality="auto",
        background="auto",
        output_format="png",
        n=2,
        output_path=str(out),
    )
    assert paths[0].read_bytes() == b"b64-bytes"
    assert paths[1].read_bytes() == b"url-bytes"


# ---------- generate_image: バリデーション ----------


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


def test_generate_image_rejects_invalid_background():
    client = MagicMock()
    with pytest.raises(ValueError, match="background"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="rainbow",
            output_format="png",
            n=1,
        )


def test_generate_image_rejects_invalid_output_format():
    client = MagicMock()
    with pytest.raises(ValueError, match="output_format"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="gif",
            n=1,
        )


def test_generate_image_rejects_transparent_with_jpeg():
    client = MagicMock()
    with pytest.raises(ValueError, match="transparent"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="transparent",
            output_format="jpeg",
            n=1,
        )


@pytest.mark.parametrize("n", [0, 11, -1, 1.5, "1", True])
def test_generate_image_rejects_invalid_n(n):
    client = MagicMock()
    with pytest.raises(ValueError, match="n"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=n,
        )


def test_generate_image_rejects_relative_output_path():
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=1, b64=_fake_png_b64())
    with pytest.raises(ValueError, match="絶対パス"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
            output_path="relative/out.png",
        )


def test_generate_image_rejects_empty_prompt():
    client = MagicMock()
    with pytest.raises(ValueError, match="prompt"):
        generate_image(
            client,
            prompt="",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_rejects_whitespace_prompt():
    client = MagicMock()
    with pytest.raises(ValueError, match="prompt"):
        generate_image(
            client,
            prompt="   \n\t ",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_rejects_overlong_prompt():
    client = MagicMock()
    with pytest.raises(ValueError, match="prompt"):
        generate_image(
            client,
            prompt="a" * 32001,
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


# ---------- generate_image: エラー変換 ----------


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


# ---------- _save_response_images: エッジケース ----------


def test_generate_image_raises_on_missing_data_attr():
    client = MagicMock()
    bogus_response = MagicMock(spec=[])  # no 'data' attribute
    client.images.generate.return_value = bogus_response
    with pytest.raises(RuntimeError, match="data属性なし"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_raises_on_empty_response_data():
    client = MagicMock()
    response = MagicMock()
    response.data = []
    client.images.generate.return_value = response
    with pytest.raises(RuntimeError, match="画像データを返しませんでした"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_generate_image_raises_on_count_mismatch(tmp_path):
    """OpenAIが返した画像数がリクエスト数と一致しない場合に明示的に失敗する。"""
    client = MagicMock()
    client.images.generate.return_value = _make_response(n=2, b64=_fake_png_b64())
    with pytest.raises(RuntimeError, match="一致しませんでした"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=3,
            output_path=str(tmp_path / "o.png"),
        )


def test_generate_image_raises_when_item_has_neither_b64_nor_url(tmp_path):
    client = MagicMock()
    client.images.generate.return_value = _make_mixed_response([(None, None)])
    with pytest.raises(RuntimeError, match="b64_jsonもurl"):
        generate_image(
            client,
            prompt="x",
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
            output_path=str(tmp_path / "o.png"),
        )


def test_extract_image_bytes_raises_on_invalid_base64():
    item = MagicMock()
    item.b64_json = "!!!not-valid-base64!!!"
    item.url = None
    with pytest.raises(RuntimeError, match="base64"):
        _extract_image_bytes(item)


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


def test_edit_image_rejects_2048_size(tmp_path):
    img = _write_png(tmp_path / "a.png")
    client = MagicMock()
    with pytest.raises(ValueError, match="size"):
        edit_image(
            client,
            prompt="x",
            image_paths=[str(img)],
            size="2048x2048",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
        )


def test_edit_image_rejects_mask_relative_path(tmp_path):
    img = _write_png(tmp_path / "a.png")
    client = MagicMock()
    with pytest.raises(ValueError, match="絶対パス"):
        edit_image(
            client,
            prompt="x",
            image_paths=[str(img)],
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
            mask_path="relative_mask.png",
        )


def test_edit_image_rejects_mask_missing_file(tmp_path):
    img = _write_png(tmp_path / "a.png")
    client = MagicMock()
    with pytest.raises(FileNotFoundError):
        edit_image(
            client,
            prompt="x",
            image_paths=[str(img)],
            size="auto",
            quality="auto",
            background="auto",
            output_format="png",
            n=1,
            mask_path=str(tmp_path / "nonexistent.png"),
        )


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


def test_edit_image_closes_files_even_on_error(tmp_path, monkeypatch):
    img = _write_png(tmp_path / "a.png")
    mask = _write_png(tmp_path / "m.png")
    client = MagicMock()
    err = openai.APIError.__new__(openai.APIError)
    err.args = ("boom",)
    client.images.edit.side_effect = err

    opened = []
    real_open = open

    def tracking_open(path, *args, **kwargs):
        f = real_open(path, *args, **kwargs)
        opened.append(f)
        return f

    monkeypatch.setattr(builtins, "open", tracking_open)

    with pytest.raises(RuntimeError):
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

    assert opened
    assert all(f.closed for f in opened)


# ---------- _validate_prompt / _validate_image_path ----------


def test_validate_prompt_accepts_normal_string():
    _validate_prompt("hello")


def test_validate_prompt_rejects_non_string():
    with pytest.raises(ValueError):
        _validate_prompt(123)  # type: ignore[arg-type]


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


def test_validate_image_path_uppercase_extension(tmp_path):
    upper = tmp_path / "x.PNG"
    upper.write_bytes(b"\x89PNG")
    _validate_image_path(str(upper))


# ---------- _translate_openai_error ----------


def test_translate_bad_request_to_value_error():
    err = openai.BadRequestError.__new__(openai.BadRequestError)
    err.args = ("x",)
    result = _translate_openai_error(err)
    assert isinstance(result, ValueError)
    assert "BadRequestError" in str(result)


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


def test_translate_timeout_error():
    err = openai.APITimeoutError.__new__(openai.APITimeoutError)
    err.args = ("timeout",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "ネットワーク" in str(result)


def test_translate_generic_api_error():
    err = openai.APIError.__new__(openai.APIError)
    err.args = ("x",)
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)


def test_translate_fallback_to_generic_sdk_error():
    err = openai.OpenAIError("raw sdk err")
    result = _translate_openai_error(err)
    assert isinstance(result, RuntimeError)
    assert "SDKエラー" in str(result)
    assert "OpenAIError" in str(result)


def test_translate_includes_request_id_when_available():
    err = openai.BadRequestError.__new__(openai.BadRequestError)
    err.args = ("x",)
    err.request_id = "req_abc123"
    result = _translate_openai_error(err)
    assert "req_abc123" in str(result)


# ---------- _download_url ----------


def test_download_url_rejects_non_https():
    with pytest.raises(RuntimeError, match="URLスキーム"):
        _download_url("http://example.com/x.png")


def test_download_url_https_success_passes_timeout(monkeypatch):
    captured = {}

    class FakeResp:
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return b"data"

    def fake_urlopen(url, timeout=None):
        captured["url"] = url
        captured["timeout"] = timeout
        return FakeResp()

    import src.openai_client as mod

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)

    result = _download_url("https://example.com/x.png")
    assert result == b"data"
    assert captured["timeout"] == 60


def test_download_url_rejects_oversized_content_length(monkeypatch):
    import src.openai_client as mod

    class FakeResp:
        headers = {"Content-Length": str(mod.MAX_DOWNLOAD_BYTES + 1)}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return b""

    monkeypatch.setattr(
        mod.urllib.request, "urlopen", lambda url, timeout=None: FakeResp()
    )
    with pytest.raises(RuntimeError, match="上限"):
        _download_url("https://example.com/big.png")


def test_download_url_truncates_when_body_exceeds_limit(monkeypatch):
    import src.openai_client as mod

    class FakeResp:
        headers: dict[str, str] = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size=-1):
            return b"x" * (mod.MAX_DOWNLOAD_BYTES + 1)

    monkeypatch.setattr(
        mod.urllib.request, "urlopen", lambda url, timeout=None: FakeResp()
    )
    with pytest.raises(RuntimeError, match="上限"):
        _download_url("https://example.com/stream.png")


def test_download_url_wraps_urlerror(monkeypatch):
    import urllib.error

    import src.openai_client as mod

    def fake_urlopen(url, timeout=None):
        raise urllib.error.URLError("nope")

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="ダウンロードに失敗"):
        _download_url("https://example.com/x.png")


# ---------- _resolve_output_paths ----------


def test_resolve_output_paths_auto_tempdir():
    paths = _resolve_output_paths(None, 2, "png")
    assert len(paths) == 2
    assert all("openai_gen_image_" in str(p.parent) for p in paths)
    assert all(p.suffix == ".png" for p in paths)


def test_resolve_output_paths_absolute_required():
    with pytest.raises(ValueError, match="絶対パス"):
        _resolve_output_paths("relative.png", 1, "png")


# ---------- config 整合性 ----------


def test_supported_sizes_generate_contains_2048():
    assert "2048x2048" in SUPPORTED_SIZES_GENERATE


def test_supported_sizes_edit_excludes_2048():
    from src.config import SUPPORTED_SIZES_EDIT

    assert "2048x2048" not in SUPPORTED_SIZES_EDIT
