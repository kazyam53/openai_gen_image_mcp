import base64
import logging
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import openai
from openai import OpenAI

from .config import (
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_PREFIX,
    FORMAT_TO_EXT,
    IMAGE_MIME_TYPES,
    MAX_INPUT_IMAGE_BYTES,
    OPENAI_API_KEY,
    SUPPORTED_BACKGROUNDS,
    SUPPORTED_FORMATS,
    SUPPORTED_QUALITIES,
    SUPPORTED_SIZES,
)

logger = logging.getLogger(__name__)


def create_client() -> OpenAI:
    """Create an OpenAI client from the OPENAI_API_KEY environment variable."""
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEYが設定されていません。"
            ".env ファイルまたは環境変数で OPENAI_API_KEY を設定してください。"
        )
    return OpenAI(api_key=OPENAI_API_KEY)


def generate_image(
    client: OpenAI,
    prompt: str,
    *,
    size: str = "auto",
    quality: str = "high",
    background: str = "auto",
    output_format: str = "png",
    n: int = 1,
    output_path: str | None = None,
    model: str = DEFAULT_MODEL,
) -> list[Path]:
    """Generate images from a text prompt using OpenAI gpt-image-2.

    Returns a list of absolute paths to the saved image files.
    """
    _validate_common_params(size, quality, background, output_format, n)

    kwargs = _build_image_kwargs(
        model=model,
        prompt=prompt,
        size=size,
        quality=quality,
        background=background,
        output_format=output_format,
        n=n,
    )

    try:
        response = client.images.generate(**kwargs)
    except openai.OpenAIError as e:
        logger.exception("OpenAI画像生成エラー")
        raise _translate_openai_error(e) from e

    return _save_response_images(response, output_path, output_format, n)


def edit_image(
    client: OpenAI,
    prompt: str,
    image_paths: list[str],
    *,
    size: str = "auto",
    quality: str = "high",
    background: str = "auto",
    output_format: str = "png",
    n: int = 1,
    output_path: str | None = None,
    model: str = DEFAULT_MODEL,
    mask_path: str | None = None,
) -> list[Path]:
    """Edit images using a text prompt and one or more input images.

    Returns a list of absolute paths to the saved image files.
    """
    if not image_paths:
        raise ValueError("image_pathsには少なくとも1つの画像パスを指定してください。")

    _validate_common_params(size, quality, background, output_format, n)
    for p in image_paths:
        _validate_image_path(p)
    if mask_path is not None:
        _validate_image_path(mask_path)

    kwargs = _build_image_kwargs(
        model=model,
        prompt=prompt,
        size=size,
        quality=quality,
        background=background,
        output_format=output_format,
        n=n,
    )

    opened_files: list[Any] = []
    try:
        image_files = [open(p, "rb") for p in image_paths]
        opened_files.extend(image_files)
        kwargs["image"] = image_files if len(image_files) > 1 else image_files[0]

        if mask_path is not None:
            mask_file = open(mask_path, "rb")
            opened_files.append(mask_file)
            kwargs["mask"] = mask_file

        try:
            response = client.images.edit(**kwargs)
        except openai.OpenAIError as e:
            logger.exception("OpenAI画像編集エラー")
            raise _translate_openai_error(e) from e
    finally:
        for f in opened_files:
            try:
                f.close()
            except Exception:
                logger.debug("ファイルクローズ失敗 (無視)", exc_info=True)

    return _save_response_images(response, output_path, output_format, n)


def _build_image_kwargs(
    *,
    model: str,
    prompt: str,
    size: str,
    quality: str,
    background: str,
    output_format: str,
    n: int,
) -> dict[str, Any]:
    return {
        "model": model,
        "prompt": prompt,
        "n": n,
        "size": size,
        "quality": quality,
        "background": background,
        "output_format": output_format,
    }


def _validate_common_params(
    size: str, quality: str, background: str, output_format: str, n: int
) -> None:
    if size not in SUPPORTED_SIZES:
        raise ValueError(
            f"sizeは{sorted(SUPPORTED_SIZES)}のいずれかを指定してください: {size!r}"
        )
    if quality not in SUPPORTED_QUALITIES:
        raise ValueError(
            f"qualityは{sorted(SUPPORTED_QUALITIES)}のいずれかを指定してください: "
            f"{quality!r}"
        )
    if background not in SUPPORTED_BACKGROUNDS:
        raise ValueError(
            f"backgroundは{sorted(SUPPORTED_BACKGROUNDS)}のいずれかを指定してください: "
            f"{background!r}"
        )
    if output_format not in SUPPORTED_FORMATS:
        raise ValueError(
            f"output_formatは{sorted(SUPPORTED_FORMATS)}のいずれかを指定してください: "
            f"{output_format!r}"
        )
    if not isinstance(n, int) or n < 1 or n > 10:
        raise ValueError(f"nは1〜10の整数を指定してください: {n!r}")


def _validate_image_path(path: str) -> None:
    p = Path(path)
    if not p.is_absolute():
        raise ValueError(f"画像パスは絶対パスで指定してください: {path!r}")
    if not p.exists():
        raise FileNotFoundError(f"画像ファイルが見つかりません: {path!r}")
    ext = p.suffix.lower()
    if ext not in IMAGE_MIME_TYPES:
        raise ValueError(
            f"未対応の画像形式です (対応: {sorted(IMAGE_MIME_TYPES)}): {path!r}"
        )
    size = p.stat().st_size
    if size > MAX_INPUT_IMAGE_BYTES:
        raise ValueError(
            f"画像サイズが上限({MAX_INPUT_IMAGE_BYTES}バイト)を超えています: "
            f"{size}バイト ({path!r})"
        )


def _resolve_output_paths(
    output_path: str | None, n: int, output_format: str
) -> list[Path]:
    ext = FORMAT_TO_EXT.get(output_format, ".png")

    if output_path is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix=DEFAULT_OUTPUT_PREFIX))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return [tmp_dir / f"generated_{timestamp}_{i + 1}{ext}" for i in range(n)]

    base = Path(output_path)
    if not base.is_absolute():
        raise ValueError(f"output_pathは絶対パスで指定してください: {output_path!r}")

    if n == 1:
        base.parent.mkdir(parents=True, exist_ok=True)
        return [base]

    parent = base.parent
    parent.mkdir(parents=True, exist_ok=True)
    stem = base.stem
    return [parent / f"{stem}_{i + 1}{ext}" for i in range(n)]


def _save_response_images(
    response: Any, output_path: str | None, output_format: str, n: int
) -> list[Path]:
    data = getattr(response, "data", None) or []
    if not data:
        raise RuntimeError(
            "OpenAI APIが画像データを返しませんでした。プロンプトまたはパラメータを"
            "見直してください。"
        )

    paths = _resolve_output_paths(output_path, len(data), output_format)
    saved: list[Path] = []
    for item, path in zip(data, paths, strict=False):
        b64 = getattr(item, "b64_json", None)
        url = getattr(item, "url", None)
        if b64:
            image_bytes = base64.b64decode(b64)
        elif url:
            image_bytes = _download_url(url)
        else:
            raise RuntimeError(
                "OpenAIレスポンスにb64_jsonもurlも含まれていませんでした。"
            )
        path.write_bytes(image_bytes)
        saved.append(path.resolve())
    return saved


_DOWNLOAD_TIMEOUT_SECONDS = 60


def _download_url(url: str) -> bytes:
    scheme = urllib.parse.urlparse(url).scheme
    if scheme != "https":
        raise RuntimeError(
            f"OpenAIレスポンスのURLスキームが想定外です (https必須): {scheme!r}"
        )
    with urllib.request.urlopen(  # noqa: S310 - scheme validated above
        url, timeout=_DOWNLOAD_TIMEOUT_SECONDS
    ) as resp:
        return resp.read()


def _translate_openai_error(e: openai.OpenAIError) -> Exception:
    if isinstance(e, openai.BadRequestError):
        return ValueError(
            "OpenAIがリクエストを拒否しました (プロンプト方針違反またはパラメータ不正の"
            f"可能性): {e}"
        )
    if isinstance(e, openai.AuthenticationError):
        return RuntimeError(f"OpenAI認証エラー: APIキーを確認してください: {e}")
    if isinstance(e, openai.PermissionDeniedError):
        return RuntimeError(
            f"OpenAI権限エラー: 課金設定またはモデルへのアクセス権限を確認してください: {e}"
        )
    if isinstance(e, openai.RateLimitError):
        return RuntimeError(
            f"OpenAIレート制限に達しました。しばらく待って再試行してください: {e}"
        )
    if isinstance(e, openai.APITimeoutError | openai.APIConnectionError):
        return RuntimeError(
            f"OpenAIへのネットワーク接続に失敗しました (再試行可能): {e}"
        )
    if isinstance(e, openai.APIError):
        return RuntimeError(f"OpenAI APIエラー (再試行可能な可能性あり): {e}")
    return RuntimeError(f"OpenAI SDKエラー: {e}")
