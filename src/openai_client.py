import base64
import binascii
import logging
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

import openai
from openai import OpenAI

from .config import (
    DEFAULT_BACKGROUND,
    DEFAULT_MODEL,
    DEFAULT_N,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_OUTPUT_PREFIX,
    DEFAULT_QUALITY,
    DEFAULT_SIZE,
    FORMAT_TO_EXT,
    IMAGE_MIME_TYPES,
    MAX_DOWNLOAD_BYTES,
    MAX_INPUT_IMAGE_BYTES,
    MAX_N,
    MAX_PROMPT_CHARS,
    MIN_N,
    OPENAI_API_KEY,
    SUPPORTED_BACKGROUNDS,
    SUPPORTED_FORMATS,
    SUPPORTED_QUALITIES,
    SUPPORTED_SIZES_EDIT,
    SUPPORTED_SIZES_GENERATE,
)

logger = logging.getLogger(__name__)

_DOWNLOAD_TIMEOUT_SECONDS = 60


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
    size: str = DEFAULT_SIZE,
    quality: str = DEFAULT_QUALITY,
    background: str = DEFAULT_BACKGROUND,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    n: int = DEFAULT_N,
    output_path: str | None = None,
    model: str = DEFAULT_MODEL,
) -> list[Path]:
    """Generate images from a text prompt using the OpenAI Images API.

    デフォルトモデルは ``gpt-image-2``。``model`` 引数で他モデル（例: ``gpt-image-1``）
    に切り替え可能。``output_path`` を指定しない場合は OS の一時ディレクトリに保存する。
    既存ファイルがある場合は上書きされる。
    """
    _validate_prompt(prompt)
    _validate_common_params(
        size, quality, background, output_format, n, SUPPORTED_SIZES_GENERATE
    )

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
        raise _translate_openai_error(e) from e

    return _save_response_images(response, output_path, output_format, n)


def edit_image(
    client: OpenAI,
    prompt: str,
    image_paths: list[str],
    *,
    size: str = DEFAULT_SIZE,
    quality: str = DEFAULT_QUALITY,
    background: str = DEFAULT_BACKGROUND,
    output_format: str = DEFAULT_OUTPUT_FORMAT,
    n: int = DEFAULT_N,
    output_path: str | None = None,
    model: str = DEFAULT_MODEL,
    mask_path: str | None = None,
) -> list[Path]:
    """Edit images using a text prompt and one or more input images.

    ``image_paths`` と ``mask_path`` のファイルは本関数内で open / close される。
    既存ファイルがある場合は上書きされる。
    """
    if not image_paths:
        raise ValueError("image_pathsには少なくとも1つの画像パスを指定してください。")

    _validate_prompt(prompt)
    _validate_common_params(
        size, quality, background, output_format, n, SUPPORTED_SIZES_EDIT
    )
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

    with ExitStack() as stack:
        image_files = [stack.enter_context(open(p, "rb")) for p in image_paths]
        kwargs["image"] = image_files if len(image_files) > 1 else image_files[0]
        if mask_path is not None:
            kwargs["mask"] = stack.enter_context(open(mask_path, "rb"))

        try:
            response = client.images.edit(**kwargs)
        except openai.OpenAIError as e:
            raise _translate_openai_error(e) from e

    return _save_response_images(response, output_path, output_format, n)


def _validate_prompt(prompt: str) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("promptは空でない文字列を指定してください。")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(
            f"promptが長すぎます (上限{MAX_PROMPT_CHARS}文字): {len(prompt)}文字"
        )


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
    size: str,
    quality: str,
    background: str,
    output_format: str,
    n: int,
    allowed_sizes: Iterable[str],
) -> None:
    allowed = set(allowed_sizes)
    if size not in allowed:
        raise ValueError(
            f"sizeは{sorted(allowed)}のいずれかを指定してください: {size!r}"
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
    if background == "transparent" and output_format == "jpeg":
        raise ValueError(
            "background='transparent' は output_format='png' または 'webp' と"
            "のみ併用可能です。"
        )
    if not isinstance(n, int) or isinstance(n, bool) or n < MIN_N or n > MAX_N:
        raise ValueError(f"nは{MIN_N}〜{MAX_N}の整数を指定してください: {n!r}")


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

    parent = base.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RuntimeError(
            f"出力ディレクトリの作成に失敗しました: {parent} ({e})"
        ) from e

    if n == 1:
        if base.suffix.lower() != ext:
            base = base.with_suffix(ext)
        return [base]

    stem = base.stem
    return [parent / f"{stem}_{i + 1}{ext}" for i in range(n)]


def _save_response_images(
    response: Any, output_path: str | None, output_format: str, n: int
) -> list[Path]:
    if not hasattr(response, "data"):
        raise RuntimeError(
            f"OpenAI SDKレスポンス形式が想定外です (data属性なし): "
            f"type={type(response).__name__}"
        )
    data = response.data or []
    if not data:
        raise RuntimeError(
            "OpenAI APIが画像データを返しませんでした。プロンプトまたはパラメータを"
            "見直してください。"
        )
    if len(data) != n:
        raise RuntimeError(
            "OpenAI APIが返した画像数がリクエスト数と一致しませんでした "
            f"(requested={n}, received={len(data)})。"
        )

    paths = _resolve_output_paths(output_path, n, output_format)
    saved: list[Path] = []
    for item, path in zip(data, paths, strict=True):
        image_bytes = _extract_image_bytes(item)
        try:
            path.write_bytes(image_bytes)
        except OSError as e:
            raise RuntimeError(
                f"画像保存に失敗しました: {path} ({e}) 保存済み: {saved}"
            ) from e
        saved.append(path.resolve())
    return saved


def _extract_image_bytes(item: Any) -> bytes:
    b64 = getattr(item, "b64_json", None)
    url = getattr(item, "url", None)
    if b64:
        try:
            return base64.b64decode(b64)
        except (binascii.Error, ValueError) as e:
            raise RuntimeError(
                f"OpenAIレスポンスのbase64デコードに失敗しました: {e}"
            ) from e
    if url:
        logger.warning(
            "OpenAIレスポンスにb64_jsonが含まれずURLダウンロードにフォールバックします"
        )
        return _download_url(url)
    raise RuntimeError("OpenAIレスポンスにb64_jsonもurlも含まれていませんでした。")


def _download_url(url: str) -> bytes:
    scheme = urllib.parse.urlparse(url).scheme
    if scheme != "https":
        raise RuntimeError(
            f"OpenAIレスポンスのURLスキームが想定外です (https必須): {scheme!r}"
        )
    try:
        with urllib.request.urlopen(  # noqa: S310 - scheme validated above
            url, timeout=_DOWNLOAD_TIMEOUT_SECONDS
        ) as resp:
            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    declared = None
                if declared is not None and declared > MAX_DOWNLOAD_BYTES:
                    raise RuntimeError(
                        f"ダウンロードサイズが上限を超えています "
                        f"(Content-Length={declared}, 上限={MAX_DOWNLOAD_BYTES})"
                    )
            buf = resp.read(MAX_DOWNLOAD_BYTES + 1)
            if len(buf) > MAX_DOWNLOAD_BYTES:
                raise RuntimeError(
                    f"ダウンロードサイズが上限({MAX_DOWNLOAD_BYTES}バイト)を"
                    "超えたため中断しました。"
                )
            return buf
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(
            f"OpenAI画像URLのダウンロードに失敗しました (再試行可能): {e}"
        ) from e


def _translate_openai_error(e: openai.OpenAIError) -> Exception:
    request_id = getattr(e, "request_id", None)
    suffix = f" [request_id={request_id}]" if request_id else ""
    type_name = type(e).__name__

    if isinstance(e, openai.BadRequestError):
        return ValueError(
            f"OpenAIがリクエストを拒否しました (プロンプト方針違反または"
            f"パラメータ不正の可能性) [{type_name}]{suffix}: {e}"
        )
    if isinstance(e, openai.AuthenticationError):
        return RuntimeError(
            f"OpenAI認証エラー: APIキーを確認してください [{type_name}]{suffix}: {e}"
        )
    if isinstance(e, openai.PermissionDeniedError):
        return RuntimeError(
            f"OpenAI権限エラー: 課金設定またはモデルへのアクセス権限を"
            f"確認してください [{type_name}]{suffix}: {e}"
        )
    if isinstance(e, openai.RateLimitError):
        return RuntimeError(
            f"OpenAIレート制限に達しました。しばらく待って再試行してください "
            f"[{type_name}]{suffix}: {e}"
        )
    if isinstance(e, openai.APITimeoutError | openai.APIConnectionError):
        return RuntimeError(
            f"OpenAIへのネットワーク接続に失敗しました (再試行可能) "
            f"[{type_name}]{suffix}: {e}"
        )
    if isinstance(e, openai.APIError):
        return RuntimeError(
            f"OpenAI APIエラー (再試行可能性があります。HTTPステータスを確認して"
            f"ください) [{type_name}]{suffix}: {e}"
        )
    logger.warning("未知のOpenAIErrorサブクラスを受信: %s", type_name)
    return RuntimeError(f"OpenAI SDKエラー [{type_name}]{suffix}: {e}")
