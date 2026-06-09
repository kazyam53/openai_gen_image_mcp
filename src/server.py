import logging
from pathlib import Path
from typing import Annotated

import openai
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import TextContent
from openai import OpenAI

from .config import (
    DEFAULT_BACKGROUND,
    DEFAULT_MODEL,
    DEFAULT_N,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_QUALITY,
    DEFAULT_SIZE,
    MAX_N,
    MIN_N,
    RECOMMENDED_MODELS,
    SUPPORTED_BACKGROUNDS,
    SUPPORTED_FORMATS,
    SUPPORTED_QUALITIES,
    SUPPORTED_SIZES_EDIT,
    SUPPORTED_SIZES_GENERATE,
    IMAGE_BACKEND,
)
from . import codex_client
from .openai_client import create_client
from .openai_client import edit_image as _edit_image
from .openai_client import generate_image as _generate_image

logger = logging.getLogger(__name__)

mcp = FastMCP(name="openai-gen-image")

_client: OpenAI | None = None

_SUPPORTED_BACKENDS = frozenset({"openai", "codex"})


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = create_client()
    return _client


def _validate_backend() -> str:
    """画像生成バックエンド設定を検証する

    Returns:
        str: 検証済みのバックエンド名

    """
    if IMAGE_BACKEND not in _SUPPORTED_BACKENDS:
        raise RuntimeError(
            "OPENAI_GEN_IMAGE_BACKEND は "
            f"{sorted(_SUPPORTED_BACKENDS)} のいずれかを指定してください: "
            f"{IMAGE_BACKEND!r}"
        )
    return IMAGE_BACKEND


def _reset_client_cache() -> None:
    """認証エラー等でクライアント再初期化が必要になった場合に呼び出す。"""
    global _client
    _client = None


def _build_response(paths: list[Path], output_format: str) -> list[Image | TextContent]:
    blocks: list[Image | TextContent] = []
    fmt = "jpeg" if output_format == "jpeg" else output_format
    for p in paths:
        try:
            data = p.read_bytes()
        except OSError:
            logger.warning("生成画像を読み込めませんでした: %s", p)
            continue
        blocks.append(Image(data=data, format=fmt))
    summary = "\n".join(f"- {p}" for p in paths)
    blocks.append(TextContent(type="text", text=f"生成画像を保存しました:\n{summary}"))
    return blocks


def _handle_exception(exc: BaseException) -> None:
    cause = exc.__cause__
    if isinstance(cause, openai.AuthenticationError):
        _reset_client_cache()


_SIZES_GEN_STR = " / ".join(f"'{s}'" for s in sorted(SUPPORTED_SIZES_GENERATE))
_SIZES_EDIT_STR = " / ".join(f"'{s}'" for s in sorted(SUPPORTED_SIZES_EDIT))
_QUALITIES_STR = " / ".join(f"'{q}'" for q in sorted(SUPPORTED_QUALITIES))
_BACKGROUNDS_STR = " / ".join(f"'{b}'" for b in sorted(SUPPORTED_BACKGROUNDS))
_FORMATS_STR = " / ".join(f"'{f}'" for f in sorted(SUPPORTED_FORMATS))


@mcp.tool(structured_output=False)
def generate_image(
    prompt: Annotated[str, "画像生成の指示テキスト（英語推奨、詳細な描写が有効）"],
    size: Annotated[str, f"画像サイズ。{_SIZES_GEN_STR}"] = DEFAULT_SIZE,
    quality: Annotated[
        str,
        f"品質。{_QUALITIES_STR}。highは生成時間とコストが増加。",
    ] = DEFAULT_QUALITY,
    background: Annotated[
        str,
        f"背景。{_BACKGROUNDS_STR}。transparentはpng/webpのみ有効。",
    ] = DEFAULT_BACKGROUND,
    output_format: Annotated[str, f"出力形式。{_FORMATS_STR}"] = DEFAULT_OUTPUT_FORMAT,
    n: Annotated[int, f"生成する画像枚数 ({MIN_N}〜{MAX_N})"] = DEFAULT_N,
    output_path: Annotated[
        str | None,
        "保存先の絶対パス。省略時は OS の一時ディレクトリに自動保存（自動削除されない）。"
        "n>1の場合は {stem}_{i}.{output_formatに対応する拡張子} として連番で保存。"
        "既存ファイルは上書きされる。",
    ] = None,
    model: Annotated[
        str,
        f"使用モデル。推奨: {', '.join(RECOMMENDED_MODELS)}",
    ] = DEFAULT_MODEL,
) -> list[Image | TextContent]:
    """設定済みバックエンドでテキストから画像を生成します。

    ``OPENAI_GEN_IMAGE_BACKEND=openai`` では OpenAI Images API を使用し、
    ``codex`` では Codex CLI 経由で生成します。戻り値は生成画像の Image
    コンテンツブロックと、保存先パス一覧の TextContent です。
    """
    try:
        if _validate_backend() == "codex":
            paths = codex_client.generate_image(
                prompt=prompt,
                size=size,
                quality=quality,
                background=background,
                output_format=output_format,
                n=n,
                output_path=output_path,
                model=model,
            )
        else:
            client = _get_client()
            paths = _generate_image(
                client,
                prompt=prompt,
                size=size,
                quality=quality,
                background=background,
                output_format=output_format,
                n=n,
                output_path=output_path,
                model=model,
            )
        return _build_response(paths, output_format)
    except Exception as e:
        _handle_exception(e)
        raise


@mcp.tool(structured_output=False)
def edit_image(
    prompt: Annotated[str, "画像編集の指示テキスト（英語推奨）"],
    image_paths: Annotated[
        list[str],
        "編集元の画像ファイルの絶対パス一覧 (.png/.jpg/.jpeg/.webp, 各25MB以下)。"
        "複数指定で合成・参照可能。",
    ],
    size: Annotated[str, f"画像サイズ。{_SIZES_EDIT_STR}"] = DEFAULT_SIZE,
    quality: Annotated[str, f"品質。{_QUALITIES_STR}"] = DEFAULT_QUALITY,
    background: Annotated[str, f"背景。{_BACKGROUNDS_STR}"] = DEFAULT_BACKGROUND,
    output_format: Annotated[str, f"出力形式。{_FORMATS_STR}"] = DEFAULT_OUTPUT_FORMAT,
    n: Annotated[int, f"生成する画像枚数 ({MIN_N}〜{MAX_N})"] = DEFAULT_N,
    output_path: Annotated[
        str | None,
        "保存先の絶対パス。省略時は OS の一時ディレクトリに自動保存（自動削除されない）。"
        "n>1の場合は {stem}_{i}.{output_formatに対応する拡張子} として連番で保存。"
        "既存ファイルは上書きされる。",
    ] = None,
    mask_path: Annotated[
        str | None,
        "マスク画像の絶対パス。透明な領域のみが編集対象になる。未指定時は全領域が対象。",
    ] = None,
    model: Annotated[
        str,
        f"使用モデル。推奨: {', '.join(RECOMMENDED_MODELS)}",
    ] = DEFAULT_MODEL,
) -> list[Image | TextContent]:
    """設定済みバックエンドで画像を編集/合成します。

    ``OPENAI_GEN_IMAGE_BACKEND=openai`` では OpenAI Images API を使用し、
    ``codex`` では Codex CLI 経由で編集します。入力画像を参考にした
    バリエーション生成、インペインティング（マスク指定）、複数画像の合成などが可能です。
    """
    try:
        if _validate_backend() == "codex":
            paths = codex_client.edit_image(
                prompt=prompt,
                image_paths=image_paths,
                size=size,
                quality=quality,
                background=background,
                output_format=output_format,
                n=n,
                output_path=output_path,
                model=model,
                mask_path=mask_path,
            )
        else:
            client = _get_client()
            paths = _edit_image(
                client,
                prompt=prompt,
                image_paths=image_paths,
                size=size,
                quality=quality,
                background=background,
                output_format=output_format,
                n=n,
                output_path=output_path,
                model=model,
                mask_path=mask_path,
            )
        return _build_response(paths, output_format)
    except Exception as e:
        _handle_exception(e)
        raise


def main():
    try:
        backend = _validate_backend()
        if backend == "openai":
            _get_client()
    except RuntimeError as e:
        logger.error("openai-gen-image-mcp 起動失敗: %s", e)
        raise SystemExit(1) from e
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
