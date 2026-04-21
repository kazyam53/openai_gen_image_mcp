import logging
from pathlib import Path
from typing import Annotated

from mcp.server.fastmcp import FastMCP, Image
from mcp.types import TextContent
from openai import OpenAI

from .config import DEFAULT_MODEL, RECOMMENDED_MODELS
from .openai_client import create_client
from .openai_client import edit_image as _edit_image
from .openai_client import generate_image as _generate_image

logger = logging.getLogger(__name__)

mcp = FastMCP(name="openai-gen-image")

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = create_client()
    return _client


def _build_response(paths: list[Path]) -> list[Image | TextContent]:
    blocks: list[Image | TextContent] = [Image(path=str(p)) for p in paths]
    summary = "\n".join(f"- {p}" for p in paths)
    blocks.append(TextContent(type="text", text=f"生成画像を保存しました:\n{summary}"))
    return blocks


@mcp.tool(structured_output=False)
def generate_image(
    prompt: Annotated[str, "画像生成の指示テキスト（英語推奨、詳細な描写が有効）"],
    size: Annotated[
        str,
        "画像サイズ。'1024x1024' / '1536x1024' / '1024x1536' / '2048x2048' / 'auto'",
    ] = "auto",
    quality: Annotated[
        str,
        "品質。'low' / 'medium' / 'high' / 'auto'。highは生成時間とコストが増加。",
    ] = "high",
    background: Annotated[
        str,
        "背景。'opaque' / 'transparent' / 'auto'。transparentはpng/webpのみ有効。",
    ] = "auto",
    output_format: Annotated[str, "出力形式。'png' / 'jpeg' / 'webp'"] = "png",
    n: Annotated[int, "生成する画像枚数 (1〜10)"] = 1,
    output_path: Annotated[
        str | None,
        "保存先の絶対パス。省略時は一時ディレクトリに自動保存。n>1の場合は"
        "{stem}_{i}.{ext}として連番で保存。",
    ] = None,
    model: Annotated[
        str,
        f"使用モデル。推奨: {', '.join(RECOMMENDED_MODELS)}",
    ] = DEFAULT_MODEL,
) -> list[Image | TextContent]:
    """OpenAI gpt-image-2でテキストから画像を生成します。

    戻り値は生成画像のImageコンテンツブロックと、保存先パス一覧のテキストです。
    Claude Codeでは画像が即時プレビューされます。
    """
    try:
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
        return _build_response(paths)
    except Exception:
        logger.exception("generate_imageエラー")
        raise


@mcp.tool(structured_output=False)
def edit_image(
    prompt: Annotated[str, "画像編集の指示テキスト（英語推奨）"],
    image_paths: Annotated[
        list[str],
        "編集元の画像ファイルの絶対パス一覧 (.png/.jpg/.jpeg/.webp, 各25MB以下)。"
        "gpt-image-2は複数画像を合成/参照した編集が可能。",
    ],
    size: Annotated[
        str,
        "画像サイズ。'1024x1024' / '1536x1024' / '1024x1536' / '2048x2048' / 'auto'",
    ] = "auto",
    quality: Annotated[
        str,
        "品質。'low' / 'medium' / 'high' / 'auto'",
    ] = "high",
    background: Annotated[
        str,
        "背景。'opaque' / 'transparent' / 'auto'",
    ] = "auto",
    output_format: Annotated[str, "出力形式。'png' / 'jpeg' / 'webp'"] = "png",
    n: Annotated[int, "生成する画像枚数 (1〜10)"] = 1,
    output_path: Annotated[
        str | None,
        "保存先の絶対パス。省略時は一時ディレクトリに自動保存。",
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
    """OpenAI gpt-image-2でテキスト指示と入力画像から画像を編集/合成します。

    入力画像を参考にしたバリエーション生成、インペインティング（マスク指定）、
    複数画像の合成などが可能です。
    """
    try:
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
        return _build_response(paths)
    except Exception:
        logger.exception("edit_imageエラー")
        raise


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
