import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .config import (
    CODEX_COMMAND,
    CODEX_MODEL,
    CODEX_TIMEOUT_SECONDS,
    DEFAULT_BACKGROUND,
    DEFAULT_MODEL,
    DEFAULT_N,
    DEFAULT_OUTPUT_FORMAT,
    DEFAULT_QUALITY,
    DEFAULT_SIZE,
    SUPPORTED_SIZES_EDIT,
    SUPPORTED_SIZES_GENERATE,
)
from .openai_client import (
    _resolve_output_paths,
    _validate_common_params,
    _validate_image_path,
    _validate_prompt,
)

_CODEX_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "saved_paths": {
            "type": "array",
            "items": {"type": "string"},
        },
        "notes": {"type": "string"},
    },
    "required": ["saved_paths", "notes"],
}


def generate_image(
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
    """Codex CLI 経由でテキストから画像を生成する

    Args:
        prompt (str): 画像生成の指示
        size (str): 画像サイズ
        quality (str): 生成品質
        background (str): 背景指定
        output_format (str): 出力形式
        n (int): 生成枚数
        output_path (str | None): 保存先の絶対パス
        model (str): MCP互換のため受け取るモデル名

    Returns:
        list[Path]: 生成画像の保存先パス一覧

    """
    _validate_prompt(prompt)
    _validate_common_params(
        size, quality, background, output_format, n, SUPPORTED_SIZES_GENERATE
    )
    paths = _resolve_output_paths(output_path, n, output_format)
    codex_prompt = _build_generate_prompt(
        prompt=prompt,
        paths=paths,
        size=size,
        quality=quality,
        background=background,
        output_format=output_format,
        model=model,
    )
    return _run_codex(codex_prompt, paths)


def edit_image(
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
    """Codex CLI 経由で画像を編集する

    Args:
        prompt (str): 画像編集の指示
        image_paths (list[str]): 編集元または参照画像の絶対パス一覧
        size (str): 画像サイズ
        quality (str): 生成品質
        background (str): 背景指定
        output_format (str): 出力形式
        n (int): 生成枚数
        output_path (str | None): 保存先の絶対パス
        model (str): MCP互換のため受け取るモデル名
        mask_path (str | None): マスク画像の絶対パス

    Returns:
        list[Path]: 編集画像の保存先パス一覧

    """
    if not image_paths:
        raise ValueError("image_pathsには少なくとも1つの画像パスを指定してください。")

    _validate_prompt(prompt)
    _validate_common_params(
        size, quality, background, output_format, n, SUPPORTED_SIZES_EDIT
    )
    for path in image_paths:
        _validate_image_path(path)
    if mask_path is not None:
        _validate_image_path(mask_path)

    paths = _resolve_output_paths(output_path, n, output_format)
    codex_prompt = _build_edit_prompt(
        prompt=prompt,
        paths=paths,
        image_paths=image_paths,
        size=size,
        quality=quality,
        background=background,
        output_format=output_format,
        model=model,
        mask_path=mask_path,
    )
    attachments = [Path(path) for path in image_paths]
    if mask_path is not None:
        attachments.append(Path(mask_path))
    return _run_codex(codex_prompt, paths, attachments=attachments)


def _build_generate_prompt(
    *,
    prompt: str,
    paths: list[Path],
    size: str,
    quality: str,
    background: str,
    output_format: str,
    model: str,
) -> str:
    """Codex画像生成用の指示文を作成する

    Args:
        prompt (str): ユーザーから渡された画像生成指示
        paths (list[Path]): 保存先パス一覧
        size (str): 画像サイズ
        quality (str): 生成品質
        background (str): 背景指定
        output_format (str): 出力形式
        model (str): MCP呼び出し時のモデル名

    Returns:
        str: Codex CLI に渡す指示文

    """
    saved_paths = "\n".join(f"- {path}" for path in paths)
    return f"""Generate raster image asset(s) using Codex built-in image generation.

Hard requirements:
- Use only the built-in image_gen tool exposed to this Codex session.
- Do not call OpenAI Images API, this MCP server, or any external image API.
- Save the final generated image file(s) exactly at these absolute path(s):
{saved_paths}
- Create parent directories if needed.
- Return only JSON that matches the requested schema after the files exist.

Generation request:
- Prompt: {prompt}
- Size: {size}
- Quality intent: {quality}
- Background: {background}
- Output format: {output_format}
- Requested model label from MCP caller: {model}
"""


def _build_edit_prompt(
    *,
    prompt: str,
    paths: list[Path],
    image_paths: list[str],
    size: str,
    quality: str,
    background: str,
    output_format: str,
    model: str,
    mask_path: str | None,
) -> str:
    """Codex画像編集用の指示文を作成する

    Args:
        prompt (str): ユーザーから渡された画像編集指示
        paths (list[Path]): 保存先パス一覧
        image_paths (list[str]): 入力画像パス一覧
        size (str): 画像サイズ
        quality (str): 生成品質
        background (str): 背景指定
        output_format (str): 出力形式
        model (str): MCP呼び出し時のモデル名
        mask_path (str | None): マスク画像パス

    Returns:
        str: Codex CLI に渡す指示文

    """
    saved_paths = "\n".join(f"- {path}" for path in paths)
    inputs = "\n".join(f"- {path}" for path in image_paths)
    mask = mask_path or "not provided"
    return f"""Edit raster image asset(s) using Codex built-in image generation.

Hard requirements:
- Use only the built-in image_gen tool exposed to this Codex session.
- Do not call OpenAI Images API, this MCP server, or any external image API.
- Treat the attached file(s) as the source/reference image(s).
- If a mask image is attached, use it as the edit mask as closely as the built-in tool allows.
- Save the final edited image file(s) exactly at these absolute path(s):
{saved_paths}
- Create parent directories if needed.
- Return only JSON that matches the requested schema after the files exist.

Edit request:
- Prompt: {prompt}
- Source/reference path(s):
{inputs}
- Mask path: {mask}
- Size: {size}
- Quality intent: {quality}
- Background: {background}
- Output format: {output_format}
- Requested model label from MCP caller: {model}
"""


def _run_codex(
    prompt: str,
    expected_paths: list[Path],
    *,
    attachments: list[Path] | None = None,
) -> list[Path]:
    """Codex CLI を実行して生成結果を検証する

    Args:
        prompt (str): Codex CLI に渡す指示文
        expected_paths (list[Path]): 作成されるべき画像パス一覧
        attachments (list[Path] | None): Codex CLI に添付する入力画像一覧

    Returns:
        list[Path]: 検証済みの生成画像パス一覧

    """
    with tempfile.TemporaryDirectory(prefix="openai_gen_image_codex_") as tmp:
        tmp_dir = Path(tmp)
        schema_path = tmp_dir / "schema.json"
        message_path = tmp_dir / "last_message.json"
        schema_path.write_text(json.dumps(_CODEX_OUTPUT_SCHEMA), encoding="utf-8")

        command = _build_codex_command(
            prompt=prompt,
            schema_path=schema_path,
            message_path=message_path,
            workdir=_select_workdir(expected_paths),
            attachments=attachments or [],
        )
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=CODEX_TIMEOUT_SECONDS,
            )
        except FileNotFoundError as e:
            raise RuntimeError(f"Codexコマンドが見つかりません: {CODEX_COMMAND}") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"Codex画像生成がタイムアウトしました ({CODEX_TIMEOUT_SECONDS}秒)"
            ) from e

        if completed.returncode != 0:
            raise RuntimeError(
                "Codex画像生成に失敗しました "
                f"(exit={completed.returncode})\nstdout:\n{completed.stdout}\n"
                f"stderr:\n{completed.stderr}"
            )

        if not message_path.exists():
            raise RuntimeError("Codexが最終JSONレスポンスを書き出しませんでした。")
        _validate_codex_result(message_path, expected_paths)
        return [path.resolve() for path in expected_paths]


def _build_codex_command(
    *,
    prompt: str,
    schema_path: Path,
    message_path: Path,
    workdir: Path,
    attachments: list[Path],
) -> list[str]:
    """Codex CLI の実行コマンド配列を作成する

    Args:
        prompt (str): Codex CLI に渡す指示文
        schema_path (Path): JSON Schema ファイルパス
        message_path (Path): Codex最終応答の出力先パス
        workdir (Path): Codex CLI の作業ディレクトリ
        attachments (list[Path]): 添付画像パス一覧

    Returns:
        list[str]: subprocess に渡すコマンド配列

    """
    command = [
        CODEX_COMMAND,
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "-C",
        str(workdir),
        "-s",
        "workspace-write",
        "--output-schema",
        str(schema_path),
        "--output-last-message",
        str(message_path),
    ]
    if CODEX_MODEL:
        command.extend(["--model", CODEX_MODEL])
    for attachment in attachments:
        command.extend(["--image", str(attachment)])
    command.append(prompt)
    return command


def _select_workdir(paths: list[Path]) -> Path:
    """保存先パスからCodex CLIの作業ディレクトリを選ぶ

    Args:
        paths (list[Path]): 生成画像の保存先パス一覧

    Returns:
        Path: Codex CLI の作業ディレクトリ

    """
    if not paths:
        return Path.cwd()
    parents = {path.parent for path in paths}
    if len(parents) == 1:
        return next(iter(parents))
    return Path.cwd()


def _validate_codex_result(message_path: Path, expected_paths: list[Path]) -> None:
    """Codex CLI の最終応答と生成ファイルを検証する

    Args:
        message_path (Path): Codex最終応答のJSONファイルパス
        expected_paths (list[Path]): 存在確認する画像パス一覧

    """
    try:
        result = json.loads(message_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RuntimeError(
            f"Codexの最終応答がJSONではありません: {message_path}"
        ) from e

    saved_paths = result.get("saved_paths")
    if not isinstance(saved_paths, list):
        raise RuntimeError("Codexの最終応答に saved_paths 配列がありません。")

    notes = result.get("notes")
    if not isinstance(notes, str):
        raise RuntimeError("Codexの最終応答に notes 文字列がありません。")

    if not all(isinstance(path, str) for path in saved_paths):
        raise RuntimeError(
            "Codexの最終応答の saved_paths は文字列配列である必要があります。"
        )

    expected_resolved = [path.resolve() for path in expected_paths]
    saved_resolved = [Path(path).resolve() for path in saved_paths]
    if saved_resolved != expected_resolved:
        raise RuntimeError(
            "Codexの保存先応答が要求パスと一致しません "
            f"(expected={expected_resolved}, saved={saved_resolved})"
        )

    missing = [path for path in expected_paths if not path.exists()]
    if missing:
        raise RuntimeError(
            "Codexが要求された画像ファイルを作成しませんでした: "
            + ", ".join(str(path) for path in missing)
        )
