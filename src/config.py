import os

from dotenv import load_dotenv

load_dotenv()


def _get_int_env(name: str, default: int) -> int:
    """環境変数から整数値を取得する

    Args:
        name (str): 環境変数名
        default (int): 環境変数が未設定の場合のデフォルト値

    Returns:
        int: パース済みの整数値

    """
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as e:
        raise RuntimeError(f"{name} は整数で指定してください: {raw_value!r}") from e


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

IMAGE_BACKEND = os.getenv("OPENAI_GEN_IMAGE_BACKEND", "openai").strip().lower()

CODEX_COMMAND = os.getenv("OPENAI_GEN_IMAGE_CODEX_COMMAND", "codex")
CODEX_MODEL = os.getenv("OPENAI_GEN_IMAGE_CODEX_MODEL")
CODEX_TIMEOUT_SECONDS = _get_int_env("OPENAI_GEN_IMAGE_CODEX_TIMEOUT_SECONDS", 900)

DEFAULT_MODEL = "gpt-image-2"

RECOMMENDED_MODELS = (
    "gpt-image-2",
    "gpt-image-1",
)

SUPPORTED_SIZES_GENERATE = frozenset(
    {
        "1024x1024",
        "1536x1024",
        "1024x1536",
        "2048x2048",
        "auto",
    }
)

SUPPORTED_SIZES_EDIT = frozenset(
    {
        "1024x1024",
        "1536x1024",
        "1024x1536",
        "auto",
    }
)

SUPPORTED_QUALITIES = frozenset({"low", "medium", "high", "auto"})

SUPPORTED_BACKGROUNDS = frozenset({"opaque", "transparent", "auto"})

SUPPORTED_FORMATS = frozenset({"png", "jpeg", "webp"})

IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

FORMAT_TO_EXT = {
    "png": ".png",
    "jpeg": ".jpg",
    "webp": ".webp",
}

DEFAULT_SIZE = "auto"
DEFAULT_QUALITY = "high"
DEFAULT_BACKGROUND = "auto"
DEFAULT_OUTPUT_FORMAT = "png"
DEFAULT_N = 1

MIN_N = 1
MAX_N = 10
MAX_PROMPT_CHARS = 32000

MAX_INPUT_IMAGE_BYTES = 25 * 1024 * 1024

MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024

DEFAULT_OUTPUT_PREFIX = "openai_gen_image_"

assert DEFAULT_MODEL in RECOMMENDED_MODELS, (
    f"DEFAULT_MODEL ({DEFAULT_MODEL}) は RECOMMENDED_MODELS に含める必要があります"
)
