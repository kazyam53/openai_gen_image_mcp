import os

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

DEFAULT_MODEL = "gpt-image-2"

RECOMMENDED_MODELS = [
    "gpt-image-2",
    "gpt-image-1",
]

SUPPORTED_SIZES = {
    "1024x1024",
    "1536x1024",
    "1024x1536",
    "2048x2048",
    "auto",
}

SUPPORTED_QUALITIES = {"low", "medium", "high", "auto"}

SUPPORTED_BACKGROUNDS = {"opaque", "transparent", "auto"}

SUPPORTED_FORMATS = {"png", "jpeg", "webp"}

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

MAX_INPUT_IMAGE_BYTES = 25 * 1024 * 1024

DEFAULT_OUTPUT_PREFIX = "openai_gen_image_"
