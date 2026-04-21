from pathlib import Path
from unittest.mock import MagicMock, patch

from mcp.server.fastmcp import Image
from mcp.types import TextContent


def _fake_generate(*args, **kwargs):
    return [Path("/tmp/generated_1.png"), Path("/tmp/generated_2.png")]


def _fake_edit(*args, **kwargs):
    return [Path("/tmp/edited_1.png")]


def test_generate_image_tool_returns_images_and_text():
    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._generate_image", side_effect=_fake_generate),
    ):
        from src.server import generate_image

        result = generate_image(
            prompt="a cat",
            size="1024x1024",
            quality="high",
            background="auto",
            output_format="png",
            n=2,
            output_path="/tmp/out.png",
        )
    images = [r for r in result if isinstance(r, Image)]
    texts = [r for r in result if isinstance(r, TextContent)]
    assert len(images) == 2
    assert len(texts) == 1
    assert "/tmp/generated_1.png" in texts[0].text
    assert "/tmp/generated_2.png" in texts[0].text


def test_edit_image_tool_passes_image_paths():
    with (
        patch("src.server._get_client", return_value=MagicMock()),
        patch("src.server._edit_image", side_effect=_fake_edit) as mock_edit,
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
        import pytest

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
