import pytest

from src import config


def test_get_int_env_returns_default_when_unset(monkeypatch):
    monkeypatch.delenv("OPENAI_GEN_IMAGE_TEST_INT", raising=False)

    assert config._get_int_env("OPENAI_GEN_IMAGE_TEST_INT", 123) == 123


def test_get_int_env_parses_integer(monkeypatch):
    monkeypatch.setenv("OPENAI_GEN_IMAGE_TEST_INT", "456")

    assert config._get_int_env("OPENAI_GEN_IMAGE_TEST_INT", 123) == 456


def test_get_int_env_raises_with_name_and_value(monkeypatch):
    monkeypatch.setenv("OPENAI_GEN_IMAGE_TEST_INT", "abc")

    with pytest.raises(RuntimeError, match="OPENAI_GEN_IMAGE_TEST_INT.*abc"):
        config._get_int_env("OPENAI_GEN_IMAGE_TEST_INT", 123)
