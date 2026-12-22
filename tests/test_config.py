"""Tests for environment-only configuration."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from app.config import Settings
from app.translator import GeminiTranslator, TranslatorConfigError


def test_default_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.max_call_seconds == 300
    assert settings.max_concurrent_calls == 3


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key-value")
    monkeypatch.setenv("MAX_CALL_SECONDS", "180")
    monkeypatch.setenv("MAX_CONCURRENT_CALLS", "5")
    settings = Settings(_env_file=None)
    assert isinstance(settings.gemini_api_key, SecretStr)
    assert "test-secret-key-value" not in repr(settings)
    assert settings.max_call_seconds == 180
    assert settings.max_concurrent_calls == 5


async def test_missing_api_key_raises_config_error() -> None:
    settings = Settings(_env_file=None, gemini_api_key=None)
    translator = GeminiTranslator(settings)
    with pytest.raises(TranslatorConfigError):
        async for _ in translator.stream_translate("Hello", "en"):
            pass
