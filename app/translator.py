"""Async streaming translation engine backed by google-genai.

Uses `gemini-3.5-flash-lite` via `client.aio.models.generate_content_stream`
(NOT the Live API) with `ThinkingLevel.MINIMAL` for lowest latency.
Unsupported legacy parameters (`temperature`, `top_p`, `top_k`, penalties)
are intentionally omitted per official Gemini 3.5 Flash-Lite documentation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from app.commands import needs_confirmation
from app.config import Settings
from app.logging_utils import configure_logging, log_event
from app.prompts import build_system_instruction, wrap_utterance

SUPPORTED_LANGS = ("en", "es")


class TranslatorError(Exception):
    """Base error for translation failures."""


class TranslatorConfigError(TranslatorError):
    """Raised when required configuration (e.g., GEMINI_API_KEY) is missing."""


class UnsupportedLanguageError(TranslatorError):
    """Raised when the detected language is not Spanish or English."""


class TranslatorTimeoutError(TranslatorError):
    """Raised when streaming translation exceeds the configured timeout."""


class TranslatorAPIError(TranslatorError):
    """Raised when the upstream Gemini API call fails."""


@dataclass(frozen=True)
class TranslationMetrics:
    """Metadata-only performance stats (never contains speech or text)."""

    source_lang: str
    target_lang: str
    ttft_ms: float
    total_ms: float
    input_chars: int
    output_chars: int
    needs_confirmation: bool
    slow_mode: bool


@dataclass(frozen=True)
class TranslationChunk:
    """Single streamed token chunk emitted during translation."""

    text: str
    target_lang: str
    is_last: bool = False
    metrics: TranslationMetrics | None = None


def normalize_lang(lang: str | None) -> str | None:
    """Normalize a BCP-47 language tag (e.g., 'en-US', 'es_MX') to 'en' or 'es'."""
    if not lang:
        return None
    primary = lang.strip().lower().replace("_", "-").split("-", 1)[0]
    if primary in SUPPORTED_LANGS:
        return primary
    return None


def target_lang_for(source_lang: str) -> str:
    """Return the opposite supported language ('en' <-> 'es')."""
    if source_lang == "en":
        return "es"
    if source_lang == "es":
        return "en"
    raise UnsupportedLanguageError(f"Unsupported language: {source_lang!r}")


class GeminiTranslator:
    """Streaming EN <-> ES translator using google-genai."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._logger = logger or configure_logging(settings.log_level)

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = (
                self._settings.gemini_api_key.get_secret_value()
                if self._settings.gemini_api_key is not None
                else ""
            ).strip()
            if not api_key:
                raise TranslatorConfigError("GEMINI_API_KEY is not set.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    def _build_config(
        self,
        source_lang: str,
        target_lang: str,
        *,
        slow_mode: bool,
        confirm_critical: bool,
    ) -> types.GenerateContentConfig:
        # Note: Do NOT pass temperature/top_p/top_k/penalties; unsupported on
        # gemini-3.5-flash-lite per current official docs.
        return types.GenerateContentConfig(
            system_instruction=build_system_instruction(
                source_lang,
                target_lang,
                slow_mode=slow_mode,
                confirm_critical=confirm_critical,
            ),
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            ),
            max_output_tokens=self._settings.gemini_max_output_tokens,
        )

    async def stream_translate(
        self,
        text: str,
        source_lang: str,
        *,
        slow_mode: bool = False,
    ) -> AsyncIterator[TranslationChunk]:
        """Stream translated text chunks from `source_lang` to the other language."""
        norm_source = normalize_lang(source_lang)
        if norm_source is None:
            log_event(
                self._logger,
                "translate_unsupported_lang",
                level=logging.WARNING,
                source_lang=source_lang,
            )
            raise UnsupportedLanguageError(f"Unsupported language: {source_lang!r}")

        cleaned = text.strip()
        if not cleaned:
            raise TranslatorError("Empty utterance cannot be translated.")

        target_lang = target_lang_for(norm_source)
        confirm_critical = needs_confirmation(cleaned)
        direction = f"{norm_source}->{target_lang}"
        client = self._get_client()
        config = self._build_config(
            norm_source,
            target_lang,
            slow_mode=slow_mode,
            confirm_critical=confirm_critical,
        )
        contents = wrap_utterance(cleaned)

        timeout_s = self._settings.gemini_timeout_seconds
        start = time.perf_counter()
        deadline = start + timeout_s
        first_token_at: float | None = None
        output_chars = 0

        try:
            stream = await asyncio.wait_for(
                client.aio.models.generate_content_stream(
                    model=self._settings.gemini_model,
                    contents=contents,
                    config=config,
                ),
                timeout=timeout_s,
            )

            stream_iter = stream.__aiter__()
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("Streaming translation timed out.")
                try:
                    chunk = await asyncio.wait_for(
                        stream_iter.__anext__(), timeout=remaining
                    )
                except StopAsyncIteration:
                    break

                piece = getattr(chunk, "text", None) or ""
                if not piece:
                    continue
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                output_chars += len(piece)
                yield TranslationChunk(
                    text=piece,
                    target_lang=target_lang,
                    is_last=False,
                )

        except TimeoutError as exc:
            total_ms = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                "translate_timeout",
                level=logging.WARNING,
                direction=direction,
                total_ms=round(total_ms, 1),
                input_chars=len(cleaned),
                error_type=type(exc).__name__,
                model=self._settings.gemini_model,
            )
            raise TranslatorTimeoutError("Translation request timed out.") from exc
        except TranslatorError:
            raise
        except Exception as exc:
            total_ms = (time.perf_counter() - start) * 1000.0
            log_event(
                self._logger,
                "translate_error",
                level=logging.ERROR,
                direction=direction,
                total_ms=round(total_ms, 1),
                input_chars=len(cleaned),
                error_type=type(exc).__name__,
                model=self._settings.gemini_model,
            )
            raise TranslatorAPIError(f"Translation API error: {type(exc).__name__}") from exc

        end = time.perf_counter()
        total_ms = (end - start) * 1000.0
        ttft_ms = ((first_token_at - start) * 1000.0) if first_token_at is not None else total_ms

        metrics = TranslationMetrics(
            source_lang=norm_source,
            target_lang=target_lang,
            ttft_ms=round(ttft_ms, 1),
            total_ms=round(total_ms, 1),
            input_chars=len(cleaned),
            output_chars=output_chars,
            needs_confirmation=confirm_critical,
            slow_mode=slow_mode,
        )
        log_event(
            self._logger,
            "translate_complete",
            direction=direction,
            source_lang=norm_source,
            target_lang=target_lang,
            ttft_ms=metrics.ttft_ms,
            total_ms=metrics.total_ms,
            input_chars=metrics.input_chars,
            output_chars=metrics.output_chars,
            needs_confirmation=metrics.needs_confirmation,
            slow_mode=metrics.slow_mode,
            model=self._settings.gemini_model,
        )
        yield TranslationChunk(
            text="",
            target_lang=target_lang,
            is_last=True,
            metrics=metrics,
        )
