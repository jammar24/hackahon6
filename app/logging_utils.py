"""Privacy-safe structured logging.

Logs ONLY operational metadata (event names, language codes, latencies, counts,
and error classes) using an explicit allowlist. Audio, transcripts, and
translated text are never emitted.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

# Explicit allowlist so accidental extras can never leak speech or transcripts.
_ALLOWED_META_FIELDS = frozenset(
    {
        "event",
        "direction",
        "source_lang",
        "target_lang",
        "ttft_ms",
        "total_ms",
        "input_chars",
        "output_chars",
        "needs_confirmation",
        "slow_mode",
        "command",
        "error_type",
        "status",
        "model",
        "call_hash",
        "active_calls",
        "max_concurrent_calls",
        "reason",
    }
)


class MetadataJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with allowlisted metadata only."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        meta = getattr(record, "meta", None)
        if isinstance(meta, dict):
            for key, value in meta.items():
                if key in _ALLOWED_META_FIELDS:
                    payload[key] = value
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the `medrelay` logger with JSON metadata output."""
    logger = logging.getLogger("medrelay")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(isinstance(h.formatter, MetadataJsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(MetadataJsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Log an allowlisted metadata event without ever recording speech content."""
    filtered = {k: v for k, v in fields.items() if k in _ALLOWED_META_FIELDS}
    logger.log(level, event, extra={"meta": filtered})
