"""In-memory active call registry enforcing concurrency limits.

No audio, transcripts, or caller phone numbers are stored here.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass
class CallSessionState:
    """Ephemeral per-call state cleared immediately when the WebSocket closes."""

    slow_mode: bool = False
    last_translation: str | None = None
    last_target_lang: str | None = None
    call_hash: str = "unknown"

    def clear(self) -> None:
        self.last_translation = None
        self.last_target_lang = None


class CallRegistry:
    """Async-safe tracker for concurrent active calls."""

    def __init__(self, max_concurrent_calls: int) -> None:
        self._max = max_concurrent_calls
        self._active = 0
        self._lock = asyncio.Lock()

    @property
    def max_concurrent_calls(self) -> int:
        return self._max

    @property
    def active_calls(self) -> int:
        return self._active

    async def try_acquire(self) -> bool:
        async with self._lock:
            if self._active >= self._max:
                return False
            self._active += 1
            return True

    async def release(self) -> None:
        async with self._lock:
            if self._active > 0:
                self._active -= 1
