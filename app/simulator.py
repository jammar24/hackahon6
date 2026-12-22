"""Interactive text-only simulator for Phase 1 testing.

Usage:
    python -m app.simulator

Input format:
    en: Take 500 mg of amoxicillin twice a day.
    es: Soy alérgico a la penicilina.
    /1       -> Repeat last translation (in memory only)
    /2       -> Enable slower mode
    /normal  -> Return to normal speed
    /quit    -> Exit
"""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

from app.commands import Command, parse_dtmf, parse_voice_command
from app.config import load_settings
from app.prompts import (
    API_ERROR_MSG,
    NO_LAST_MESSAGE_MSG,
    SLOW_MODE_OFF_MSG,
    SLOW_MODE_ON_MSG,
    UNCLEAR_AUDIO_MSG,
    WELCOME_GREETING,
)
from app.translator import (
    GeminiTranslator,
    TranslatorConfigError,
    TranslatorError,
    UnsupportedLanguageError,
)

_PREFIX_RE = re.compile(r"^\s*(en|es)\s*:\s*(.+)$", re.IGNORECASE | re.DOTALL)
_SPANISH_HINTS = re.compile(
    r"[áéíóúüñ¿¡]|\b(?:el|la|los|las|de|que|en|por|para|con|soy|tengo|tome|tomo|dolor|alergia|pastilla|gracias|hola|sí|no)\b",
    re.IGNORECASE,
)
_ENGLISH_HINTS = re.compile(
    r"\b(?:the|and|with|for|take|have|allergy|allergic|pain|pill|tablet|twice|daily|hello|thanks|please|yes|my|your)\b",
    re.IGNORECASE,
)


@dataclass
class SimulatorState:
    slow_mode: bool = False
    last_translation: str | None = None
    last_target_lang: str | None = None


def detect_lang_fallback(text: str) -> str | None:
    """Best-effort EN/ES detection for simulator lines without a prefix."""
    es_hits = len(_SPANISH_HINTS.findall(text))
    en_hits = len(_ENGLISH_HINTS.findall(text))
    if es_hits > en_hits:
        return "es"
    if en_hits > es_hits:
        return "en"
    return None


def parse_simulator_input(line: str) -> tuple[str, str | None, str]:
    """Classify a simulator input line.

    Returns `(kind, lang, payload)` where `kind` is one of:
    `"empty"`, `"quit"`, `"command"`, `"utterance"`.
    """
    stripped = line.strip()
    if not stripped:
        return ("empty", None, "")
    lower = stripped.lower()
    if lower in {"/quit", "/exit", "quit", "exit"}:
        return ("quit", None, "")
    if lower in {"/1", "1"}:
        return ("command", None, parse_dtmf("1").value)
    if lower in {"/2", "2", "/slow"}:
        return ("command", None, Command.SLOWER.value)
    if lower == "/normal":
        return ("command", None, Command.NORMAL.value)

    match = _PREFIX_RE.match(stripped)
    if match:
        lang = match.group(1).lower()
        body = match.group(2).strip()
        cmd = parse_voice_command(body)
        if cmd != Command.NONE:
            return ("command", lang, cmd.value)
        return ("utterance", lang, body)

    cmd = parse_voice_command(stripped)
    if cmd != Command.NONE:
        return ("command", None, cmd.value)

    return ("utterance", detect_lang_fallback(stripped), stripped)


async def handle_simulator_line(
    line: str,
    translator: GeminiTranslator,
    state: SimulatorState,
    out: TextIO,
) -> bool:
    """Process one input line. Returns False when the user wants to quit."""
    kind, lang, payload = parse_simulator_input(line)

    if kind == "empty":
        return True
    if kind == "quit":
        state.last_translation = None
        state.last_target_lang = None
        return False

    if kind == "command":
        cmd = Command(payload)
        if cmd == Command.REPEAT:
            if state.last_translation and state.last_target_lang:
                out.write(f"[repeat:{state.last_target_lang}] {state.last_translation}\n")
            else:
                out.write(f"{NO_LAST_MESSAGE_MSG}\n")
        elif cmd == Command.SLOWER:
            state.slow_mode = True
            out.write(f"{SLOW_MODE_ON_MSG}\n")
        elif cmd == Command.NORMAL:
            state.slow_mode = False
            out.write(f"{SLOW_MODE_OFF_MSG}\n")
        out.flush()
        return True

    if lang is None:
        out.write(
            "[hint] Could not detect language. Prefix with `en:` or `es:`.\n"
        )
        out.write(f"{UNCLEAR_AUDIO_MSG}\n")
        out.flush()
        return True

    parts: list[str] = []
    target_lang: str | None = None
    final_metrics = None
    header_printed = False

    try:
        async for chunk in translator.stream_translate(
            payload, lang, slow_mode=state.slow_mode
        ):
            if chunk.is_last:
                final_metrics = chunk.metrics
                continue
            if not header_printed:
                target_lang = chunk.target_lang
                out.write(f"[{lang}->{target_lang}] ")
                header_printed = True
            parts.append(chunk.text)
            out.write(chunk.text)
            out.flush()
    except UnsupportedLanguageError:
        out.write(f"{UNCLEAR_AUDIO_MSG}\n")
        out.flush()
        return True
    except TranslatorConfigError as exc:
        out.write(f"[config error] {exc}\n")
        out.flush()
        return True
    except TranslatorError:
        out.write(f"{API_ERROR_MSG}\n")
        out.flush()
        return True

    full_text = "".join(parts).strip()
    if full_text and target_lang:
        state.last_translation = full_text
        state.last_target_lang = target_lang
    out.write("\n")
    if final_metrics is not None:
        confirm = "yes" if final_metrics.needs_confirmation else "no"
        out.write(
            f"  metrics: ttft={final_metrics.ttft_ms}ms "
            f"total={final_metrics.total_ms}ms "
            f"confirm={confirm} slow={final_metrics.slow_mode}\n"
        )
    out.flush()
    return True


async def run_simulator(
    translator: GeminiTranslator | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    out: TextIO = sys.stdout,
) -> None:
    """Run the interactive text-only simulator loop."""
    if translator is None:
        translator = GeminiTranslator(load_settings())
    state = SimulatorState()

    out.write(f"{WELCOME_GREETING}\n")
    out.write("Commands: en: <text> | es: <text> | /1 repeat | /2 slower | /normal | /quit\n\n")
    out.flush()

    while True:
        try:
            line = await asyncio.to_thread(input_fn, "> ")
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            break
        keep_going = await handle_simulator_line(line, translator, state, out)
        if not keep_going:
            break


def main() -> None:
    asyncio.run(run_simulator())


if __name__ == "__main__":
    main()
