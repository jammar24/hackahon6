"""Tests for the Phase 1 text-only CLI simulator."""

from __future__ import annotations

from io import StringIO

from app.prompts import (
    API_ERROR_MSG,
    NO_LAST_MESSAGE_MSG,
    SLOW_MODE_OFF_MSG,
    SLOW_MODE_ON_MSG,
    UNCLEAR_AUDIO_MSG,
)
from app.simulator import (
    SimulatorState,
    detect_lang_fallback,
    handle_simulator_line,
    parse_simulator_input,
)
from app.translator import (
    TranslationChunk,
    TranslationMetrics,
    TranslatorAPIError,
)


class _FakeTranslator:
    def __init__(self, output: str = "Hola", error: Exception | None = None) -> None:
        self.output = output
        self.error = error
        self.calls: list[tuple[str, str, bool]] = []

    async def stream_translate(self, text: str, source_lang: str, *, slow_mode: bool = False):
        self.calls.append((text, source_lang, slow_mode))
        if self.error is not None:
            raise self.error
        target = "es" if source_lang == "en" else "en"
        yield TranslationChunk(text=self.output, target_lang=target, is_last=False)
        yield TranslationChunk(
            text="",
            target_lang=target,
            is_last=True,
            metrics=TranslationMetrics(
                source_lang=source_lang,
                target_lang=target,
                ttft_ms=120.5,
                total_ms=240.0,
                input_chars=len(text),
                output_chars=len(self.output),
                needs_confirmation=True,
                slow_mode=slow_mode,
            ),
        )


def test_parse_simulator_input() -> None:
    assert parse_simulator_input("") == ("empty", None, "")
    assert parse_simulator_input("/quit") == ("quit", None, "")
    assert parse_simulator_input("/1") == ("command", None, "repeat")
    assert parse_simulator_input("/2") == ("command", None, "slower")
    assert parse_simulator_input("/normal") == ("command", None, "normal")
    assert parse_simulator_input("en: Hello doctor") == ("utterance", "en", "Hello doctor")
    assert parse_simulator_input("es: repite eso") == ("command", "es", "repeat")
    assert detect_lang_fallback("Soy alérgico a la penicilina") == "es"
    assert detect_lang_fallback("Take this pill with water") == "en"


async def test_simulator_commands_and_translation_flow() -> None:
    translator = _FakeTranslator(output="Tome dos pastillas. ¿Es correcto?")
    state = SimulatorState()
    out = StringIO()

    # Repeat before any translation
    assert await handle_simulator_line("/1", translator, state, out) is True
    assert NO_LAST_MESSAGE_MSG in out.getvalue()

    # Toggle slower on and translate
    assert await handle_simulator_line("/2", translator, state, out) is True
    assert SLOW_MODE_ON_MSG in out.getvalue()
    assert state.slow_mode is True

    assert await handle_simulator_line("en: Take two pills.", translator, state, out) is True
    rendered = out.getvalue()
    assert "[en->es] Tome dos pastillas. ¿Es correcto?" in rendered
    assert "ttft=120.5ms" in rendered
    assert "confirm=yes" in rendered
    assert translator.calls[-1] == ("Take two pills.", "en", True)

    # Repeat last translation
    out_repeat = StringIO()
    assert await handle_simulator_line("/1", translator, state, out_repeat) is True
    assert "[repeat:es] Tome dos pastillas. ¿Es correcto?" in out_repeat.getvalue()

    # Return to normal speed and quit clears memory
    out_normal = StringIO()
    assert await handle_simulator_line("/normal", translator, state, out_normal) is True
    assert SLOW_MODE_OFF_MSG in out_normal.getvalue()
    assert state.slow_mode is False

    assert await handle_simulator_line("/quit", translator, state, out_normal) is False
    assert state.last_translation is None


async def test_simulator_handles_unknown_lang_and_api_error() -> None:
    state = SimulatorState()
    out = StringIO()
    translator = _FakeTranslator(error=TranslatorAPIError("fail"))

    assert await handle_simulator_line("xyzzy", translator, state, out) is True
    assert UNCLEAR_AUDIO_MSG in out.getvalue()

    out_err = StringIO()
    assert await handle_simulator_line("en: Hello", translator, state, out_err) is True
    assert API_ERROR_MSG in out_err.getvalue()
