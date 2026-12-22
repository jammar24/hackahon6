"""Tests for DTMF/voice command detection and critical medical detail checks."""

from __future__ import annotations

import pytest

from app.commands import Command, needs_confirmation, parse_dtmf, parse_voice_command


@pytest.mark.parametrize(
    ("digit", "expected"),
    [
        ("1", Command.REPEAT),
        (" 1 ", Command.REPEAT),
        ("2", Command.SLOWER),
        ("9", Command.NONE),
        ("", Command.NONE),
        (None, Command.NONE),
    ],
)
def test_parse_dtmf(digit: str | None, expected: Command) -> None:
    assert parse_dtmf(digit) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Repeat", Command.REPEAT),
        ("Please repeat that.", Command.REPEAT),
        ("Say that again", Command.REPEAT),
        ("Repite eso", Command.REPEAT),
        ("Repita por favor", Command.REPEAT),
        ("Otra vez!", Command.REPEAT),
        ("de nuevo", Command.REPEAT),
        ("uno", Command.REPEAT),
        ("Slower", Command.SLOWER),
        ("Speak slower please", Command.SLOWER),
        ("más despacio", Command.SLOWER),
        ("Hable más lento.", Command.SLOWER),
        ("dos", Command.SLOWER),
        ("normal speed", Command.NORMAL),
        ("velocidad normal", Command.NORMAL),
        # Must NOT hijack real medical utterances
        ("Please take one tablet every morning", Command.NONE),
        ("My heart rate feels slower than yesterday", Command.NONE),
        ("Repeat the blood test next week with Dr. Smith", Command.NONE),
        ("Tome dos pastillas con comida por favor", Command.NONE),
        ("", Command.NONE),
        (None, Command.NONE),
    ],
)
def test_parse_voice_command(text: str | None, expected: Command) -> None:
    assert parse_voice_command(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Take 500 mg of amoxicillin twice a day.", True),
        ("Tome dos pastillas cada ocho horas.", True),
        ("I have a penicillin allergy.", True),
        ("Soy alérgico a la penicilina.", True),
        ("Give 2.5 mL before bedtime.", True),
        ("Use one drop in each eye.", True),
        ("Take half a tablet with water.", True),
        ("My phone number ends in 4821.", True),
        # Ordinary non-critical sentences
        ("Good morning, how are you feeling today?", False),
        ("Buenos días, ¿cómo se siente hoy?", False),
        ("Wait right here please.", False),
        ("Gracias por su ayuda.", False),
        ("", False),
        (None, False),
    ],
)
def test_needs_confirmation(text: str | None, expected: bool) -> None:
    assert needs_confirmation(text) == expected
