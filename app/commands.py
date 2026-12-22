"""Command detection and critical medical detail heuristics.

Detects:
- DTMF keypad commands: 1 (repeat), 2 (slower).
- Standalone EN/ES voice commands for repeat, slower, and normal speed
  (strict full-utterance matching avoids swallowing real medical sentences).
- Presence of doses, allergies, or numbers requiring read-back confirmation.
"""

from __future__ import annotations

import re
from enum import Enum


class Command(str, Enum):
    NONE = "none"
    REPEAT = "repeat"
    SLOWER = "slower"
    NORMAL = "normal"


_REPEAT_PATTERNS = re.compile(
    r"^(?:"
    r"repeat(?:\s+(?:that|it|please))?"
    r"|please\s+repeat(?:\s+that)?"
    r"|say\s+(?:that|it)\s+again"
    r"|can\s+you\s+repeat(?:\s+that)?"
    r"|repit[ae](?:\s+(?:eso|lo|por\s+favor))?"
    r"|por\s+favor\s+repit[ae](?:\s+eso)?"
    r"|puedes?\s+repetir(?:\s+eso)?"
    r"|otra\s+vez"
    r"|de\s+nuevo"
    r"|dilo\s+otra\s+vez"
    r"|d[ií]galo\s+otra\s+vez"
    r"|uno"
    r"|one"
    r")$",
    re.IGNORECASE,
)

_SLOWER_PATTERNS = re.compile(
    r"^(?:"
    r"(?:speak\s+|say\s+(?:that|it)\s+)?slower(?:\s+please)?"
    r"|please\s+speak\s+slower"
    r"|slow\s+down(?:\s+please)?"
    r"|more\s+slowly"
    r"|(?:habl[ae]\s+)?m[aá]s\s+(?:despacio|lento)(?:\s+por\s+favor)?"
    r"|despacio(?:\s+por\s+favor)?"
    r"|dos"
    r"|two"
    r")$",
    re.IGNORECASE,
)

_NORMAL_PATTERNS = re.compile(
    r"^(?:"
    r"normal\s+speed"
    r"|regular\s+speed"
    r"|velocidad\s+normal"
    r")$",
    re.IGNORECASE,
)

# Digits (including decimals/fractions like 2.5 or 1/2)
_DIGIT_RE = re.compile(r"\b\d+(?:[.,/]\d+)?\b")

# Medication dose units (case-sensitive check for short ambiguous tokens handled cleanly)
_UNIT_RE = re.compile(
    r"\b(?:"
    r"mg|mcg|µg|ug|ml|mL|cc|kg|lb|lbs|oz|iu|ui|tsp|tbsp"
    r"|milligram(?:s)?|microgram(?:s)?|gram(?:s)?|gramo(?:s)?|miligramo(?:s)?|microgramo(?:s)?"
    r"|milliliter(?:s)?|mililitro(?:s)?|liter(?:s)?|litro(?:s)?"
    r"|tablet(?:s)?|tableta(?:s)?|pill(?:s)?|pastilla(?:s)?|p[ií]ldora(?:s)?"
    r"|capsule(?:s)?|c[aá]psula(?:s)?|drop(?:s)?|gota(?:s)?"
    r"|puff(?:s)?|inhalaci[oó]n(?:es)?|unit(?:s)?|unidad(?:es)?"
    r"|patch(?:es)?|parche(?:s)?|suppositor(?:y|ies)|supositorio(?:s)?"
    r"|teaspoon(?:s)?|tablespoon(?:s)?|cucharadita(?:s)?|cucharada(?:s)?"
    r"|injection(?:s)?|inyecci[oó]n(?:es)?|dose(?:s)?|dosis"
    r")\b",
    re.IGNORECASE,
)

# Allergy and severe reaction keywords
_ALLERGY_RE = re.compile(
    r"\b(?:"
    r"allerg(?:y|ic|ies|en)"
    r"|anaphyla(?:xis|ctic)"
    r"|alergi(?:a|as)"
    r"|al[eé]rgic(?:o|a|os|as)"
    r"|anafilaxi(?:a|s)|anafil[aá]ctic(?:o|a)"
    r"|no\s+puedo\s+tomar"
    r"|cannot\s+take|can't\s+take"
    r")\b",
    re.IGNORECASE,
)

# Spoken number words commonly used in dosing, ages, phone/RX numbers, frequencies.
_NUMBER_WORD_RE = re.compile(
    r"\b(?:"
    r"zero|two|three|four|five|six|seven|eight|nine|ten"
    r"|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|hundred|thousand"
    r"|once|twice|half"
    r"|cero|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez"
    r"|once|doce|trece|catorce|quince|veinte|treinta|cuarenta|cincuenta|cien|ciento|mil"
    r"|media|medio"
    r")\b",
    re.IGNORECASE,
)


def parse_dtmf(digit: str | None) -> Command:
    """Map a single DTMF keypress to a session command."""
    if digit is None:
        return Command.NONE
    cleaned = digit.strip()
    if cleaned == "1":
        return Command.REPEAT
    if cleaned == "2":
        return Command.SLOWER
    return Command.NONE


def parse_voice_command(text: str | None) -> Command:
    """Detect standalone EN/ES voice commands without hijacking normal speech."""
    if not text:
        return Command.NONE
    normalized = re.sub(r"[.!?,¿¡\"'()]+", "", text).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    if not normalized or len(normalized.split()) > 6:
        return Command.NONE
    if _REPEAT_PATTERNS.match(normalized):
        return Command.REPEAT
    if _SLOWER_PATTERNS.match(normalized):
        return Command.SLOWER
    if _NORMAL_PATTERNS.match(normalized):
        return Command.NORMAL
    return Command.NONE


def needs_confirmation(text: str | None) -> bool:
    """Return True if an utterance likely contains a dose, allergy, or number."""
    if not text or not text.strip():
        return False
    return bool(
        _DIGIT_RE.search(text)
        or _ALLERGY_RE.search(text)
        or _UNIT_RE.search(text)
        or _NUMBER_WORD_RE.search(text)
    )
