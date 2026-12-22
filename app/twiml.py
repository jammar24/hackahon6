"""TwiML builders for Twilio ConversationRelay."""

from __future__ import annotations

from twilio.twiml.voice_response import Connect, VoiceResponse

from app.config import Settings
from app.prompts import WELCOME_GREETING

CAPACITY_FULL_MSG = (
    "All interpreter lines are currently busy. Please try again in a moment. "
    "Todas las líneas de interpretación están ocupadas. Por favor intente en un momento."
)


def build_conversation_relay_twiml(settings: Settings, *, ws_url: str) -> str:
    """Return TwiML connecting a call to ConversationRelay in multi-language mode."""
    response = VoiceResponse()
    connect = Connect()

    kwargs: dict[str, str] = {
        "url": ws_url,
        "transcription_provider": settings.twilio_stt_provider,
        "transcription_language": "multi",
        "speech_model": settings.twilio_speech_model,
        "tts_provider": settings.twilio_tts_provider,
        "tts_language": "multi",
        "welcome_greeting": WELCOME_GREETING,
        "dtmf_detection": "true",
        "interruptible": "any",
    }
    voice = (settings.twilio_tts_voice or "").strip()
    if voice:
        kwargs["voice"] = voice

    connect.conversation_relay(**kwargs)
    response.append(connect)
    return str(response)


def build_busy_twiml() -> str:
    """Return TwiML politely declining a call when concurrent limit is reached."""
    response = VoiceResponse()
    response.say(CAPACITY_FULL_MSG)
    response.hangup()
    return str(response)
