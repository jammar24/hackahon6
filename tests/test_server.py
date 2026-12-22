"""Tests for Phase 2 FastAPI server, TwiML, Twilio signatures, and WebSocket."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect
from twilio.request_validator import RequestValidator

from app.config import Settings
from app.main import create_app
from app.prompts import (
    API_ERROR_MSG,
    NO_LAST_MESSAGE_MSG,
    SLOW_MODE_ON_MSG,
    UNCLEAR_AUDIO_MSG,
    WELCOME_GREETING,
)
from app.translator import (
    TranslationChunk,
    TranslationMetrics,
    TranslatorAPIError,
)

TEST_AUTH_TOKEN = "test-twilio-auth-token-12345"
TEST_PUBLIC_BASE = "https://medrelay-test.ngrok-free.app"


class _FakeTranslator:
    def __init__(
        self,
        chunks: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._chunks = chunks if chunks is not None else ["Tome ", "500 mg."]
        self._error = error
        self.calls: list[tuple[str, str, bool]] = []

    async def stream_translate(
        self, text: str, source_lang: str, *, slow_mode: bool = False
    ):
        self.calls.append((text, source_lang, slow_mode))
        if self._error is not None:
            raise self._error
        target = "es" if source_lang == "en" else "en"
        for piece in self._chunks:
            yield TranslationChunk(text=piece, target_lang=target, is_last=False)
        yield TranslationChunk(
            text="",
            target_lang=target,
            is_last=True,
            metrics=TranslationMetrics(
                source_lang=source_lang,
                target_lang=target,
                ttft_ms=80.0,
                total_ms=160.0,
                input_chars=len(text),
                output_chars=sum(len(c) for c in self._chunks),
                needs_confirmation=True,
                slow_mode=slow_mode,
            ),
        )


def _settings(**overrides) -> Settings:
    defaults = dict(
        _env_file=None,
        twilio_auth_token=SecretStr(TEST_AUTH_TOKEN),
        public_base_url=TEST_PUBLIC_BASE,
        allow_insecure_dev=False,
        max_concurrent_calls=2,
        max_call_seconds=60,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _sign(url: str, params: dict[str, str] | None = None) -> str:
    return RequestValidator(TEST_AUTH_TOKEN).compute_signature(url, params or {})


def test_healthz_and_preview_page() -> None:
    app = create_app(settings=_settings(), translator=_FakeTranslator())
    client = TestClient(app)

    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["signature_validation"] is True

    page = client.get("/preview")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "MedRelay" in page.text

    root = client.get("/")
    assert root.status_code == 200
    assert "MedRelay" in root.text


def test_twiml_rejects_missing_or_invalid_signature() -> None:
    app = create_app(settings=_settings(), translator=_FakeTranslator())
    client = TestClient(app)

    missing = client.post("/twiml", data={"CallSid": "CA123"})
    assert missing.status_code == 403

    bad = client.post(
        "/twiml",
        data={"CallSid": "CA123"},
        headers={"X-Twilio-Signature": "invalid-sig"},
    )
    assert bad.status_code == 403


def test_twiml_fails_closed_without_auth_token() -> None:
    app = create_app(
        settings=_settings(twilio_auth_token=None, allow_insecure_dev=False),
        translator=_FakeTranslator(),
    )
    client = TestClient(app)
    r = client.post(
        "/twiml",
        data={"CallSid": "CA123"},
        headers={"X-Twilio-Signature": "anything"},
    )
    assert r.status_code == 403


def test_twiml_returns_valid_conversation_relay_xml() -> None:
    app = create_app(
        settings=_settings(twilio_tts_voice="voice_abc123"),
        translator=_FakeTranslator(),
    )
    client = TestClient(app)
    params = {"CallSid": "CA12345", "From": "+15551234567"}
    sig = _sign(f"{TEST_PUBLIC_BASE}/twiml", params)

    r = client.post("/twiml", data=params, headers={"X-Twilio-Signature": sig})
    assert r.status_code == 200
    assert "application/xml" in r.headers["content-type"]

    root = ET.fromstring(r.text)
    assert root.tag == "Response"
    cr = root.find("./Connect/ConversationRelay")
    assert cr is not None
    assert cr.attrib["url"] == "wss://medrelay-test.ngrok-free.app/ws"
    assert cr.attrib["transcriptionProvider"] == "Deepgram"
    assert cr.attrib["transcriptionLanguage"] == "multi"
    assert cr.attrib["speechModel"] == "nova-3-general"
    assert cr.attrib["ttsProvider"] == "ElevenLabs"
    assert cr.attrib["ttsLanguage"] == "multi"
    assert cr.attrib["voice"] == "voice_abc123"
    assert cr.attrib["dtmfDetection"] == "true"
    assert cr.attrib["interruptible"] == "any"
    assert cr.attrib["welcomeGreeting"] == WELCOME_GREETING


def test_ws_rejects_invalid_signature() -> None:
    app = create_app(settings=_settings(), translator=_FakeTranslator())
    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect(
            "/ws", headers={"X-Twilio-Signature": "bad-sig"}
        ):
            pass
    assert exc_info.value.code == 1008


def test_ws_valid_signature_streams_translation_and_commands() -> None:
    translator = _FakeTranslator(chunks=["Tome ", "500 mg de amoxicilina."])
    app = create_app(settings=_settings(), translator=translator)
    client = TestClient(app)
    sig = _sign("wss://medrelay-test.ngrok-free.app/ws")

    with client.websocket_connect("/ws", headers={"X-Twilio-Signature": sig}) as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA999"}))

        # Repeat before anything was translated
        ws.send_text(json.dumps({"type": "dtmf", "digit": "1"}))
        empty_repeat = json.loads(ws.receive_text())
        assert empty_repeat["token"] == NO_LAST_MESSAGE_MSG
        assert empty_repeat["last"] is True

        # Partial prompt should be ignored
        ws.send_text(
            json.dumps(
                {"type": "prompt", "voicePrompt": "Take", "lang": "en", "last": False}
            )
        )

        # Final prompt streams tokens with lang ONLY on first token
        ws.send_text(
            json.dumps(
                {
                    "type": "prompt",
                    "voicePrompt": "Take 500 mg of amoxicillin.",
                    "lang": "en",
                    "last": True,
                }
            )
        )
        t1 = json.loads(ws.receive_text())
        t2 = json.loads(ws.receive_text())
        t3 = json.loads(ws.receive_text())

        assert t1 == {"type": "text", "token": "Tome ", "last": False, "lang": "es"}
        assert t2 == {"type": "text", "token": "500 mg de amoxicilina.", "last": False}
        assert "lang" not in t2
        assert t3 == {"type": "text", "token": "", "last": True}

        # DTMF 1 repeats last translation in target language
        ws.send_text(json.dumps({"type": "dtmf", "digit": "1"}))
        rep = json.loads(ws.receive_text())
        assert rep == {
            "type": "text",
            "token": "Tome 500 mg de amoxicilina.",
            "last": True,
            "lang": "es",
        }

        # DTMF 2 enables slower mode
        ws.send_text(json.dumps({"type": "dtmf", "digit": "2"}))
        slow = json.loads(ws.receive_text())
        assert slow["token"] == SLOW_MODE_ON_MSG

        # Unsupported language gives bilingual unclear message
        ws.send_text(
            json.dumps(
                {"type": "prompt", "voicePrompt": "Bonjour", "lang": "fr", "last": True}
            )
        )
        unclear = json.loads(ws.receive_text())
        assert unclear["token"] == UNCLEAR_AUDIO_MSG

    # Verify active call count released cleanly
    assert app.state.registry.active_calls == 0


def test_ws_handles_translator_error_gracefully() -> None:
    translator = _FakeTranslator(error=TranslatorAPIError("upstream failure"))
    app = create_app(
        settings=_settings(allow_insecure_dev=True),
        translator=translator,
    )
    client = TestClient(app)

    with client.websocket_connect("/ws") as ws:
        ws.send_text(
            json.dumps(
                {"type": "prompt", "voicePrompt": "Hello", "lang": "en", "last": True}
            )
        )
        msg = json.loads(ws.receive_text())
        assert msg["token"] == API_ERROR_MSG
        assert msg["last"] is True


def test_build_ws_url_variants() -> None:
    assert (
        _settings(public_base_url="https://abc.ngrok-free.app").build_ws_url()
        == "wss://abc.ngrok-free.app/ws"
    )
    assert (
        _settings(public_base_url="http://localhost:8000").build_ws_url()
        == "ws://localhost:8000/ws"
    )
    assert (
        _settings(public_base_url=None).build_ws_url(fallback_host="example.com")
        == "wss://example.com/ws"
    )


def test_twiml_returns_busy_when_at_capacity() -> None:
    app = create_app(
        settings=_settings(max_concurrent_calls=1, allow_insecure_dev=True),
        translator=_FakeTranslator(),
    )
    client = TestClient(app)
    # Simulate occupied slot
    app.state.registry._active = 1
    r = client.post("/twiml", data={"CallSid": "CA-BUSY"})
    assert r.status_code == 200
    assert "<Say>" in r.text
    assert "<Hangup" in r.text
