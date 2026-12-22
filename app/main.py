"""FastAPI application for MedRelay (Phase 2).

Endpoints:
- GET  /healthz  -> service status and active call count (no PII)
- GET  /         -> static visual UI preview
- GET  /preview  -> static visual UI preview
- POST /twiml    -> Twilio webhook returning ConversationRelay TwiML
- WS   /ws       -> Twilio ConversationRelay bidirectional WebSocket
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from app.commands import Command, parse_dtmf, parse_voice_command
from app.config import Settings, load_settings
from app.logging_utils import configure_logging, log_event
from app.prompts import (
    API_ERROR_MSG,
    CALL_LIMIT_MSG,
    NO_LAST_MESSAGE_MSG,
    SLOW_MODE_OFF_MSG,
    SLOW_MODE_ON_MSG,
    UNCLEAR_AUDIO_MSG,
)
from app.security import (
    hash_call_sid,
    parse_form_body,
    validate_http_signature,
    validate_ws_signature,
)
from app.sessions import CallRegistry, CallSessionState
from app.translator import (
    GeminiTranslator,
    TranslatorError,
    UnsupportedLanguageError,
    normalize_lang,
)
from app.twiml import build_busy_twiml, build_conversation_relay_twiml

STATIC_DIR = Path(__file__).resolve().parent / "static"
PREVIEW_HTML = STATIC_DIR / "index.html"


async def _send_spoken_message(
    websocket: WebSocket,
    text: str,
    *,
    lang: str | None = None,
) -> None:
    """Send a single complete spoken message as Twilio ConversationRelay tokens."""
    first: dict[str, Any] = {
        "type": "text",
        "token": text,
        "last": True,
    }
    if lang:
        first["lang"] = lang
    await websocket.send_text(json.dumps(first))


async def _handle_command(
    websocket: WebSocket,
    command: Command,
    state: CallSessionState,
    logger: logging.Logger,
) -> None:
    log_event(
        logger,
        "ws_command",
        call_hash=state.call_hash,
        command=command.value,
    )
    if command == Command.REPEAT:
        if state.last_translation and state.last_target_lang:
            await _send_spoken_message(
                websocket,
                state.last_translation,
                lang=state.last_target_lang,
            )
        else:
            await _send_spoken_message(websocket, NO_LAST_MESSAGE_MSG, lang="multi")
    elif command == Command.SLOWER:
        state.slow_mode = True
        await _send_spoken_message(websocket, SLOW_MODE_ON_MSG, lang="multi")
    elif command == Command.NORMAL:
        state.slow_mode = False
        await _send_spoken_message(websocket, SLOW_MODE_OFF_MSG, lang="multi")


async def _translate_and_stream(
    websocket: WebSocket,
    translator: GeminiTranslator,
    state: CallSessionState,
    text: str,
    raw_lang: str | None,
    logger: logging.Logger,
) -> None:
    source_lang = normalize_lang(raw_lang)
    if source_lang is None:
        log_event(
            logger,
            "ws_unclear_lang",
            level=logging.WARNING,
            call_hash=state.call_hash,
            source_lang=str(raw_lang or ""),
        )
        await _send_spoken_message(websocket, UNCLEAR_AUDIO_MSG, lang="multi")
        return

    parts: list[str] = []
    target_lang: str | None = None
    first_token_sent = False

    try:
        async for chunk in translator.stream_translate(
            text,
            source_lang,
            slow_mode=state.slow_mode,
        ):
            if chunk.is_last:
                continue
            target_lang = chunk.target_lang
            payload: dict[str, Any] = {
                "type": "text",
                "token": chunk.text,
                "last": False,
            }
            # Per Twilio ConversationRelay docs, `lang` is only read on the first token.
            if not first_token_sent:
                payload["lang"] = target_lang
                first_token_sent = True
            parts.append(chunk.text)
            await websocket.send_text(json.dumps(payload))

        if first_token_sent:
            await websocket.send_text(
                json.dumps({"type": "text", "token": "", "last": True})
            )
            full_text = "".join(parts).strip()
            if full_text and target_lang:
                state.last_translation = full_text
                state.last_target_lang = target_lang
        else:
            await _send_spoken_message(websocket, UNCLEAR_AUDIO_MSG, lang="multi")

    except UnsupportedLanguageError:
        await _send_spoken_message(websocket, UNCLEAR_AUDIO_MSG, lang="multi")
    except TranslatorError:
        log_event(
            logger,
            "ws_translate_error",
            level=logging.ERROR,
            call_hash=state.call_hash,
        )
        await _send_spoken_message(websocket, API_ERROR_MSG, lang="multi")


def create_app(
    settings: Settings | None = None,
    translator: GeminiTranslator | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or load_settings()
    logger = configure_logging(cfg.log_level)
    engine = translator or GeminiTranslator(cfg, logger=logger)
    registry = CallRegistry(cfg.max_concurrent_calls)

    app = FastAPI(title="MedRelay Voice Interpreter", version="0.2.0")
    app.state.settings = cfg
    app.state.translator = engine
    app.state.registry = registry

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": cfg.gemini_model,
            "active_calls": registry.active_calls,
            "max_concurrent_calls": registry.max_concurrent_calls,
            "signature_validation": cfg.validate_signatures,
        }

    @app.get("/")
    @app.get("/preview")
    async def preview() -> Response:
        if not PREVIEW_HTML.exists():
            return JSONResponse({"error": "Preview page not found"}, status_code=404)
        return FileResponse(PREVIEW_HTML, media_type="text/html")

    @app.post("/twiml")
    async def twiml_webhook(request: Request) -> Response:
        body = await request.body()
        form_params = parse_form_body(body)

        if not validate_http_signature(request, form_params, cfg):
            log_event(logger, "twiml_signature_rejected", level=logging.WARNING)
            return JSONResponse({"error": "Invalid Twilio signature"}, status_code=403)

        call_hash = hash_call_sid(form_params.get("CallSid"))
        if registry.active_calls >= registry.max_concurrent_calls:
            log_event(
                logger,
                "twiml_capacity_full",
                level=logging.WARNING,
                call_hash=call_hash,
                active_calls=registry.active_calls,
                max_concurrent_calls=registry.max_concurrent_calls,
            )
            return Response(content=build_busy_twiml(), media_type="application/xml")

        host = request.headers.get("x-forwarded-host") or request.headers.get("host")
        ws_url = cfg.build_ws_url(fallback_host=host)
        xml = build_conversation_relay_twiml(cfg, ws_url=ws_url)
        log_event(
            logger,
            "twiml_issued",
            call_hash=call_hash,
            active_calls=registry.active_calls,
        )
        return Response(content=xml, media_type="application/xml")

    @app.websocket("/ws")
    async def conversation_relay_ws(websocket: WebSocket) -> None:
        if not validate_ws_signature(websocket, cfg):
            log_event(logger, "ws_signature_rejected", level=logging.WARNING)
            await websocket.close(code=1008, reason="Invalid Twilio signature")
            return

        acquired = await registry.try_acquire()
        if not acquired:
            log_event(
                logger,
                "ws_capacity_full",
                level=logging.WARNING,
                active_calls=registry.active_calls,
                max_concurrent_calls=registry.max_concurrent_calls,
            )
            await websocket.accept()
            await _send_spoken_message(websocket, CALL_LIMIT_MSG, lang="multi")
            await websocket.send_text(json.dumps({"type": "end"}))
            await websocket.close(code=1013, reason="Call capacity reached")
            return

        await websocket.accept()
        state = CallSessionState()
        log_event(
            logger,
            "ws_connected",
            active_calls=registry.active_calls,
            max_concurrent_calls=registry.max_concurrent_calls,
        )

        async def _enforce_call_limit() -> None:
            try:
                await asyncio.sleep(cfg.max_call_seconds)
                log_event(
                    logger,
                    "ws_call_limit_reached",
                    level=logging.WARNING,
                    call_hash=state.call_hash,
                )
                await _send_spoken_message(websocket, CALL_LIMIT_MSG, lang="multi")
                await websocket.send_text(json.dumps({"type": "end"}))
                await websocket.close(code=1000, reason="Call time limit reached")
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

        limit_task = asyncio.create_task(_enforce_call_limit())

        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    log_event(
                        logger,
                        "ws_invalid_json",
                        level=logging.WARNING,
                        call_hash=state.call_hash,
                    )
                    continue

                if not isinstance(msg, dict):
                    continue
                msg_type = msg.get("type")

                if msg_type == "setup":
                    state.call_hash = hash_call_sid(msg.get("callSid"))
                    log_event(logger, "ws_setup", call_hash=state.call_hash)

                elif msg_type == "dtmf":
                    cmd = parse_dtmf(msg.get("digit"))
                    if cmd != Command.NONE:
                        await _handle_command(websocket, cmd, state, logger)

                elif msg_type == "prompt":
                    if msg.get("last") is False:
                        continue
                    voice_prompt = str(msg.get("voicePrompt") or "").strip()
                    if not voice_prompt:
                        await _send_spoken_message(
                            websocket, UNCLEAR_AUDIO_MSG, lang="multi"
                        )
                        continue
                    cmd = parse_voice_command(voice_prompt)
                    if cmd != Command.NONE:
                        await _handle_command(websocket, cmd, state, logger)
                        continue
                    await _translate_and_stream(
                        websocket,
                        engine,
                        state,
                        voice_prompt,
                        msg.get("lang"),
                        logger,
                    )

                elif msg_type == "interrupt":
                    log_event(logger, "ws_interrupt", call_hash=state.call_hash)

                elif msg_type == "error":
                    log_event(
                        logger,
                        "ws_twilio_error",
                        level=logging.ERROR,
                        call_hash=state.call_hash,
                    )

        except WebSocketDisconnect:
            log_event(logger, "ws_disconnected", call_hash=state.call_hash)
        finally:
            limit_task.cancel()
            state.clear()
            await registry.release()
            log_event(
                logger,
                "ws_closed",
                call_hash=state.call_hash,
                active_calls=registry.active_calls,
            )

    return app


app = create_app()
