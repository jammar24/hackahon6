"""Twilio request signature validation for HTTP webhooks and WebSockets.

Uses `twilio.request_validator.RequestValidator` and fails closed when
`TWILIO_AUTH_TOKEN` is missing (unless `ALLOW_INSECURE_DEV=true`).
"""

from __future__ import annotations

import hashlib
from urllib.parse import parse_qsl

from fastapi import Request, WebSocket
from twilio.request_validator import RequestValidator

from app.config import Settings


def hash_call_sid(call_sid: str | None) -> str:
    """Return a short non-reversible hash for metadata log correlation."""
    if not call_sid:
        return "unknown"
    return hashlib.sha256(call_sid.encode("utf-8")).hexdigest()[:12]


def parse_form_body(body: bytes) -> dict[str, str]:
    """Parse application/x-www-form-urlencoded bytes without extra dependencies."""
    if not body:
        return {}
    return dict(parse_qsl(body.decode("utf-8", errors="replace"), keep_blank_values=True))


def _external_http_url(request: Request, settings: Settings) -> str:
    path = request.url.path
    query = f"?{request.url.query}" if request.url.query else ""
    base = (settings.public_base_url or "").strip().rstrip("/")
    if base:
        return f"{base}{path}{query}"
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}{path}{query}"


def _external_ws_url(websocket: WebSocket, settings: Settings) -> str:
    path = websocket.url.path
    query = f"?{websocket.url.query}" if websocket.url.query else ""
    base = (settings.public_base_url or "").strip().rstrip("/")
    if base:
        if base.startswith("https://"):
            ws_base = "wss://" + base[len("https://") :]
        elif base.startswith("http://"):
            ws_base = "ws://" + base[len("http://") :]
        else:
            ws_base = base
        return f"{ws_base}{path}{query}"

    raw_proto = websocket.headers.get("x-forwarded-proto", websocket.url.scheme).split(",")[0].strip().lower()
    ws_scheme = "wss" if raw_proto in {"https", "wss"} else "ws"
    host = (
        websocket.headers.get("x-forwarded-host")
        or websocket.headers.get("host")
        or websocket.url.netloc
    )
    return f"{ws_scheme}://{host}{path}{query}"


def _get_validator(settings: Settings) -> RequestValidator | None:
    if settings.twilio_auth_token is None:
        return None
    token = settings.twilio_auth_token.get_secret_value().strip()
    if not token:
        return None
    return RequestValidator(token)


def validate_http_signature(
    request: Request,
    form_params: dict[str, str],
    settings: Settings,
) -> bool:
    """Validate `X-Twilio-Signature` on incoming HTTP webhooks."""
    if not settings.validate_signatures:
        return True
    validator = _get_validator(settings)
    if validator is None:
        return False
    signature = request.headers.get("x-twilio-signature", "")
    if not signature:
        return False
    url = _external_http_url(request, settings)
    return bool(validator.validate(url, form_params, signature))


def validate_ws_signature(websocket: WebSocket, settings: Settings) -> bool:
    """Validate `X-Twilio-Signature` on the WebSocket upgrade handshake."""
    if not settings.validate_signatures:
        return True
    validator = _get_validator(settings)
    if validator is None:
        return False
    signature = websocket.headers.get("x-twilio-signature", "")
    if not signature:
        return False
    url = _external_ws_url(websocket, settings)
    if validator.validate(url, {}, signature):
        return True
    # Twilio proxies occasionally include/omit a trailing slash on WS handshakes.
    if url.endswith("/"):
        return bool(validator.validate(url.rstrip("/"), {}, signature))
    return bool(validator.validate(f"{url}/", {}, signature))
