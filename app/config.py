"""Environment-only application settings.

No credentials are hardcoded or defaulted here. Copy `.env.example` to `.env`
for local development and never commit `.env`.
"""

from __future__ import annotations

from urllib.parse import urlparse

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded strictly from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Gemini API configuration
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_timeout_seconds: float = Field(default=12.0, gt=0, le=60.0)
    gemini_max_output_tokens: int = Field(default=256, gt=0, le=1024)

    # Twilio ConversationRelay configuration (Phase 2+)
    twilio_account_sid: SecretStr | None = Field(default=None)
    twilio_auth_token: SecretStr | None = Field(default=None)
    twilio_phone_number: str | None = Field(default=None)
    public_base_url: str | None = Field(default=None)

    twilio_stt_provider: str = Field(default="Deepgram", min_length=1)
    twilio_speech_model: str = Field(default="nova-3-general", min_length=1)
    twilio_tts_provider: str = Field(default="ElevenLabs", min_length=1)
    twilio_tts_voice: str | None = Field(default=None)

    # Signature validation fails closed unless explicitly opted out for local dev
    allow_insecure_dev: bool = Field(default=False)

    # Cost and abuse protection limits
    max_call_seconds: int = Field(default=300, gt=0, le=1800)
    max_concurrent_calls: int = Field(default=3, gt=0, le=50)

    # Logging
    log_level: str = Field(default="INFO")

    @property
    def validate_signatures(self) -> bool:
        """True when Twilio request signature validation is enforced."""
        return not self.allow_insecure_dev

    def build_ws_url(self, fallback_host: str | None = None) -> str:
        """Build the public `wss://.../ws` URL used by ConversationRelay."""
        base = (self.public_base_url or "").strip().rstrip("/")
        if base:
            parsed = urlparse(base)
            if parsed.scheme in {"http", "https"} and parsed.netloc:
                ws_scheme = "wss" if parsed.scheme == "https" else "ws"
                prefix = parsed.path.rstrip("/")
                return f"{ws_scheme}://{parsed.netloc}{prefix}/ws"
            if parsed.scheme in {"ws", "wss"} and parsed.netloc:
                prefix = parsed.path.rstrip("/")
                return f"{parsed.scheme}://{parsed.netloc}{prefix}/ws"
            return f"wss://{base}/ws"
        host = (fallback_host or "localhost:8000").strip()
        return f"wss://{host}/ws"


def load_settings() -> Settings:
    """Create a fresh Settings instance from the current environment."""
    return Settings()
