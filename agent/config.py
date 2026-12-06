"""Typed environment settings."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# tests/conftest.py sets SMARTHOME_SKIP_DOTENV so that a .env on disk
# cannot enable the paid conversation evals. See that file.
if not os.environ.get("SMARTHOME_SKIP_DOTENV"):
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    livekit_url: str
    livekit_api_key: str
    livekit_api_secret: str
    backend_base_url: str
    model_profile: str
    sip_outbound_trunk_id: str | None
    supervisor_phone_number: str | None

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            livekit_url=os.environ.get("LIVEKIT_URL", ""),
            livekit_api_key=os.environ.get("LIVEKIT_API_KEY", ""),
            livekit_api_secret=os.environ.get("LIVEKIT_API_SECRET", ""),
            backend_base_url=os.environ.get("BACKEND_BASE_URL", "http://127.0.0.1:8000"),
            model_profile=os.environ.get("MODEL_PROFILE", "inference"),
            sip_outbound_trunk_id=os.environ.get("SIP_OUTBOUND_TRUNK_ID") or None,
            supervisor_phone_number=os.environ.get("SUPERVISOR_PHONE_NUMBER") or None,
        )


settings = Settings.from_env()
