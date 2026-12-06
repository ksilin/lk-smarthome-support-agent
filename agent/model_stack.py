"""The entire model-vendor decision, in one place.

`inference` routes STT, LLM and TTS through LiveKit Inference: one vendor, one
bill, no extra API keys, and the gateway sits next to the media path so each
turn skips a public-internet round trip per stage.

`byo` points the same three stages at vendor plugins using your own API keys,
including Anthropic Claude — which LiveKit Inference does not serve.

Switching is one environment variable. Nothing else in the codebase changes,
which is the point, and is why this file is worth showing on screen.
"""

from __future__ import annotations

from livekit.agents import inference

from agent.config import settings

PROFILES = ("inference", "byo")

# Telephony-optimised: phone audio is 8 kHz narrowband and acoustically unlike
# the wideband laptop microphone most STT models are benchmarked on. Swap to
# "deepgram/nova-3" for the web fallback path if word error rate matters more
# than phone realism.
INFERENCE_STT = "deepgram/nova-2-phonecall"

# Chosen for tool-calling consistency: this agent's core behaviour is selecting
# among eight tools under latency pressure. "google/gemma-4-31b-it" is the docs'
# general voice-agent recommendation and is a valid alternative here.
INFERENCE_LLM = "openai/gpt-4.1-mini"

INFERENCE_TTS = "cartesia/sonic-3"

# Cartesia identifies voices by UUID, not by name. This is "Jacqueline" —
# confident, young American adult female (en-US) — from LiveKit's documented
# voice table. Browse alternatives at play.cartesia.ai/voices and paste the ID.
INFERENCE_TTS_VOICE = "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"

# LiveKit Inference does not serve Anthropic. Claude requires the plugin and
# ANTHROPIC_API_KEY. This is the current default model ID per the LiveKit
# Anthropic plugin doc example (docs.livekit.io/agents/models/llm/anthropic/).
BYO_LLM = "claude-sonnet-4-6"


def build_stack(profile: str | None = None) -> dict:
    profile = profile or settings.model_profile

    if profile == "inference":
        return {
            "stt": inference.STT(model=INFERENCE_STT, language="en"),
            "llm": inference.LLM(model=INFERENCE_LLM),
            "tts": inference.TTS(model=INFERENCE_TTS, voice=INFERENCE_TTS_VOICE),
        }

    if profile == "byo":
        # Requires DEEPGRAM_API_KEY, ANTHROPIC_API_KEY, CARTESIA_API_KEY.
        from livekit.plugins import anthropic, cartesia, deepgram

        return {
            "stt": deepgram.STT(model="nova-3", language="en"),
            "llm": anthropic.LLM(model=BYO_LLM),
            "tts": cartesia.TTS(model="sonic-3"),
        }

    raise ValueError(f"unknown MODEL_PROFILE {profile!r}; expected one of {PROFILES}")
