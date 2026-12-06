import re

import pytest

from agent.model_stack import (
    INFERENCE_LLM,
    INFERENCE_STT,
    INFERENCE_TTS_VOICE,
    PROFILES,
    build_stack,
)


@pytest.fixture(autouse=True)
def _dummy_livekit_credentials(monkeypatch):
    """inference.STT/LLM/TTS require LIVEKIT_API_KEY/LIVEKIT_API_SECRET to be
    truthy at construction time (they authenticate against the inference
    gateway), even though these tests never make a network call. Dummy values
    are enough — the secret must still be >=32 bytes or signing the JWT emits
    an InsecureKeyLengthWarning."""
    monkeypatch.setenv("LIVEKIT_API_KEY", "test-dummy-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-dummy-secret-padded-to-32-bytes-min")


def test_profiles_are_the_two_documented_ones():
    assert PROFILES == ("inference", "byo")


def test_build_stack_returns_the_three_pipeline_stages():
    stack = build_stack("inference")
    assert set(stack) == {"stt", "llm", "tts"}
    assert all(stack[key] is not None for key in stack)


def test_inference_profile_uses_a_telephony_optimised_stt_model():
    """Phone audio is narrowband and acoustically unlike a laptop mic."""
    assert "phonecall" in INFERENCE_STT


def test_inference_llm_is_not_an_anthropic_model():
    """Claude is not served by LiveKit Inference; it lives in the byo profile."""
    assert "anthropic" not in INFERENCE_LLM
    assert "claude" not in INFERENCE_LLM


def test_inference_tts_voice_is_a_cartesia_uuid():
    """Cartesia identifies voices by UUID. A human-readable name here would
    construct fine and then fail silently at the first synthesis call — i.e.
    a mute agent on the demo call."""
    assert re.fullmatch(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        INFERENCE_TTS_VOICE,
    ), f"{INFERENCE_TTS_VOICE!r} is not a Cartesia voice UUID"


def test_unknown_profile_raises_with_a_helpful_message():
    with pytest.raises(ValueError, match="unknown MODEL_PROFILE"):
        build_stack("carrier-pigeon")
