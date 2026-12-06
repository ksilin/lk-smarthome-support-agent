import pytest

from agent.summary import build_handoff, parse_classification, summary_from_state
from agent.tools import CallState


def _state() -> CallState:
    return CallState(
        account_id="ACC-1001",
        customer_name="Sarah Chen",
        account_number="SH-4471-2208",
        verified=True,
        steps=["Looked up account by caller ID", "Checked Garage Motion Sensor"],
        evidence=["DEV-2004: Garage Motion Sensor is OFFLINE, battery 4 percent."],
    )


def test_summary_carries_the_facts_from_state():
    summary = summary_from_state(_state())
    assert summary.customer_name == "Sarah Chen"
    assert summary.account_number == "SH-4471-2208"
    assert summary.verified is True
    assert len(summary.steps_taken) == 2
    assert "OFFLINE" in summary.tool_results_cited[0]


def test_summary_defaults_are_valid_enum_members():
    summary = summary_from_state(CallState())
    assert summary.intent == "other"
    assert summary.sentiment == "neutral"
    assert summary.verified is False


def test_summary_accepts_inferred_fields():
    summary = summary_from_state(
        _state(),
        intent="device_troubleshooting",
        sentiment="frustrated",
        next_action="Ship replacement batteries under warranty",
    )
    assert summary.intent == "device_troubleshooting"
    assert summary.sentiment == "frustrated"


def test_summary_rejects_an_invalid_intent():
    with pytest.raises(Exception):
        summary_from_state(_state(), intent="nonsense")


async def test_build_handoff_falls_back_to_defaults_when_the_llm_fails():
    class BrokenLLM:
        async def classify(self, *_args, **_kwargs):
            raise RuntimeError("model unavailable")

    summary = await build_handoff(_state(), transcript="…", llm=BrokenLLM())
    assert summary.customer_name == "Sarah Chen"
    assert summary.intent == "other"
    assert summary.steps_taken


async def test_build_handoff_uses_llm_classification_when_available():
    class WorkingLLM:
        async def classify(self, transcript: str):
            return ("device_troubleshooting", "frustrated", "Ship batteries")

    summary = await build_handoff(_state(), transcript="…", llm=WorkingLLM())
    assert summary.intent == "device_troubleshooting"
    assert summary.sentiment == "frustrated"
    assert summary.recommended_next_action == "Ship batteries"


def test_parse_classification_parses_a_well_formed_response():
    intent, sentiment, action = parse_classification(
        "device_troubleshooting\nfrustrated\nShip replacement batteries"
    )
    assert intent == "device_troubleshooting"
    assert sentiment == "frustrated"
    assert action == "Ship replacement batteries"


def test_parse_classification_defaults_an_unrecognised_intent():
    intent, _sentiment, _action = parse_classification("banana\nneutral\nDo something")
    assert intent == "other"


def test_parse_classification_defaults_an_unrecognised_sentiment():
    _intent, sentiment, _action = parse_classification("billing\nelated\nDo something")
    assert sentiment == "neutral"


def test_parse_classification_handles_fewer_than_three_lines():
    intent, sentiment, action = parse_classification("billing\nfrustrated")
    assert intent == "billing"
    assert sentiment == "frustrated"
    assert action == ""


def test_parse_classification_handles_a_completely_empty_string():
    intent, sentiment, action = parse_classification("")
    assert intent == "other"
    assert sentiment == "neutral"
    assert action == ""


def test_parse_classification_is_case_insensitive_for_intent_and_sentiment():
    intent, sentiment, action = parse_classification(
        "Device_Troubleshooting\nFrustrated\nShip replacement batteries"
    )
    assert intent == "device_troubleshooting"
    assert sentiment == "frustrated"
    assert action == "Ship replacement batteries"


def test_parse_classification_strips_leading_and_trailing_whitespace():
    intent, sentiment, action = parse_classification(
        "  billing  \n  frustrated  \n  Issue a refund  \n"
    )
    assert intent == "billing"
    assert sentiment == "frustrated"
    assert action == "Issue a refund"
