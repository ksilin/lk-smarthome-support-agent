"""What keeps the agent quiet after a human takes the call over.

Until 2026-08-27 the answer was deafness: `_hold_caller` disabled the
caller-facing session's audio input and a successful transfer never re-armed
it. That was safe and it was also why the console's transcript stopped at the
handover — no audio reached speech-to-text, so no further turns existed.

Input is now left on so transcription continues, and the guarantee has moved
into `SupportAgent.on_user_turn_completed`, which raises `StopResponse` once
`CallState.handed_over` is set. `StopResponse` ends the turn before the LLM or
the TTS is reached, so there is no reply to suppress and no cost incurred.

These tests exist because that guarantee is now a branch in a hook rather than
a muted pipe, and a branch can be got wrong silently.
"""

import pytest
from livekit.agents.llm import StopResponse

from agent.main import SupportAgent
from agent.tools import CallState, SupportTools


class FakeMessage:
    def __init__(self, text: str) -> None:
        self.text_content = text


class RecordingTranscript:
    def __init__(self) -> None:
        self.reported: list[tuple[str, str]] = []

    async def report(self, speaker: str, text: str) -> None:
        self.reported.append((speaker, text))


def _agent(state: CallState, transcript=None) -> SupportAgent:
    tools = SupportTools(client=None, state=state)
    return SupportAgent(tools, transcript=transcript)


async def test_before_handover_the_agent_answers_normally():
    """The hook must be inert for the whole ordinary call. If it were not, the
    agent would go silent the moment this file's logic was wired up — which is
    a far worse failure than the one it fixes."""
    state = CallState()
    transcript = RecordingTranscript()

    # No exception: returning None lets the framework generate the reply.
    result = await _agent(state, transcript).on_user_turn_completed(
        None, FakeMessage("is my thermostat on?")
    )

    assert result is None
    assert transcript.reported == [], "nothing should be double-reported before handover"


async def test_after_handover_the_turn_is_transcribed_and_then_stopped():
    """The two halves of the contract, in one test because the order matters:
    the line must be reported BEFORE `StopResponse` unwinds the turn."""
    state = CallState(handed_over=True)
    transcript = RecordingTranscript()

    with pytest.raises(StopResponse):
        await _agent(state, transcript).on_user_turn_completed(
            None, FakeMessage("yes, the sensor is in the basement")
        )

    assert transcript.reported == [("caller", "yes, the sensor is in the basement")], (
        "the post-handover turn was not reported — the console transcript "
        "would stop at the handover, which is the bug this replaced"
    )


async def test_an_empty_turn_is_stopped_without_reporting_a_blank_line():
    """False interruptions produce empty transcripts constantly. Reporting them
    would fill the console with blank rows during the handover conversation."""
    state = CallState(handed_over=True)
    transcript = RecordingTranscript()

    with pytest.raises(StopResponse):
        await _agent(state, transcript).on_user_turn_completed(None, FakeMessage("   "))

    assert transcript.reported == []


async def test_a_broken_transcript_reporter_still_stops_the_reply():
    """Reporting is best-effort; stopping the reply is not.

    If a console post could take the `StopResponse` down with it, a backend
    that went away mid-call would turn the agent back into a participant in a
    conversation between two humans.
    """

    class Broken:
        async def report(self, *_args, **_kwargs):
            raise RuntimeError("backend is gone")

    with pytest.raises(StopResponse):
        await _agent(CallState(handed_over=True), Broken()).on_user_turn_completed(
            None, FakeMessage("still there?")
        )
