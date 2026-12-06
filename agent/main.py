"""LiveKit agent worker.

Runs on your machine. Dials out to LiveKit Cloud over WSS, registers, and waits
for job assignments — no inbound ports are opened. When a call arrives it reads
the caller's phone number from the SIP participant attributes, looks the account
up before speaking, and greets by name.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    inference,
    room_io,
)
from livekit.agents.llm import StopResponse
from livekit.plugins import noise_cancellation

from agent.backend_client import SupportPlatformClient
from agent.model_stack import build_stack
from agent.observability import TranscriptReporter, TurnLatencyReporter
from agent.prompts import SYSTEM_INSTRUCTIONS, greeting_instructions
from agent.tools import CallState, SupportTools

logger = logging.getLogger("smarthome-agent")

server = AgentServer()


class SupportAgent(Agent):
    def __init__(self, tools: SupportTools, transcript: Any | None = None) -> None:
        # `tools` is a `Toolset` (see agent/tools.py) — passing the instance
        # here registers all of its @function_tool methods as a group.
        super().__init__(instructions=SYSTEM_INSTRUCTIONS, tools=[tools])
        self.support = tools
        self._transcript = transcript

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        """After a handover, transcribe the turn but never answer it.

        Before this existed the agent went fully deaf at handover: `_hold_caller`
        disables `session.input`, so no audio reached speech-to-text, no
        conversation items were produced, and the console's transcript simply
        stopped. Silence was the only way to guarantee the agent would not talk
        over the human who had just taken the call.

        Input is now left enabled and generation is stopped here instead. The
        turn is transcribed by STT and reported to the console; raising
        `StopResponse` then ends the turn before the LLM or TTS is reached, so
        there is no reply to suppress and no token or synthesis cost. The
        session's audio output stays muted regardless (`_hand_over`), which is
        the backstop: if this hook ever failed to fire, the worst case is a
        silent, wasted generation rather than the agent speaking over two
        humans.

        Reporting has to happen HERE and not via `conversation_item_added`,
        which is what feeds the transcript for the rest of the call. In the
        SDK, `except StopResponse: return` runs *before* the user message is
        appended to the chat context and before `_conversation_item_added` is
        called (livekit/agents/voice/agent_activity.py), so that event never
        fires for a stopped turn. There is correspondingly no risk of the line
        being reported twice.

        Only the caller is transcribed, not the human who joined: the session's
        room input is bound to a single participant. Capturing both sides needs
        a second speech-to-text stream — see OQ-27.
        """
        if not self.support.state.handed_over:
            return

        text = (getattr(new_message, "text_content", None) or "").strip()
        if text and self._transcript is not None:
            with contextlib.suppress(Exception):
                await self._transcript.report("caller", text)

        raise StopResponse()


# Attribute key the web fallback client (web/index.html) sets on itself via
# its access token (`POST /token`'s `attributes` field, backed by
# `AccessToken.with_attributes` — see
# docs/reference/livekit-api-verified-2026-08-20.md
# §"Access tokens & grants" / backend/app.py's `create_token`). Populated at
# join time, same
# timing guarantee as the SIP attributes below. Must match the key literal
# in web/index.html — not shared code, since one side is JS and the other
# Python; if you change one, change the other.
WEB_CALLER_PHONE_ATTRIBUTE = "caller.phone"


def caller_phone_number(participant: rtc.RemoteParticipant) -> str | None:
    """Read the caller's number from the participant's attributes.

    On the phone path this is a SIP participant, and the number comes from
    the standard `sip.phoneNumber` attribute. On the web fallback path
    (web/index.html) there is no SIP participant — the browser client sets
    its own caller-ID field as a plain participant attribute instead, via
    the `attributes` field on its `POST /token` request, so this function
    reads that attribute for any non-SIP participant.

    Attributes set in an access token (both paths) are populated at join
    time, so once we have the participant object no extra wait is needed —
    see docs/reference/livekit-api-verified-2026-08-20.md §5 (SIP)
    and the "Access tokens & grants" / "Participant attributes" docs (web,
    general case).
    """
    if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        return participant.attributes.get("sip.phoneNumber")
    return participant.attributes.get(WEB_CALLER_PHONE_ATTRIBUTE)


def build_room_options(*, is_phone: bool) -> room_io.RoomOptions:
    """Build the room options for one call. Extracted so it can be tested."""
    return room_io.RoomOptions(
        # D15. Lives on RoomOptions, not on the audio input — both dataclasses
        # expose a field of this name, so it is easy to strand on the wrong one.
        delete_room_on_close=True,
        # The filter belongs to the *audio input*, not to the room. Passing it
        # as a RoomOptions kwarg raises TypeError and kills the job on arrival,
        # which presents as an unanswered call. See LESSONS-LEARNED #19.
        audio_input=room_io.AudioInputOptions(
            noise_cancellation=(
                noise_cancellation.BVCTelephony() if is_phone else noise_cancellation.BVC()
            ),
        ),
    )


@server.rtc_session(agent_name="smarthome-support")
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()

    client = SupportPlatformClient()
    state = CallState()
    tools = SupportTools(client, state, ctx=ctx)

    # Registered before the participant wait so the backend client is always
    # closed on the way out — including the early-return path below, where a
    # job that never gets a participant would otherwise leak the connection.
    ctx.add_shutdown_callback(client.aclose)

    # Identify the caller BEFORE the first word is spoken. Greeting by name is
    # the moment the demo lands; doing the lookup after the greeting wastes it.
    #
    # `wait_for_participant()` blocks until the caller's participant has
    # actually joined and its attributes are populated — reading
    # `ctx.room.remote_participants` immediately after `connect()` is a race
    # that intermittently greets a known caller as a stranger.
    #
    # `wait_for_participant()` itself has no timeout and awaits indefinitely,
    # so a job dispatched to a room nobody joins (a SIP call dropped before
    # pickup, a stray dispatch) would hang forever and leak its job slot.
    # Bound the wait and bail out cleanly instead.
    try:
        participant = await asyncio.wait_for(ctx.wait_for_participant(), timeout=30.0)
    except TimeoutError:
        logger.warning("no participant joined within 30s; ending job")
        return

    # Log every branch, including the failures. An `if phone:` that only logs
    # on success makes "no caller ID was sent" indistinguishable from "caller ID
    # arrived but matched nothing" — the two have completely different fixes,
    # and a live call gives you one shot to tell them apart.
    phone = caller_phone_number(participant)
    if not phone:
        logger.info(
            "no caller ID: participant=%s kind=%s attributes=%s",
            participant.identity,
            getattr(participant, "kind", "?"),
            sorted((participant.attributes or {}).keys()),
        )
    else:
        await tools.lookup_account(phone=phone)
        if state.customer_name:
            logger.info("caller %s resolved to %s", phone, state.customer_name)
        else:
            logger.warning("caller ID %r matched no account in the store", phone)

    session = AgentSession(
        **build_stack(),
        turn_handling=TurnHandlingOptions(turn_detection=inference.TurnDetector()),
    )
    # The session does not exist until after AgentSession(...) is built, so
    # it is wired onto tools here instead of at construction time.
    tools._session = session

    # Announce the call boundary BEFORE any reporter is attached, so the
    # backend's clearing of the previous call's turn metrics and replay
    # history cannot race the first turn of this one. The console draws a
    # separator here and restarts its latency figures — without it, p50/p95
    # were computed over every call since the backend process started.
    await client.post_call_started(ctx.room.name)

    reporter = TurnLatencyReporter(client, room_name=ctx.room.name)
    reporter.attach(session)

    # Live transcript for the support console. In *this* room "assistant" is
    # the support agent and "user" is the caller; the consultation room maps
    # the same two roles to different people (agent/transfer.py), which is why
    # the labels are supplied per session, never derived from the role.
    transcript = TranscriptReporter(
        client,
        room_name=ctx.room.name,
        labels={"user": "caller", "assistant": "agent"},
    )
    transcript.attach(session)

    # `delete_room_on_close=True` matters specifically for the web fallback
    # (web/index.html): it joins a FIXED room name (WEB_DEMO_ROOM), and
    # LiveKit only honours a token's RoomConfiguration (explicit agent
    # dispatch) at room CREATION — never on a token joining a room that
    # already exists. Without this, the room outlives the call by LiveKit's
    # ~20s departure_timeout; a second "Call support" click within that
    # window joins the still-live room, dispatch is ignored (an agent is
    # already/was already dispatched), and the browser shows "Connected"
    # with total silence and no error. SIP rooms are uniquely named per call
    # (see docs/runbooks/TELEPHONY.md's dispatchRuleIndividual), so this is
    # harmless there — each one is deleted after its own single use.
    # Voice isolation: emphasise the primary speaker and suppress competing
    # speech. This matters far more than it sounds. The demo is performed during
    # a video call with several other people in it, and without this the agent
    # treats a panellist's question — arriving via the presenter's speakers and
    # back through the microphone — as caller input, and interrupts itself.
    #
    # BVCTelephony is the model tuned for 8 kHz narrowband phone audio; BVC is
    # the wideband model for browser callers. Picking per transport instead of
    # using one for both, for the same reason the STT model is phone-specific.
    #
    # NB: do NOT also enable a noise-cancellation filter in the browser client.
    # These models are trained on raw audio and stacking two of them produces
    # unpredictable results.
    is_phone = participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
    await session.start(
        agent=SupportAgent(tools, transcript=transcript),
        room=ctx.room,
        room_options=build_room_options(is_phone=is_phone),
    )
    await session.generate_reply(instructions=greeting_instructions(state.customer_name))


if __name__ == "__main__":
    from livekit.agents import cli

    cli.run_app(server)
