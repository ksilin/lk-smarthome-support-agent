"""Transfer to a human, with the summary delivered twice.

Spoken (live path — ``browser_transfer``): the caller is placed on hold, a
private *consultation room* is created, and a browser-based supervisor joins
it from the agent console (``backend/console/index.html``). A small
"briefing" ``AgentSession`` in that room speaks the case summary once the
supervisor joins, then the supervisor is moved into the caller's room with
the ``MoveParticipant`` API. This choreography mirrors LiveKit's own
``WarmTransferTask`` (``livekit.agents.beta.workflows.WarmTransferTask`` —
see ``_dial_human_agent``/``_merge_calls`` in the installed source) and the
manual warm-transfer recipe at
https://docs.livekit.io/telephony/features/transfers/warm/, with one
substitution: where those dial a phone via ``CreateSIPParticipantRequest``,
this waits for a browser participant to join instead.

Written: a structured ``HandoffSummary`` is POSTed to the console, where it
renders as a card the human can read. The POST happens unconditionally,
before the consultation room is created or the transfer is attempted, so the
record survives a failed or unavailable transfer. (It happens after the
caller is placed on hold, not before — see ``browser_transfer``'s docstring
— so a caller is never left in silence while the summary, an LLM completion,
is built.)

Why no phone call — read before deleting ``warm_transfer``/``cold_transfer``:
LiveKit Phone Numbers (the demo's inbound number) is inbound-only as of the
docs rendered 2026-08-20 — "LiveKit Phone Numbers currently only supports
inbound calling" (`/telephony/start/phone-numbers`) and outbound calls
require a bring-your-own third-party SIP provider (`/telephony/making-calls`,
`/telephony/testing`). The demo does not want a competitor (Twilio/Telnyx)
anywhere in it, so the supervisor joins from a browser instead of being
dialled. ``warm_transfer`` (SIP dial-out via ``WarmTransferTask``) and
``cold_transfer`` (SIP REFER) are **retained, deliberately, unused** below —
they are the correct shape for a customer who brings their own outbound SIP
trunk in production. Do not delete them as dead code.

That production path, for reference: point ``SIP_OUTBOUND_TRUNK_ID`` at a
trunk created with ``lk sip outbound create`` (see
``telephony/outbound-trunk.json`` for the shape), set
``SUPERVISOR_PHONE_NUMBER``, and ``transfer_to_human`` in ``tools.py``
switches from ``browser_transfer`` to ``warm_transfer``. Nothing else in the
call flow changes — which is the point of keeping all three behind one
interface.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import uuid

from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    AudioConfig,
    BackgroundAudioPlayer,
    BuiltinAudioClip,
    room_io,
)

from agent.config import settings
from agent.observability import TranscriptReporter
from agent.summary import LLMClassifier, build_handoff, summary_from_state
from agent.tools import CallState

logger = logging.getLogger(__name__)

# How long to wait for a supervisor to join the consultation room before
# giving up and returning the caller to the conversation. A caller left
# silently on hold forever is the worst failure this module can produce, so
# this timeout is unconditional — there is no "wait forever" code path.
SUPERVISOR_JOIN_TIMEOUT_S = 45.0

# How long to then wait for that supervisor to become ACTIVE. `ParticipantConnected`
# fires at JOINED — signalling is up, media is not — and a participant in that
# state can neither be moved nor hear anything. Short, because by this point they
# have already clicked Join; if media has not come up in a few seconds it is not
# going to (blocked microphone, blocked UDP), and the caller is on hold.
SUPERVISOR_ACTIVE_TIMEOUT_S = 8.0
SUPERVISOR_ACTIVE_POLL_S = 0.4

CONSULT_ROOM_PREFIX = "consult"
SUPERVISOR_IDENTITY = "supervisor"
BRIEFING_AGENT_IDENTITY = "briefing-agent"


def transcript_from_context(chat_ctx) -> str:
    """Flatten a chat context into 'role: text' lines for summarisation.

    Only user/assistant message items carry a meaningful transcript line;
    other item types (function calls, handoffs, config updates) and any item
    missing a role or text are silently skipped, never guessed at.
    """
    lines: list[str] = []
    for item in getattr(chat_ctx, "items", []):
        role = getattr(item, "role", None)
        text = getattr(item, "text_content", None)
        if role not in ("user", "assistant") or not text:
            continue
        speaker = "agent" if role == "assistant" else "caller"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


async def _publish_summary(state: CallState, chat_ctx, client, llm=None) -> None:
    """Build and POST the structured summary. Never raises.

    ``build_handoff`` degrades to defaults on a classification failure, and
    ``client.post_handoff`` logs instead of raises on a delivery failure — so
    this function is safe to call unconditionally before any transfer attempt.
    """
    classifier = LLMClassifier(llm) if llm is not None else None
    summary = await build_handoff(
        state, transcript_from_context(chat_ctx), llm=classifier
    )
    await client.post_handoff(summary)
    logger.info("handoff summary published for %s", state.customer_name)


# --- browser_transfer: the live path ---------------------------------------
#
# Split into small, independently-monkeypatchable pieces (matching the style
# already used for ``warm_transfer``'s tests, which stub ``WarmTransferTask``
# wholesale) so tests can exercise real control flow — the publish-before-
# transfer ordering, and the no-supervisor timeout — without a live LiveKit
# connection.


def _mint_agent_token(room_name: str, identity: str) -> str:
    """A join token for our own briefing agent. Pure/local (HMAC signing via
    PyJWT) — this never touches the network, so it's safe to call in tests
    even without live LiveKit credentials.

    Verified against ``livekit.api.AccessToken`` (installed source,
    ``.venv/.../livekit/api/access_token.py``) and the token-generation
    snippet on https://docs.livekit.io/telephony/features/transfers/warm/.
    """
    return (
        api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_update_own_metadata=True,
            )
        )
        .with_ttl(datetime.timedelta(minutes=30))
        .to_jwt()
    )


def _briefing_instructions(state: CallState, chat_ctx) -> str:
    transcript = transcript_from_context(chat_ctx)
    who = state.customer_name or "a caller"
    account = f" (account {state.account_number})" if state.account_number else ""
    return (
        f"You are briefing a human support supervisor who is about to take over "
        f"a live call from {who}{account}. Summarise the conversation below for "
        "them in your own words, then tell them you are connecting them to the "
        "caller now.\n\nConversation so far:\n"
        f"{transcript or '(no transcript captured)'}"
    )


TRANSFER_ANNOUNCEMENT = (
    "Let me bring in a colleague who can help with that. "
    "I'll pass on everything we've covered — one moment."
)


async def _announce_transfer(session) -> None:
    """Tell the caller what is about to happen, before they go on hold.

    This has to be spoken from code. `prompts.py` used to carry the
    instruction ("Say what you are doing before you do it") and on a real
    call on 2026-08-25 the model ignored it — it emitted `transfer_to_human`
    with no accompanying text at all, so the line went from a question
    straight to hold music with nothing in between. Nothing in the framework
    requires an LLM to produce text alongside a tool call; a prompt
    instruction is a hope, and a demo beat cannot rest on one.

    `say()` returns a `SpeechHandle` instead of a coroutine, and awaiting
    that handle waits for the utterance to actually finish. The await
    matters: `_hold_caller` disables this session's audio output on the
    very next line, so an un-awaited announcement would be cut off mid-word
    by the hold it exists to explain.

    Best-effort, for the same reason as `_start_hold_music`: `say()` reaches
    TTS over the network. A failure here must degrade to a silent-but-working
    transfer, never turn a hoarse agent into a dropped call.

    Docs: "Speak during long tool calls — if a tool can take more than a
    second, start speaking before it finishes. Use session.say() inside the
    tool to play a short, pre-determined filler line."
    https://docs.livekit.io/agents/logic/tools/design/
    """
    try:
        await session.say(TRANSFER_ANNOUNCEMENT, allow_interruptions=False)
    except Exception as exc:  # noqa: BLE001 - best effort, see docstring
        logger.warning("could not announce the transfer: %s", exc)


def _hold_caller(session) -> None:
    """Disable the caller-facing session's own audio I/O. This does not mute
    the caller's raw media track — only the agent's own pipeline — which is
    exactly what makes it possible for the caller to be heard directly once
    the supervisor is moved into their room later.

    Verified against the manual warm-transfer recipe,
    https://docs.livekit.io/telephony/features/transfers/warm/ ("Place
    caller on hold"): ``customer_session.input.set_audio_enabled(False)`` /
    ``customer_session.output.set_audio_enabled(False)``.
    """
    session.input.set_audio_enabled(False)
    session.output.set_audio_enabled(False)


def _unhold_caller(session) -> None:
    """Restore the caller's audio I/O. Runs from `browser_transfer`'s
    `finally` on any path that did NOT end in a successful transfer, so each
    side is attempted independently and a failure is logged, never
    raised — one broken call must not (a) stop the other side from being
    restored, or (b) raise out of `finally` and replace the function's
    actual return value (the apology/success string) with an unrelated
    exception."""
    for restore in (
        lambda: session.input.set_audio_enabled(True),
        lambda: session.output.set_audio_enabled(True),
    ):
        try:
            restore()
        except Exception as exc:  # noqa: BLE001 - best effort, see docstring
            logger.warning("could not restore caller audio: %s", exc)


def _restore_output_only(session) -> None:
    """Restore ONLY the caller-facing session's output, after a successful
    transfer. Input stays disabled, permanently, for the rest of the call.

    Why: `MoveParticipant` bridges the supervisor directly into the caller's
    room — the caller's raw media track was never muted (see `_hold_caller`),
    so the supervisor can already hear them. If this session's own input were
    re-armed too, its STT/LLM/TTS pipeline would keep listening and speaking
    into the same room, talking over the human it just handed off to. Only
    `output` needs restoring, and only so the agent's own closing line
    ("Introduce the caller to your colleague, then say goodbye...") is
    actually heard before the agent goes deaf.

    Mirrors `_unhold_caller`'s independent per-side try/except: a failure
    here must be logged, not raised, so it cannot replace `browser_transfer`'s
    actual return value in `finally`."""
    try:
        session.output.set_audio_enabled(True)
    except Exception as exc:  # noqa: BLE001 - best effort, see docstring
        logger.warning("could not restore caller output audio: %s", exc)


async def _start_hold_music(room) -> tuple[object, object] | None:
    """Best-effort hold music for the caller. Optional per spec ("if
    straightforward") — any failure here (e.g. no real room to publish a
    track into, as in a unit test) must never block the transfer, so it is
    fully isolated and only logged.

    Returns ``(player, play_handle)`` instead of just the ``PlayHandle`` —
    ``play_handle.stop()`` alone stops playback but never tears down the
    ``BackgroundAudioPlayer`` itself, leaking a published track and mixer
    task per transfer. The caller is responsible for both
    ``play_handle.stop()`` and ``await player.aclose()``.

    Verified against ``BackgroundAudioPlayer``/``BuiltinAudioClip.HOLD_MUSIC``
    (installed source, ``.venv/.../livekit/agents/voice/background_audio.py``),
    the same mechanism ``WarmTransferTask`` itself uses for caller hold audio.
    """
    try:
        player = BackgroundAudioPlayer()
        await player.start(room=room)
        handle = player.play(AudioConfig(BuiltinAudioClip.HOLD_MUSIC, volume=0.8), loop=True)
        return player, handle
    except Exception as exc:  # noqa: BLE001 - a nicety, not a requirement
        logger.warning("could not start hold music: %s", exc)
        return None


async def _connect_briefing_agent(
    session, consult_room_name: str, state: CallState, chat_ctx, client=None
):
    """Connect a small AgentSession + Agent into the consultation room, ready
    to brief the supervisor as soon as they join.

    Verified against the manual warm-transfer recipe's "Create the
    consultation room" / "Connect the TransferAgent to the consultation room"
    steps (https://docs.livekit.io/telephony/features/transfers/warm/), and
    against ``WarmTransferTask._dial_human_agent`` (installed source) for the
    ``room_io.RoomOptions(participant_identity=..., close_on_disconnect=True,
    delete_room_on_close=True)`` shape, which links the session's input to
    the supervisor once they join and cleans the room up when the briefing
    session closes.
    """
    token = _mint_agent_token(consult_room_name, BRIEFING_AGENT_IDENTITY)
    consult_room = rtc.Room()
    await consult_room.connect(settings.livekit_url, token)

    briefing_agent = Agent(
        instructions=_briefing_instructions(state, chat_ctx),
        llm=session.llm,
        stt=session.stt,
        tts=session.tts,
        vad=session.vad,
    )
    briefing_session = AgentSession(
        llm=session.llm,
        stt=session.stt,
        tts=session.tts,
        vad=session.vad,
    )
    await briefing_session.start(
        agent=briefing_agent,
        room=consult_room,
        room_options=room_io.RoomOptions(
            participant_identity=SUPERVISOR_IDENTITY,
            close_on_disconnect=True,
            delete_room_on_close=True,
        ),
    )

    # The private briefing is the one part of Beat 3 nobody watching the demo
    # could ever perceive — it happens in a second room, to one person. Fanning
    # it to the console makes the centrepiece visible without making it public
    # to the caller. Here "assistant" is the briefing agent and "user" is the
    # on-call engineer, which is why the labels differ from the caller room's.
    if client is not None:
        TranscriptReporter(
            client,
            room_name=consult_room_name,
            labels={"assistant": "briefing", "user": "supervisor"},
        ).attach(briefing_session)
    return briefing_session, consult_room


async def _wait_for_supervisor(consult_room, identity: str, timeout: float):
    """Block until ``identity`` joins ``consult_room``, or return ``None``
    after ``timeout`` seconds. Checks already-connected participants first —
    the supervisor may join between token mint and listener attach.

    Verified against ``rtc.Room.on("participant_connected", ...)`` (installed
    source, ``.venv/.../livekit/rtc/room.py``).
    """
    existing = consult_room.remote_participants.get(identity)
    if existing is not None:
        return existing

    loop = asyncio.get_running_loop()
    found: asyncio.Future = loop.create_future()

    def _on_connected(participant) -> None:
        if participant.identity == identity and not found.done():
            found.set_result(participant)

    consult_room.on("participant_connected", _on_connected)
    try:
        return await asyncio.wait_for(found, timeout=timeout)
    except TimeoutError:
        return None
    finally:
        consult_room.off("participant_connected", _on_connected)



async def _wait_until_active(ctx, room_name: str, identity: str, timeout: float) -> bool:
    """Poll until the participant reaches ACTIVE, or give up.

    Why this exists, from a live transfer on 2026-08-26::

        ServerError(code=failed_precondition,
          message=can't move participant out, state: JOINED,
          migrate state: MIGRATE_STATE_COMPLETE, status=412)

    Participant state runs JOINING -> JOINED -> ACTIVE -> DISCONNECTED. The
    room event `ParticipantConnected`, which `_wait_for_supervisor` waits on,
    fires at **JOINED**: the signalling connection is up but media is not. Two
    things follow, and both were seen on that call:

    * `MoveParticipant` refuses — the server will not move a participant out
      before it is ACTIVE.
    * Anything spoken to them lands nowhere, because their audio pipeline is
      not yet running. The supervisor saw the briefing agent arrive and heard
      silence.

    Both are the same bug, so both are fixed by waiting here. Returns False on
    timeout instead of raising, so the caller degrades to the existing
    apologise-and-offer-a-callback path instead of dropping.
    """
    waited = 0.0
    while waited <= timeout:
        try:
            info = await ctx.api.room.get_participant(
                api.RoomParticipantIdentity(room=room_name, identity=identity)
            )
            if info.state == api.ParticipantInfo.State.ACTIVE:
                return True
        except Exception as exc:  # noqa: BLE001 - a lookup failure is a not-ready signal
            logger.debug("supervisor not readable yet: %s", exc)
        await asyncio.sleep(SUPERVISOR_ACTIVE_POLL_S)
        waited += SUPERVISOR_ACTIVE_POLL_S
    return False


HANDOVER_LINE = (
    "My colleague is on the line now and has everything we covered. "
    "I'll leave you with them."
)


async def _hand_over(session, transcript=None, state=None) -> None:
    """Say one fixed line to the caller, then stop being audible — but keep
    listening, so the transcript continues after the human takes over.

    Before this existed, `browser_transfer` returned "Introduce the caller to
    your colleague, then say goodbye" and left the sentence to the model. On a
    live call on 2026-08-27 the model — with a new participant in the room and
    a system prompt telling it to greet callers by name — said *"Hi Sarah,
    I see your account. How can I assist you today?"* to the supervisor who had
    just arrived. A plausible sentence, in the worst possible place.

    Output has to be restored first: the caller is still on hold at this point,
    so an un-restored session speaks into a muted pipe. It is then muted again
    immediately, which is what `_restore_output_only`'s docstring always
    claimed ("goes deaf") but never did — it only ever disabled *input*, so the
    agent could keep talking over the two humans for the rest of the call.

    Muting after the line also makes the model's next turn harmless: the tool
    result still triggers a generation, and it is now inaudible.
    """
    _restore_output_only(session)
    try:
        await session.say(HANDOVER_LINE, allow_interruptions=False)
    except Exception as exc:  # noqa: BLE001 - best effort, as with the announcement
        logger.warning("could not speak the handover line: %s", exc)
    try:
        session.output.set_audio_enabled(False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not mute the agent after handover: %s", exc)

    # Keep transcribing, but never answer again.
    #
    # `state.handed_over` makes `SupportAgent.on_user_turn_completed` report
    # each further turn and then raise `StopResponse`, which ends the turn
    # before the LLM or TTS runs. Re-enabling input is what lets speech-to-text
    # see the audio at all; the output mute above is the backstop, so a failure
    # of that hook costs a silent generation rather than the agent talking over
    # the human who just took the call.
    #
    # Order matters: set the flag BEFORE re-arming input, so a turn that
    # completes between the two lines is stopped rather than answered.
    if state is not None:
        state.handed_over = True
    try:
        session.input.set_audio_enabled(True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not re-arm input for post-handover transcript: %s", exc)

    if transcript is not None:
        with contextlib.suppress(Exception):
            await transcript.report(
                "system",
                "Handed over. The agent is silent from here, and still transcribing.",
            )


async def browser_transfer(ctx, session, state: CallState, client, chat_ctx) -> str:
    """Brief a browser-based supervisor in a private consultation room, then
    move them into the caller's room with ``MoveParticipant``.

    Choreography (see module docstring for why this replaces a SIP dial-out):

    1. Place the caller on hold (disable the session's own audio I/O; best-
       effort hold music) — before anything else. Publishing the summary
       below is an LLM completion (1-3s); the caller must not sit in silence
       while it runs.
    2. Publish the structured summary. Still unconditional with respect to
       the transfer attempt itself — it happens before the consultation room
       is even created, so the record survives a failed or unavailable
       transfer (same guarantee as ``warm_transfer``).
    3. Create a private consultation room and connect a small briefing
       ``AgentSession`` into it.
    4. Notify the console (best-effort) so the operator can join as
       ``supervisor`` from the browser (see ``backend/console/index.html``).
    5. Wait up to ``SUPERVISOR_JOIN_TIMEOUT_S`` for the supervisor to join.
       Nobody joining is degraded gracefully: apologise, offer a callback,
       and — unconditionally, in ``finally`` — take the caller off hold.
    6. Once joined, the briefing agent speaks the summary to them.
    7. ``MoveParticipant`` moves the supervisor into the caller's room.
    8. The briefing agent disconnects (its consultation room is deleted with
       it); the console is told the consultation is over (best-effort, on
       every exit path — see ``_publish_consultation_closed``); the caller's
       audio is restored — output only on a successful transfer (the agent's
       closing line must be heard, then it goes permanently deaf so it
       cannot talk over the supervisor), both sides on any other path.
    """
    if ctx is None or session is None:
        return "Transfer is unavailable in this mode. Apologise and offer a callback."

    caller_room_name = ctx.room.name
    transcript = (
        TranscriptReporter(client, room_name=caller_room_name, labels={})
        if client is not None
        else None
    )
    consult_room_name = f"{CONSULT_ROOM_PREFIX}-{caller_room_name}-{uuid.uuid4().hex[:8]}"

    hold_audio = None
    hold_player = None
    briefing_session = None
    transferred = False
    try:
        # Hold, hold-music start, and the summary publish all live inside the
        # try so the finally below is guaranteed to run and unhold the
        # caller even if any one of them raises — a caller must never be
        # left silently on hold because an exception escaped before the
        # finally was armed.
        await _announce_transfer(session)
        _hold_caller(session)
        started = await _start_hold_music(ctx.room)
        if started is not None:
            hold_player, hold_audio = started

        await _publish_summary(state, chat_ctx, client, llm=getattr(session, "llm", None))

        with contextlib.suppress(Exception):
            await client.post_consultation_ready(consult_room_name, state.customer_name)

        briefing_session, consult_room = await _connect_briefing_agent(
            session, consult_room_name, state, chat_ctx, client
        )

        supervisor = await _wait_for_supervisor(
            consult_room, SUPERVISOR_IDENTITY, timeout=SUPERVISOR_JOIN_TIMEOUT_S
        )
        if supervisor is None:
            logger.info(
                "no supervisor joined %s within %.0fs",
                consult_room_name,
                SUPERVISOR_JOIN_TIMEOUT_S,
            )
            return (
                "Nobody was available to take the transfer. Apologise, tell the "
                "caller a colleague will call them back, and confirm the best "
                "number to reach them."
            )

        # JOINED is not ready. Wait for ACTIVE before speaking to them or
        # asking the server to move them — see `_wait_until_active`.
        if not await _wait_until_active(
            ctx, consult_room_name, SUPERVISOR_IDENTITY, SUPERVISOR_ACTIVE_TIMEOUT_S
        ):
            logger.info(
                "supervisor joined %s but never became ACTIVE within %.0fs",
                consult_room_name,
                SUPERVISOR_ACTIVE_TIMEOUT_S,
            )
            return (
                "Nobody was available to take the transfer. Apologise, tell the "
                "caller a colleague will call them back, and confirm the best "
                "number to reach them."
            )

        await briefing_session.generate_reply(
            instructions=(
                "Greet the supervisor and summarise the call for them so they "
                "are ready to speak with the caller."
            )
        )

        await ctx.api.room.move_participant(
            api.MoveParticipantRequest(
                room=consult_room_name,
                identity=SUPERVISOR_IDENTITY,
                destination_room=caller_room_name,
            )
        )
        logger.info("moved supervisor into caller room %s", caller_room_name)
        transferred = True
        await _hand_over(session, transcript, state)
        return (
            "Transfer complete. You have already handed the caller over and "
            "you are now muted. Say nothing further."
        )
    except Exception as exc:  # noqa: BLE001 - degrade instead of dropping the call
        logger.warning("browser transfer failed: %s", exc)
        return (
            "The transfer did not connect. Apologise, tell the caller a "
            "colleague will call them back, and confirm the best number."
        )
    finally:
        if briefing_session is not None:
            with contextlib.suppress(Exception):
                await briefing_session.aclose()
        if hold_audio is not None:
            with contextlib.suppress(Exception):
                hold_audio.stop()
        if hold_player is not None:
            with contextlib.suppress(Exception):
                await hold_player.aclose()
        with contextlib.suppress(Exception):
            await client.post_consultation_closed(consult_room_name)
        if transferred:
            # Nothing to do. `_hand_over` already restored output, spoke the
            # handover line and muted again. Input stays disabled for the rest
            # of the call: the supervisor is bridged into the caller's room and
            # can already hear them, so re-arming this session's STT/LLM would
            # have it listening and talking over the human it just handed to.
            # Restoring output here would undo the mute and put the agent back
            # into a conversation it has left.
            pass
        else:
            _unhold_caller(session)


# --- warm_transfer / cold_transfer: retained for a bring-your-own SIP trunk,
# not exercised on demo day. See module docstring. ------------------------


async def warm_transfer(ctx, session, state: CallState, client, chat_ctx) -> str:
    """Brief a human, then bridge them in — via SIP dial-out.

    Not used by ``transfer_to_human`` (see ``browser_transfer`` above and the
    module docstring for why). Retained for a customer who brings their own
    outbound SIP trunk in production: LiveKit Phone Numbers is inbound-only,
    so dialling out needs a third-party trunk, and this demo deliberately
    keeps one out. Requires ``SIP_OUTBOUND_TRUNK_ID`` and
    ``SUPERVISOR_PHONE_NUMBER``.

    ``ctx`` is unused here but is part of the transfer interface contract —
    kept for symmetry with ``cold_transfer`` (which does need it) and so a
    future check against ``ctx.room`` can be added without changing the call
    site. Do not delete it in a lint sweep. ``WarmTransferTask`` itself
    resolves the running job context internally and does not need it passed
    in.
    """
    # Publish first, unconditionally: the console card is what the
    # requirement is really about, and it must survive a telephony failure.
    await _publish_summary(state, chat_ctx, client, llm=getattr(session, "llm", None))

    if not settings.supervisor_phone_number or not settings.sip_outbound_trunk_id:
        logger.info("transfer skipped: not configured (missing supervisor number or trunk id)")
        return "Transfer is not configured. Apologise and offer a callback."

    try:
        from livekit.agents.beta.workflows import WarmTransferTask

        # WarmTransferTask holds the caller itself (disables I/O, plays hold
        # music). Do NOT call session.input/output.set_audio_enabled(False).
        result = await WarmTransferTask(
            sip_call_to=settings.supervisor_phone_number,
            sip_trunk_id=settings.sip_outbound_trunk_id,
            chat_ctx=chat_ctx,
            ringing_timeout=30.0,
        )
        logger.info("warm transfer connected human agent %s", result.human_agent_identity)
        return "Transfer complete."
    except Exception as exc:  # noqa: BLE001 - beta API; degrade instead of dropping the call
        logger.warning("warm transfer failed: %s", exc)
        return (
            "The transfer did not connect. Apologise, tell the caller a colleague "
            "will call them back, and confirm the best number."
        )


async def cold_transfer(
    ctx, state: CallState, client, already_published: bool = False
) -> str:
    """SIP REFER. Requires a bring-your-own SIP trunk — NOT supported on
    LiveKit Phone Numbers. Retained for customers who bring their own carrier.

    ``cold_transfer`` has no access to a transcript or an LLM (there is no
    consultation step to brief a human during), so when the summary has not
    already been published (e.g. by a prior ``warm_transfer`` attempt) it
    posts a facts-only summary — built straight from ``CallState`` with no
    inferred intent/sentiment — before attempting the transfer. This keeps
    the "publish before transfer" ordering unconditional on this path too.
    """
    if not already_published:
        await client.post_handoff(summary_from_state(state))
        logger.info("handoff summary published for %s (cold transfer)", state.customer_name)

    sip_participant = next(
        (
            p
            for p in ctx.room.remote_participants.values()
            if p.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
        ),
        None,
    )
    if sip_participant is None:
        return "There is no phone caller to transfer."
    if not settings.supervisor_phone_number:
        return "Transfer is not configured. Apologise and offer a callback."

    try:
        await ctx.api.sip.transfer_sip_participant(
            api.TransferSIPParticipantRequest(
                room_name=ctx.room.name,
                participant_identity=sip_participant.identity,
                transfer_to=f"tel:{settings.supervisor_phone_number}",
            )
        )
        return "Transfer complete."
    except Exception as exc:  # noqa: BLE001
        logger.error("cold transfer failed: %s", exc)
        return "The transfer did not go through. Apologise and offer a callback."
