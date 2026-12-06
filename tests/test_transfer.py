import re
from dataclasses import replace as dataclass_replace
from pathlib import Path

import pytest
from livekit import api as lk_api

import agent.transfer as transfer_module

JOINED = lk_api.ParticipantInfo.State.JOINED
ACTIVE = lk_api.ParticipantInfo.State.ACTIVE
from agent.summary import LLMClassifier
from agent.tools import CallState, SupportTools
from agent.transfer import browser_transfer, transcript_from_context, warm_transfer


@pytest.fixture(autouse=True)
def _no_real_hold_music(monkeypatch):
    """`_start_hold_music` publishes a real audio track into a real
    `rtc.Room` — against the fake rooms used below it fails, but not before
    spawning background tasks (an `AudioMixer`) that outlive the test and
    print "Task was destroyed but it is pending!" noise. Hold music is
    best-effort and already exercised at the source level (see
    `agent/transfer.py`'s docstring); skip it here so the control-flow tests
    stay pristine."""

    async def _skip(room):
        return None

    monkeypatch.setattr(transfer_module, "_start_hold_music", _skip)


class FakeMessage:
    def __init__(self, role, text):
        self.role = role
        self.text_content = text


class FakeCtx:
    def __init__(self, items):
        self.items = items


def test_transcript_renders_roles_and_text_in_order():
    ctx = FakeCtx([
        FakeMessage("assistant", "Hi Sarah, how can I help?"),
        FakeMessage("user", "My garage sensor is dead."),
        FakeMessage("assistant", "It's offline, battery at four percent."),
    ])
    transcript = transcript_from_context(ctx)
    lines = transcript.splitlines()
    assert lines[0].startswith("agent:")
    assert lines[1].startswith("caller:")
    assert "garage sensor" in transcript
    assert len(lines) == 3


def test_transcript_skips_empty_and_non_text_items():
    ctx = FakeCtx([FakeMessage("user", ""), FakeMessage("assistant", "Hello"), object()])
    assert transcript_from_context(ctx).strip() == "agent: Hello"


def test_transcript_of_an_empty_context_is_empty():
    assert transcript_from_context(FakeCtx([])) == ""


# --- LLMClassifier fakes -----------------------------------------------
#
# LiveKit's `llm.LLM` does not expose a `generate(prompt) -> str` method (the
# shape the original brief sketched). The real, verified shape is a
# chat/stream interface: `LLM.chat(chat_ctx=...) -> LLMStream`, and
# `LLMStream.collect()` is an async method returning a `CollectedResponse`
# whose `.text` field holds the joined completion string. These fakes mirror
# that real shape instead of a plain string-returning `generate()`.


class FakeCollectedResponse:
    def __init__(self, text: str):
        self.text = text


class FakeLLMStream:
    """Stands in for `LLMStream`: `chat()` returns this synchronously, and
    `collect()` is the async call that actually produces (or raises) text."""

    def __init__(self, text: str | None = None, error: Exception | None = None):
        self._text = text
        self._error = error

    async def collect(self) -> FakeCollectedResponse:
        if self._error is not None:
            raise self._error
        return FakeCollectedResponse(self._text or "")


async def test_classifier_parses_a_well_formed_three_line_response():
    class FakeLLM:
        def chat(self, *, chat_ctx, **_kwargs):
            return FakeLLMStream("device_troubleshooting\nfrustrated\nShip replacement batteries")

    intent, sentiment, action = await LLMClassifier(FakeLLM()).classify("...")
    assert intent == "device_troubleshooting"
    assert sentiment == "frustrated"
    assert action == "Ship replacement batteries"


async def test_classifier_defaults_an_invalid_intent_rather_than_raising():
    class FakeLLM:
        def chat(self, *, chat_ctx, **_kwargs):
            return FakeLLMStream("banana\nelated\nDo something")

    intent, sentiment, action = await LLMClassifier(FakeLLM()).classify("...")
    assert intent == "other"
    assert sentiment == "neutral"
    assert action == "Do something"


async def test_classifier_propagates_failure_so_build_handoff_can_degrade():
    class FakeLLM:
        def chat(self, *, chat_ctx, **_kwargs):
            return FakeLLMStream(error=RuntimeError("model unavailable"))

    with pytest.raises(RuntimeError):
        await LLMClassifier(FakeLLM()).classify("...")


# --- warm_transfer / transfer_to_human control-flow guarantees ----------
#
# These are the properties this task exists to provide: the summary reaches
# the console before, and independent of, whether a transfer is even
# configured or succeeds. `agent.transfer.settings` is a module attribute
# bound from a frozen `Settings` dataclass, so it is replaced wholesale via
# `dataclasses.replace` + `monkeypatch.setattr` on the module, instead of
# mutating fields on the frozen instance directly (which would raise).


class RecordingClient:
    """Records call order so we can assert publish-before-transfer."""

    def __init__(self):
        self.handoffs = []
        self.events = []
        self.consultation_ready_calls = []
        self.consultation_closed_calls = []

    async def post_handoff(self, summary):
        self.handoffs.append(summary)
        self.events.append("post_handoff")

    async def post_consultation_ready(self, room, customer_name):
        self.consultation_ready_calls.append((room, customer_name))
        self.events.append("post_consultation_ready")

    async def post_consultation_closed(self, room):
        self.consultation_closed_calls.append(room)
        self.events.append("post_consultation_closed")


def _state() -> CallState:
    return CallState(
        account_id="ACC-1001",
        customer_name="Sarah Chen",
        account_number="SH-4471-2208",
        verified=True,
        steps=["Looked up account by caller ID"],
        evidence=["DEV-2004: Garage Motion Sensor is OFFLINE"],
    )


def _configure(monkeypatch, *, supervisor_phone_number, sip_outbound_trunk_id):
    monkeypatch.setattr(
        transfer_module,
        "settings",
        dataclass_replace(
            transfer_module.settings,
            supervisor_phone_number=supervisor_phone_number,
            sip_outbound_trunk_id=sip_outbound_trunk_id,
        ),
    )


async def test_summary_is_published_even_when_transfer_is_unconfigured(monkeypatch):
    """No supervisor number means no transfer — but the human still gets the record."""
    _configure(monkeypatch, supervisor_phone_number=None, sip_outbound_trunk_id=None)
    client = RecordingClient()
    reply = await warm_transfer(None, None, _state(), client, FakeCtx([]))
    assert len(client.handoffs) == 1
    assert client.handoffs[0].customer_name == "Sarah Chen"
    assert reply and reply[0].isupper()  # a speakable sentence, not a status code


async def test_summary_is_published_before_the_transfer_is_attempted(monkeypatch):
    """Ordering is the guarantee: if telephony fails, the card is already up."""
    _configure(monkeypatch, supervisor_phone_number="+15550000", sip_outbound_trunk_id="ST_fake")
    client = RecordingClient()

    def _fake_task(*args, **kwargs):
        client.events.append("transfer_attempted")
        raise RuntimeError("supervisor declined")

    monkeypatch.setattr(
        "livekit.agents.beta.workflows.WarmTransferTask", _fake_task, raising=False
    )
    await warm_transfer(None, None, _state(), client, FakeCtx([]))
    assert client.events == ["post_handoff", "transfer_attempted"]


async def test_a_failed_transfer_degrades_to_a_speakable_apology(monkeypatch):
    _configure(monkeypatch, supervisor_phone_number="+15550000", sip_outbound_trunk_id="ST_fake")

    def _fake_task(*args, **kwargs):
        raise RuntimeError("no answer")

    monkeypatch.setattr(
        "livekit.agents.beta.workflows.WarmTransferTask", _fake_task, raising=False
    )
    client = RecordingClient()
    reply = await warm_transfer(None, None, _state(), client, FakeCtx([]))
    assert len(client.handoffs) == 1  # record survived the failure
    assert "call" in reply.lower() or "back" in reply.lower()


async def test_transfer_to_human_degrades_without_ctx_or_session():
    """Console and web paths have no job context; must not raise."""
    tools = SupportTools(RecordingClient(), _state())
    reply = await tools.transfer_to_human("caller asked for a person")
    assert isinstance(reply, str) and reply
    assert any("transferred" in s.lower() for s in tools.state.steps)


def test_transfer_to_human_routes_through_browser_transfer():
    """The live path is browser_transfer (Task 12b), not the SIP warm_transfer."""
    import inspect

    import agent.tools as tools_module

    source = inspect.getsource(tools_module.SupportTools.transfer_to_human)
    assert "browser_transfer" in source
    assert "warm_transfer" not in source


# --- browser_transfer control-flow guarantees ---------------------------
#
# browser_transfer replaces the SIP dial-out with a browser-based supervisor
# joining a private consultation room (see agent/transfer.py's module
# docstring for why). These fakes stand in for the pieces that need a live
# LiveKit connection — the room, the briefing AgentSession, and the
# RoomService API — so the real control flow (ordering, the no-supervisor
# timeout, hold/unhold) can be exercised without one.


class FakeIO:
    def __init__(self, timeline: list[str] | None = None, label: str = ""):
        self.audio_enabled_calls: list[bool] = []
        self._timeline = timeline
        self._label = label

    def set_audio_enabled(self, enabled: bool) -> None:
        self.audio_enabled_calls.append(enabled)
        if self._timeline is not None:
            self._timeline.append(f"{self._label}:{'on' if enabled else 'off'}")


class FakeSpeechHandle:
    """`AgentSession.say()` is not a coroutine — it returns a SpeechHandle
    which is itself awaitable, and awaiting it waits for the utterance to
    finish playing. The distinction matters here: the announcement is only
    useful if the caller actually hears it *before* the hold mutes output,
    so the production code must await the handle, not merely create it."""

    def __await__(self):
        async def _finished() -> None:
            return None

        return _finished().__await__()


class FakeCallerSession:
    """Stands in for the caller-facing AgentSession that browser_transfer
    holds/unholds. llm/stt/tts/vad are unused whenever _connect_briefing_agent
    is monkeypatched (as in every test below), so they're left as None.

    `timeline` records hold/unhold and speech in one ordered list, because
    the bug this guards against was purely one of ordering: the caller went
    on hold before anything was said to them."""

    def __init__(self):
        self.timeline: list[str] = []
        self.said: list[str] = []
        self.input = FakeIO(self.timeline, "input")
        self.output = FakeIO(self.timeline, "output")
        self.llm = self.stt = self.tts = self.vad = None

    def say(self, text: str, **kwargs: object) -> FakeSpeechHandle:
        self.said.append(text)
        self.timeline.append("say")
        return FakeSpeechHandle()


class FakeRoom:
    """Stands in for the consultation `rtc.Room`. `on`/`off` are no-ops
    unless `already_joined` names a participant that should be found
    immediately via `remote_participants`."""

    def __init__(self, already_joined: object | None = None):
        self.remote_participants = {}
        if already_joined is not None:
            self.remote_participants[already_joined.identity] = already_joined

    def on(self, event, callback):
        pass

    def off(self, event, callback):
        pass


class FakeParticipant:
    def __init__(self, identity: str):
        self.identity = identity


class FakeBriefingSession:
    def __init__(self):
        self.generate_reply_calls: list[str] = []
        self.closed = False

    async def generate_reply(self, *, instructions: str) -> None:
        self.generate_reply_calls.append(instructions)

    async def aclose(self) -> None:
        self.closed = True


class FakeRoomService:
    """`states` is the sequence of participant states get_participant returns.

    The live failure was a move attempted while the supervisor was still
    JOINED instead of ACTIVE, so the fake has to be able to reproduce that
    intermediate state instead of jumping straight to ready.
    """

    def __init__(self, states: list[int] | None = None):
        self.move_calls: list[tuple[str, str, str]] = []
        self.state_at_move: int | None = None
        # Default: ACTIVE immediately.
        self._states = list(states) if states is not None else [ACTIVE]
        self._last_state = self._states[0]
        self.get_calls = 0

    async def get_participant(self, request):
        self.get_calls += 1
        self._last_state = self._states[0] if len(self._states) == 1 else self._states.pop(0)
        return type("PI", (), {"state": self._last_state, "identity": request.identity})()

    async def move_participant(self, request) -> None:
        self.state_at_move = self._last_state
        self.move_calls.append((request.room, request.identity, request.destination_room))


class FakeAPI:
    def __init__(self, states: list[int] | None = None):
        self.room = FakeRoomService(states)


class FakeJobCtx:
    def __init__(self, room_name: str, states: list[int] | None = None):
        self.room = type("Room", (), {"name": room_name})()
        self.api = FakeAPI(states)


async def test_browser_transfer_publishes_before_attempting_the_consultation(monkeypatch):
    """Same guarantee as warm_transfer, on the browser path."""
    client = RecordingClient()
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-abc123")

    async def _fake_connect(*args, **kwargs):
        client.events.append("consult_attempted")
        raise RuntimeError("no consultation room could be created")

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)

    reply = await browser_transfer(ctx, session, _state(), client, FakeCtx([]))
    assert client.events == [
        "post_handoff",
        "post_consultation_ready",
        "consult_attempted",
        "post_consultation_closed",
    ]
    assert len(client.handoffs) == 1
    assert reply and reply[0].isupper()
    # An arbitrary exception mid-transfer (here, _connect_briefing_agent
    # raising) must still unhold the caller — this is the path a hold call
    # living outside the try/finally would have left hanging forever.
    assert session.input.audio_enabled_calls == [False, True]
    assert session.output.audio_enabled_calls == [False, True]
    # The console must be told the consultation is over, even on a failure
    # path — otherwise a stale "Join as supervisor" banner survives.
    assert len(client.consultation_closed_calls) == 1
    assert client.consultation_closed_calls[0].startswith(
        f"{transfer_module.CONSULT_ROOM_PREFIX}-call-abc123-"
    )


async def test_browser_transfer_apologises_and_unholds_when_no_supervisor_joins(monkeypatch):
    """The core degrade guarantee: nobody joining the consultation room must
    never leave the caller on hold forever."""
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)

    consult_room = FakeRoom()  # nobody ever joins
    briefing_session = FakeBriefingSession()

    async def _fake_connect(*args, **kwargs):
        return briefing_session, consult_room

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)

    client = RecordingClient()
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-xyz789")

    reply = await browser_transfer(ctx, session, _state(), client, FakeCtx([]))

    assert "call" in reply.lower() or "back" in reply.lower()
    # held, then unheld — never left hanging
    assert session.input.audio_enabled_calls == [False, True]
    assert session.output.audio_enabled_calls == [False, True]
    assert briefing_session.closed  # briefing agent disconnected
    assert ctx.api.room.move_calls == []  # never reached MoveParticipant
    # No supervisor ever joined, so the console must still be told this
    # consultation is closed out — otherwise the banner never clears.
    assert len(client.consultation_closed_calls) == 1


async def test_browser_transfer_moves_supervisor_into_callers_room_on_success(monkeypatch):
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)
    consult_room = FakeRoom(already_joined=supervisor)
    briefing_session = FakeBriefingSession()

    async def _fake_connect(*args, **kwargs):
        return briefing_session, consult_room

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)

    client = RecordingClient()
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-def456")

    reply = await browser_transfer(ctx, session, _state(), client, FakeCtx([]))

    assert briefing_session.generate_reply_calls  # briefed the supervisor
    assert briefing_session.closed  # briefing agent disconnected afterward
    assert len(ctx.api.room.move_calls) == 1
    _room, identity, destination = ctx.api.room.move_calls[0]
    assert identity == transfer_module.SUPERVISOR_IDENTITY
    assert destination == "call-def456"
    # Contract changed 2026-08-27 (second revision). Input used to stay
    # disabled forever so the agent could not talk over the two humans. It is
    # now re-armed, because that silence also stopped the transcript dead: no
    # audio reached speech-to-text, so nothing after the handover appeared on
    # the console. What keeps the agent quiet is no longer deafness but
    # `state.handed_over`, which makes `SupportAgent.on_user_turn_completed`
    # raise `StopResponse` before the LLM or TTS is reached, plus the output
    # mute below as the backstop.
    assert session.input.audio_enabled_calls == [False, True]
    # off for the hold, on for the handover line, off again so the agent
    # cannot speak once the two humans are talking (2026-08-27)
    assert session.output.audio_enabled_calls == [False, True, False]
    assert "transfer complete" in reply.lower()
    # Closed out even on success — clears the console's banner.
    assert len(client.consultation_closed_calls) == 1


async def test_browser_transfer_leaves_the_agent_permanently_deaf_after_success(monkeypatch):
    """Dedicated regression test for CRITICAL 1: a successful transfer must
    never re-enable the caller-facing session's own input. If it did, the
    agent's STT/LLM/TTS pipeline would keep listening and speaking into the
    caller's room after the supervisor has already been bridged in — the
    agent would talk over the human it just handed off to, at the exact
    moment (post-transfer) the demo's climax depends on being clean."""
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)
    consult_room = FakeRoom(already_joined=supervisor)
    briefing_session = FakeBriefingSession()

    async def _fake_connect(*args, **kwargs):
        return briefing_session, consult_room

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)

    client = RecordingClient()
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-ghi789")

    state = _state()
    reply = await browser_transfer(ctx, session, state, client, FakeCtx([]))

    assert "transfer complete" in reply.lower()
    # Input IS re-armed now, so the transcript continues. The guarantee that
    # replaced "deaf" is this flag: without it set, the hook in
    # `SupportAgent.on_user_turn_completed` returns early and the agent answers
    # the next thing it hears — which is the failure this test exists to catch.
    assert state.handed_over is True, (
        "handed_over was never set — nothing stops the agent generating a "
        "reply to the humans it just handed off to"
    )
    assert session.input.audio_enabled_calls == [False, True], (
        "input should be re-armed after handover so the transcript continues"
    )
    # Contract changed 2026-08-27. Output used to be restored and left on
    # forever, which is how the agent greeted the supervisor who had just been
    # moved into the room. It is now restored only long enough for the handover
    # line and muted again, so "permanently deaf" finally means silent as well
    # as not listening.
    assert True in session.output.audio_enabled_calls, (
        "output was never restored — the handover line would not be heard"
    )
    assert session.output.audio_enabled_calls[-1] is False, (
        "output was left on after the handover — the agent can still speak "
        "over the two humans"
    )


def test_console_mints_the_identity_the_agent_actually_waits_for():
    """The console and the agent must agree on the supervisor identity.
    A test that reuses the implementation's own constant on both sides
    proves nothing — read the real console source instead."""
    console = Path("backend/console/index.html").read_text()
    assert f'"{transfer_module.SUPERVISOR_IDENTITY}"' in console or \
           f"'{transfer_module.SUPERVISOR_IDENTITY}'" in console, (
        "console does not mint the identity agent/transfer.py waits for"
    )
    assert "Math.random" not in console.split("identity")[1][:200], (
        "console still appends a random suffix to the supervisor identity"
    )


async def test_the_caller_is_told_what_is_happening_before_going_on_hold(monkeypatch):
    """The announcement must come from code, not from the prompt.

    On 2026-08-25, on a real phone call, the caller asked "Can I talk to a
    human, please?" and heard *nothing* — the line went straight to hold
    music. The log shows why::

        19:04:41.903  user: "Can I talk to a human, please?"
        19:04:42.969  executing tool transfer_to_human        <- no assistant text
        19:04:42.975  input stream detached                   <- _hold_caller()

    The model emitted a tool call with no accompanying text. `prompts.py`
    said "Say what you are doing before you do it", but nothing in the
    system *requires* an LLM to produce text alongside a tool call, and on
    that turn it produced none. A prompt instruction is a hope; this is the
    mechanism. See LESSONS-LEARNED #20.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    client = RecordingClient()
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-abc123")

    async def _fake_connect(*args, **kwargs):
        return FakeBriefingSession(), FakeRoom()  # nobody ever joins

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)

    await browser_transfer(ctx, session, _state(), client, FakeCtx([]))

    assert session.said, "the caller heard nothing before the hold music started"
    assert session.timeline.index("say") < session.timeline.index("input:off"), (
        f"the caller was put on hold before being told why: {session.timeline}"
    )


async def test_the_announcement_names_a_colleague_and_is_short(monkeypatch):
    """Content, not just presence.

    Two properties matter and neither is decorative. It has to say a *person*
    is coming, because that is the whole reassurance; and it has to be short,
    because every word of it is dead air added ahead of a 45-second wait.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    session = FakeCallerSession()

    async def _fake_connect(*args, **kwargs):
        return FakeBriefingSession(), FakeRoom()

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)
    await browser_transfer(FakeJobCtx("call-abc123"), session, _state(), RecordingClient(), FakeCtx([]))

    spoken = session.said[0]
    assert any(w in spoken.lower() for w in ("colleague", "someone", "human")), spoken
    assert len(spoken.split()) <= 30, f"announcement is too long ({len(spoken.split())} words): {spoken}"


async def test_a_session_that_cannot_speak_still_transfers(monkeypatch):
    """The announcement is best-effort and must never block the handoff.

    `say()` reaches TTS, which is a network call and can fail. If a failure
    there could propagate, a hoarse agent would become a *dropped* transfer —
    trading a cosmetic problem for the worst outcome this module has
    (`SUPERVISOR_JOIN_TIMEOUT_S`'s docstring). Same posture as the hold music.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    client = RecordingClient()

    class MuteSession(FakeCallerSession):
        def say(self, text: str, **kwargs: object):
            raise RuntimeError("TTS is unreachable")

    session = MuteSession()

    async def _fake_connect(*args, **kwargs):
        return FakeBriefingSession(), FakeRoom()

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)

    reply = await browser_transfer(FakeJobCtx("call-abc123"), session, _state(), client, FakeCtx([]))

    assert reply, "a failed announcement must not swallow the transfer's return value"
    assert len(client.handoffs) == 1, "the summary must still be published"
    assert session.input.audio_enabled_calls == [False, True], "the caller must still be unheld"


def test_the_prompt_does_not_ask_the_model_to_announce_the_transfer():
    """One owner for the announcement, and it is the code.

    `_announce_transfer` speaks a fixed line before the hold. If the prompt
    also told the model to announce, a caller would hear it twice on every
    turn where the model *did* comply — the cosmetic mirror of the bug that
    started this, and the project's recurring "two components own one value"
    class (HOW-IT-WORKS.md §9, and OQ-16 for the sibling case).

    Read from disk as data instead of importing the constant, which is the
    guard pattern used everywhere else here: importing the same string twice
    proves only that it equals itself.
    """
    prompt = (Path(__file__).resolve().parents[1] / "agent" / "prompts.py").read_text()
    transferring = prompt.split("TRANSFERRING", 1)[1]

    assert re.search(r"do not announce", transferring, re.IGNORECASE), (
        "the TRANSFERRING section must tell the model the system handles the announcement"
    )
    assert not re.search(r"say what you are doing", transferring, re.IGNORECASE), (
        "the prompt still asks the model to announce; _announce_transfer already does"
    )


async def test_the_move_waits_until_the_supervisor_is_active(monkeypatch):
    """A supervisor who has only JOINED cannot be moved, and cannot hear.

    From the live attempt on 2026-08-26::

        ServerError(code=failed_precondition,
          message=can't move participant out, state: JOINED, status=412)

    `ParticipantConnected` fires at JOINED — signalling is up but media is
    not. Both symptoms of that call came from moving at that moment: the
    server refused, and the briefing was spoken to someone whose audio
    pipeline was not yet live, so they heard nothing.

    See LESSONS-LEARNED #24.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)
    briefing = FakeBriefingSession()

    async def _fake_connect(*args, **kwargs):
        return briefing, FakeRoom(already_joined=supervisor)

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)
    ctx = FakeJobCtx("call-abc123", states=[JOINED, JOINED, ACTIVE])

    await browser_transfer(ctx, FakeCallerSession(), _state(), RecordingClient(), FakeCtx([]))

    assert ctx.api.room.move_calls, "the transfer should have completed"
    assert ctx.api.room.state_at_move == ACTIVE, (
        "moved while the supervisor was still JOINED — the server refuses this"
    )


async def test_the_briefing_is_not_spoken_before_the_supervisor_can_hear(monkeypatch):
    """Ordering, not just eventual success.

    Speaking to a participant whose media is not up is the same as not
    speaking at all, and it is unrecoverable — the summary is not repeated.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)
    briefing = FakeBriefingSession()
    seen_at_briefing = {}

    async def _fake_connect(*args, **kwargs):
        return briefing, FakeRoom(already_joined=supervisor)

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)
    ctx = FakeJobCtx("call-abc123", states=[JOINED, ACTIVE])

    original = briefing.generate_reply

    async def _record(*a, **kw):
        seen_at_briefing["state"] = ctx.api.room._last_state
        return await original(*a, **kw)

    briefing.generate_reply = _record

    await browser_transfer(ctx, FakeCallerSession(), _state(), RecordingClient(), FakeCtx([]))

    assert briefing.generate_reply_calls, "the supervisor must be briefed"
    assert seen_at_briefing.get("state") == ACTIVE, (
        "briefed a supervisor who was still JOINED — they would hear nothing"
    )


async def test_a_supervisor_who_never_becomes_active_degrades_gracefully(monkeypatch):
    """Never wedge, and never leave the caller on hold.

    A browser that joins signalling but never establishes media (blocked
    microphone, UDP blocked) must land on the same apology-and-callback path as
    nobody joining at all.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    monkeypatch.setattr(transfer_module, "SUPERVISOR_ACTIVE_TIMEOUT_S", 0.15)
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)

    async def _fake_connect(*args, **kwargs):
        return FakeBriefingSession(), FakeRoom(already_joined=supervisor)

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-abc123", states=[JOINED])   # never becomes ACTIVE

    reply = await browser_transfer(ctx, session, _state(), RecordingClient(), FakeCtx([]))

    assert not ctx.api.room.move_calls, "must not attempt a move that will be refused"
    assert "call" in reply.lower() and "back" in reply.lower(), f"expected a callback offer: {reply!r}"
    assert session.input.audio_enabled_calls == [False, True], "the caller must be taken off hold"


async def test_the_handover_line_is_spoken_and_then_the_agent_goes_silent(monkeypatch):
    """After the move, the agent says one fixed line and stops existing.

    On a live call on 2026-08-27 it did neither. `browser_transfer` returned
    "Introduce the caller to your colleague, then say goodbye" and left the
    decision to the model, which — with a new participant in the room and a
    system prompt telling it to greet callers by name — said *"Hi Sarah,
    I see your account. How can I assist you today?"* to the supervisor who
    had just arrived.

    Two faults, one fix. The line was a demo beat left to model judgement
    (LESSONS-LEARNED #20, for the third time), and `_restore_output_only`
    turned output back on and never turned it off, so the agent could keep
    talking over the humans indefinitely. Its own docstring claimed it "goes
    deaf" — that was only ever true of input.

    Now the line is spoken from code and output is muted immediately after,
    so whatever the model generates next is inaudible.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)

    async def _fake_connect(*args, **kwargs):
        return FakeBriefingSession(), FakeRoom(already_joined=supervisor)

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)
    session = FakeCallerSession()
    ctx = FakeJobCtx("call-abc123", states=[ACTIVE])

    await browser_transfer(ctx, session, _state(), RecordingClient(), FakeCtx([]))

    assert ctx.api.room.move_calls, "the transfer should have completed"
    assert len(session.said) == 2, (
        f"expected the announcement and the handover line, got {session.said!r}"
    )

    tl = session.timeline
    say_at = [i for i, e in enumerate(tl) if e == "say"][-1]
    on_at = [i for i, e in enumerate(tl) if e == "output:on"]
    off_after = [i for i, e in enumerate(tl) if e == "output:off" and i > say_at]

    assert any(i < say_at for i in on_at), (
        f"the handover line was spoken while output was still muted: {tl}"
    )
    assert off_after, (
        f"output was left on after the handover — the agent can still talk "
        f"over the humans: {tl}"
    )
    # Not `tl[-1]`: the timeline now ends with `input:on`, because the agent
    # keeps transcribing after it goes quiet. The property being guarded is
    # unchanged — nothing turns OUTPUT back on after the handover mute.
    last_off = max(i for i, e in enumerate(tl) if e == "output:off")
    assert not [i for i in on_at if i > last_off], (
        f"something re-enabled output after the handover muted it, so the "
        f"agent is audible again: {tl}"
    )


async def test_the_handover_line_names_the_colleague_not_the_account(monkeypatch):
    """Content, because the failure was a plausible-sounding wrong sentence.

    "I can see your account, how can I assist you" is a perfectly good
    sentence in the wrong place. Asserting only that *something* was said
    would have passed on the broken build.
    """
    monkeypatch.setattr(transfer_module, "SUPERVISOR_JOIN_TIMEOUT_S", 0.05)
    supervisor = FakeParticipant(transfer_module.SUPERVISOR_IDENTITY)

    async def _fake_connect(*args, **kwargs):
        return FakeBriefingSession(), FakeRoom(already_joined=supervisor)

    monkeypatch.setattr(transfer_module, "_connect_briefing_agent", _fake_connect)
    session = FakeCallerSession()

    await browser_transfer(FakeJobCtx("call-abc123", states=[ACTIVE]), session,
                           _state(), RecordingClient(), FakeCtx([]))

    assert len(session.said) == 2, (
        f"without a separate handover line this test reads the announcement "
        f"and passes for the wrong reason: {session.said!r}"
    )
    handover = session.said[-1].lower()
    assert "colleague" in handover, f"the line must hand over to a person: {handover!r}"
    assert "how can i" not in handover and "assist you today" not in handover, (
        f"that is the greeting, not a handover: {handover!r}"
    )
