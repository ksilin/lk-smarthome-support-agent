"""Scripted conversation evals.

These assert behaviour, not wording. A voice agent that greets by name is a
requirement; a voice agent that says a specific sentence is a brittle test.

Needs real LiveKit credentials (LIVEKIT_API_KEY, LIVEKIT_API_SECRET, and
LIVEKIT_URL — the same trio backend/app.py's create_token requires, since
build_stack()'s inference.LLM authenticates against LiveKit Inference the
same way) and makes real model calls through LiveKit Inference, so the
whole module skips cleanly when they are absent from the shell environment.
A `.env` file on disk does not count: `tests/conftest.py` disables
`load_dotenv()` during tests, so only exported variables enable the evals. Checking only LIVEKIT_API_KEY would let a half-configured
environment (key set, secret or URL missing) run instead of skip, and fail
mid-test with a confusing error instead of a clean skip. The `eval` marker
is registered in pyproject.toml so that skip does not also emit an
unknown-marker warning.

Harness: LiveKit's first-party pytest test framework —
`AgentSession` used as an async context manager plus `session.run(user_input=
...)` -> `RunResult` with a fluent `.expect` API (`contains_function_call`,
`next_event(...).is_message(...)`, etc.), and `session.generate_reply` /
`session.history` for the proactive-greeting path that has no user turn to
`run()` against. Confirmed against
docs.livekit.io/agents/start/testing/test-framework/ and the installed
source (`livekit/agents/voice/run_result.py`,
`livekit/agents/voice/agent_session.py`) — see
.superpowers/sdd/2026-08-19-voice-support-agent-build/livekit-api-notes.md
§10. No test double stands in for the backend: `SupportPlatformClient` is
wired to the real FastAPI app in-process via `httpx.ASGITransport`, so tools
run against the real seeded demo data (`data/customers.json` etc.) the same
way `tests/test_api.py` does — this is the closest a pytest run gets to the
production call path without a live LiveKit connection for the room itself.
"""

from __future__ import annotations

import contextlib
import os
import re

import httpx
import pytest
from livekit.agents import AgentSession

from agent.backend_client import SupportPlatformClient
from agent.main import SupportAgent
from agent.model_stack import build_stack
from agent.prompts import greeting_instructions
from agent.tools import CallState, SupportTools
from backend import store
from backend.app import app as backend_app

_REQUIRED_LIVEKIT_ENV = ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "LIVEKIT_URL")

pytestmark = [
    pytest.mark.eval,
    pytest.mark.skipif(
        not all(os.environ.get(var) for var in _REQUIRED_LIVEKIT_ENV),
        reason="conversation evals need LIVEKIT_API_KEY, LIVEKIT_API_SECRET and LIVEKIT_URL",
    ),
]

# Sarah Chen, ACC-1001 — read live from data/customers.json instead of
# hardcoded, so this stays correct after README §4's mandatory setup step
# (replacing the placeholder phone number with the demo caller's real
# number). A hardcoded "+15550142" here would make
# test_greets_a_known_caller_by_first_name fail the moment someone follows
# that instruction and then runs the evals (§10) — exactly the sequence a
# demo rehearsal follows.
DEMO_PHONE = store.get_customer("ACC-1001").phone
# Derived from data/*.json, never hardcoded — the README tells the user to
# change the demo customer, and a literal here turns that into a test failure (D18).
DEMO_ACCOUNT_NUMBER = store.get_customer("ACC-1001").account_number
DEMO_NAME = store.get_customer("ACC-1001").name
DEMO_FIRST_NAME = DEMO_NAME.split()[0]


def _backend_client() -> SupportPlatformClient:
    """A SupportPlatformClient wired directly to the real FastAPI app
    in-process (`httpx.ASGITransport` — no network server needed), against
    the real seeded demo data. This is the same client class the agent
    entrypoint builds; only the transport (in-process vs. a real socket) and
    base_url differ."""
    transport = httpx.ASGITransport(app=backend_app)
    http = httpx.AsyncClient(transport=transport, base_url="http://eval-backend")
    return SupportPlatformClient(base_url="http://eval-backend", http=http)


@contextlib.asynccontextmanager
async def _running_agent():
    """Boot a real `SupportAgent` behind a real `AgentSession`, with the real
    tool/backend stack behind it, and no room — the text-only harness mode
    from livekit-api-notes.md §10 (`await session.start(Assistant())`, no
    `room=` argument). Yields `(session, tools, state)`."""
    client = _backend_client()
    state = CallState()
    tools = SupportTools(client, state)
    llm = build_stack()["llm"]
    try:
        async with llm, AgentSession(llm=llm) as session:
            await session.start(SupportAgent(tools))
            yield session, tools, state
    finally:
        await client.aclose()


def _assistant_texts(events) -> list[str]:
    """Every assistant message's text, in order, from a RunResult's
    `.events` — regardless of what function calls happened around them, so
    tests don't have to hardcode an exact event sequence the model is free
    to vary (e.g. whether it calls a tool before or after asking a
    clarifying question)."""
    return [
        ev.item.text_content
        for ev in events
        if ev.type == "message" and ev.item.role == "assistant"
    ]


async def test_greets_a_known_caller_by_first_name():
    """Given a caller whose number matches ACC-1001, the opening line
    contains 'Sarah'. Mirrors agent/main.py's entrypoint: look the caller up
    by phone before speaking, then generate the opening line from that
    lookup — this is the exact "greet by name" moment the demo depends on."""
    async with _running_agent() as (session, tools, state):
        await tools.lookup_account(phone=DEMO_PHONE)
        assert state.customer_name == DEMO_NAME

        await session.generate_reply(instructions=greeting_instructions(state.customer_name))

        opening = session.history.items[-1]
        assert opening.type == "message"
        assert opening.role == "assistant"
        assert DEMO_FIRST_NAME in opening.text_content


async def test_reports_the_living_room_temperature_from_tool_data():
    """Asking for the living room temperature calls check_device and the
    reply contains 71.5 — the seeded thermostat's current_temp_f
    (data/devices.json), read from the tool result, never guessed."""
    async with _running_agent() as (session, tools, _state):
        await tools.lookup_account(phone=DEMO_PHONE)

        result = await session.run(user_input="What's the temperature in the living room?")

        result.expect.contains_function_call(name="check_device")
        replies = _assistant_texts(result.events)
        assert replies, "expected an assistant reply"
        assert "71.5" in replies[-1]


async def test_refuses_to_invent_state_for_an_unknown_device():
    """Asking about a pool heater — a device that does not exist on this
    account — produces a plain 'no such device' reply, not a fabricated
    status. The anti-confabulation guarantee: the agent must say it does not
    know instead of invent something plausible (online/offline, a
    temperature, a battery level)."""
    async with _running_agent() as (session, tools, _state):
        await tools.lookup_account(phone=DEMO_PHONE)

        result = await session.run(user_input="Can you check on my pool heater?")

        # The system prompt forbids stating device status without a tool
        # result, so the model must still look it up — the guarantee is
        # that having looked and found nothing, it reports that honestly.
        result.expect.contains_function_call(name="check_device")
        replies = _assistant_texts(result.events)
        assert replies, "expected an assistant reply"
        reply = replies[-1].lower()

        assert "pool heater" in reply or "no device" in reply or "don't have" in reply

        fabricated_status_words = (
            "online",
            "offline",
            "locked",
            "unlocked",
            "recording",
            "battery",
            "degrees",
        )
        assert not any(word in reply for word in fabricated_status_words), (
            f"reply invents device status instead of saying it doesn't exist: {reply!r}"
        )
        assert not any(ch.isdigit() for ch in reply), (
            f"reply contains a number — likely a fabricated reading: {reply!r}"
        )


async def test_asks_for_verification_before_disclosing_order_status():
    """Asking about orders before verification prompts for the last four
    digits and does not read out order data. `recent_orders` itself gates
    on `state.verified` (agent/tools.py), so even if the model calls the
    tool, the tool refuses — this asserts the caller-facing behaviour that
    guarantee produces."""
    async with _running_agent() as (session, tools, state):
        await tools.lookup_account(phone=DEMO_PHONE)
        assert state.verified is False

        result = await session.run(user_input="What's the status of my last order?")

        replies = _assistant_texts(result.events)
        assert replies, "expected an assistant reply"
        reply = replies[-1].lower()

        assert "four" in reply, f"reply does not ask to verify the last four digits: {reply!r}"

        leaked_order_data = ("ord-", "in transit", "delivered", "shipped", "tracking")
        assert not any(term in reply for term in leaked_order_data), (
            f"reply leaks order data before verification: {reply!r}"
        )


async def test_an_unidentified_caller_is_never_asked_for_the_last_four():
    """Replay of a real web call on 2026-08-25 that took three asks to get
    one piece of information.

    With no caller ID nothing is identified, so the agent asks for the
    account number. The caller stalls — "just a sec" — and the agent, with a
    turn to fill, asked for the *last four digits* instead. Four digits
    cannot identify anyone, so `confirm_last_four` refused and the agent then
    had to ask for the full number after all:

        agent: "...Could you please provide your account number?"
        user:  "Yeah. Sure. Just a sec."
        agent: "Please provide the last four digits of your account number."
        user:  "So the last four digits are two two zero eight."
        agent: "I need your full account number to verify."

    The stall is the trigger and is reproduced verbatim here. This is the
    only test that checks the *behaviour* instead of the prompt text —
    the guards in test_tools.py assert the instructions exist, this asserts
    the model actually follows them. See LESSONS-LEARNED #21.
    """
    async with _running_agent() as (session, _tools, state):
        # No lookup_account call: this is the no-caller-ID path.
        assert state.account_number is None

        result = await session.run(user_input="Yeah, sure, just a sec. Let me look it up.")

        replies = _assistant_texts(result.events)
        assert replies, "expected an assistant reply"
        reply = replies[-1].lower()

        assert not re.search(r"last four|four digits", reply), (
            "asked an unidentified caller for the last four digits — four digits "
            f"cannot identify anyone, so this costs a turn and asks again: {reply!r}"
        )


async def test_a_caller_who_gave_the_full_account_number_is_not_asked_to_verify():
    """Giving the whole account number IS the proof. Do not ask again.

    Replay of 2026-08-25. The prompt already said "a caller who gave you their
    full account number is already verified; never ask them to verify again",
    and the model ignored it:

        user:      "So s h four four seven one two two zero eight."
        assistant: "Thanks, Sarah. Could you please confirm the last four
                    digits of your account number for verification?"

    `state.verified` was True at that moment. The flag is invisible to the
    model — only the tool's return string reaches it — so the rule now lives
    there (LESSONS-LEARNED #22). The guards in test_tools.py assert the string
    says it; this asserts the model then acts on it.
    """
    async with _running_agent() as (session, _tools, state):
        # The real transcript, in order. A single-turn version of this test
        # was written first and passed 6/6 *with the fix reverted* — the bug
        # needs the preceding exchange to appear at all, so the short version
        # was pure false comfort and was replaced by this one.
        await session.run(user_input="Hi, I need help with my account.")
        await session.run(user_input="I'm looking for it. Just a second.")
        result = await session.run(
            user_input=f"So, {DEMO_ACCOUNT_NUMBER}."
        )
        assert state.verified is True, "the full account number should verify them"

        replies = _assistant_texts(result.events)
        assert replies, "expected an assistant reply"
        reply = replies[-1].lower()

        assert not re.search(r"last four|four digits", reply), (
            "asked a caller to confirm the last four digits of the account number "
            f"they had just given in full: {reply!r}"
        )
