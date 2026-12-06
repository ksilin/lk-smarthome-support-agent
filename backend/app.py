"""Support Platform API — the customer's existing support systems, simulated.

Wiring only. Every query lives in `backend.store`; this module maps HTTP to
those calls and nothing else. That separation is what lets the whole data
layer be tested without a server.
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from livekit import api
from pydantic import BaseModel

from backend import events, store
from backend.schemas import (
    CallBoundary,
    Customer,
    Device,
    DeviceMatch,
    HandoffOutcome,
    HandoffSummary,
    KBArticle,
    Order,
    Subscription,
    TranscriptLine,
    TurnMetric,
)

# tests/conftest.py sets SMARTHOME_SKIP_DOTENV; see agent/config.py.
if not os.environ.get("SMARTHOME_SKIP_DOTENV"):
    load_dotenv()

app = FastAPI(title="Support Platform API", version="0.1.0")

CONSOLE_DIR = Path(__file__).resolve().parent / "console"
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
DEMO_DIR = Path(__file__).resolve().parent / "demo"
_handoffs: list[HandoffSummary] = []
_turn_totals: list[float] = []
# When the current call started, set at the call boundary. Used to stamp a
# handoff with how long the caller had been on the line.
_call_started_at: datetime | None = None


def _require_customer(account_id: str) -> Customer:
    customer = store.get_customer(account_id)
    if customer is None:
        raise HTTPException(status_code=404, detail=f"no account {account_id}")
    return customer


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/customers/lookup", response_model=Customer)
def lookup_customer(
    phone: str | None = Query(default=None),
    account_number: str | None = Query(default=None),
) -> Customer:
    if not phone and not account_number:
        raise HTTPException(status_code=422, detail="phone or account_number required")
    customer = store.find_customer(phone=phone, account_number=account_number)
    if customer is None:
        raise HTTPException(status_code=404, detail="no matching account")
    return customer


@app.get("/customers/{account_id}/devices", response_model=list[Device])
def list_devices(account_id: str) -> list[Device]:
    _require_customer(account_id)
    return store.list_devices(account_id)


@app.get("/customers/{account_id}/devices/find", response_model=DeviceMatch)
def find_device(account_id: str, q: str = Query(...)) -> DeviceMatch:
    """The matched device AND what the caller said that does not fit it.

    Returns `DeviceMatch`, not `Device`. The lookup falls back from room to
    name to type, and the fallbacks can return a device the caller never
    described — "kitchen camera" on an account with no kitchen comes back as
    the front door camera. Sending only the device drops that fact, and the
    agent then reports a real status under the caller's wrong name (OQ-28).
    """
    _require_customer(account_id)
    match = store.match_device(account_id, q)
    if match is None:
        raise HTTPException(status_code=404, detail=f"no device matching {q!r}")
    return match


@app.get("/customers/{account_id}/orders", response_model=list[Order])
def list_orders(account_id: str) -> list[Order]:
    _require_customer(account_id)
    return store.list_orders(account_id)


@app.get("/customers/{account_id}/subscription", response_model=Subscription)
def get_subscription(account_id: str) -> Subscription:
    return _require_customer(account_id).subscription


@app.get("/kb/search", response_model=list[KBArticle])
def search_kb(q: str = Query(...), limit: int = Query(default=3, ge=1, le=10)) -> list[KBArticle]:
    return store.search_kb(q, limit=limit)


def _percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile. Exact and obvious, which matters more than
    interpolation when you are reading numbers aloud to a customer."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1))
    return ordered[index]


@app.post("/handoffs")
def post_handoff(summary: HandoffSummary) -> dict[str, bool | str]:
    summary.created_at = datetime.now(UTC)
    # None when no call boundary was seen — a handoff posted by a worker that
    # started before this backend did. Better absent than a made-up zero.
    if _call_started_at is not None:
        summary.call_duration_s = (summary.created_at - _call_started_at).total_seconds()
    # Minted here rather than by the agent: the agent posts one summary per
    # call and has no reason to carry an identifier, but the console needs
    # something stable to address when the human records how the call ended.
    summary.handoff_id = uuid.uuid4().hex[:12]
    _handoffs.append(summary)
    events.bus.publish({"type": "handoff", "data": summary.model_dump(mode="json")})
    return {"ok": True, "handoff_id": summary.handoff_id}


class HandoffOutcomeUpdate(BaseModel):
    outcome: HandoffOutcome


@app.post("/handoffs/{handoff_id}/outcome")
def set_handoff_outcome(handoff_id: str, body: HandoffOutcomeUpdate) -> HandoffSummary:
    """Record how a handed-over call ended.

    Set by the human who took the call, from the console — not by the agent.
    Once `MoveParticipant` has bridged a person in, the agent is deliberately
    silent and cannot judge whether the problem was solved; inferring an
    outcome from the transcript would be exactly the kind of confident guess
    the rest of this build refuses to make.

    Published as its own event so a second console watching the same demo
    updates too, rather than only the page whose button was pressed.
    """
    for summary in _handoffs:
        if summary.handoff_id == handoff_id:
            summary.outcome = body.outcome
            events.bus.publish(
                {"type": "handoff_outcome",
                 "data": {"handoff_id": handoff_id, "outcome": body.outcome}}
            )
            return summary
    raise HTTPException(status_code=404, detail=f"no handoff {handoff_id}")


class ConsultationReady(BaseModel):
    """Announces a private consultation room the agent has opened for a
    browser-based warm handoff (see `agent/transfer.py`'s `browser_transfer`)
    — pushed to the console over SSE so the operator has a "Join" control.

    `closed=True` is the matching close-out event, posted by
    `browser_transfer` on every exit path (success, timeout, or exception —
    see `SupportPlatformClient.post_consultation_closed`) so the console can
    retract a stale "Join as supervisor" banner for a room that no longer
    has anyone to join."""

    room: str
    customer_name: str | None = None
    closed: bool = False


@app.post("/consultations")
def post_consultation(payload: ConsultationReady) -> dict[str, bool]:
    events.bus.publish({"type": "consultation", "data": payload.model_dump()})
    return {"ok": True}


# Must match `agent/transfer.py`'s `CONSULT_ROOM_PREFIX`. Not imported from
# there: `backend/` never imports from `agent/` (agent depends on backend,
# not the reverse — see the module docstrings), so this is a deliberate,
# small duplication instead of a layering violation. If you change one,
# change the other.
CONSULT_ROOM_PREFIX = "consult"

# The one fixed room the web fallback client (Task 14, `web/index.html`)
# connects to. Unlike the consultation room prefix (caller-supplied, only
# constrained by shape), this is a single hardcoded name — so allowing it
# below does not reopen the "name any room you like" hole `create_token`
# exists to close.
WEB_DEMO_ROOM = "smarthome-web-demo"

# Must match `agent/main.py`'s `server.rtc_session(agent_name=...)` value.
# Not imported (same reasoning as CONSULT_ROOM_PREFIX above). Explicit agent
# dispatch requires this in the token's `RoomConfiguration` — without it, a
# browser participant would join `WEB_DEMO_ROOM` and nobody would answer.
# Verified against docs.livekit.io/frontends/reference/tokens-grants
# ("Room configuration" / "Creating a token with room configuration") and
# docs.livekit.io/agents/server/agent-dispatch ("Dispatch via access token").
WEB_DEMO_AGENT_NAME = "smarthome-support"

_SAFE_TOKEN_FIELD_RE = re.compile(r"^[A-Za-z0-9_.:+-]+$")


def _room_is_allowed(room: str) -> bool:
    """A client may request a token for its own consultation room (prefix
    `consult-`, announced by this backend via `POST /consultations`) or for
    the single fixed web-demo room. Anything else — in particular a live
    caller's SIP room — is refused."""
    return room == WEB_DEMO_ROOM or room.startswith(f"{CONSULT_ROOM_PREFIX}-")


class TokenRequest(BaseModel):
    """Mint a LiveKit room-join token. Used by the console's "Join as
    supervisor" control and by the web fallback client's "Call support"
    button (Task 14) — see Task 12b's report for why this endpoint lives
    here instead of being duplicated per caller.

    This is the first endpoint in the backend that mints real LiveKit
    credentials, so unlike everything else here it is not safe to trust the
    caller's input verbatim — `create_token` below restricts `room` via
    `_room_is_allowed`, so a client cannot request publish/subscribe access
    to an arbitrary room (e.g. a live caller's room) just by naming it.

    `attributes`, if given, become the participant's initial LiveKit
    attributes (`AccessToken.with_attributes`) — populated before the agent
    ever sees the participant, the same way SIP attributes such as
    `sip.phoneNumber` are populated at join time (see
    docs/reference/livekit-api-verified-2026-08-20.md
    §5). The web client uses this to carry its
    caller-ID field to `agent/main.py`'s `caller_phone_number`, since a
    browser participant has no SIP attributes of its own. Values are
    caller-supplied data, not permissions, but are still restricted to the
    same safe-token-field shape as `room`/`identity` — this is the first
    endpoint to write attacker-controlled strings into a signed grant, and
    a stray value here becomes something every other participant in the
    room can read.
    """

    room: str
    identity: str
    name: str | None = None
    attributes: dict[str, str] | None = None


class TokenResponse(BaseModel):
    token: str
    url: str


@app.post("/token", response_model=TokenResponse)
def create_token(payload: TokenRequest) -> TokenResponse:
    if not _SAFE_TOKEN_FIELD_RE.match(payload.room) or not _room_is_allowed(payload.room):
        raise HTTPException(
            status_code=422,
            detail=(
                "room must be a consultation room (prefix "
                f"'{CONSULT_ROOM_PREFIX}-') or the web demo room ('{WEB_DEMO_ROOM}')"
            ),
        )
    if not payload.identity or not _SAFE_TOKEN_FIELD_RE.match(payload.identity):
        raise HTTPException(status_code=422, detail="identity is required")
    if payload.attributes:
        for key, value in payload.attributes.items():
            if not _SAFE_TOKEN_FIELD_RE.match(key) or not _SAFE_TOKEN_FIELD_RE.match(value):
                raise HTTPException(
                    status_code=422, detail="attribute keys and values must be safe tokens"
                )

    # NOTE for Task 14: this reads LIVEKIT_* straight from os.environ rather
    # than agent/config.py's Settings, because backend/ and agent/ are two
    # separate processes with two separate environments — the backend has no
    # import dependency on the agent package (see CONSULT_ROOM_PREFIX above)
    # and must not gain one just to share a dataclass. Duplicating three env
    # reads is the correct trade, not a shortcut to "fix" into a shared
    # settings import.
    api_key = os.environ.get("LIVEKIT_API_KEY", "")
    api_secret = os.environ.get("LIVEKIT_API_SECRET", "")
    livekit_url = os.environ.get("LIVEKIT_URL", "")
    if not api_key or not api_secret or not livekit_url:
        raise HTTPException(status_code=503, detail="LiveKit is not configured")

    builder = (
        api.AccessToken(api_key, api_secret)
        .with_identity(payload.identity)
        .with_name(payload.name or payload.identity)
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=payload.room,
                can_publish=True,
                can_subscribe=True,
                can_update_own_metadata=True,
            )
        )
    )
    if payload.attributes:
        builder = builder.with_attributes(payload.attributes)
    if payload.room == WEB_DEMO_ROOM:
        # Explicit agent dispatch: the agent worker registers with
        # agent_name="smarthome-support" (explicit dispatch, not automatic),
        # so a room only gets an agent if a token or dispatch rule asks for
        # one. This only takes effect the moment the room is first created
        # (LiveKit ignores room_config on a token joining an existing room),
        # which is exactly right here — the demo room's agent is dispatched
        # once, on the first "Call support" click.
        builder = builder.with_room_config(
            api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=WEB_DEMO_AGENT_NAME)])
        )
    token = builder.to_jwt()
    return TokenResponse(token=token, url=livekit_url)


@app.get("/handoffs", response_model=list[HandoffSummary])
def list_handoffs() -> list[HandoffSummary]:
    return _handoffs


@app.post("/metrics/turn")
def post_turn_metric(metric: TurnMetric) -> dict[str, bool]:
    if metric.total_ms is not None:
        _turn_totals.append(metric.total_ms)
    events.bus.publish({"type": "turn", "data": metric.model_dump(mode="json")})
    return {"ok": True}


@app.post("/transcript")
def post_transcript(line: TranscriptLine) -> dict[str, bool]:
    """Fan one completed turn out to the console's live transcript.

    Not stored: the console holds the running transcript in the page, and a
    reload starting empty is correct — the transcript belongs to the call in
    progress, not to the server.
    """
    events.bus.publish({"type": "transcript", "data": line.model_dump(mode="json")})
    return {"ok": True}


def _begin_new_call(kind: str, room: str | None) -> dict:
    """Clear everything that is scoped to a single call, then announce it.

    Two pieces of state outlive a call and must not:

    * `_turn_totals`, which backs `/metrics/summary`. It is a module-level
      list appended to on every turn and cleared by nothing, so p50/p95 were
      computed over every call since the process started — including turns
      from calls made on a previous day.
    * `events.bus`'s replay history. A console connecting to `/events` is sent
      the buffer first, so a page reloaded between calls rebuilt the *previous*
      call's transcript and re-counted its turn metrics.

    Cleared before the announcing event is published, so that event is the
    first thing in the new history and a console reloading immediately after
    still sees the boundary.
    """
    global _call_started_at
    _turn_totals.clear()
    # Handoff cards are per-call too. Without this they accumulated for the
    # life of the process exactly as the turn totals did, so a rehearsal's
    # cards were still on screen during the next call — and a card is a claim
    # about a caller who is no longer on the line.
    _handoffs.clear()
    events.bus.clear_history()
    _call_started_at = datetime.now(UTC)
    payload = {"kind": kind, "room": room}
    events.bus.publish({"type": "call_boundary", "data": payload})
    return payload


@app.post("/calls/started")
def post_call_started(body: CallBoundary) -> dict:
    """Marks the start of a call. Posted by the agent when a session begins.

    The console draws a separator here and restarts its latency figures, so
    the numbers on screen describe the call being demonstrated rather than
    every call since the backend booted.
    """
    return _begin_new_call("call_started", body.room)


@app.post("/session/reset")
def post_session_reset() -> dict:
    """Operator-initiated wipe, from the console's Reset button.

    The same clearing as a call boundary. Exists because the agent only posts
    a boundary when a call *starts* — between rehearsals there may be no call
    to wait for, and the console should not have to be reloaded to get a clean
    screen.
    """
    return _begin_new_call("reset", None)


@app.get("/metrics/summary")
def metrics_summary() -> dict[str, float | int | None]:
    return {
        "count": len(_turn_totals),
        "p50_ms": _percentile(_turn_totals, 50),
        "p95_ms": _percentile(_turn_totals, 95),
    }


# How long the browser waits before retrying a dropped event stream, in
# milliseconds. Sent as the SSE `retry:` field, which is the only way to
# influence it — the default is browser-chosen and was measured at roughly 30
# seconds, during which the console shows a page that looks fine and receives
# nothing. Restarting the backend under an open console is routine here, so the
# gap has to be short.
_SSE_RETRY_MS = 2000


@app.get("/events")
async def event_stream() -> StreamingResponse:
    async def generate():
        # First thing on the wire, so it applies to every later reconnect too.
        yield f"retry: {_SSE_RETRY_MS}\n\n"
        for event in events.bus.history():
            yield f"data: {json.dumps(event)}\n\n"
        async for event in events.bus.subscribe():
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/console", response_class=HTMLResponse)
def console() -> str:
    return (CONSOLE_DIR / "index.html").read_text()


@app.get("/web", response_class=HTMLResponse)
def web_client() -> str:
    """The browser fallback client (Task 14) — a "Call support" button for
    demo day if telephony fails. See `web/index.html`."""
    return (WEB_DIR / "index.html").read_text()


@app.get("/demo", response_class=HTMLResponse)
def demo() -> str:
    """Combined demo page (Task 15) — /web and /console side by side in
    same-origin iframes, so a single Chrome "share this tab + share tab
    audio" screen-share carries the caller UI, the console, and the agent's
    voice together. Composes the two existing pages instead of duplicating
    their markup/JS — see `backend/demo/index.html` for why."""
    return (DEMO_DIR / "index.html").read_text()
