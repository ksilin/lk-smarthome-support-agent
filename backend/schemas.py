"""Pydantic models for every entity the Support Platform API exposes."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

DeviceType = Literal["thermostat", "camera", "lock", "sensor"]
HandoffOutcome = Literal["open", "resolved", "unresolved"]
OrderStatus = Literal["in_transit", "delivered", "processing", "cancelled"]
SubscriptionStatus = Literal["active", "past_due", "cancelled", "none"]
Intent = Literal[
    "order_status", "device_troubleshooting", "billing", "subscription", "other"
]
Sentiment = Literal["positive", "neutral", "frustrated", "angry"]


class Subscription(BaseModel):
    tier: str
    status: SubscriptionStatus
    renews_on: date | None = None
    video_retention_days: int | None = None


class Customer(BaseModel):
    account_id: str
    account_number: str
    name: str
    phone: str | None = None
    address: str
    subscription: Subscription


class Device(BaseModel):
    device_id: str
    account_id: str
    type: DeviceType
    name: str
    room: str | None = None
    online: bool
    last_seen: datetime
    # Type-specific state. Only the fields relevant to `type` are populated.
    current_temp_f: float | None = None
    setpoint_f: float | None = None
    mode: str | None = None
    locked: bool | None = None
    battery_pct: int | None = None
    recording: bool | None = None
    firmware: str | None = None


class DeviceMatch(BaseModel):
    """A device lookup, plus how it was reached.

    `find_device` matches by room, then name, then type. The last two tiers can
    return a device the caller did not describe: "kitchen camera" has no room
    match on an account with no kitchen, falls through to the type tier, and
    returns the front door camera. Returning the `Device` alone loses the fact
    that a substitution happened, and the agent then reports a real status
    under the caller's wrong name — see docs/learning/ESCALATION-AUDIT.md §5,
    where that produced "the kitchen camera shows no smoke or fire".

    The two caveat fields are facts about the account, so they are computed
    here rather than in the agent (D4). How to say them is the agent's job.
    """

    device: Device
    matched_on: Literal["room", "name", "type"]
    # A device type the caller named that is NOT the type of the device found:
    # "garage camera" matches the garage room and returns a motion sensor.
    requested_type: DeviceType | None = None
    # Words the caller used that name no room and no device on this account:
    # "kitchen" for an account whose rooms are living room, entry and garage.
    unknown_terms: list[str] = Field(default_factory=list)

    @property
    def is_substitution(self) -> bool:
        """True when the caller described something this account does not have.

        Either half is enough. A wrong type is a substitution even when the
        room is real ("garage camera"), and an unknown room is a substitution
        even when the type is real ("kitchen camera").
        """
        return self.requested_type is not None or bool(self.unknown_terms)


class Order(BaseModel):
    order_id: str
    account_id: str
    placed_on: date
    items: list[str]
    status: OrderStatus
    carrier: str | None = None
    tracking_number: str | None = None
    eta: date | None = None


class KBArticle(BaseModel):
    article_id: str
    title: str
    keywords: list[str]
    body: str


class HandoffSummary(BaseModel):
    """Structured record handed to the human agent and postable to a CRM."""

    customer_name: str | None = None
    account_number: str | None = None
    verified: bool = False
    intent: Intent = "other"
    steps_taken: list[str] = Field(default_factory=list)
    tool_results_cited: list[str] = Field(default_factory=list)
    sentiment: Sentiment = "neutral"
    recommended_next_action: str = ""
    transcript_ref: str | None = None
    created_at: datetime | None = None
    # Assigned by the backend on POST, so the agent never has to mint one and
    # the console has something to address when the human closes the loop.
    handoff_id: str | None = None
    # Seconds the caller had been on the line when the handoff was raised.
    # Computed by the backend from the call boundary the agent already posts,
    # so the agent does not have to carry a clock. This is time-at-handover,
    # not final call length: the card is a snapshot taken the moment a human is
    # asked for, and "how long has this person been waiting" is the question it
    # answers.
    call_duration_s: float | None = None
    # How the call ended AFTER a human took it over. The agent cannot know
    # this — by then it is deliberately silent (agent/transfer.py) — so it is
    # set from the console by the person who took the call. In production this
    # is the field the CRM cares about: it is what turns a transcript into a
    # resolution rate.
    outcome: HandoffOutcome = "open"


class CallBoundary(BaseModel):
    """Posted by the agent when a call starts, to separate one call from the next.

    Only the room name: everything else the console needs to draw a boundary
    (when it happened, what came before it) it already has. Kept as a model
    rather than a bare string so a later field — the caller's number, say —
    does not change the endpoint's shape.
    """

    room: str | None = None


class TurnMetric(BaseModel):
    """One conversational turn's latency breakdown, in milliseconds."""

    room: str
    end_of_utterance_ms: float | None = None
    # Runs CONCURRENTLY with end_of_utterance_ms, not after it: both are
    # measured from the moment the caller stops speaking. Speech-to-text and
    # the endpointing timer race, and the turn proceeds when both are done —
    # so the wait these two describe is max(), never their sum. The SDK warns
    # "transcript arrives after turn has been committed" when the race is lost
    # the other way round.
    transcription_ms: float | None = None
    llm_ttft_ms: float | None = None
    tts_ttfb_ms: float | None = None
    total_ms: float | None = None


class TranscriptLine(BaseModel):
    """One completed conversational turn, for the live transcript pane.

    `speaker` is a display label instead of the raw LLM role, because the demo
    has four of them across two rooms — caller, agent, briefing agent and
    supervisor — and "assistant" means a different party in each. The agent
    decides the label; this is a display concern, so the mapping lives with the
    session that knows which room it is in.
    """

    room: str
    speaker: str
    text: str
