"""Builds the structured record handed to the receiving human agent.

Facts come from CallState — recorded as each tool ran, so they cannot be
misremembered. Only intent, sentiment and the recommended action are inferred
by a model, and if that inference fails the summary is still delivered with
safe defaults. A degraded summary is far better than none.
"""

from __future__ import annotations

import logging

from livekit.agents.llm import ChatContext

from agent.tools import CallState
from backend.schemas import HandoffSummary

logger = logging.getLogger(__name__)

CLASSIFY_PROMPT = """\
Read this customer support call transcript and answer with exactly three lines.

Line 1 — intent, one of: order_status, device_troubleshooting, billing,
subscription, other
Line 2 — sentiment, one of: positive, neutral, frustrated, angry
Line 3 — the single most useful next action for the human agent taking over,
one short sentence

Reply with ONLY those three lines and nothing else — no preamble, no
greeting, no explanation, no markdown formatting.

Transcript:
{transcript}
"""


def summary_from_state(
    state: CallState,
    intent: str = "other",
    sentiment: str = "neutral",
    next_action: str = "",
) -> HandoffSummary:
    return HandoffSummary(
        customer_name=state.customer_name,
        account_number=state.account_number,
        verified=state.verified,
        intent=intent,
        steps_taken=list(state.steps),
        tool_results_cited=list(state.evidence),
        sentiment=sentiment,
        recommended_next_action=next_action,
    )


def parse_classification(text: str) -> tuple[str, str, str]:
    """Parse the three-line classifier response, defaulting anything unparseable."""
    valid_intents = {
        "order_status", "device_troubleshooting", "billing", "subscription", "other"
    }
    valid_sentiments = {"positive", "neutral", "frustrated", "angry"}

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    intent = lines[0].lower() if len(lines) > 0 else "other"
    sentiment = lines[1].lower() if len(lines) > 1 else "neutral"
    action = lines[2] if len(lines) > 2 else ""

    if intent not in valid_intents:
        logger.warning(
            "classifier returned an unrecognised intent %r; defaulting to 'other'", intent
        )
        intent = "other"
    if sentiment not in valid_sentiments:
        logger.warning(
            "classifier returned an unrecognised sentiment %r; defaulting to 'neutral'",
            sentiment,
        )
        sentiment = "neutral"
    return intent, sentiment, action


async def build_handoff(state: CallState, transcript: str, llm=None) -> HandoffSummary:
    """Assemble the full summary. Never raises — a failed inference degrades
    to defaults instead of losing the handoff."""
    intent, sentiment, action = "other", "neutral", ""
    if llm is not None:
        try:
            intent, sentiment, action = await llm.classify(transcript)
        except Exception as exc:  # noqa: BLE001 - degradation is the point
            logger.warning("summary classification failed, using defaults: %s", exc)
    return summary_from_state(state, intent=intent, sentiment=sentiment, next_action=action)


class LLMClassifier:
    """Adapts a LiveKit ``llm.LLM`` to the ``classify`` interface ``build_handoff`` expects.

    LiveKit's LLM objects do not expose a plain-string completion call. The
    real shape (confirmed against the installed 1.6.10 source,
    ``livekit/agents/llm/llm.py``) is a chat/stream interface:
    ``LLM.chat(chat_ctx=ChatContext(...)) -> LLMStream``, and ``LLMStream``
    offers ``async def collect() -> CollectedResponse`` which buffers the
    whole stream and exposes the joined text as ``.text``. There is no
    ``generate(prompt) -> str`` method anywhere on the interface.

    This class is the one place that detail lives — ``build_handoff`` and the
    rest of this module only ever depend on the three-tuple ``classify()``
    contract, so they stay testable with a trivial fake that has nothing to
    do with LiveKit's chat/stream machinery.
    """

    def __init__(self, llm) -> None:
        self._llm = llm

    async def classify(self, transcript: str) -> tuple[str, str, str]:
        chat_ctx = ChatContext.empty()
        chat_ctx.add_message(role="user", content=CLASSIFY_PROMPT.format(transcript=transcript))
        response = await self._llm.chat(chat_ctx=chat_ctx).collect()
        return parse_classification(response.text)
