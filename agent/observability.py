"""Per-turn latency capture, forwarded to the support console.

LiveKit reports timings on `ChatMessage.metrics`, a dict delivered with the
`conversation_item_added` event, in SECONDS. The console speaks milliseconds,
so everything is scaled on the way through.

The session-level `metrics_collected` event and `UsageCollector` are
deprecated (see docs/reference/livekit-api-verified-2026-08-20.md §6)
— `ChatMessage.metrics` is the current per-turn surface, and
`conversation_item_added` fires once per committed conversation item,
carrying that item's full `metrics` dict.

Assistant messages carry the timings a caller actually experiences
(`llm_node_ttft`, `tts_node_ttfb`, `e2e_latency`) — populated only for the
STT-LLM-TTS pipeline, always empty for realtime speech-to-speech models. User
messages carry `end_of_turn_delay`, which arrives one item earlier than the
assistant reply that answers it — so it is held and attached to the next
assistant metric, never accumulated across several events.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from backend.schemas import TurnMetric

logger = logging.getLogger(__name__)


def _ms(seconds: float | None) -> float | None:
    """Seconds to milliseconds, preserving None so a missing timing stays
    missing instead of becoming a misleading zero."""
    return None if seconds is None else float(seconds) * 1000.0


class TurnLatencyReporter:
    """Converts `ChatMessage.metrics` into `TurnMetric`s and posts them.

    One instance per call. `attach(session)` subscribes to the session's
    `conversation_item_added` event; `handle_item` and `report` are also
    directly unit-testable without a live session.
    """

    def __init__(self, client: Any, room_name: str) -> None:
        self._client = client
        self._room = room_name
        self._pending_eou_ms: float | None = None
        self._pending_transcription_ms: float | None = None
        self._tasks: set[asyncio.Task] = set()

    async def handle_item(self, role: str, metrics: dict | None) -> None:
        metrics = metrics or {}

        if role == "user":
            # Held for the assistant turn that answers it; consumed (and
            # cleared) below so it can never be reused on a later turn.
            self._pending_eou_ms = _ms(metrics.get("end_of_turn_delay"))
            # Measured from the same instant as end_of_turn_delay, not after
            # it: speech-to-text and the endpointing timer both start when the
            # caller stops speaking and race each other. Reported separately
            # because the gap between the two explains which one the turn was
            # actually waiting on.
            self._pending_transcription_ms = _ms(metrics.get("transcription_delay"))
            return

        if role != "assistant":
            return

        # Consume the pending user-turn delay unconditionally: whether or not
        # this turn produces a postable metric, that delay belongs to THIS
        # turn and must never carry over to a later one. Consuming it here —
        # before the early-return below — instead of at the point of use
        # makes the leak structurally impossible: a reply interrupted before
        # TTS produces audio (barge-in, which happens constantly on stage)
        # yields an assistant item with no usable timings, and without this
        # the stale delay would otherwise attach to a later, unrelated turn.
        eou_ms = self._pending_eou_ms
        transcription_ms = self._pending_transcription_ms
        self._pending_eou_ms = None
        self._pending_transcription_ms = None

        total = _ms(metrics.get("e2e_latency"))
        ttft = _ms(metrics.get("llm_node_ttft"))
        ttfb = _ms(metrics.get("tts_node_ttfb"))

        # Realtime speech-to-speech models populate none of these. Posting an
        # all-null metric would corrupt the console's p50/p95 with a zero.
        if total is None and ttft is None and ttfb is None:
            return

        metric = TurnMetric(
            room=self._room,
            end_of_utterance_ms=eou_ms,
            transcription_ms=transcription_ms,
            llm_ttft_ms=ttft,
            tts_ttfb_ms=ttfb,
            total_ms=total,
        )
        await self.report(metric)

    async def report(self, metric: TurnMetric) -> None:
        await self._client.post_turn_metric(metric)

    def attach(self, session: Any) -> None:
        """Subscribe to the session's per-turn conversation events.

        `conversation_item_added` fires once per completed conversation item
        (docs/reference/livekit-api-verified-2026-08-20.md §6),
        so this handler runs exactly once per user
        or assistant turn — no manual accumulation or flush event needed.
        """
        # Imported here, not at module level: livekit.agents.llm pulls in the
        # rest of the SDK, which this module's unit tests (test_observability)
        # deliberately avoid depending on. Keep this local — do not "tidy" it
        # to a top-of-file import.
        from livekit.agents.llm import ChatMessage

        @session.on("conversation_item_added")
        def _on_item(event: Any) -> None:
            item = getattr(event, "item", None)
            if not isinstance(item, ChatMessage):
                return
            # Retained in self._tasks: asyncio.create_task's return value is
            # only weakly referenced by the event loop, so a task with no
            # other strong reference can be garbage-collected mid-flight.
            task = asyncio.create_task(self.handle_item(item.role, item.metrics))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            task.add_done_callback(self._log_task_exception)

    @staticmethod
    def _log_task_exception(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("turn metric reporting failed: %s", exc)


class TranscriptReporter:
    """Push each completed turn to the console's live transcript pane.

    Why a separate class from `TurnLatencyReporter` instead of another job for
    it: the two answer different questions (how fast, versus what was said),
    they attach to *different sessions*, and the label mapping below is
    per-session state that has no business in a metrics reporter.

    Why `labels` instead of using the raw role: the demo has four speakers
    across two rooms, and "assistant" means a different party in each. In the
    caller's room it is the support agent; in the consultation room it is the
    briefing agent, and "user" there is the on-call engineer. The session that
    knows which room it is in supplies the mapping.

    Best-effort throughout, like `TurnLatencyReporter`: a transcript pane that
    stops updating is a cosmetic loss and must never take the call with it.
    """

    def __init__(self, client: Any, room_name: str, labels: dict[str, str]) -> None:
        self._client = client
        self._room = room_name
        self._labels = labels
        self._tasks: set[asyncio.Task] = set()

    async def report(self, speaker: str, text: str) -> None:
        from backend.schemas import TranscriptLine

        await self._client.post_transcript(
            TranscriptLine(room=self._room, speaker=speaker, text=text)
        )

    def attach(self, session: Any) -> None:
        """Subscribe to the session's completed conversation items.

        Same event and the same task-retention reason as
        `TurnLatencyReporter.attach` — `asyncio.create_task`'s return value is
        only weakly referenced, so a task with no other strong reference can be
        collected mid-flight.
        """
        from livekit.agents.llm import ChatMessage, FunctionCall

        @session.on("conversation_item_added")
        def _on_item(event: Any) -> None:
            item = getattr(event, "item", None)

            # Tool calls arrive on the same event as speech, as FunctionCall
            # rather than ChatMessage. Reporting them here means the console
            # can show what the agent actually did between saying things —
            # which is the part a technical audience wants and the part a
            # transcript alone hides. Rendered behind a toggle, so it is
            # opt-in noise.
            if isinstance(item, FunctionCall):
                args = (getattr(item, "arguments", "") or "").strip()
                if len(args) > 120:
                    args = args[:117] + "..."
                task = asyncio.create_task(
                    self.report("tool", f"{item.name}({args})")
                )
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
                task.add_done_callback(self._log_task_exception)
                return

            if not isinstance(item, ChatMessage):
                return
            speaker = self._labels.get(item.role)
            text = (getattr(item, "text_content", None) or "").strip()
            # An unmapped role is deliberately dropped, never shown raw:
            # a transcript that says "assistant" tells the panel nothing about
            # which of the two agents just spoke.
            if not speaker or not text:
                return
            task = asyncio.create_task(self.report(speaker, text))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            task.add_done_callback(self._log_task_exception)

    @staticmethod
    def _log_task_exception(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("transcript reporting failed: %s", exc)
