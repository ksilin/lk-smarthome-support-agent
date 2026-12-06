"""Tests for per-turn latency capture and forwarding to the support console.

`TurnLatencyReporter` consumes `ChatMessage.metrics` dicts (seconds) delivered
via the session's `conversation_item_added` event, converts to milliseconds,
and posts a `TurnMetric` to the backend once per completed assistant turn.
"""

from agent.observability import TurnLatencyReporter
from backend.schemas import TurnMetric


class RecordingClient:
    def __init__(self):
        self.metrics: list[TurnMetric] = []

    async def post_turn_metric(self, metric: TurnMetric) -> None:
        self.metrics.append(metric)


async def test_reporter_forwards_a_metric():
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.report(TurnMetric(room="test-room", total_ms=812.0))
    assert client.metrics[0].total_ms == 812.0


async def test_assistant_item_converts_seconds_to_milliseconds():
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.handle_item(
        "assistant",
        {"llm_node_ttft": 0.34, "tts_node_ttfb": 0.21, "e2e_latency": 0.67},
    )
    metric = client.metrics[0]
    assert metric.llm_ttft_ms == 340.0
    assert metric.tts_ttfb_ms == 210.0
    assert metric.total_ms == 670.0


async def test_user_turn_delay_is_carried_into_the_next_assistant_metric():
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.handle_item("user", {"end_of_turn_delay": 0.12})
    assert client.metrics == []  # user items alone emit nothing
    await reporter.handle_item("assistant", {"e2e_latency": 0.67})
    assert client.metrics[0].end_of_utterance_ms == 120.0


async def test_user_delay_is_consumed_and_not_reused_on_the_next_turn():
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.handle_item("user", {"end_of_turn_delay": 0.12})
    await reporter.handle_item("assistant", {"e2e_latency": 0.67})
    await reporter.handle_item("assistant", {"e2e_latency": 0.50})
    assert client.metrics[1].end_of_utterance_ms is None


async def test_assistant_item_with_no_timings_does_not_post():
    """Realtime models leave these fields empty; never post an all-null metric."""
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.handle_item("assistant", {})
    assert client.metrics == []


async def test_missing_fields_are_left_as_none_rather_than_zero():
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.handle_item("assistant", {"e2e_latency": 0.67})
    metric = client.metrics[0]
    assert metric.total_ms == 670.0
    assert metric.llm_ttft_ms is None
    assert metric.tts_ttfb_ms is None


async def test_pending_delay_is_cleared_when_an_assistant_turn_has_no_timings():
    """An interrupted reply yields an assistant item with no usable timings.
    The pending user delay must not survive to contaminate a later turn —
    the panel interrupts constantly, so this path runs often."""
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")
    await reporter.handle_item("user", {"end_of_turn_delay": 0.12})
    await reporter.handle_item("assistant", {})  # interrupted: posts nothing
    await reporter.handle_item("assistant", {"e2e_latency": 0.50})
    assert len(client.metrics) == 1
    assert client.metrics[0].end_of_utterance_ms is None


async def test_transcription_delay_is_carried_alongside_the_end_of_turn_delay():
    """Both live on the USER item and both belong to the assistant turn that
    answers it.

    They are reported separately because they are concurrent, not sequential:
    speech-to-text and the endpointing timer both start when the caller stops
    speaking and race each other. Showing only `end_of_turn_delay` hid which of
    the two the turn was actually waiting on, and left roughly a second of a
    2.5s p50 unaccounted for on the console.
    """
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")

    await reporter.handle_item("user", {"end_of_turn_delay": 0.45, "transcription_delay": 0.31})
    await reporter.handle_item("assistant", {"e2e_latency": 2.5})

    assert client.metrics[0].end_of_utterance_ms == 450.0
    assert client.metrics[0].transcription_ms == 310.0


async def test_transcription_delay_is_consumed_and_not_reused_on_a_later_turn():
    """Same leak the end-of-turn delay had to be protected against: an
    interrupted reply produces an assistant item with no usable timings, and a
    stale delay would otherwise attach to an unrelated later turn."""
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")

    await reporter.handle_item("user", {"end_of_turn_delay": 0.45, "transcription_delay": 0.31})
    await reporter.handle_item("assistant", {"e2e_latency": 2.5})
    await reporter.handle_item("assistant", {"e2e_latency": 1.9})

    assert client.metrics[1].transcription_ms is None


async def test_a_missing_transcription_delay_stays_none_rather_than_zero():
    """A zero would read as "transcription was instant" and drag the median
    down. Absent has to stay absent."""
    client = RecordingClient()
    reporter = TurnLatencyReporter(client, room_name="test-room")

    await reporter.handle_item("user", {"end_of_turn_delay": 0.45})
    await reporter.handle_item("assistant", {"e2e_latency": 2.5})

    assert client.metrics[0].end_of_utterance_ms == 450.0
    assert client.metrics[0].transcription_ms is None
