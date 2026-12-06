"""Tiny in-memory pub/sub so the console can update live.

A real deployment would push to the CRM and to the agent desktop. For a demo
this keeps the moving parts to zero — no broker, no database.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator


class EventBus:
    # Bounds how much a fresh `GET /events` connection replays (see
    # `backend/app.py`'s `event_stream`). Without a cap, reloading the
    # console — advice the README itself gives — replays every event of the
    # whole process lifetime, resurrecting stale "Join as supervisor"
    # banners for consultation rooms that `delete_room_on_close` has already
    # torn down.
    # 400, not 50. The cap is shared across every event type, and a single
    # conversational turn now publishes two events (a turn metric and a
    # transcript line) plus a tool trace when one fires. At 50 a ten-minute
    # call silently evicts its own opening, so a console reloaded mid-demo
    # replays a conversation that appears to start in the middle. 400 covers a
    # long call with room to spare and still bounds the process.
    _MAX_HISTORY = 400

    def __init__(self) -> None:
        self._history: list[dict] = []
        self._subscribers: list[asyncio.Queue[dict]] = []

    def publish(self, event: dict) -> None:
        self._history.append(event)
        if len(self._history) > self._MAX_HISTORY:
            del self._history[: -self._MAX_HISTORY]
        for queue in list(self._subscribers):
            queue.put_nowait(event)

    def history(self) -> list[dict]:
        return list(self._history)

    def clear(self) -> None:
        self._history.clear()
        self._subscribers.clear()

    def clear_history(self) -> None:
        """Drop the replay buffer but keep every live subscriber attached.

        `clear()` also drops subscribers, which is right when tearing the bus
        down between tests and wrong at a call boundary: the console is
        connected over SSE (server-sent events, a one-way HTTP stream the page
        holds open) and dropping its queue would silently stop its updates
        with no reconnect. A new call needs the *history* gone — so a console
        reloaded mid-demo replays this call and not the last one — while the
        already-open console keeps streaming.
        """
        self._history.clear()

    async def subscribe(self) -> AsyncIterator[dict]:
        queue: asyncio.Queue[dict] = asyncio.Queue()
        self._subscribers.append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            if queue in self._subscribers:
                self._subscribers.remove(queue)


bus = EventBus()
