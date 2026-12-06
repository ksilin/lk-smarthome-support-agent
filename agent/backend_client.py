"""Async HTTP client for the Support Platform API.

This is the only place the agent reaches outside itself for data. Misses come
back as None or [] instead of exceptions, so the tool layer stays free of
error handling and the agent can say "I don't have that" instead of failing.
"""

from __future__ import annotations

import logging

import httpx

from agent.config import settings
from backend.schemas import (
    Customer,
    Device,
    DeviceMatch,
    HandoffSummary,
    KBArticle,
    Order,
    Subscription,
    TranscriptLine,
    TurnMetric,
)

logger = logging.getLogger(__name__)


class SupportPlatformClient:
    def __init__(self, base_url: str | None = None, http: httpx.AsyncClient | None = None):
        self._base_url = base_url or settings.backend_base_url
        self._http = http or httpx.AsyncClient(base_url=self._base_url, timeout=5.0)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _get(self, path: str, **params) -> httpx.Response | None:
        try:
            response = await self._http.get(path, params={k: v for k, v in params.items() if v is not None})
        except httpx.HTTPError as exc:
            logger.warning("backend GET %s failed: %s", path, exc)
            return None
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            logger.warning("backend GET %s returned %s", path, response.status_code)
            return None
        return response

    async def lookup_account(
        self, phone: str | None = None, account_number: str | None = None
    ) -> Customer | None:
        response = await self._get(
            "/customers/lookup", phone=phone, account_number=account_number
        )
        return Customer(**response.json()) if response else None

    async def list_devices(self, account_id: str) -> list[Device]:
        response = await self._get(f"/customers/{account_id}/devices")
        return [Device(**row) for row in response.json()] if response else []

    async def find_device(self, account_id: str, query: str) -> DeviceMatch | None:
        """The device, plus what the caller said that does not describe it.

        Returns `DeviceMatch` rather than `Device`: the lookup falls back from
        room to name to type, and a fallback can return a device the caller
        never asked about. `check_device` needs to know that happened before it
        reports a status (OQ-28).
        """
        response = await self._get(f"/customers/{account_id}/devices/find", q=query)
        return DeviceMatch(**response.json()) if response else None

    async def list_orders(self, account_id: str) -> list[Order]:
        response = await self._get(f"/customers/{account_id}/orders")
        return [Order(**row) for row in response.json()] if response else []

    async def get_subscription(self, account_id: str) -> Subscription | None:
        response = await self._get(f"/customers/{account_id}/subscription")
        return Subscription(**response.json()) if response else None

    async def search_kb(self, query: str) -> list[KBArticle]:
        response = await self._get("/kb/search", q=query)
        return [KBArticle(**row) for row in response.json()] if response else []

    async def post_handoff(self, summary: HandoffSummary) -> None:
        try:
            response = await self._http.post("/handoffs", json=summary.model_dump(mode="json"))
            if response.status_code >= 400:
                body = response.text if len(response.text) < 200 else response.text[:200] + "..."
                logger.warning("handoff POST returned %s: %s", response.status_code, body)
        except httpx.HTTPError as exc:
            logger.warning("handoff POST failed: %s", exc)

    async def post_consultation_ready(self, room: str, customer_name: str | None) -> None:
        """Tell the console a consultation room is open so the operator can
        join it as the browser-based supervisor. Best effort — the actual
        transfer already degrades gracefully if this never arrives; see
        `agent/transfer.py`'s `browser_transfer`."""
        try:
            response = await self._http.post(
                "/consultations", json={"room": room, "customer_name": customer_name}
            )
            if response.status_code >= 400:
                logger.warning("consultation POST returned %s", response.status_code)
        except httpx.HTTPError as exc:
            logger.warning("consultation POST failed: %s", exc)

    async def post_consultation_closed(self, room: str) -> None:
        """Tell the console the consultation is over, on every exit path of
        `agent/transfer.py`'s `browser_transfer` (success, timeout, or an
        exception) — not just success. Without this, a stale "Join as
        supervisor" banner for a room that `delete_room_on_close` has already
        torn down survives on the console indefinitely, and `GET /events`
        replaying its full history on every reconnect (see `backend/events.py`)
        would resurrect it after a page reload. Best effort — the transfer
        itself has already completed or degraded by the time this runs."""
        try:
            response = await self._http.post(
                "/consultations", json={"room": room, "closed": True}
            )
            if response.status_code >= 400:
                logger.warning("consultation-closed POST returned %s", response.status_code)
        except httpx.HTTPError as exc:
            logger.warning("consultation-closed POST failed: %s", exc)

    async def post_transcript(self, line: TranscriptLine) -> None:
        """Push one completed turn to the console's live transcript.

        Best-effort like the metrics post: a transcript pane that stops
        updating is a cosmetic loss, and must never take the call with it.
        """
        try:
            response = await self._http.post("/transcript", json=line.model_dump(mode="json"))
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("could not post transcript line: %s", exc)

    async def post_call_started(self, room: str) -> None:
        """Tell the backend a new call has begun, so the console can separate
        it from the last one and restart its latency figures.

        Best effort, like every other console-facing post: if this fails the
        console shows a run-on transcript, which is a cosmetic loss and must
        never take the call with it.
        """
        try:
            response = await self._http.post("/calls/started", json={"room": room})
            response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("could not post call boundary: %s", exc)

    async def post_turn_metric(self, metric: TurnMetric) -> None:
        """Best effort. A metrics failure must never interrupt a live call."""
        try:
            response = await self._http.post("/metrics/turn", json=metric.model_dump(mode="json"))
            if response.status_code >= 400:
                logger.debug("metric POST returned %s", response.status_code)
        except httpx.HTTPError as exc:
            logger.debug("metric POST failed: %s", exc)
