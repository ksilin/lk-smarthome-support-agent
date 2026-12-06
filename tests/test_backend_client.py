import httpx
import pytest

from agent.backend_client import SupportPlatformClient
from backend.schemas import HandoffSummary


def _client(handler) -> SupportPlatformClient:
    transport = httpx.MockTransport(handler)
    return SupportPlatformClient(
        base_url="http://testserver",
        http=httpx.AsyncClient(transport=transport, base_url="http://testserver"),
    )


async def test_lookup_account_returns_a_customer():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/customers/lookup"
        assert request.url.params["phone"] == "+15550142"
        return httpx.Response(
            200,
            json={
                "account_id": "ACC-1001",
                "account_number": "SH-4471-2208",
                "name": "Sarah Chen",
                "phone": "+15550142",
                "address": "418 Larkin Street, Portland, OR 97205",
                "subscription": {"tier": "Secure Plus", "status": "active",
                                 "renews_on": "2026-11-04", "video_retention_days": 30},
            },
        )

    client = _client(handler)
    customer = await client.lookup_account(phone="+15550142")
    assert customer is not None
    assert customer.name == "Sarah Chen"
    await client.aclose()


async def test_lookup_account_returns_none_on_404():
    client = _client(lambda r: httpx.Response(404, json={"detail": "no matching account"}))
    assert await client.lookup_account(phone="+19998887777") is None
    await client.aclose()


async def test_find_device_returns_none_on_404():
    client = _client(lambda r: httpx.Response(404, json={"detail": "nope"}))
    assert await client.find_device("ACC-1001", "pool heater") is None
    await client.aclose()


async def test_search_kb_returns_empty_list_on_404():
    client = _client(lambda r: httpx.Response(404, json={"detail": "nope"}))
    assert await client.search_kb("anything") == []
    await client.aclose()


async def test_post_handoff_sends_the_payload():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = request.content
        return httpx.Response(200, json={"ok": True})

    client = _client(handler)
    await client.post_handoff(HandoffSummary(customer_name="Sarah Chen"))
    assert seen["path"] == "/handoffs"
    assert b"Sarah Chen" in seen["body"]
    await client.aclose()


async def test_post_turn_metric_does_not_raise_on_a_transport_failure():
    """Connection refused mid-call must not interrupt the call. This is the
    path the try/except actually exists for."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    from backend.schemas import TurnMetric

    client = _client(handler)
    await client.post_turn_metric(TurnMetric(room="r1", total_ms=100))
    await client.aclose()


async def test_post_handoff_does_not_raise_on_a_transport_failure():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = _client(handler)
    await client.post_handoff(HandoffSummary(customer_name="Sarah Chen"))
    await client.aclose()


async def test_post_handoff_logs_a_warning_when_the_backend_rejects_it(caplog):
    """A 422 does not raise in httpx, so without an explicit status check a
    rejected handoff would vanish silently."""
    import logging

    client = _client(lambda r: httpx.Response(422, json={"detail": "bad"}))
    with caplog.at_level(logging.WARNING):
        await client.post_handoff(HandoffSummary(customer_name="Sarah Chen"))
    assert any("422" in record.message or "422" in str(record.args)
               for record in caplog.records)
    await client.aclose()
