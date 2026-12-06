import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend import events
from backend.app import app


@pytest.fixture(autouse=True)
def clean_bus():
    events.bus.clear()
    app_module._handoffs.clear()
    app_module._turn_totals.clear()
    yield
    events.bus.clear()
    app_module._handoffs.clear()
    app_module._turn_totals.clear()


@pytest.fixture
def client():
    return TestClient(app)


SUMMARY = {
    "customer_name": "Sarah Chen",
    "account_number": "SH-4471-2208",
    "verified": True,
    "intent": "device_troubleshooting",
    "steps_taken": ["Looked up account by caller ID", "Checked garage motion sensor"],
    "tool_results_cited": ["DEV-2004 offline since 2026-08-16, battery 4%"],
    "sentiment": "frustrated",
    "recommended_next_action": "Ship replacement batteries under warranty",
}


def test_post_handoff_is_accepted_and_retrievable(client):
    body = client.post("/handoffs", json=SUMMARY).json()
    assert body["ok"] is True
    # The backend mints the id the console addresses when the human records
    # how the call ended (POST /handoffs/{id}/outcome).
    assert body["handoff_id"]
    stored = client.get("/handoffs").json()
    assert len(stored) == 1
    assert stored[0]["customer_name"] == "Sarah Chen"
    assert stored[0]["created_at"] is not None


def test_post_handoff_rejects_an_unknown_intent(client):
    bad = {**SUMMARY, "intent": "not_a_real_intent"}
    assert client.post("/handoffs", json=bad).status_code == 422


def test_metrics_summary_computes_percentiles(client):
    for total in (100, 200, 300, 400, 1000):
        client.post("/metrics/turn", json={"room": "r1", "total_ms": total})
    summary = client.get("/metrics/summary").json()
    assert summary["count"] == 5
    assert summary["p50_ms"] == 300
    assert summary["p95_ms"] == 1000


def test_metrics_summary_is_empty_before_any_turn(client):
    summary = client.get("/metrics/summary").json()
    assert summary == {"count": 0, "p50_ms": None, "p95_ms": None}


def test_percentiles_agree_with_the_console_on_an_even_sample_count(client):
    """An even count makes pct/100*n a whole number, which is where Python's
    banker's rounding and JS Math.round used to diverge."""
    for total in (100, 200, 300, 400):
        client.post("/metrics/turn", json={"room": "r1", "total_ms": total})
    summary = client.get("/metrics/summary").json()
    assert summary["count"] == 4
    assert summary["p50_ms"] == 200
    assert summary["p95_ms"] == 400


def test_console_page_is_served(client):
    r = client.get("/console")
    assert r.status_code == 200
    assert "Handoff" in r.text


def test_the_human_can_record_how_a_handed_over_call_ended(client):
    """The outcome is set from the console, by the person who took the call.

    It cannot come from the agent: once `MoveParticipant` bridges a human in,
    the agent is silent by design (agent/transfer.py `_hand_over`), so it never
    hears whether the problem was solved. Inferring an outcome from the
    transcript would be the kind of confident guess the rest of this build
    refuses to make.
    """
    handoff_id = client.post("/handoffs", json=SUMMARY).json()["handoff_id"]

    assert client.get("/handoffs").json()[-1]["outcome"] == "open"

    updated = client.post(f"/handoffs/{handoff_id}/outcome", json={"outcome": "resolved"})
    assert updated.status_code == 200
    assert updated.json()["outcome"] == "resolved"
    assert client.get("/handoffs").json()[-1]["outcome"] == "resolved"


def test_an_unknown_handoff_is_a_404_not_a_silent_no_op(client):
    """A console addressing a handoff the backend restarted away from must be
    told, not left showing a button that does nothing."""
    assert client.post("/handoffs/nope/outcome", json={"outcome": "resolved"}).status_code == 404


def test_an_invalid_outcome_is_rejected(client):
    """`outcome` backs a resolution rate. A free-text value would make that
    number quietly meaningless."""
    handoff_id = client.post("/handoffs", json=SUMMARY).json()["handoff_id"]
    bad = client.post(f"/handoffs/{handoff_id}/outcome", json={"outcome": "sort of"})
    assert bad.status_code == 422


def test_the_outcome_change_is_published_so_a_second_console_sees_it(client):
    """The demo runs two views of the same call. A button that only updates
    the page it was pressed on desynchronises them."""
    from backend import events

    handoff_id = client.post("/handoffs", json=SUMMARY).json()["handoff_id"]
    client.post(f"/handoffs/{handoff_id}/outcome", json={"outcome": "unresolved"})

    published = [e for e in events.bus.history() if e["type"] == "handoff_outcome"]
    assert published[-1]["data"] == {"handoff_id": handoff_id, "outcome": "unresolved"}


def test_a_handoff_records_how_long_the_caller_had_been_on_the_line(client):
    """The supervisor's first question is "how long have they been waiting".

    Computed by the backend from the call boundary the agent already posts, so
    the agent does not have to carry a clock. It is time-at-handover, not final
    call length — the card is a snapshot taken the moment a human is asked for.
    """
    client.post("/calls/started", json={"room": "r1"})

    summary = client.post("/handoffs", json=SUMMARY).json()
    handoff = client.get("/handoffs").json()[-1]

    assert summary["ok"] is True
    assert handoff["call_duration_s"] is not None
    assert handoff["call_duration_s"] >= 0


def test_a_handoff_with_no_call_boundary_has_no_duration_rather_than_zero(client):
    """A worker that started before this backend did posts a handoff with no
    boundary behind it. Zero would read as "answered instantly"."""
    import backend.app as app_module

    app_module._call_started_at = None
    client.post("/handoffs", json=SUMMARY)

    assert client.get("/handoffs").json()[-1]["call_duration_s"] is None


def test_the_duration_is_measured_from_the_boundary_not_from_process_start(client):
    """Two calls in one process must not make the second one look hours long."""
    import time

    client.post("/calls/started", json={"room": "first"})
    time.sleep(0.05)
    client.post("/calls/started", json={"room": "second"})
    client.post("/handoffs", json=SUMMARY)

    duration = client.get("/handoffs").json()[-1]["call_duration_s"]
    assert duration < 0.05, (
        f"duration {duration}s spans a previous call — it must restart at each "
        f"call boundary"
    )


def test_a_new_call_clears_the_previous_call_s_handoff_cards(client):
    """Cards are per-call, like the turn metrics were.

    `_handoffs` grew for the life of the process, so a rehearsal's cards were
    still on the console during the next call — and a card is a claim about a
    caller who is no longer on the line. Found while clearing test data before
    the panel: three test cards were still on screen.
    """
    client.post("/calls/started", json={"room": "first"})
    client.post("/handoffs", json=SUMMARY)
    assert len(client.get("/handoffs").json()) == 1

    client.post("/calls/started", json={"room": "second"})

    assert client.get("/handoffs").json() == [], (
        "the previous call's handoff cards survived into this call"
    )


def test_the_reset_button_also_clears_the_cards(client):
    """Between rehearsals there may be no call to wait for."""
    client.post("/calls/started", json={"room": "r"})
    client.post("/handoffs", json=SUMMARY)

    client.post("/session/reset")

    assert client.get("/handoffs").json() == []
