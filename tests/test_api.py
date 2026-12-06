import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import store
from backend.app import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_lookup_by_phone(client):
    # Read from seed data, not a literal: README section 4 requires replacing
    # this number with the real demo phone before the first rehearsal.
    seeded = store.get_customer("ACC-1001").phone
    r = client.get("/customers/lookup", params={"phone": seeded})
    assert r.status_code == 200
    assert r.json()["name"] == store.get_customer("ACC-1001").name


def test_lookup_by_account_number(client):
    r = client.get("/customers/lookup", params={"account_number": "SH-9032-5517"})
    assert r.status_code == 200
    assert r.json()["account_id"] == "ACC-1002"


def test_lookup_unknown_phone_returns_404(client):
    assert client.get("/customers/lookup", params={"phone": "+19998887777"}).status_code == 404


def test_lookup_without_criteria_returns_422(client):
    assert client.get("/customers/lookup").status_code == 422


def test_list_devices(client):
    r = client.get("/customers/ACC-1001/devices")
    assert r.status_code == 200
    assert len(r.json()) == 4


def test_find_device_by_room(client):
    """The endpoint returns a DeviceMatch — the device plus how it was reached.

    A caller who names the room exactly is not a substitution, so both caveat
    fields must be empty; a test that only checked the device would pass just
    as happily if every lookup were flagged.
    """
    r = client.get("/customers/ACC-1001/devices/find", params={"q": "living room"})
    assert r.status_code == 200
    body = r.json()
    assert body["device"]["type"] == "thermostat"
    assert body["device"]["current_temp_f"] == 71.5
    assert body["matched_on"] == "room"
    assert body["requested_type"] is None
    assert body["unknown_terms"] == []


def test_find_device_miss_returns_404(client):
    r = client.get("/customers/ACC-1001/devices/find", params={"q": "pool heater"})
    assert r.status_code == 404


def test_orders_newest_first(client):
    r = client.get("/customers/ACC-1001/orders")
    assert [o["order_id"] for o in r.json()] == ["ORD-88213", "ORD-87004"]


def test_subscription(client):
    r = client.get("/customers/ACC-1001/subscription")
    assert r.json()["tier"] == "Secure Plus"
    assert r.json()["video_retention_days"] == 30


def test_subscription_unknown_account_returns_404(client):
    assert client.get("/customers/ACC-9999/subscription").status_code == 404


def test_kb_search_hit(client):
    r = client.get("/kb/search", params={"q": "how long is video stored"})
    assert r.status_code == 200
    assert r.json()[0]["article_id"] == "KB-101"


def test_kb_search_miss_returns_empty_list(client):
    r = client.get("/kb/search", params={"q": "solar panel integration roadmap"})
    assert r.status_code == 200
    assert r.json() == []


def test_post_consultation_broadcasts_an_sse_event(client):
    from backend import events

    r = client.post(
        "/consultations", json={"room": "consult-call-1-ab12", "customer_name": "Sarah Chen"}
    )
    assert r.status_code == 200
    assert r.json() == {"ok": True}
    published = events.bus.history()[-1]
    assert published["type"] == "consultation"
    assert published["data"]["room"] == "consult-call-1-ab12"
    assert published["data"]["customer_name"] == "Sarah Chen"


def test_token_rejects_a_room_outside_the_consultation_prefix(client, monkeypatch):
    """POST /token mints real LiveKit publish/subscribe credentials — a
    caller must not be able to name an arbitrary room (e.g. a live caller's
    room) and get access to it just by asking."""
    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post("/token", json={"room": "call-abc123", "identity": "supervisor"})
    assert r.status_code == 422


def test_token_rejects_an_empty_identity(client, monkeypatch):
    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post("/token", json={"room": "consult-x", "identity": ""})
    assert r.status_code == 422


def test_token_without_livekit_env_returns_503(client, monkeypatch):
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    monkeypatch.delenv("LIVEKIT_URL", raising=False)
    r = client.post("/token", json={"room": "consult-x", "identity": "supervisor"})
    assert r.status_code == 503


def test_token_mints_a_jwt_when_livekit_env_is_configured(client, monkeypatch):
    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post("/token", json={"room": "consult-x", "identity": "supervisor"})
    assert r.status_code == 200
    body = r.json()
    assert body["url"] == "wss://example.livekit.cloud"
    assert body["token"].count(".") == 2  # header.payload.signature


def test_web_demo_agent_name_matches_the_agent_s_rtc_session_decorator():
    """backend.app.WEB_DEMO_AGENT_NAME is a hand-synced literal, not an
    import — backend/ never imports agent/ (see CONSULT_ROOM_PREFIX's own
    comment). A test that reused the same constant on both sides would prove
    nothing, so this reads the real agent source instead, same pattern as
    tests/test_transfer.py::test_console_mints_the_identity_the_agent_actually_waits_for.

    If this drifts, POST /token's RoomConfiguration requests dispatch for an
    agent name nobody registers under: the web fallback connects, and no
    worker ever answers — silently, with no error surfaced anywhere.
    """
    from pathlib import Path

    from backend.app import WEB_DEMO_AGENT_NAME

    agent_source = Path("agent/main.py").read_text()
    assert f'agent_name="{WEB_DEMO_AGENT_NAME}"' in agent_source, (
        "backend.app.WEB_DEMO_AGENT_NAME does not match agent/main.py's "
        "@server.rtc_session(agent_name=...) decorator"
    )


def _decode_unverified(token: str) -> dict:
    import jwt

    return jwt.decode(token, options={"verify_signature": False})


def test_token_for_the_web_demo_room_is_accepted_and_carries_explicit_dispatch(client, monkeypatch):
    """The web fallback client's room must come back with explicit agent
    dispatch attached, or a browser connecting to it never gets an agent —
    see backend.app.WEB_DEMO_AGENT_NAME."""
    from backend.app import WEB_DEMO_AGENT_NAME, WEB_DEMO_ROOM

    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post(
        "/token",
        json={
            "room": WEB_DEMO_ROOM,
            "identity": "web-caller-1",
            "attributes": {"caller.phone": "+15550142"},
        },
    )
    assert r.status_code == 200
    claims = _decode_unverified(r.json()["token"])
    assert claims["attributes"] == {"caller.phone": "+15550142"}
    dispatched_agents = claims["roomConfig"]["agents"]
    assert dispatched_agents == [{"agentName": WEB_DEMO_AGENT_NAME}]


def test_token_for_a_consultation_room_is_accepted_without_dispatch_config(client, monkeypatch):
    """Dispatch-config injection must stay scoped to the web-demo room —
    a consultation-room token (the pre-existing Task 12b path) must not
    start carrying agent dispatch it never asked for."""
    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post("/token", json={"room": "consult-x", "identity": "supervisor"})
    assert r.status_code == 200
    claims = _decode_unverified(r.json()["token"])
    assert "roomConfig" not in claims


def test_token_still_rejects_an_arbitrary_room_name(client, monkeypatch):
    """A room that is neither the fixed web-demo room nor a consult-*
    room must still be refused, even when the request otherwise looks like
    a legitimate web-client call (attributes included)."""
    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post(
        "/token",
        json={
            "room": "smarthome-web-demo-fake",
            "identity": "web-caller-1",
            "attributes": {"caller.phone": "+15550142"},
        },
    )
    assert r.status_code == 422


def test_every_client_path_exists_on_the_app():
    """tests/test_backend_client.py hand-writes each expected path in its own
    mock handlers (e.g. `assert request.url.path == "/customers/lookup"`),
    so renaming a route in backend/app.py leaves every one of those tests
    green — they never talk to the real app — while breaking every tool at
    runtime. This reads the real routes registered on `app` and the real
    call sites in agent/backend_client.py, so a rename shows up here."""
    import re
    from pathlib import Path

    from backend import store
    from backend.app import app

    routes = {r.path for r in app.routes}
    source = Path("agent/backend_client.py").read_text()
    called_paths = re.findall(r'(?:_get|_http\.(?:get|post))\(\s*f?"([^"]+)"', source)
    assert called_paths, "regex matched nothing — it has drifted from backend_client.py's style"
    for p in called_paths:
        normalised = re.sub(r"\{[^}]+\}", "{account_id}", p)
        assert normalised in routes, f"{p} not served by the app"


def test_token_rejects_an_unsafe_attribute_value(client, monkeypatch):
    """Attribute values are caller-controlled strings written into a signed
    grant — they get the same safe-token-shape check as room/identity."""
    from backend.app import WEB_DEMO_ROOM

    monkeypatch.setenv("LIVEKIT_API_KEY", "fake-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "fake-secret-at-least-32-bytes-long")
    monkeypatch.setenv("LIVEKIT_URL", "wss://example.livekit.cloud")
    r = client.post(
        "/token",
        json={
            "room": WEB_DEMO_ROOM,
            "identity": "web-caller-1",
            "attributes": {"caller.phone": "+1 555; DROP TABLE"},
        },
    )
    assert r.status_code == 422


def test_web_still_returns_200(client):
    """Regression guard for Task 15: /demo composes /web in an iframe, but
    /web must keep working as a standalone page too."""
    assert client.get("/web").status_code == 200


def test_console_still_returns_200(client):
    """Regression guard for Task 15: /demo composes /console in an iframe,
    but /console must keep working as a standalone page too."""
    assert client.get("/console").status_code == 200


def test_demo_returns_200_and_embeds_both_pages(client):
    """GET /demo (Task 15) exists so a single Chrome "share this tab" screen
    share carries both the caller UI and the console — the presenter cannot
    share two separate tabs at once. It must actually embed both pages,
    not just link to them, or the "one tab" premise breaks."""
    r = client.get("/demo")
    assert r.status_code == 200
    assert 'src="/web"' in r.text
    assert 'src="/console"' in r.text


def test_demo_web_iframe_carries_microphone_permission():
    """The /web iframe in backend/demo/index.html must carry
    allow="microphone" — same-origin does not by itself grant getUserMedia
    to an iframe, the page needs an explicit Permissions-Policy allowlist
    entry. Reads the real source file instead of importing a shared
    constant, same pattern as
    test_web_demo_agent_name_matches_the_agent_s_rtc_session_decorator."""
    import re
    from pathlib import Path

    demo_source = Path("backend/demo/index.html").read_text()
    assert re.search(r'<iframe\s+[^>]*src="/web"[^>]*allow="microphone"', demo_source), (
        "backend/demo/index.html's /web iframe is missing allow=\"microphone\" — "
        "getUserMedia in the caller UI would silently fail inside /demo"
    )


def test_web_client_joins_the_room_the_backend_actually_allows():
    """`web/index.html`'s `ROOM_NAME` is a hand-synced copy of
    `backend.app.WEB_DEMO_ROOM` — one is JS, one is Python, so they cannot
    share a constant. This reads the JS source from disk as data rather
    than trusting the comment that says they must match.

    If they drift: `POST /token` refuses the unknown room with a 422 and
    the caller UI shows "Could not get a token". Better than silence, but
    it is a demo-day failure at the worst moment, and nothing else in the
    suite would catch it.
    """
    import re
    from pathlib import Path

    from backend.app import WEB_DEMO_ROOM

    web_source = Path("web/index.html").read_text()
    match = re.search(r'const ROOM_NAME = "([^"]+)"', web_source)
    assert match, "could not find `const ROOM_NAME = \"...\"` in web/index.html"
    assert match.group(1) == WEB_DEMO_ROOM, (
        f"web/index.html joins room {match.group(1)!r} but backend.app only "
        f"mints tokens for {WEB_DEMO_ROOM!r}"
    )


def test_web_client_sets_the_caller_id_attribute_the_agent_reads():
    """`web/index.html`'s `CALLER_ATTRIBUTE` and `agent/main.py`'s
    `WEB_CALLER_PHONE_ATTRIBUTE` are the two halves of the browser caller-ID
    path: the client writes the attribute into its access token, the agent
    reads it back off the participant. Both sides are read from disk here —
    importing either constant would prove only that it equals itself.

    If they drift there is no error anywhere. The attribute is set, the
    agent looks for a different key, finds nothing, and greets a seeded
    customer as a stranger — losing the single beat the demo is built on.
    """
    import re
    from pathlib import Path

    web_match = re.search(
        r'const CALLER_ATTRIBUTE = "([^"]+)"', Path("web/index.html").read_text()
    )
    agent_match = re.search(
        r'WEB_CALLER_PHONE_ATTRIBUTE = "([^"]+)"', Path("agent/main.py").read_text()
    )
    assert web_match, "could not find `const CALLER_ATTRIBUTE` in web/index.html"
    assert agent_match, "could not find `WEB_CALLER_PHONE_ATTRIBUTE` in agent/main.py"
    assert web_match.group(1) == agent_match.group(1), (
        f"web/index.html sets attribute {web_match.group(1)!r} but agent/main.py "
        f"reads {agent_match.group(1)!r} — browser caller ID would never resolve"
    )


def test_transcript_endpoint_fans_out_to_the_console(client):
    """A posted line reaches the SSE bus the console listens on.

    The transcript is deliberately not stored: it belongs to the call in
    progress, so a console reload starting empty is correct behaviour.
    """
    from backend import events

    seen: list[dict] = []
    original = events.bus.publish
    events.bus.publish = lambda evt: seen.append(evt)
    try:
        response = client.post(
            "/transcript",
            json={"room": "smarthome-web-demo", "speaker": "caller", "text": "Hello there"},
        )
    finally:
        events.bus.publish = original

    assert response.status_code == 200
    assert seen and seen[0]["type"] == "transcript"
    assert seen[0]["data"]["speaker"] == "caller"
    assert seen[0]["data"]["text"] == "Hello there"


def test_the_console_renders_every_speaker_the_agent_can_label():
    """The console and the agent must agree on the speaker labels.

    Four speakers across two rooms, and the agent chooses the strings
    (agent/main.py and agent/transfer.py supply `labels`). If the console
    styles only three of them, one party's turns render unlabelled and the
    panel cannot tell who spoke — the exact thing this pane exists to show.

    Read both sides from disk as data, per the guard convention: importing the
    same constant twice would prove only that it equals itself.
    """
    console = Path("backend/console/index.html").read_text()
    agent_main = Path("agent/main.py").read_text()
    transfer = Path("agent/transfer.py").read_text()

    observability = Path("agent/observability.py").read_text()
    src = agent_main + transfer + observability

    # Two ways a speaker gets named: through a session's `labels` map, and by
    # being handed straight to `report()` — tool traces and the handover
    # marker take the second route, and an earlier version of this test only
    # knew about the first.
    labels = set(re.findall(r'"(?:user|assistant)":\s*"(\w+)"', src))
    labels |= set(re.findall(r'\.report\(\s*"(\w+)"', src))
    labels |= set(re.findall(r'report\(\s*\n?\s*"(\w+)"', src))
    assert labels, "no speaker labels found in the agent — did the mapping move?"

    for speaker in labels:
        assert f'data-who="{speaker}"' in console, (
            f"the agent can emit speaker {speaker!r} but the console has no style for it"
        )


def test_the_company_name_agrees_across_the_prompt_and_every_visible_surface():
    """The agent says the company name aloud; three pages display it.

    Nothing connected those four strings. On 2026-08-26 the company was
    renamed from Hearth to Beacon across 16 files — exactly the change that
    leaves an agent saying one name above a page headed with another, and
    exactly the project's recurring bug class (HOW-IT-WORKS.md §9).

    The prompt is the source of truth because it is the only one the *caller*
    hears. Read from disk as data instead of importing, per the guard
    convention: importing the same constant twice proves only that it equals
    itself.
    """
    repo = Path(__file__).resolve().parents[1]

    prompt = (repo / "agent" / "prompts.py").read_text()
    match = re.search(r"You are the voice support agent for (\w+)", prompt)
    assert match, "could not find the company name in agent/prompts.py"
    company = match.group(1)

    for page in ("web/index.html", "backend/demo/index.html"):
        html = (repo / page).read_text()
        assert company in html, (
            f"{page} does not mention {company!r} — the agent introduces itself as "
            f"{company} and this page would show a different company"
        )

    # The old name must not survive anywhere a caller or the panel can see it.
    # `web/index.html`'s localStorage key is the one deliberate exception: it is
    # invisible, and renaming it would orphan a stored microphone choice.
    for page in ("web/index.html", "backend/demo/index.html"):
        visible = "\n".join(
            line for line in (repo / page).read_text().splitlines()
            if "MIC_STORAGE_KEY" not in line and not line.strip().startswith("//")
        )
        assert "Hearth" not in visible, f"{page} still shows the old company name"


def test_a_call_boundary_clears_the_latency_figures(client):
    """p50/p95 are per-call numbers and were being computed per-process.

    `_turn_totals` is a module-level list appended to on every turn and cleared
    by nothing, so the console's p95 accumulated across every call since the
    backend started. On 2026-08-27 a live console showed a p95 of 58 seconds —
    a figure that describes how long a human took to click "Join as
    supervisor" during an earlier call, displayed next to a claim about voice
    latency.
    """
    client.post("/metrics/turn", json={"room": "r1", "total_ms": 900.0})
    client.post("/metrics/turn", json={"room": "r1", "total_ms": 58000.0})
    assert client.get("/metrics/summary").json()["count"] == 2

    client.post("/calls/started", json={"room": "r2"})

    summary = client.get("/metrics/summary").json()
    assert summary["count"] == 0, "the previous call's turns survived into this one"
    assert summary["p95_ms"] is None


def test_a_call_boundary_clears_the_replay_history(client):
    """A console reloaded between calls rebuilt the previous call's transcript.

    `GET /events` replays the bus history to every new connection, so the
    fix has to clear that buffer and not merely tell the open page to wipe
    itself — otherwise the mess returns on the next reload.
    """
    from backend import events

    client.post("/transcript", json={"room": "r1", "speaker": "caller", "text": "hello"})
    assert any(e["type"] == "transcript" for e in events.bus.history())

    client.post("/calls/started", json={"room": "r2"})

    history = events.bus.history()
    assert not [e for e in history if e["type"] == "transcript"], (
        "the previous call's transcript is still replayed to a fresh console"
    )
    assert history and history[0]["type"] == "call_boundary", (
        "the boundary must be the first event in the new history, or a console "
        "reloading straight after a call starts sees no separator at all"
    )


def test_the_operator_reset_is_distinguishable_from_a_new_call(client):
    """The console labels the separator differently for each, so the operator
    can tell 'a call started' from 'I cleared the screen'."""
    from backend import events

    client.post("/session/reset")
    assert events.bus.history()[0]["data"]["kind"] == "reset"

    client.post("/calls/started", json={"room": "r9"})
    assert events.bus.history()[0]["data"]["kind"] == "call_started"


def test_clearing_history_does_not_disconnect_a_live_console(client):
    """`bus.clear()` also drops subscribers. Using it at a call boundary would
    silently stop the open console updating, with no error and no reconnect —
    the page would look alive and be dead."""
    from backend import events

    queue_count_before = len(events.bus._subscribers)
    events.bus._subscribers.append(__import__("asyncio").Queue())
    client.post("/calls/started", json={"room": "r3"})
    assert len(events.bus._subscribers) == queue_count_before + 1, (
        "a call boundary dropped a live subscriber"
    )
    events.bus._subscribers.pop()


def test_anything_the_console_hides_with_the_hidden_attribute_is_actually_hidden():
    """`hidden` loses to any author rule that sets `display`.

    `[hidden] { display: none }` is a USER-AGENT rule. An author rule like
    `.metrics { display: flex }` outranks it, so the attribute silently does
    nothing — which is exactly what happened to the "show latency" checkbox:
    it toggled an attribute no style was reading, and the numbers were on
    screen whether it was ticked or not. Nothing in the suite could see it,
    because the markup and the JavaScript were both correct.

    Generic on purpose: any future element hidden this way gets the same check.
    """
    html = (Path(__file__).resolve().parents[1] / "backend" / "console" / "index.html").read_text()

    hidden_classes = set()
    for tag in re.findall(r"<[^>]*\bhidden\b[^>]*>", html):
        cls = re.search(r'class="([^"]+)"', tag)
        if cls:
            hidden_classes.update(cls.group(1).split())

    assert hidden_classes, "expected at least one element hidden via the attribute"

    for cls in sorted(hidden_classes):
        sets_display = re.search(rf"\.{re.escape(cls)}\s*\{{[^}}]*\bdisplay\s*:", html)
        if not sets_display:
            continue
        override = re.search(
            rf"\.{re.escape(cls)}\[hidden\]\s*\{{[^}}]*display\s*:\s*none", html
        )
        assert override, (
            f'.{cls} sets `display` in CSS and is also used with the `hidden` '
            f'attribute. The author rule beats the user-agent `[hidden]` rule, '
            f'so `hidden` does nothing. Add: .{cls}[hidden] {{ display: none; }}'
        )


def test_the_console_shows_exactly_the_intended_latency_tiles(client):
    """The tile set is a deliberate choice, so it is asserted as a set.

    Two things this catches. A stage the agent measures but the console never
    renders: `transcription_delay` was discarded for a while, which left about
    a second of a 2.5s p50 unexplained on screen. And a tile creeping back that
    was removed on purpose: **p95 is not shown**. Over a demo call of ~20 turns
    the 95th percentile is one or two turns, and it lands in the tail exactly
    where `transfer_to_human` — which blocks on a human clicking Join — puts
    tens of seconds of "latency".

    Nothing guarded this before, so deleting a tile broke no test.
    """
    html = (Path(__file__).resolve().parents[1] / "backend" / "console" / "index.html").read_text()

    labels = re.findall(r'<div class="metric">.*?<span>(.*?)</span>', html, re.S)
    assert labels == [
        "hear · end of speech",
        "transcribe · final text",
        "think · first token",
        "speak · first audio",
        "p50 total",
        "turns",
    ], f"the latency tiles changed: {labels}"

    assert "transcription_ms" in html, "the console never reads the field the agent posts"

    # And the backend must accept it, so the agent's post is not silently dropped.
    r = client.post(
        "/metrics/turn",
        json={"room": "r", "transcription_ms": 310.0, "end_of_utterance_ms": 450.0,
              "total_ms": 2500.0},
    )
    assert r.status_code == 200


def test_the_card_colours_its_left_bar_by_outcome():
    """The bar is how a wall of cards is triaged without reading any of them.

    Green resolved, red unresolved, amber (the default) still open. Asserted
    against the console source because nothing else can see a CSS rule — the
    same reason the `hidden` bug survived a green suite.
    """
    html = (Path(__file__).resolve().parents[1] / "backend" / "console" / "index.html").read_text()

    assert re.search(r'\.card\[data-outcome="resolved"\]\s*\{[^}]*border-left-color', html), (
        "no rule colours a resolved card"
    )
    assert re.search(r'\.card\[data-outcome="unresolved"\]\s*\{[^}]*border-left-color', html), (
        "no rule colours an unresolved card"
    )
    # The attribute has to be set in both places or the rules never match:
    # once when the card is built, once when an outcome event arrives.
    assert 'el.dataset.outcome' in html, "the card never gets the attribute when created"
    assert '.dataset.outcome = data.outcome' in html, (
        "recording an outcome updates the label but not the bar"
    )


def test_the_card_shows_the_call_duration():
    html = (Path(__file__).resolve().parents[1] / "backend" / "console" / "index.html").read_text()
    assert "call_duration_s" in html, "the console never reads the field the backend sets"
    assert "on call" in html


def test_the_event_stream_tells_the_browser_how_fast_to_retry(client):
    """A dropped stream must come back in seconds, not in half a minute.

    The browser reconnects on its own, but the interval is browser-chosen and
    was measured at roughly 30 seconds here. `retry:` is the only way to
    influence it, and it has to be the first thing on the wire so it applies to
    every later reconnect.

    This matters because restarting the backend under an open console is
    routine on this project — and on 2026-08-27 a real phone call produced a
    correct transcript, metrics and handoff, all 200, while the console showed
    nothing: no browser was attached to the stream at all.
    """
    import asyncio

    from backend.app import _SSE_RETRY_MS, event_stream

    async def first_chunk():
        # Drives the generator directly: over HTTP the stream never ends, so a
        # TestClient read blocks forever waiting for a close that never comes.
        response = await event_stream()
        agen = response.body_iterator
        try:
            return await agen.__anext__()
        finally:
            await agen.aclose()

    first = asyncio.run(first_chunk())
    if isinstance(first, bytes):
        first = first.decode()
    assert first.startswith("retry:"), f"first line was {first!r}"
    assert _SSE_RETRY_MS <= 5000


def test_the_console_shows_whether_its_event_stream_is_connected():
    """A console whose stream has dropped looks exactly like a console on a
    quiet call. It has to say which."""
    html = (Path(__file__).resolve().parents[1] / "backend" / "console" / "index.html").read_text()
    assert "source.onopen" in html, "nothing marks the stream as live"
    assert "source.onerror" in html, "nothing notices the stream dropping"
    assert 'id="link"' in html
    # CLOSED means a reload is the only fix, and the operator must be told that
    # rather than watching a permanent "reconnecting".
    assert "EventSource.CLOSED" in html


def test_the_backend_is_started_with_a_graceful_shutdown_timeout():
    """Without it, restarting the backend orphans every open console forever.

    On SIGTERM uvicorn waits for in-flight requests to finish. `GET /events` is
    an SSE stream that never finishes, so the process releases the listening
    socket — letting a new instance bind, so the restart *looks* fine — and then
    lives on holding the console's TCP connection. The browser sees a healthy
    connection to a backend that receives nothing: no error, no reconnect, and a
    page that looks perfectly normal while showing nothing.

    Measured on 2026-08-27: a real phone call produced a correct transcript,
    metrics and handoff (every POST 200) while the console showed nothing, and
    two zombie uvicorns were found holding browser connections. A 25-hour-old
    one had been found the same morning.

    Reads the script from disk as data — the same pattern as every other guard
    on this project, and the only kind that can actually fail.
    """
    script = (Path(__file__).resolve().parents[1] / "scripts" / "run-backend.sh").read_text()

    match = re.search(r"--timeout-graceful-shutdown\s+(\d+)", script)
    assert match, (
        "scripts/run-backend.sh must pass --timeout-graceful-shutdown, or a "
        "restart leaves a zombie holding the console's event stream"
    )
    assert int(match.group(1)) <= 5, (
        f"graceful shutdown timeout is {match.group(1)}s — long enough that a "
        f"restart mid-demo leaves the console dark"
    )
