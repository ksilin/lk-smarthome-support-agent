"""Guards on the dates of the seeded demo data.

The files in `data/*.json` hold absolute dates, written as of the anchor in
`data/seed-anchor.json`. `backend/seed_dates.py` moves every date by
`today - anchor` when the store loads. These tests check that the loaded data
is current on any day, and that the shift keeps the relationships between the
dates.
"""

import json
import re
from datetime import date, timedelta
from pathlib import Path

import pytest

from backend import seed_dates, store

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@pytest.fixture(autouse=True)
def _reload_store_for_today():
    store.reload()
    yield
    store.reload()


def _seeded_accounts() -> list[str]:
    """Every account in the seed file, read from disk so a new one is covered
    automatically instead of being silently skipped by a hardcoded list."""
    return [c["account_id"] for c in json.loads((DATA / "customers.json").read_text())]


def test_the_in_transit_orders_have_not_already_arrived():
    """'What's the status of my most recent order?' is a demo beat. An ETA in
    the past makes the agent sound broken even though it reports correctly.

    Checked for every callable account, not only ACC-1001."""
    in_transit = [o for o in store.list_orders("ACC-1001") if o.status == "in_transit"]
    assert in_transit, "the demo needs an in-transit order"

    for account in _seeded_accounts():
        for order in store.list_orders(account):
            if order.status == "in_transit":
                assert order.eta > seed_dates.utc_today(), (account, order.order_id, order.eta)


@pytest.mark.parametrize("today", [date(2026, 1, 1), date(2027, 6, 30), date(2031, 2, 28)])
def test_the_shift_makes_the_anchor_today_on_any_date(today):
    store.reload(today=today)
    thermostat = {d.name: d for d in store.list_devices("ACC-1001")}["Living Room Thermostat"]
    assert thermostat.last_seen.date() == today
    order = store.list_orders("ACC-1001")[0]
    assert order.eta - today == date(2026, 8, 29) - seed_dates.anchor()


def test_the_shift_does_not_write_the_files():
    before = {p.name: p.read_text() for p in DATA.glob("*.json")}
    store.reload(today=seed_dates.utc_today() + timedelta(days=400))
    after = {p.name: p.read_text() for p in DATA.glob("*.json")}
    assert before == after


def test_orders_are_ordered_relative_to_each_other():
    """Timeless: the newest order must remain newest whatever the absolute dates."""
    orders = store.list_orders("ACC-1001")
    assert [o.order_id for o in orders] == ["ORD-88213", "ORD-87004"]
    assert orders[0].placed_on > orders[1].placed_on


def test_every_order_is_placed_before_its_eta():
    for account in _seeded_accounts():
        for order in store.list_orders(account):
            if order.eta:
                assert order.placed_on <= order.eta, order.order_id


def test_the_offline_sensor_was_last_seen_before_the_online_devices():
    """The offline garage sensor is the honest-failure beat; it must look
    genuinely stale next to the devices that are still reporting."""
    devices = {d.name: d for d in store.list_devices("ACC-1001")}
    offline = devices["Garage Motion Sensor"]
    online = devices["Living Room Thermostat"]
    assert offline.online is False
    assert online.online is True
    assert offline.last_seen < online.last_seen



def test_the_seeded_accounts_doc_quotes_no_absolute_dates():
    """The demo guide describes the seed dates as relative ("ETA in 2 days").
    An absolute date in that text is wrong on every day except one, because
    the store moves the dates at load time."""
    text = (ROOT / "docs" / "DEMO-RUNBOOK.md").read_text()
    start = text.index("## The seeded accounts")
    section = text[start : text.index("\n## ", start + 1)]
    assert not re.findall(r"\d{4}-\d{2}-\d{2}", section)
