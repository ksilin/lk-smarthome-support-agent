import json
from pathlib import Path

import pytest

from backend.schemas import Customer, Device, KBArticle, Order

DATA = Path(__file__).resolve().parents[1] / "data"


def _load(name: str) -> list[dict]:
    return json.loads((DATA / name).read_text())


def test_customers_parse():
    customers = [Customer(**row) for row in _load("customers.json")]
    assert len(customers) >= 2


def test_one_customer_is_findable_by_phone_and_one_is_not():
    customers = [Customer(**row) for row in _load("customers.json")]
    assert any(c.phone for c in customers)
    assert any(c.phone is None for c in customers)


def test_devices_include_a_living_room_thermostat_and_an_offline_device():
    devices = [Device(**row) for row in _load("devices.json")]
    assert any(d.type == "thermostat" and d.room == "living_room" for d in devices)
    assert any(d.online is False for d in devices)


def test_orders_include_one_in_transit():
    orders = [Order(**row) for row in _load("orders.json")]
    assert any(o.status == "in_transit" for o in orders)


def test_kb_articles_parse():
    articles = [KBArticle(**row) for row in _load("kb.json")]
    assert len(articles) >= 3
