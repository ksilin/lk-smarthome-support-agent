"""Move the seed dates to today when the store loads them.

The seed data in `data/*.json` encodes *relative* facts: an order placed four
days ago that arrives in two days, a sensor last seen three days ago. The
files hold absolute dates, written as of the anchor date in
`data/seed-anchor.json`. Without a shift, these facts drift into the past, and
the demo describes a delivery that was due last month.

`shift_to(records, today)` adds `today - anchor` to every ISO date and
datetime value. All relationships between the dates stay the same. The files
on disk do not change, so a clean checkout is always current and `git status`
stays clean.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ANCHOR_FILE = DATA_DIR / "seed-anchor.json"

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
DATETIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(T\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:\d{2})?)$")


def utc_today() -> date:
    """Today in UTC. The seed timestamps are UTC (`...Z`)."""
    return datetime.now(UTC).date()


def anchor() -> date:
    """The date as of which the seed files were written."""
    return date.fromisoformat(json.loads(ANCHOR_FILE.read_text())["anchor"])


def _shift(value, delta: timedelta):
    if isinstance(value, dict):
        return {k: _shift(v, delta) for k, v in value.items()}
    if isinstance(value, list):
        return [_shift(v, delta) for v in value]
    if not isinstance(value, str):
        return value
    if DATE_RE.match(value):
        return (date.fromisoformat(value) + delta).isoformat()
    m = DATETIME_RE.match(value)
    if m:
        day, rest = m.groups()
        return (date.fromisoformat(day) + delta).isoformat() + rest
    return value


def shift_to(records, today: date | None = None):
    """Return `records` with every date moved so that the anchor becomes `today`."""
    delta = (today or utc_today()) - anchor()
    return _shift(records, delta)
