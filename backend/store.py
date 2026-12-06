"""In-memory data store loaded from seeded JSON.

Pure query functions only — no HTTP, no framework imports. This keeps the
whole data layer testable without starting a server.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import get_args

from backend.schemas import (
    Customer,
    Device,
    DeviceMatch,
    DeviceType,
    KBArticle,
    Order,
)
from backend.seed_dates import shift_to

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

_customers: list[Customer] = []
_devices: list[Device] = []
_orders: list[Order] = []
_kb: list[KBArticle] = []


def _digits(value: str) -> str:
    """Reduce a phone number to digits so formatting differences don't matter."""
    return re.sub(r"\D", "", value or "")


def _alnum(value: str) -> str:
    """Reduce an account number to lowercase alphanumerics.

    Callers SAY their account number, and speech-to-text delivers no
    punctuation: "S H four four seven one two two zero eight" arrives as
    "SH44712208", never "SH-4471-2208". Comparing the raw strings fails every
    time. This mirrors what `_digits` already does for phone numbers.
    """
    return re.sub(r"[^a-z0-9]", "", (value or "").casefold())


def _load(name: str, today: date | None) -> list[dict]:
    return shift_to(json.loads((DATA_DIR / name).read_text()), today)


def reload(today: date | None = None) -> None:
    """Re-read every JSON file. Called at import and available for tests.

    The seed dates move so that `data/seed-anchor.json` becomes `today`
    (default: the real date). See `backend/seed_dates.py`.
    """
    global _customers, _devices, _orders, _kb
    _customers = [Customer(**r) for r in _load("customers.json", today)]
    _devices = [Device(**r) for r in _load("devices.json", today)]
    _orders = [Order(**r) for r in _load("orders.json", today)]
    _kb = [KBArticle(**r) for r in _load("kb.json", today)]



def _within_one_edit(a: str, b: str) -> bool:
    """True if `a` and `b` differ by at most one insert, delete or substitution.

    Account numbers are *spoken*, and a caller reciting ten characters at 2am
    will occasionally have one of them duplicated, dropped or misheard between
    their mouth and the tool call. Exact matching turns that single slip into a
    total miss, which on a live call cost three attempts and a failed transfer
    (LESSONS-LEARNED #24).

    Deliberately one edit, not two. Two starts matching numbers the caller
    never said, and the failure mode there is confidently opening the wrong
    person's account. Callers of this must also refuse when more than one
    account is within the tolerance — see `find_customer`.
    """
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif skipped:
            return False
        else:
            skipped = True
            j += 1
    return True


def find_customer(
    phone: str | None = None, account_number: str | None = None
) -> Customer | None:
    """Resolve an account by phone number or account number.

    Phone matching compares the last 7 digits so that country codes, spacing,
    and punctuation differences between caller ID and seed data don't cause a
    miss.

    Account-number matching is case-insensitive, and tolerates **one** spoken
    slip (a duplicated, dropped or misheard character) provided exactly one
    account is that close. A near match is still a match for *finding* someone;
    it is deliberately not enough to *verify* them — `agent/tools.py` only sets
    `verified` on an exact match, so a fuzzy hit falls through to the
    last-four check that exists for precisely this purpose.
    """
    if not phone and not account_number:
        raise ValueError("find_customer requires phone or account_number")

    if phone:
        needle = _digits(phone)[-7:]
        for customer in _customers:
            if customer.phone and _digits(customer.phone)[-7:] == needle:
                return customer

    if account_number:
        needle = _alnum(account_number)
        if needle:
            for customer in _customers:
                if _alnum(customer.account_number) == needle:
                    return customer
            # No exact match: allow a single dictation slip, but only when it
            # picks out exactly one account. Two candidates means we do not
            # know which, and guessing would open the wrong person's account.
            near = [c for c in _customers if _within_one_edit(_alnum(c.account_number), needle)]
            if len(near) == 1:
                return near[0]

    return None


def get_customer(account_id: str) -> Customer | None:
    """Resolve a customer by their internal account_id."""
    for customer in _customers:
        if customer.account_id == account_id:
            return customer
    return None


def list_devices(account_id: str) -> list[Device]:
    return [d for d in _devices if d.account_id == account_id]


def _normalise(value: str) -> str:
    """Lowercase, and collapse the separators speech-to-text does not produce.

    `living_room` in the seed data and "living room" from a caller have to
    compare equal.
    """
    return re.sub(r"[\s_-]+", " ", (value or "").strip().casefold())


# Words that carry no device information. Kept deliberately short: this list
# only has to stop obvious filler being reported to the caller as "there is no
# 'my' on this account". Anything it misses is a slightly clumsy caveat, never
# a wrong status.
_FILLER = frozenset({
    "a", "an", "the", "my", "our", "your", "his", "her", "their", "its",
    "this", "that", "these", "those", "is", "are", "was", "on", "off", "in",
    "at", "of", "for", "to", "and", "or", "please", "check", "checking",
    "status", "state", "tell", "show", "what", "how", "about", "me", "i",
})


def match_device(account_id: str, query: str) -> DeviceMatch | None:
    """Match a device, and report what the caller said that does not fit it.

    The matching itself is unchanged — room, then name fragment, then type, in
    that order, because room is the most specific. What is new is that the last
    two tiers can hand back a device the caller never described, and the result
    now says so:

        match_device("ACC-1001", "kitchen camera")
        # -> Front Door Camera, unknown_terms=["kitchen"]
        match_device("ACC-1001", "garage camera")
        # -> Garage Motion Sensor, requested_type="camera"

    Both used to be indistinguishable from an exact hit, and the agent reported
    a real device's real status under the caller's wrong name. On a caller
    saying "my kitchen camera is showing smoke" that produced "the kitchen
    camera shows no smoke or fire, it appears normal" — a confident negative
    safety claim about a device that does not exist, from a schema with no such
    field (docs/learning/ESCALATION-AUDIT.md §5, OQ-28).

    Deciding this is the store's job, not the agent's: whether an account has a
    kitchen is a fact about the account (D4). How to phrase the correction is
    the agent's.
    """
    needle = _normalise(query)
    candidates = list_devices(account_id)

    matched: Device | None = None
    matched_on: str | None = None

    for device in candidates:
        if device.room and _normalise(device.room) in needle:
            matched, matched_on = device, "room"
            break
    if matched is None:
        for device in candidates:
            name = device.name.casefold()
            if needle in name or name in needle:
                matched, matched_on = device, "name"
                break
    if matched is None:
        for device in candidates:
            if device.type in needle:
                matched, matched_on = device, "type"
                break
    if matched is None or matched_on is None:
        return None

    # A device type the caller named that is not what came back. "garage
    # camera" matches the garage room and returns a motion sensor; the caller
    # asked about a camera and would be told about a sensor.
    requested_type: str | None = None
    for type_word in get_args(DeviceType):
        if type_word in needle and type_word != matched.type:
            requested_type = type_word
            break

    # Words that name nothing on this account. Compared against every device's
    # room and name, not just the matched one, so "front door" is never
    # reported as unknown merely because the thermostat came back.
    known_words: set[str] = set(get_args(DeviceType))
    for device in candidates:
        known_words.update(_normalise(device.name).split())
        if device.room:
            known_words.update(_normalise(device.room).split())

    unknown_terms = [
        word
        for word in needle.split()
        if word and word not in _FILLER and word not in known_words
    ]

    return DeviceMatch(
        device=matched,
        matched_on=matched_on,
        requested_type=requested_type,
        unknown_terms=unknown_terms,
    )


def find_device(account_id: str, query: str) -> Device | None:
    """The matched device alone, with no substitution information.

    Kept because several callers only ever wanted the device. Anything that
    reports a status to a caller should use `match_device` instead — dropping
    the caveat is how a substitution becomes a confident wrong answer.
    """
    match = match_device(account_id, query)
    return match.device if match else None


def list_orders(account_id: str) -> list[Order]:
    """Newest first, so 'my most recent order' is simply the first element."""
    return sorted(
        (o for o in _orders if o.account_id == account_id),
        key=lambda o: o.placed_on,
        reverse=True,
    )


def search_kb(query: str, limit: int = 3) -> list[KBArticle]:
    """Keyword overlap scoring.

    Deliberately naive: a real deployment would use vector search over the
    customer's own help centre. Returning nothing for an unmatched query is
    deliberate — it is what triggers honest escalation instead of invention.

    Single-word keywords are matched as tokens; multi-word keywords are matched
    as substrings of the casefolded query.
    """
    words = {w for w in re.findall(r"[a-z]+", query.casefold()) if len(w) > 2}
    query_lower = query.casefold()
    scored: list[tuple[int, KBArticle]] = []
    for article in _kb:
        score = 0
        for kw in article.keywords:
            # Multi-word keywords are matched as substrings; single-word as tokens
            if " " in kw:
                if kw.casefold() in query_lower:
                    score += 1
            else:
                if kw.casefold() in words:
                    score += 1
        if score:
            scored.append((score, article))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [article for _, article in scored[:limit]]


reload()
