import re

import pytest

from backend import store

# Derived from the seed file: README section 4 invites you to rename the demo
# customer, and a literal here would turn that into a test failure.
SEEDED_NAME = store.get_customer("ACC-1001").name


def test_find_customer_by_phone_normalises_formatting():
    """Caller ID arrives punctuated differently depending on the carrier and,
    on an international leg, may carry a 00 prefix instead of a +. All of those
    must resolve to the same account.

    The number is read from the seed data, never hardcoded: README section 4
    instructs replacing it with the demo phone's real number, and a literal here
    would turn that mandatory setup step into a test failure.
    """
    seeded = store.get_customer("ACC-1001").phone
    digits = re.sub(r"\D", "", seeded)
    variants = (
        seeded,
        digits,
        "00" + digits,
        digits[-7:],
        " ".join(digits[i : i + 3] for i in range(0, len(digits), 3)),
    )
    for variant in variants:
        found = store.find_customer(phone=variant)
        assert found is not None, variant
        assert found.name == SEEDED_NAME


def test_find_customer_by_account_number_is_case_insensitive():
    found = store.find_customer(account_number="sh-4471-2208")
    assert found is not None
    assert found.account_id == "ACC-1001"


def test_find_customer_returns_none_for_unknown_phone():
    assert store.find_customer(phone="+19998887777") is None


def test_find_customer_requires_at_least_one_argument():
    with pytest.raises(ValueError):
        store.find_customer()


def test_find_device_matches_by_room():
    device = store.find_device("ACC-1001", "living room")
    assert device is not None
    assert device.type == "thermostat"


def test_find_device_matches_by_name_fragment():
    device = store.find_device("ACC-1001", "front door lock")
    assert device is not None
    assert device.device_id == "DEV-2003"


def test_find_device_matches_by_type():
    device = store.find_device("ACC-1001", "thermostat")
    assert device is not None
    assert device.type == "thermostat"


def test_find_device_returns_none_when_nothing_matches():
    assert store.find_device("ACC-1001", "swimming pool heater") is None


def test_find_device_is_scoped_to_the_account():
    assert store.find_device("ACC-1001", "hallway") is None


def test_list_orders_is_newest_first():
    orders = store.list_orders("ACC-1001")
    assert [o.order_id for o in orders] == ["ORD-88213", "ORD-87004"]


def test_search_kb_matches_keywords():
    results = store.search_kb("how long is my video stored")
    assert results
    assert results[0].article_id == "KB-101"


def test_search_kb_returns_empty_for_unrelated_query():
    assert store.search_kb("solar panel integration roadmap") == []


def test_get_customer_by_account_id():
    found = store.get_customer("ACC-1001")
    assert found is not None
    assert found.name == SEEDED_NAME


def test_get_customer_returns_none_for_unknown_account_id():
    assert store.get_customer("ACC-9999") is None


def test_search_kb_matches_a_multi_word_keyword_as_a_phrase():
    """KB-102 carries the keyword "not responding"; a caller saying that
    phrase must score it."""
    results = store.search_kb("my camera is not responding")
    assert any(a.article_id == "KB-102" for a in results)


def test_multi_word_keyword_does_not_match_when_words_are_separated():
    """"not" and "responding" appearing apart is not the phrase."""
    results = store.search_kb("responding to a question is not hard")
    assert all(a.article_id != "KB-102" for a in results)


def test_find_customer_by_account_number_survives_speech_to_text():
    """Callers SAY their account number, so STT delivers it without
    punctuation: "S H four four seven one two two zero eight" arrives as
    "SH44712208", never "SH-4471-2208".

    Matching must therefore compare alphanumerics only, exactly as phone
    matching already strips non-digits. Found by rehearsing a live call —
    the agent tried three times and failed every time.
    """
    seeded = store.get_customer("ACC-1001").account_number  # "SH-4471-2208"
    spoken = re.sub(r"[^A-Za-z0-9]", "", seeded)            # "SH44712208"

    for variant in (seeded, spoken, spoken.lower(), seeded.replace("-", " ")):
        found = store.find_customer(account_number=variant)
        assert found is not None, variant
        assert found.name == SEEDED_NAME


# --- Account numbers are SPOKEN, so they arrive slightly wrong ---------------
#
# On a live call on 2026-08-26 the caller recited SH-4471-2208 three times and
# was never found. What actually reached the tool:
#
#     lookup_account({"account_number": "sh4471"})        <- STT split the turn
#     lookup_account({"account_number": "H447122208"})    <- an extra digit
#     lookup_account({"account_number": "SH447122208"})   <- the same extra digit
#
# Matching was exact on lowercase alphanumerics, so a single duplicated digit
# missed completely. See LESSONS-LEARNED #24.


def _acct(n: int = 0) -> str:
    """The seeded account number, never a literal (D18)."""
    return store._customers[n].account_number


def test_an_exact_account_number_still_matches():
    assert store.find_customer(account_number=_acct()) is not None


def test_one_duplicated_digit_still_finds_the_account():
    """The exact failure from the call: 44712208 dictated as 447122208."""
    spoken = _acct().replace("-", "")
    fumbled = spoken.replace("2208", "22208")
    assert fumbled != spoken
    assert store.find_customer(account_number=fumbled) is not None


def test_one_dropped_digit_still_finds_the_account():
    spoken = _acct().replace("-", "")
    assert store.find_customer(account_number=spoken[:-1] + "") is not None


def test_one_wrong_digit_still_finds_the_account():
    spoken = list(_acct().replace("-", ""))
    spoken[-1] = "7" if spoken[-1] != "7" else "3"
    assert store.find_customer(account_number="".join(spoken)) is not None


def test_two_errors_are_not_forgiven():
    """Tolerance is one dictation slip, not a search.

    Widening this far enough to accept two errors starts matching numbers the
    caller never said, which is how you hand one customer another's account.
    """
    spoken = _acct().replace("-", "")
    assert store.find_customer(account_number=spoken[:-2] + "77") is None


def test_an_ambiguous_near_match_refuses_rather_than_guessing():
    """If two accounts are each one slip away, pick neither.

    Silently choosing the first would be the worst possible failure here: a
    confident lookup of the wrong person's account.
    """
    a = store._customers[0]
    twin = a.model_copy(update={"account_id": "ACC-TWIN", "account_number": a.account_number[:-1] + "9"})
    original = store._customers
    try:
        store._customers = [a, twin]
        # One slip from BOTH: change the same final digit to a third value.
        needle = a.account_number.replace("-", "")[:-1] + "4"
        assert store.find_customer(account_number=needle) is None
    finally:
        store._customers = original


# --- Substitution detection (OQ-28) -----------------------------------------
#
# `find_device` falls back room -> name -> type. The fallbacks can return a
# device the caller never described, and until 2026-08-27 the result was
# indistinguishable from an exact hit. See docs/learning/ESCALATION-AUDIT.md §5
# for what that produced on a live probe.
#
# Values are derived from data/*.json rather than hardcoded, so changing the
# seeded demo account does not turn documented setup into a test failure.


def _rooms(account_id="ACC-1001") -> set[str]:
    return {d.room for d in store.list_devices(account_id) if d.room}


def test_a_room_the_account_does_not_have_is_reported_not_swallowed():
    """"kitchen camera" on an account with no kitchen used to return the front
    door camera with nothing to say a substitution had happened."""
    assert "kitchen" not in _rooms(), "this test needs a room the account lacks"

    match = store.match_device("ACC-1001", "kitchen camera")

    assert match is not None, "the type fallback should still find a camera"
    assert match.device.type == "camera"
    assert match.matched_on == "type"
    assert "kitchen" in match.unknown_terms
    assert match.is_substitution


def test_asking_for_one_type_and_getting_another_is_reported():
    """"garage camera" matches the garage ROOM and returns a motion sensor.
    The caller asked about a camera and would have been told about a sensor."""
    garage = [d for d in store.list_devices("ACC-1001") if d.room == "garage"]
    assert garage and garage[0].type != "camera", "test needs a non-camera in the garage"

    match = store.match_device("ACC-1001", "garage camera")

    assert match is not None
    assert match.device.type != "camera"
    assert match.requested_type == "camera"
    assert match.is_substitution


def test_an_exact_room_match_is_not_flagged_as_a_substitution():
    """The guard has to be able to say no. A detector that flags everything
    would make every device answer a refusal, which is a worse failure than
    the one it fixes."""
    device = next(d for d in store.list_devices("ACC-1001") if d.room)
    match = store.match_device("ACC-1001", device.room.replace("_", " "))

    assert match is not None
    assert match.matched_on == "room"
    assert not match.is_substitution
    assert match.unknown_terms == []


def test_a_bare_device_type_is_not_a_substitution():
    """"the thermostat" names no room and no qualifier. There is nothing to
    contradict, so it must answer normally."""
    match = store.match_device("ACC-1001", "thermostat")

    assert match is not None
    assert match.device.type == "thermostat"
    assert not match.is_substitution


def test_the_full_device_name_is_not_a_substitution():
    for device in store.list_devices("ACC-1001"):
        match = store.match_device("ACC-1001", device.name)
        assert match is not None, device.name
        assert match.device.device_id == device.device_id
        assert not match.is_substitution, f"{device.name} flagged itself: {match}"


def test_filler_words_are_not_reported_as_unknown_devices():
    """A caller says "is my thermostat on". Reporting "there is no 'my' on this
    account" would be worse than the bug."""
    match = store.match_device("ACC-1001", "my thermostat")

    assert match is not None
    assert not match.is_substitution, f"filler leaked into the caveat: {match.unknown_terms}"


def test_find_device_still_returns_a_bare_device_for_its_existing_callers():
    """`find_device` is kept as a thin wrapper. Changing its return type would
    have been a silent break for every caller that only wanted the device."""
    device = store.find_device("ACC-1001", "living room")
    assert device is not None
    assert device.type == "thermostat"
    assert not hasattr(device, "matched_on")
