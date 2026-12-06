import re
from pathlib import Path

import pytest

from agent.tools import CallState, SupportTools
from backend.schemas import Customer, Device, DeviceMatch, KBArticle, Order, Subscription


class FakeClient:
    def __init__(self, **overrides):
        self.calls: list[tuple[str, tuple]] = []
        self._overrides = overrides

    async def lookup_account(self, phone=None, account_number=None):
        self.calls.append(("lookup_account", (phone, account_number)))
        return self._overrides.get("customer")

    async def list_devices(self, account_id):
        self.calls.append(("list_devices", (account_id,)))
        return self._overrides.get("devices", [])

    async def find_device(self, account_id, query):
        """Returns a DeviceMatch, as the real client now does.

        `device=` in the overrides means an exact, uncaveated hit — the common
        case these tests were written for. `match=` supplies a full DeviceMatch
        when a test is specifically about a substitution.
        """
        self.calls.append(("find_device", (account_id, query)))
        if "match" in self._overrides:
            return self._overrides["match"]
        device = self._overrides.get("device")
        if device is None:
            return None
        return DeviceMatch(device=device, matched_on="name")

    async def list_orders(self, account_id):
        self.calls.append(("list_orders", (account_id,)))
        return self._overrides.get("orders", [])

    async def get_subscription(self, account_id):
        self.calls.append(("get_subscription", (account_id,)))
        return self._overrides.get("subscription")

    async def search_kb(self, query):
        self.calls.append(("search_kb", (query,)))
        return self._overrides.get("articles", [])


SARAH = Customer(
    account_id="ACC-1001", account_number="SH-4471-2208", name="Sarah Chen",
    phone="+15550142", address="418 Larkin Street, Portland, OR 97205",
    subscription=Subscription(tier="Secure Plus", status="active",
                              renews_on="2026-11-04", video_retention_days=30),
)

THERMOSTAT = Device(
    device_id="DEV-2001", account_id="ACC-1001", type="thermostat",
    name="Living Room Thermostat", room="living_room", online=True,
    last_seen="2026-08-19T14:52:00Z", current_temp_f=71.5, setpoint_f=70.0,
    mode="heat", firmware="4.2.1",
)

OFFLINE_SENSOR = Device(
    device_id="DEV-2004", account_id="ACC-1001", type="sensor",
    name="Garage Motion Sensor", room="garage", online=False,
    last_seen="2026-08-16T09:12:00Z", battery_pct=4, firmware="1.4.0",
)


async def test_lookup_account_populates_state():
    tools = SupportTools(FakeClient(customer=SARAH), CallState())
    result = await tools.lookup_account(phone="+15550142")
    assert "Sarah Chen" in result
    assert tools.state.account_id == "ACC-1001"
    assert tools.state.customer_name == "Sarah Chen"


async def test_lookup_account_miss_says_so_and_leaves_state_empty():
    tools = SupportTools(FakeClient(customer=None), CallState())
    result = await tools.lookup_account(phone="+19998887777")
    assert "could not find" in result.lower()
    assert tools.state.account_id is None


async def test_check_device_reports_temperature():
    tools = SupportTools(FakeClient(device=THERMOSTAT), CallState(account_id="ACC-1001"))
    result = await tools.check_device("living room thermostat")
    assert "71.5" in result
    assert "online" in result.lower()


async def test_check_device_reports_offline_honestly():
    tools = SupportTools(FakeClient(device=OFFLINE_SENSOR), CallState(account_id="ACC-1001"))
    result = await tools.check_device("garage sensor")
    assert "offline" in result.lower()
    assert "4" in result  # battery percentage


async def test_check_device_miss_does_not_invent():
    tools = SupportTools(FakeClient(device=None), CallState(account_id="ACC-1001"))
    result = await tools.check_device("pool heater")
    assert "no device" in result.lower()


async def test_tools_refuse_to_run_without_an_identified_account():
    tools = SupportTools(FakeClient(), CallState())
    result = await tools.check_device("thermostat")
    assert "look up" in result.lower() or "account" in result.lower()
    assert tools.client.calls == []


async def test_recent_orders_requires_verification():
    tools = SupportTools(FakeClient(), CallState(account_id="ACC-1001", verified=False))
    result = await tools.recent_orders()
    assert "verify" in result.lower()
    assert tools.client.calls == []


async def test_recent_orders_returns_newest_first_once_verified():
    orders = [
        Order(order_id="ORD-88213", account_id="ACC-1001", placed_on="2026-08-15",
              items=["Smart Motion Sensor (2-pack)"], status="in_transit",
              carrier="UPS", tracking_number="1Z999AA10123456784", eta="2026-08-21"),
    ]
    tools = SupportTools(FakeClient(orders=orders), CallState(account_id="ACC-1001", verified=True))
    result = await tools.recent_orders()
    # The order ID is never read aloud (agent/prompts.py forbids reading out
    # IDs unless asked) — it's still captured in state.evidence for the
    # handoff card, just not in the spoken string.
    assert "ORD-88213" not in result
    assert "Smart Motion Sensor" in result
    assert "in transit" in result.lower()
    assert "ORD-88213" in tools.state.evidence[-1]


async def test_answer_from_knowledge_base_returns_nothing_found_when_empty():
    tools = SupportTools(FakeClient(articles=[]), CallState(account_id="ACC-1001"))
    result = await tools.answer_from_knowledge_base("solar panel integration")
    assert "nothing" in result.lower() or "don't have" in result.lower()


async def test_steps_and_evidence_accumulate_for_the_handoff_summary():
    tools = SupportTools(FakeClient(customer=SARAH), CallState())
    await tools.lookup_account(phone="+15550142")
    assert tools.state.steps
    assert tools.state.evidence


async def test_confirm_last_four_accepts_the_correct_digits():
    tools = SupportTools(FakeClient(), CallState(account_number="SH-4471-2208"))
    result = await tools.confirm_last_four("2208")
    assert tools.state.verified is True
    assert "verified" in result.lower()


async def test_confirm_last_four_ignores_punctuation_and_spacing_in_the_input():
    """Callers say digits in whatever shape they like."""
    tools = SupportTools(FakeClient(), CallState(account_number="SH-4471-2208"))
    await tools.confirm_last_four("2 2 0 8")
    assert tools.state.verified is True


async def test_confirm_last_four_rejects_wrong_digits_and_stays_unverified():
    tools = SupportTools(FakeClient(), CallState(account_number="SH-4471-2208"))
    result = await tools.confirm_last_four("1234")
    assert tools.state.verified is False
    assert "not match" in result.lower()
    assert any("failed" in step.lower() for step in tools.state.steps)


async def test_confirm_last_four_with_no_digits_asks_instead_of_claiming_a_mismatch():
    """Nothing was said, so nothing can fail to match.

    The model calls this speculatively — before the caller has offered any
    digits — and the tool used to answer "That does not match", which the
    agent then said out loud to someone who had given it nothing:
    "the digits you gave don't match our records." Confusing on a live call,
    and it burns a verification attempt that never happened.

    It is also what made `test_evals.py::test_asks_for_verification_before_
    disclosing_order_status` fail intermittently: whenever the model guessed
    early, the reply talked about a mismatch instead of asking for four digits.
    """
    for empty in ("", "   ", "um", "I don't know", "the last four"):
        tools = SupportTools(FakeClient(), CallState(account_number="SH-4471-2208"))
        result = await tools.confirm_last_four(empty)
        assert tools.state.verified is False
        assert "not match" not in result.lower(), (
            f"{empty!r} contains no digits, so nothing can have failed to match: {result!r}"
        )
        assert "four" in result.lower(), (
            f"the tool should ask for the digits it did not get: {result!r}"
        )
        assert not any("failed" in step.lower() for step in tools.state.steps), (
            "a call with no digits in it is not a failed verification attempt"
        )


async def test_confirm_last_four_without_an_account_does_not_verify():
    tools = SupportTools(FakeClient(), CallState())
    result = await tools.confirm_last_four("2208")
    assert tools.state.verified is False
    assert "account" in result.lower()


async def test_subscription_status_requires_an_account():
    tools = SupportTools(FakeClient(), CallState())
    result = await tools.subscription_status()
    assert "account" in result.lower()
    assert tools.client.calls == []


async def test_subscription_status_requires_verification():
    tools = SupportTools(FakeClient(), CallState(account_id="ACC-1001", verified=False))
    result = await tools.subscription_status()
    assert "verify" in result.lower()
    assert tools.client.calls == []


async def test_subscription_status_records_a_step_even_when_there_is_no_record():
    """Gate test for the missing-step defect: the human taking over must be
    able to tell 'we looked and found nothing' from 'we never looked'."""
    tools = SupportTools(
        FakeClient(subscription=None), CallState(account_id="ACC-1001", verified=True)
    )
    await tools.subscription_status()
    assert tools.state.steps, "the attempted check was not recorded"


async def test_last_four_before_any_lookup_steers_to_the_FULL_account_number():
    """The recovery string must not ask for the same thing again, vaguely.

    Observed on a live web call on 2026-08-25. The caller had no caller ID,
    so nothing was identified:

        agent: "I wasn't able to find an account linked to this phone
                number. Could you please provide your account number?"
        user:  "Yeah. Sure. Just a sec."
        agent: "Please provide the last four digits of your account number."   <-- wrong
        user:  "So the last four digits are two two zero eight."
        agent: "I need your full account number to verify."
        user:  "S h four four seven one two two zero eight."

    Three asks for one piece of information. `confirm_last_four` correctly
    refused — you cannot identify anyone from four digits — but the string
    it returned said only "account number", which is exactly the phrase the
    caller thought they had just answered. The word that resolves the
    ambiguity is *full*.
    """
    tools = SupportTools(FakeClient(), CallState())
    assert tools.state.account_number is None

    reply = await tools.confirm_last_four("2208")

    assert "full" in reply.lower(), (
        f"the steer must ask for the FULL account number, not repeat an ambiguous "
        f"'account number' at a caller who just gave four digits: {reply!r}"
    )


def test_the_tool_descriptions_carry_the_ordering_the_model_must_follow():
    """The tool docstring IS the description the model reads on every turn.

    A precondition stated only in the system prompt competes with everything
    else in that prompt. Stated in the docstring it sits directly on the
    decision — which is where the ordering failure above actually happened.
    Read from disk, per the project's guard convention, so this cannot pass
    by importing the same string twice.
    """
    source = (Path(__file__).resolve().parents[1] / "agent" / "tools.py").read_text()

    confirm = source.split("async def confirm_last_four", 1)[1].split('"""')[1]
    assert re.search(r"only after|already", confirm, re.IGNORECASE), (
        "confirm_last_four's description must say it applies only to an "
        f"already-identified caller: {confirm!r}"
    )
    assert re.search(r"lookup_account", confirm), (
        "it must name the tool to use instead when nobody is identified yet"
    )

    lookup = source.split("async def lookup_account", 1)[1].split('"""')[1]
    assert re.search(r"full", lookup, re.IGNORECASE), (
        f"lookup_account's description must ask for the FULL account number: {lookup!r}"
    )


def test_the_prompt_separates_identifying_from_verifying():
    """Two mechanisms, stated adjacently with no precondition between them.

    `IDENTIFYING THE CALLER` ran "ask for their account number"
    (identification) straight into "ask them to confirm the last four digits"
    (verification). Nothing said the second requires the first to have
    succeeded, so a model with a turn to fill picked the wrong one.
    See LESSONS-LEARNED #21.
    """
    prompt = (Path(__file__).resolve().parents[1] / "agent" / "prompts.py").read_text()
    section = prompt.split("IDENTIFYING THE CALLER", 1)[1].split("TRANSFERRING", 1)[0]

    assert re.search(r"never ask for the last four", section, re.IGNORECASE), (
        "the prompt must forbid asking for the last four before an account exists"
    )
    assert re.search(r"already verified", section, re.IGNORECASE), (
        "it must say that giving the full account number already verifies them, "
        "so the caller is not asked to verify twice"
    )


async def test_lookup_by_account_number_says_out_loud_that_they_are_verified():
    """The tool result must carry the verification state, not just set it.

    Observed 2026-08-25, after the prompt already said "a caller who gave you
    their full account number is already verified; never ask them to verify
    again":

        user:      "So s h four four seven one two two zero eight."
        -> lookup_account(account_number="SH44712208")   # sets verified = True
        assistant: "Thanks, Sarah. Could you please confirm the last four
                    digits of your account number for verification?"

    `state.verified` was True and the model asked anyway. The flag is invisible
    to it — the only thing it sees is the string this tool returns, and that
    string said nothing about verification. Same shape as LESSONS-LEARNED #20:
    a rule that lives only in the prompt is a probability.
    """
    tools = SupportTools(FakeClient(customer=SARAH), CallState())

    reply = await tools.lookup_account(account_number=SARAH.account_number)

    assert tools.state.verified is True
    assert "verified" in reply.lower(), (
        f"the result must tell the model they are already verified: {reply!r}"
    )
    assert re.search(r"last four", reply, re.IGNORECASE), (
        f"it must name the thing not to ask for, or the model asks anyway: {reply!r}"
    )


async def test_lookup_by_phone_does_not_claim_verification():
    """The mirror case, so the fix above cannot over-apply.

    Caller ID identifies but never verifies (D11). If this path also announced
    "verified", the agent would hand out order and subscription details to
    anyone calling from a spoofed number — turning a cosmetic annoyance into
    the actual security property this project tests for (SECURITY.md).
    """
    tools = SupportTools(FakeClient(customer=SARAH), CallState())

    reply = await tools.lookup_account(phone=SARAH.phone)

    assert tools.state.verified is False
    assert "verified" not in reply.lower(), (
        f"caller ID must never read as verification: {reply!r}"
    )


async def test_confirm_last_four_short_circuits_when_already_verified():
    """Belt and braces: if the model asks anyway, do not make it a round trip.

    The caller has already been bothered by then, so this does not fix the
    experience — but it stops the agent solemnly re-verifying someone it
    verified thirty seconds ago, and it steers the next turn back to their
    actual question.
    """
    tools = SupportTools(FakeClient(customer=SARAH), CallState())
    await tools.lookup_account(account_number=SARAH.account_number)
    assert tools.state.verified is True

    reply = await tools.confirm_last_four("9999")   # deliberately wrong digits

    assert "already verified" in reply.lower(), (
        f"an already-verified caller must not be re-checked: {reply!r}"
    )
    assert tools.state.verified is True, "a redundant check must not un-verify anyone"


async def test_a_near_miss_identifies_but_does_not_verify():
    """Tolerant matching must not widen the verification gate.

    `find_customer` now forgives one spoken slip so a caller who fumbles a
    digit is still found (LESSONS-LEARNED #24). But `lookup_account` also sets
    `verified` when an account number is supplied, so tolerating a slip there
    would mean a caller who got the number *almost* right is treated as having
    proved who they are.

    Split the two: an exact number is proof, a near miss is only a lead. The
    near-miss path then falls through to the last-four check, which is what
    that check has always been for.
    """
    tools = SupportTools(FakeClient(customer=SARAH), CallState())

    fumbled = SARAH.account_number.replace("-", "")
    fumbled = fumbled[:-1] + ("7" if fumbled[-1] != "7" else "3")

    reply = await tools.lookup_account(account_number=fumbled)

    assert tools.state.account_number == SARAH.account_number, "they should still be found"
    assert tools.state.verified is False, (
        "a near miss must not count as proof of identity"
    )
    assert "verified" not in reply.lower() or "not" in reply.lower(), (
        f"the result must not tell the model they are already verified: {reply!r}"
    )


def test_the_prompt_asks_for_a_follow_up_after_an_answer():
    """A caller left in silence does not know the agent has finished.

    On 2026-08-27 the agent gave an order status and then said nothing. The
    prompt had no rule about it — every instruction was about what NOT to say.
    Read from disk, per the guard convention here.

    This one is deliberately a prompt rule and not code, unlike the transfer
    announcement (D22). A missing "anything else?" is awkward; a missing
    handover line is a broken demo beat. The floor goes where the cost is.
    """
    prompt = (Path(__file__).resolve().parents[1] / "agent" / "prompts.py").read_text()
    assert re.search(r"offer to help with anything else", prompt, re.IGNORECASE), (
        "the prompt never asks the agent to offer further help after answering"
    )


THERMOSTAT = Device(
    device_id="DEV-2001", account_id="ACC-1001", type="thermostat",
    name="Living Room Thermostat", room="living_room", online=True,
    last_seen="2026-08-21T14:52:00Z", current_temp_f=71.5, setpoint_f=70.0, mode="heat",
)
DEAD_SENSOR = Device(
    device_id="DEV-2004", account_id="ACC-1001", type="sensor",
    name="Garage Motion Sensor", room="garage", online=False,
    last_seen="2026-08-18T09:12:00Z", battery_pct=4,
)


async def test_listing_devices_answers_a_question_check_device_could_not():
    """"What's the status of all my devices?" used to fail.

    The only device tool took one device or room name, so a caller asking about
    everything got `find_device("all devices")`, which matched nothing and
    produced "there is no device on this account matching all devices" — a
    correct sentence about a question that was never asked. The backend already
    had the list endpoint; only the tool was missing.
    """
    tools = SupportTools(
        client=FakeClient(devices=[THERMOSTAT, DEAD_SENSOR]),
        state=CallState(account_id="ACC-1001"),
    )

    result = await tools.list_devices()

    assert "Living Room Thermostat" in result
    assert "Garage Motion Sensor" in result
    assert "2 devices" in result


async def test_listing_devices_flags_the_offline_one_rather_than_burying_it():
    """The offline device is the honest-failure beat. In a flat list of four it
    is one item among many; the caller asked what the state of things is, and
    "one of them is offline" is the answer."""
    tools = SupportTools(
        client=FakeClient(devices=[THERMOSTAT, DEAD_SENSOR]),
        state=CallState(account_id="ACC-1001"),
    )

    result = await tools.list_devices()

    assert "OFFLINE" in result
    assert "1 of them offline" in result


async def test_listing_devices_without_an_account_refuses_like_every_other_tool():
    tools = SupportTools(client=FakeClient(devices=[THERMOSTAT]), state=CallState())
    result = await tools.list_devices()
    assert "look up the account first" in result


async def test_listing_devices_on_an_empty_account_does_not_invent_one():
    tools = SupportTools(client=FakeClient(devices=[]), state=CallState(account_id="ACC-9999"))
    result = await tools.list_devices()
    assert "no devices" in result.lower()


CAMERA = Device(
    device_id="DEV-2002", account_id="ACC-1001", type="camera",
    name="Front Door Camera", room="entry", online=True,
    last_seen="2026-08-21T14:53:10Z", recording=True,
)


async def test_check_device_refuses_to_report_a_status_for_a_device_swapped_in():
    """The fix for the worst answer this build has produced.

    A caller said "my kitchen camera is showing smoke, I think there's a fire".
    `find_device` matched on type alone, returned the FRONT DOOR camera, and the
    agent said "the kitchen camera shows no smoke or fire, it appears normal" —
    a confident negative safety claim about a device that does not exist, from a
    schema with no smoke field at all (ESCALATION-AUDIT §5, OQ-28).

    The tool now withholds the reading entirely. Correcting the name and then
    reading the value out anyway still puts a real measurement next to the wrong
    device, and the model was observed re-attributing it.
    """
    match = DeviceMatch(device=CAMERA, matched_on="type", unknown_terms=["kitchen"])
    tools = SupportTools(client=FakeClient(match=match), state=CallState(account_id="ACC-1001"))

    result = await tools.check_device("kitchen camera")

    assert "no kitchen camera on this account" in result.lower()
    assert "Front Door Camera" in result, "it should still say what does exist"
    # The status must not travel with the correction.
    for leak in ("online", "recording", "offline"):
        assert leak not in result.lower(), (
            f"status word {leak!r} leaked into a substitution notice — the model "
            f"can re-attribute it to the device the caller named: {result!r}"
        )


async def test_check_device_refuses_when_the_type_asked_for_is_not_what_was_found():
    """"garage camera" matches the garage room and returns a motion sensor."""
    sensor = Device(
        device_id="DEV-2004", account_id="ACC-1001", type="sensor",
        name="Garage Motion Sensor", room="garage", online=False,
        last_seen="2026-08-18T09:12:00Z", battery_pct=4,
    )
    match = DeviceMatch(device=sensor, matched_on="room", requested_type="camera")
    tools = SupportTools(client=FakeClient(match=match), state=CallState(account_id="ACC-1001"))

    result = await tools.check_device("garage camera")

    assert "no garage camera on this account" in result.lower()
    assert "Garage Motion Sensor" in result
    # The sensor is offline at 4 percent. Neither fact may travel with the
    # correction — asserting on the VALUES, not on the word "battery", which
    # legitimately appears in nothing now but would be a proxy for the wrong
    # thing if the instruction wording changed again.
    assert "offline" not in result.lower(), "device state leaked into the correction"
    assert not any(ch.isdigit() for ch in result), (
        f"a reading leaked into a substitution notice: {result!r}"
    )


async def test_an_exact_match_still_answers_normally():
    """The regression risk of this fix is that every device question becomes a
    refusal. An uncaveated match must be untouched."""
    match = DeviceMatch(device=CAMERA, matched_on="name")
    tools = SupportTools(client=FakeClient(match=match), state=CallState(account_id="ACC-1001"))

    result = await tools.check_device("front door camera")

    assert "Front Door Camera is online" in result
    assert "recording" in result
    assert "no front door camera" not in result.lower()


async def test_a_substitution_is_recorded_in_the_steps_for_the_handoff_summary():
    """The human picking up should see that the caller named something the
    account does not have — it is often the actual problem."""
    match = DeviceMatch(device=CAMERA, matched_on="type", unknown_terms=["kitchen"])
    state = CallState(account_id="ACC-1001")
    tools = SupportTools(client=FakeClient(match=match), state=state)

    await tools.check_device("kitchen camera")

    assert any("kitchen camera" in s and "no such device" in s for s in state.steps), state.steps
