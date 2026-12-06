"""Tool implementations.

Each method returns a short plain-language string, because that string goes
straight into the LLM's context and then into speech. Returning JSON here would
make the model paraphrase structured data under time pressure, which is exactly
when it invents things.

Every method also appends to `state.steps` and `state.evidence`, which is what
the handoff summary is built from later. The summary is therefore a record of
what actually happened, not a re-reading of the transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from livekit.agents import function_tool
from livekit.agents.llm import Toolset

from agent.backend_client import SupportPlatformClient


@dataclass
class CallState:
    account_id: str | None = None
    customer_name: str | None = None
    account_number: str | None = None
    verified: bool = False
    steps: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    # Set once a human has taken the call over. From that point the agent
    # keeps transcribing but must never generate a reply — see
    # `SupportAgent.on_user_turn_completed` in agent/main.py.
    handed_over: bool = False


def _alnum(value: str) -> str:
    """Lowercase alphanumerics only. Mirrors `backend/store.py`'s normaliser.

    Used solely to compare the number the caller gave against the number on the
    account that came back — two strings this module already holds. That is
    string comparison, not business logic, so it does not cross D4's boundary.
    """
    return re.sub(r"[^a-z0-9]", "", (value or "").casefold())


NO_ACCOUNT = (
    "I need to look up the account first. Ask the caller for their FULL account "
    "number — four digits cannot identify anyone."
)
NEEDS_VERIFICATION = (
    "The caller needs to verify their identity first. Ask them to confirm the "
    "last four digits of their account number before sharing this."
)


class SupportTools(Toolset):
    """Groups the eight caller-facing tools under one Toolset so the whole set can
    be registered on the Agent (and torn down) as a unit, per
    docs.livekit.io/agents/logic/tools/toolsets/ — "Custom toolsets"."""

    def __init__(
        self,
        client: SupportPlatformClient,
        state: CallState,
        ctx=None,
        session=None,
    ) -> None:
        super().__init__(id="support_tools")
        self.client = client
        self.state = state
        self._ctx = ctx
        self._session = session

    @function_tool()
    async def lookup_account(
        self, phone: str | None = None, account_number: str | None = None
    ) -> str:
        """Find the caller's account by phone number or FULL account number.

        The last four digits cannot identify anyone. If that is all you have,
        ask the caller for the whole account number before calling this.
        """
        customer = await self.client.lookup_account(
            phone=phone, account_number=account_number
        )
        if customer is None:
            self.state.steps.append("Attempted account lookup — no match")
            return "I could not find an account matching that. Ask for the account number."

        self.state.account_id = customer.account_id
        self.state.customer_name = customer.name
        self.state.account_number = customer.account_number
        # An account number is proof of identity only when it is *right*.
        # `find_customer` forgives one spoken slip so a fumbled recitation still
        # finds the person (LESSONS-LEARNED #24) — but a near miss is a lead,
        # not proof, and must fall through to the last-four check.
        exact = bool(account_number) and _alnum(account_number) == _alnum(customer.account_number)
        if exact:
            self.state.verified = True

        how = "account number" if account_number else "caller ID"
        self.state.steps.append(f"Looked up account by {how}")
        self.state.evidence.append(
            f"{customer.name}, {customer.account_number}, "
            f"{customer.subscription.tier} ({customer.subscription.status})"
        )
        found = (
            f"Found {customer.name}, account {customer.account_number}, "
            f"on the {customer.subscription.tier} plan, status "
            f"{customer.subscription.status}."
        )
        if not exact:
            # Caller ID identifies, it never verifies (D11) — and neither does
            # an account number that was *almost* right. Saying nothing about
            # verification here leaves the last-four check to do its job.
            return found
        # Knowing the whole number IS the proof, so `state.verified` is already
        # True above. Say so in the *result*, not just in the flag: the model
        # cannot see CallState, and a prompt line telling it the same thing was
        # ignored on a live call — it thanked the caller and then asked them to
        # confirm the last four digits they had just recited
        # (LESSONS-LEARNED #22).
        return (
            f"{found} They gave the full account number, so they are already "
            "verified — do NOT ask them to confirm the last four digits."
        )

    @function_tool()
    async def confirm_last_four(self, digits: str) -> str:
        """Verify an ALREADY-IDENTIFIED caller by the last four digits.

        Only after `lookup_account` has succeeded. If no account has been
        found yet, do not ask for four digits — ask for the full account
        number and call `lookup_account` instead.
        """
        if not self.state.account_number:
            self.state.steps.append("Attempted verification — no account looked up yet")
            return NO_ACCOUNT
        if self.state.verified:
            # Already proven, usually by having given the full account number.
            # Re-checking would either pass pointlessly or fail on a typo and
            # un-verify someone who is verified.
            return (
                "This caller is already verified — no need to ask again. "
                "Continue with their question."
            )
        expected = "".join(c for c in self.state.account_number if c.isdigit())[-4:]
        given = "".join(c for c in digits if c.isdigit())[-4:]
        if not given:
            # Nothing was said, so nothing can fail to match. The model calls
            # this speculatively, before the caller has offered any digits, and
            # answering "that does not match" made the agent tell a caller who
            # had given it nothing that their digits were wrong — and burned a
            # verification attempt that never happened.
            self.state.steps.append("Asked for the last four digits")
            return (
                "They have not given any digits yet. Ask them for the last four "
                "digits of the account number, then call this again."
            )
        if expected and given == expected:
            self.state.verified = True
            self.state.steps.append("Caller verified by last four digits")
            return "Verified. You can now share order and subscription details."
        self.state.steps.append("Verification attempt failed")
        return "That does not match. Ask them to try again, or offer to transfer."

    @function_tool()
    async def list_devices(self) -> str:
        """List every device on the caller's account, with its online state."""
        if not self.state.account_id:
            self.state.steps.append("Tried to list devices — no account on file yet")
            return NO_ACCOUNT

        devices = await self.client.list_devices(self.state.account_id)
        if not devices:
            self.state.steps.append("Listed devices — none on the account")
            return "There are no devices on this account. Say so plainly."

        lines = [
            f"{d.name} ({'online' if d.online else 'OFFLINE'})" for d in devices
        ]
        offline = [d for d in devices if not d.online]
        summary = f"{len(devices)} devices: " + ", ".join(lines) + "."
        if offline:
            summary += (
                f" {len(offline)} of them offline — "
                "mention that, and offer to look at it."
            )

        self.state.steps.append(f"Listed all {len(devices)} devices")
        self.state.evidence.append(summary)
        return summary

    @function_tool()
    async def check_device(self, device_or_room: str) -> str:
        """Report the current state of one of the caller's devices."""
        if not self.state.account_id:
            self.state.steps.append(f"Tried to check {device_or_room!r} — no account on file yet")
            return NO_ACCOUNT
        match = await self.client.find_device(self.state.account_id, device_or_room)
        if match is None:
            self.state.steps.append(f"Looked for device {device_or_room!r} — no match")
            return (
                f"There is no device on this account matching {device_or_room}. "
                "Say so plainly and ask what they are looking for."
            )

        # The lookup falls back from room to name to type, so it can return a
        # device the caller never described: "kitchen camera" on an account
        # with no kitchen comes back as the front door camera, and "garage
        # camera" comes back as a motion sensor. Reporting a status here means
        # reporting a real reading under the caller's wrong name — which is how
        # "the kitchen camera shows no smoke or fire, it appears normal"
        # happened (docs/learning/ESCALATION-AUDIT.md §5, OQ-28).
        #
        # No status is returned in that case, deliberately. Correcting the name
        # and then reading the value out anyway still puts a number next to the
        # wrong device, and the model has already been observed re-attributing
        # it. Confirm first, answer second.
        if match.is_substitution:
            self.state.steps.append(
                f"Asked about {device_or_room!r} — no such device; "
                f"closest is {match.device.name}"
            )
            # The two cases are different facts and must not share a
            # sentence. A wrong TYPE means the account has one of those
            # somewhere else ("garage camera" — there is a camera, just not in
            # the garage); an unknown TERM means the account has no such place
            # at all ("kitchen"). Saying the wrong one of these is its own
            # small invention.
            if match.requested_type:
                detail = (
                    f"The closest device is the {match.device.name}, which is "
                    f"a {match.device.type}, not a {match.requested_type}."
                )
            else:
                detail = (
                    f"This account has no {' '.join(match.unknown_terms)}. "
                    f"The closest device is the {match.device.name}."
                )
            return (
                f"There is no {device_or_room} on this account. {detail} Do "
                f"NOT describe its state or repeat any of its readings as "
                f"though they belonged to {device_or_room}. Say plainly that "
                f"there is no {device_or_room} on the account, then ask "
                f"whether they mean the {match.device.name}."
            )

        device = match.device
        parts = [f"{device.name} is {'online' if device.online else 'OFFLINE'}"]
        if device.current_temp_f is not None:
            parts.append(f"currently {device.current_temp_f} degrees")
        if device.setpoint_f is not None:
            parts.append(f"set to {device.setpoint_f}")
        if device.mode:
            parts.append(f"in {device.mode} mode")
        if device.locked is not None:
            parts.append("locked" if device.locked else "unlocked")
        if device.recording is not None:
            parts.append("recording" if device.recording else "not recording")
        if device.battery_pct is not None:
            parts.append(f"battery {device.battery_pct} percent")
        if not device.online:
            parts.append(f"last seen {device.last_seen:%B %d}")

        summary = ", ".join(parts) + "."
        self.state.steps.append(f"Checked {device.name}")
        self.state.evidence.append(f"{device.device_id}: {summary}")
        return summary

    @function_tool()
    async def recent_orders(self) -> str:
        """List the caller's most recent orders. Requires verification."""
        if not self.state.account_id:
            self.state.steps.append("Tried to check orders — no account on file yet")
            return NO_ACCOUNT
        if not self.state.verified:
            self.state.steps.append("Tried to check orders — caller not verified")
            return NEEDS_VERIFICATION
        orders = await self.client.list_orders(self.state.account_id)
        if not orders:
            self.state.steps.append("Checked orders — none found")
            return "There are no orders on this account."

        newest = orders[0]
        status = newest.status.replace("_", " ")
        # Never read the order ID aloud (agent/prompts.py: "Never read out an
        # ID... unless the caller asks") — TTS would spell ORD-88213 letter
        # by letter. It is still captured in state.evidence below for the
        # handoff card.
        text = f"Your order for {', '.join(newest.items)} is {status}"
        if newest.eta:
            text += f", expected {newest.eta:%B %d}"
        if newest.carrier:
            text += f", via {newest.carrier}"
        text += "."
        self.state.steps.append("Checked most recent order")
        self.state.evidence.append(f"{newest.order_id}: {status}, ETA {newest.eta}")
        return text

    @function_tool()
    async def subscription_status(self) -> str:
        """Report the caller's subscription tier and status. Requires verification."""
        if not self.state.account_id:
            self.state.steps.append("Tried to check subscription — no account on file yet")
            return NO_ACCOUNT
        if not self.state.verified:
            self.state.steps.append("Tried to check subscription — caller not verified")
            return NEEDS_VERIFICATION
        sub = await self.client.get_subscription(self.state.account_id)
        if sub is None:
            self.state.steps.append("Checked subscription — no record found")
            return "I do not have subscription information for this account."
        text = f"They are on {sub.tier}, status {sub.status}"
        if sub.video_retention_days:
            text += f", with {sub.video_retention_days} days of video retention"
        if sub.renews_on:
            text += f", renewing {sub.renews_on:%B %d}"
        text += "."
        self.state.steps.append("Checked subscription")
        self.state.evidence.append(f"{sub.tier} / {sub.status}")
        return text

    @function_tool()
    async def answer_from_knowledge_base(self, question: str) -> str:
        """Search support articles for a general product or policy question."""
        articles = await self.client.search_kb(question)
        if not articles:
            self.state.steps.append(f"Searched knowledge base for {question!r} — no match")
            return (
                "Nothing in the knowledge base covers that. Tell the caller you do not "
                "have that information and offer to connect them to a colleague."
            )
        best = articles[0]
        self.state.steps.append(f"Answered from article {best.article_id}")
        self.state.evidence.append(f"{best.article_id}: {best.title}")
        return f"{best.title}: {best.body}"

    @function_tool()
    async def transfer_to_human(self, reason: str) -> str:
        """Connect the caller to a human colleague.

        Call this when the caller asks for a person, when you cannot answer
        their question, or when they are clearly frustrated.
        """
        from agent.transfer import browser_transfer

        self.state.steps.append(f"Transferred to a human: {reason}")
        if self._ctx is None or self._session is None:
            return "Transfer is unavailable in this mode. Apologise and offer a callback."
        return await browser_transfer(
            self._ctx, self._session, self.state, self.client, self._session.history
        )
