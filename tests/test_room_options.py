"""Guard the room-options construction against the installed SDK.

Why this file exists
--------------------
On 2026-08-25 a live call to the demo phone number was never answered. The job
crashed on arrival with::

    TypeError: RoomOptions.__init__() got an unexpected keyword argument
    'noise_cancellation'

`noise_cancellation` belongs on `AudioInputOptions`, not on `RoomOptions`.
The whole suite — 145 tests — passed throughout, because the only call site
was inside `session.start(...)`, which is reachable only from a live job.
A unit test cannot enter a job, so nothing ever constructed those options.

The fix that makes the bug *testable* is extracting the construction into
`build_room_options()`. These tests call it directly, so a keyword the
installed SDK does not accept fails here in 20 milliseconds instead of on a
phone call.

See `docs/LESSONS-LEARNED.md` #19 and `docs/DECISIONS.md` D14.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from livekit.agents import room_io

from agent.main import build_room_options


@pytest.mark.parametrize("is_phone", [True, False])
def test_build_room_options_constructs_against_the_installed_sdk(is_phone: bool) -> None:
    """The construction must not raise for either transport.

    This is the test that would have caught the crash. It asserts nothing
    clever — it just builds the object, which is exactly what the live job
    does and what no other test did.
    """
    options = build_room_options(is_phone=is_phone)
    assert isinstance(options, room_io.RoomOptions)


def test_noise_cancellation_is_attached_to_the_audio_input() -> None:
    """It must land on AudioInputOptions, which is where the SDK reads it.

    Constructing without error is not enough — `RoomOptions` would happily
    accept a filter parked somewhere the pipeline never looks, and the agent
    would run with no voice isolation at all while every test stayed green.
    That failure is silent on a green suite and audible in a room with three
    other people in it, which is precisely the demo condition (D14).
    """
    options = build_room_options(is_phone=True)
    assert isinstance(options.audio_input, room_io.AudioInputOptions)
    assert options.audio_input.noise_cancellation is not None


def test_the_phone_and_browser_paths_load_different_models() -> None:
    """D14: BVCTelephony for 8 kHz phone audio, BVC for wideband browser.

    Note what this test cannot do. `BVCTelephony()` and `BVC()` return the
    *same Python type* — `NoiseCancellationOptions` — and even share a
    `module_id`. They differ only in the `modelPath` they point at:

        BVCTelephony -> resources/inb.bvc.hs.c6.w.s.<hash>.kef
        BVC          -> resources/hs.c6.f.m.<hash>.kef

    So a type check passes whichever model you pick, and swapping them
    would be invisible to every obvious assertion. The model file is the
    only observable difference, which makes it the only honest thing to
    assert on. Compare basenames instead of full paths — the full path
    contains the virtualenv location and is not portable.
    """
    phone = build_room_options(is_phone=True).audio_input.noise_cancellation
    browser = build_room_options(is_phone=False).audio_input.noise_cancellation

    phone_model = Path(phone.options["modelPath"]).name
    browser_model = Path(browser.options["modelPath"]).name

    assert phone_model != browser_model
    assert phone_model.startswith("inb."), (
        f"the phone path must load the inbound/telephony model, got {phone_model}"
    )


def test_delete_room_on_close_survives_on_room_options() -> None:
    """D15. It lives on RoomOptions, not on the audio input.

    Both dataclasses expose a field of this name, so moving the noise
    filter to the inner object is an easy place to strand this one.
    """
    assert build_room_options(is_phone=True).delete_room_on_close is True


def test_room_options_still_rejects_the_keyword_that_broke_the_call() -> None:
    """Pin the actual API shape, so this reads as a fact and not folklore.

    If a future SDK adds `noise_cancellation` back to `RoomOptions`, this
    fails and someone re-reads the docs — which is the correct outcome
    either way.
    """
    names = {f.name for f in dataclasses.fields(room_io.RoomOptions)}
    assert "noise_cancellation" not in names
    assert "audio_input" in names

    inner = {f.name for f in dataclasses.fields(room_io.AudioInputOptions)}
    assert "noise_cancellation" in inner
