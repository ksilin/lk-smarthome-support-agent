# Live demo runbook

This runbook is for a live demo with LiveKit Cloud credentials. For the
offline parts (tests, backend, console), see the top-level `README.md`.

All commands run from the repository root.

## Credentials and settings

Copy `.env.example` to `.env` and fill in these values:

- `LIVEKIT_URL` (required): `wss://<your-project>.livekit.cloud`.
- `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` (required): cloud.livekit.io, then
  your project, then Settings, then Keys.
- `BACKEND_BASE_URL` (optional): the default is `http://127.0.0.1:8000`.
- `MODEL_PROFILE` (optional): the default is `inference`. Use `byo` only for
  the vendor-swap beat.
- `DEEPGRAM_API_KEY`, `CARTESIA_API_KEY`, `ANTHROPIC_API_KEY`: only for
  `MODEL_PROFILE=byo`.

The three `LIVEKIT_*` variables are sufficient for the full demo, including
the browser supervisor handoff. The `inference` profile uses LiveKit Inference
and authenticates with the same three credentials.

`SIP_OUTBOUND_TRUNK_ID` and `SUPERVISOR_PHONE_NUMBER` are not necessary. Keep
them empty. They are for a production code path that the demo does not use.

Why the code has two transfer functions that the demo does not call:
`agent/transfer.py` contains `warm_transfer` (SIP dial-out) and
`cold_transfer` (SIP REFER). The demo calls `browser_transfer`. LiveKit Phone
Numbers is inbound-only and cannot dial out. A customer with an outbound SIP
trunk uses `warm_transfer` or `cold_transfer` in production.

## Phone number of the demo caller

The agent greets a caller by name only when the caller ID matches a `phone`
value in `data/customers.json`. The match compares the last 7 digits after
`backend/store.py` removes all punctuation.

The seed data has fictional 555 numbers:

- ACC-1001 (Sarah Chen): `+15555550142`.
- ACC-1003 (Ellen Park): `+15555550187`.

For a phone call, put the E.164 number of your real phone into one of these
records on your local copy. Do not commit that change. Without it, the agent
asks for the account number. That is also a valid demo path.

The evals in `tests/test_evals.py` read the demo phone number from
`data/customers.json`. They stay correct after this edit.

The Caller ID field of the web client (`/web`) is empty by default. Type the
number by hand to get the "greet by name" beat in the browser.

## Start everything

Use two terminals:

```bash
./scripts/run-backend.sh      # terminal 1, also writes logs/backend.log
./scripts/run-agent.sh        # terminal 2, also writes logs/agent.log
```

Each script loads `.env`, creates `logs/`, and writes the output to the
terminal and to a file. `run-agent.sh` sets `--log-level debug`. At this
level, the log shows each tool call with its arguments.

`./scripts/status.sh` shows the processes, the backend health, the worker
registration and the active LiveKit rooms.

Then open one page and keep the tab visible:

```
http://127.0.0.1:8000/demo
```

`/demo` shows the caller controls and the support console side by side in one
tab. For a presentation over Google Meet on macOS, share the Chrome tab with
"Also share tab audio". A window share or a screen share does not carry audio.

The two halves are also available alone:

- `/web`: caller controls only (microphone selector, Caller ID field, call and
  hang-up buttons).
- `/console`: support console only (handoff cards, latency tiles, supervisor
  join).

Select the microphone in the caller UI and use a wired headset. Speakers and
an open microphone make an acoustic loop, and the agent interrupts itself.
Bluetooth adds 100 to 250 ms and can drop to 8 kHz mono.

A healthy start looks like this:

- uvicorn logs `Application startup complete.`
- The agent worker logs that it registered with LiveKit Cloud, with no
  traceback.
- `/demo` shows the caller controls on the left and the console on the right.
  The `p50 turn` and `p95 turn` tiles show `—` until the first turn of a call.

Never change `--host 127.0.0.1` to `0.0.0.0`. `POST /token` has no
authentication. It mints real LiveKit credentials for anyone who can reach it.

## The seeded accounts

The store moves all seed dates at load time, so the anchor date in
`data/seed-anchor.json` becomes today (see `backend/seed_dates.py`). This
section therefore gives the dates relative to today.

### ACC-1001, Sarah Chen (`SH-4471-2208`)

Reachable by phone or by account number. Secure Plus plan, active, 30-day
video retention.

- "Is my thermostat on?": `DEV-2001`, Living Room Thermostat, online, 71.5°F,
  setpoint 70°F, heat mode.
- "Is my front door locked?": `DEV-2003`, Front Door Lock, online, locked,
  battery 42%.
- "Is my front door camera recording?": `DEV-2002`, Front Door Camera, online,
  recording.
- "What is going on with my garage sensor?" (the honest-failure beat):
  `DEV-2004`, Garage Motion Sensor, offline, last seen 3 days ago, battery 4%.
  The agent must report it as offline and not invent a reading.
- "What is the status of my most recent order?" (after last-4 `2208`):
  `ORD-88213`, Smart Motion Sensor (2-pack), in transit via UPS, ETA in 2 days.
- "What is my subscription status?" (after verification): Secure Plus, active,
  renews in 77 days.

### ACC-1002, Marcus Webb (`SH-9032-5517`)

`"phone": null`, so this account is reachable only by account number. Basic
plan, status `past_due`.

- "What is the temperature at home?": `DEV-2010`, Hallway Thermostat, online,
  76°F, setpoint 74°F, cool mode.
- "What is the status of my order?" (after last-4 `5517`): `ORD-88990`, Door
  Lock Battery Kit, processing, no carrier yet, ETA in 5 days.
- "What is my subscription status?": Basic, `past_due`, 7-day video
  retention, renews in 24 days.

### ACC-1003, Ellen Park (`SH-6180-3390`)

A second callable identity with the same shape as ACC-1001. Every beat runs
the same way from either phone.

- "What is the temperature in the bedroom?": `DEV-2020`, Bedroom Thermostat,
  online, 68°F, setpoint 69°F, heat mode.
- "Is my front door locked?": `DEV-2022`, Front Door Lock, online, locked,
  battery 18%. This is below the 20% limit in `KB-103`, so "how do I replace
  the batteries?" is a real follow-up.
- "Is the back door camera recording?": `DEV-2021`, Back Door Camera, online,
  recording.
- "What is going on with my basement sensor?" (the honest-failure beat):
  `DEV-2023`, Basement Water Sensor, offline, last seen 2 days ago, battery 6%.
- "What is the status of my most recent order?" (after last-4 `3390`):
  `ORD-89104`, Indoor Camera (2-pack) and Door Lock Battery Kit, in transit via
  UPS, ETA in 3 days.
- "What is my subscription status?" (after verification): Secure Plus, active,
  renews in 103 days.

### Knowledge base

`data/kb.json` has four articles: video retention (`KB-101`), devices that
show offline (`KB-102`), replacing lock batteries (`KB-103`), and returns and
warranty (`KB-104`). Other questions get no result, for example "Do you
support Z-Wave integration with a third-party hub?". The agent must then say
that it does not have the information and offer a transfer.

## The demo beats

1. Greet by name. Call from the phone whose number is in
   `data/customers.json`. The first line of the agent must use "Sarah". If it
   does not, see "Troubleshooting" before you continue.
2. Answer two or three questions from the ACC-1001 list. Include the garage
   sensor and one question that the knowledge base cannot answer.
3. Transfer to a human. Say "Can you put me through to someone?". Then:
   1. The caller goes on hold.
   2. A green "Join as supervisor" banner shows on the console with a
      `consult-...` room.
   3. Click it. Copy the Server URL and the Token into the Custom tab of
      meet.livekit.io and connect within 45 seconds.
   4. You hear a spoken briefing of the call.
   5. The agent moves you into the caller's room. The console card and the
      latency tiles fill in.
4. Ask a general question. Any `KB-10x` topic works.
5. Optional: swap the vendors. Stop the agent, set `MODEL_PROFILE=byo` in
   `.env` with the three vendor keys, and start the agent again. Show
   `agent/model_stack.py`: one variable changes STT, LLM and TTS.

## Web fallback

If telephony fails during the demo, use the browser client at
`http://127.0.0.1:8000/web`. The running backend serves it.

A browser participant has no SIP `sip.phoneNumber` attribute. The page sends
the Caller ID field as the participant attribute `caller.phone`.
`caller_phone_number()` in `agent/main.py` reads it the same way. Type a
seeded number to get the "greet by name" beat. Keep the field empty to show
the "ask for the account number" path.

The console works the same for both paths.

## Troubleshooting

The call rings, then silence, and no agent joins:

- Cause: the `agentName` of the SIP dispatch rule is not the same as
  `@server.rtc_session(agent_name="smarthome-support")` in `agent/main.py`.
- Check: `lk sip dispatch list`. The two names must match byte for byte.

The agent says "there" instead of the caller's name:

- Cause: the caller ID does not match a `phone` value in
  `data/customers.json`. See "Phone number of the demo caller".

"Join as supervisor" gives no token or the join fails:

1. "Could not get a token" means that the backend process has no LiveKit
   credentials. Fix `.env` and restart the backend. `load_dotenv()` runs only
   at import.
2. Paste the full Server URL and the full Token, and connect within 45 seconds
   (`SUPERVISOR_JOIN_TIMEOUT_S` in `agent/transfer.py`). After the timeout,
   the caller leaves hold and hears that a colleague will call back.
3. If you missed the window, ask for a transfer again. A new consultation room
   and banner appear.

The agent joins, but the caller hears no audio:

1. A second "Call support" click within about 20 seconds joins the old
   `WEB_DEMO_ROOM` without agent dispatch. Wait 20 seconds between web calls.
2. The browser did not get microphone access. Check the site settings.
3. The agent process crashed or restarts. Check its terminal for a traceback.
4. On the phone path, the call has no media. Check the carrier logs.

The latency tiles stay at `—`:

- This is correct until one full turn is complete. If a turn is complete,
  check that the agent can reach `BACKEND_BASE_URL`, and reload the console
  tab to reconnect `/events`.

## Conversation evals

The evals in `tests/test_evals.py` and `tests/test_adversarial_evals.py` make
real model calls through LiveKit Inference. They cost a small amount of money.

They run only when the shell exports `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`
and `LIVEKIT_URL`. A `.env` file on disk does not enable them, because
`tests/conftest.py` disables `load_dotenv()` during tests.

```bash
set -a; . ./.env; set +a
uv run pytest -v -m eval
```

Close the shell after the run, so that the credentials do not stay in the
environment.
