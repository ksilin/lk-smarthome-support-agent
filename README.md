# Beacon voice support agent: a LiveKit demo with a human handoff

Verified: 2026-12-06 on macOS 27 (arm64), uv 0.12.5, Python 3.13.15, without LiveKit credentials.

## What we test

Can a LiveKit voice agent do real phone support for a smart-home company?

A yes needs three things:

1. The agent finds the caller by caller ID, or asks for the account number.
2. The agent answers from real account data and does not invent device state.
3. The agent can hand the call to a human, with a summary of the call.

"Beacon" is a fictional smart-home company: thermostats, cameras, door locks,
sensors and a cloud-video plan. A caller dials a phone number or uses a
browser page. The agent reads devices, orders and plans from a small FastAPI
backend. On request, a supervisor joins from a browser tab, hears a spoken
briefing, and then talks to the caller directly. The test suite checks the
backend, the tools and the handoff without credentials. Live calls need
LiveKit Cloud.

For a guided reading of the code, see `TOUR.md`.

## How it works

```mermaid
flowchart LR
    phone[Caller on phone] -- SIP --> room[LiveKit room]
    web[Caller in browser /web] -- WebRTC --> room
    room <--> agent[Agent worker<br/>agent/main.py]
    agent -- HTTP --> backend[FastAPI backend<br/>backend/app.py]
    backend --> data[(data/*.json)]
    backend -- SSE /events --> console[Support console<br/>/console]
    sup[Supervisor in browser] --> consult[Consultation room]
    consult -- MoveParticipant --> room
```

1. The agent worker (`agent/main.py`) runs a cascade: STT, then LLM, then TTS
   (`agent/model_stack.py`). One variable, `MODEL_PROFILE`, selects LiveKit
   Inference or direct vendor plugins.
2. The agent has no credentials and no business logic. Its tools
   (`agent/tools.py`) call the backend over HTTP (`agent/backend_client.py`).
3. The backend (`backend/app.py`, `backend/store.py`) is the only component
   that reads `data/`. It also mints LiveKit tokens and streams events to the
   console.
4. The store moves all seed dates at load time so that the seed anchor is
   today (`backend/seed_dates.py`). The demo data is never out of date.
5. `browser_transfer` in `agent/transfer.py` holds the caller, briefs the
   supervisor in a consultation room, and moves the supervisor into the
   caller's room.

## Requirements

- `uv` (this project does not use `pip`).
- `curl` and `jq` for the checks below.
- For live calls only: a LiveKit Cloud project with `LIVEKIT_URL`,
  `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`.
- For phone calls only: a LiveKit phone number with a dispatch rule to the
  agent name `smarthome-support`.

## Run

The steps in this section need no credentials and make no paid calls.

1. Install the dependencies:

```bash
uv sync
```

2. Run the test suite without credentials:

```bash
env -u LIVEKIT_API_KEY -u LIVEKIT_API_SECRET -u LIVEKIT_URL uv run pytest -q
```

3. Start the backend in a second terminal:

```bash
uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

4. Open the support console at `http://127.0.0.1:8000/console`.

For a live call, see `docs/DEMO-RUNBOOK.md`. It covers `.env`,
`scripts/run-backend.sh`, `scripts/run-agent.sh`, the demo beats and the
troubleshooting.

## Look

The test suite. The 15 skipped tests are the paid conversation evals:

```bash
env -u LIVEKIT_API_KEY -u LIVEKIT_API_SECRET -u LIVEKIT_URL uv run pytest -q 2>&1 | tail -1 | sed -E 's/ in [0-9.]+s//'
```

```
214 passed, 15 skipped, 1 warning
```

The backend is healthy:

```bash
curl -s http://127.0.0.1:8000/health
```

```
{"status":"ok"}
```

The agent finds a caller by caller ID. The numbers in the seed data are fictional:

```bash
curl -s 'http://127.0.0.1:8000/customers/lookup?phone=%2B15555550142' | jq -r '.account_id + " " + .name'
```

```
ACC-1001 Sarah Chen
```

An unknown number gives 404. The agent then asks for the account number:

```bash
curl -s -w ' %{http_code}\n' 'http://127.0.0.1:8000/customers/lookup?phone=%2B15555550199'
```

```
{"detail":"no matching account"} 404
```

The devices of ACC-1001. The garage sensor is offline on purpose:

```bash
curl -s http://127.0.0.1:8000/customers/ACC-1001/devices | jq -r '.[] | "\(.device_id) \(.name) online=\(.online)"'
```

```
DEV-2001 Living Room Thermostat online=true
DEV-2002 Front Door Camera online=true
DEV-2003 Front Door Lock online=true
DEV-2004 Garage Motion Sensor online=false
```

The order in transit has an ETA after today, on any day you run this:

```bash
curl -s http://127.0.0.1:8000/customers/ACC-1001/orders | jq -r --arg today "$(date -u +%F)" '.[0] | "\(.order_id) \(.status) eta_after_today=\(.eta > $today)"'
```

```
ORD-88213 in_transit eta_after_today=true
```

Without credentials, the backend refuses to mint a LiveKit token:

```bash
curl -s -w ' %{http_code}\n' -X POST http://127.0.0.1:8000/token -H 'content-type: application/json' -d '{"room":"smarthome-web-demo","identity":"caller"}'
```

```
{"detail":"LiveKit is not configured"} 503
```

## Expected

Offline, these results mean that the data layer and the tools work:

```
214 passed, 15 skipped, 1 warning
ACC-1001 Sarah Chen
DEV-2004 Garage Motion Sensor online=false
ORD-88213 in_transit eta_after_today=true
```

With LiveKit credentials, a caller from a seeded number hears their first
name in the first line. A transfer request shows a "Join as supervisor"
banner on the console.

## Notes

- These parts need LiveKit credentials: the agent worker
  (`python -m agent.main dev` or `console`), `POST /token`, the `/web` and
  `/demo` calls, the supervisor handoff, and the evals.
- The evals run only when the shell exports the three `LIVEKIT_*` variables.
  A `.env` file does not enable them, because `tests/conftest.py` disables
  `load_dotenv()` during tests.
- Keep `--host 127.0.0.1`. `POST /token` has no authentication. On
  `0.0.0.0`, anyone on the network can get room credentials.
- For a phone call that greets you by name, put your own number into a record
  in `data/customers.json` on your local copy. Do not commit it.
- Code comments cite decision and lesson logs (`D14`, `LESSONS-LEARNED #20`).
  Those logs are not in this copy.

## Clean up

Stop the backend with `Ctrl-C` in its terminal, or:

```bash
pkill -f "uvicorn backend.app"
```

## Versions

Locked in `uv.lock` and installed on 2026-12-06:

- livekit-agents 1.6.10 (PyPI has 1.9.1 on 2026-12-06)
- livekit-api 1.2.0 (PyPI has 2.0.1 on 2026-12-06)
- fastapi 0.141.1 (PyPI has 0.165.2 on 2026-12-06)
- uvicorn 0.52.4
- pytest 8.4.2
