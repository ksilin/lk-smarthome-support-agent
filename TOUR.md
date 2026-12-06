# Smart-home voice support agent — code tour

A voice AI support agent for a smart-home company. A caller phones a real
number or opens the browser demo, talks to the agent, and can be handed to a
human supervisor mid-call with the context already delivered.

**Cascading STT → LLM → TTS**, not speech-to-speech. That is a deliberate
choice: a cascade gives per-stage latency attribution, and realtime models
leave those fields empty.

## The shape

```
    caller  ──phone (SIP)──┐
                           ├──►  LiveKit room  ◄──►  agent worker  ──HTTP──►  FastAPI backend
    caller  ──browser──────┘                         (no credentials,          (owns ALL data
                                                      no business logic)        + all credentials)
    supervisor ──browser──►  consultation room  ──MoveParticipant──►  caller's room
```

**The one architectural rule: the agent holds no credentials and no business
logic.** Every data access is an HTTP call to the backend. That seam is what
makes the thing demonstrable — you can swap the model stack, or the telephony
path, without touching where the data lives.

## What to open, in order

| # | File | Why it's worth the screen time |
|---|---|---|
| 1 | `agent/main.py:139` | `@server.rtc_session(agent_name="smarthome-support")` — the whole worker entry point. `AgentServer` + decorator is the current API; `WorkerOptions` is the old one |
| 2 | `agent/model_stack.py:20` | Two profiles, `inference` and `byo`, behind one `build_stack()`. Six model choices in ~66 lines |
| 3 | `agent/tools.py:58` | `class SupportTools(Toolset)` — eight caller-facing tools. **They must be grouped in a `Toolset`**; passing `Agent(tools=[...])` registers zero tools, silently |
| 4 | `backend/app.py:60` | Seven endpoints, Pydantic-validated. This is the only thing that reads `data/` |
| 5 | `agent/transfer.py:476` | `browser_transfer` — hold the caller, spin up a consultation room, brief the supervisor, then `MoveParticipant` them into the caller's room |
| 6 | `tests/test_api.py` | The seam guards. See below — this is the part worth arguing for |

## The part I would actually defend

Four bugs in this project were **two components disagreeing about a shared
value**, and every one of them passed a green test suite:

1. `Agent(tools=[...])` registered zero tools — it needed a `Toolset`
2. The console minted `"supervisor-<random>"`; the agent awaited `"supervisor"`
3. The agent name was duplicated across `agent/main.py` and `backend/app.py`
4. The web client never attached the agent's audio track — the agent spoke
   into a void

A test that imports the same constant twice cannot catch any of these. So the
guards follow one rule: **read the other side from disk, as data.**

`tests/test_api.py::test_web_demo_agent_name_matches_the_agent_s_rtc_session_decorator`
does not import the agent. It reads `agent/main.py` as text and asserts the
decorator string matches the backend's constant. If they drift, the browser
connects and no worker ever answers — silently, with no error anywhere.

`tests/test_transfer.py::test_console_mints_the_identity_the_agent_actually_waits_for`
does the same across the console/agent boundary.

## Running it

```bash
uv sync
cp .env.example .env      # add LiveKit keys
./scripts/run-backend.sh  # terminal 1
./scripts/run-agent.sh    # terminal 2
open http://127.0.0.1:8000/demo
```

```bash
uv run pytest             # 214 pass, 15 skip without exported LiveKit keys
```

The 15 that skip are live conversation evals. They make real model calls, so
they need credentials exported in the shell; a `.env` file alone does not
enable them. Everything else runs offline. See `README.md` for the offline
checks and `docs/DEMO-RUNBOOK.md` for a live call.

## Two notes on this copy

**This is a reading copy**, trimmed for discussion: no virtualenv, no logs, no
slide deck, and no `.env` — the live LiveKit keys are deliberately not here.

**Comments cite a decision log that is not in this folder.** You will see
`LESSONS-LEARNED #20`, `D14`, `OQ-18` and paths under `docs/` other than `docs/DEMO-RUNBOOK.md`. Those resolve in
the full repository, which carries three running registers: what broke and why,
what was decided and why, and what is still open. They are cited from the code
on purpose, so a reader lands on the reasoning rather than re-deriving it.
