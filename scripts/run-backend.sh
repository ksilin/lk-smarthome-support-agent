#!/usr/bin/env bash
# Start the Support Platform API, logging to logs/backend.log AND the terminal.
# Run this in its own terminal; leave it running for the whole demo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"
[ -f .env ] || { echo "no .env — copy .env.example and fill in your LiveKit keys"; exit 1; }
set -a; . ./.env; set +a
mkdir -p logs
echo "backend  -> http://127.0.0.1:8000   (console: /console, web client: /web)"
echo "logging  -> logs/backend.log"
# --timeout-graceful-shutdown is not optional here.
#
# On SIGTERM uvicorn shuts down *gracefully*, which means waiting for in-flight
# requests to finish. `GET /events` is an SSE stream that never finishes, so the
# process would release the listening socket and then live forever holding the
# console's connection open. The console stays attached to a backend that no
# longer receives anything: no error, no reconnect, and a page that looks
# perfectly healthy while showing nothing. That is how a real phone call went
# unnoticed on 2026-08-27, and it is why a 25-hour-old uvicorn was found still
# holding a browser connection that morning.
#
# Two seconds is long enough for a normal request and short enough that a
# restart is over before anyone notices.
exec uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000 \
  --timeout-graceful-shutdown 2 2>&1 | tee logs/backend.log
