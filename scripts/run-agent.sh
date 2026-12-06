#!/usr/bin/env bash
# Start the voice agent worker, logging to logs/agent.log AND the terminal.
# Run this in its own terminal, after the backend is up.
#
# --log-level debug is deliberate: it is the level that prints "executing tool"
# lines with their arguments, which is the single most useful line in the system
# when debugging. At info you lose them. Override with: LOG_LEVEL=info scripts/run-agent.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"
[ -f .env ] || { echo "no .env — copy .env.example and fill in your LiveKit keys"; exit 1; }
set -a; . ./.env; set +a
mkdir -p logs
LEVEL="${LOG_LEVEL:-debug}"
echo "agent    -> registering as 'smarthome-support'"
echo "logging  -> logs/agent.log   (level: $LEVEL)"
exec uv run python -m agent.main dev --log-level "$LEVEL" 2>&1 | tee logs/agent.log
