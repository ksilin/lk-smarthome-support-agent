#!/usr/bin/env bash
# Is it running, and is a call happening? One screen, no arguments.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }

ok()   { printf "  \033[32m●\033[0m %s\n" "$1"; }
bad()  { printf "  \033[31m●\033[0m %s\n" "$1"; }

echo "PROCESSES"
pgrep -f "agent.main dev"      >/dev/null && ok "agent worker"  || bad "agent worker    — ./scripts/run-agent.sh"
pgrep -f "uvicorn backend.app" >/dev/null && ok "backend"       || bad "backend         — ./scripts/run-backend.sh"

echo "BACKEND"
if curl -sf -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  ok "http://127.0.0.1:8000/demo"
else
  bad "not answering on :8000"
fi

echo "WORKER -> LIVEKIT"
if grep -q "registered worker" logs/agent.log 2>/dev/null; then
  ok "registered as $(grep -o '"agent_name": "[^"]*"' logs/agent.log | tail -1 | cut -d'"' -f4)"
else
  bad "never registered — check logs/agent.log"
fi

echo "LIVE CALL"
rooms=$(lk room list 2>/dev/null | grep -c "RM_")
if [ "${rooms:-0}" -gt 0 ]; then
  ok "$rooms room(s) active"
  lk room list 2>/dev/null | grep "RM_" | sed 's/^/    /'
else
  echo "  · no call in progress"
fi

echo "LAST 3 FROM OUR CODE"
lines=$(grep -E " - agent\.(main|tools|transfer|observability) - " logs/agent.log 2>/dev/null | tail -3)
[ -n "$lines" ] && echo "$lines" | cut -c1-100 | sed 's/^/    /' || echo "    (nothing since the last restart)"
