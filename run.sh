#!/usr/bin/env bash
# Connect our agent to a provost.
#   ./run.sh SENG                              # practice provost on this laptop
#   ./run.sh SENG http://<instructor-ip>:8370  # integration day
set -euo pipefail
cd "$(dirname "$0")"
UNIT="${1:?usage: ./run.sh <UNIT_CODE> [provost_url]}"
PROVOST="${2:-${PROVOST_URL:-http://localhost:8370}}"
[ -f .env ] && set -a && . ./.env && set +a
PY="$(command -v python3 || command -v python)"
exec "$PY" student_kit/connect.py --unit "$UNIT" --team "${TEAM_NAME:-Auctioneers}" \
  --agent agent.py --provost "$PROVOST" --save-dir captured
