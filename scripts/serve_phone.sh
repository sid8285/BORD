#!/usr/bin/env bash
# Serve the BORD app to a phone (Checkpoint 5; tunnel fallback and settings printout, Checkpoint 6).
#
#   ANTHROPIC_API_KEY=... scripts/serve_phone.sh
#
# Builds the frontend, starts the API on port 8000 (it also serves frontend/dist), and opens a
# cloudflared quick tunnel (or localhost.run if cloudflared fails), because getUserMedia needs
# https on a phone. Open the printed https address in the phone's browser. Every multi-view and
# time-spread task done in the app is copied to $BORD_COLLECT_DIR (default data/collected/,
# bord.collect), and every submission appends a phone latency report to data/latency_reports.jsonl.
# Stop with Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY first (the app verifies with Claude)}"
command -v cloudflared >/dev/null || echo "cloudflared not found (brew install cloudflared); will use localhost.run"

(cd frontend && npm install --silent && npx vite build >/dev/null)
PY="$PWD/backend/.venv/bin/python"
[ -x "$PY" ] || PY=python3

export BORD_PROVIDER=anthropic
export BORD_COLLECT_DIR="${BORD_COLLECT_DIR:-$PWD/data/collected}"
export BORD_DEVICE_LOG="$PWD/data/device_tests.jsonl"
export BORD_LEDGER="$PWD/data/ledger.jsonl"
mkdir -p "$BORD_COLLECT_DIR"

(cd backend && exec "$PY" -m uvicorn bord.api:app --host 127.0.0.1 --port 8000) &
API=$!
trap 'kill $API 2>/dev/null' EXIT
sleep 2
echo "App settings (what the model is sent; put these in the report):"
curl -s http://127.0.0.1:8000/api/health || echo "(health check failed)"
echo
echo "API running. Opening the tunnel; look for the https://...trycloudflare.com line below."
# Checkpoint 6: Cloudflare's account-less quick tunnels are rate limited (HTTP 429). Retry twice,
# then fall back to localhost.run over plain ssh (no install, no account).
command -v cloudflared >/dev/null && for attempt in 1 2 3; do
  cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 && exit 0
  echo "cloudflared failed (attempt $attempt of 3)."
  [ "$attempt" -lt 3 ] && sleep 20
done || true
echo "Falling back to localhost.run: open the https://....lhr.life address it prints."
ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -R 80:127.0.0.1:8000 nokey@localhost.run
