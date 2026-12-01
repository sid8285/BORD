#!/usr/bin/env bash
# Serve the BORD app to a phone for data collection (Checkpoint 5).
#
#   ANTHROPIC_API_KEY=... scripts/serve_phone.sh
#
# Builds the frontend, starts the API on port 8000 (it also serves frontend/dist), and opens a
# cloudflared quick tunnel, because getUserMedia needs https on a phone. Open the printed
# https://....trycloudflare.com address in Safari on the phone. Every multi-view and time-spread
# task done in the app is copied to data/collected/ (bord.collect), and every submission appends a
# phone latency report to data/latency_reports.jsonl. Stop with Ctrl-C.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY first (the app verifies with Claude)}"
command -v cloudflared >/dev/null || { echo "install cloudflared: brew install cloudflared"; exit 1; }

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
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000
