#!/usr/bin/env bash
# One runner for everything:
#   ./run.sh                 full stack: API backend + live frontend (default)
#   ./run.sh api             FastAPI backend only (foreground, :8000)
#   ./run.sh mock            frontend only, mock backend (no Python needed)
#   ./run.sh train ...       terminal training, e.g. ./run.sh train --size 9 ...
#   ./run.sh evaluate ...    terminal evaluation
#   ./run.sh play ...        terminal play
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
API_URL="http://127.0.0.1:8000"
API_LOG="$ROOT/envir/server.log"
VENV="$ROOT/envir/venv"
SERVER_PID=""

usage() {
  sed -n '2,8p' "$0" | sed 's/^# //'
}

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required tool: $1. Please install it first." >&2
    exit 1
  fi
}

ensure_python_env() {
  need python3
  if [ ! -f "$VENV/bin/activate" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv "$VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  echo "Installing Python dependencies..."
  python -m pip install -r "$ROOT/requirements.txt"
}

ensure_frontend_deps() {
  need npm
  need node
  cd "$ROOT/frontend"
  if [ ! -d "node_modules" ]; then
    echo "Installing frontend dependencies..."
    npm install
  fi
}

api_healthy() {
  curl -sf "$API_URL/api/health" >/dev/null 2>&1
}

# Starts uvicorn in the background and waits until healthy. Sets SERVER_PID.
start_api() {
  need curl
  if api_healthy; then
    echo "API already running at $API_URL (leaving it alone)."
    return 0
  fi
  echo "Starting FastAPI backend (log: envir/server.log)..."
  cd "$ROOT/envir"
  : >"$API_LOG"
  python -m uvicorn server:app \
    --host 127.0.0.1 --port 8000 >>"$API_LOG" 2>&1 &
  SERVER_PID=$!
  cd "$ROOT"
  echo "Waiting for $API_URL/api/health ..."
  for _ in $(seq 1 60); do
    if api_healthy; then
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "API server died on startup. Last log lines:" >&2
      tail -n 20 "$API_LOG" >&2
      exit 1
    fi
    sleep 2
  done
  if ! api_healthy; then
    echo "API server did not answer in time. Last log lines:" >&2
    tail -n 20 "$API_LOG" >&2
    exit 1
  fi
  echo "API ready at $API_URL (pid $SERVER_PID)."
}

stop_api() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}

cmd="${1:-all}"
if [ $# -gt 0 ]; then shift; fi
case "$cmd" in
  -h|--help|help)
    usage
    exit 0
    ;;
  train|evaluate|play)
    # Terminal flow keeps working exactly as before.
    ensure_python_env
    (cd "$ROOT/envir" && python main.py "$cmd" "$@")
    ;;
  api)
    # Backend only, in the foreground so Ctrl-C just works.
    ensure_python_env
    need curl
    if api_healthy; then
      echo "Something already answers at $API_URL. Stop it first." >&2
      exit 1
    fi
    echo "Serving API at $API_URL (Ctrl-C to stop, log: envir/server.log)..."
    : >"$API_LOG"
    (cd "$ROOT/envir" && exec python -m uvicorn server:app \
      --host 127.0.0.1 --port 8000 2>&1 | tee "$API_LOG")
    ;;
  mock)
    # Frontend only, forced mock backend (nothing listens on :8000).
    ensure_frontend_deps
    echo "Open http://localhost:5173 — mock backend, training disabled."
    VITE_USE_MOCK=true npm run dev -- "$@"
    ;;
  all)
    # Full stack: backend + frontend wired to it.
    ensure_python_env
    trap stop_api EXIT
    start_api
    ensure_frontend_deps
    echo "Open http://localhost:5173 — Solve/Race/Performance/Train, all live."
    echo "API log: envir/server.log · Ctrl-C stops everything."
    VITE_API_URL="$API_URL" VITE_USE_MOCK=false npm run dev -- "$@"
    ;;
  *)
    echo "Unknown command: $cmd" >&2
    usage >&2
    exit 1
    ;;
esac
