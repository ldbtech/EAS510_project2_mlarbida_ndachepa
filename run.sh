#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/src"
FRONTEND="$ROOT/frontend"
VENV="$ROOT/venv"
API_URL="http://127.0.0.1:8000"
API_LOG="$SRC/server.log"
SERVER_PID=""

export PYTHONPATH="$ROOT:$SRC${PYTHONPATH:+:$PYTHONPATH}"


usage() {
    cat <<EOF
Sudoku Reinforcement Learning System

Usage:
    ./run.sh                  Launch the full application
    ./run.sh api              Start FastAPI backend only
    ./run.sh mock             Start frontend in mock mode
    ./run.sh train            Train or load RL models
    ./run.sh evaluate         Evaluate saved models
    ./run.sh play             Play Sudoku using an RL agent
    ./run.sh --help           Display available commands

Examples:
    ./run.sh train --size 9 --num-clues 65
    ./run.sh evaluate --algorithm ddqn
    ./run.sh play --algorithm ppo
EOF
}


need() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Missing required tool: $1" >&2
        echo "Please install it first." >&2
        exit 1
    fi
}


ensure_python_env() {
    need python3

    if [ ! -f "$VENV/bin/activate" ]; then
        echo "Creating Python virtual environment..."
        python3 -m venv "$VENV"
    fi

    source "$VENV/bin/activate"

    echo "Python environment: $VENV"
    echo "Installing Python dependencies..."

    python -m pip install -r "$ROOT/requirements.txt"
}


ensure_frontend_deps() {
    need node
    need npm

    cd "$FRONTEND"

    if [ ! -d "node_modules" ]; then
        echo "Installing frontend dependencies..."
        npm install
    fi
}


api_healthy() {
    curl --max-time 2 -sf \
        "$API_URL/api/health" >/dev/null 2>&1
}


start_api() {
    need curl

    if api_healthy; then
        echo "API already running at $API_URL"
        return 0
    fi

    echo "Starting FastAPI backend..."
    echo "Backend log: $API_LOG"

    cd "$SRC"

    : > "$API_LOG"

    python -m uvicorn server:app \
        --host 127.0.0.1 \
        --port 8000 >> "$API_LOG" 2>&1 &

    SERVER_PID=$!

    cd "$ROOT"

    echo "Waiting for backend initialization..."

    for _ in $(seq 1 60); do

        if api_healthy; then
            break
        fi

        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Backend failed to start." >&2
            tail -n 20 "$API_LOG" >&2
            exit 1
        fi

        sleep 2

    done

    if ! api_healthy; then
        echo "Backend initialization timed out." >&2
        tail -n 20 "$API_LOG" >&2
        exit 1
    fi

    echo "Backend ready: $API_URL"
}


stop_api() {
    if [ -n "$SERVER_PID" ]; then
        echo "Stopping FastAPI backend..."

        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true

        SERVER_PID=""
    fi
}


run_cli() {
    ensure_python_env

    cd "$ROOT"

    python main.py "$@"
}


run_api() {
    ensure_python_env
    need curl

    if api_healthy; then
        echo "Backend already running at $API_URL" >&2
        exit 1
    fi

    echo "Starting FastAPI backend..."
    echo "API:  $API_URL"
    echo "Docs: $API_URL/docs"

    cd "$SRC"

    : > "$API_LOG"

    python -m uvicorn server:app \
        --host 127.0.0.1 \
        --port 8000 2>&1 | tee "$API_LOG"
}


run_mock() {
    ensure_frontend_deps

    echo "Starting frontend in mock mode..."
    echo "Frontend: http://localhost:5173"
    echo "Live training is disabled."

    VITE_USE_MOCK=true npm run dev -- "$@"
}


run_all() {
    ensure_python_env

    trap stop_api EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    start_api
    ensure_frontend_deps

    echo ""
    echo "=========================================="
    echo " Sudoku Reinforcement Learning System"
    echo "=========================================="
    echo " Frontend: http://localhost:5173"
    echo " Backend:  $API_URL"
    echo " API Docs: $API_URL/docs"
    echo " API Log:  $API_LOG"
    echo "=========================================="
    echo " Press Ctrl-C to stop the application."
    echo ""

    VITE_API_URL="$API_URL" \
    VITE_USE_MOCK=false \
    npm run dev -- "$@"
}


cmd="${1:-all}"

if [ $# -gt 0 ]; then
    shift
fi


case "$cmd" in

    -h|--help|help)
        usage
        ;;

    train|evaluate|play)
        run_cli "$cmd" "$@"
        ;;

    api)
        run_api
        ;;

    mock)
        run_mock "$@"
        ;;

    all)
        run_all "$@"
        ;;

    *)
        echo "Unknown command: $cmd" >&2
        usage >&2
        exit 1
        ;;

esac