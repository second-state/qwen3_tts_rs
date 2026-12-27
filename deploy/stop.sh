#!/bin/bash
# Stop the background Qwen3 TTS API server started by ./start.sh.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE="$DIR/run/api_server.pid"

if [ ! -f "$PIDFILE" ]; then
    echo "Not running (no pid file)."
    exit 0
fi

PID="$(cat "$PIDFILE")"
# Only signal the process if it is still our api_server.
if kill -0 "$PID" 2>/dev/null && ps -p "$PID" -o command= | grep -q "$DIR/bin/api_server"; then
    kill "$PID"
    for _ in $(seq 1 20); do
        kill -0 "$PID" 2>/dev/null || break
        sleep 0.5
    done
    if kill -0 "$PID" 2>/dev/null; then
        kill -9 "$PID"
    fi
    echo "Stopped (pid $PID)."
else
    echo "Not running (stale pid file)."
fi
rm -f "$PIDFILE"
