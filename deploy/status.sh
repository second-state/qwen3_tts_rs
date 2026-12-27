#!/bin/bash
# Report whether the Qwen3 TTS API server is running and answering,
# and how much memory it holds.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=settings.sh
. "$DIR/settings.sh"
PIDFILE="$DIR/run/api_server.pid"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    PID="$(cat "$PIDFILE")"
    echo "Process : running (pid $PID)"
    MEMORY="$(footprint "$PID" 2>/dev/null | awk '/phys_footprint:/ {print $2, $3}')"
    [ -n "$MEMORY" ] && echo "Memory  : $MEMORY"
else
    echo "Process : not running"
fi

if curl -fsS -o /dev/null "http://$HOST:$PORT/health" 2>/dev/null; then
    echo "Health  : ok at http://$HOST:$PORT/v1"
else
    echo "Health  : no answer at http://$HOST:$PORT/health"
    exit 1
fi
