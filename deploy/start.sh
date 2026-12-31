#!/bin/bash
# Start the Qwen3 TTS API server (MLX / Metal) in the background.
#
#   ./start.sh                   # settings from server.env
#   PRECISION=bf16 ./start.sh    # the checkpoint's own precision instead of 8-bit
#   PORT=9000 ./start.sh         # another port
#   HOST=0.0.0.0 ./start.sh      # listen on all interfaces (the API has no auth)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=settings.sh
. "$DIR/settings.sh"

BIN="$DIR/bin/api_server"
LOG="$DIR/logs/api_server.log"
PIDFILE="$DIR/run/api_server.pid"

case "$PRECISION" in
    int8 | bf16 | fp16 | fp32 | auto) ;;
    *)
        echo "Unknown PRECISION '$PRECISION'. Use int8, bf16, fp16, fp32 or auto." >&2
        exit 1
        ;;
esac

# Without MODEL, use the model in models/ if there is exactly one.
if [ -z "${MODEL:-}" ]; then
    found=()
    for candidate in "$DIR"/models/*/; do
        [ -e "$candidate/model.safetensors" ] && found+=("${candidate%/}")
    done
    if [ "${#found[@]}" -ne 1 ]; then
        echo "Found ${#found[@]} models in $DIR/models. Set MODEL in server.env." >&2
        exit 1
    fi
    MODEL="${found[0]}"
fi
case "$MODEL" in
    /*) ;;
    *) MODEL="$DIR/$MODEL" ;;
esac

case "$VOICES" in
    /*) ;;
    *) VOICES="$DIR/$VOICES" ;;
esac
VOICE_ARGS=()
if compgen -G "$VOICES/*.wav" >/dev/null; then
    VOICE_ARGS=(--voices "$VOICES")
fi

mkdir -p "$DIR/logs" "$DIR/run"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "Already running (pid $(cat "$PIDFILE")). Run ./stop.sh first."
    exit 0
fi

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $PORT is already in use by another process:" >&2
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >&2
    exit 1
fi

for f in "$BIN" "$DIR/bin/mlx.metallib" "$MODEL/model.safetensors" "$MODEL/tokenizer.json"; do
    [ -e "$f" ] || {
        echo "Missing required file: $f" >&2
        exit 1
    }
done

# mlx.metallib must sit next to the binary; MLX loads it from there.
# NO_COLOR keeps terminal colour codes out of the log file.
# (The odd expansion passes nothing for an empty array; bash 3.2 with 'set -u'
# rejects the plain form.)
NO_COLOR=1 nohup "$BIN" "$MODEL" --host "$HOST" --port "$PORT" --precision "$PRECISION" \
    ${VOICE_ARGS[@]+"${VOICE_ARGS[@]}"} >>"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$PIDFILE"
disown "$PID" 2>/dev/null || true

# Loading the weights takes a few seconds; wait for /health.
for _ in $(seq 1 120); do
    if ! kill -0 "$PID" 2>/dev/null; then
        echo "Server exited during startup. Last log lines:" >&2
        tail -n 20 "$LOG" >&2
        rm -f "$PIDFILE"
        exit 1
    fi
    if curl -fsS -o /dev/null "http://$HOST:$PORT/health" 2>/dev/null; then
        echo "Qwen3 TTS API server is up (pid $PID)"
        echo "  Base URL : http://$HOST:$PORT/v1"
        echo "  API key  : none required (send an empty key)"
        echo "  Model    : $(basename "$MODEL")"
        echo "  Precision: $PRECISION"
        # The names as the server reports them: its reference voices first,
        # then the model's own presets.
        NAMES="$(curl -fsS "http://$HOST:$PORT/v1/voices" 2>/dev/null |
            tr '{' '\n' | sed -n 's/^"id":"\([^"]*\)".*/\1/p' | tr '\n' ' ' || true)"
        [ -z "$NAMES" ] || echo "  Voices   : $NAMES"
        echo "  Log      : $LOG"
        exit 0
    fi
    sleep 1
done

echo "Server (pid $PID) did not answer /health within 120s. See $LOG" >&2
exit 1
