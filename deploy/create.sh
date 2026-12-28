#!/bin/bash
# Build a self-contained folder that runs the Qwen3 TTS API server on an
# Apple Silicon Mac (MLX backend): binaries, the Metal library, one model,
# and start/stop/status scripts.
#
#   deploy/create.sh ~/tts-server models/Qwen3-TTS-12Hz-1.7B-CustomVoice --port 8002
#
# Run it again on the same folder to update the binaries and scripts. The
# model is only copied when it changed, and logs and server.env are kept.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: deploy/create.sh <destination> <model directory> [options]

  --port N            Port for the server (default 8080, or the folder's current setting)
  --precision P       int8 (default), bf16, fp16, fp32 or auto
  --link-model        Symlink the model instead of copying it (saves disk space;
                      the folder then depends on the original model directory)
  --no-build          Use the binaries already in target/release
USAGE
}

die() {
    echo "Error: $*" >&2
    exit 1
}

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST=""
MODEL_SRC=""
PORT_OPT=""
PRECISION_OPT=""
BUILD=1
LINK=0

while [ $# -gt 0 ]; do
    case "$1" in
        --port)
            [ $# -ge 2 ] || die "--port needs a value"
            PORT_OPT="$2"
            shift 2
            ;;
        --precision)
            [ $# -ge 2 ] || die "--precision needs a value"
            PRECISION_OPT="$2"
            shift 2
            ;;
        --link-model)
            LINK=1
            shift
            ;;
        --no-build)
            BUILD=0
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        -*) die "unknown option $1" ;;
        *)
            if [ -z "$DEST" ]; then
                DEST="$1"
            elif [ -z "$MODEL_SRC" ]; then
                MODEL_SRC="$1"
            else
                die "unexpected argument $1"
            fi
            shift
            ;;
    esac
done

if [ -z "$DEST" ] || [ -z "$MODEL_SRC" ]; then
    usage >&2
    exit 1
fi

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] ||
    die "this script builds the MLX backend, which needs an Apple Silicon Mac"

case "$PORT_OPT" in
    "" | *[!0-9]*) [ -z "$PORT_OPT" ] || die "--port must be a number" ;;
esac
case "$PRECISION_OPT" in
    "" | int8 | bf16 | fp16 | fp32 | auto) ;;
    *) die "--precision must be int8, bf16, fp16, fp32 or auto" ;;
esac

[ -d "$MODEL_SRC" ] || die "model directory not found: $MODEL_SRC"
MODEL_SRC="$(cd "$MODEL_SRC" && pwd -P)"
for f in config.json model.safetensors speech_tokenizer/model.safetensors; do
    [ -e "$MODEL_SRC/$f" ] || die "the model directory has no $f"
done
[ -e "$MODEL_SRC/tokenizer.json" ] ||
    die "the model directory has no tokenizer.json. Generate it first; see 'Download models and generate tokenizer' in README.md"

mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd -P)"
if [ -f "$DEST/run/api_server.pid" ] && kill -0 "$(cat "$DEST/run/api_server.pid")" 2>/dev/null; then
    die "the server in $DEST is running. Stop it first: $DEST/stop.sh"
fi

# --- Build -----------------------------------------------------------------
if [ "$BUILD" -eq 1 ]; then
    # The Metal compiler ships with Xcode, not with the Command Line Tools.
    if ! xcrun -f metal >/dev/null 2>&1 && [ -d /Applications/Xcode.app/Contents/Developer ]; then
        export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
    fi
    [ -e "$REPO/mlx-c/CMakeLists.txt" ] || git -C "$REPO" submodule update --init --recursive
    (cd "$REPO" && cargo build --release --no-default-features --features mlx --bins)
fi

for b in api_server tts voice_clone; do
    [ -x "$REPO/target/release/$b" ] || die "target/release/$b is missing. Run without --no-build"
done
if otool -L "$REPO/target/release/api_server" | grep -q torch; then
    die "target/release holds a libtorch build. Run without --no-build to build the MLX backend"
fi
# The build writes the Metal library next to mlx-c's output; take the newest.
# Newer Cargo (1.101, not 1.98) puts build output in
# build/<package>/<hash>/ instead of build/<package>-<hash>/. Look in both.
BUILD_DIR="$REPO/target/release/build"
METALLIB="$(ls -t "$BUILD_DIR"/qwen3*tts*rs-*/out/lib/mlx.metallib \
    "$BUILD_DIR"/qwen3*tts*rs/*/out/lib/mlx.metallib 2>/dev/null | head -1 || true)"
[ -n "$METALLIB" ] || die "mlx.metallib not found under target/release/build. Run without --no-build"

# --- Assemble --------------------------------------------------------------
mkdir -p "$DEST/bin" "$DEST/models" "$DEST/logs" "$DEST/run"
for b in api_server tts voice_clone; do
    cp "$REPO/target/release/$b" "$DEST/bin/$b"
done
cp "$METALLIB" "$DEST/bin/mlx.metallib"

NAME="$(basename "$MODEL_SRC")"
TARGET="$DEST/models/$NAME"
if [ -e "$TARGET" ] && [ "$(cd "$TARGET" && pwd -P)" = "$MODEL_SRC" ]; then
    echo "Model is already in place: $TARGET"
elif [ "$LINK" -eq 1 ]; then
    rm -rf "$TARGET"
    ln -s "$MODEL_SRC" "$TARGET"
else
    [ -L "$TARGET" ] && rm "$TARGET"
    echo "Copying model $NAME ..."
    rsync -a --exclude .cache --exclude .git "$MODEL_SRC/" "$TARGET/"
fi

for s in start.sh stop.sh status.sh settings.sh; do
    cp "$REPO/deploy/$s" "$DEST/$s"
done
chmod +x "$DEST/start.sh" "$DEST/stop.sh" "$DEST/status.sh"

# Keep the folder's current settings unless an option replaces them.
setting() {
    [ -f "$DEST/server.env" ] && sed -n "s/^$1=//p" "$DEST/server.env" | tail -1
    return 0
}
PORT="${PORT_OPT:-$(setting PORT)}"
PORT="${PORT:-8080}"
PRECISION="${PRECISION_OPT:-$(setting PRECISION)}"
PRECISION="${PRECISION:-int8}"
HOST="$(setting HOST)"
HOST="${HOST:-127.0.0.1}"
cat >"$DEST/server.env" <<ENV
# Settings for start.sh and status.sh. A value given on the command line
# wins: PORT=9000 ./start.sh
HOST=$HOST
PORT=$PORT
PRECISION=$PRECISION
MODEL=models/$NAME
ENV

COMMIT="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]; then
    COMMIT="$COMMIT with uncommitted changes"
fi
sed -e "s|@PORT@|$PORT|g" -e "s|@MODEL@|$NAME|g" -e "s|@PRECISION@|$PRECISION|g" \
    -e "s|@COMMIT@|$COMMIT|g" "$REPO/deploy/README.template.md" >"$DEST/README.md"

echo
echo "Deployment ready: $DEST"
echo "  Start : $DEST/start.sh"
echo "  Stop  : $DEST/stop.sh"
echo "  Status: $DEST/status.sh"
echo "  URL   : http://$HOST:$PORT/v1 (no API key)"
echo "  Model : $NAME, precision $PRECISION"
