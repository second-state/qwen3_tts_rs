# Settings shared by start.sh and status.sh. Sourced, not run.
#
# Defaults come from server.env beside the scripts (KEY=value lines).
# A value already set in the environment wins: PORT=9000 ./start.sh

if [ -f "$DIR/server.env" ]; then
    while IFS='=' read -r key value || [ -n "$key" ]; do
        case "$key" in
            HOST | PORT | PRECISION | MODEL | VOICES)
                [ -n "${!key:-}" ] || export "$key=$value"
                ;;
        esac
    done <"$DIR/server.env"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
# int8: 8-bit weights, made from the same model files when the server loads.
# bf16: the weights as shipped. auto picks bf16 on the Apple GPU.
PRECISION="${PRECISION:-auto}"
# Folder of reference voices (<name>.wav with <name>.txt), relative to this
# folder. It is used when it holds at least one recording.
VOICES="${VOICES:-voices}"
