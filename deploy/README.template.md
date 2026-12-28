# Qwen3 TTS server: self-contained MLX deployment

OpenAI-compatible text-to-speech server for `@MODEL@`, running on Apple
Silicon (Metal GPU via MLX). Everything it needs is in this folder.

Made by `deploy/create.sh` of [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs)
at commit `@COMMIT@`.

## Contents

| Path | What it is |
|------|------------|
| `bin/api_server` | The API server (MLX build) |
| `bin/tts` | Command-line speech generator |
| `bin/voice_clone` | Command-line voice cloning tool. Needs a Base model; with a CustomVoice model, clone through the API instead |
| `bin/mlx.metallib` | MLX Metal shader library. Must stay in the same folder as the binaries |
| `models/@MODEL@/` | Model weights, speech tokenizer, config, and `tokenizer.json` |
| `start.sh`, `stop.sh`, `status.sh` | Run the server in the background |
| `settings.sh` | Read by the scripts; not run directly |
| `server.env` | Port, precision and model the scripts use |
| `logs/api_server.log` | Server output (appended on each start) |
| `run/api_server.pid` | Process id of the running server |

The binaries link only against macOS system frameworks. The folder can be
moved or copied to another Apple Silicon Mac as a whole.

## Start, stop, check

```bash
./start.sh     # starts in the background, waits until the API answers
./status.sh    # is it running and healthy, and how much memory does it hold?
./stop.sh      # stop it
```

`start.sh` returns once the server is ready (two to three seconds) and the
server keeps running after you close the terminal. It does not start again
after a reboot; run `./start.sh` again.

- Base URL: `http://localhost:@PORT@/v1`
- API key: none. The server ignores the `Authorization` header, so an empty key works.
- Listens on `127.0.0.1` only. `HOST=0.0.0.0 ./start.sh` exposes it to the network,
  and since there is no authentication anyone who can reach the port can use it.

### Settings

`server.env` holds the defaults:

```
HOST=127.0.0.1
PORT=@PORT@
PRECISION=@PRECISION@
MODEL=models/@MODEL@
```

Edit the file to change them for good, or override one for a single start:

```bash
PORT=9000 ./start.sh
PRECISION=bf16 ./start.sh
```

`status.sh` takes the same overrides, so `PORT=9000 ./status.sh` checks a
server started that way.

The equivalent manual command, if you prefer not to use the script:

```bash
NO_COLOR=1 nohup ./bin/api_server models/@MODEL@ \
  --host 127.0.0.1 --port @PORT@ --precision @PRECISION@ >> logs/api_server.log 2>&1 &
```

## Precision

| `PRECISION` | What it does |
|-------------|--------------|
| `int8` | 8-bit weights. Fastest and smallest. The server makes them from the same `model.safetensors` each time it loads, which adds about a second to startup. No other model files are needed |
| `bf16` | The weights exactly as shipped. About 1.6 times slower than `int8` |
| `auto` | `bf16` on the Apple GPU |
| `fp32` | Twice the memory of `bf16` and slower. For comparison with other engines |

Measured on an M4 Pro. Time is per second of audio produced. Memory is the
whole server process over hundreds of requests of different kinds: at rest
between requests, and the highest at any moment including startup.

| Model | Setting | Time per second of audio | Memory at rest | Peak memory |
|-------|---------|--------------------------|----------------|-------------|
| 0.6B CustomVoice | `int8` | 0.18 s | 2.0 GB | 2.8 GB |
| 0.6B CustomVoice | `bf16` | 0.28 s | 2.4 GB | 3.0 GB |
| 1.7B CustomVoice | `int8` | 0.24 s | 3.0 GB | 3.8 GB |
| 1.7B CustomVoice | `bf16` | 0.39 s | 4.4 GB | 4.9 GB |

Memory stays level with use: over 2,000 requests per model the footprint
moved by less than 1 MB per 100 requests.

In checks on 198 clips per setting on the 1.7B model, transcribed by a speech
recognizer, 8-bit was as intelligible as BF16 (word error 0.7% and 1.8%) and
the voices matched (speaker similarity 0.99).

## Using the API

```bash
# List models
curl -H "Authorization: Bearer " http://localhost:@PORT@/v1/models

# Speech to a WAV file
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","input":"Hello from Qwen3 TTS.","voice":"vivian"}' \
  -o hello.wav

# MP3 with a style instruction (1.7B CustomVoice models only)
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"We need to leave right now!","voice":"ryan","response_format":"mp3","instructions":"Speak urgently"}' \
  -o urgent.mp3

# Chinese
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"你好，欢迎使用语音合成服务。","voice":"serena","language":"chinese"}' \
  -o nihao.wav
```

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:@PORT@/v1", api_key="")
client.audio.speech.create(
    model="qwen3-tts", voice="vivian", input="Hello from Qwen3 TTS."
).write_to_file("hello.wav")
```

### Request fields

| Field | Values |
|-------|--------|
| `input` | Text, up to 4096 characters. Long text is split at sentence boundaries |
| `voice` | `serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`. OpenAI names also work: `alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer` |
| `language` | `english` (default), `chinese`, `japanese`, `korean`, `german`, `french`, `spanish`, `italian`, `portuguese`, `russian`; or the code: `en`, `zh`, `ja`, `ko`, `de`, `fr`, `es`, `it`, `pt`, `ru`. A region is ignored: `zh-TW` is `chinese` |
| `response_format` | `wav` (default), `mp3`, `flac`, `opus`, `ogg`, `pcm` |
| `instructions` | Style direction, e.g. `"Speak happily"` (1.7B CustomVoice models) |
| `speed` | 0.25 to 4.0 (default 1.0) |
| `stream` | `true` for server-sent events; requires `response_format: "pcm"` |
| `stream_frames` | 1 to 64; with `stream`, sends audio every N frames for lower latency |
| `expressive`, `emotions`, `emphasis`, `pace` | Per-sentence delivery controls |
| `audio_sample`, `audio_sample_text` | Voice cloning: a base64 WAV and its transcript (both required). Cannot be combined with `instructions` or `expressive` |

Other endpoints: `GET /health`, `GET /v1/models`. The project README documents
every field.

## Errors and logging

- An unknown `voice` or `language` returns HTTP 400, and the message lists the
  valid names. So does a voice cloning request whose `audio_sample` has no audio.
- A failure inside the model returns HTTP 500 with the reason. The server keeps
  running and answers the next request.
- The same request gives slightly different audio each time, because speech
  tokens are sampled (temperature 0.9, top-k 50).
- `logs/api_server.log` gets one line when a request arrives and one when it
  completes. `RUST_LOG=debug ./start.sh` adds per-step detail, including MLX's
  memory counters after every request.

## Known limitations

- Requests are handled one at a time. A second request waits for the first.
- The model files must stay in place while the server runs: it reads text
  embeddings from `model.safetensors` as requests arrive.
- With a CustomVoice model, voice cloning works through the API from the
  reference audio and transcript alone. Keep the whole JSON request under 2 MiB.
- `language: "auto"` is accepted but is not a real auto-detect mode. Name the
  language.
- About 1 request in 300 produces a clip that runs on into 20 seconds of
  murmur instead of the sentence. The model does this at every precision.
  Sending the request again gives a normal clip.
- The log file is never rotated. Delete `logs/api_server.log` while the server
  is stopped if it gets large.

## Command-line use

```bash
./bin/tts models/@MODEL@ "Hello world" Vivian english --output hello.wav --precision int8
```

Without `--precision` the command-line tools use BF16.

## Updating

Run `deploy/create.sh` from the repository again with this folder as the
destination, with the server stopped. It replaces the binaries, scripts and
this file, and keeps `server.env`, the logs and the model.
