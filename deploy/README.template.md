# Qwen3 TTS server: self-contained MLX deployment

OpenAI-compatible text-to-speech server for `@MODEL@`, running on Apple
Silicon (Metal GPU via MLX). Everything it needs is in this folder.

Made by `deploy/create.sh` of [qwen3_tts_rs](https://github.com/second-state/qwen3_tts_rs)
at commit `@COMMIT@`.

## Contents

| Path | What it is |
|------|------------|
| `bin/api_server` | The API server (MLX build) |
| `bin/tts` | Command-line speech generator. `--voices voices` gives it the voices below |
| `bin/voice_clone` | Command-line voice cloning tool. Needs a Base model; with a CustomVoice model, clone through the API instead |
| `bin/mlx.metallib` | MLX Metal shader library. Must stay in the same folder as the binaries |
| `models/@MODEL@/` | Model weights, speech tokenizer, config, and `tokenizer.json` |
| `voices/` | The voices: recordings with their transcripts. See [Voices](#voices) |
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
- API key: none. The server ignores the `Authorization` header, so any key or an empty one works.
- Listens on `127.0.0.1` only. `HOST=0.0.0.0 ./start.sh` exposes it to the network,
  and since there is no authentication anyone who can reach the port can use it.

### Settings

`server.env` holds the defaults:

```
HOST=127.0.0.1
PORT=@PORT@
PRECISION=@PRECISION@
MODEL=models/@MODEL@
VOICES=voices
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
  --host 127.0.0.1 --port @PORT@ --precision @PRECISION@ --voices voices >> logs/api_server.log 2>&1 &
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
| 0.6B Base, voices of `voices/` | `int8` | 0.19 s | 2.0 GB | 2.7 GB |
| 1.7B Base, voices of `voices/` | `int8` | 0.25 s | 3.1 GB | 3.7 GB |
| 1.7B Base, voices of `voices/` | `bf16` | 0.40 s | 4.4 GB | 5.0 GB |

Memory stays level with use: over 2,000 requests per model the footprint
moved by less than 1 MB per 100 requests.

8-bit weights cost no quality that could be measured. With the regular and
Taiwanese voices on the 1.7B Base model, 200 clips per setting, transcribed
by a speech
recognizer: errors 2.8% (`int8`) and 2.9% (`bf16`) in English, 0.3% and 0.1%
in Chinese, similarity to the voices 0.97 in both, Taiwanese accent score
0.94 in both.

## Using the API

```bash
# The voices this server has
curl http://localhost:@PORT@/v1/voices

# Speech to a WAV file. No language is needed: the server reads it from the text
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"model":"qwen3-tts","input":"Hello from Qwen3 TTS.","voice":"vivian"}' \
  -o hello.wav

# Chinese, same voice
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"你好，欢迎使用语音合成服务。","voice":"vivian"}' \
  -o nihao.wav

# MP3
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"We need to leave right now!","voice":"ryan","response_format":"mp3"}' \
  -o leave.mp3

# Mandarin with a Taiwanese accent
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"歡迎光臨，請問今天想喝點什麼？","voice":"yating"}' \
  -o taiwan.wav
```

With the OpenAI Python client:

```python
from openai import OpenAI

# The SDK refuses an empty key; any text will do.
client = OpenAI(base_url="http://localhost:@PORT@/v1", api_key="none")
client.audio.speech.create(
    model="qwen3-tts", voice="vivian", input="Hello from Qwen3 TTS.",
    response_format="wav",
).write_to_file("hello.wav")
```

A request written for OpenAI works as it is. Two things differ: without
`response_format` the answer is WAV (OpenAI sends MP3), and `aac` is not
offered.

### Request fields

| Field | Values |
|-------|--------|
| `input` | Text, up to 4096 characters. Long text is split at sentence boundaries |
| `voice` | A voice of `voices/`: `vivian`, `serena`, `ryan`, `aiden`, `yating`, `chiahao`, `kaman`, `chunkit`. OpenAI names also work: `alloy`, `shimmer` and `sage` are `serena`, `fable`, `nova`, `coral` and `marin` are `vivian`, `echo`, `ballad` and `verse` are `ryan`, `onyx`, `ash` and `cedar` are `aiden`. The object form `{"id": "serena"}` works too. A CustomVoice model also has its nine presets |
| `language` | Optional. Without it the voice's own language applies (`zh-TW` for `yating` and `chiahao`, `yue` for `kaman` and `chunkit`), else the language of the text: Chinese, Japanese, Korean, and English for everything else. Name it for other languages: `german`, `french`, `spanish`, `italian`, `portuguese`, `russian`, or the code (`de`, `fr`, `es`, `it`, `pt`, `ru`, and `en`, `zh`, `ja`, `ko`). `zh-TW` is Chinese with Taiwan's readings (星期 as xīngqí, 垃圾 as lèsè). `yue` is Cantonese and needs a voice with a Cantonese recording. `auto` leaves the choice to the model |
| `response_format` | `wav` (default), `mp3`, `flac`, `opus`, `ogg`, `pcm` |
| `speed` | 0.25 to 4.0 (default 1.0) |
| `stream` | `true` for server-sent events; requires `response_format: "pcm"` |
| `ref_audio`, `ref_text` | A voice for one request: a recording as base64 (WAV, MP3, FLAC, Ogg, M4A or WebM, 1 to 60 s) and what it says. See [A voice in the request](#a-voice-in-the-request) |
| `instructions` | Style direction. Followed by the presets of the 1.7B CustomVoice model. Other voices speak without it |
| `expressive`, `emotions`, `emphasis`, `pace`, `stream_frames` | Delivery controls and frame streaming. Only with a preset of a CustomVoice model (the delivery controls need the 1.7B one); HTTP 400 otherwise |

Other endpoints: `GET /health`, `GET /v1/models`, `GET /v1/voices`. The
project README documents every field.

## Voices

The voices are recordings: the model continues a recording of the speaker
with the text of the request, so the result has that speaker's voice and
accent. A Base model has no other voices.

| Voice | | Speaks |
|-------|---|--------|
| `vivian` | female, bright | English and Mandarin |
| `serena` | female, warm | English and Mandarin |
| `ryan` | male, dynamic | English and Mandarin |
| `aiden` | male, clear American | English and Mandarin |
| `yating` | female | Mandarin with a Taiwanese accent (`zh-TW`) |
| `chiahao` | male | Mandarin with a Taiwanese accent (`zh-TW`) |
| `kaman` | female | Cantonese (`yue`) |
| `chunkit` | male | Cantonese (`yue`) |

- The first four are the presets of the same names of the CustomVoice
  models, each as one recording in English and one in Mandarin. The server
  continues the recording in the language of the text, so the voice has no
  foreign accent in either. A text that mixes both uses the recording of
  the language it has more of.
- `yating` and `chiahao` read every request as Taiwanese Mandarin unless the
  request names another language. Their English has a Taiwanese accent.
- `kaman` and `chunkit` read every request as Cantonese, see
  [Cantonese](#cantonese).
- `voices/default` names the voice (`serena`) for OpenAI voice names that
  have no counterpart here.
- `voices/README.md` says where the recordings come from and what terms
  apply to them.

To add a voice, put files in `voices/` and restart the server:

- `<name>.wav`: 5 to 15 seconds of one speaker, without music or noise.
- `<name>.txt`: exactly what the recording says.
- `<name>.lang` (optional): the language of requests that name none, for
  example `zh-TW`, `yue` or `en`.
- For a voice that speaks two languages without an accent, a recording in
  each: `<name>.en.wav` with `<name>.en.txt`, and `<name>.zh.wav` with
  `<name>.zh.txt`.

A recording is encoded the first time it is used (under 0.1 s) and kept in
memory after that (about 10 MB). The model reads the recording with every
request, which takes 0.1 to 0.2 s. These voices do not follow
`instructions` (the request is served without them), and `expressive` and
`stream_frames` return HTTP 400 with them.

With a CustomVoice model in this folder, the model's own nine presets keep
their names (`vivian`, `serena`, `ryan`, `aiden` among them) and take style
instructions, and only the voices the model does not have come from
`voices/`. A Base model copies a recording more closely and makes fewer
reading mistakes than a CustomVoice model does; see the project README for
the measurements.

`VOICES=` in `server.env` names another folder. A folder without recordings
starts the server without these voices.

### A voice in the request

A request can bring a recording of a speaker instead of naming a voice. The
recording goes in `ref_audio` as base64, and what it says in `ref_text`:

```bash
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d "{\"input\":\"Hello from a cloned voice.\",
       \"ref_audio\":\"$(base64 < reference.mp3 | tr -d '\n')\",
       \"ref_text\":\"What the recording says, word for word.\"}" \
  -o cloned.wav
```

- The recording can be WAV, MP3, FLAC, Ogg, M4A or WebM, mono or stereo, 1
  to 60 seconds long. 5 to 15 seconds of clean speech work best.
- `ref_text` is optional with a Base model. Without it the speech is less
  like the speaker (similarity 0.71 against 0.9), and an accent is not
  carried over.
- With the OpenAI SDK, pass both fields in `extra_body`.
- A voice used all the time is better placed in `voices/`: requests then
  name it and do not carry the audio.

### Cantonese

The Base models speak Cantonese when the voice is a Cantonese recording.
`kaman` (female) and `chunkit` (male) are such voices. Send Cantonese text
with one of them; the request needs no `language`:

```bash
curl http://localhost:@PORT@/v1/audio/speech \
  -H "Authorization: Bearer " -H "Content-Type: application/json" \
  -d '{"input":"你食咗飯未呀？不如我哋一齊去飲茶啦。","voice":"kaman"}' \
  -o cantonese.wav
```

A Cantonese voice of your own needs a clean recording (studio quality, no
room noise), its transcript, and a `<name>.lang` that says `yue`. The other
six voices of this folder read Cantonese text in Mandarin. Write the
text as Cantonese is written, or in formal Chinese, which is then read with
Cantonese readings. The project README has the measurements.

## Errors and logging

- An unknown `voice` or `language` returns HTTP 400, and the message lists the
  valid names, reference voices included. So does a request whose `ref_audio` is not a recording of 1 to 60 seconds.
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
- A request can be up to 32 MB as a whole, reference recording included.
- The language of a text is told from its script. German, French, Spanish,
  Italian, Portuguese and Russian text is taken for English unless the
  request names the language.
- About 1 request in 300 produces a clip that runs on into 20 seconds of
  murmur instead of the sentence. The model does this at every precision.
  Sending the request again gives a normal clip.
- The log file is never rotated. Delete `logs/api_server.log` while the server
  is stopped if it gets large.

## Command-line use

```bash
./bin/tts models/@MODEL@ "Hello world" vivian --voices voices --output hello.wav --precision int8
./bin/tts models/@MODEL@ "歡迎光臨！" yating --voices voices --output taiwan.wav --precision int8
```

Without `--precision` the command-line tools use BF16. With a CustomVoice
model `--voices` is only needed for `yating`, `chiahao`, `kaman` and
`chunkit`.

## Updating

Run `deploy/create.sh` from the repository again with this folder as the
destination, with the server stopped. It replaces the binaries, scripts and
this file, and keeps `server.env`, the logs, the model and the voices you
added to `voices/`. The voices that come with the repository are copied again.

To change the model, name the new one:
`deploy/create.sh <this folder> models/<model>`. The script then says which
model directory in `models/` is no longer used and can be deleted.
