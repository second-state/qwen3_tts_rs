# Qwen3 TTS - Rust CLI tools

[![Crates.io](https://img.shields.io/crates/v/qwen3-tts-rs.svg)](https://crates.io/crates/qwen3-tts-rs)
[![License](https://img.shields.io/crates/l/qwen3-tts-rs.svg)](https://github.com/second-state/qwen3_tts_rs/blob/main/LICENSE)

A Rust implementation of the Qwen3 Text-to-Speech (TTS) model inference. Provides three cross-platform CLI tools suitable for agentic skills for AI agents and bots.

- **tts** — generate speech from text with named speaker voices
- **voice_clone** — clone a voice from reference audio
- **api_server** — OpenAI-compatible HTTP API server

Supports two backends: **libtorch** (via the `tch` crate, cross-platform with optional CUDA) and **MLX** (Apple Silicon native via Metal GPU).

Learn more:
* [A Rust implementation / CLI](https://github.com/second-state/qwen3_asr_rs) for Qwen3's ASR (Automatic Speech Recognition or Speech-to-Text) models
* An OpenAI compatible [API server for audio / speech](https://github.com/second-state/qwen3_audio_api/tree/main/rust)
* An OpenClaw SKILL for voice generation. Copy and Paste to your lobster to [install it](https://raw.githubusercontent.com/second-state/qwen3_tts_rs/refs/heads/main/skills/install.md)

## Quick Start

Install binaries, models, and reference audio for your platform:

```bash
curl -sSf https://raw.githubusercontent.com/second-state/qwen3_tts_rs/main/install.sh | bash
cd qwen3_tts_rs
```

The installer detects your OS, CPU, and NVIDIA GPU (if present), then sets up everything in `./qwen3_tts_rs/`.

### Text-to-Speech

Generate speech with a named speaker using the CustomVoice model:

```bash
./tts models/Qwen3-TTS-12Hz-0.6B-CustomVoice "Hello world, this is a test." Vivian english
# Output: output.wav (24 kHz)
```

For expressive narration with Vivian, select **1.7B** during installation and run:

```bash
./tts models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  '你猜，花了多久？只要三分鐘！不過，這還只是第一步。' Vivian chinese --expressive
```

This keeps Vivian's voice and generates each sentence with its own style instruction.
The same options work with the [speech API](#expressive-speech-via-api).

### Voice Cloning

Clone a voice from reference audio using the Base model (ICL mode):

```bash
./voice_clone models/Qwen3-TTS-12Hz-0.6B-Base reference_audio/trump.wav \
  "Hello, this is a voice cloning test." english \
  "Angered and appalled millions of Americans across the political spectrum"
# Output: output_voice_clone.wav (24 kHz)
```

### API Server

Start the OpenAI-compatible API server with the CustomVoice model:

```bash
./api_server models/Qwen3-TTS-12Hz-0.6B-CustomVoice --port 8080
```

Then call the endpoint:

```bash
curl -X POST http://localhost:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world!", "voice": "alloy"}' \
  -o output.wav
```

On an Apple Silicon Mac, `deploy/create.sh` packs the server, a model and
start/stop scripts into one folder. See
[Deploy a self-contained server](#deploy-a-self-contained-server-apple-silicon).

## Reference

### Compute device

All three tools accept `--device` and report the selected device at startup.
The default `auto` uses CUDA with a compatible libtorch build and NVIDIA driver,
or Metal with the MLX build. It falls back to CPU when no accelerator is available.
Explicit requests for an unavailable device fail before model loading.

| Option | Backend | Device |
|--------|---------|--------|
| `--device cpu` | Both | Force CPU |
| `--device gpu` | Both | Require the first GPU for the current backend |
| `--device cuda` or `--device cuda:0` | libtorch | First visible CUDA device |
| `--device cuda:1` | libtorch | Second visible CUDA device |
| `--device metal` | MLX | Apple GPU |

```bash
./api_server models/Qwen3-TTS-12Hz-1.7B-CustomVoice --device cuda:0 --port 8080
```

The server keeps the model loaded on the selected device across requests.
Device selection does not check free GPU memory.

### Inference precision

`tts`, `voice_clone`, `api_server` and the benchmark accept `--precision auto`
(default), `fp32`, `fp16`, `bf16` or `int8`. The server sets precision at
startup for all requests.

| Backend and device | `auto` means | `int8` |
|--------------------|--------------|--------|
| MLX, Apple GPU | BF16 | Supported, [fastest](#bf16-and-int8-on-the-apple-gpu) |
| MLX, CPU | FP32 | Not supported |
| libtorch, CPU | FP32 | [Supported](#int8-on-cpu) |
| libtorch, CUDA | FP32 | Not supported |

Each tool prints the precision it resolved at startup.

```bash
./tts models/Qwen3-TTS-12Hz-1.7B-CustomVoice "真的嗎？原來這麼簡單！" Vivian chinese \
  --device cuda:0 --precision bf16 --expressive
```

FP16 and BF16 use half the storage per value for the Talker and CodePredictor
embeddings, linear layers and attention caches. For 1.7B CustomVoice, the
prepared decoder weights take about 7.1 GiB in FP32 or 3.6 GiB in either
16-bit mode. Budget additional memory for the original checkpoint, vocoder,
activations, caches and runtime. Normalization and rotary embeddings use FP32.
The vocoder and voice encoders keep their original precision.

The loader checks a small matrix product before loading an FP16 or BF16
model. Support and performance depend on the device and backend. FP32 can be
faster on CPUs without native half-precision matrix instructions. Compare
[inference time and audio](#benchmark-inference) on your hardware before
switching. Small changes in logits can change later codec tokens and pauses.

#### BF16 and INT8 on the Apple GPU

The checkpoints store their weights in BF16. On the Apple GPU, decoding speed
is set by how many weight bytes each step reads, so the MLX build runs BF16 by
default and FP32 only on request. `--precision int8` halves the bytes again:
it quantizes the Talker and CodePredictor linear weights at load time with
MLX's 8-bit affine scheme (groups of 64 columns) and leaves the checkpoint
unchanged. Activations, caches, norms and embeddings stay in BF16, and the
vocoder keeps FP32.

```bash
./api_server models/Qwen3-TTS-12Hz-1.7B-CustomVoice --precision int8 --port 8080
```

See [MLX performance](#mlx-performance-apple-m4-pro) for speed, memory and the
speech checks behind both modes.

#### INT8 on CPU

Use the existing model directory with a release build. Select CPU explicitly
on CUDA hosts. INT8 requests on CUDA or the MLX CPU fail before loading the model.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE \
  ./tts models/Qwen3-TTS-12Hz-1.7B-CustomVoice "真的嗎？原來這麼簡單！" Vivian chinese \
  --device cpu --precision int8 --expressive
```

`Precision::Int8` quantizes Talker and CodePredictor linear weights at load
time using a symmetric scale per output channel. It leaves the checkpoint
unchanged. The text embedding table shares checkpoint storage. Activations,
biases, accumulation and KV caches use FP32. The vocoder and voice encoders
keep their usual precision.

Single-token decoding and the two-token predictor prompt read INT8 weights
directly. Q/K/V and gate/up projections share a dispatch. Longer prompts
convert borrowed INT8 rows directly into FP32 tiles of about 4 MiB each for
matrix multiplication. The CPU decoder uses AVX2 and FMA when available on x86-64
and a portable implementation elsewhere. It takes its worker count from
libtorch when loading the model. Compare audio and speed on your own CPU.

### Preset voices (speaker IDs)

`Qwen3-TTS-12Hz-0.6B-CustomVoice` and `Qwen3-TTS-12Hz-1.7B-CustomVoice` contain
the same nine preset voices. The IDs below come from `talker_config.spk_id` in
each model's `config.json` and are identical in both models. Base models have no
preset voices; they are for voice cloning.

Pass the ID as the `speaker` argument of `tts` or as `voice` in the API. IDs are
not case sensitive (`Vivian` and `vivian` are the same voice). An unknown ID is
rejected with a list of the valid ones.

| Voice ID | How it sounds | Native language | Typical pitch | OpenAI alias |
|----------|---------------|-----------------|--------------|--------------|
| `vivian` | Bright, slightly edgy young female voice | Chinese | about 235 Hz | `fable` |
| `serena` | Warm, gentle young female voice | Chinese | about 255 Hz | `alloy` |
| `uncle_fu` | Seasoned male voice with a low, mellow timbre | Chinese | about 150 Hz | — |
| `dylan` | Youthful Beijing male voice with a clear, natural timbre | Chinese (Beijing dialect) | about 150 Hz | — |
| `eric` | Lively Chengdu male voice with a slightly husky brightness | Chinese (Sichuan dialect) | about 180 Hz | `onyx` |
| `ryan` | Dynamic male voice with strong rhythmic drive | English | about 130 Hz | `echo` |
| `aiden` | Sunny American male voice with a clear midrange | English | about 140 Hz | — |
| `ono_anna` | Playful Japanese female voice with a light, nimble timbre | Japanese | about 275 Hz | `nova` |
| `sohee` | Warm Korean female voice with rich emotion | Korean | about 215 Hz | `shimmer` |

- **How it sounds** and **Native language** are the descriptions published by
  the Qwen team in the model card. Each voice can speak every supported
  language, but sounds best in its native one.
- **Typical pitch** is a rough measurement, not a specification: the median
  fundamental frequency over 8 to 14 English clips per voice, generated with
  both models on the MLX backend and measured with a simple autocorrelation
  pitch tracker. Speech is sampled, so every clip differs. The four female
  voices stayed within about 30 Hz of the value shown. The male voices varied
  much more, with single clips measuring anywhere from about 115 to 250 Hz.
  Use the numbers only to tell the lower voices from the higher ones.
- The voices themselves are the same in 0.6B and 1.7B. The difference between
  the models is that 1.7B also follows a style `instruction` (and `--expressive`,
  `--emotion`, `--pace`). 0.6B rejects those options with an error.

**Languages.** Both models accept `chinese`, `english`, `japanese`, `korean`,
`german`, `french`, `russian`, `portuguese`, `spanish` and `italian`, plus
`beijing_dialect` and `sichuan_dialect`. The two dialects are meant for `dylan`
and `eric`. This crate does not switch to the dialect by itself, so name it:

```bash
./tts models/Qwen3-TTS-12Hz-0.6B-CustomVoice "今天天气很好，我们一起去公园散步吧。" dylan beijing_dialect
./tts models/Qwen3-TTS-12Hz-0.6B-CustomVoice "今天天气很好，我们一起去公园散步吧。" eric sichuan_dialect
```

### `tts` — Text-to-Speech

```
tts [--device DEVICE] [--precision PRECISION] [--output PATH] [--expressive] [--max-pause-ms MS] <model_path> [text] [speaker] [language] [instruction]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `model_path` | (required) | Path to model directory |
| `text` | "Hello! This is a test..." | Text to synthesize (max ~4096 chars) |
| `speaker` | Vivian | Voice ID (see [Preset voices](#preset-voices-speaker-ids)) |
| `language` | english | Language name, for example `english`, `chinese`, `japanese`, `korean` (full list under [Preset voices](#preset-voices-speaker-ids)) |
| `instruction` | (empty) | Voice style instruction (1.7B models only) |
| `--expressive` | off | Use sentence-specific delivery with 1.7B CustomVoice |
| `--max-pause-ms` | 350 with `--expressive`, otherwise 0 | Limit long pauses at the original playback speed. Set 0 to disable. |
| `--output` | `output.wav` | Destination WAV file (24 kHz, 16-bit PCM) |

**Available speakers** (CustomVoice models): `vivian`, `serena`, `uncle_fu`, `dylan`, `eric`, `ryan`, `aiden`, `ono_anna`, `sohee`. See [Preset voices](#preset-voices-speaker-ids) for how each one sounds.

**Instruction examples** (1.7B CustomVoice only):
- `"Speak in an urgent and excited voice"`
- `"Speak happily and joyfully"`
- `"Speak slowly and calmly"`
- `"Speak in a whisper"`

With `--expressive`, an optional instruction replaces the default conversational style.
The tool adds a short cue for each question, exclamation, contrast or statement.
These cues use punctuation and a small set of Chinese and English keywords.
Each sentence requires a separate synthesis call, so long passages can take longer and
the delivery can change between sentences. Leave the flag off to use a single direction
for an entire short passage.

```bash
./tts models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  '你猜，花了多久？只要三分鐘！' Vivian chinese '像在跟朋友分享好消息。' --expressive

# Pause control also works on 0.6B without style instructions.
./tts models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  '你猜，花了多久？只要三分鐘！' Vivian chinese --max-pause-ms 300
```

Pause control shortens runs of quiet 10 ms frames below −50 dBFS. Each chunk keeps
up to half the pause limit at either edge so pauses stay bounded across joins, including
streaming. This also reduces leading and trailing silence. The limit is approximate
and applies before the API's `speed` adjustment. Disable trimming to preserve intentional
long pauses or very quiet speech.

### Narration with a preset voice

Use 1.7B CustomVoice to direct Vivian or another built-in voice. The
reference WAV is optional. No transcript is needed.

```bash
./tts models/Qwen3-TTS-12Hz-1.7B-CustomVoice \
  '你猜，花了多久？
只要三分鐘！' Vivian chinese \
  --emotion 好奇 --emotion 驚喜 --emphasis 三分鐘 --pace brisk \
  --prosody-reference story.wav
```

To reuse a previous synthesis, pass `--prosody-reference output.wav --output next.wav`.
The CLI rejects an output path that points to the reference recording,
including symbolic links and hard links.

Each non-empty line gets its own synthesis call when using narration
controls. Give one `--emotion` for the whole passage or repeat it once per
line in order. Repeat `--emphasis` for exact, case-sensitive phrases within
an utterance. Spaces in the phrase count, even at the start or end of an
input line. Phrases must start and end at Unicode word boundaries in
the original text. Punctuation added during synthesis does not count.
For example, `he` matches `he left` but skips `the house`. Chinese phrases
such as `三分鐘` match within `只要三分鐘` without spaces.
Choose `--pace slow`, `natural` or `brisk` to request a speaking style.
Add `--expressive` for sentence-specific directions within a paragraph.
Omit it or use `--max-pause-ms 0` to preserve long pauses.
Try the [Vivian listening test](#blind-listening-test-for-vivian) to hear
how these directions affect longer Mandarin passages.

Use a clear mono or stereo speech WAV lasting 0.5–30 seconds at 8–96 kHz.
The analyzer skips RIFF metadata and its padding. It supports both packed
24-bit PCM and 24 valid bits left-aligned in a 32-bit container.
It removes DC offset from each channel independently before comparing
channel power and mixing stereo audio. It normally averages the channels.
If opposite polarity causes the mix to lose more than 10 dB relative to
the average channel power, it uses the stronger channel for the entire
recording.

The CLI checks the duration in the header before loading samples. Incomplete
recordings and non-finite samples are rejected. Float recordings with peaks
above full scale are scaled down for analysis.
Within each channel, the analyzer treats at least 10 ms of consecutive
zero samples as a gap between recordings. It preserves those gaps during DC
correction and restores digital silence at the corresponding positions
after resampling. It measures activity in 10 ms frames, counting missing
samples in the last frame as silence. When measuring an internal pause,
it includes digital silence at both frame boundaries. Pauses of at least
100 ms count toward the pause ratio. This ratio, the longest internal
pause and pitch variation guide delivery.
Digital silence at the edges stays out of resampling, pitch and pause
analysis. Duration and RMS measurements include that silence.
The selected voice stays in use. Exact pitch contours, timing and word
stress are approximate and the model may ignore cues. Music, background
noise and very quiet speech can distort the estimates. To copy a speaker's
voice, see the separate cloning workflow below.

### `voice_clone` — Voice Cloning

```
voice_clone [--device DEVICE] [--precision PRECISION] <model_path> <ref_audio> [text] [language] [ref_text]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `model_path` | (required) | Path to model directory |
| `ref_audio` | (required) | Path to reference WAV file |
| `text` | "Hello! This is a test..." | Text to synthesize |
| `language` | english | Language |
| `ref_text` | (none) | Transcript of reference audio (enables ICL mode, higher quality) |

Output: `output_voice_clone.wav` (24 kHz, 16-bit PCM)

**Preparing reference audio:** Must be mono 24 kHz 16-bit WAV. Convert with ffmpeg:

```bash
ffmpeg -i input.m4a -ac 1 -ar 24000 -sample_fmt s16 reference.wav
```

**Example:**

```bash
./voice_clone models/Qwen3-TTS-12Hz-0.6B-Base reference_audio/trump.wav \
  "Hello, this is a voice cloning test." english \
  "Angered and appalled millions of Americans across the political spectrum"
```

### `api_server` — OpenAI-Compatible API

```
api_server [--device DEVICE] [--precision PRECISION] <model_path> [--host 127.0.0.1] [--port 8080]
```

| Option | Default | Description |
|--------|---------|-------------|
| `model_path` | (required) | Path to model directory |
| `--host` | 127.0.0.1 | Bind address |
| `--port` | 8080 | Listen port |

**Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/audio/speech` | Generate speech (OpenAI-compatible) |
| GET | `/v1/models` | List available models |
| GET | `/health` | Health check |

### API Request: `POST /v1/audio/speech`

```json
{
  "input": "Text to synthesize",
  "voice": "alloy",
  "model": "qwen3-tts",
  "response_format": "wav",
  "speed": 1.0,
  "stream": false,
  "language": "english"
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `input` | string | (required) | Text to synthesize (max 4096 chars) |
| `voice` | string | `"alloy"` | OpenAI name or Qwen3 speaker name (see mapping below) |
| `model` | string | — | Accepted for compatibility, ignored |
| `response_format` | string | `"wav"` | `"wav"`, `"pcm"`, `"mp3"`, `"flac"`, `"ogg"`, or `"opus"` |
| `speed` | float | 1.0 | Speed multiplier (0.25–4.0) |
| `stream` | bool | false | Enable SSE streaming (requires `"pcm"`) |
| `stream_frames` | integer | omitted | Emit PCM every 1–64 codec frames during preset speech generation |
| `language` | string | `"english"` | `english`, `chinese`, `japanese`, `korean`, `auto` |
| `instructions` | string | — | Overall style direction, up to 1024 characters (1.7B CustomVoice only) |
| `expressive` | bool | false | Add a delivery cue to each sentence (1.7B CustomVoice only) |
| `max_pause_ms` | integer | 350 if expressive, otherwise 0 | Shorten long pauses, including between chunks. Set 0 to disable. |
| `emotions` | string array | empty | One emotion or one per non-empty line |
| `emphasis` | string array | empty | Up to 16 exact phrases at Unicode word boundaries. Each phrase and emotion is 1–80 characters. |
| `pace` | string | omitted | `slow`, `natural` or `brisk` style prompt, independent of playback `speed` |
| `prosody_reference` | string | omitted | Base64 WAV to guide pitch variation and pauses while keeping the preset voice |
| `audio_sample` | string | — | Base64-encoded reference WAV for voice cloning |
| `audio_sample_text` | string | — | Transcript of reference audio (required with `audio_sample`) |

**Voice name mapping** (OpenAI → Qwen3):

| OpenAI | Qwen3 |
|--------|-------|
| alloy | serena |
| echo | ryan |
| fable | vivian |
| onyx | eric |
| nova | ono_anna |
| shimmer | sohee |

You can also pass Qwen3 voice IDs directly (e.g., `"voice": "vivian"`). `uncle_fu`, `dylan` and `aiden` have no OpenAI alias and are only reachable by ID. See [Preset voices](#preset-voices-speaker-ids) for all nine voices.

#### Expressive speech via API

Start the server with the 1.7B CustomVoice model. The JSON `model` field has no effect on the loaded weights.

```bash
./api_server models/Qwen3-TTS-12Hz-1.7B-CustomVoice --port 8080
```

In another terminal:

```bash
curl -fsS http://localhost:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"你猜，花了多久？只要三分鐘！","voice":"vivian","language":"chinese","expressive":true,"max_pause_ms":350}' \
  -o expressive.wav
```

The [narration controls](#narration-with-a-preset-voice) also work with PCM
streaming. This example sends a short WAV as JSON from standard input.

```bash
python3 - <<'PY' | curl -sS http://localhost:8080/v1/audio/speech -H 'Content-Type: application/json' --data-binary @- -o narration.wav
import base64, json, pathlib
print(json.dumps({
    "input": "你猜，花了多久？\n只要三分鐘！", "language": "chinese", "voice": "vivian",
    "emotions": ["好奇", "驚喜"], "emphasis": ["三分鐘"], "pace": "brisk",
    "prosody_reference": base64.b64encode(pathlib.Path("story.wav").read_bytes()).decode()
}))
PY
```

Keep the entire JSON body below the server's 2 MiB limit. A short mono
24 kHz PCM16 recording usually fits. The server returns HTTP 400 for
narration controls, style instructions or expressive mode with an unsupported
model or an `audio_sample` request. Voice cloning and 0.6B preset voices can use
`max_pause_ms` independently.

**Errors:** The server returns HTTP 400 with an OpenAI-style error body for an
unknown `voice` or `language` (the message lists the available names) and for a
reference recording with no audio. A failure inside the model returns HTTP 500
with the backend's message, and the server keeps serving later requests.

**Sampling:** Speech tokens are sampled (temperature 0.9, top-k 50) on both
backends, so the same request produces slightly different audio each time.

**Logging:** The server logs one line when a speech request arrives and one
when it completes. Set `RUST_LOG=debug` for per-step detail. `tts` and
`voice_clone` print their own progress and show library warnings on stderr;
`RUST_LOG=debug` works there too.

**Streaming:** When `stream: true` and `response_format: "pcm"`, the server returns Server-Sent Events with base64-encoded PCM chunks:

```
data: {"type":"speech.audio.delta","delta":"<base64 PCM>"}
data: {"type":"speech.audio.done"}
```

By default the server emits one event per text chunk. For earlier audio,
set `stream_frames` to 4 to start with up to 320 ms of audio per event.

```bash
curl -N http://localhost:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"清晨，整座城市還在睡夢中，巷口的麵包店已經亮起了燈。","voice":"vivian","language":"chinese","stream":true,"response_format":"pcm","stream_frames":4}'
```

Decode each delta separately and append the signed 16-bit little-endian
24 kHz mono samples in order. Each codec frame yields 1,920 samples.
The last event of each utterance may be shorter. Smaller batches trade
throughput for earlier delivery. Actual latency depends on inference speed
and the first few frames can be quiet.

Frame streaming requires a vocoder, a preset voice, `speed: 1` and no
pause trimming. The server resolves voice aliases and returns HTTP 400
before opening the stream if the loaded model lacks the requested preset.
Set `max_pause_ms: 0` with `expressive: true`. Instructions
are supported. Disconnecting stops generation at the next batch. If a
stalled client fills the eight-batch queue, the stream ends with an error.
Omit `stream_frames` to use cloning, speed changes or pause trimming.

Rust callers can use `TTSInference::stream_with_instruct` with a callback
that returns false to cancel. To compare greedy streamed and offline audio
and print time to first PCM with the local 1.7B model, run
`cargo test --release --test incremental -- --ignored --nocapture`.

**Voice cloning via API:**

The API clones with any model that includes `speech_tokenizer/`, CustomVoice
models included (0.6B and 1.7B). A model without a speaker encoder uses a zero
speaker embedding. The `voice_clone` CLI needs a Base model.

```bash
# Encode reference audio as base64
REF_B64=$(base64 < reference.wav)

curl -X POST http://localhost:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d "{
    \"input\": \"Hello from a cloned voice.\",
    \"voice\": \"alloy\",
    \"audio_sample\": \"$REF_B64\",
    \"audio_sample_text\": \"Transcript of the reference audio\"
  }" -o cloned.wav
```

## Build from Source

### macOS (MLX backend)

Requires Apple Silicon Mac, Xcode, and CMake.

```bash
brew install cmake
git clone https://github.com/second-state/qwen3_tts_rs.git
cd qwen3_tts_rs
git submodule update --init --recursive
cargo build --release --no-default-features --features mlx
```

### Linux (libtorch backend)

**1. Download libtorch** from [libtorch-releases](https://github.com/second-state/libtorch-releases/releases/tag/v2.7.1):

```bash
# Linux x86_64 (CPU)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-x86_64-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-x86_64-2.7.1.tar.gz

# Linux x86_64 (CUDA 12.6)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-x86_64-cuda12.6-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-x86_64-cuda12.6-2.7.1.tar.gz

# Linux ARM64 (CPU)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-aarch64-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-aarch64-2.7.1.tar.gz

# Linux ARM64 (CUDA 12.6 / Jetson)
curl -LO https://github.com/second-state/libtorch-releases/releases/download/v2.7.1/libtorch-cxx11-abi-aarch64-cuda12.6-2.7.1.tar.gz
tar xzf libtorch-cxx11-abi-aarch64-cuda12.6-2.7.1.tar.gz
```

**2. Set environment and build:**

```bash
export LIBTORCH=$(pwd)/libtorch
export LIBTORCH_BYPASS_VERSION_CHECK=1
export LD_LIBRARY_PATH="$LIBTORCH/lib:${LD_LIBRARY_PATH:-}"

git clone https://github.com/second-state/qwen3_tts_rs.git
cd qwen3_tts_rs
cargo build --release
```

Alternatively, use pip-installed PyTorch instead of downloading libtorch:

```bash
pip install torch==2.7.1
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=$(python3 -c "import torch; print(torch.__path__[0])")/lib:$LD_LIBRARY_PATH
```

For a Linux CUDA build, check that each binary loads the library that
registers CUDA kernels. Expect one matching line per binary. To verify
inference on the GPU, run the [benchmark](#benchmark-inference) with `--device cuda:0`.

```bash
for bin in tts api_server voice_clone; do
  readelf -d "target/release/$bin" | grep -F 'Shared library: [libtorch_cuda.so]'
done
```

When replacing a CPU installation with CUDA or vice versa at the same path,
rebuild `torch-sys` as well. This crate watches the libtorch library directory,
but `torch-sys` caches its own native link flags. This also applies when swapping
PyTorch wheels inside one Python environment.

```bash
cargo clean --release -p torch-sys
cargo build --release
```

### Download models and generate tokenizer

After building, download models and generate `tokenizer.json` for each:

```bash
# Homebrew's Python and recent Linux distributions refuse `pip install`
# outside a virtual environment.
python3 -m venv .venv
source .venv/bin/activate
pip install huggingface_hub transformers

hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
# For expressive preset speech:
hf download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-1.7B-CustomVoice

python3 -c "
from transformers import AutoTokenizer
for model in ['Qwen3-TTS-12Hz-0.6B-CustomVoice', 'Qwen3-TTS-12Hz-0.6B-Base', 'Qwen3-TTS-12Hz-1.7B-CustomVoice']:
    path = f'models/{model}'
    try:
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        tok.backend_tokenizer.save(f'{path}/tokenizer.json')
        print(f'Saved {path}/tokenizer.json')
    except Exception as e:
        print(f'Skipped {model}: {e}')
"
```

`hf` is the command-line tool that `huggingface_hub` installs. Old versions of
the package call it `huggingface-cli`; the arguments are the same.

Binaries are in `target/release/`: `tts`, `voice_clone`, `api_server`.

### Rust library usage

Add to your `Cargo.toml`:

```toml
[dependencies]
qwen3-tts-rs = "0.2"
# Or for MLX backend:
# qwen3-tts-rs = { version = "0.2", default-features = false, features = ["mlx"] }
```

See the [API documentation on docs.rs](https://docs.rs/qwen3-tts-rs) for library usage examples.

On Linux, call `qwen3_tts_rs::tensor::Device::select("auto")` or
`Device::select("cuda:0")` before the first CUDA query. In CUDA builds,
this loads `libtorch_cuda.so` even if the application's linker dropped it
under `--as-needed`. Keep the matching libtorch directory on the runtime
library search path as shown in the [Linux build instructions](#linux-libtorch-backend).

With the current source, `TTSInference::new` uses `Precision::Auto`: BF16 on
the MLX GPU and FP32 elsewhere. To choose another precision when loading the
model, use `new_with_precision`. `precision()` returns the resolved value.

```rust
use qwen3_tts_rs::{inference::TTSInference, tensor::{Device, Precision}};
use std::path::Path;

let path = Path::new("models/Qwen3-TTS-12Hz-1.7B-CustomVoice");
let model = TTSInference::new_with_precision(path, Device::select("auto")?, Precision::Bf16)?;
assert_eq!(model.precision(), Precision::Bf16);
```

## Deploy a self-contained server (Apple Silicon)

`deploy/create.sh` builds the MLX backend and assembles one folder that holds
everything the API server needs: the binaries, the Metal library, one model,
and scripts that start, stop and check the server in the background. The
folder does not depend on the repository afterwards and can be copied to
another Apple Silicon Mac as a whole.

### Create the folder

You need Xcode (for the Metal compiler), CMake, Rust, and a downloaded model
with its `tokenizer.json` (see
[Download models and generate tokenizer](#download-models-and-generate-tokenizer)).

```bash
git clone --recursive https://github.com/second-state/qwen3_tts_rs.git
cd qwen3_tts_rs
# download the model and generate tokenizer.json, then:
deploy/create.sh ~/tts-server models/Qwen3-TTS-12Hz-1.7B-CustomVoice --port 8002
```

| Option | Default | Description |
|--------|---------|-------------|
| `<destination>` | (required) | Folder to create or update |
| `<model directory>` | (required) | Model to include. One model per folder |
| `--port N` | 8080 | Port the server listens on |
| `--precision P` | `int8` | `int8`, `bf16`, `fp16`, `fp32` or `auto`. See [Inference precision](#inference-precision) |
| `--link-model` | off | Symlink the model instead of copying it. Saves 2.5 to 4.5 GB of disk; the folder then needs the original model directory |
| `--no-build` | off | Use the binaries already in `target/release` |

The script stops with a message when the model directory is incomplete, when
`target/release` holds a libtorch build, or when the destination's server is
running. The result:

```
~/tts-server/
├── bin/
│   ├── api_server            the API server
│   ├── tts, voice_clone      command-line tools
│   └── mlx.metallib          must stay beside the binaries
├── models/Qwen3-TTS-12Hz-1.7B-CustomVoice/
├── start.sh  stop.sh  status.sh
├── settings.sh               read by the scripts
├── server.env                HOST, PORT, PRECISION, MODEL
├── README.md                 usage notes for this folder
├── logs/api_server.log
└── run/api_server.pid
```

The scripts themselves are in [`deploy/`](deploy/): `start.sh`, `stop.sh`,
`status.sh`, `settings.sh`, and the template of the folder's README.

### Run the server

```bash
cd ~/tts-server
./start.sh     # starts in the background and returns when the API answers
./status.sh    # running? healthy? how much memory?
./stop.sh
```

```
$ ./start.sh
Qwen3 TTS API server is up (pid 87458)
  Base URL : http://127.0.0.1:8002/v1
  API key  : none required (send an empty key)
  Model    : Qwen3-TTS-12Hz-1.7B-CustomVoice
  Precision: int8
  Log      : /Users/you/tts-server/logs/api_server.log
$ ./status.sh
Process : running (pid 87458)
Memory  : 2662 MB
Health  : ok at http://127.0.0.1:8002/v1
```

The server keeps running after the terminal closes. It does not start again
after a reboot. It listens on `127.0.0.1` only and has no authentication, so
any client can use an empty API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8002/v1", api_key="")
client.audio.speech.create(
    model="qwen3-tts", voice="vivian", input="Hello from Qwen3 TTS."
).write_to_file("hello.wav")
```

`server.env` holds the settings. Edit it to change them for good, or override
one for a single start:

```bash
PRECISION=bf16 ./start.sh     # the weights exactly as shipped
PORT=9000 ./start.sh
HOST=0.0.0.0 ./start.sh       # reachable from the network, still without authentication
```

`start.sh` refuses to start when the port is taken or a required file is
missing, and prints the end of the log when the server exits during startup.
`stop.sh` only signals the process it started.

### Update the folder

Stop the server and run `deploy/create.sh` again with the same destination.
It rebuilds, replaces the binaries, scripts and the folder's README, and
keeps `server.env`, the logs and the model. Pass `--port` or `--precision` to
change a setting at the same time.

### Speed and memory to expect

Measured on an M4 Pro; details in [MLX performance](#mlx-performance-apple-m4-pro).

| Model | Setting | Time per second of audio | Memory at rest | Peak memory |
|-------|---------|--------------------------|----------------|-------------|
| 0.6B CustomVoice | `int8` | 0.18 s | 2.0 GB | 2.8 GB |
| 0.6B CustomVoice | `bf16` | 0.28 s | 2.4 GB | 3.0 GB |
| 1.7B CustomVoice | `int8` | 0.24 s | 3.0 GB | 3.8 GB |
| 1.7B CustomVoice | `bf16` | 0.39 s | 4.4 GB | 4.9 GB |

Memory stays level with use: over 2,000 requests per model the footprint
moved by less than 1 MB per 100 requests.

## Benchmark inference

The Talker caches attention keys and values for one synthesis call. After the
prompt it processes one position per audio frame. The CodePredictor uses a
separate cache that resets at every frame. Independent sentences and API
requests start with fresh caches.

On GPU, the loader combines Q/K/V and gate/up projections when their weights
already need a device or dtype conversion. Each fully packed transformer block
then uses four linear projections instead of seven. CPU inference and weights
that can share checkpoint storage keep separate projections.

The Talker reads one token per step to check for EOS. Residual codes stay on
the decoder device through vocoder input assembly. GPU repetition penalties use
one mask per occurrence of the most frequent token, up to eight. If a token
occurs a ninth time, the remaining steps use the CPU penalty calculation to
bound GPU work and keep counting every occurrence.

Use the benchmark example to compare devices on a fixed Chinese prompt with
Vivian and greedy decoding. Each run includes tokenization and waveform decoding.
The benchmark excludes WAV writing and reports libtorch load time separately.
MLX runs one extra synthesis to materialize lazy weights and reports this warmup
separately from the requested runs. Very short clips can contain only the initial silence.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 cargo run --release --example benchmark -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --device cpu --frames 24 --runs 3 --output sample.wav
```

Use `--device cuda:0` for CUDA. For Metal, add `--no-default-features --features mlx`
before the `--` separator and use `--device metal`. At 12.5 frames per second of audio,
24 frames cap the output at 1.92 seconds. Compare runs at the same duration, device
and thread count. RTF is inference time divided by audio duration. Values
below 1 mean faster than real time.

To check greedy synthesis and profiling with real weights on an accelerator,
run the integration test for the selected backend.

```bash
QWEN3_TTS_TEST_DEVICE=cuda:0 cargo test --release --test profile -- --ignored
QWEN3_TTS_TEST_DEVICE=metal cargo test --release --no-default-features --features mlx --test profile -- --ignored
```

### Profile synthesis and compare CPU thread counts

Use `--profile` to see the mean milliseconds per run and the percentage of
wall time spent in each stage. The following command runs the same 24-frame
FP32 workload at four libtorch CPU thread counts.

```bash
OMP_WAIT_POLICY=PASSIVE cargo run --release --example benchmark -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --device cpu \
  --threads 1,2,4,8 --frames 24 --runs 3 --profile
```

For a thread sweep the benchmark warms up each count before the timed runs.
It loads floating-point models once and reloads INT8 for each thread count
to resize the decoder pool. `--threads 4` sets a single intra-op thread count and supports
`--output` and `--compare-dir`. Omitting `--threads` keeps the backend default.
Thread settings apply only to the benchmark process. For throughput comparisons
on CUDA or MLX, repeat without `--profile`. Stage timing synchronizes device
work and materializes lazy MLX results, which can slow generation.

| Measurement | Included work |
|-------------|---------------|
| Tokenization and embeddings | Build the token sequence, then prepare the prompt and padding tensors |
| Talker prefill | First forward pass over the entire prompt and prediction head |
| Talker decode | Single-position cached passes and prediction head, including the final EOS decision if present |
| CodePredictor | Residual codebook predictions, embedding lookups, frame packing and assembly of the next input |
| Sampling | Token selection in both decoders, including the Talker ID readback |
| Repetition penalty | Adjust previous token scores, including any fallback logits transfers |
| Vocoder | Pack codes, decode them and copy the waveform to the host |
| Other | Remaining wall time, including setup, logging between stages and cleanup |

Each chunk has one prefill. The reported counts cover all timed runs and
exclude warmups. A 24-frame run that hits its cap has 23 Talker decode steps
and 360 CodePredictor steps for a model with 15 residual codebooks.
Rust callers can use `TTSInference::generate_profiled` with the same arguments
as `generate_with_params` to get the waveform, sample rate and `InferenceProfile`.

The table below shows a single thread-count sweep on an Intel Core i7-10700
with libtorch 2.7.1 CPU, 1.7B CustomVoice, Vivian and the default Chinese
prompt. Each row averages three timed runs after warmup. Each run produced
1.92 s of audio. Compare rows within this sweep, since system load can vary
between benchmark sessions. For byte-for-byte audio checks, keep the same
thread count. Parallel floating-point reductions can change low-order bits.

| Threads | First codec frame | First PCM / total | RTF | Talker decode | CodePredictor |
|--------:|------------------:|------------------:|----:|--------------:|--------------:|
| 1 | 2.139 s | 14.558 s | 7.582 | 5.717 s | 5.688 s |
| 2 | 1.263 s | 10.679 s | 5.562 | 4.380 s | 4.467 s |
| 4 | 0.791 s | 9.211 s | 4.797 | 4.049 s | 4.030 s |
| 8 | 0.701 s | 9.637 s | 5.019 | 4.293 s | 4.352 s |

Four threads gave the lowest total latency here. Talker decode and
CodePredictor accounted for 87.7% of that time. In a separate four-thread
test at the same frame limit, `--sample` increased mean token selection time
from 3.4 ms to 50.1 ms, still under 1% of the total.

### Measure time to first audio

The **first codec frame** becomes available before the vocoder runs. **TTFA**
measures time from the first synthesis call to the first returned PCM buffer.
It excludes model loading, splitting text, HTTP transport and playback. With
one chunk, TTFA is effectively the full synthesis time. With `--stream-chunks`,
the benchmark uses the API's default streaming text splitter and times the
first chunk separately. The frame limit applies to each chunk, so allow
enough frames for complete speech. The default prompt fits in a single chunk.

```bash
OMP_WAIT_POLICY=PASSIVE cargo run --release --example benchmark -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --device cpu --threads 4 \
  --profile --stream-chunks --sample --frames 256 \
  --text "真的嗎？今天我們要用同一段文字，比較不同的執行緒數量，看看從輸入第一個字開始，到真正能播放第一段聲音為止，究竟需要等待多久。"
```

`--sample` uses the preset speech defaults of temperature 0.9 and top-k 50.
This can change the number of frames across runs. Keep greedy decoding for
reproducible precision comparisons.

### Compare precision and audio

To compare floating-point precisions, run the following command on a device with enough
memory for FP32. It loads one model at a time and saves the last run as
`fp32.wav`, `fp16.wav` and `bf16.wav` in the specified directory.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 cargo run --release --example benchmark -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --device cpu --runs 3 --frames 64 \
  --text "真的嗎？原來這麼簡單！" --compare-dir target/precision-comparison
```

To compare FP32 and INT8 on CPU, add `--compare-int8`. This writes
`fp32.wav` and `int8.wav` to the comparison directory.

```bash
OMP_WAIT_POLICY=PASSIVE cargo run --release --example benchmark -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --device cpu --threads 4 --frames 96 \
  --text "真的嗎？原來這麼簡單！" --compare-dir target/int8-comparison/sentence --compare-int8
```

The summary reports mean synthesis time and total inference time divided by
total audio duration (RTF). For the last waveform it reports duration, RMS
level in dBFS, samples outside the WAV range and log-magnitude spectrum RMSE
against FP32 over the shared duration. Timing differences affect this error.
Listen to the files to compare pronunciation, pacing and timbre.

For equal-length performance measurements, omit `--text` and use `--frames 24`
with the default long prompt. For peak process memory, run each precision in
a separate process with `--precision` and `/usr/bin/time -v` on Linux.

### INT8 speech regression checks

[Generate `tokenizer.json`](#download-models-and-generate-tokenizer) for the
model first. The fallback using only `vocab.json` and `merges.txt` can silently
discard Mandarin. Before each synthesis pass, the example checks that every
prompt and nonempty instruction produces tokens. A failed check leaves the
previous report intact, even without `--strict`.

```bash
OMP_WAIT_POLICY=PASSIVE cargo run --release --example quality -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --threads 4
```

Open `target/audio-quality/index.html` to compare greedy FP32 and INT8 WAVs
side by side. Check Vivian's question and longer story for missing or repeated
words, the pronunciation of 櫃檯 (guì tái), the pause before the turn
and the final question. Check Serena's time
and floor numbers and Ryan's shift from quiet to excited speech.
Use `--output-dir` to retain separate runs.

`metrics.json` includes the prompts, sample count, duration, RMS, internal
silence and approximate pitch statistics. The vocoder clamps audio to
[-1, 1], so `clipped` counts samples at either endpoint as possible clipping.
Pitch estimates can miss unvoiced speech or jump an octave. Listen to both
clips to assess pronunciation and delivery.

The previous report and its WAVs stay intact if synthesis fails, including
silent, invalid or frame-limited output. With `--strict`, possible clipping
or changes over 25% in sample count, 6 dB in level or 400 ms in longest
pause fail the run after the complete new report is written.

### Blind listening test for Vivian

Does sentence-level direction make Vivian more engaging over a whole
passage? [Generate `tokenizer.json`](#download-models-and-generate-tokenizer)
for 1.7B CustomVoice, then run the test with the libtorch CPU backend.

```bash
OMP_WAIT_POLICY=PASSIVE cargo run --release --example narration_ab -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --threads 4
```

Open `target/narration-ab.html` in a browser. This offline page contains
eight WAVs and the Traditional Chinese scripts for a story, a podcast,
a tutorial and a news bulletin. Choose a new path with `--output` for
another run. The example never overwrites an existing file.

1. Listen to both versions of each passage at the same playback volume.
   Click any sentence to seek both recordings to their respective starts
   for that sentence.
2. Choose A, B or a tie for willingness to keep listening, naturalness,
   pause placement and clarity. Use the notes to flag mispronunciations,
   missing words or an awkward shift in delivery.
3. After rating all four passages, reveal the versions to lock the scores,
   download individual WAVs and export `vivian-narration.json`. The export
   includes the assignments, choices, notes, settings, scripts, prompts,
   sentence boundaries in samples and audio metrics. Reloading clears
   scores and reshuffles the assignments. Each condition occupies A twice.

Both versions use the same sentence splits and 350 ms pause setting.
The control passes an empty instruction for each sentence, so it differs
from the CLI's default whole-passage synthesis. The other version uses
the automatic directions from `--expressive`. Both use greedy decoding
and INT8 by default. Use `--precision fp32` to test both versions in FP32.

The louder track in each pair is attenuated to match whole-passage RMS,
preserving relative emphasis between sentences. Perceived loudness may
still differ. Pitch and pause estimates help locate differences, but only
listening can establish a preference. Results may change with sampling.

### CPU precision measurements

On an Intel Core i7-10700 with libtorch 2.7.1 CPU, INT8 reduced mean synthesis
time by 56% and peak RSS by 40% in a four-thread test. Loading and the first
codec frame took longer. Both runs used 1.7B CustomVoice, Vivian, greedy
decoding, the default Chinese prompt and `--threads 4 --profile --frames 24
--runs 3` with `OMP_WAIT_POLICY=PASSIVE`. Each precision ran in a separate
process. Each timed synthesis produced 1.92 s of audio.

| Precision | Load | First codec frame | Mean synthesis | RTF | Peak RSS |
|-----------|-----:|------------------:|---------------:|----:|---------:|
| FP32 | 3.216 s | 794 ms | 9.219 s | 4.801 | 12.19 GiB |
| INT8 | 3.600 s | 858 ms | 4.097 s | 2.134 | 7.31 GiB |

A follow-up measurement on the same CPU with the same settings compared
INT8 before and after projection packing and tiled prefill changes.
Mean time to the first codec frame fell from 850 to 675 ms and mean synthesis
from 4.049 to 3.839 s. Peak RSS stayed at 7.31 GiB. Load time rose from
3.58 to 3.68 s. The two 24-frame WAVs were byte-identical.

An earlier single-thread test on the same CPU compared only floating-point
precisions. The following table shows three runs per
precision with 1.7B CustomVoice, the default prompt and 24 frames per run.
Both OMP and MKL used one thread with `OMP_WAIT_POLICY=PASSIVE`. Peak RSS
includes model loading. GPU results may differ.

| Precision | Mean synthesis | RTF | Peak RSS |
|-----------|---------------:|----:|---------:|
| FP32 | 19.32 s | 10.06 | 12.19 GiB |
| FP16 | 25.59 s | 13.33 | 8.62 GiB |
| BF16 | 25.87 s | 13.47 | 7.31 GiB |

## MLX performance (Apple M4 Pro)

Measured on an M4 Pro with 64 GB, MLX build, Apple GPU. "Before" is the
release that ran FP32 by default.

**Benchmark example** (`--frames 96`, greedy, 7.7 s of audio, whole synthesis
call including the vocoder, best of nine runs):

| Model | Before (FP32) | Now, default (BF16) | Now, `--precision int8` |
|-------|---------------|---------------------|-------------------------|
| 0.6B CustomVoice | 3.83 s, RTF 0.50 | 2.04 s, RTF 0.27 | 1.31 s, RTF 0.17 |
| 1.7B CustomVoice | 5.43 s, RTF 0.71 | 2.85 s, RTF 0.37 | 1.77 s, RTF 0.23 |

At the same precision the new code is 10 to 16% faster in FP32 and 17 to 21%
faster in BF16. The rest of the gain comes from reading fewer weight bytes.

**API server** (34 requests per pass on 0.6B and 36 on 1.7B: ten English and
four Chinese sentences across the nine voices, a long passage, a streaming
request, a voice cloning request and, on 1.7B, a style instruction; sampled
decoding; wall time over audio duration):

| Model | Before (FP32) | Now, default (BF16) | Now, `--precision int8` |
|-------|---------------|---------------------|-------------------------|
| 0.6B CustomVoice | RTF 0.54 | RTF 0.28 | RTF 0.18 |
| 1.7B CustomVoice | RTF 0.76 | RTF 0.39 | RTF 0.24 |

**Memory** of the whole server process over 200 to 300 requests of different
kinds (short and long sentences, streaming, voice cloning, several output
formats). "At rest" is between requests once it has settled; "peak" is the
highest at any moment, including loading.

| Model | Before (FP32) | Now, default (BF16) | Now, `--precision int8` |
|-------|---------------|---------------------|-------------------------|
| 0.6B CustomVoice | 49 GB after nine requests, still growing | 2.4 GB at rest, 3.0 GB peak | 2.0 GB at rest, 2.8 GB peak |
| 1.7B CustomVoice | 50 GB after nine requests, still growing | 4.4 GB at rest, 4.9 GB peak | 3.0 GB at rest, 3.8 GB peak |

Four things keep it there:

- **A limit on MLX's buffer cache.** MLX keeps the buffers it frees so it can
  reuse them, by default almost without limit. Requests differ in length, so
  few buffers fit the next request and the server grew by gigabytes with each
  one. The cache is limited to 256 MB.
- **A memory limit while speech is decoded.** MLX schedules the decoder's
  work much faster than the GPU does it and allocates every result as it
  schedules, so one pass holds about 290 MB per second of audio: 1.8 GB for
  eight seconds, 4.2 GB for 48. For the length of the decoding call the
  memory limit is set just above what is in use, and MLX then waits for
  running work to release its memory before it schedules more. Clips over
  15.4 seconds are decoded 192 frames at a time, because the limit cannot go
  below the few largest buffers of one pass. Decoding holds 0.4 GB for clips
  up to eight seconds and at most 0.8 GB for longer ones, which is where the
  peak figures above come from.
- **Text embeddings read from the model file.** The text table is 622 MB and a
  request uses a few dozen of its rows, so they are read from
  `model.safetensors` when needed. The file must stay in place while the
  server runs.
- **8-bit loading releases each original weight** as soon as it is converted,
  so loading the 1.7B model peaks at 2.3 GB instead of 4.8 GB.

**The memory measures do not slow synthesis.** Whole synthesis call against
the build before them, which decoded speech in one unbounded pass and kept a
1 GB cache; best time of interleaved runs, with the difference in brackets:

| Audio produced | 0.6B `int8` | 0.6B `bf16` | 1.7B `int8` | 1.7B `bf16` |
|----------------|-------------|-------------|-------------|-------------|
| 2 s | 0.337 s (0.0%) | 0.514 s (−1.0%) | 0.468 s (+0.4%) | 0.733 s (0.0%) |
| 7.7 s | 1.308 s (−0.4%) | 2.041 s (−0.4%) | 1.766 s (−0.3%) | 2.851 s (−0.4%) |
| 15.4 s | 2.551 s (+0.2%) | 3.606 s (−0.3%) | 3.582 s (−0.1%) | 4.888 s (−0.1%) |
| 48 s | 8.645 s (+0.7%) | 13.175 s (+0.1%) | 11.460 s (+0.3%) | 18.316 s (+0.5%) |

Run-to-run variation is about 0.5%, so every difference up to 15.4 seconds
is noise. Beyond that length each further decoding pass costs about 12 ms,
which is 0.1 to 0.3% of the call: the 48-second case on 1.7B `int8`,
repeated over 18 runs per build, gave +0.3% on the best time and +0.1% on
the median. That is the price of holding 0.8 GB instead of 4.2 GB there.
Chunked synthesis as the API does it (six chunks, 33 s of audio), time to
first audio, frame streaming and startup time were compared the same way and
are equal or faster. Audio is bit-identical for clips up to 15.4 seconds and
within one 16-bit step in 0.2% of samples for longer ones.

**Memory does not grow with use.** A server in 8-bit mode took 2,000 requests
of every kind on each model. The footprint is the mean over each block of
requests.

| Requests | 0.6B footprint | 1.7B footprint |
|----------|----------------|----------------|
| 1 to 500 | 1,881 MB | 2,938 MB |
| 501 to 1,000 | 1,895 MB | 2,954 MB |
| 1,001 to 1,500 | 1,900 MB | 2,967 MB |
| 1,501 to 2,000 | 1,897 MB | 2,961 MB |

Over the second thousand requests the footprint fell by 0.1 to 0.7 MB per
100 requests. Two further readings agree that nothing accumulates:

- MLX's count of memory held by live arrays was identical after every one of
  the 2,000 requests on both models (it steps up once, when the first voice
  cloning request loads the audio encoder).
- The heap held 384,901 live blocks (43.9 MB) after 40 requests and 366,233
  (41.0 MB) after 2,000 on 1.7B, and 384,980 and 365,902 on 0.6B.

The small rise at the start is the buffer cache filling with small buffers,
each of which carries about 1 KB of bookkeeping. The 256 MB limit caps it.
BF16 servers were checked over 200 requests per model. To watch a running
server, start it with `RUST_LOG=info,qwen3_tts_rs::api=debug`: it then logs
MLX's memory counters after each request.

**Speech checks.** Every clip of the server test was transcribed with Whisper
large-v3-turbo and compared with its text. Speaker similarity is the cosine
between speaker embeddings of the same voice in two builds; different voices
score about 0.65.

| Build | Model | Clips | English word error | Chinese character error | Broken clips | Speaker similarity to BF16 |
|-------|-------|-------|--------------------|-------------------------|--------------|----------------------------|
| Before (FP32) | 0.6B | 68 | 0.7% | 1.0% | 0 | |
| Before (FP32) | 1.7B | 72 | 0.8% | 1.0% | 0 | |
| Now, BF16 | 0.6B | 187 | 1.3% | 1.1% | 1 | |
| Now, BF16 | 1.7B | 198 | 1.8% | 1.1% | 1 | |
| Now, INT8 | 0.6B | 187 | 1.8% | 0.9% | 1 | 0.99 |
| Now, INT8 | 1.7B | 198 | 0.7% | 1.0% | 0 | 0.99 |

A broken clip is one where the model ran on for 18 to 24 seconds of murmur
instead of the sentence. It happened in 3 of 910 clips, in both precisions,
and accounts for most of the word error of its row (without those clips every
row is between 0.3% and 1.3%). Most remaining differences are homophones the
recognizer cannot tell apart, such as 她 and 他.

The model does this at the same rate in the build before. The request it hit
most, a streamed text that starts with a very short clause, was repeated 60
times per build. Clips normally last 8 to 10 seconds; the table counts those
of 13.5 seconds or more.

| Model | Before (FP32) | Now, BF16 | Now, INT8 |
|-------|---------------|-----------|-----------|
| 0.6B CustomVoice | 4 of 60 | 4 of 60 | 2 of 60 |
| 1.7B CustomVoice | 0 of 60 | 0 of 60 | 1 of 60 |

The table above was measured before the memory work. That work leaves the
audio bit-identical up to 15.4 seconds and within one 16-bit step beyond. The
final build was checked again on 34 clips per precision on 0.6B and 36 on
1.7B: English word error 0.2 to 0.9%, Chinese character error 1.4 to 2.1%,
and one broken clip of the kind described above (a streamed request on 1.7B
in 8-bit mode).

4-bit weights were also measured. They are 22% faster than 8-bit, but the word
error rose to 5 to 7% and voices drifted, so they are not offered.

Reproduce the first table with:

```bash
cargo run --release --no-default-features --features mlx --example benchmark -- \
  models/Qwen3-TTS-12Hz-1.7B-CustomVoice --frames 96 --runs 3 --precision int8
```

## Earlier performance measurements (Apple M4 Mac, MLX backend)

Test sentences: ~15–20 words in English ("The quick brown fox..." / "Scientists have discovered...") and Chinese.
**RTF** = Real-Time Factor (wall time / audio duration). Lower is better; < 1.0 means faster than real-time.

### 0.6B CustomVoice

#### CLI (`tts` / `voice_clone`)

| Test | Speaker | Language | Audio | Wall Time | RTF |
|------|---------|----------|-------|-----------|-----|
| Preset voice | Vivian | English | 5.92s | 10.93s | 1.85x |
| Preset voice | Ryan | English | 8.16s | 14.15s | 1.73x |
| Preset voice | Vivian | Chinese | 6.64s | 11.26s | 1.70x |
| Voice clone (ICL) | ref audio | English | 7.04s | 16.77s | 2.38x |

#### API server (after warmup)

| Test | Voice | Mode | Audio | Wall Time | RTF |
|------|-------|------|-------|-----------|-----|
| Non-streaming WAV | alloy (serena) | full | 6.40s | 9.90s | 1.55x |
| Non-streaming WAV | echo (ryan) | full | 8.00s | 12.70s | 1.59x |
| Streaming PCM | alloy (serena) | stream | ~6.4s | 10.22s | ~1.60x |
| Voice clone WAV | alloy + ref | full | 9.04s | 20.11s | 2.22x |

### 1.7B CustomVoice

#### CLI (`tts`)

| Test | Speaker | Language | Audio | Wall Time | RTF |
|------|---------|----------|-------|-----------|-----|
| Preset voice | Vivian | English | 6.24s | 18.92s | 3.03x |
| Preset voice | Ryan | English | 8.64s | 27.50s | 3.18x |
| Preset voice | Vivian | Chinese | 6.24s | 18.31s | 2.93x |
| Preset + instruction | Vivian | English | 8.80s | 29.97s | 3.41x |

#### API server (after warmup)

| Test | Voice | Mode | Audio | Wall Time | RTF |
|------|-------|------|-------|-----------|-----|
| Non-streaming WAV | alloy (serena) | full | 5.52s | 15.14s | 2.74x |
| Non-streaming WAV | echo (ryan) | full | 8.64s | 26.31s | 3.05x |
| Streaming PCM | alloy (serena) | stream | 8.16s | 19.79s | 2.43x |

### 0.6B vs 1.7B comparison

| Metric | 0.6B avg RTF | 1.7B avg RTF | Slowdown |
|--------|-------------|-------------|----------|
| CLI preset voice | 1.76x | 3.05x | ~1.7x |
| API non-streaming | 1.57x | 2.90x | ~1.8x |

## Architecture

```
Text → Tokenizer → Dual-stream Embeddings → TalkerModel (28-layer Transformer)
                                                    ↓
                                              codec_head → Code 0
                                                    ↓
                                        CodePredictor (5-layer Transformer) → Codes 1-15
                                                    ↓
                                              Vocoder → 24kHz Waveform
```

## License

Apache-2.0

## Credits

Based on the original Python implementation by the Alibaba Qwen team.
