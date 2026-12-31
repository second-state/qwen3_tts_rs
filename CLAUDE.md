# CLAUDE.md — Qwen3 TTS Rust Project Guide

## Project Purpose

Qwen3 TTS Rust (`qwen3-tts-rs`) is a pure-Rust inference engine for the [Qwen3 TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) text-to-speech model family. It converts text to natural-sounding speech using transformer-based language models that generate codec tokens, which are then decoded to audio by a BigVGAN vocoder.

The crate supports two computation backends:

- **tch** (default) — PyTorch/libtorch via `tch-rs` bindings. Works on Linux x86_64, Linux ARM64, and macOS.
- **mlx** — Apple MLX via C FFI. macOS Apple Silicon only, uses Metal GPU acceleration.

## Supported Models

| Model | Capability | Notes |
|-------|-----------|-------|
| `Qwen3-TTS-12Hz-0.6B-CustomVoice` | Preset speaker voices | 9 built-in speakers. Talker hidden size 1024 |
| `Qwen3-TTS-12Hz-0.6B-Base` | Voice cloning (ICL) | Has speaker encoder weights |
| `Qwen3-TTS-12Hz-1.7B-CustomVoice` | Preset voices + voice instruction control | Supports style instructions like "Speak urgently". Talker hidden size 2048 |
| `Qwen3-TTS-12Hz-1.7B-Base` | Voice cloning (ICL) | The deployment default, with the reference voices of `voices/`. No presets, no style instructions |

The release workflow also packages tokenizers for `Qwen3-TTS-12Hz-1.7B-Base` and `Qwen3-TTS-12Hz-1.7B-VoiceDesign`. Neither is covered by the integration tests.

Preset speakers of the CustomVoice models: `serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`. Reference voices in `voices/`, for any model: `vivian`, `serena`, `ryan`, `aiden` (recordings of those presets), `yating`, `chiahao` (Taiwanese Mandarin), `kaman`, `chunkit` (Cantonese).

## Build & Run

```bash
# tch backend (default) — requires libtorch or PyTorch
export LIBTORCH_USE_PYTORCH=1
cargo build --release

# MLX backend — requires git submodule
git submodule update --init --recursive
cargo build --release --no-default-features --features mlx

# Generate speech
cargo run --release --bin tts -- models/Qwen3-TTS-12Hz-0.6B-CustomVoice "Hello world" Vivian english

# Voice cloning (ICL)
cargo run --release --bin voice_clone -- models/Qwen3-TTS-12Hz-0.6B-Base reference.wav "Text to say" english "Reference transcript"

# API server (OpenAI-compatible)
cargo run --release --bin api_server -- models/Qwen3-TTS-12Hz-0.6B-CustomVoice --port 8080

# API server with the eight reference voices of voices/ (what deploy/create.sh sets up)
cargo run --release --bin api_server -- models/Qwen3-TTS-12Hz-1.7B-Base --voices voices --port 8080
```

## Architecture

The crate follows a backend-agnostic design. All neural network code (layers, inference, vocoder) operates on a unified `Tensor` type that dispatches to tch or MLX at compile time via `#[cfg(feature)]` gates. The two features (`tch-backend` and `mlx`) are mutually exclusive.

### Inference Pipeline

```
Text → Tokenizer → Transformer (autoregressive codec token generation)
                          ↓
                    Codec tokens → BigVGAN Vocoder → Waveform (24kHz f32 PCM)
```

For voice cloning (ICL mode), the pipeline adds a reference audio encoding step:

```
Reference audio → AudioEncoder → Codec tokens ─┐
Reference transcript ──────────────────────────┤
Target text ───────────────────────────────────┤
                                               ↓
                              Transformer (conditioned on reference) → Vocoder → Audio
```

---

## File Descriptions

### Root

| File | Description |
|------|-------------|
| `Cargo.toml` | Package manifest. Defines `tch-backend` (default) and `mlx` features as mutually exclusive. |
| `build.rs` | Build script. When `mlx` feature is active, builds the mlx-c git submodule via CMake and links Metal/Accelerate/MPS frameworks. No-op for tch backend. |
| `install.sh` | Installation helper script. |
| `deploy/` | Self-contained server folder for Apple Silicon. `create.sh` builds the MLX backend and assembles binaries, `mlx.metallib`, one model (`Qwen3-TTS-12Hz-1.7B-Base` for a new folder unless another is named; an existing folder keeps its model), the reference voices, `start.sh`/`stop.sh`/`status.sh`, `settings.sh`, `server.env` and a README made from `README.template.md`. |
| `voices/` | Reference voices served by name with `api_server --voices` and `tts --voices`: `<name>.wav` and `<name>.txt` (transcript), or one pair per language as `<name>.<language>.wav`, optionally `<name>.lang`, and a `default` file. Holds `vivian`, `serena`, `ryan` and `aiden` (English and Mandarin, recorded with the CustomVoice presets of those names) `yating` and `chiahao` (Mandarin with a Taiwanese accent, `.lang` = `zh-TW`), and `kaman` and `chunkit` (Cantonese, `.lang` = `yue`). `voices/README.md` gives their source and terms. |
| `resource/` | Text tables compiled into the crate by `src/chinese.rs`: `taiwan_readings.txt` and `traditional_to_simplified.txt` (derived from OpenCC, Apache-2.0). |

### `src/lib.rs`

Library root. Declares all public modules, enforces mutual exclusivity of backends via `compile_error!`, and re-exports main types (`Qwen3TTSModel`, `Language`, `Speaker`, `AudioInput`, etc.).

### `src/tensor.rs`

Unified tensor API — the main backend abstraction layer. Wraps either `tch::Tensor` or `MlxArray` behind cfg gates. Exposes a common interface for creation, arithmetic, indexing, reshaping, and extraction that all model code uses. Also defines `Device` (`Device::select` parses `auto`, `cpu`, `cuda`, `cuda:N`, `metal`) and `Precision` (`auto`, `fp32`, `fp16`, `bf16`, `int8`), which back the `--device` and `--precision` options of every binary. `auto`, the default, resolves to BF16 on the MLX GPU and FP32 everywhere else (`Precision::resolve`). `Tensor::start()` begins evaluating lazy MLX tensors without waiting; it does nothing on libtorch.

### `src/config.rs`

Configuration types deserialized from model JSON files (`config.json`, `generation_config.json`). Includes `Qwen3TTSConfig` (model architecture params), `GenerationConfig` (sampling params), `SpeakerEncoderConfig`, `VocoderConfig`, and `TokenizerType` detection.

### `src/types.rs`

Core domain types: `Language` (English/Chinese/Japanese/Korean/Auto), `Speaker`, `VoiceInstruction`, `AudioInput` (FilePath/Url/Base64), `GenerationOutput`, `DecodedAudio`, `EncodedAudio`, `VoiceClonePromptItem`.

### `src/error.rs`

Error types using `thiserror`. `Qwen3TTSError` covers model loading, tokenization, inference, audio processing, and I/O failures. Exports a `Result<T>` type alias.

### `src/chinese.rs`

Rewrites Chinese text before it is tokenized. `for_model(text, language)` is what the binaries and the API call: `simplified()` writes Traditional characters as Simplified ones, and for `zh-TW` `taiwan_readings()` first respells the words that Taiwan reads differently (垃圾 as 勒色, 星期 as 星旗). Text in other languages, and `auto`, is returned unchanged. The result is for the model only. See "Taiwanese Mandarin" below.

### `src/voices.rs`

`VoiceFolder::load()` reads a folder of reference voices: a `Voice` is one or more `Recording`s (samples, transcript, optional language from the file name), an optional default language (`.lang`) and the folder may name a `default` voice. `Voice::recording_for(language)` picks the recording to continue: the one in that language, else the one without a language, else the first; Cantonese falls back on a Chinese recording. `resolve(name, presets)` maps a requested name to a voice of the folder: a model's own preset of that name wins, then the folder's voice, then for an OpenAI name the first of `voice_choices()` the folder has, then the default voice. See "Voices for a Base model".

### `src/tokenizer.rs`

Wraps HuggingFace `tokenizers` crate. Loads `tokenizer.json`, handles special token IDs (`<|audio_bos|>`, `<|audio_eos|>`, `<|text_eos|>`, codec tokens), and formats chat-template prompts for different generation modes.

### `src/model.rs`

High-level model API (`Qwen3TTSModel`). Provides `generate_custom_voice()`, `generate_voice_clone()`, and `generate_voice_design()` methods. Also contains `GenerationParams` builder and text formatting logic.

### `src/inference.rs`

Core inference engine (`TTSInference`). Loads transformer weights from safetensors, implements autoregressive token generation with KV cache, top-k/temperature sampling, and codec token extraction. Provides `generate_with_params()`, `generate_with_instruct()`, `generate_with_xvector()`, and `generate_with_icl()`. The two voice cloning entry points return an error when the speaker embedding length differs from the Talker hidden size. `generate_with_icl()` builds the prompt of the official implementation (see "Voice Cloning: ICL Architecture"), and `reference_state()` keeps the vocoder state after each of the last eight reference recordings so that only the new frames are decoded. Speaker and language names resolve through `lookup_id()`, which rejects a name the model does not list; `validate_voice()` and `validate_language()` expose that check. `auto` and Cantonese (`yue`, `zh-HK`; `is_cantonese()`) have no language ID: `think_tokens()` then builds the official prefix without a language (`codec_nothink_id`), one position shorter. `detect_language()` tells the language of a text from its script for requests that name none. Diagnostics go through `tracing` (debug level), not stdout.

| Submodule | Description |
|-----------|-------------|
| `inference/penalty.rs` | Per-utterance Talker repetition penalty (1.05). On a GPU it is applied with device masks, falling back to the host once one ID repeats more than 8 times. |
| `inference/profile.rs` | `InferenceProfile`: per-stage wall-clock times for one preset synthesis call, used by `generate_profiled()` and the benchmark example. |
| `inference/stream.rs` | `stream_with_instruct()`: generates a preset voice and hands 24 kHz PCM to a callback every N codec frames. Backs `stream_frames` in the API. |
| `inference/text_table.rs` | MLX only. `TextTable` reads rows of the text embedding table straight from `model.safetensors`, so the 622 MB table is never held in memory. |

### `src/layers.rs`

Neural network layer implementations: `RMSNorm`, `Linear`, `Embedding`, `Conv1d`, `ConvTranspose1d`, `Snake` activation. All backend-agnostic using the unified `Tensor` type.

`WeightLoader` reads a `Checkpoint`. `Checkpoint::Releasing` removes a matrix from the checkpoint map once a layer holds its own quantized copy, which keeps INT8 loading on MLX from holding the BF16 model and the 8-bit one at the same time.

`src/layers/int8.rs` holds the weight-only INT8 linear layers selected by `--precision int8` on the libtorch CPU. On the MLX GPU the same option uses `LinearWeight::Quantized` in `layers.rs`: MLX's 8-bit affine quantization and quantized matrix product, with BF16 activations.

### `src/weights.rs`

Weight management. Loads `.safetensors` files from model directories, provides tensor lookup by name, handles device placement.

### `src/vocoder.rs`

BigVGAN vocoder that converts codec token embeddings to audio waveforms. Implements `ResBlock`, `AMPBlock`, upsampling layers with Snake activation, and the full BigVGAN generator architecture.

`src/vocoder/stream.rs` keeps the per-utterance state (`VocoderStream`) that lets the causal decoder emit audio batch by batch for frame streaming. `decode()` keeps histories for the next batch; `finish()` (MLX) decodes the last batch and keeps nothing, so a single call costs the same as a pass without streaming state. `prime()` runs a reference recording's frames through the decoder without producing audio and `into_state()` returns the resulting `VocoderState`; `resume()` continues from a copy of it. Voice cloning uses these to decode only the generated frames.

On MLX the vocoder layers keep their data channels-last behind a transposed view, compute upsampling as an ordinary convolution (`Polyphase`) and run the Snake activation as one custom Metal kernel. Whole utterances are decoded under an MLX memory limit, at most 192 frames per pass (`decode_in_segments` in `inference.rs`), to bound working memory without losing speed. See "MLX Performance" below.

### `src/audio.rs`

Audio I/O and processing utilities. WAV file reading/writing (via `hound`), resampling (via `rubato`), base64 decoding, URL detection, peak normalization, and `AudioInput` parsing.

`src/audio/decode.rs` provides `decode_audio(bytes)`: mono samples and sample rate of a recording in any format a client sends. WAV goes through `hound` as before; MP3, FLAC, Ogg Vorbis, AAC in MP4/M4A, WebM, AIFF through `symphonia`; Opus (which `symphonia` finds in Ogg and WebM but cannot decode) through libopus (`audiopus`). The format is recognized from the content. Used for a request's `ref_audio`.

`src/audio/analysis.rs` provides `SpeechMetrics`: timing, level and approximate pitch measured on mono 24 kHz samples. Used for `prosody_reference` and the quality example.

### `src/audio_encoder.rs`

Speech tokenizer that encodes reference audio into codec tokens for ICL voice cloning. Loads from `speech_tokenizer/model.safetensors`. Uses a VQ-VAE-style encoder with residual vector quantization.

On MLX the convolution stack runs in segments of 75 output positions (6 s of audio) with the left context each layer needs, under a `WorkingMemoryLimit` (`conv_stack_in_segments`). The codes are identical to one pass. libtorch runs one pass.

### `src/speaker_encoder.rs`

ECAPA-TDNN speaker encoder that extracts x-vector speaker embeddings from reference audio. Used in voice cloning to condition generation on speaker identity. Only present in Base model variants.

### `src/api/` — OpenAI-Compatible REST API

| File | Description |
|------|-------------|
| `mod.rs` | Module declaration. |
| `types.rs` | Request/response types: `SpeechRequest`, `SseAudioDelta`, `SseAudioDone`, `ApiError`, `HealthResponse`, `ModelsResponse`, `VoicesResponse`. Maps OpenAI voice names (alloy→serena, echo→ryan, etc.) to Qwen3 speakers (`map_voice`); `voice_choices()` lists the stand-ins a voices folder may offer instead; `OPENAI_VOICES` is the list of OpenAI's 13 names. `voice` deserializes from a name or from OpenAI's object form `{"id": ...}`. `SpeechRequest::reference()` returns the request's reference recording as `ReferenceInput`, whichever fields carried it (`ref_audio`/`ref_text`, `reference_audio`/`reference_text`, `references: [{audio, text}]`, `audio_sample`/`audio_sample_text`), and rejects more than one. |
| `routes.rs` | Axum route handlers. `POST /v1/audio/speech` dispatches to `speech_full` (returns complete audio in any format) or `speech_stream` (SSE with base64 PCM chunks; `stream_frames` sends PCM every N codec frames). `GET /v1/voices` lists reference voices and presets. A cloned voice comes from a recording in the request (`ref_audio`, see "Reference audio in a request" below) or from a reference voice of the `--voices` folder named in `voice` (`Models::load_voices`, `named_voice`). It uses ICL mode when the recording has a transcript, and x-vector mode (speaker embedding only, Base models) when a request brings a recording without one. `decode_reference` turns the request field into samples: base64 bare or as a `data:` URL (`decode_base64`), any format of `audio/decode.rs`, 1 to 60 seconds, brought to a peak of 0.89. `instructions` with a voice that cannot follow them is dropped with a warning; with `ref_audio` or with `expressive` it stays an error. Without a `language` in the request a reference voice uses its own, else the language of each chunk (`detect_language`), and `named_voice` continues the voice's recording in that language. A reference is stored encoded as `ReferenceVoice` (speaker embedding as `Vec<f32>` for thread safety, codec frames, transcript): a named voice when it is first used, a request's recording in a cache of the last eight (`request_voice`). `zero_speaker_embedding()` supplies the stand-in embedding for models without a speaker encoder. Rejects unknown voices and languages and empty reference audio with HTTP 400 (`unknown_voice`). `lock_models()` and `task_error()` keep the server usable after a request panics. Logs one info line per request and one on completion. |
| `encode.rs` | Audio encoding for multiple output formats. `encode_audio()` dispatches to format-specific encoders: WAV (via `write_wav_bytes`), raw PCM (16-bit LE), MP3 (128 kbps CBR, resampled to 44.1 kHz), FLAC (lossless 16-bit), OGG Opus (resampled to 48 kHz, 20ms frames, RFC 7845 headers). |
| `chunking.rs` | Text chunking. `chunk_text_streaming()` splits aggressively at clause boundaries (≤60 chars) for first chunk, then sentence boundaries for rest. `chunk_text()` convenience wrapper uses uniform sentence-level splitting for non-streaming paths (CLI and API full responses). |
| `prosody.rs` | `Prosody` options shared by the `tts` CLI and the API: `expressive` (a delivery instruction per sentence, 1.7B CustomVoice only) and `max_pause_ms` (shortens long pauses). Turns text into `Utterance { text, instruction }` items. |
| `narration.rs` | `Narration` options shared by the `tts` CLI and the API: `emotions`, `emphasis`, `pace`, and measurements from a `prosody_reference` WAV. Converts them into style instructions per paragraph. |

### `src/bin/` — Binary Targets

| File | Description |
|------|-------------|
| `tts.rs` | CLI for speech with a preset or, with `--voices <dir>`, a reference voice of that folder (cloned in ICL mode; a Base model needs this). Args: `<model_path> [text] [speaker] [language] [instruction]`, plus `--output`, `--voices`, `--expressive`, `--max-pause-ms`, `--emotion`, `--emphasis`, `--pace`, `--prosody-reference`. Chunks long text at sentence boundaries (~400 chars), generates per chunk, concatenates waveforms. |
| `voice_clone.rs` | CLI for voice cloning. Args: `<model_path> <reference.wav> [text] [language] [reference_transcript]`. Uses ICL mode when the transcript is given and x-vector-only mode otherwise. Requires the speaker encoder, so it needs a Base model. Chunks synthesis text (not reference text), reuses pre-computed reference data across chunks. Writes `output_voice_clone.wav`. |
| `api_server.rs` | Axum HTTP server. Loads model, optional speaker encoder, optional audio encoder. Serves `/health`, `/v1/models`, `/v1/voices`, `/v1/audio/speech`. Options: `--host`, `--port`, `--voices <dir>`. No authentication. |

All three binaries accept `--device` and `--precision`.

### `src/backend/` — MLX Backend (only compiled with `--features mlx`)

| File | Description |
|------|-------------|
| `mod.rs` | Backend module root. |
| `mlx/ffi.rs` | Raw `extern "C"` FFI bindings to the mlx-c library. |
| `mlx/error.rs` | Replaces mlx-c's error handler, which exits the process, with one that records the message. `check()` turns a failed call into a Rust panic carrying that message. |
| `mlx/array.rs` | `MlxArray` type with RAII (Drop), Clone, creation helpers, metadata accessors, and eval. |
| `mlx/ops.rs` | Safe Rust wrappers around FFI operations (matmul, conv, softmax, etc.). |
| `mlx/stream.rs` | Default Metal/CPU stream management and MLX initialization. Also the buffer cache limit, MLX's memory counters (`memory_use`) and `WorkingMemoryLimit`, which sets MLX's memory limit just above current use for as long as it lives. |
| `mlx/io.rs` | Safetensors weight loading via mlx-c (must use CPU stream). |
| `mlx/signal.rs` | STFT implementation for the vocoder's audio processing. |
| `mlx/kernel.rs` | Custom Metal kernels (`MetalKernel`), compiled by MLX on first use. Holds the single-pass Snake activation. GPU stream only. |

### `examples/`

| File | Description |
|------|-------------|
| `test_weights.rs` | Diagnostic tool that loads model weights and prints tensor shapes, counts, and basic statistics. Useful for verifying model files are intact. |
| `benchmark.rs` | Measures end-to-end synthesis separately from model loading: per-stage profile, time to first audio, CPU thread counts, and precision comparisons. |
| `quality.rs` | Greedy FP32 vs INT8 speech checks. Writes paired WAV files and a report for human review. |

### `tests/` — Opt-in Integration Tests

All are `#[ignore]` and need model weights: `models/Qwen3-TTS-12Hz-1.7B-CustomVoice`, except `api_e2e.rs`, which takes any model. Run with `cargo test --release --test <name> -- --ignored`.

| File | Description |
|------|-------------|
| `expressive.rs` | End-to-end preset speech through the API handler (WAV and stream) on CPU. tch backend only. `QWEN3_TTS_TEST_PRECISION` selects `fp16`, `bf16` or `int8`. |
| `incremental.rs` | Time to first audio and greedy waveform parity for frame streaming on CPU. tch backend only. |
| `profile.rs` | Checks that profiling preserves greedy audio and counts actual steps. `QWEN3_TTS_TEST_DEVICE` selects `cuda:0` or `metal`. |
| `api_e2e.rs` | Starts the `api_server` binary on a free port and sends it about 90 requests over HTTP: plain OpenAI requests (every OpenAI voice name, the object form of `voice`, every response format, `instructions`, speed, streaming, each voice the server lists) and requests with a reference recording in every accepted form (formats, field names, with and without a transcript, the errors). Both backends, any model: `QWEN3_TTS_E2E_MODEL` (default `models/Qwen3-TTS-12Hz-1.7B-Base`), `QWEN3_TTS_E2E_VOICES`, `QWEN3_TTS_TEST_DEVICE`, `QWEN3_TTS_TEST_PRECISION`. Every case is reported and the test fails at the end. `tests/data/reference.m4a` and `.webm` are `voices/serena.en.wav` in those formats. |

### `skills/`

Agent skill packaging (`SKILL.md`, `install.md`, `bootstrap.sh`) for using the released binaries from an AI agent.

---

## Voice Cloning: ICL Architecture

The API server clones with **ICL (In-Context Learning)** mode whenever it has the transcript of the recording:

1. The **audio encoder** (`speech_tokenizer/model.safetensors`) encodes reference audio into codec tokens
2. The reference text transcript is tokenized alongside the codec tokens
3. The transformer generates target speech conditioned on both the reference audio and text
4. A request that brings a recording without a transcript (`ref_audio` alone, or `x_vector_only_mode`) uses the speaker embedding only (`generate_with_xvector`). That needs the speaker encoder, so a Base model; other models answer HTTP 400 and ask for `ref_text`

When the speaker encoder is available (Base models), it extracts an x-vector embedding from the reference audio. When absent (CustomVoice models), the API server uses a **zero embedding** as a fallback. This allows API voice cloning to work with any model that has an audio encoder.

**The zero embedding must have the Talker hidden size** (`talker_config.hidden_size`: 1024 for 0.6B, 2048 for 1.7B), because the Talker concatenates it with its codec embeddings. Do not size it from `speaker_encoder_config.enc_dim`: CustomVoice configs have no `speaker_encoder_config` section, so that field is only a 1024 default and is wrong for 1.7B. `generate_with_icl()` and `generate_with_xvector()` reject an embedding of any other length with an error.

### Reference audio in a request

The field names follow what clients already know. A survey of about fifty APIs, cloud services and open-source servers (December 2026), found no service that is both OpenAI-shaped and standard here: OpenAI itself takes no audio in a speech request (a voice is created first and named as `voice: {"id": ...}`), and so do ElevenLabs, Cartesia, Google, Azure, Amazon and most others. Among those that take the recording in the request, three spellings recur, and the server accepts all of them:

| Fields | Used by |
|--------|---------|
| `ref_audio`, `ref_text`, `x_vector_only_mode` | The Qwen3-TTS Python API, vLLM-Omni, SGLang-Omni, mlx-audio, Boson; Mistral (`ref_audio` only). The documented form here |
| `references: [{"audio", "text"}]` | Fish Audio, SiliconFlow, Novita. One entry here |
| `reference_audio`, `reference_text` | Hosted Qwen3-TTS and Chatterbox on Replicate |
| `audio_sample`, `audio_sample_text` | This server up to release 0.3.0. `audio_sample` is also OpenAI's name for the file in its voice creation call |

Decisions that came out of it:

- **Base64 in the JSON body, bare or as a `data:` URL.** Both are common. Many services also take an http(s) URL; this server refuses one with a message, because fetching a client's URL from a server without authentication is a way into the network it sits in, and it would add an HTTP client and TLS.
- **The transcript is optional.** Most services do not ask for one (they transcribe internally or use an embedding). Here the recording alone gives x-vector mode, measured at similarity 0.71 against 0.88 to 0.93 with the transcript, and no accent or Cantonese. The docs say to send it.
- **Any common format, 1 to 60 seconds, up to 32 MB a request.** Services accept WAV and MP3 everywhere and cap at 30 or 60 seconds. axum's default body limit of 2 MB refused an 11 second 48 kHz stereo WAV (4 MB as base64) with HTTP 413; `--max-request-mb` sets the limit.
- **The level is normalized** to a peak of 0.89 (`REFERENCE_PEAK`), the level of the shipped voices. The model continues a recording at its level: a recording at a tenth of full scale gave quiet speech with similarity 0.72, and 0.89 after normalization. Recordings of the `--voices` folder are not touched.
- **Not built:** fetching URLs, multipart upload, and a stored-voice endpoint (`POST /v1/audio/voices`, as OpenAI and vLLM-Omni have). The `--voices` folder is the stored form.

**OpenAI compatibility is tested with the OpenAI SDK, not only with JSON written by hand.** What that found: `voice` as an object was rejected (HTTP 422); the seven voice names OpenAI added after the first six (`ash`, `ballad`, `coral`, `sage`, `verse`, `marin`, `cedar`) were unknown voices; `instructions`, which OpenAI clients send with any voice, was an error with every voice of a Base model; and the Python SDK refuses an empty API key, which the docs recommended. Known differences that remain: the default `response_format` is `wav` (OpenAI: `mp3`), `aac` is not offered, and `stream_format` is ignored.

**The `voice_clone` CLI differs from the API.** It always loads the speaker encoder and fails without one, so it needs a Base model. It uses ICL mode when a reference transcript is given and x-vector-only mode otherwise.

**API server note:** `ReferenceVoice` stores speaker embeddings as `Vec<f32>` instead of `Tensor` because tch's raw C pointers are not `Send + Sync`, which is required by `tokio::task::spawn_blocking`. The tensor is reconstructed via `Tensor::from_slice_f32()` inside the blocking task.

### Prompt layout

`build_input_embeddings_with_icl()` follows `generate_icl_prompt` of the official implementation in its non-streaming mode:

```
codec prefix (6 positions, with the speaker embedding)
reference transcript + target text + tts_eos     each paired with codec_pad
codec_bos + reference frames                     each paired with tts_pad
```

The prompt ends at the last reference frame, so the model continues the reference recording. This port used to append a second `codec_bos` after the reference. That starts a new utterance instead. Without it the accent score of the result rose from 0.75 to 0.81 with synthetic studio-quality references and from 0.60 to 0.76 with Common Voice references, and speaker similarity from 0.78 to 0.84 and from 0.70 to 0.79 (96 clips each, 1.7B Base). English cloning is unchanged (word errors 2.3% both ways on 1.7B, 2.6% and 2.3% on 0.6B). The official streaming layout (text and reference frames interleaved) was tried too: same accent, but runaway clips (character error 27% in one run).

### Decoding continues the reference

The vocoder is causal, and speech that continues a recording must be decoded with the recording as its past, or the first frames click. The released code decoded reference and result together and cut the reference's audio off, so a 23 s reference added 23 s of vocoder work to every request. `reference_state()` now runs the reference through the decoder once (`VocoderStream::prime`), keeps the `VocoderState` for the last eight references, and each request decodes only its own frames from a copy of that state (`VocoderStream::resume`).

`prime()` runs the attention layers over the whole reference and the convolutions over its last 16 frames only. The convolutions see a short past: the state from 16 frames gives audio within 1 of 32768 of the full pass in under 0.03% of samples; from 4 frames it differs by 106 in 2.6%.

### Reference voices

A reference is encoded once: speaker embedding, codec frames, and the vocoder state above. The API keeps the encoded form of a named voice of the `--voices` folder for the life of the process (encoded at first use, so startup stays fast and an unused voice costs nothing) and of the last eight recordings that requests brought (`ref_audio`), keyed by a hash of recording and transcript. After the first request a reference voice costs the prompt pass over its frames and nothing else; see "Cloned speech" under "MLX Performance".

## Voices for a Base model

The deployment default is `Qwen3-TTS-12Hz-1.7B-Base` with the eight voices of `voices/`. A Base model has no presets, so every voice is a recording that the model continues (ICL). The four regular voices (`vivian`, `serena`, `ryan`, `aiden`) are recordings made with the 1.7B CustomVoice presets of the same names, so clients keep the voice IDs.

What was measured to get there (1.7B Base `bf16`, five presets, 12 English and 12 Chinese test sentences each; word and character error from a speech recognizer, `simP` = a WavLM speaker-verification model's similarity to the preset reading the same sentences, where two readings by the preset itself score 0.96 to 0.99):

| Recording used for the voice | English: errors, simP | Chinese: errors, simP |
|------------------------------|-----------------------|-----------------------|
| In the language of the text (about 10 s) | 3.3%, 0.955 | 0.4%, 0.962 |
| The same, prompt without a language tag (`auto`) | 2.9%, 0.957 | 0.7%, 0.959 |
| First sentence only (about 5 s) | 2.7%, 0.938 | 0.4%, 0.967 |
| In the other language | 3.2%, 0.884 | 0.6%, 0.962 |
| English and Chinese recordings joined | 2.5%, 0.920 | 0.4%, 0.965 |
| Chinese and English joined | 3.3%, 0.952 | 0.3%, 0.959 |
| Speaker embedding only (x-vector mode) | 2.9%, 0.856 | 0.4%, 0.921 |

- **One recording per language, chosen by the language of the text.** A Chinese recording gives English a Chinese accent and a different voice (0.884); the reverse costs less. Joined recordings are no better than the right single one and lengthen every prompt. This is why a voice can have `<name>.en.wav` and `<name>.zh.wav` and why `detect_language()` exists.
- **Which take is recorded matters as much as the setup.** Four candidate recordings per voice and language (the best of three takes of four texts) scored 0.86 to 0.99 for `serena` in English and 0.87 to 0.96 for `ryan`. `voices/README.md` describes the selection. Score candidates on test sentences; the recording's own quality score (UTMOS) did not predict the result.
- **`uncle_fu` was left out**: its clones were the furthest from the preset (0.92 in English) and its English recordings scored lowest.
- **INT8 costs nothing measurable.** The regular and Taiwanese voices through the API, requests without a language, 200 clips per setting: English errors 2.9% `bf16` and 2.8% `int8`, Chinese 0.1% and 0.3%, simP 0.97 in both, Taiwanese accent 0.945 and 0.940, no clip that ran on. 0.6B Base: 2.7%, 0.6%, 0.97, 0.91. So `int8` stays the deployment default.
- **No cost in speed or memory.** Seconds of computing per second of audio through the API on 1.7B Base `int8`, clips of about 5 / 10 / 27 s: no reference 0.238 / 0.236 / 0.236 (0.241 / 0.237 / 0.238 before this work), `yating` 0.268 / 0.253 / 0.246 (0.269 / 0.254 / 0.248), `serena` with Chinese text 0.257 / 0.249 / 0.243. Highest footprint in that run 3.55 GB, the same as before (3.56 GB); `bf16` 4.93 GB both. Each recording holds about 8 MB once encoded, and `active_mb` is constant after the tenth.
- **Measure memory with the GPU to yourself.** The same server peaked at 5.4 GB while another process was synthesizing on the GPU and at 4.9 GB alone: a busy GPU lengthens MLX's backlog of scheduled work, and the backlog is memory.
- **Presets win over folder voices of the same name** (`VoiceFolder::resolve`), so the same folder serves a CustomVoice model without replacing its presets.
- Mixed-language sentences score 6 to 10% character error with every setup and with the presets themselves (9.2%); most of it is the recognizer.

## Cantonese

Cantonese is not among the ten languages of the open models, and the config has no language ID for it. The Base models speak it when the prompt continues a Cantonese recording. `language: "yue"` (`zh-HK`, `cantonese`) selects the prompt without a language tag and leaves the text as written (`chinese::for_model` does not touch it).

Measured with a language identifier (SenseVoiceSmall; it named the language of 100 of 100 real Cantonese and Mandarin FLEURS clips correctly) and the character error of its Cantonese transcript (real studio Cantonese 1.0%, real FLEURS read speech 6.0%), on colloquial sentences (你食咗飯未呀) and formal ones:

| Setup, 1.7B Base | Heard as Cantonese | Errors: colloquial, formal |
|------------------|--------------------|----------------------------|
| Two studio recordings as reference, no tag, text as written (60 clips) | 100% | 4.0%, 1.8% |
| ... `int8` | 100% | 3.7%, 1.5% |
| ... 0.6B Base | 100% | 3.7%, 6.6% |
| ... text converted to Simplified | 100% | 2.1%, 1.5% |
| Five FLEURS recordings (room noise), no tag, as written | 98% | 6 to 14% for four, run-on clips for one |
| ... text converted to Simplified | 92% | 14 to 18% for two, run-on clips for three |
| Mandarin recording of `vivian` or `serena` as reference (50 clips) | 0% | |
| Speaker embedding only, Cantonese speaker | 74% colloquial, 0% formal | |
| Speaker embedding only, the four regular voices (200 clips) | 0% | |

- **The recording decides the language.** Cantonese text with a Mandarin recording is read in Mandarin, with any tag.
- **A clean recording is needed.** The noisy FLEURS clips gave run-on speech; the same pattern as with noisy Taiwanese references.
- **Script is a language cue.** Simplified text fixed three misread characters with the studio recordings (錶, 尋, 鍾) but pushed weaker recordings towards Mandarin and run-on clips. Text is therefore left as written for `yue`.
- **No tag beats the `chinese` tag slightly** (Mandarin in 2 of 112 clips against 5).
- **A noisy recording can be re-recorded by the model.** The model's continuation of a noisy FLEURS clip is clean speech in the same voice. Takes that the recognizer transcribed exactly, used as the reference, did as well as the studio recordings: 100% Cantonese, 3.5 to 4.5% and 0.9% errors for five of eight candidates, where the original clip of one of them had 24% errors on formal text. `voices/` holds the two best (`kaman`, `chunkit`), made from CC BY 4.0 clips; `voices/README.md` carries the attribution, which must stay with them. Through the API with `.lang` = `yue`: 60 of 60 clips Cantonese on each of 1.7B `bf16`, 1.7B `int8` and 0.6B `int8`, errors 3.7% colloquial and 0.2 to 0.4% formal on 1.7B, 6.1% and 3.1% on 0.6B.
- They are among the default voices. On the 1.7B CustomVoice model (`int8`) they gave Cantonese in 60 of 60 clips too, errors 3.6% colloquial and 1.3% formal. In the same run the preset `serena` with `language: yue` was heard as Cantonese in 6 of 6 clips (8.5% errors), where the recording `serena` on a Base model gives Mandarin; six clips are too few to rely on.
- `VoiceFolder::load` and `deploy/create.sh` read only the top level of a voices folder.
- The studio recordings used for the measurements above (MagicData `magicdata-dialect-cantonese-tts-lite`) carry an Apache-2.0 tag but their dataset card states CC BY-NC-ND 4.0, so they were used for evaluation only.
- A text processor cannot add a language to a model that reads characters: it can only select what the model learned. That is what the Taiwan table does for a few dozen words of Mandarin. Other systems that speak Cantonese were trained on Cantonese audio.

## Taiwanese Mandarin

The request was speech that sounds like a speaker from Taiwan. What was measured, with an accent classifier (probability of Taiwan against Mainland Mandarin; real Taiwanese speech scores 0.98, Mainland speech 0.07), a speech recognizer and a speaker-similarity model:

| What | Result |
|------|--------|
| Preset voices with Traditional text and `zh-TW` | Mainland accent: `vivian` 0.39, `uncle_fu` 0.13 |
| ... with a style instruction asking for a Taiwanese accent, in Chinese or English | No change: `vivian` 0.30 and 0.36 against 0.31 without, `serena` 0.21 and 0.23 against 0.18 |
| Speaker embedding alone (x-vector mode) from a Taiwanese recording | 0.45 |
| ICL cloning of a Mainland speaker | 0.04 |
| ICL cloning of Common Voice recordings of Taiwanese speakers, one clip | 0.60 with the old prompt layout, 0.76 with the official one |
| ... four clips of the speaker joined (about 20 s) | 0.88 |
| ICL cloning of synthetic Taiwanese voices, one sentence | 0.75 with the old layout, 0.81 with the official one; 0.92 for the best sentence |
| ... two sentences (the shipped voices), 1.7B Base | 0.92 to 0.96, all 128 clips judged Taiwanese |
| Temperature 0.5 to 1.0, top-k 20, zero speaker embedding, language `auto` | No change beyond noise (0.93 to 0.96) |

**The accent comes from the reference frames in the prompt and from nothing else.** Clean studio-quality references beat noisy real recordings, two sentences beat one and three, and Base models beat CustomVoice models: the shipped voices score 0.92 to 0.96 on 1.7B Base, 0.84 and 0.90 on 0.6B Base, 0.87 and 0.75 on 1.7B CustomVoice and 0.92 and 0.78 on 0.6B CustomVoice (`yating` and `chiahao`, 32 sentences each, standard error 0.01 to 0.04). A reference whose sentence ends in a particle (喔) makes the model start one clip in six with it.

**Readings.** A cloned Taiwanese voice still says 垃圾 as lājī and 星期 as xīngqī: readings come from the text. The model takes no phonemes, and pinyin in the text is read unreliably, but a word written with other characters is read as those characters. `resource/taiwan_readings.txt` lists such respellings (垃圾 as 勒色, 期 as 旗) and `chinese::taiwan_readings()` applies them for `zh-TW`, to the request text and to the reference transcript.

- Check a new entry with a phone recognizer (`facebook/wav2vec2-lv-60-espeak-cv-ft`): synthesize the word as written and respelled and compare. The rules that change vowels or consonants showed the intended change (垃圾, 血, 液, 攜, 蝸, 姊, 堤, 噸, 驟 and others); 咖哩 as 喀理 changed nothing and was removed. Two clips of the same text differ in a phone or two, so repeat before judging. The recognizer's tone digits are not reliable.
- Tone-only rules (期, 微, 究) rest on the replacement character having one reading. A pitch measurement on the last syllable of 14 words agreed with the intended tone for 7, disagreed for 3 and was unclear for 4, with four clips per word: not evidence either way.
- The respelled text did not cost intelligibility: character error 1.4% with the rules and 1.3% without on 12 sentences full of such words, most of it the recognizer writing 身份 for 身分.
- A replacement must be a common character with a single reading and must not itself be a key of the table (a test checks this).

**Traditional characters.** The models read Simplified text better. On 28 sentences written in Traditional characters, character error fell from 2.2% to 0.7% (reference voices, 1.7B Base), 3.9% to 0.5% (0.6B Base), 5.4% to 0.7% (reference voices on 1.7B CustomVoice) and 4.7% to 1.3% (presets) when the same text was given in Simplified characters, with the same accent scores. Characters that have no Simplified twin in common use were the trouble: 颱風 was read as a different word in every clip and once ran on for 164 seconds. `chinese::simplified()` therefore converts all Chinese text (`resource/traditional_to_simplified.txt`, from OpenCC's character and phrase tables). It is not applied to `auto`, because Japanese text shares characters.

**Scoring pitfalls.** The recognizer writes numbers as digits, 身份 for 身分 and 的 for 地; compare after normalizing numbers, and read the errors before blaming the model. The accent classifier is noisy on short clips: a voice's mean over 20 to 30 clips moves by 0.02 to 0.04 between runs.

---

## Audio Encoding: Multi-Format Output

The API server supports 6 output formats via `src/api/encode.rs`. Non-streaming responses can use any format; streaming always uses raw PCM.

### Format Details

| Format | Crate | Sample Rate | Encoding | Content-Type |
|--------|-------|-------------|----------|--------------|
| WAV | `hound` | Native (24 kHz) | 16-bit signed PCM | `audio/wav` |
| PCM | (built-in) | Native (24 kHz) | 16-bit signed LE, raw | `audio/pcm` |
| MP3 | `mp3lame-encoder` | Resampled to 44.1 kHz | 128 kbps CBR, MPEG-1 Layer III | `audio/mpeg` |
| FLAC | `flacenc` | Native (24 kHz) | 16-bit lossless | `audio/flac` |
| OGG Opus | `audiopus` + `ogg` | Resampled to 48 kHz | 20ms frames, RFC 7845 container | `audio/ogg` |

### Crate API Gotchas

- **mp3lame-encoder**: Use `MonoPcm(&pcm)` for mono input (not `InterleavedPcm`). Use `encode_to_vec()`/`flush_to_vec::<FlushNoGap>()` (not `encode()`/`flush()`). Bitrate enum is `Bitrate::Kbps128`.
- **flacenc**: Output must use `ByteSink` (not `Vec<u8>` — `BitRepr` is not implemented for `Vec`). Use `config.block_size` (not `config.block_sizes[0]`). `into_verified()` error is a tuple `(_enc, e)`.
- **audiopus**: Use `encode_float()` with `&[f32]` input (not `encode()` with `&[i16]`). Opus requires exactly 48 kHz input.
- **ogg**: Use `ogg::PacketWriter` (not `ogg::writing::PacketWriter`).
- **audiopus_sys**: Must use `features = ["static"]` in `Cargo.toml` to statically link libopus, avoiding system dependency on `libopus-dev`/`pkg-config`.

### Resampling

MP3 and Opus require specific sample rates (44.1 kHz and 48 kHz respectively). A simple linear interpolation resampler (`resample_linear`) in `encode.rs` handles this conversion from the native 24 kHz. This is separate from the `rubato`-based resampler in `audio.rs` which is used for reference audio preprocessing.

---

## Long Text Chunking

All three binaries and the API non-streaming path chunk long text at sentence boundaries (~400 chars per chunk) to avoid hitting the model's `max_codes=2048` limit (~170s of audio). Each chunk is generated independently and the resulting waveforms are concatenated.

- **`chunk_text(text, max_len)`** — Uniform sentence-level splitting for CLI and API full responses.
- **`chunk_text_streaming(text, first_max, rest_max)`** — Aggressive clause-level first chunk (≤60 chars) for low time-to-first-audio in streaming.
- Voice cloning chunks only the synthesis text; reference audio/embedding data is computed once and reused across all chunks.
- For short text that fits in a single chunk, behavior is unchanged (no overhead).

---

## Porting tch to MLX: Implementation Notes

### Architecture

The unified `Tensor` type in `src/tensor.rs` wraps either `tch::Tensor` or `MlxArray` behind `#[cfg(feature)]` gates. Neural network layers in `src/layers.rs` and model code in `src/inference.rs` are backend-agnostic.

### MLX-C FFI Gotchas

- **String parameters must never be null.** `mlx_fast_scaled_dot_product_attention` has a `mask_mode: *const c_char` param. Passing null causes a segfault. Always use a valid C string, even empty: `b"\0".as_ptr() as *const c_char`.
- **Verify FFI signatures against mlx-c headers.** Several bindings had wrong signatures:
  - `mlx_pad` — missing `mode: *const c_char` parameter between `val` and `stream` (use `"constant"`)
  - `mlx_gather` — `naxes`/`nslice_sizes` should be `usize` not `c_int`
  - `mlx_sort` — the actual C API function is `mlx_sort_axis` (has an extra `axis` param)
- **`mlx_optional_float`** is a struct with `float value` and `bool has_value`. Used by `mlx_fast_rope` for the base parameter.

### Conv Weight Format Translations

MLX convolutions expect different weight layouts than PyTorch:

| Operation | PyTorch layout | MLX layout | Transform |
|-----------|---------------|------------|-----------|
| conv1d | `[C_out, C_in, K]` | `[C_out, K, C_in]` | `transpose(1, 2)` |
| conv_transpose1d | `[C_in, C_out, K]` | `[C_out, K, C_in]` | `permute([1, 2, 0])` |

**Warning**: For conv_transpose1d, a simple `transpose(1, 2)` gives `[C_in, K, C_out]` which is WRONG. You must use `permute([1, 2, 0])`.

MLX convolutions use channels-last (`[N, L, C]`) vs PyTorch channels-first (`[N, C, L]`). Transpose input/output around every MLX conv call.

### RoPE (Rotary Position Embedding)

`mlx::fast::rope` uses **dim -2** as the sequence position dimension:
- Input `[batch, heads, seq, head_dim]`: dim -2 = seq — **correct**
- Input `[batch, seq, heads, head_dim]`: dim -2 = heads — **wrong**

### Safetensors Loading

`mlx_load_safetensors` must use a **CPU stream**. The Metal backend's `Load::eval_gpu` is not implemented. MLX auto-transfers arrays to GPU when they participate in GPU computations.

### STFT Output Shape

- MLX STFT returns `[n_frames, freq_bins]`
- PyTorch STFT returns `[freq_bins, n_frames]`
- Fix: `swapaxes(0, 1)` in the MLX tensor STFT wrapper

### Tensor API Behavioral Differences

| Operation | PyTorch | MLX | Fix |
|-----------|---------|-----|-----|
| `expand()` / `broadcast_to` | Accepts `-1` (keep dim) | Does not accept `-1` | Replace `-1` with actual dim size |
| Scalar extraction | `tensor.int64_value(&[i, j])` indexes directly | `item_i64()` only on scalar arrays | Slice first, then `item_i64()` |
| `multinomial` / `random_categorical` | Returns `[..., num_samples]` | Drops last dimension | `expand_dims(&result, &[-1])` after call |
| `topk` | Values largest first | Values in ascending order | Sort the negated input and take the first k (see `Tensor::topk`) |
| Errors | Tensor operations panic | mlx-c calls a handler that exits, then returns a status | Install a recording handler and panic on a non-zero status (`mlx/error.rs`) |

### Repetition Penalty

Both backends degenerate into infinite repetition with greedy decoding. Stochastic sampling escapes it.

Apply `repetition_penalty` (default 1.05 from `generation_config.json`):
- Positive logits: divide by penalty factor
- Negative logits: multiply by penalty factor

**History:** MLX used to get stuck far more often than tch, and this was blamed on numerical differences in the logits. The real cause was that MLX decoded greedily: `topk` returned its values in ascending order, the sampler read the maximum as the top-k threshold, and every other token was masked out. See lesson 14.

### Error Handling

mlx-c catches each C++ exception, calls a process-wide handler and returns a non-zero status. Its default handler calls `exit(-1)`. `mlx/error.rs` installs a handler that records the message per thread, and every wrapper in `ops.rs`, `array.rs` and `stream.rs` passes its status to `check()`, which panics with the message. This matches tch, whose tensor operations panic on error.

- Wrap every new status-returning FFI call in `check(unsafe { ... })`. An unchecked failure leaves an empty array that fails later with a misleading message.
- `default_stream()` installs the handler, so it is in place before any operation. Code that calls FFI without a stream (`io.rs`) installs it itself.
- The API server runs inference inside `spawn_blocking`. A panic there becomes HTTP 500 with the message (`task_error` in `routes.rs`), and `lock_models` recovers the poisoned lock so later requests still work.
- mlx-c appends ` at <file>:<line>` of its own wrapper source to each message. It is removed, because it is a build-machine path that would reach API clients.

### MLX Performance

Measured on an M4 Pro (64 GB), greedy decoding of 96 frames (7.7 s of audio), whole synthesis call:

| Precision | 0.6B | 1.7B |
|-----------|------|------|
| `fp32`, before this work (the old default) | 39.9 ms/frame, RTF 0.50 | 56.6 ms/frame, RTF 0.71 |
| `fp32` | 34.3 ms/frame, RTF 0.43 | 51.0 ms/frame, RTF 0.64 |
| `bf16` (`auto`, default now) | 21.3 ms/frame, RTF 0.27 | 29.7 ms/frame, RTF 0.37 |
| `int8` | 13.6 ms/frame, RTF 0.17 | 18.4 ms/frame, RTF 0.23 |

**Where the time goes.** One frame is one Talker step (28 layers) and 15 CodePredictor steps (5 layers each), each on a single position. A matrix product over one position reads the whole weight matrix, so decoding is limited by how many weight bytes pass through memory, about 210 GB/s on this GPU. Kernel launches and graph building are a small part. Check a planned optimization against that before writing it.

**What is in place**

- **BF16 by default on the GPU.** The checkpoints are BF16. FP32 doubled the bytes read.
- **INT8 weights (`--precision int8`).** MLX affine quantization, 8 bits in groups of 64 columns, through `mlx_quantized_matmul`. Halves the bytes again. Activations stay BF16.
- **Fused RMS norm.** `mlx_fast_rms_norm` computes in FP32 internally and writes the input type, so the layer and query/key norms run on BF16 directly without casts.
- **Sampling.** `random_categorical` takes logits (it adds Gumbel noise and takes the argmax), so no softmax or logarithm. The top-k threshold comes from `Tensor::kth_largest`.
- **Asynchronous evaluation.** The frame loop starts the Talker step with `Tensor::start`, builds the predictor graph from the pending code 0, starts it, and only then reads code 0 for the EOS check. The GPU never waits for graph building. The profiler turns this off (`Trace::runs_ahead`).
- **Vocoder.** Strided transposed convolutions as ordinary convolutions, channels-last storage throughout, Snake in one Metal kernel.
- **Memory.** See "MLX memory" below.

**Tried and rejected, with the measurement**

| Idea | Result |
|------|--------|
| `MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER`, `MLX_METAL_FAST_SYNCH` | No gain. Large buffers were 5 to 17% slower. |
| Preallocated KV cache with `mlx_slice_update` | Same speed as concatenating. |
| One matrix product for Q/K/V and for gate/up | Same speed, identical output. Three small products cost as much as one large one. |
| 4-bit weights | 22% faster than 8-bit, but word error rose from under 1% to 5-7%, with babble. |
| 6-bit weights | Passed the quality checks, 7% faster than 8-bit. Not adopted for that margin. |
| Newer MLX (0.33 instead of 0.30.6) | Replica of a predictor frame: 5% faster in BF16, 3% slower in INT8. |
| Attention from separate matrix products | Slower than `mlx_fast_scaled_dot_product_attention`. |
| SwiGLU as one custom kernel | No gain. |
| Top-k filter as one custom kernel (rank counting) | Same mask, slower than MLX's sort. |
| `mlx_set_wired_limit` | No change with free memory. |
| CodePredictor on the CPU stream | 4 to 17 times slower. |
| FP16 vocoder convolutions | 10% on the convolutions, about 1% overall, and it lowers waveform precision. |
| `mlx_compile` | Not built. Graph building measured 0.5 ms per frame and now overlaps GPU work; fusing elementwise operations gave nothing when tried by hand. |
| `mlx_clear_cache` after every decode | About 1% slower with a 1 GB cache. With the vocoder limit it costs 1 to 2 ms per request (0.3% on two-second clips) and would lower resting memory by 0.3 GB. |
| Vocoder in 12-frame segments | Held 0.4 GB at any length, but every pass has a fixed cost of about 6 ms and every boundary about 12 ms: the vocoder a third slower, the whole call 2 to 3%. Replaced by the memory limit with passes of up to 192 frames. |
| Vocoder memory limit under about 3 MB per frame of a pass | MLX stalls when the limit is below the few largest activations: 256 MB for 96 frames made the vocoder 7% slower, 136 MB for 24 frames 20%. |
| Reading a vocoder segment while the next one computes, under the limit | Vocoder 18% slower. Without the limit it made no difference at 96-frame segments. |
| All vocoder segments as one lazy graph under the limit | Vocoder 24% slower and 1.0 GB. |
| Waiting for each vocoder history tail (`eval`) instead of starting it | Segment decoding a third slower. |
| Starting each vocoder history tail on its own instead of once per batch | Same speed, a quarter more working memory (597 MB against 470 MB). |
| Buffer cache of 1 GB, 512 MB or 384 MB instead of 256 MB | Same speed. 1 GB holds 0.75 GB more. |
| Buffer cache of 128 MB | Same on clips up to 15 s, 1 to 2.5% slower on 48 s clips. |
| A 64 MB cache during the vocoder pass | Peak 0.3 GB lower, 0.2 to 0.4% slower. |

### Cloned speech

A request with a reference recording used to pay for the recording four times: the speaker encoder, the audio encoder, the Talker's pass over the prompt (which holds one position per reference frame), and a vocoder pass over reference and result together. Stage times on 1.7B for a recording of 5.6 / 15 / 23 / 47 s: audio encoder 24 / 62 / 93 / 192 ms, prompt pass 97 / 164 / 226 / 370 ms (41 ms for a preset), and a vocoder pass that decoded the recording's frames along with the result's.

Seconds of computing per second of audio through the API server, best of three, clips of about 5 / 10 / 27 s, 15 s recording:

| Model | Preset or no reference | Reference, release 0.3.0 | Reference voice now |
|-------|------------------------|--------------------------|---------------------|
| 1.7B CustomVoice `int8` | 0.240 / 0.238 / 0.237 | 0.335 / 0.288 / 0.262 | 0.266 / 0.255 / 0.249 |
| 1.7B Base `bf16` | 0.384 / 0.381 / 0.381 | 0.505 / 0.452 / 0.408 | 0.412 / 0.401 / 0.393 |
| 1.7B Base `int8` | 0.238 / 0.237 / 0.238 | 0.348 / 0.304 / 0.265 | 0.271 / 0.256 / 0.249 |
| 0.6B Base `bf16` | 0.279 / 0.275 / 0.275 | 0.370 / 0.333 / 0.299 | 0.292 / 0.286 / 0.284 |

On a 5 s clip a reference of 6 / 15 / 23 s costs 7 / 13 / 20% over a preset on 1.7B CustomVoice `int8`, against 20 / 39 / 64% in release 0.3.0. Preset speech is unchanged.

**What is in place**

- **Encoded references are kept** (`ReferenceVoice` in `routes.rs`): named voices for the life of the process, the last eight recordings from requests (`ref_audio`) by hash.
- **The vocoder resumes after the reference** (`reference_state`, `VocoderStream::prime`): see "Decoding continues the reference". Only the generated frames are decoded.
- **The audio encoder's convolutions run in segments under a memory limit** (`conv_stack_in_segments`, 75 positions, 384 MB). MLX scheduled the whole stack at once: 0.7 GB of working memory for a 5.6 s recording and 2.1 GB for 47 s. Now about 0.4 GB at any length, with identical codes; 1.5 ms slower for the 5.6 s recording and faster for longer ones.
- **The prompt pass runs under a memory limit** when the prompt has more than 128 positions (`PROMPT_LIMIT_POSITIONS`, 352 MB): peak working memory 0.36 GB instead of up to 0.72 GB, time within 0.7%.
- **The speaker encoder runs under a memory limit** (384 MB).

**What is left** is the prompt pass: 0.5 to 0.75 ms per reference frame, 0.15 s for a 15 s recording, plus attention over a longer cache in every step (about 0.5 ms per frame). The reference frames sit after the target text in the prompt, so their keys and values depend on the text and cannot be kept between requests. A shorter recording is the only lever, and one sentence gives a weaker accent than two.

**Tried and rejected**

| Idea | Result |
|------|--------|
| Vocoder state from the last 4 reference frames | Audio differs by up to 106 of 32768 in 2.6% of samples. 16 frames: 1 of 32768 in under 0.03%. |
| Encoder segments of 50 positions with a 256 MB limit | 0.27 to 0.31 GB instead of 0.39 to 0.42 GB, but 7% slower on a 5.6 s recording. |
| The official streaming prompt layout (text and reference interleaved) | It would let the reference's keys and values be cached. Runaway clips: character error 27% in one run of 48. |
| x-vector mode (speaker embedding only, no reference frames in the prompt) | As fast as a preset, but the accent is lost (0.45 against 0.75 and more). |

Memory with reference voices, whole process: highest footprint 3.6 GB on 1.7B CustomVoice `int8` (3.3 GB with presets only, 3.7 GB in release 0.3.0), 5.0 GB on 1.7B Base `bf16`, 3.7 GB on 1.7B Base `int8`, 3.0 GB on 0.6B Base `bf16`. An encoded reference holds about 10 MB for a 15 s recording, and at most eight request recordings are kept: over 56 requests with 14 different recordings `active_mb` stayed between 2513 and 2517 MB after every request and the footprint between 3027 and 3066 MB (1.7B Base `int8`). The first cloning request also loads the audio and speaker encoders (0.26 GB).

**Measuring a per-request cost through the API.** The API has no temperature setting, so every request is sampled and its clip has its own length. Send a dozen requests, fit time against audio duration, and compare the fits: with the 15 s recording kept, a request took 0.237 s per second of audio plus 0.163 s (residual 3 ms); with a new recording every time, 82 ms more. That 82 ms is the whole cost of encoding a reference. A single first-against-second request comparison gave 0.2 s, which was mostly the two clips differing in length.

### MLX memory

API server on an M4 Pro, whole process (`footprint`), over 200 to 300 requests of mixed kinds and lengths:

| Model | `bf16` | `int8` |
|-------|--------|--------|
| 0.6B CustomVoice | 2.4 GB at rest, 3.0 GB peak | 2.0 GB at rest, 2.8 GB peak |
| 1.7B CustomVoice | 4.4 GB at rest, 4.9 GB peak | 3.0 GB at rest, 3.8 GB peak |

The FP32 build before the speed work reached 49 GB in nine requests. Nearly all of the process is MLX buffers (`IOAccelerator (graphics)` in `footprint`); the Rust heap is about 150 MB.

**Where it goes.** Resting memory is the weights (1.7B: 3.6 GB in BF16, 2.2 GB in INT8, plus 0.2 GB for the audio encoder after the first voice cloning request), the buffer cache and about 0.15 GB of heap. The cache takes a freed buffer whenever it holds less than 256 MB, so it can reach 0.38 GB with one large vocoder buffer. Decoding speech adds 0.4 GB for clips up to eight seconds and up to 0.8 GB for longer ones; voice cloning adds 0.6 GB. The peak is the weights plus the cache plus one 192-frame pass, reached by any clip over 15 s.

**What keeps it there**

- **Buffer cache limit.** `mlx_set_cache_limit` at 256 MB before loading (`MLX_BUFFER_CACHE_BYTES`). MLX otherwise keeps every freed buffer, and requests of different lengths rarely reuse them: 5 GB to 25 GB in nine requests.
- **Memory limit during the vocoder.** MLX schedules a graph in milliseconds and allocates every result as it schedules, so the GPU's whole backlog is held at once: about 290 MB per second of audio, 1.8 GB at eight seconds, 4.2 GB at 48. `mlx_set_memory_limit` is a throttle for this, not a cap: above the limit `eval` waits for running work to complete and release its inputs, and the allocator evicts cached buffers first. Nothing fails when the limit is exceeded. `decode_in_segments` sets it to current use plus 64 MB plus 3 MB per frame of a pass (never less than for 96 frames) through `WorkingMemoryLimit`, and restores it on return. The limit cannot go below the few largest activations of a pass, which grow with its length, so clips over 192 frames (15.4 s) go through `VocoderStream` 192 frames at a time. Clips up to 192 frames are bit-identical to the unbounded pass; longer ones differ by one 16-bit step in up to 0.2% of samples.
- **Text table read from the file.** `TextTable` reads the rows a prompt needs from `model.safetensors` (622 MB not held, identical values). MLX loads tensors lazily, so the table's tensor is never evaluated. The model file must stay in place while the process runs.
- **Releasing sources during INT8 loading.** MLX keeps an evaluated tensor's data while anything refers to it. `Checkpoint::Releasing` drops each BF16 matrix once it is quantized: load peak 4.8 GB to 2.3 GB on 1.7B.

**These measures do not slow synthesis.** Whole synthesis call against the build before them (one unbounded vocoder pass, 1 GB cache), best of interleaved runs, difference in brackets:

| Audio produced | 0.6B `int8` | 0.6B `bf16` | 1.7B `int8` | 1.7B `bf16` |
|----------------|-------------|-------------|-------------|-------------|
| 2 s | 0.337 s (0.0%) | 0.514 s (−1.0%) | 0.468 s (+0.4%) | 0.733 s (0.0%) |
| 7.7 s | 1.308 s (−0.4%) | 2.041 s (−0.4%) | 1.766 s (−0.3%) | 2.851 s (−0.4%) |
| 15.4 s | 2.551 s (+0.2%) | 3.606 s (−0.3%) | 3.582 s (−0.1%) | 4.888 s (−0.1%) |
| 48 s | 8.645 s (+0.7%) | 13.175 s (+0.1%) | 11.460 s (+0.3%) | 18.316 s (+0.5%) |

Run-to-run variation is about 0.5%. Up to 192 frames there is one pass and no difference. Each further pass costs about 12 ms (a fixed 6 ms, 4 ms for the histories, the rest from the limit), 0.1 to 0.3% of the call: the 48 s case on 1.7B `int8` over 18 runs per build gave +0.3% best and +0.1% median, and the profiler puts all of it in the vocoder stage. A looser limit does not remove it and longer passes only trade it for memory (300-frame passes: 1.3 GB). Chunked synthesis (`--stream-chunks`, six chunks), time to first audio, frame streaming through the API and startup time are equal or faster too. The libtorch CPU backend is within 0.6% of `main` in FP32 and INT8 on both models.

**Checking for leaks**

- Start the server with `RUST_LOG=info,qwen3_tts_rs::api=debug`. Each request then logs `MLX memory active_mb=… cache_mb=… peak_mb=…`. `active_mb` after a request must return to the same value every time; it steps up once for lazily loaded weights (first request, first voice cloning request) and then stays.
- Send several hundred requests of mixed kinds and lengths and read `footprint <pid>` after each. The footprint settles within about 100 requests.
- `leaks <pid>` reports about 300,000 "leaks" on this process at any time. They are the tokenizer's vocabulary, which the tool cannot trace in a hardened process. Compare its `nodes malloced` line at two points instead: 384,901 blocks (43.9 MB) after 40 requests, 366,233 (41.0 MB) after 2,000.
- Result for this build, INT8, 2,000 requests per model: footprint 1,881 / 1,895 / 1,900 / 1,897 MB per 500 requests on 0.6B and 2,938 / 2,954 / 2,967 / 2,961 MB on 1.7B; `active_mb` identical after every request.
- `active_mb` is only steady because each synthesis call ends with `stream::synchronize()` (`decode_in_segments`, `stream_with_instruct`). Metal releases buffers from callbacks just after a result is read, and without the wait one streamed request in three logged a value up to 0.1 GB high. That is not a leak, but it hides one.
- The footprint rises by some 20 to 30 MB over the first thousand requests. That is the buffer cache filling with small buffers: each cached Metal buffer has about 1 KB of bookkeeping on the heap (`BufferCache::recycle_to_cache`, `ResidencySet::insert`, `AGXBuffer`). The cache's byte limit caps their number. To see what a growing heap holds, start the server with `MallocStackLogging=1` and compare `malloc_history <pid> -allBySize` at two points.

**How to measure**

- Use `cargo run --release --example benchmark -- <model> --frames 96 --runs 3 [--precision P] [--profile]`. Compare builds by interleaving runs and taking the best time; other load on the machine moves single runs by several percent.
- Measure at several clip lengths: `--frames 24` (2 s), `--frames 96` (8 s), `--frames 400` (15 s with the default text) and `--frames 600 --text <six sentences>` (48 s). A change can be free at one length and cost 2% at another; the vocoder limit and the cache size both behaved that way.
- Do not build or transcribe while timing.
- Greedy output is the first check for a change that should be exact: write WAV files with `--output` and compare bytes. BF16 and INT8 trajectories diverge from FP32 within a few frames, so a change that alters rounding needs the sampled check instead.
- Sampled check: synthesize a fixed set of sentences through the API server on both the 0.6B and 1.7B models, transcribe with a speech recognizer and compare word error, pitch per voice and speaker similarity with the build before. Two runs of about 35 requests give a word error of 0 to 1% for a healthy build.
- Rare failures need their own count. About 1 clip in 300 runs on into 20 seconds of murmur, most often a streamed text whose first chunk is a very short clause (up to 4 in 60 on 0.6B). This predates the speed work and occurs at the same rate in FP32, BF16 and INT8. One such clip in a small sample is not a regression; repeat the request 60 times per build and compare the counts.

### Debugging Tips

- Add debug prints comparing tch vs MLX outputs at each pipeline step to find divergence points
- When MLX generates forever (no EOS), check: (1) repetition penalty implemented? (2) is sampling really stochastic? Generate the same input twice; byte-identical audio means greedy decoding. (3) numerical differences in logits?
- Set `RUST_LOG=debug` to see the per-step progress lines of the library. The binaries only show warnings by default.
- Use `MlxArray::eval()` explicitly to inspect intermediate values
- Compare shapes aggressively — many bugs manifest as shape mismatches in matmul or broadcast

---

## Test Plan

### Prerequisites

```bash
# Python tools go in a virtual environment. Homebrew's Python and recent
# Linux distributions refuse `pip install` outside one.
python3 -m venv .venv
source .venv/bin/activate

# For tch backend
pip install torch==2.10.0
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=$(python3 -c "import torch; print(torch.__path__[0])")/lib:$LD_LIBRARY_PATH

# HuggingFace tools
pip install huggingface_hub transformers

# Download models and generate tokenizer.json
# (`hf` replaced `huggingface-cli`, which current huggingface_hub no longer installs)
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
python3 -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/Qwen3-TTS-12Hz-0.6B-CustomVoice', trust_remote_code=True)
tok.backend_tokenizer.save('models/Qwen3-TTS-12Hz-0.6B-CustomVoice/tokenizer.json')
"
```

### 1. Build Verification

- **1.1** `cargo build --release` — library + binaries (`tts`, `voice_clone`, `api_server`)
- **1.2** `cargo build --examples --release` — `test_weights` example
- **1.3** `cargo fmt --check` — no formatting issues
- **1.4** `cargo clippy --release --all-targets -- -D warnings` — no lint warnings. Run it for both backends; some code only compiles under one feature.

For the MLX backend add `--no-default-features --features mlx` to each command. If `xcode-select -p` points at the Command Line Tools, the Metal compiler is missing; set `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` for the build.

### 2. Unit Tests

`cargo test --release` — no model weights required.

Tests cover: core types (Language, Speaker, AudioInput), audio utilities (URL detection, base64 detection, normalization), configuration (defaults, serialization), tokenizer config, model params builder, Snake activation, vocoder config defaults, text chunking strategies, the `topk` ordering contract, the top-k threshold and sampling, host copies of strided tensors, the causal upsampling layer against its definition, voice and language lookup, the prompt prefix with and without a language, the language of a text by its script, loading a voices folder (recordings per language, default voice, preset precedence, OpenAI names), rejecting an unknown voice when the server has reference voices, Chinese text rewriting (Taiwan readings, Traditional to Simplified, and both tables), the audio encoder's convolution stack in segments against one pass, decoding WAV with any number of channels and rejecting what is not audio, a request's reference recording in each field spelling, base64 with and without padding or a `data:` URL, the length limits and level of a reference recording, `voice` as a name or an object, every response format decoding back to the audio that went in (FLAC and WAV sample for sample), lock recovery after a panicking request, and (MLX only) error reporting, the working-memory limit guard, the 8-bit linear layer, releasing quantized matrices from the checkpoint, and reading text table rows from a safetensors file.

Run the unit tests under both backends. Tests that create tensors must call `Device::select("cpu")` first, because MLX has no device until one is selected.

`.cargo/config.toml` sets `RUST_TEST_THREADS=1`. MLX 0.30 crashes (SIGSEGV) when several threads evaluate arrays at once, and parallel unit tests hit that in about one run in five. The API server is not affected: it runs one request at a time behind its model lock. Library users must not run MLX inference from two threads at once.

### 3. Integration Tests (Require Model Weights)

| Test | Model | Command | Pass Criteria |
|------|-------|---------|---------------|
| 3.1 Weight loading | 0.6B CustomVoice | `test_weights <model>` | Prints tensor info, "completed successfully" |
| 3.2 English TTS | 0.6B CustomVoice | `tts <model> "Hello!" Vivian english` | Valid WAV at 24kHz, duration > 0s |
| 3.3 Chinese TTS | 0.6B CustomVoice | `tts <model> "你好！" Vivian chinese` | Valid WAV at 24kHz |
| 3.4 Alternate speaker | 0.6B CustomVoice | `tts <model> "..." Ryan english` | Valid WAV (also used as reference for 3.5) |
| 3.5 Voice clone CLI | 0.6B Base | `voice_clone <model> ref.wav "..." english "ref text"` | ICL mode, valid WAV |
| 3.6 Voice clone API | 0.6B CustomVoice | `curl -d @clone_request.json` | HTTP 200, valid WAV, works without speaker encoder |
| 3.6b Voice clone API (1.7B) | 1.7B CustomVoice | `curl -d @clone_request.json` | HTTP 200, valid WAV, server still answers `/health` afterwards. Not in the integration workflow; run it by hand |
| 3.7 Instruction (urgent) | 1.7B CustomVoice | `tts <model> "..." Vivian english "Speak urgently"` | Valid WAV with urgent style |
| 3.8 Instruction (happy) | 1.7B CustomVoice | `tts <model> "..." Vivian english "Speak happily"` | Valid WAV with happy style |
| 3.9 Reference voice API | 1.7B Base, and a CustomVoice model | `api_server <model> --voices voices`, then `curl -d '{"input":"颱風過後，星期五再清理垃圾。","voice":"yating"}'` and `curl /v1/voices` | HTTP 200, valid WAV, the list names `yating`, `chiahao`, `kaman` and `chunkit`. `"voice":"yatin"` returns HTTP 400 on a Base model. Not in the integration workflow; run it by hand |
| 3.9b Regular voices | 1.7B Base and 0.6B Base | Same server: `"voice":"vivian"` with English text, then with Chinese text, `"voice":"alloy"`, `"voice":"onyx"`, and `tts <model> "Hello" serena --voices voices` | HTTP 200 and valid WAVs without a `language` in the request. `RUST_LOG=info,qwen3_tts_rs::api=debug` logs the language chosen for each chunk. `/v1/voices` lists eight reference voices with `languages` and `"default":"serena"`. On a CustomVoice model the four names are listed as presets |
| 3.10 Taiwanese voice CLI | 1.7B Base | `voice_clone <model> voices/yating.wav "..." zh-TW "$(cat voices/yating.txt)"` | Valid WAV |

### 4. API Server Tests (in CI integration workflow)

The integration CI starts the API server once and runs 5 tests:

1. **Preset voice, non-streaming WAV** — `POST /v1/audio/speech` with `voice: "alloy"`, `response_format: "wav"`
2. **Preset voice, non-streaming MP3** — same with `response_format: "mp3"`
3. **Preset voice, streaming PCM** — same with `stream: true`, `response_format: "pcm"`
4. **Voice clone (ICL), non-streaming WAV** — includes `audio_sample` (base64) and `audio_sample_text`
5. **Voice clone (ICL), streaming PCM** — same with `stream: true`

Voice clone requests use `curl -d @clone_request.json` (file-based payload) to avoid shell argument length limits with base64-encoded audio.

`tests/api_e2e.rs` covers far more of the API than these five and runs locally on either backend: `cargo test --release --test api_e2e -- --ignored --nocapture`. Run it on a Base and a CustomVoice model after any change to the request types or the route handlers; a CustomVoice model takes the branches for presets and for cloning without a speaker encoder. It needs about a minute per model on the MLX GPU.

### 5. Platform Matrix

| Platform | Runner | Backend | Notes |
|----------|--------|---------|-------|
| Linux x86_64 | `ubuntu-latest` | tch (libtorch) | Primary CI target |
| Linux ARM64 | `ubuntu-24.04-arm` | tch (libtorch) | ARM server target |
| macOS ARM64 | `macos-latest` | MLX (Metal GPU) | Apple Silicon target |

### 6. CI Structure

All three workflows are manual (`workflow_dispatch`). Nothing runs automatically on push or pull request, so run the build and unit tests locally before merging.

- **`.github/workflows/ci.yml`** — Build-only. Compiles library + binaries + examples on all 3 platforms. No model downloads or inference.
- **`.github/workflows/integration.yml`** — Full integration tests. Downloads models, generates tokenizer, runs all integration tests including API server tests (WAV, MP3, streaming PCM, voice clone).
- **`.github/workflows/release.yml`** — Release packaging. Takes the release tag as an input and uploads assets to that existing release. Builds for 5 targets (Linux x86_64, x86_64 CUDA, ARM64, ARM64 CUDA, macOS ARM64). Packages `tts`, `voice_clone`, `api_server` binaries with pre-generated tokenizers and platform-specific runtime (libtorch or MLX metallib).

---

## Lessons Learned

1. **tch Tensor is not Send+Sync.** Raw C pointers in `tch::Tensor` prevent crossing thread boundaries. Store embeddings as `Vec<f32>` and reconstruct tensors inside `spawn_blocking` closures.

2. **Shell argument limits.** Base64-encoded audio can exceed OS argument length limits. Write payloads to JSON files and use `curl -d @file.json` in CI.

3. **ICL-only voice cloning simplifies the architecture.** Rather than maintaining separate x-vector-only and ICL code paths, using ICL universally with a zero-embedding fallback when the speaker encoder is absent keeps the code clean and works with all model variants.

4. **Keep the repetition penalty.** Greedy decoding loops on both backends, and the penalty helps the sampler leave a loop. (This lesson originally blamed MLX's repetition loops on numerical differences. See lesson 14 for the actual cause.)

5. **First-chunk-fast streaming.** Splitting the first text chunk at clause boundaries (≤60 chars) rather than sentence boundaries dramatically reduces time-to-first-audio in the streaming API.

6. **Verify FFI signatures at the source.** Auto-generated or hand-written FFI bindings often have subtle mismatches (wrong types, missing parameters). Always check against the C header files.

7. **WAV format consistency matters.** `write_wav_bytes` (API server) originally used 32-bit float WAV while `write_wav_file` (CLI) used 16-bit signed integer. Many audio players handle 32-bit float WAV differently, causing quieter or broken playback. Both paths must use the same 16-bit PCM format with `[-1, 1]` clamping.

8. **Audio encoding crate APIs are poorly documented.** `mp3lame-encoder`, `flacenc`, and `audiopus` have minimal docs and non-obvious APIs (e.g., `MonoPcm` vs `InterleavedPcm`, `ByteSink` vs `Vec<u8>`, `encode_float` vs `encode`). The reference implementations in `voxtral_tts_rs` and `kitten_tts_rs` were essential for getting working code.

9. **Static linking for Opus avoids CI headaches.** Using `audiopus_sys = { features = ["static"] }` statically compiles libopus from source, eliminating the need for `libopus-dev` or `pkg-config` on build machines. All audio encoding is pure Rust with no system dependencies.

10. **MP3 requires MPEG-1 standard sample rates.** The model outputs 24 kHz audio, but MPEG-1 Layer III only supports 32/44.1/48 kHz. Resampling to 44.1 kHz before encoding is mandatory for maximum player compatibility.

11. **Long text chunking must be consistent across all paths.** CLI binaries, API non-streaming, and API streaming all need chunking to avoid `max_codes` truncation. The streaming path already had it; adding it to the other three paths required careful reuse of the same `chunk_text` infrastructure.

12. **mlx-c's default error handler ends the process.** It prints the message and calls `exit(-1)`. The wrappers used to ignore status codes, so on the API server one bad tensor shape, or an empty reference recording, took down the whole server. `mlx/error.rs` now records the message and the wrappers panic, which the server turns into HTTP 500. Every new FFI call must go through `check()`.

13. **Serde defaults can hide a missing config section.** `speaker_encoder_config.enc_dim` deserializes to 1024 when the section is absent. The zero-embedding fallback used it and worked on 0.6B only by coincidence; on 1.7B CustomVoice it produced a 1024 wide embedding for a 2048 wide Talker and crashed the server on every voice cloning request.

14. **Check that sampling is random.** MLX's `topk` returns values in ascending order and PyTorch's in descending order. The sampler read index `k - 1` as the k-th largest logit, which on MLX was the maximum, so MLX silently decoded greedily and `temperature` and `top_k` did nothing. The symptom was byte-identical audio for the same input on every run. When wrapping a backend operation, pin its ordering and shape contract with a test that runs on both backends.

15. **A poisoned lock outlives the request that caused it.** The models sit behind one `std::sync::Mutex`. A panic while it is held poisons it, and `lock().map_err(..)` then fails every later request until restart. Generation only reads the models, so recovering the guard is safe.

16. **Fallback IDs hide typos.** An unknown speaker or language used to map to codec ID 0, so a misspelled name returned audio in an unintended voice or language setting. Models that list voices or languages now reject other names (HTTP 400 in the API). Models without such a table still use ID 0. `auto` was ID 0 in the language slot until lesson 33.

17. **Find the bottleneck before optimizing MLX code.** Single-position decoding is limited by weight bytes, not by kernel launches or graph building. Merging projections, fusing activations and preallocating the KV cache each removed kernels and gained nothing. Halving the bytes (BF16 instead of FP32, then INT8) gained 1.6 times each. The largest gain needed no new code: the default precision converted BF16 checkpoints to FP32.

18. **A strided transposed convolution in MLX multiplies mostly zeros.** It inserts zeros between inputs and runs the full kernel. When the kernel length is a multiple of the stride, write it as an ordinary convolution that produces all output phases, then reshape (`Polyphase` in `vocoder.rs`). The four upsampling layers went from 112 ms to 17 ms.

19. **Reading a value forces the whole pending graph.** With MLX every host read (`int64_value`, `to_vec_*`) is a synchronization point, and the GPU idles while the next graph is built. Start work with `Tensor::start` before building what follows, and read last.

20. **Lower precision needs a quality gate that can fail.** The check that passed BF16 and 8-bit weights rejected 4-bit weights clearly (word error 5-7%, voices drifting). Run it on both model sizes: the same change can pass on one and fail on the other.

21. **Measure server memory over requests that differ.** Two identical short requests showed 7 GB. A long sentence, a stream and a voice clone took the same server to 25 GB, because MLX's buffer cache only reuses buffers of matching size. Measure after a mix of request kinds and lengths, and look at whether the figure is still rising.

22. **A test that crashes one run in five still passes most of the time.** MLX's CPU backend is not safe to evaluate from several threads, and each added tensor test raised the odds of a parallel test run crashing (1 in 100 before, 1 in 5 after). Run a test suite repeatedly after adding tests that share a native library.

23. **In MLX, memory follows references and laziness.** An evaluated array keeps its data while any handle refers to it, so a checkpoint map held during conversion doubles the model. A lazy graph keeps every intermediate until it is evaluated, so one pass over a long input holds all of them at once. And an array that is never evaluated costs nothing, which is why a table can stay in the map as long as its rows are read another way. Read `mlx_get_active_memory` and `mlx_get_peak_memory` around a stage to see which of these applies.

24. **Report a cost only after trying to remove it.** The first memory fix decoded speech in 12-frame segments and was 2 to 3% slower. That was measured and written down as the price. The price was not needed: the memory came from MLX scheduling far ahead of the GPU, and its memory limit holds scheduling back at no cost. When a fix for one resource costs another, find out what the cost is made of (here a fixed 6 ms per pass and 12 ms per boundary) before accepting it.

25. **Do not hard-code Cargo's build directory.** The release workflow and `deploy/create.sh` copied `mlx.metallib` from `target/release/build/qwen3-tts-rs-<hash>/out/lib/`. Cargo 1.101 writes to `target/release/build/qwen3-tts-rs/<hash>/out/lib/`, so the macOS release build compiled and then failed at packaging. Both now look in both places. The workflows delete `Cargo.lock` and install the latest stable Rust, so they meet toolchain changes before a local build does: run the release workflow on a pre-release first, and promote the release once all five assets are there.

26. **An accent is cloned from audio, not requested in text.** Traditional characters, a `zh-TW` tag and style instructions left the presets with a Mainland accent. A two-sentence reference recording of a Taiwanese voice gave speech that an accent classifier scored 0.95, against 0.98 for real Taiwanese speech and 0.13 to 0.39 for the presets. When a quality is in the training audio but not in the text interface, put an example of it in the prompt.

27. **Compare a port's prompt with the reference implementation token by token.** The cloning prompt had one extra `codec_bos` after the reference frames. Nothing failed and the clones sounded like the speaker, so it went unnoticed until an accent classifier scored the same recordings 0.06 to 0.16 higher with the official layout.

28. **Give the model the script it was trained on.** Traditional characters without a common Simplified twin were misread or started runaway clips, on every model and voice. Converting the text cut character errors by a factor of three to eight. Look at which words the errors fall on before tuning sampling or prompts.

29. **Read the errors before trusting an error rate.** A 5 to 11% character error rate was mostly the recognizer writing numbers as digits. After normalizing, the real rate was 2 to 3%, and reading those errors pointed at the Traditional characters of lesson 28.

30. **Cache what a reference costs, at every stage.** A cloned request paid for the audio encoder, the speaker encoder and a vocoder pass over the whole reference, every time. Keeping the encoded reference and the vocoder's state after it left only the prompt pass, and a 23 s reference went from 64% slower than a preset to 20% slower on a 5 s clip. The vocoder state needs only the last 16 frames of the reference for its convolutions; measure how much past a causal layer really uses before replaying all of it.

31. **A check that cannot fail in one direction is not a check.** The pitch measurement for tone-only respellings agreed with the intended tone for half the words, with four clips per word. That was reported as unverified instead of as support. The phone recognizer, which did show clear changes for vowels and consonants, carried only those rules.

32. **A cloned voice brings its recording's language habits along.** A Mandarin recording gave English a Chinese accent and a voice further from the speaker (similarity 0.88 against 0.96); joining an English and a Chinese recording did not fix it. The fix was a recording per language and choosing by the language of the text. When a voice must work in two languages, test each with the recording of the other before settling on one recording.

33. **Read how the reference implementation spells "none".** `auto` was implemented as language ID 0 in the language slot. The official code leaves the slot out and uses a different opening token (`codec_nothink_id`). Nothing failed, because ID 0 is a valid embedding row. Cantonese depends on the real thing.

34. **Select recordings by what they produce.** Candidate recordings of one preset, all transcribed exactly and all with high quality scores, gave clones with similarity 0.86 to 0.99. Only synthesizing test sentences from each candidate told them apart.

35. **Let the model clean its own reference.** Noisy recordings make poor references (run-on clips), and good open recordings are rare. The model's continuation of a noisy clip is clean, keeps the voice and the language, and works as a reference as well as a studio recording once takes with an exact transcript are selected. The preset recordings of the regular voices and the Cantonese voices were both made this way.

36. **Check a dataset's card, not its license tag.** The Cantonese studio corpus is tagged Apache-2.0 and its card says CC BY-NC-ND 4.0. The recordings were used for measurement and not shipped.

37. **Name request fields after what clients already send.** The server had its own names for a reference recording (`audio_sample`, `audio_sample_text`). The Qwen3-TTS Python API, vLLM-Omni and several others use `ref_audio` and `ref_text`. Accepting the common spellings costs a few lines in one function (`SpeechRequest::reference`), and the old names keep working.

38. **Test compatibility with the other side's client.** Requests written by hand passed while the OpenAI SDK's own shapes failed: `voice` as an object, the newer voice names, `instructions` with a voice that cannot follow it, an empty API key. An end-to-end test should send what the real client sends.

39. **A header a lenient player accepts is not a valid header.** The FLAC responses stated the short last block as the stream's minimum block size (`flacenc` counts it; the format excludes it). ffmpeg played the files. A decoder that goes by the header (symphonia) took the stream for variable block size and rejected every frame. It was found only when the server's own output was fed back as a reference recording. Decode what you encode in a test, with a strict decoder.

40. **Framework defaults are limits nobody chose.** axum refuses JSON bodies over 2 MB. A request with a reference recording passes that with eleven seconds of 48 kHz stereo. Check each default against the largest input the feature invites, and test with it.

41. **A voice copy depends on the recording's level.** The model continues the recording as it is. A quiet one gave quiet output and a worse copy, with no error and correct words, so only a similarity score showed it. Normalize what clients send; do not assume it was prepared like the shipped voices.
