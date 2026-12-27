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

The release workflow also packages tokenizers for `Qwen3-TTS-12Hz-1.7B-Base` and `Qwen3-TTS-12Hz-1.7B-VoiceDesign`. Neither is covered by the integration tests.

Available speakers: `serena`, `vivian`, `uncle_fu`, `ryan`, `aiden`, `ono_anna`, `sohee`, `eric`, `dylan`.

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
| `deploy/` | Self-contained server folder for Apple Silicon. `create.sh` builds the MLX backend and assembles binaries, `mlx.metallib`, one model, `start.sh`/`stop.sh`/`status.sh`, `settings.sh`, `server.env` and a README made from `README.template.md`. |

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

### `src/tokenizer.rs`

Wraps HuggingFace `tokenizers` crate. Loads `tokenizer.json`, handles special token IDs (`<|audio_bos|>`, `<|audio_eos|>`, `<|text_eos|>`, codec tokens), and formats chat-template prompts for different generation modes.

### `src/model.rs`

High-level model API (`Qwen3TTSModel`). Provides `generate_custom_voice()`, `generate_voice_clone()`, and `generate_voice_design()` methods. Also contains `GenerationParams` builder and text formatting logic.

### `src/inference.rs`

Core inference engine (`TTSInference`). Loads transformer weights from safetensors, implements autoregressive token generation with KV cache, top-k/temperature sampling, and codec token extraction. Provides `generate_with_params()`, `generate_with_instruct()`, `generate_with_xvector()`, and `generate_with_icl()`. The two voice cloning entry points return an error when the speaker embedding length differs from the Talker hidden size. Speaker and language names resolve through `lookup_id()`, which rejects a name the model does not list; `validate_voice()` and `validate_language()` expose that check. Diagnostics go through `tracing` (debug level), not stdout.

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

`src/vocoder/stream.rs` keeps the per-utterance state (`VocoderStream`) that lets the causal decoder emit audio batch by batch for frame streaming.

On MLX the vocoder layers keep their data channels-last behind a transposed view, compute upsampling as an ordinary convolution (`Polyphase`) and run the Snake activation as one custom Metal kernel. Whole utterances are decoded through `VocoderStream` in 12-frame segments (`decode_in_segments` in `inference.rs`) to bound working memory. See "MLX Performance" below.

### `src/audio.rs`

Audio I/O and processing utilities. WAV file reading/writing (via `hound`), resampling (via `rubato`), base64 decoding, URL detection, peak normalization, and `AudioInput` parsing.

`src/audio/analysis.rs` provides `SpeechMetrics`: timing, level and approximate pitch measured on mono 24 kHz samples. Used for `prosody_reference` and the quality example.

### `src/audio_encoder.rs`

Speech tokenizer that encodes reference audio into codec tokens for ICL voice cloning. Loads from `speech_tokenizer/model.safetensors`. Uses a VQ-VAE-style encoder with residual vector quantization.

### `src/speaker_encoder.rs`

ECAPA-TDNN speaker encoder that extracts x-vector speaker embeddings from reference audio. Used in voice cloning to condition generation on speaker identity. Only present in Base model variants.

### `src/api/` — OpenAI-Compatible REST API

| File | Description |
|------|-------------|
| `mod.rs` | Module declaration. |
| `types.rs` | Request/response types: `SpeechRequest`, `SseAudioDelta`, `SseAudioDone`, `ApiError`, `HealthResponse`, `ModelsResponse`. Maps OpenAI voice names (alloy→serena, echo→ryan, etc.) to Qwen3 speakers. |
| `routes.rs` | Axum route handlers. `POST /v1/audio/speech` dispatches to `speech_full` (returns complete audio in any format) or `speech_stream` (SSE with base64 PCM chunks; `stream_frames` sends PCM every N codec frames). Voice cloning always uses ICL mode. `CloneData` stores speaker embedding as `Vec<f32>` for thread safety. `zero_speaker_embedding()` supplies the stand-in embedding for models without a speaker encoder. Rejects unknown voices and languages and empty reference audio with HTTP 400. `lock_models()` and `task_error()` keep the server usable after a request panics. Logs one info line per request and one on completion. |
| `encode.rs` | Audio encoding for multiple output formats. `encode_audio()` dispatches to format-specific encoders: WAV (via `write_wav_bytes`), raw PCM (16-bit LE), MP3 (128 kbps CBR, resampled to 44.1 kHz), FLAC (lossless 16-bit), OGG Opus (resampled to 48 kHz, 20ms frames, RFC 7845 headers). |
| `chunking.rs` | Text chunking. `chunk_text_streaming()` splits aggressively at clause boundaries (≤60 chars) for first chunk, then sentence boundaries for rest. `chunk_text()` convenience wrapper uses uniform sentence-level splitting for non-streaming paths (CLI and API full responses). |
| `prosody.rs` | `Prosody` options shared by the `tts` CLI and the API: `expressive` (a delivery instruction per sentence, 1.7B CustomVoice only) and `max_pause_ms` (shortens long pauses). Turns text into `Utterance { text, instruction }` items. |
| `narration.rs` | `Narration` options shared by the `tts` CLI and the API: `emotions`, `emphasis`, `pace`, and measurements from a `prosody_reference` WAV. Converts them into style instructions per paragraph. |

### `src/bin/` — Binary Targets

| File | Description |
|------|-------------|
| `tts.rs` | CLI for preset-voice speech generation. Args: `<model_path> [text] [speaker] [language] [instruction]`, plus `--output`, `--expressive`, `--max-pause-ms`, `--emotion`, `--emphasis`, `--pace`, `--prosody-reference`. Chunks long text at sentence boundaries (~400 chars), generates per chunk, concatenates waveforms. |
| `voice_clone.rs` | CLI for voice cloning. Args: `<model_path> <reference.wav> [text] [language] [reference_transcript]`. Uses ICL mode when the transcript is given and x-vector-only mode otherwise. Requires the speaker encoder, so it needs a Base model. Chunks synthesis text (not reference text), reuses pre-computed reference data across chunks. Writes `output_voice_clone.wav`. |
| `api_server.rs` | Axum HTTP server. Loads model, optional speaker encoder, optional audio encoder. Serves `/health`, `/v1/models`, `/v1/audio/speech`. Options: `--host`, `--port`. No authentication. |

All three binaries accept `--device` and `--precision`.

### `src/backend/` — MLX Backend (only compiled with `--features mlx`)

| File | Description |
|------|-------------|
| `mod.rs` | Backend module root. |
| `mlx/ffi.rs` | Raw `extern "C"` FFI bindings to the mlx-c library. |
| `mlx/error.rs` | Replaces mlx-c's error handler, which exits the process, with one that records the message. `check()` turns a failed call into a Rust panic carrying that message. |
| `mlx/array.rs` | `MlxArray` type with RAII (Drop), Clone, creation helpers, metadata accessors, and eval. |
| `mlx/ops.rs` | Safe Rust wrappers around FFI operations (matmul, conv, softmax, etc.). |
| `mlx/stream.rs` | Default Metal/CPU stream management and MLX initialization. Also the buffer cache limit and MLX's memory counters (`memory_use`). |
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

All are `#[ignore]` and need `models/Qwen3-TTS-12Hz-1.7B-CustomVoice`. Run with `cargo test --release --test <name> -- --ignored`.

| File | Description |
|------|-------------|
| `expressive.rs` | End-to-end preset speech through the API handler (WAV and stream) on CPU. tch backend only. `QWEN3_TTS_TEST_PRECISION` selects `fp16`, `bf16` or `int8`. |
| `incremental.rs` | Time to first audio and greedy waveform parity for frame streaming on CPU. tch backend only. |
| `profile.rs` | Checks that profiling preserves greedy audio and counts actual steps. `QWEN3_TTS_TEST_DEVICE` selects `cuda:0` or `metal`. |

### `skills/`

Agent skill packaging (`SKILL.md`, `install.md`, `bootstrap.sh`) for using the released binaries from an AI agent.

---

## Voice Cloning: ICL Architecture

The API server always clones with **ICL (In-Context Learning)** mode:

1. The **audio encoder** (`speech_tokenizer/model.safetensors`) encodes reference audio into codec tokens
2. The reference text transcript is tokenized alongside the codec tokens
3. The transformer generates target speech conditioned on both the reference audio and text
4. `audio_sample_text` (reference transcript) is **required** for all API voice cloning requests

When the speaker encoder is available (Base models), it extracts an x-vector embedding from the reference audio. When absent (CustomVoice models), the API server uses a **zero embedding** as a fallback. This allows API voice cloning to work with any model that has an audio encoder.

**The zero embedding must have the Talker hidden size** (`talker_config.hidden_size`: 1024 for 0.6B, 2048 for 1.7B), because the Talker concatenates it with its codec embeddings. Do not size it from `speaker_encoder_config.enc_dim`: CustomVoice configs have no `speaker_encoder_config` section, so that field is only a 1024 default and is wrong for 1.7B. `generate_with_icl()` and `generate_with_xvector()` reject an embedding of any other length with an error.

**The `voice_clone` CLI differs from the API.** It always loads the speaker encoder and fails without one, so it needs a Base model. It uses ICL mode when a reference transcript is given and x-vector-only mode otherwise.

**API server note:** `CloneData` stores speaker embeddings as `Vec<f32>` instead of `Tensor` because tch's raw C pointers are not `Send + Sync`, which is required by `tokio::task::spawn_blocking`. The tensor is reconstructed via `Tensor::from_slice_f32()` inside the blocking task.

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
| `bf16` (`auto`, default now) | 22.0 ms/frame, RTF 0.27 | 30.3 ms/frame, RTF 0.38 |
| `int8` | 14.1 ms/frame, RTF 0.18 | 19.1 ms/frame, RTF 0.24 |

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
| `mlx_clear_cache` after every decode | About 1% slower. The cache limit bounds memory without that cost. |
| Whole-utterance vocoder pass | 45 ms faster per 8 s of audio than 12-frame segments, but holds 1.8 GB of intermediates. Segments hold 0.4 GB. |
| Waiting for each vocoder history tail (`eval`) instead of starting it | Segment decoding a third slower. Working memory 0.2 GB instead of 0.4 GB. |
| Buffer cache of 1 GB, 64 MB or none instead of 256 MB | Same speed within 2%. 1 GB holds 0.75 GB more. |

### MLX memory

API server on an M4 Pro, whole process (`footprint`), over 200 to 300 requests of mixed kinds and lengths:

| Model | `bf16` | `int8` |
|-------|--------|--------|
| 0.6B CustomVoice | 2.4 GB at rest, 3.0 GB peak | 1.9 GB at rest, 2.4 GB peak |
| 1.7B CustomVoice | 4.3 GB at rest, 4.8 GB peak | 2.9 GB at rest, 3.5 GB peak |

The FP32 build before the speed work reached 49 GB in nine requests. Nearly all of the process is MLX buffers (`IOAccelerator (graphics)` in `footprint`); the Rust heap is about 150 MB.

**Where it goes.** Resting memory is the weights (1.7B: 3.6 GB in BF16, 2.2 GB in INT8, plus 0.2 GB for the audio encoder after the first voice cloning request), the buffer cache (up to 256 MB) and about 0.15 GB of heap. A request adds 0.4 GB of working buffers, 0.6 GB for voice cloning.

**What keeps it there**

- **Buffer cache limit.** `mlx_set_cache_limit` at 256 MB before loading (`MLX_BUFFER_CACHE_BYTES`). MLX otherwise keeps every freed buffer, and requests of different lengths rarely reuse them: 5 GB to 25 GB in nine requests.
- **Segmented vocoder.** One lazy pass over an utterance keeps about 290 MB of intermediates per second of audio alive, 1.8 GB from six seconds on and more for long clips. `decode_in_segments` runs the causal decoder 12 frames at a time and reads each segment while the next computes. Output differs by at most one 16-bit step in 0.14% of samples.
- **Text table read from the file.** `TextTable` reads the rows a prompt needs from `model.safetensors` (622 MB not held, identical values). MLX loads tensors lazily, so the table's tensor is never evaluated. The model file must stay in place while the process runs.
- **Releasing sources during INT8 loading.** MLX keeps an evaluated tensor's data while anything refers to it. `Checkpoint::Releasing` drops each BF16 matrix once it is quantized: load peak 4.8 GB to 2.3 GB on 1.7B.

Together these cost 1.4 to 3.1% of decoding speed (about 45 ms per 8 s of audio, nearly all of it the segmented vocoder). The speed table above includes it.

**Checking for leaks**

- Start the server with `RUST_LOG=info,qwen3_tts_rs::api=debug`. Each request then logs `MLX memory active_mb=… cache_mb=… peak_mb=…`. `active_mb` after a request must return to the same value every time; it steps up once for lazily loaded weights (first request, first voice cloning request) and then stays.
- Send several hundred requests of mixed kinds and lengths and read `footprint <pid>` after each. The footprint settles within about 100 requests.
- `leaks <pid>` reports about 300,000 "leaks" on this process at any time. They are the tokenizer's vocabulary, which the tool cannot trace in a hardened process. Compare its `nodes malloced` line at two points instead: 369,662 blocks (43.7 MB) after 40 requests, 370,023 (43.8 MB) after 400.
- Result for this build, INT8, 2,000 requests per model: footprint 1,819 / 1,833 / 1,836 / 1,838 MB per 500 requests on 0.6B and 2,868 / 2,884 / 2,905 / 2,908 MB on 1.7B; `active_mb` identical after every request; GPU buffers constant.
- The footprint rises by some 40 MB over the first thousand requests. That is the buffer cache filling with small buffers: each cached Metal buffer has about 1 KB of bookkeeping on the heap (`BufferCache::recycle_to_cache`, `ResidencySet::insert`, `AGXBuffer`). The cache's byte limit caps their number. To see what a growing heap holds, start the server with `MallocStackLogging=1` and compare `malloc_history <pid> -allBySize` at two points.

**How to measure**

- Use `cargo run --release --example benchmark -- <model> --frames 96 --runs 3 [--precision P] [--profile]`. Compare builds by interleaving runs and taking the best time; other load on the machine moves single runs by several percent.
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
# For tch backend
pip install torch==2.10.0
export LIBTORCH_USE_PYTORCH=1
export LD_LIBRARY_PATH=$(python3 -c "import torch; print(torch.__path__[0])")/lib:$LD_LIBRARY_PATH

# HuggingFace tools
pip install huggingface_hub transformers

# Download models and generate tokenizer.json
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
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

Tests cover: core types (Language, Speaker, AudioInput), audio utilities (URL detection, base64 detection, normalization), configuration (defaults, serialization), tokenizer config, model params builder, Snake activation, vocoder config defaults, text chunking strategies, the `topk` ordering contract, the top-k threshold and sampling, host copies of strided tensors, the causal upsampling layer against its definition, voice and language lookup, lock recovery after a panicking request, and (MLX only) error reporting, the 8-bit linear layer, releasing quantized matrices from the checkpoint, and reading text table rows from a safetensors file.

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

### 4. API Server Tests (in CI integration workflow)

The integration CI starts the API server once and runs 5 tests:

1. **Preset voice, non-streaming WAV** — `POST /v1/audio/speech` with `voice: "alloy"`, `response_format: "wav"`
2. **Preset voice, non-streaming MP3** — same with `response_format: "mp3"`
3. **Preset voice, streaming PCM** — same with `stream: true`, `response_format: "pcm"`
4. **Voice clone (ICL), non-streaming WAV** — includes `audio_sample` (base64) and `audio_sample_text`
5. **Voice clone (ICL), streaming PCM** — same with `stream: true`

Voice clone requests use `curl -d @clone_request.json` (file-based payload) to avoid shell argument length limits with base64-encoded audio.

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

16. **Fallback IDs hide typos.** An unknown speaker or language used to map to codec ID 0, so a misspelled name returned audio in an unintended voice or language setting. Models that list voices or languages now reject other names (HTTP 400 in the API). `auto` and models without such a table still use ID 0; `auto` is not implemented as a real language-free prompt.

17. **Find the bottleneck before optimizing MLX code.** Single-position decoding is limited by weight bytes, not by kernel launches or graph building. Merging projections, fusing activations and preallocating the KV cache each removed kernels and gained nothing. Halving the bytes (BF16 instead of FP32, then INT8) gained 1.6 times each. The largest gain needed no new code: the default precision converted BF16 checkpoints to FP32.

18. **A strided transposed convolution in MLX multiplies mostly zeros.** It inserts zeros between inputs and runs the full kernel. When the kernel length is a multiple of the stride, write it as an ordinary convolution that produces all output phases, then reshape (`Polyphase` in `vocoder.rs`). The four upsampling layers went from 112 ms to 17 ms.

19. **Reading a value forces the whole pending graph.** With MLX every host read (`int64_value`, `to_vec_*`) is a synchronization point, and the GPU idles while the next graph is built. Start work with `Tensor::start` before building what follows, and read last.

20. **Lower precision needs a quality gate that can fail.** The check that passed BF16 and 8-bit weights rejected 4-bit weights clearly (word error 5-7%, voices drifting). Run it on both model sizes: the same change can pass on one and fail on the other.

21. **Measure server memory over requests that differ.** Two identical short requests showed 7 GB. A long sentence, a stream and a voice clone took the same server to 25 GB, because MLX's buffer cache only reuses buffers of matching size. Measure after a mix of request kinds and lengths, and look at whether the figure is still rising.

22. **A test that crashes one run in five still passes most of the time.** MLX's CPU backend is not safe to evaluate from several threads, and each added tensor test raised the odds of a parallel test run crashing (1 in 100 before, 1 in 5 after). Run a test suite repeatedly after adding tests that share a native library.

23. **In MLX, memory follows references and laziness.** An evaluated array keeps its data while any handle refers to it, so a checkpoint map held during conversion doubles the model. A lazy graph keeps every intermediate until it is evaluated, so one pass over a long input holds all of them at once. And an array that is never evaluated costs nothing, which is why a table can stay in the map as long as its rows are read another way. Read `mlx_get_active_memory` and `mlx_get_peak_memory` around a stage to see which of these applies.

