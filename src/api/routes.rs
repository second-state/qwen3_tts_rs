// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Route handlers for the OpenAI-compatible TTS API.

use crate::api::encode::encode_audio;
use crate::api::prosody::{Prosody, Utterance};
use crate::api::types::*;
use crate::audio::{load_wav_bytes, resample};
use crate::audio_encoder::AudioEncoder;
use crate::inference::{language_name, TTSInference};
use crate::speaker_encoder::SpeakerEncoder;
use crate::tensor::Tensor;

use axum::extract::State;
use axum::http::header;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use std::convert::Infallible;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Shared application state containing loaded models.
pub struct Models {
    /// Main TTS inference engine.
    pub inference: TTSInference,
    /// Speaker encoder for voice cloning (optional, loaded from Base models).
    pub speaker_encoder: Option<SpeakerEncoder>,
    /// Audio encoder for ICL voice cloning (optional, requires speech_tokenizer).
    pub audio_encoder: Option<AudioEncoder>,
}

/// Thread-safe shared state type.
pub type AppState = Arc<Mutex<Models>>;

/// Lock the models, also after an earlier request panicked while holding the
/// lock. Generation only reads the models and keeps its caches per call, so a
/// poisoned lock still guards valid state. Refusing it would fail every later
/// request until the server restarts.
fn lock_models<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Log MLX's memory counters after a request (debug level). A figure that
/// keeps rising from request to request is a leak; see `MemoryUse`.
fn log_memory() {
    #[cfg(feature = "mlx")]
    if tracing::enabled!(tracing::Level::DEBUG) {
        let use_ = crate::backend::mlx::stream::memory_use();
        tracing::debug!(
            active_mb = use_.active >> 20,
            cache_mb = use_.cache >> 20,
            peak_mb = use_.peak >> 20,
            "MLX memory"
        );
    }
}

/// Report a failed blocking task as HTTP 500. A backend failure, such as an
/// MLX or libtorch error, panics inside the task. Pass its message on.
fn task_error(error: tokio::task::JoinError) -> ApiError {
    let message = match error.try_into_panic() {
        Ok(panic) => panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_else(|| "Inference task panicked".to_owned()),
        Err(error) => format!("Task join error: {error}"),
    };
    tracing::error!("Speech request failed: {message}");
    ApiError::internal(message)
}

#[tokio::test]
async fn a_panicking_request_becomes_an_error_and_leaves_the_lock_usable() {
    let state = Arc::new(Mutex::new(0));
    let shared = state.clone();
    let error = tokio::task::spawn_blocking(move || {
        let _guard = shared.lock().unwrap();
        panic!("MLX error: shapes do not match");
    })
    .await
    .map_err(task_error)
    .unwrap_err();
    assert_eq!(error.status, 500);
    assert_eq!(error.message, "MLX error: shapes do not match");

    // The next request must not see a poisoned lock.
    assert!(state.is_poisoned());
    *lock_models(&state) += 1;
    assert_eq!(*lock_models(&state), 1);
}

/// GET /health
pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

/// GET /v1/models
pub async fn list_models() -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelInfo {
            id: "qwen3-tts",
            object: "model",
            owned_by: "qwen",
        }],
    })
}

// Bound both dimensions before copying the instruction into each utterance.
fn validate_text(req: &SpeechRequest) -> Result<(), ApiError> {
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request("Input text is empty"));
    }
    if req.input.chars().count() > MAX_INPUT_LENGTH {
        return Err(ApiError::bad_request(format!(
            "Input text exceeds maximum length of {} characters",
            MAX_INPUT_LENGTH
        )));
    }
    if req
        .instructions
        .as_deref()
        .is_some_and(|s| s.chars().nth(MAX_INSTRUCTION_LENGTH).is_some())
    {
        return Err(ApiError::bad_request(format!(
            "Style instructions cannot exceed {MAX_INSTRUCTION_LENGTH} characters"
        )));
    }
    Ok(())
}

#[test]
fn limits_per_utterance_instructions_in_characters() {
    let mut req: SpeechRequest = serde_json::from_value(serde_json::json!({
        "input": "a\n".repeat(MAX_INPUT_LENGTH / 2),
        "pace": "brisk",
        "instructions": "語".repeat(MAX_INSTRUCTION_LENGTH),
    }))
    .unwrap();
    assert!(validate_text(&req).is_ok());
    req.instructions.as_mut().unwrap().push('音');
    assert_eq!(validate_text(&req).unwrap_err().status, 400);
}

/// POST /v1/audio/speech — dispatch to full or streaming handler.
pub async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    validate_text(&req)?;
    if req.speed < 0.25 || req.speed > 4.0 {
        return Err(ApiError::bad_request("Speed must be between 0.25 and 4.0"));
    }

    let format = req.response_format.to_lowercase();
    let supported_formats = ["wav", "pcm", "mp3", "flac", "ogg", "opus"];
    if !supported_formats.contains(&format.as_str()) {
        return Err(ApiError::bad_request(format!(
            "Unsupported response_format '{}'. Supported: wav, pcm, mp3, flac, ogg, opus",
            format
        )));
    }

    if req.stream && format != "pcm" {
        return Err(ApiError::bad_request(
            "Streaming requires response_format \"pcm\"",
        ));
    }
    validate_incremental(&req)?;
    tracing::info!(
        chars = req.input.chars().count(),
        voice = %req.voice,
        format = %format,
        stream = req.stream,
        clone = req.audio_sample.is_some(),
        "Speech request"
    );
    let streaming = req.stream;
    let frames = req.stream_frames;
    let speed = req.speed;
    let (speech, chunks) = tokio::task::spawn_blocking(move || Speech::prepare(state, req))
        .await
        .map_err(task_error)??;

    if streaming {
        speech_stream(speech, chunks, speed, frames).await
    } else {
        speech_full(speech, chunks, speed, &format).await
    }
}

/// Non-streaming speech generation — returns complete audio in any format.
async fn speech_full(
    speech: Speech,
    chunks: Vec<Utterance>,
    speed: f32,
    format: &str,
) -> Result<Response, ApiError> {
    let started = std::time::Instant::now();
    let (waveform, sample_rate) = tokio::task::spawn_blocking(move || {
        let mut audio = Vec::new();
        let mut rate = crate::DEFAULT_SAMPLE_RATE;
        for chunk in chunks {
            let (waveform, sr) = speech.generate(chunk)?;
            rate = sr;
            audio.extend(waveform);
        }
        Ok::<_, ApiError>((audio, rate))
    })
    .await
    .map_err(task_error)??;

    tracing::info!(
        "Generated {:.2}s of audio in {:.2}s",
        waveform.len() as f64 / sample_rate as f64,
        started.elapsed().as_secs_f64()
    );
    log_memory();
    let waveform = apply_speed(&waveform, speed);
    let (encoded, content_type) = encode_audio(&waveform, sample_rate, format)
        .map_err(|e| ApiError::internal(format!("Audio encoding error: {e}")))?;
    Ok(([(header::CONTENT_TYPE, content_type)], encoded).into_response())
}

fn validate_incremental(req: &SpeechRequest) -> Result<(), ApiError> {
    let Some(n) = req.stream_frames else {
        return Ok(());
    };
    if !req.stream || !(1..=64).contains(&n) {
        return Err(ApiError::bad_request(
            "stream_frames requires stream=true and a batch size of 1 to 64",
        ));
    }
    if req.audio_sample.is_some() || req.speed != 1.0 {
        return Err(ApiError::bad_request(
            "stream_frames requires a preset voice and speed=1",
        ));
    }
    if req
        .prosody
        .max_pause_ms
        .unwrap_or(if req.prosody.expressive { 350 } else { 0 })
        != 0
    {
        return Err(ApiError::bad_request(
            "Set max_pause_ms=0 when using stream_frames",
        ));
    }
    Ok(())
}

#[test]
fn frame_streaming_rejects_incompatible_options() {
    use serde_json::json;
    let valid = json!({"input":"Hello", "stream":true, "response_format":"pcm", "stream_frames":4});
    for (key, value) in [
        ("stream", json!(false)),
        ("stream_frames", json!(0)),
        ("stream_frames", json!(65)),
        ("speed", json!(1.5)),
        ("audio_sample", json!("audio")),
        ("max_pause_ms", json!(25)),
        ("expressive", json!(true)),
    ] {
        let mut req = valid.clone();
        req[key] = value;
        assert!(validate_incremental(&serde_json::from_value(req).unwrap()).is_err());
    }
    let mut req: SpeechRequest = serde_json::from_value(valid).unwrap();
    assert!(validate_incremental(&req).is_ok());
    req.prosody.expressive = true;
    req.prosody.max_pause_ms = Some(0);
    assert!(validate_incremental(&req).is_ok());
}

/// Streaming speech generation — returns SSE with base64 PCM chunks.
async fn speech_stream(
    speech: Speech,
    chunks: Vec<Utterance>,
    speed: f32,
    frames: Option<usize>,
) -> Result<Response, ApiError> {
    let speech = Arc::new(speech);
    let started = std::time::Instant::now();
    let stream = async_stream::stream! {
        for chunk in chunks {
            let speech = speech.clone();
            let (tx, mut rx) = tokio::sync::mpsc::channel(8);
            let worker = tokio::task::spawn_blocking(move || {
                speech.send_pcm(chunk, frames, speed, tx)
            });
            while let Some(pcm_bytes) = rx.recv().await {
                let delta = SseAudioDelta {
                    event_type: "speech.audio.delta",
                    delta: BASE64_STANDARD.encode(pcm_bytes),
                };
                let data = serde_json::to_string(&delta).unwrap_or_default();
                yield Ok::<_, Infallible>(Event::default().data(data));
            }
            let result = worker.await
                .map_err(task_error)
                .and_then(|result| result);
            if let Err(e) = result {
                let err_event = SseError { event_type: "error", error: e.message };
                let data = serde_json::to_string(&err_event).unwrap_or_default();
                yield Ok(Event::default().data(data));
                if frames.is_some() {
                    return;
                }
            }
        }

        tracing::info!("Finished stream in {:.2}s", started.elapsed().as_secs_f64());
        log_memory();
        // Final "done" event
        let done = SseAudioDone {
            event_type: "speech.audio.done",
        };
        let data = serde_json::to_string(&done).unwrap_or_default();
        yield Ok(Event::default().data(data));
    };

    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// Voice cloning data prepared from the request (always ICL mode).
///
/// Stores the speaker embedding as `Vec<f32>` instead of `Tensor` so that
/// `CloneData` is `Send + Sync` (required for `tokio::task::spawn_blocking`
/// with the tch backend whose raw tensor pointers are not thread-safe).
struct CloneData {
    speaker_embedding_data: Vec<f32>,
    ref_codes: Vec<Vec<i64>>,
    ref_text: String,
}

/// Stand-in speaker embedding for models without a speaker encoder.
///
/// The Talker places this vector between codec embeddings in its prompt, so it
/// must have the Talker hidden size (1024 for 0.6B, 2048 for 1.7B). CustomVoice
/// configs have no `speaker_encoder_config`, so `enc_dim` is only a default there.
fn zero_speaker_embedding(config: &crate::config::Qwen3TTSConfig) -> Vec<f32> {
    vec![0.0; config.talker_config.hidden_size]
}

#[test]
fn zero_speaker_embedding_matches_talker_width_without_speaker_encoder_config() {
    // 1.7B CustomVoice: a 2048 wide Talker and no speaker encoder section.
    let config: crate::config::Qwen3TTSConfig =
        serde_json::from_value(serde_json::json!({"talker_config": {"hidden_size": 2048}}))
            .unwrap();
    assert_eq!(config.speaker_encoder_config.enc_dim, 1024);
    assert_eq!(zero_speaker_embedding(&config).len(), 2048);
}

/// Prepare voice cloning data using ICL mode.
///
/// All voice cloning goes through ICL (in-context learning) which uses the audio encoder
/// to extract codec tokens from the reference audio. The speaker encoder is used for the
/// x-vector embedding when available; otherwise a zero embedding is used.
fn prepare_clone_data(models: &Models, req: &SpeechRequest) -> Result<CloneData, ApiError> {
    let audio_encoder = models.audio_encoder.as_ref().ok_or_else(|| {
        ApiError::bad_request("Voice cloning requires an audio encoder (speech_tokenizer)")
    })?;

    let ref_text = req.audio_sample_text.as_ref().ok_or_else(|| {
        ApiError::bad_request(
            "Voice cloning requires audio_sample_text (transcript of the reference audio)",
        )
    })?;

    // Decode base64 audio
    let audio_b64 = req.audio_sample.as_ref().unwrap();
    let audio_bytes = BASE64_STANDARD
        .decode(audio_b64)
        .map_err(|e| ApiError::bad_request(format!("Invalid base64 audio_sample: {}", e)))?;

    // Load WAV and resample to 24kHz
    let (samples, sr) = load_wav_bytes(&audio_bytes)
        .map_err(|e| ApiError::bad_request(format!("Failed to decode audio_sample WAV: {}", e)))?;
    // The audio encoder cannot convolve an empty signal.
    if samples.is_empty() {
        return Err(ApiError::bad_request("audio_sample contains no audio"));
    }

    let se_sr = models.inference.config().speaker_encoder_config.sample_rate;
    let samples = if sr != se_sr {
        resample(&samples, sr, se_sr)
            .map_err(|e| ApiError::internal(format!("Resampling error: {}", e)))?
    } else {
        samples
    };

    // Extract speaker embedding if speaker encoder is available, otherwise use zeros
    let speaker_embedding_data = if let Some(speaker_encoder) = &models.speaker_encoder {
        let emb = speaker_encoder.extract_embedding(&samples).map_err(|e| {
            ApiError::internal(format!("Speaker embedding extraction failed: {}", e))
        })?;
        emb.to_vec_f32()
    } else {
        zero_speaker_embedding(models.inference.config())
    };

    // Encode reference audio to codec tokens
    let ref_codes = audio_encoder
        .encode(&samples)
        .map_err(|e| ApiError::internal(format!("Audio encoding failed: {}", e)))?;

    Ok(CloneData {
        speaker_embedding_data,
        ref_codes,
        ref_text: ref_text.clone(),
    })
}

/// Reuse the same prompts, voice conditioning and pause handling for both transports.
struct Speech {
    state: AppState,
    voice: String,
    language: String,
    prosody: Prosody,
    clone_data: Option<CloneData>,
}

impl Speech {
    fn prepare(state: AppState, req: SpeechRequest) -> Result<(Self, Vec<Utterance>), ApiError> {
        let instruction = req.instructions.as_deref().unwrap_or_default();
        let clone_data = {
            let models = lock_models(&state);
            // Reject a misspelled language or voice before generating audio.
            // A cloning request does not use the preset voice.
            models
                .inference
                .validate_language(req.language.as_deref().unwrap_or("english"))?;
            if req.audio_sample.is_none() {
                models.inference.validate_voice(map_voice(&req.voice))?;
            }
            if req.stream_frames.is_some() {
                models
                    .inference
                    .validate_stream(map_voice(&req.voice))
                    .map_err(|e| ApiError::bad_request(e.to_string()))?;
            }
            req.prosody
                .validate_style(
                    models.inference.config(),
                    !instruction.trim().is_empty()
                        || req
                            .narration
                            .has_directions(req.prosody_reference.is_some()),
                    req.audio_sample.is_some(),
                )
                .map_err(ApiError::bad_request)?;
            if req.audio_sample.is_some() {
                Some(prepare_clone_data(&models, &req)?)
            } else {
                None
            }
        };
        // The narration planner compares names, so a code becomes a name here.
        let language = language_name(req.language.as_deref().unwrap_or("english")).to_owned();
        // Analyze the recording outside the model lock and before opening SSE.
        let reference = req
            .prosody_reference
            .as_deref()
            .map(|s| BASE64_STANDARD.decode(s))
            .transpose()
            .map_err(|_| ApiError::bad_request("Invalid base64 prosody_reference"))?;
        let chunks = req
            .narration
            .plan(
                req.prosody,
                &req.input,
                &language,
                instruction,
                req.stream,
                reference.as_deref(),
            )
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        let speech = Self {
            state,
            voice: map_voice(&req.voice).to_owned(),
            language,
            prosody: req.prosody,
            clone_data,
        };
        Ok((speech, chunks))
    }

    fn send_pcm(
        &self,
        chunk: Utterance,
        frames: Option<usize>,
        speed: f32,
        tx: tokio::sync::mpsc::Sender<Vec<u8>>,
    ) -> Result<(), ApiError> {
        let Some(batch) = frames else {
            let (waveform, _) = self.generate(chunk)?;
            let _ = tx.try_send(samples_to_pcm_bytes(&apply_speed(&waveform, speed)));
            return Ok(());
        };
        let models = lock_models(&self.state);
        if tx.is_closed() {
            return Ok(());
        }
        // Never wait on a stalled client while holding the model lock.
        let finished = models.inference.stream_with_instruct(
            &chunk.text,
            &self.voice,
            &self.language,
            &chunk.instruction,
            0.9,
            50,
            2048,
            batch,
            |pcm| tx.try_send(samples_to_pcm_bytes(pcm)).is_ok(),
        )?;
        if !finished && !tx.is_closed() {
            return Err(ApiError::internal("PCM stream consumer fell behind"));
        }
        Ok(())
    }

    fn generate(&self, chunk: Utterance) -> Result<(Vec<f32>, u32), ApiError> {
        let models = lock_models(&self.state);
        let (mut samples, sr) = if let Some(cd) = &self.clone_data {
            let embedding = Tensor::from_slice_f32(&cd.speaker_embedding_data);
            models.inference.generate_with_icl(
                &chunk.text,
                &cd.ref_text,
                &cd.ref_codes,
                &embedding,
                &self.language,
                0.9,
                50,
                2048,
            )?
        } else if chunk.instruction.is_empty() {
            models
                .inference
                .generate(&chunk.text, &self.voice, &self.language)?
        } else {
            models.inference.generate_with_instruct(
                &chunk.text,
                &self.voice,
                &self.language,
                &chunk.instruction,
                0.9,
                50,
                2048,
            )?
        };
        drop(models);
        self.prosody.limit_pauses(&mut samples, sr);
        Ok((samples, sr))
    }
}

/// Convert f32 audio samples to 16-bit signed LE PCM bytes.
fn samples_to_pcm_bytes(samples: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let scaled = (clamped * 32767.0) as i16;
        bytes.extend_from_slice(&scaled.to_le_bytes());
    }
    bytes
}

/// Apply speed adjustment via linear interpolation.
/// speed > 1.0 = faster (fewer samples), speed < 1.0 = slower (more samples).
fn apply_speed(samples: &[f32], speed: f32) -> Vec<f32> {
    if (speed - 1.0).abs() < 0.01 || samples.is_empty() {
        return samples.to_vec();
    }

    let new_len = (samples.len() as f64 / speed as f64) as usize;
    let mut output = Vec::with_capacity(new_len);

    for i in 0..new_len {
        let src_pos = i as f64 * speed as f64;
        let idx = src_pos as usize;
        let frac = (src_pos - idx as f64) as f32;

        if idx + 1 < samples.len() {
            output.push(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
        } else if idx < samples.len() {
            output.push(samples[idx]);
        }
    }

    output
}
