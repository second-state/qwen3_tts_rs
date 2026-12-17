// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Route handlers for the OpenAI-compatible TTS API.

use crate::api::encode::encode_audio;
use crate::api::prosody::{Prosody, Utterance};
use crate::api::types::*;
use crate::audio::{load_wav_bytes, resample};
use crate::audio_encoder::AudioEncoder;
use crate::inference::TTSInference;
use crate::speaker_encoder::SpeakerEncoder;
use crate::tensor::Tensor;

use axum::extract::State;
use axum::http::header;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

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

/// POST /v1/audio/speech — dispatch to full or streaming handler.
pub async fn speech(
    State(state): State<AppState>,
    Json(req): Json<SpeechRequest>,
) -> Result<Response, ApiError> {
    // Validate input
    if req.input.trim().is_empty() {
        return Err(ApiError::bad_request("Input text is empty"));
    }
    if req.input.chars().count() > MAX_INPUT_LENGTH {
        return Err(ApiError::bad_request(format!(
            "Input text exceeds maximum length of {} characters",
            MAX_INPUT_LENGTH
        )));
    }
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
    let streaming = req.stream;
    let speed = req.speed;
    let (speech, chunks) = tokio::task::spawn_blocking(move || Speech::prepare(state, req))
        .await
        .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    if streaming {
        speech_stream(speech, chunks, speed).await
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
    .map_err(|e| ApiError::internal(format!("Task join error: {e}")))??;

    let waveform = apply_speed(&waveform, speed);
    let (encoded, content_type) = encode_audio(&waveform, sample_rate, format)
        .map_err(|e| ApiError::internal(format!("Audio encoding error: {e}")))?;
    Ok(([(header::CONTENT_TYPE, content_type)], encoded).into_response())
}

/// Streaming speech generation — returns SSE with base64 PCM chunks.
async fn speech_stream(
    speech: Speech,
    chunks: Vec<Utterance>,
    speed: f32,
) -> Result<Response, ApiError> {
    let speech = Arc::new(speech);
    let stream = async_stream::stream! {
        for chunk in chunks {
            let speech = speech.clone();
            let result = tokio::task::spawn_blocking(move || {
                let (waveform, _) = speech.generate(chunk)?;
                Ok::<_, ApiError>(samples_to_pcm_bytes(&apply_speed(&waveform, speed)))
            })
            .await;

            match result {
                Ok(Ok(pcm_bytes)) => {
                    let b64 = BASE64_STANDARD.encode(&pcm_bytes);
                    let delta = SseAudioDelta {
                        event_type: "speech.audio.delta",
                        delta: b64,
                    };
                    let data = serde_json::to_string(&delta).unwrap_or_default();
                    yield Ok::<_, Infallible>(Event::default().data(data));
                }
                Ok(Err(e)) => {
                    let err_event = SseError {
                        event_type: "error",
                        error: e.message,
                    };
                    let data = serde_json::to_string(&err_event).unwrap_or_default();
                    yield Ok(Event::default().data(data));
                }
                Err(e) => {
                    let err_event = SseError {
                        event_type: "error",
                        error: format!("Task join error: {}", e),
                    };
                    let data = serde_json::to_string(&err_event).unwrap_or_default();
                    yield Ok(Event::default().data(data));
                }
            }
        }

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
        let enc_dim = models.inference.config().speaker_encoder_config.enc_dim;
        vec![0.0f32; enc_dim]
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
            let models = state
                .lock()
                .map_err(|e| ApiError::internal(e.to_string()))?;
            req.prosody
                .validate(
                    models.inference.config(),
                    instruction,
                    req.audio_sample.is_some(),
                )
                .map_err(ApiError::bad_request)?;
            if req.audio_sample.is_some() {
                Some(prepare_clone_data(&models, &req)?)
            } else {
                None
            }
        };
        let language = req.language.unwrap_or_else(|| "english".into());
        let chunks = req
            .prosody
            .plan(&req.input, &language, instruction, req.stream);
        let speech = Self {
            state,
            voice: map_voice(&req.voice).to_owned(),
            language,
            prosody: req.prosody,
            clone_data,
        };
        Ok((speech, chunks))
    }

    fn generate(&self, chunk: Utterance) -> Result<(Vec<f32>, u32), ApiError> {
        let models = self
            .state
            .lock()
            .map_err(|e| ApiError::internal(e.to_string()))?;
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
