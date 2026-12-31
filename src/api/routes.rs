// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Route handlers for the OpenAI-compatible TTS API.

use crate::api::encode::encode_audio;
use crate::api::prosody::{Prosody, Utterance};
use crate::api::types::*;
use crate::audio::{load_wav_bytes, resample};
use crate::audio_encoder::AudioEncoder;
use crate::inference::{detect_language, language_name, TTSInference};
use crate::speaker_encoder::SpeakerEncoder;
use crate::tensor::Tensor;
use crate::voices::VoiceFolder;

use axum::extract::State;
use axum::http::header;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Shared application state containing loaded models.
pub struct Models {
    /// Main TTS inference engine.
    pub inference: TTSInference,
    /// Speaker encoder for voice cloning (optional, loaded from Base models).
    pub speaker_encoder: Option<SpeakerEncoder>,
    /// Audio encoder for ICL voice cloning (optional, requires speech_tokenizer).
    pub audio_encoder: Option<AudioEncoder>,
    /// The voices of the `--voices` folder. See [`Models::load_voices`].
    voices: VoiceFolder,
    /// The encoded recordings of those voices, by voice name and in the
    /// order of the voice's recordings. A recording is encoded when a
    /// request first needs it, so a server whose voices are not used starts
    /// as fast and holds as little as one without voices (the audio
    /// encoder's weights are 0.2 GB).
    encoded: BTreeMap<String, Vec<Option<Arc<ReferenceVoice>>>>,
    /// The recordings of recent cloning requests, newest last, so that a
    /// client that sends the same `audio_sample` again does not wait for it
    /// to be encoded again.
    recent: Vec<(u64, Arc<ReferenceVoice>)>,
}

/// How many request recordings stay encoded. Each holds a few kilobytes.
const RECENT_REFERENCES: usize = 8;

impl Models {
    /// Models without reference voices.
    pub fn new(
        inference: TTSInference,
        speaker_encoder: Option<SpeakerEncoder>,
        audio_encoder: Option<AudioEncoder>,
    ) -> Self {
        Self {
            inference,
            speaker_encoder,
            audio_encoder,
            voices: VoiceFolder::default(),
            encoded: BTreeMap::new(),
            recent: Vec::new(),
        }
    }

    /// Register the voices of a folder: see [`crate::voices`] for its files.
    /// Returns the names. A voice named like a preset voice replaces it.
    ///
    /// The files are read and checked here; a recording is encoded when a
    /// request first uses it.
    pub fn load_voices(&mut self, dir: &Path) -> crate::error::Result<Vec<String>> {
        if self.audio_encoder.is_none() {
            return Err(crate::error::Qwen3TTSError::InvalidInput(
                "Reference voices need the model's audio encoder (speech_tokenizer)".to_owned(),
            ));
        }
        self.voices = VoiceFolder::load(dir, |tag| self.inference.validate_language(tag))?;
        self.encoded = self
            .voices
            .voices
            .iter()
            .map(|(name, voice)| (name.clone(), vec![None; voice.recordings.len()]))
            .collect();
        Ok(self.voices.voices.keys().cloned().collect())
    }

    /// The voice the server uses for OpenAI's voice names it has no voice for.
    pub fn default_voice(&self) -> Option<&str> {
        self.voices.default.as_deref()
    }

    /// The encoded recording of a voice of the `--voices` folder for text in
    /// `language`. `name` is the voice's name in the folder.
    fn named_voice(&mut self, name: &str, language: &str) -> Result<Arc<ReferenceVoice>, ApiError> {
        let unknown = || ApiError::bad_request(format!("Unknown voice '{name}'"));
        let voice = self.voices.voices.get(name).ok_or_else(unknown)?;
        let at = voice.recording_for(language);
        if let Some(encoded) = self.encoded.get(name).and_then(|all| all[at].clone()) {
            return Ok(encoded);
        }
        let recording = &voice.recordings[at];
        let encoded = Arc::new(self.encode_reference(
            recording.samples.clone(),
            recording.rate,
            recording.text.clone(),
        )?);
        // The samples are not needed again.
        if let Some(voice) = self.voices.voices.get_mut(name) {
            voice.recordings[at].samples = Vec::new();
        }
        self.encoded.get_mut(name).ok_or_else(unknown)?[at] = Some(encoded.clone());
        Ok(encoded)
    }

    /// The voices a request can name: reference voices, then presets. A
    /// preset keeps its name when the folder has a voice of the same name.
    fn voice_list(&self) -> Vec<VoiceInfo> {
        let presets = self.inference.preset_voices();
        let references = self
            .voices
            .voices
            .iter()
            .filter(|(name, _)| !presets.contains(name))
            .map(|(name, voice)| VoiceInfo {
                id: name.clone(),
                kind: "reference",
                language: voice.language.clone(),
                languages: voice.languages(),
            });
        let presets = presets.iter().map(|id| VoiceInfo {
            id: id.clone(),
            kind: "preset",
            language: None,
            languages: Vec::new(),
        });
        references.chain(presets).collect()
    }

    /// Encode a recording and its transcript for cloning.
    ///
    /// All voice cloning goes through ICL (in-context learning), which uses
    /// the audio encoder to extract codec tokens from the recording. The
    /// speaker encoder gives the x-vector embedding when the model has one;
    /// otherwise a zero embedding is used.
    fn encode_reference(
        &self,
        samples: Vec<f32>,
        rate: u32,
        text: String,
    ) -> Result<ReferenceVoice, ApiError> {
        let audio_encoder = self.audio_encoder.as_ref().ok_or_else(|| {
            ApiError::bad_request("Voice cloning requires an audio encoder (speech_tokenizer)")
        })?;
        // The audio encoder cannot convolve an empty signal.
        if samples.is_empty() {
            return Err(ApiError::bad_request(
                "The reference recording contains no audio",
            ));
        }
        if text.is_empty() {
            return Err(ApiError::bad_request(
                "The transcript of the reference recording is empty",
            ));
        }
        let se_sr = self.inference.config().speaker_encoder_config.sample_rate;
        let samples = if rate != se_sr {
            resample(&samples, rate, se_sr)
                .map_err(|e| ApiError::internal(format!("Resampling error: {}", e)))?
        } else {
            samples
        };

        // Extract speaker embedding if speaker encoder is available, otherwise use zeros
        let speaker_embedding = if let Some(speaker_encoder) = &self.speaker_encoder {
            let emb = speaker_encoder.extract_embedding(&samples).map_err(|e| {
                ApiError::internal(format!("Speaker embedding extraction failed: {}", e))
            })?;
            emb.to_vec_f32()
        } else {
            zero_speaker_embedding(self.inference.config())
        };

        // Encode reference audio to codec tokens
        let codes = audio_encoder
            .encode(&samples)
            .map_err(|e| ApiError::internal(format!("Audio encoding failed: {}", e)))?;

        Ok(ReferenceVoice {
            speaker_embedding,
            codes,
            text,
        })
    }

    /// The voice of a request's `audio_sample`, encoded now or taken from
    /// the recordings of recent requests.
    fn request_voice(
        &mut self,
        req: &SpeechRequest,
        tag: Option<&str>,
    ) -> Result<Arc<ReferenceVoice>, ApiError> {
        let text = req.audio_sample_text.as_ref().ok_or_else(|| {
            ApiError::bad_request(
                "Voice cloning requires audio_sample_text (transcript of the reference audio)",
            )
        })?;
        // The transcript as the model reads it best. With `zh-TW` the
        // recording is taken to be a Taiwanese speaker's.
        let tag = tag.unwrap_or_else(|| detect_language(text));
        let text = &crate::chinese::for_model(text, tag).into_owned();
        let audio_b64 = req.audio_sample.as_ref().unwrap();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (audio_b64, text).hash(&mut hasher);
        let key = hasher.finish();
        if let Some(at) = self.recent.iter().position(|(k, _)| *k == key) {
            let entry = self.recent.remove(at);
            let voice = entry.1.clone();
            self.recent.push(entry);
            return Ok(voice);
        }

        let audio_bytes = BASE64_STANDARD
            .decode(audio_b64)
            .map_err(|e| ApiError::bad_request(format!("Invalid base64 audio_sample: {}", e)))?;
        let (samples, rate) = load_wav_bytes(&audio_bytes).map_err(|e| {
            ApiError::bad_request(format!("Failed to decode audio_sample WAV: {}", e))
        })?;
        if samples.is_empty() {
            return Err(ApiError::bad_request("audio_sample contains no audio"));
        }
        let voice = Arc::new(self.encode_reference(samples, rate, text.clone())?);
        if self.recent.len() >= RECENT_REFERENCES {
            self.recent.remove(0);
        }
        self.recent.push((key, voice.clone()));
        Ok(voice)
    }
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

/// GET /v1/voices
pub async fn list_voices(State(state): State<AppState>) -> Result<Json<VoicesResponse>, ApiError> {
    // The lock is held while speech is generated. Wait for it off the
    // async threads.
    let (data, default) = tokio::task::spawn_blocking(move || {
        let models = lock_models(&state);
        (
            models.voice_list(),
            models.default_voice().map(str::to_owned),
        )
    })
    .await
    .map_err(task_error)?;
    Ok(Json(VoicesResponse {
        object: "list",
        data,
        default,
    }))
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

/// A voice given by a recording: what cloning (always ICL mode) needs from
/// it.
///
/// Stores the speaker embedding as `Vec<f32>` instead of `Tensor` so that
/// it is `Send + Sync` (required for `tokio::task::spawn_blocking`
/// with the tch backend whose raw tensor pointers are not thread-safe).
pub struct ReferenceVoice {
    /// X-vector speaker embedding data, or zeros without a speaker encoder.
    speaker_embedding: Vec<f32>,
    /// Codec frames of the recording.
    codes: Vec<Vec<i64>>,
    /// What the recording says.
    text: String,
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

/// Reuse the same prompts, voice conditioning and pause handling for both transports.
struct Speech {
    state: AppState,
    voice: String,
    /// The language as the models name it, or `None` to take it from the
    /// text of each chunk (see [`detect_language`]).
    language: Option<String>,
    prosody: Prosody,
    clone_data: Option<Reference>,
}

/// Where the speech of a cloning request takes its voice from.
enum Reference {
    /// The recording the request brought.
    Sample(Arc<ReferenceVoice>),
    /// A voice of the `--voices` folder, by its name there. Which of its
    /// recordings is used depends on the language of each chunk.
    Named(String),
}

/// The message for a voice name no request can use, or `None` when the name
/// is fine. `presets` are the model's own voices, `references` those of the
/// `--voices` folder.
///
/// A model without presets (Base, VoiceDesign) gives every name the same
/// unconditioned voice, and that stays so when it has no reference voices.
/// With reference voices, a name that is none of them is most likely a typo
/// and is rejected. OpenAI's names still pass, because clients send `alloy`
/// when they name no voice.
fn unknown_voice(voice: &str, presets: &[String], references: &[&str]) -> Option<String> {
    let preset = map_voice(voice).to_lowercase();
    let alias = preset != voice.to_lowercase();
    let known = if presets.is_empty() {
        references.is_empty() || alias
    } else {
        presets.contains(&preset)
    };
    if known {
        return None;
    }
    let mut message = format!("Unknown voice '{voice}'.");
    if !presets.is_empty() {
        let mut presets = presets.to_vec();
        presets.sort_unstable();
        message += &format!(" Available: {}.", presets.join(", "));
    }
    if !references.is_empty() {
        message += &format!(" Reference voices: {}.", references.join(", "));
    }
    Some(message)
}

#[test]
fn an_unknown_voice_is_rejected_when_the_server_has_voices_to_name() {
    let presets = vec!["vivian".to_string(), "serena".to_string()];
    let references = ["chiahao", "yating"];
    // A CustomVoice model: its presets, by name or by OpenAI alias.
    assert_eq!(unknown_voice("Vivian", &presets, &[]), None);
    assert_eq!(unknown_voice("alloy", &presets, &[]), None);
    assert_eq!(
        unknown_voice("vivien", &presets, &references).unwrap(),
        "Unknown voice 'vivien'. Available: serena, vivian. Reference voices: chiahao, yating."
    );
    assert_eq!(
        unknown_voice("vivien", &presets, &[]).unwrap(),
        "Unknown voice 'vivien'. Available: serena, vivian."
    );
    // A Base model without reference voices accepts any name, as before.
    assert_eq!(unknown_voice("anything", &[], &[]), None);
    // With reference voices a misspelled one is caught; the default passes.
    assert_eq!(
        unknown_voice("yatin", &[], &references).unwrap(),
        "Unknown voice 'yatin'. Reference voices: chiahao, yating."
    );
    assert_eq!(unknown_voice("alloy", &[], &references), None);
}

impl Speech {
    fn prepare(state: AppState, req: SpeechRequest) -> Result<(Self, Vec<Utterance>), ApiError> {
        let instruction = req.instructions.as_deref().unwrap_or_default();
        let (clone_data, tag) = {
            let mut models = lock_models(&state);
            // A voice given by a recording, unless the request brings its own.
            let presets = models.inference.preset_voices();
            let named = match req.audio_sample {
                Some(_) => None,
                None => models
                    .voices
                    .resolve(&req.voice, &presets)
                    .map(|(name, voice)| (name.to_owned(), voice.language.clone())),
            };
            let cloning = req.audio_sample.is_some() || named.is_some();
            // The language: the request's, else the voice's. Without either,
            // a cloned voice takes it from the text and a preset speaks
            // English, as it always has.
            let tag = req
                .language
                .clone()
                .or(named.as_ref().and_then(|(_, language)| language.clone()))
                .or((!cloning).then(|| "english".to_owned()));
            // Reject a misspelled language or voice before generating audio.
            // A cloning request does not use the preset voice.
            if let Some(tag) = &tag {
                models.inference.validate_language(tag)?;
            }
            if !cloning {
                // A folder voice named like a preset is the preset here.
                let references: Vec<&str> = models
                    .voices
                    .voices
                    .keys()
                    .filter(|name| !presets.contains(name))
                    .map(String::as_str)
                    .collect();
                if let Some(message) = unknown_voice(&req.voice, &presets, &references) {
                    return Err(ApiError::bad_request(message));
                }
            }
            if req.stream_frames.is_some() {
                if named.is_some() {
                    return Err(ApiError::bad_request(
                        "stream_frames requires a preset voice and speed=1",
                    ));
                }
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
                    cloning,
                )
                .map_err(ApiError::bad_request)?;
            let clone_data = if let Some((name, _)) = named {
                // Encode the recording now, so a failure is an HTTP error
                // and not an event in an open stream.
                let language = tag
                    .as_deref()
                    .unwrap_or_else(|| detect_language(&req.input));
                models.named_voice(&name, language)?;
                Some(Reference::Named(name))
            } else if req.audio_sample.is_some() {
                Some(Reference::Sample(
                    models.request_voice(&req, tag.as_deref())?,
                ))
            } else {
                None
            };
            (clone_data, tag)
        };
        // The narration planner compares names, so a code becomes a name here.
        let language = tag.as_deref().map(|tag| language_name(tag).to_owned());
        // Analyze the recording outside the model lock and before opening SSE.
        let reference = req
            .prosody_reference
            .as_deref()
            .map(|s| BASE64_STANDARD.decode(s))
            .transpose()
            .map_err(|_| ApiError::bad_request("Invalid base64 prosody_reference"))?;
        let mut chunks = req
            .narration
            .plan(
                req.prosody,
                &req.input,
                language
                    .as_deref()
                    .unwrap_or_else(|| detect_language(&req.input)),
                instruction,
                req.stream,
                reference.as_deref(),
            )
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        // Chinese as the model reads it best: Simplified characters, and
        // Taiwan's readings for `zh-TW`. After planning, which matches
        // phrases of the text as the client wrote them.
        for chunk in &mut chunks {
            let tag = tag
                .as_deref()
                .unwrap_or_else(|| detect_language(&chunk.text));
            if let std::borrow::Cow::Owned(text) = crate::chinese::for_model(&chunk.text, tag) {
                chunk.text = text;
            }
        }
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
            self.language.as_deref().unwrap_or("english"),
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
        let mut models = lock_models(&self.state);
        let language = match &self.language {
            Some(language) => language.as_str(),
            None => detect_language(&chunk.text),
        };
        tracing::debug!(
            language,
            detected = self.language.is_none(),
            chars = chunk.text.chars().count(),
            "Speech chunk"
        );
        let reference = match &self.clone_data {
            Some(Reference::Sample(voice)) => Some(voice.clone()),
            Some(Reference::Named(name)) => Some(models.named_voice(name, language)?),
            None => None,
        };
        let (mut samples, sr) = if let Some(cd) = &reference {
            let embedding = Tensor::from_slice_f32(&cd.speaker_embedding);
            models.inference.generate_with_icl(
                &chunk.text,
                &cd.text,
                &cd.codes,
                &embedding,
                language,
                0.9,
                50,
                2048,
            )?
        } else if chunk.instruction.is_empty() {
            models
                .inference
                .generate(&chunk.text, &self.voice, language)?
        } else {
            models.inference.generate_with_instruct(
                &chunk.text,
                &self.voice,
                language,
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
