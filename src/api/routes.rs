// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Route handlers for the OpenAI-compatible TTS API.

use crate::api::encode::encode_audio;
use crate::api::prosody::{follows_instructions, Prosody, Utterance};
use crate::api::types::*;
use crate::audio::decode::decode_audio;
use crate::audio::resample;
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
    /// client that sends the same `ref_audio` again does not wait for it to
    /// be encoded again.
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
            Some(recording.text.clone()),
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
        text: Option<String>,
    ) -> Result<ReferenceVoice, ApiError> {
        // The audio encoder cannot convolve an empty signal.
        if samples.is_empty() {
            return Err(ApiError::bad_request(
                "The reference recording contains no audio",
            ));
        }
        if text.as_deref().is_some_and(str::is_empty) {
            return Err(ApiError::bad_request(
                "The transcript of the reference recording is empty",
            ));
        }
        // Without a transcript the speaker embedding is all there is, so
        // the model must be able to compute one.
        if text.is_none() && self.speaker_encoder.is_none() {
            return Err(ApiError::bad_request(
                "This model has no speaker encoder, so it needs the transcript of the reference \
                 recording: send ref_text. A Base model can clone a voice without one",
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

        // With a transcript the model continues the recording: encode it
        // to codec frames.
        let prompt = match text {
            Some(text) => {
                let audio_encoder = self.audio_encoder.as_ref().ok_or_else(|| {
                    ApiError::bad_request(
                        "Voice cloning requires an audio encoder (speech_tokenizer)",
                    )
                })?;
                let codes = audio_encoder
                    .encode(&samples)
                    .map_err(|e| ApiError::internal(format!("Audio encoding failed: {}", e)))?;
                Some(ReferencePrompt { codes, text })
            }
            None => None,
        };

        Ok(ReferenceVoice {
            speaker_embedding,
            prompt,
        })
    }

    /// The voice of the recording a request brings, encoded now or taken
    /// from the recordings of recent requests.
    fn request_voice(
        &mut self,
        reference: &ReferenceInput<'_>,
        tag: Option<&str>,
    ) -> Result<Arc<ReferenceVoice>, ApiError> {
        // The transcript as the model reads it best. With `zh-TW` the
        // recording is taken to be a Taiwanese speaker's.
        let text = reference.text.map(|text| {
            let tag = tag.unwrap_or_else(|| detect_language(text));
            crate::chinese::for_model(text, tag).into_owned()
        });
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (reference.audio, &text).hash(&mut hasher);
        let key = hasher.finish();
        if let Some(at) = self.recent.iter().position(|(k, _)| *k == key) {
            let entry = self.recent.remove(at);
            let voice = entry.1.clone();
            self.recent.push(entry);
            return Ok(voice);
        }

        let (samples, rate) = decode_reference(reference.audio, reference.field)?;
        let voice = Arc::new(self.encode_reference(samples, rate, text)?);
        if self.recent.len() >= RECENT_REFERENCES {
            self.recent.remove(0);
        }
        self.recent.push((key, voice.clone()));
        Ok(voice)
    }
}

/// The shortest and longest reference recording a request may bring, in
/// seconds. A shorter one does not carry a voice. A longer one copies the
/// speaker no better and is read by the model with every request.
const REFERENCE_SECONDS: std::ops::RangeInclusive<f32> = 1.0..=60.0;

/// The peak level a request's recording is brought to.
const REFERENCE_PEAK: f32 = 0.89;

/// Base64 as clients send it: with or without padding.
const BASE64_LENIENT: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    base64::engine::GeneralPurposeConfig::new()
        .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent),
);

/// The bytes of a base64 string, bare or as a `data:` URL, line breaks
/// allowed. `field` is the request field, for the message.
fn decode_base64(value: &str, field: &str) -> Result<Vec<u8>, ApiError> {
    let value = value.trim();
    let scheme = value.split_once(':').map(|(scheme, _)| scheme);
    if matches!(scheme, Some("http" | "https" | "file" | "ftp" | "s3")) {
        return Err(ApiError::bad_request(format!(
            "{field} must be the recording itself in base64 (bare or as a data: URL). \
             This server does not fetch URLs"
        )));
    }
    let data = match value.strip_prefix("data:") {
        Some(rest) => {
            let (media, data) = rest.split_once(',').ok_or_else(|| {
                ApiError::bad_request(format!("{field} is a data: URL without data"))
            })?;
            if !media.ends_with(";base64") {
                return Err(ApiError::bad_request(format!(
                    "{field} is a data: URL that is not base64 (data:audio/wav;base64,...)"
                )));
            }
            data
        }
        None => value,
    };
    let invalid =
        |e: base64::DecodeError| ApiError::bad_request(format!("Invalid base64 {field}: {e}"));
    if data.bytes().any(|b| b.is_ascii_whitespace()) {
        let joined: String = data.split_ascii_whitespace().collect();
        return BASE64_LENIENT.decode(joined).map_err(invalid);
    }
    BASE64_LENIENT.decode(data).map_err(invalid)
}

/// Mono samples and sample rate of a request's reference recording.
fn decode_reference(audio: &str, field: &str) -> Result<(Vec<f32>, u32), ApiError> {
    let bytes = decode_base64(audio, field)?;
    if bytes.is_empty() {
        return Err(ApiError::bad_request(format!("{field} contains no audio")));
    }
    let (mut samples, rate) = decode_audio(&bytes)
        .map_err(|e| ApiError::bad_request(format!("Failed to decode {field}: {e}")))?;
    if samples.is_empty() || rate == 0 {
        return Err(ApiError::bad_request(format!("{field} contains no audio")));
    }
    // The model continues the recording at its level, and a quiet one is
    // copied worse (similarity 0.72 at a tenth of full scale against 0.88).
    // Bring every recording to the level of the voices in `voices/`.
    let peak = samples.iter().fold(0f32, |peak, s| peak.max(s.abs()));
    if peak == 0.0 {
        return Err(ApiError::bad_request(format!("{field} is silent")));
    }
    let gain = REFERENCE_PEAK / peak;
    samples.iter_mut().for_each(|s| *s *= gain);
    let seconds = samples.len() as f32 / rate as f32;
    if !REFERENCE_SECONDS.contains(&seconds) {
        return Err(ApiError::bad_request(format!(
            "{field} is {seconds:.1} s long. Send {} to {} seconds of one speaker; 5 to 15 work best",
            REFERENCE_SECONDS.start(),
            REFERENCE_SECONDS.end()
        )));
    }
    Ok((samples, rate))
}

#[test]
fn reference_audio_is_base64_bare_or_as_a_data_url() {
    let bytes = b"RIFF\x00\x01\x02\xff".to_vec();
    let b64 = BASE64_STANDARD.encode(&bytes);
    assert!(b64.ends_with('='));
    for value in [
        b64.clone(),
        b64.trim_end_matches('=').to_owned(),
        format!("data:audio/wav;base64,{b64}"),
        format!("data:audio/x-wav;codecs=1;base64,{b64}"),
        format!("  {}\n{}\r\n", &b64[..4], &b64[4..]),
    ] {
        assert_eq!(
            decode_base64(&value, "ref_audio").unwrap(),
            bytes,
            "{value}"
        );
    }
    for (value, part) in [
        ("https://example.com/voice.wav", "does not fetch URLs"),
        ("file:///tmp/voice.wav", "does not fetch URLs"),
        ("data:audio/wav,abc", "not base64"),
        ("data:audio/wav;base64", "without data"),
        ("not base64!", "Invalid base64 ref_audio"),
    ] {
        let error = decode_base64(value, "ref_audio").unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains(part), "{value}: {}", error.message);
    }
}

#[test]
fn a_reference_recording_has_a_sensible_length() {
    let wav = |seconds: f32| {
        let samples = vec![0.1f32; (seconds * 8000.0) as usize];
        BASE64_STANDARD.encode(crate::audio::write_wav_bytes(&samples, 8000).unwrap())
    };
    let (samples, rate) = decode_reference(&wav(2.0), "ref_audio").unwrap();
    assert_eq!((samples.len(), rate), (16000, 8000));
    // Brought from a peak of 0.1 to the level of the shipped voices.
    assert!(samples.iter().all(|s| (s - REFERENCE_PEAK).abs() < 1e-3));
    let silence =
        BASE64_STANDARD.encode(crate::audio::write_wav_bytes(&[0.0; 16000], 8000).unwrap());
    let error = decode_reference(&silence, "ref_audio").unwrap_err();
    assert!(error.message.contains("is silent"), "{}", error.message);
    for (audio, part) in [
        (wav(0.5), "is 0.5 s long"),
        (wav(61.0), "is 61.0 s long"),
        (wav(0.0), "contains no audio"),
        (String::new(), "contains no audio"),
        (
            BASE64_STANDARD.encode(b"just some text, no audio in here at all"),
            "Unrecognized audio format",
        ),
    ] {
        let error = decode_reference(&audio, "ref_audio").unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains(part), "{}", error.message);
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
        clone = req.has_reference(),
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
    if req.has_reference() || req.speed != 1.0 {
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
        ("ref_audio", json!("audio")),
        ("reference_audio", json!("audio")),
        ("references", json!([{"audio": "audio"}])),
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

/// A voice given by a recording: what cloning needs from it.
///
/// Stores the speaker embedding as `Vec<f32>` instead of `Tensor` so that
/// it is `Send + Sync` (required for `tokio::task::spawn_blocking`
/// with the tch backend whose raw tensor pointers are not thread-safe).
pub struct ReferenceVoice {
    /// X-vector speaker embedding data, or zeros without a speaker encoder.
    speaker_embedding: Vec<f32>,
    /// The recording for the model to continue (ICL mode). Without it the
    /// speaker embedding alone gives the voice (x-vector mode).
    prompt: Option<ReferencePrompt>,
}

/// A recording as the model's prompt takes it.
struct ReferencePrompt {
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
        let mut instruction = req.instructions.as_deref().unwrap_or_default();
        let (clone_data, tag) = {
            let mut models = lock_models(&state);
            // A voice given by a recording, unless the request brings its own.
            let presets = models.inference.preset_voices();
            let sample = req.reference()?;
            let named = match sample {
                Some(_) => None,
                None => models
                    .voices
                    .resolve(&req.voice, &presets)
                    .map(|(name, voice)| (name.to_owned(), voice.language.clone())),
            };
            let cloning = sample.is_some() || named.is_some();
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
            // OpenAI clients send `instructions` with any voice. A voice that
            // cannot follow them speaks without, as OpenAI's own models
            // without that ability do. Asking for it together with a
            // recording, or through this server's own style options, stays
            // an error.
            let follows = !cloning && follows_instructions(models.inference.config());
            if !instruction.trim().is_empty()
                && !follows
                && sample.is_none()
                && !req.prosody.expressive
            {
                tracing::warn!(
                    voice = %req.voice,
                    "Ignoring instructions: this voice does not follow style instructions"
                );
                instruction = "";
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
            } else if let Some(sample) = &sample {
                Some(Reference::Sample(
                    models.request_voice(sample, tag.as_deref())?,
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
            match &cd.prompt {
                Some(prompt) => models.inference.generate_with_icl(
                    &chunk.text,
                    &prompt.text,
                    &prompt.codes,
                    &embedding,
                    language,
                    0.9,
                    50,
                    2048,
                )?,
                None => models.inference.generate_with_xvector(
                    &chunk.text,
                    &embedding,
                    language,
                    0.9,
                    50,
                    2048,
                )?,
            }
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
