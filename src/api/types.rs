// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Request/response types for the OpenAI-compatible TTS API.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};

/// Maximum input text length in characters.
pub const MAX_INPUT_LENGTH: usize = 4096;

/// Maximum overall style instruction length before it is copied per utterance.
pub const MAX_INSTRUCTION_LENGTH: usize = 1024;

/// OpenAI-compatible speech synthesis request.
#[derive(Debug, Deserialize)]
pub struct SpeechRequest {
    /// Text to synthesize (max 4096 characters).
    pub input: String,

    /// Voice name. Accepts OpenAI voice names (alloy, echo, fable, onyx, nova, shimmer)
    /// or Qwen3 speaker names directly (serena, vivian, ryan, etc.).
    #[serde(default = "default_voice")]
    pub voice: String,

    /// Model name (accepted for compatibility, ignored).
    #[serde(default)]
    pub model: Option<String>,

    /// Output audio format: "wav" (default), "pcm", "mp3", "flac", "ogg" or "opus".
    #[serde(default = "default_response_format")]
    pub response_format: String,

    /// Speed multiplier (0.25 to 4.0, default 1.0).
    #[serde(default = "default_speed")]
    pub speed: f32,

    /// Enable SSE streaming (default false). Requires response_format "pcm".
    #[serde(default)]
    pub stream: bool,

    /// Emit PCM every N generated frames (1 to 64) for preset SSE speech.
    #[serde(default)]
    pub stream_frames: Option<usize>,

    /// Language by name ("chinese") or code ("zh", "zh-TW", "yue"), or
    /// "auto". Without one, a reference voice uses its own language or the
    /// language of the text, and a preset uses "english".
    #[serde(default)]
    pub language: Option<String>,

    /// Voice instruction for controlling speech style (e.g. "Speak in an urgent voice").
    #[serde(default)]
    pub instructions: Option<String>,

    /// Optional per-sentence style and pause settings.
    #[serde(flatten)]
    pub prosody: super::prosody::Prosody,

    /// Optional paragraph emotions, speaking pace and emphasis phrases.
    #[serde(flatten)]
    pub narration: super::narration::Narration,

    /// Base64 WAV for measuring pitch variation and pauses in preset speech.
    #[serde(default)]
    pub prosody_reference: Option<String>,

    /// Base64-encoded reference audio for voice cloning (ICL mode).
    /// Must be accompanied by `audio_sample_text` with the reference transcript.
    #[serde(default)]
    pub audio_sample: Option<String>,

    /// Transcript of the reference audio (required for voice cloning).
    /// Voice cloning uses ICL (in-context learning) mode, which conditions generation
    /// on both the reference audio codec tokens and this text transcript.
    #[serde(default)]
    pub audio_sample_text: Option<String>,
}

fn default_voice() -> String {
    "alloy".to_string()
}

fn default_response_format() -> String {
    "wav".to_string()
}

fn default_speed() -> f32 {
    1.0
}

/// Map OpenAI voice names to Qwen3 speaker names.
/// If the voice is already a Qwen3 speaker name, pass it through.
pub fn map_voice(voice: &str) -> &str {
    match voice.to_lowercase().as_str() {
        "alloy" => "serena",
        "echo" => "ryan",
        "fable" => "vivian",
        "onyx" => "eric",
        "nova" => "ono_anna",
        "shimmer" => "sohee",
        // Pass through Qwen3 native speaker names
        other => {
            // Return original voice string for native names
            // We leak a check here to just return the input
            let _ = other;
            voice
        }
    }
}

/// The Qwen3 voices that can stand in for an OpenAI voice name, best first:
/// the one [`map_voice`] gives, then others of the same kind. A server whose
/// voices come from a folder uses the first one it has. Empty for any other
/// name.
pub fn voice_choices(voice: &str) -> &'static [&'static str] {
    match voice.to_lowercase().as_str() {
        "alloy" => &["serena", "vivian"],
        "echo" => &["ryan", "aiden"],
        "fable" => &["vivian", "serena"],
        "onyx" => &["eric", "aiden", "uncle_fu", "ryan"],
        "nova" => &["ono_anna", "vivian", "serena"],
        "shimmer" => &["sohee", "serena", "vivian"],
        _ => &[],
    }
}

#[test]
fn every_openai_voice_starts_with_its_qwen3_voice() {
    for name in ["alloy", "echo", "fable", "onyx", "nova", "shimmer"] {
        assert_eq!(voice_choices(name)[0], map_voice(name), "{name}");
    }
    assert!(voice_choices("vivian").is_empty());
}

/// SSE event for streaming audio.
#[derive(Debug, Serialize)]
pub struct SseAudioDelta {
    /// Event type: "speech.audio.delta"
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Base64-encoded PCM audio data.
    pub delta: String,
}

/// SSE event signaling end of audio stream.
#[derive(Debug, Serialize)]
pub struct SseAudioDone {
    /// Event type: "speech.audio.done"
    #[serde(rename = "type")]
    pub event_type: &'static str,
}

/// SSE error event.
#[derive(Debug, Serialize)]
pub struct SseError {
    /// Event type: "error"
    #[serde(rename = "type")]
    pub event_type: &'static str,
    /// Error message.
    pub error: String,
}

/// Health check response.
#[derive(Serialize)]
pub struct HealthResponse {
    /// Status string.
    pub status: &'static str,
}

/// Model info for the /v1/models endpoint.
#[derive(Serialize)]
pub struct ModelInfo {
    /// Model identifier.
    pub id: &'static str,
    /// Object type.
    pub object: &'static str,
    /// Model owner.
    pub owned_by: &'static str,
}

/// Models list response.
#[derive(Serialize)]
pub struct ModelsResponse {
    /// Object type.
    pub object: &'static str,
    /// List of models.
    pub data: Vec<ModelInfo>,
}

/// A voice for the /v1/voices endpoint.
#[derive(Serialize)]
pub struct VoiceInfo {
    /// The name a request gives in `voice`.
    pub id: String,
    /// `preset` for a speaker of the model, `reference` for a voice given
    /// by a recording.
    pub kind: &'static str,
    /// The language used when a request with this voice names none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The languages the voice has a recording of its own for.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub languages: Vec<String>,
}

/// Voices list response.
#[derive(Serialize)]
pub struct VoicesResponse {
    /// Object type.
    pub object: &'static str,
    /// Reference voices first, then the model's preset speakers.
    pub data: Vec<VoiceInfo>,
    /// The reference voice that answers to OpenAI's voice names the server
    /// has no voice for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default: Option<String>,
}

/// API error type with OpenAI-compatible error response format.
pub struct ApiError {
    /// HTTP status code.
    pub status: StatusCode,
    /// Error message.
    pub message: String,
}

impl ApiError {
    /// Create a 400 Bad Request error.
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    /// Create a 500 Internal Server Error.
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": {
                "message": self.message,
                "type": "invalid_request_error",
                "code": null
            }
        });
        (self.status, axum::Json(body)).into_response()
    }
}

impl From<crate::error::Qwen3TTSError> for ApiError {
    fn from(e: crate::error::Qwen3TTSError) -> Self {
        // A rejected request value is the caller's to correct.
        match e {
            crate::error::Qwen3TTSError::InvalidInput(_) => ApiError::bad_request(e.to_string()),
            _ => ApiError::internal(e.to_string()),
        }
    }
}
