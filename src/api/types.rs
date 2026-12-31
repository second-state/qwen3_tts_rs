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
    /// or Qwen3 speaker names directly (serena, vivian, ryan, etc.). OpenAI's
    /// object form, `{"id": "serena"}`, names the same voices.
    #[serde(default = "default_voice", deserialize_with = "voice_name")]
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

    /// A reference recording for this request: the speech is in its voice.
    /// The bytes of an audio file (WAV, MP3, FLAC, Ogg, M4A, WebM) in
    /// base64, bare or as a `data:` URL. The name is the one the Qwen3-TTS
    /// Python API and other OpenAI-style servers use.
    #[serde(default)]
    pub ref_audio: Option<String>,

    /// What the reference recording says. With it the model continues the
    /// recording (ICL mode), which copies voice and accent best. Without it
    /// only the speaker embedding of the recording is used, which needs a
    /// Base model.
    #[serde(default)]
    pub ref_text: Option<String>,

    /// Use only the speaker embedding of the recording, also when a
    /// transcript is given.
    #[serde(default)]
    pub x_vector_only_mode: bool,

    /// The recording as a list of `{"audio", "text"}`, the form of Fish
    /// Audio's API. One entry is supported.
    #[serde(default)]
    pub references: Vec<ReferenceItem>,

    /// `ref_audio` under the name some hosted Qwen3-TTS APIs use.
    #[serde(default)]
    pub reference_audio: Option<String>,

    /// `ref_text` under that naming.
    #[serde(default)]
    pub reference_text: Option<String>,

    /// The earlier name of `ref_audio`.
    #[serde(default)]
    pub audio_sample: Option<String>,

    /// The earlier name of `ref_text`.
    #[serde(default)]
    pub audio_sample_text: Option<String>,
}

/// One entry of `references` in a [`SpeechRequest`].
#[derive(Debug, Deserialize)]
pub struct ReferenceItem {
    /// The audio file in base64, bare or as a `data:` URL.
    pub audio: String,
    /// What the recording says.
    #[serde(default)]
    pub text: Option<String>,
}

/// The reference recording of a request, whichever fields carried it.
#[derive(Debug, PartialEq)]
pub struct ReferenceInput<'a> {
    /// The audio file in base64, bare or as a `data:` URL.
    pub audio: &'a str,
    /// What the recording says, when the model is to continue the recording.
    pub text: Option<&'a str>,
    /// The request field the audio came in, for error messages.
    pub field: &'static str,
}

impl SpeechRequest {
    /// Whether the request brings a reference recording.
    pub fn has_reference(&self) -> bool {
        self.ref_audio.is_some()
            || self.reference_audio.is_some()
            || self.audio_sample.is_some()
            || !self.references.is_empty()
    }

    /// The reference recording and its transcript, from `ref_audio` and
    /// `ref_text`, from `reference_audio` and `reference_text`, from
    /// `audio_sample` and `audio_sample_text`, or from the one entry of
    /// `references`.
    pub fn reference(&self) -> Result<Option<ReferenceInput<'_>>, ApiError> {
        if self.references.len() > 1 {
            return Err(ApiError::bad_request(
                "One reference recording per request is supported: send one entry in references",
            ));
        }
        let entry = self.references.first();
        let mut sources = [
            ("ref_audio", self.ref_audio.as_deref()),
            ("reference_audio", self.reference_audio.as_deref()),
            ("audio_sample", self.audio_sample.as_deref()),
            ("references", entry.map(|item| item.audio.as_str())),
        ]
        .into_iter()
        .filter_map(|(field, audio)| audio.map(|audio| (field, audio)));
        // A blank transcript counts as none.
        fn filled(text: Option<&str>) -> Option<&str> {
            text.filter(|text| !text.trim().is_empty())
        }
        let text = filled(self.ref_text.as_deref())
            .or(filled(self.reference_text.as_deref()))
            .or(filled(self.audio_sample_text.as_deref()))
            .or(filled(entry.and_then(|item| item.text.as_deref())));
        let Some((field, audio)) = sources.next() else {
            return match text {
                Some(_) => Err(ApiError::bad_request(
                    "ref_text is the transcript of a reference recording: send the recording as ref_audio",
                )),
                None => Ok(None),
            };
        };
        if let Some((other, _)) = sources.next() {
            return Err(ApiError::bad_request(format!(
                "Send the reference recording once: both {field} and {other} are set"
            )));
        }
        Ok(Some(ReferenceInput {
            audio,
            text: text.filter(|_| !self.x_vector_only_mode),
            field,
        }))
    }
}

/// `voice` as a name or as OpenAI's object form `{"id": "<name>"}`.
fn voice_name<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Voice {
        Name(String),
        Object { id: String },
    }
    Ok(match Voice::deserialize(deserializer)? {
        Voice::Name(name) | Voice::Object { id: name } => name,
    })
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
        // The voices OpenAI added later.
        "coral" | "marin" => "vivian",
        "sage" => "serena",
        "ash" | "cedar" => "aiden",
        "ballad" | "verse" => "ryan",
        // Pass through Qwen3 native speaker names
        other => {
            // Return original voice string for native names
            // We leak a check here to just return the input
            let _ = other;
            voice
        }
    }
}

/// The voice names of OpenAI's speech API. Each maps to a Qwen3 voice, so a
/// client written for OpenAI works unchanged.
pub const OPENAI_VOICES: [&str; 13] = [
    "alloy", "ash", "ballad", "coral", "echo", "fable", "onyx", "nova", "sage", "shimmer", "verse",
    "marin", "cedar",
];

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
        "coral" | "marin" => &["vivian", "serena"],
        "sage" => &["serena", "vivian"],
        "ash" | "cedar" => &["aiden", "ryan"],
        "ballad" | "verse" => &["ryan", "aiden"],
        _ => &[],
    }
}

#[test]
fn every_openai_voice_starts_with_its_qwen3_voice() {
    for name in OPENAI_VOICES {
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
#[derive(Debug)]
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

#[test]
fn voice_is_a_name_or_an_object_with_an_id() {
    let parse = |json: &str| serde_json::from_str::<SpeechRequest>(json);
    assert_eq!(parse(r#"{"input":"Hi"}"#).unwrap().voice, "alloy");
    assert_eq!(
        parse(r#"{"input":"Hi","voice":"serena"}"#).unwrap().voice,
        "serena"
    );
    assert_eq!(
        parse(r#"{"input":"Hi","voice":{"id":"serena"}}"#)
            .unwrap()
            .voice,
        "serena"
    );
    assert!(parse(r#"{"input":"Hi","voice":{"name":"serena"}}"#).is_err());
    assert!(parse(r#"{"input":"Hi","voice":7}"#).is_err());
}

#[test]
fn the_reference_recording_comes_in_one_of_three_forms() {
    let reference = |json: serde_json::Value| {
        let mut body = serde_json::json!({"input": "Hi"});
        body.as_object_mut()
            .unwrap()
            .extend(json.as_object().unwrap().clone());
        let req: SpeechRequest = serde_json::from_value(body).unwrap();
        let found = req
            .reference()
            .map(|r| r.map(|r| (r.audio.to_owned(), r.text.map(str::to_owned), r.field)))
            .map_err(|e| e.message);
        (req.has_reference(), found)
    };
    let json = |text: &str| serde_json::from_str::<serde_json::Value>(text).unwrap();
    let both = |field| Ok(Some(("QQ==".to_owned(), Some("Hello.".to_owned()), field)));
    let alone = |field| Ok(Some(("QQ==".to_owned(), None, field)));

    // A plain OpenAI request has none.
    assert_eq!(reference(json("{}")), (false, Ok(None)));
    assert_eq!(
        reference(json(r#"{"ref_audio":"QQ==","ref_text":"Hello."}"#)),
        (true, both("ref_audio"))
    );
    assert_eq!(
        reference(json(
            r#"{"audio_sample":"QQ==","audio_sample_text":"Hello."}"#
        )),
        (true, both("audio_sample"))
    );
    assert_eq!(
        reference(json(
            r#"{"reference_audio":"QQ==","reference_text":"Hello."}"#
        )),
        (true, both("reference_audio"))
    );
    assert_eq!(
        reference(json(r#"{"references":[{"audio":"QQ==","text":"Hello."}]}"#)),
        (true, both("references"))
    );
    // The transcript is optional, and a blank one counts as none.
    assert_eq!(
        reference(json(r#"{"ref_audio":"QQ=="}"#)),
        (true, alone("ref_audio"))
    );
    assert_eq!(
        reference(json(r#"{"ref_audio":"QQ==","ref_text":"  "}"#)),
        (true, alone("ref_audio"))
    );
    assert_eq!(
        reference(json(r#"{"references":[{"audio":"QQ=="}]}"#)),
        (true, alone("references"))
    );
    assert_eq!(
        reference(json(
            r#"{"ref_audio":"QQ==","ref_text":"Hello.","x_vector_only_mode":true}"#
        )),
        (true, alone("ref_audio"))
    );
    // Mistakes are named.
    for (body, part) in [
        (
            r#"{"ref_audio":"QQ==","audio_sample":"QQ=="}"#,
            "both ref_audio and audio_sample",
        ),
        (
            r#"{"references":[{"audio":"QQ=="},{"audio":"QQ=="}]}"#,
            "One reference recording",
        ),
        (
            r#"{"ref_text":"Hello."}"#,
            "send the recording as ref_audio",
        ),
    ] {
        let (_, found) = reference(json(body));
        assert!(found.clone().unwrap_err().contains(part), "{found:?}");
    }
}
