// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI-compatible TTS API server for Qwen3 TTS.
//!
//! Usage:
//!   api_server <model_path> [--host 127.0.0.1] [--port 8080]
//!
//! Example:
//!   api_server ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice --port 8080

use clap::Parser;
use qwen3_tts_rs::api::routes::{self, AppState, Models};
use qwen3_tts_rs::audio_encoder::AudioEncoder;
use qwen3_tts_rs::inference::TTSInference;
use qwen3_tts_rs::speaker_encoder::SpeakerEncoder;
use qwen3_tts_rs::tensor::{Device, Precision};

use axum::routing::{get, post};
use axum::Router;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tower_http::trace::TraceLayer;

#[derive(Parser, Debug)]
#[command(name = "api_server", about = "OpenAI-compatible TTS API server")]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Decoder precision. `auto` is BF16 on the MLX GPU and FP32 elsewhere.
    /// INT8 quantizes linear weights (libtorch CPU or MLX GPU).
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    /// Path to the model directory
    model_path: String,

    /// Host address to bind to
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to listen on
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Folder of reference voices: `<name>.wav` with its transcript in
    /// `<name>.txt` and, optionally, a default language in `<name>.lang`.
    /// A request with `"voice": "<name>"` then speaks in that voice. A voice
    /// can have a recording per language (`<name>.en.wav`, `<name>.zh.wav`),
    /// and a file `default` names the voice for OpenAI's voice names.
    #[arg(long)]
    voices: Option<std::path::PathBuf>,

    /// Largest request body in megabytes. A request can carry a reference
    /// recording, which is a few megabytes as base64.
    #[arg(long, default_value_t = 32)]
    max_request_mb: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"))
                // The audio decoder logs a reference recording it cannot
                // read as an error. That is the client's mistake, and the
                // client gets it as HTTP 400.
                .add_directive("symphonia_core=off".parse().expect("a log directive")),
        )
        .init();

    let args = Args::parse();
    let model_path = Path::new(&args.model_path);

    let device = Device::select(&args.device)?;
    tracing::info!(
        "Device: {device}, precision: {}",
        args.precision.resolve(device)
    );

    // Load main inference model
    tracing::info!("Loading TTS model from: {}", model_path.display());
    let inference = TTSInference::new_with_precision(model_path, device, args.precision)?;

    // Try to load speaker encoder for voice cloning
    let speaker_encoder = {
        let se_config = inference.config().speaker_encoder_config.clone();
        match SpeakerEncoder::load(inference.weights(), &se_config, device) {
            Ok(se) => {
                tracing::info!("Speaker encoder loaded (voice cloning uses x-vectors)");
                Some(se)
            }
            Err(e) => {
                // Expected for CustomVoice models, which have no speaker encoder.
                tracing::info!(
                    "No speaker encoder ({e}). Voice cloning uses a zero speaker embedding"
                );
                None
            }
        }
    };

    // Try to load audio encoder for ICL voice cloning
    let audio_encoder = {
        let speech_tokenizer_path = model_path
            .join("speech_tokenizer")
            .join("model.safetensors");
        if speech_tokenizer_path.exists() {
            match AudioEncoder::load(&speech_tokenizer_path, device) {
                Ok(ae) => {
                    tracing::info!("Audio encoder loaded (ICL voice cloning enabled)");
                    Some(ae)
                }
                Err(e) => {
                    tracing::warn!("Audio encoder not available: {} (ICL mode disabled)", e);
                    None
                }
            }
        } else {
            tracing::info!("No speech_tokenizer found (ICL mode disabled)");
            None
        }
    };

    // Build shared state
    let mut models = Models::new(inference, speaker_encoder, audio_encoder);
    if let Some(dir) = &args.voices {
        let names = models.load_voices(dir)?;
        tracing::info!(
            "Reference voices from {}: {}",
            dir.display(),
            if names.is_empty() {
                "none".to_owned()
            } else {
                names.join(", ")
            }
        );
        if let Some(name) = models.default_voice() {
            tracing::info!("Default voice: {name}");
        }
    }
    let state: AppState = Arc::new(Mutex::new(models));

    // Build router
    let app = Router::new()
        .route("/health", get(routes::health))
        .route("/v1/models", get(routes::list_models))
        .route("/v1/voices", get(routes::list_voices))
        .route("/v1/audio/speech", post(routes::speech))
        .layer(axum::extract::DefaultBodyLimit::max(
            args.max_request_mb << 20,
        ))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let bind_addr = format!("{}:{}", args.host, args.port);
    tracing::info!("Starting API server on {}", bind_addr);

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
