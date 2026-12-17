// SPDX-License-Identifier: Apache-2.0

//! Opt-in end-to-end smoke test for preset speech, using the local CPU model.
#![cfg(feature = "tch-backend")]

use axum::{body::to_bytes, extract::State, Json};
use base64::{engine::general_purpose::STANDARD, Engine};
use qwen3_tts_rs::{
    api::routes::{speech, AppState, Models},
    audio::load_wav_bytes,
    inference::TTSInference,
    tensor::Device,
};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{Arc, Mutex};

async fn synthesize(state: AppState, body: Value) -> Vec<u8> {
    let request = serde_json::from_value(body).unwrap();
    let response = speech(State(state), Json(request))
        .await
        .unwrap_or_else(|e| panic!("{}", e.message));
    assert_eq!(response.status(), 200);
    to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap()
        .to_vec()
}

#[tokio::test]
#[ignore = "requires models/Qwen3-TTS-12Hz-1.7B-CustomVoice and CPU inference"]
async fn vivian_expressive_wav_and_stream() {
    let path = Path::new("models/Qwen3-TTS-12Hz-1.7B-CustomVoice");
    let state = Arc::new(Mutex::new(Models {
        inference: TTSInference::new(path, Device::Cpu).unwrap(),
        speaker_encoder: None,
        audio_encoder: None,
    }));
    let wav = synthesize(
        state.clone(),
        json!({
            "input": "不過，還有機會。", "language": "chinese", "voice": "vivian",
            "expressive": true, "max_pause_ms": 250
        }),
    )
    .await;
    let (samples, sr) = load_wav_bytes(&wav).unwrap();
    assert_eq!(sr, 24000);
    assert!(samples.iter().any(|s| s.abs() > 0.01));

    let stream = synthesize(
        state,
        json!({
            "input": "真的嗎？太好了！", "language": "chinese", "voice": "vivian",
            "expressive": true, "stream": true, "response_format": "pcm"
        }),
    )
    .await;
    let events: Vec<Value> = std::str::from_utf8(&stream)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(events.len(), 3);
    for delta in &events[..2] {
        assert_eq!(delta["type"], "speech.audio.delta");
        let pcm = STANDARD.decode(delta["delta"].as_str().unwrap()).unwrap();
        assert_eq!(pcm.len() % 2, 0);
        assert!(pcm.iter().any(|b| *b != 0));
    }
    assert_eq!(events[2]["type"], "speech.audio.done");
}
