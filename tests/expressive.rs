// SPDX-License-Identifier: Apache-2.0

//! Opt-in end-to-end smoke test for preset speech, using the local CPU model.
//! Set QWEN3_TTS_TEST_PRECISION to fp16, bf16 or int8 to exercise reduced precision.
#![cfg(feature = "tch-backend")]

use axum::{body::to_bytes, extract::State, Json};
use base64::{engine::general_purpose::STANDARD, Engine};
use clap::ValueEnum;
use qwen3_tts_rs::{
    api::routes::{speech, AppState, Models},
    audio::load_wav_bytes,
    inference::TTSInference,
    tensor::{Device, Precision},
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

fn sse_events(response: &[u8]) -> Vec<Value> {
    std::str::from_utf8(response)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test]
#[ignore = "requires models/Qwen3-TTS-12Hz-1.7B-CustomVoice and CPU inference"]
async fn vivian_expressive_wav_and_stream() {
    let path = Path::new("models/Qwen3-TTS-12Hz-1.7B-CustomVoice");
    let inference = match std::env::var("QWEN3_TTS_TEST_PRECISION") {
        Ok(name) => {
            let precision = Precision::from_str(&name, false).unwrap();
            let model = TTSInference::new_with_precision(path, Device::Cpu, precision).unwrap();
            assert_eq!(model.precision(), precision);
            model
        }
        Err(_) => TTSInference::new(path, Device::Cpu).unwrap(),
    };
    assert!(inference.has_vocoder());
    let state = Arc::new(Mutex::new(Models {
        inference,
        speaker_encoder: None,
        audio_encoder: None,
    }));
    // Validate before returning the SSE response, without polling its body.
    for (voice, expected) in [("missing", 400), ("ViViAn", 200), ("Fable", 200)] {
        let req = serde_json::from_value(json!({
            "input": "Hello", "voice": voice, "stream": true,
            "response_format": "pcm", "stream_frames": 1
        }))
        .unwrap();
        let status = match speech(State(state.clone()), Json(req)).await {
            Ok(response) => response.status(),
            Err(error) => error.status,
        };
        assert_eq!(status, expected, "{voice}");
    }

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
        state.clone(),
        json!({
            "input": "真的嗎？太好了！", "language": "chinese", "voice": "vivian",
            "expressive": true, "stream": true, "response_format": "pcm"
        }),
    )
    .await;
    let events = sse_events(&stream);
    assert_eq!(events.len(), 3);
    for delta in &events[..2] {
        assert_eq!(delta["type"], "speech.audio.delta");
        let pcm = STANDARD.decode(delta["delta"].as_str().unwrap()).unwrap();
        assert_eq!(pcm.len() % 2, 0);
        assert!(pcm.iter().any(|b| *b != 0));
    }
    assert_eq!(events[2]["type"], "speech.audio.done");

    // Both checks must run before decoding the invalid prosody reference.
    for (field, value, expected) in [
        ("instructions", "語".repeat(1025), "1024"),
        ("instructions", "語".repeat(1024), "Invalid base64"),
        ("audio_sample", "unused".into(), "audio_sample"),
    ] {
        let mut body = json!({
            "input": "Hello\nWorld", "stream": true, "response_format": "pcm",
            "prosody_reference": "not base64"
        });
        body[field] = json!(value);
        let request = serde_json::from_value(body).unwrap();
        let err = speech(State(state.clone()), Json(request))
            .await
            .unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.contains(expected), "{}", err.message);
    }

    // V2 keeps the sentence boundaries in full responses and both SSE modes.
    let mut v2 = json!({
        "input": "真的嗎？只要三分鐘！", "language": "chinese", "voice": "vivian",
        "expressive_v2": true, "prosody_reference": STANDARD.encode(&wav)
    });
    let full = synthesize(state.clone(), v2.clone()).await;
    let (samples, sr) = load_wav_bytes(&full).unwrap();
    assert_eq!(sr, 24000);
    assert!(samples.iter().any(|s| s.abs() > 0.01));
    v2["stream"] = json!(true);
    v2["response_format"] = json!("pcm");
    for frames in [None, Some(4)] {
        if let Some(size) = frames {
            v2["stream_frames"] = json!(size);
            v2["max_pause_ms"] = json!(0);
        }
        let response = synthesize(state.clone(), v2.clone()).await;
        let mut events = sse_events(&response);
        assert_eq!(events.pop().unwrap()["type"], "speech.audio.done");
        if frames.is_none() {
            assert_eq!(events.len(), 2);
        } else {
            assert!(events.len() > 2);
        }
        assert!(
            events
                .iter()
                .all(|e| e["type"] == "speech.audio.delta"
                    && !e["delta"].as_str().unwrap().is_empty())
        );
    }

    let incremental = synthesize(
        state,
        json!({
            "input":"你猜，信裡說了什麼？", "voice":"vivian", "language":"chinese",
            "stream":true,"response_format":"pcm","stream_frames":4,
            "instructions":"像朋友聊天。","emotions":["好奇"],"emphasis":["信裡"],
            "pace":"brisk","prosody_reference":STANDARD.encode(&wav)
        }),
    )
    .await;
    let mut events = sse_events(&incremental);
    assert_eq!(events.pop().unwrap()["type"], "speech.audio.done");
    assert!(events.len() > 1);
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["type"], "speech.audio.delta");
        let pcm = STANDARD.decode(event["delta"].as_str().unwrap()).unwrap();
        assert_eq!(pcm.len() % (1920 * 2), 0);
        assert!((1..=4 * 1920 * 2).contains(&pcm.len()));
        if i + 1 < events.len() {
            assert_eq!(pcm.len(), 4 * 1920 * 2);
        }
    }
}
