// SPDX-License-Identifier: Apache-2.0

//! Opt-in integration test with real weights. Set QWEN3_TTS_TEST_DEVICE to
//! cuda:0 or metal to include accelerator-specific decoder paths.

use qwen3_tts_rs::{inference::TTSInference, tensor::Device};
use std::path::Path;
use std::time::{Duration, Instant};

#[test]
#[ignore = "requires models/Qwen3-TTS-12Hz-1.7B-CustomVoice"]
fn profiling_preserves_greedy_audio_and_counts_actual_steps() {
    let path = Path::new("models/Qwen3-TTS-12Hz-1.7B-CustomVoice");
    let name = std::env::var("QWEN3_TTS_TEST_DEVICE").unwrap_or_else(|_| "cpu".into());
    let model = TTSInference::new(path, Device::select(&name).unwrap()).unwrap();
    assert!(model.has_vocoder());
    let text = "你有沒有想過，聲音也有表情？";
    let expected = model
        .generate_with_params(text, "Vivian", "chinese", 0., 0, 2)
        .unwrap();
    for frames in [2, 1] {
        let start = Instant::now();
        let (samples, sr, p) = model
            .generate_profiled(text, "Vivian", "chinese", 0., 0, frames)
            .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(sr, 24000);
        assert_eq!(samples.len(), frames as usize * 1920);
        if frames == 2 {
            assert_eq!(samples, expected.0);
        }
        assert_eq!(p.frames, frames as usize);
        assert_eq!(p.decode_steps, p.frames - 1);
        assert_eq!(p.predictor_steps, p.frames * 15);
        assert_eq!(p.talker_decode.is_zero(), frames == 1);
        assert_eq!(p.repetition_penalty.is_zero(), frames == 1);
        let stages = [
            p.tokenization,
            p.embedding,
            p.prefill,
            p.code_predictor,
            p.sampling,
            p.vocoder,
        ];
        assert!(stages.iter().all(|d| !d.is_zero()));
        assert!(
            stages.iter().sum::<Duration>() + p.talker_decode + p.repetition_penalty <= elapsed
        );
        let first = p.first_frame.unwrap();
        assert!(first >= p.tokenization + p.embedding + p.prefill);
        assert!(first + p.vocoder <= elapsed);
    }
}
