// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "tch-backend")]

use qwen3_tts_rs::{
    inference::TTSInference,
    tensor::{Device, Precision},
};
use std::{path::Path, time::Instant};

#[test]
#[ignore = "requires 1.7B CustomVoice on CPU"]
fn first_audio_and_greedy_waveform_parity() {
    tch::set_num_threads(4);
    let model = TTSInference::new_with_precision(
        Path::new("models/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
        Device::Cpu,
        Precision::Int8,
    )
    .unwrap();
    let text =
        "清晨，整座城市還在睡夢中，巷口的麵包店已經亮起了燈。小雨推開門，聞到一股熟悉的香味。";
    let style = "像在說故事，轉折前稍停。";
    let invalid =
        model.stream_with_instruct(text, "missing", "chinese", style, 0., 0, 1, 1, |_| {
            panic!("unavailable speakers must not emit PCM")
        });
    assert!(matches!(
        invalid,
        Err(qwen3_tts_rs::Qwen3TTSError::InvalidInput(_))
    ));
    let start = Instant::now();
    let mut first = None;
    let mut sizes = Vec::new();
    let mut pcm = Vec::new();
    let completed = model
        .stream_with_instruct(text, "vivian", "chinese", style, 0., 0, 81, 4, |block| {
            first.get_or_insert_with(|| start.elapsed());
            sizes.push(block.len());
            pcm.extend_from_slice(block);
            true
        })
        .unwrap();
    assert!(completed);
    let elapsed = start.elapsed();
    assert_eq!(sizes.len(), 21);
    assert_eq!(sizes[..20], [4 * 1920; 20]);
    assert_eq!(sizes[20], 1920);
    let start = Instant::now();
    let (reference, sr) = model
        .generate_with_instruct(text, "vivian", "chinese", style, 0., 0, 81)
        .unwrap();
    let full = start.elapsed();
    assert_eq!(sr, 24000);
    assert_eq!(pcm.len(), reference.len());
    let mut max = 0f32;
    let mut power = 0f64;
    for (&a, &b) in pcm.iter().zip(&reference) {
        assert!(a.is_finite() && b.is_finite());
        max = max.max((a - b).abs());
        power += f64::from(a - b).powi(2);
    }
    let rms = (power / pcm.len() as f64).sqrt();
    eprintln!(
        "first {:?}, streamed {elapsed:?}, offline {full:?}, max error {max}, RMS error {rms}",
        first.unwrap()
    );
    assert!(rms < 1e-4 && max < 0.005);
    let mut calls = 0;
    assert!(!model
        .stream_with_instruct(text, "vivian", "chinese", "", 0., 0, 12, 1, |block| {
            assert_eq!(block.len(), 1920);
            calls += 1;
            false
        })
        .unwrap());
    assert_eq!(calls, 1);
}
