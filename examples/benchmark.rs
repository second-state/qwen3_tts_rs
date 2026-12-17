// SPDX-License-Identifier: Apache-2.0

//! Measure deterministic end-to-end synthesis separately from model loading.

use clap::Parser;
use qwen3_tts_rs::{audio::write_wav_file, inference::TTSInference, tensor::Device};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// CustomVoice directory with a speech_tokenizer.
    model_path: PathBuf,
    /// Maximum codec frames per call, with 12.5 frames per second.
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(i64).range(1..))]
    frames: i64,
    /// Number of calls with the same model and prompt.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    runs: u32,
    /// Save the last waveform for comparison.
    #[arg(long)]
    output: Option<String>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = Device::select(&args.device)?;
    println!("Device: {device}");
    let start = Instant::now();
    let model = TTSInference::new(&args.model_path, device)?;
    anyhow::ensure!(
        model.has_vocoder(),
        "Benchmark requires a working speech_tokenizer"
    );
    let text = "你有沒有想過，為什麼同樣一句話，有些人說起來特別生動？今天我們就來做個小實驗，仔細聽聽看，每一次的停頓和語調有什麼不同。";
    let synthesize = || model.generate_with_params(text, "Vivian", "chinese", 0.0, 0, args.frames);
    #[cfg(not(feature = "mlx"))]
    println!("Load: {:.3}s", start.elapsed().as_secs_f64());
    #[cfg(feature = "mlx")]
    {
        println!("MLX setup: {:.3}s", start.elapsed().as_secs_f64());
        // MLX defers loading and casting weights. Exercise both decoders and
        // the vocoder through waveform extraction before starting run 1.
        let warmup = Instant::now();
        synthesize()?;
        qwen3_tts_rs::backend::mlx::stream::synchronize();
        println!(
            "MLX warmup (including lazy loads): {:.3}s",
            warmup.elapsed().as_secs_f64()
        );
    }
    for run in 1..=args.runs {
        let start = Instant::now();
        let (samples, sr) = synthesize()?;
        let elapsed = start.elapsed().as_secs_f64();
        // A short frame limit can end inside the initial silence.
        anyhow::ensure!(
            sr > 0 && !samples.is_empty() && samples.iter().all(|s| s.is_finite()),
            "expected a non-empty waveform with finite samples and a positive sample rate"
        );
        let duration = samples.len() as f64 / sr as f64;
        println!(
            "Run {run}: {elapsed:.3}s for {duration:.3}s audio, RTF {:.3}",
            elapsed / duration
        );
        if run == args.runs {
            if let Some(output) = &args.output {
                write_wav_file(output, &samples, sr)?;
            }
        }
    }
    Ok(())
}
