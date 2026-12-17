// SPDX-License-Identifier: Apache-2.0

//! Measure deterministic end-to-end synthesis separately from model loading.

use anyhow::Context;
use clap::Parser;
use qwen3_tts_rs::{
    audio::write_wav_file,
    inference::TTSInference,
    tensor::{Device, Precision, Tensor},
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Precision for the Talker, CodePredictor and KV caches.
    #[arg(long, value_enum, default_value_t)]
    precision: Precision,
    /// CustomVoice directory with a speech_tokenizer.
    model_path: PathBuf,
    /// Maximum codec frames per call, with 12.5 frames per second.
    #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(i64).range(1..))]
    frames: i64,
    /// Number of calls with the same model and prompt.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    runs: u32,
    /// Chinese text for Vivian. Defaults to a fixed narration prompt.
    #[arg(long)]
    text: Option<String>,
    /// Save the last waveform for comparison.
    #[arg(long)]
    output: Option<String>,
    /// Compare all three precisions and save one WAV per precision in this directory.
    #[arg(long, conflicts_with_all = ["precision", "output"])]
    compare_dir: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = Device::select(&args.device)?;
    if let Some(dir) = &args.compare_dir {
        std::fs::create_dir_all(dir)?;
        let mut results = Vec::new();
        for precision in [Precision::Fp32, Precision::Fp16, Precision::Bf16] {
            // Drop each model before loading the next. Keep only the last waveform.
            let result = measure(&args, device, precision)
                .with_context(|| format!("benchmarking {precision} on {device}"))?;
            let path = dir.join(format!("{precision}.wav"));
            write_wav_file(
                path.to_str().context("invalid output path")?,
                &result.samples,
                result.sr,
            )?;
            results.push(result);
        }
        println!("\nPrecision   Mean(s)  Audio(s)    RTF   RMS(dBFS)  Clipped   Spectrum RMSE vs FP32 (dB)");
        for result in &results {
            let delta = spectral_rmse_db(&results[0].samples, &result.samples)?;
            let (rms, clipped) = levels(&result.samples);
            println!(
                "{:9} {:8.3} {:9.3} {:7.3} {:10.2} {:8} {:12.2}",
                result.precision.to_string(),
                result.mean,
                result.samples.len() as f64 / result.sr as f64,
                result.rtf,
                rms,
                clipped,
                delta
            );
        }
        println!(
            "Compare the WAVs in {} by ear. Spectral change also reflects timing differences.",
            dir.display()
        );
    } else {
        let result = measure(&args, device, args.precision)?;
        if let Some(path) = &args.output {
            write_wav_file(path, &result.samples, result.sr)?;
        }
    }
    Ok(())
}

struct Measurement {
    precision: Precision,
    mean: f64,
    rtf: f64,
    samples: Vec<f32>,
    sr: u32,
}

fn measure(args: &Args, device: Device, precision: Precision) -> anyhow::Result<Measurement> {
    let text = args.text.as_deref().unwrap_or("你有沒有想過，為什麼同樣一句話，有些人說起來特別生動？今天我們就來做個小實驗，仔細聽聽看，每一次的停頓和語調有什麼不同。");
    anyhow::ensure!(!text.trim().is_empty(), "Input text is empty");
    println!("Device: {device}, precision: {precision}");
    let start = Instant::now();
    let model = TTSInference::new_with_precision(&args.model_path, device, precision)?;
    anyhow::ensure!(
        model.has_vocoder(),
        "Benchmark requires a working speech_tokenizer"
    );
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
    let mut total_time = 0.0;
    let mut total_audio = 0.0;
    let mut last = None;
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
        total_time += elapsed;
        total_audio += duration;
        last = Some((samples, sr));
    }
    let (samples, sr) = last.context("expected at least one benchmark run")?;
    Ok(Measurement {
        precision,
        mean: total_time / f64::from(args.runs),
        rtf: total_time / total_audio,
        samples,
        sr,
    })
}

fn levels(samples: &[f32]) -> (f64, usize) {
    let power = samples.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / samples.len() as f64;
    let clipped = samples.iter().filter(|s| s.abs() > 1.0).count();
    (10.0 * power.log10(), clipped)
}

// Compare the shared time span without time warping. A 1024-point Hann window
// gives magnitude ~256 for a bin-centered unit sine. Floor at -80 dBFS.
fn spectral_rmse_db(reference: &[f32], samples: &[f32]) -> anyhow::Result<f64> {
    let n = reference.len().min(samples.len());
    let window = Tensor::hann_window(1024, Device::Cpu);
    let spectrum = |x: &[f32]| {
        let mut data = x[..n].to_vec();
        data.resize(n.max(1024), 0.);
        let magnitude = Tensor::from_slice_f32(&data)
            .stft(1024, 256, 1024, &window, false, true, true)
            .abs();
        (magnitude / 256.).clamp_min(1e-4).log()
    };
    let mse = (spectrum(reference) - spectrum(samples))
        .pow_scalar(2.)
        .mean_all()
        .try_into_f64()
        .map_err(anyhow::Error::msg)?;
    Ok(mse.sqrt() * 20. / std::f64::consts::LN_10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_selects_its_own_precision_and_output() {
        let args = ["benchmark", "model", "--compare-dir", "clips"];
        assert!(Args::try_parse_from(args).is_ok());
        for extra in [["--precision", "bf16"], ["--output", "a.wav"]] {
            assert!(Args::try_parse_from(args.into_iter().chain(extra)).is_err());
        }
    }

    #[test]
    fn compare_shared_audio_including_short_silence() {
        Device::select("cpu").unwrap();
        let silence = [0.; 1920];
        let tone = [0.25; 1920];
        assert_eq!(spectral_rmse_db(&silence, &silence[..128]).unwrap(), 0.);
        assert_eq!(spectral_rmse_db(&tone, &tone[..1200]).unwrap(), 0.);
        assert!(spectral_rmse_db(&tone, &silence).unwrap() > 0.);
        assert_eq!(levels(&[1., -1.]), (0., 0));
        assert_eq!(levels(&[1.1, -1.1, 0.]).1, 2);
    }
}
