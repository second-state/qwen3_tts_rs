// SPDX-License-Identifier: Apache-2.0

//! Measure end-to-end synthesis separately from model loading.

use anyhow::Context;
use clap::Parser;
use qwen3_tts_rs::{
    api::chunking::{chunk_text_streaming, FIRST_CHUNK_MAX, REST_CHUNK_MAX},
    audio::write_wav_file,
    inference::{InferenceProfile, TTSInference},
    tensor::{Device, Precision, Tensor},
};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    /// Compute device (auto, cpu, cuda, cuda:N or metal, depending on backend).
    #[arg(long, default_value = "auto")]
    device: String,
    /// Decoder precision. `auto` is BF16 on the MLX GPU and FP32 elsewhere.
    /// INT8 quantizes linear weights (libtorch CPU or MLX GPU).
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
    /// Break down synthesis time by stage. Adds synchronization on accelerators.
    #[arg(long)]
    profile: bool,
    /// Use normal preset speech sampling (temperature 0.9, top-k 50).
    #[arg(long, conflicts_with = "compare_dir")]
    sample: bool,
    /// Set libtorch CPU intra-op threads, or compare counts (e.g. 1,2,4,8).
    #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(i32).range(1..))]
    threads: Vec<i32>,
    /// Use the speech API's text chunks. The frame limit applies to each chunk.
    #[arg(long)]
    stream_chunks: bool,
    /// Chinese text for Vivian. Defaults to a fixed narration prompt.
    #[arg(long)]
    text: Option<String>,
    /// Save the last waveform for comparison.
    #[arg(long)]
    output: Option<String>,
    /// Compare floating-point precisions and save one WAV per precision in this directory.
    #[arg(long, conflicts_with_all = ["precision", "output"])]
    compare_dir: Option<PathBuf>,
    /// Compare FP32 and INT8 on libtorch CPU with --compare-dir.
    #[arg(long, requires = "compare_dir")]
    compare_int8: bool,
}

impl Args {
    fn validate(&self, device: Device) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.text.as_ref().is_some_and(|s| s.trim().is_empty()),
            "Input text is empty"
        );
        anyhow::ensure!(
            !self.compare_int8 || (cfg!(feature = "tch-backend") && device == Device::Cpu),
            "--compare-int8 requires the libtorch backend and --device cpu"
        );
        anyhow::ensure!(
            self.threads.is_empty() || device == Device::Cpu,
            "--threads requires --device cpu"
        );
        anyhow::ensure!(
            self.threads.len() <= 1 || (self.output.is_none() && self.compare_dir.is_none()),
            "use a single thread count with --output or --compare-dir"
        );
        Ok(())
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let device = Device::select(&args.device)?;
    args.validate(device)?;
    if let Some(&threads) = args.threads.first() {
        set_threads(threads)?;
    }
    if args.threads.len() > 1 {
        // INT8 creates a fixed-size CPU pool when the model is loaded.
        let shared_model = (args.precision != Precision::Int8)
            .then(|| load_model(&args, device, args.precision))
            .transpose()?;
        let mut results = Vec::new();
        for &threads in &args.threads {
            set_threads(threads)?;
            let result = match &shared_model {
                Some(model) => measure(&args, model)?,
                None => measure(&args, &load_model(&args, device, args.precision)?)?,
            };
            results.push((
                threads,
                result.mean,
                result.ttfa,
                result.mean_audio,
                result.rtf,
            ));
        }
        println!("\nCPU threads   Mean(s)  TTFA(s)  Audio(s)     RTF");
        for (threads, mean, ttfa, audio, rtf) in results {
            println!("{threads:11} {mean:9.3} {ttfa:8.3} {audio:9.3} {rtf:7.3}");
        }
    } else if let Some(dir) = &args.compare_dir {
        std::fs::create_dir_all(dir)?;
        let mut results = Vec::new();
        let precisions: &[Precision] = if args.compare_int8 {
            &[Precision::Fp32, Precision::Int8]
        } else {
            &[Precision::Fp32, Precision::Fp16, Precision::Bf16]
        };
        for &precision in precisions {
            // Drop each model before loading the next. Keep only the last waveform.
            let result = load_model(&args, device, precision)
                .and_then(|model| measure(&args, &model))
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
        let result = measure(&args, &load_model(&args, device, args.precision)?)?;
        if let Some(path) = &args.output {
            write_wav_file(path, &result.samples, result.sr)?;
        }
    }
    Ok(())
}

#[cfg(feature = "tch-backend")]
fn set_threads(threads: i32) -> anyhow::Result<()> {
    tch::set_num_threads(threads);
    anyhow::ensure!(
        tch::get_num_threads() == threads,
        "libtorch could not set {threads} threads"
    );
    Ok(())
}

#[cfg(feature = "mlx")]
fn set_threads(_: i32) -> anyhow::Result<()> {
    anyhow::bail!("--threads requires the libtorch CPU backend")
}

struct Measurement {
    precision: Precision,
    mean: f64,
    mean_audio: f64,
    ttfa: f64,
    rtf: f64,
    samples: Vec<f32>,
    sr: u32,
}

fn load_model(args: &Args, device: Device, precision: Precision) -> anyhow::Result<TTSInference> {
    println!("Device: {device}, precision: {}", precision.resolve(device));
    let start = Instant::now();
    let model = TTSInference::new_with_precision(&args.model_path, device, precision)?;
    anyhow::ensure!(
        model.has_vocoder(),
        "Benchmark requires a working speech_tokenizer"
    );
    #[cfg(not(feature = "mlx"))]
    println!("Load: {:.3}s", start.elapsed().as_secs_f64());
    #[cfg(feature = "mlx")]
    println!("MLX setup: {:.3}s", start.elapsed().as_secs_f64());
    Ok(model)
}

fn measure(args: &Args, model: &TTSInference) -> anyhow::Result<Measurement> {
    let text = args.text.as_deref().unwrap_or("你有沒有想過，為什麼同樣一句話，有些人說起來特別生動？今天我們就來做個小實驗，仔細聽聽看，每一次的停頓和語調有什麼不同。");
    let chunks = if args.stream_chunks {
        chunk_text_streaming(text, FIRST_CHUNK_MAX, REST_CHUNK_MAX)
    } else {
        vec![text.to_owned()]
    };
    let (temperature, top_k) = if args.sample { (0.9, 50) } else { (0.0, 0) };
    let synthesize = |chunk: &str| {
        model.generate_with_params(chunk, "Vivian", "chinese", temperature, top_k, args.frames)
    };
    #[cfg(feature = "tch-backend")]
    if model.device() == Device::Cpu {
        println!("CPU intra-op threads: {}", tch::get_num_threads());
    }
    if args.profile {
        println!("Stage profiling enabled. Device synchronization can affect throughput.");
    }
    if cfg!(feature = "mlx") || args.threads.len() > 1 {
        // Materialize MLX's lazy weights and give every CPU thread count
        // its own unmeasured warmup, including the first count.
        let warmup = Instant::now();
        for chunk in &chunks {
            synthesize(chunk)?;
        }
        #[cfg(feature = "mlx")]
        qwen3_tts_rs::backend::mlx::stream::synchronize();
        let label = if cfg!(feature = "mlx") {
            "MLX warmup (including lazy loads)"
        } else {
            "CPU warmup"
        };
        println!("{label}: {:.3}s", warmup.elapsed().as_secs_f64());
    }
    let (first, rest) = chunks.split_first().context("no speech chunks")?;
    let mut profiles = Vec::new();
    let mut generate = |chunk: &str| {
        if !args.profile {
            return synthesize(chunk);
        }
        let (samples, sr, profile) =
            model.generate_profiled(chunk, "Vivian", "chinese", temperature, top_k, args.frames)?;
        profiles.push(profile);
        Ok((samples, sr))
    };
    let mut total_time = 0.0;
    let mut total_audio = 0.0;
    let mut total_ttfa = 0.0;
    let mut last = None;
    for run in 1..=args.runs {
        let start = Instant::now();
        let (mut samples, sr) = generate(first)?;
        // A codec frame can't be played until the vocoder returns PCM.
        let ttfa = start.elapsed().as_secs_f64();
        anyhow::ensure!(!samples.is_empty(), "empty first audio chunk");
        for chunk in rest {
            let (mut more, rate) = generate(chunk)?;
            anyhow::ensure!(
                !more.is_empty() && rate == sr,
                "empty or incompatible audio chunk"
            );
            samples.append(&mut more);
        }
        let elapsed = start.elapsed().as_secs_f64();
        // A short frame limit can end inside the initial silence.
        anyhow::ensure!(
            sr > 0 && samples.iter().all(|s| s.is_finite()),
            "expected finite samples and a positive sample rate"
        );
        let duration = samples.len() as f64 / sr as f64;
        println!(
            "Run {run}: {elapsed:.3}s for {duration:.3}s audio, RTF {:.3}, TTFA {ttfa:.3}s (chunks: {})",
            elapsed / duration, chunks.len(),
        );
        total_time += elapsed;
        total_audio += duration;
        total_ttfa += ttfa;
        last = Some((samples, sr));
    }
    if args.profile {
        print_profile(&profiles, chunks.len(), total_time, total_ttfa);
    }
    let (samples, sr) = last.context("expected at least one benchmark run")?;
    Ok(Measurement {
        precision: model.precision(),
        mean: total_time / f64::from(args.runs),
        mean_audio: total_audio / f64::from(args.runs),
        ttfa: total_ttfa / f64::from(args.runs),
        rtf: total_time / total_audio,
        samples,
        sr,
    })
}

fn first_frame_time(profiles: &[InferenceProfile], chunks: usize) -> Duration {
    // Each run starts with a fresh first chunk. Subsequent chunks only add
    // to the stage totals, never to the first-frame or first-audio latency.
    profiles
        .iter()
        .step_by(chunks)
        .filter_map(|p| p.first_frame)
        .sum()
}

fn print_profile(profiles: &[InferenceProfile], chunks: usize, total: f64, ttfa: f64) {
    let runs = profiles.len() / chunks;
    let first_frame = first_frame_time(profiles, chunks).as_secs_f64();
    let frames: usize = profiles.iter().map(|p| p.frames).sum();
    let steps: usize = profiles.iter().map(|p| p.decode_steps).sum();
    let predictions: usize = profiles.iter().map(|p| p.predictor_steps).sum();
    let per_run = 1000.0 / runs as f64;
    println!(
        "\nRuns: {runs}   Chunks: {}   Frames: {frames}   Talker decode steps: {steps}   CodePredictor steps: {predictions}",
        profiles.len()
    );
    println!(
        "Mean first codec frame {:.2} ms, first PCM (TTFA) {:.2} ms",
        first_frame * per_run,
        ttfa * per_run
    );
    println!("Stage                     ms/run     Share");
    let sum = |get: fn(&InferenceProfile) -> Duration| {
        profiles.iter().map(get).sum::<Duration>().as_secs_f64()
    };
    let rows = [
        ("Tokenization", sum(|p| p.tokenization)),
        ("Embeddings", sum(|p| p.embedding)),
        ("Talker prefill", sum(|p| p.prefill)),
        ("Talker decode", sum(|p| p.talker_decode)),
        ("CodePredictor", sum(|p| p.code_predictor)),
        ("Sampling", sum(|p| p.sampling)),
        ("Repetition penalty", sum(|p| p.repetition_penalty)),
        ("Vocoder", sum(|p| p.vocoder)),
    ];
    let other = total - rows.iter().map(|(_, t)| t).sum::<f64>();
    for (stage, seconds) in rows.into_iter().chain([("Other", other), ("Total", total)]) {
        println!(
            "{stage:21} {:10.3} {:8.2}%",
            seconds * per_run,
            100.0 * seconds / total
        );
    }
    if steps > 0 {
        println!(
            "Talker decode: {:.3} ms/step",
            1000.0 * sum(|p| p.talker_decode) / steps as f64
        );
    }
    println!(
        "CodePredictor: {:.3} ms/frame",
        1000.0 * sum(|p| p.code_predictor) / frames as f64
    );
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
    fn profiling_and_thread_counts_are_opt_in() {
        let args = Args::try_parse_from(["benchmark", "model"]).unwrap();
        assert!(args.threads.is_empty());
        assert!(!args.profile && !args.stream_chunks && !args.sample);
        let args = Args::try_parse_from([
            "benchmark",
            "model",
            "--threads",
            "1,2,4,8",
            "--stream-chunks",
            "--profile",
        ])
        .unwrap();
        assert_eq!(args.threads, [1, 2, 4, 8]);
        assert!(args.profile && args.stream_chunks);
        assert!(args.validate(Device::Cpu).is_ok());
        assert!(args.validate(Device::gpu()).is_err());
        for invalid in ["0", "-1", "1,0", "1,,2"] {
            assert!(Args::try_parse_from(["benchmark", "model", "--threads", invalid]).is_err());
        }
    }

    #[test]
    fn thread_sweeps_cannot_overwrite_audio() {
        for flag in ["--output", "--compare-dir"] {
            let args = ["benchmark", "model", flag, "clips", "--threads"];
            let parse = |n| Args::try_parse_from(args.into_iter().chain([n])).unwrap();
            assert!(parse("1").validate(Device::Cpu).is_ok());
            assert!(parse("1,2").validate(Device::Cpu).is_err());
        }
    }

    #[test]
    fn only_first_chunk_counts_towards_first_frame_latency() {
        let profiles = [1, 10, 2, 20].map(|ms| InferenceProfile {
            first_frame: Some(Duration::from_millis(ms)),
            ..Default::default()
        });
        assert_eq!(first_frame_time(&profiles, 2).as_millis(), 3);
        assert_eq!(first_frame_time(&profiles, 1).as_millis(), 33);
    }

    #[test]
    fn comparison_selects_its_own_precision_and_output() {
        let args = ["benchmark", "model", "--compare-dir", "clips"];
        assert!(Args::try_parse_from(args).is_ok());
        assert!(Args::try_parse_from(args.into_iter().chain(["--sample"])).is_err());
        for extra in [["--precision", "bf16"], ["--output", "a.wav"]] {
            assert!(Args::try_parse_from(args.into_iter().chain(extra)).is_err());
        }
    }

    #[test]
    fn int8_comparison_requires_cpu_and_output_directory() {
        assert!(Args::try_parse_from(["benchmark", "model", "--compare-int8"]).is_err());
        let args = Args::try_parse_from([
            "benchmark",
            "model",
            "--compare-int8",
            "--compare-dir",
            "samples",
        ])
        .unwrap();
        assert_eq!(
            args.validate(Device::Cpu).is_ok(),
            cfg!(feature = "tch-backend")
        );
        assert!(args.validate(Device::gpu()).is_err());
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
