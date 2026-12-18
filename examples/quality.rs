// SPDX-License-Identifier: Apache-2.0

//! Greedy FP32 vs INT8 speech checks with paired WAV files for human review.

use anyhow::{ensure, Context};
use clap::Parser;
use qwen3_tts_rs::{
    api::prosody::Prosody,
    audio::{analysis::SpeechMetrics, write_wav_file},
    inference::TTSInference,
    tensor::{Device, Precision},
};
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    /// Qwen3-TTS 1.7B CustomVoice with a speech tokenizer.
    model_path: PathBuf,
    #[arg(long, default_value = "target/audio-quality")]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(i32).range(1..))]
    threads: i32,
    /// Also fail on possible clipping or large timing, level or pause changes.
    #[arg(long)]
    strict: bool,
}

#[derive(Serialize)]
struct Case {
    name: &'static str,
    voice: &'static str,
    language: &'static str,
    text: &'static str,
    instruction: &'static str,
}

const CASES: &[Case] = &[
    Case { name: "question", voice: "vivian", language: "chinese",
        text: "真的嗎？原來這麼簡單！", instruction: "先帶著好奇提問，再驚喜地回答。" },
    Case { name: "numbers", voice: "serena", language: "chinese",
        text: "下午三點十五分，請到二樓的第二間教室。", instruction: "" },
    Case { name: "english", voice: "ryan", language: "english",
        text: "Wait, did you hear that? The train is coming!", instruction: "Start quietly, then sound excited." },
    Case { name: "narration", voice: "vivian", language: "chinese",
        text: "清晨，整座城市還在睡夢中，巷口的麵包店已經亮起了燈。小雨推開門，聞到一股熟悉的香味。她原本只想買一個麵包，卻發現櫃檯上放著一封寫給她的信。你猜，信裡說了什麼？",
        instruction: "像在說故事，轉折前稍停，最後帶著好奇。" },
];

#[derive(Serialize)]
struct Pair {
    case: &'static Case,
    fp32: SpeechMetrics,
    int8: SpeechMetrics,
    review: Vec<&'static str>,
}

fn review(a: &SpeechMetrics, b: &SpeechMetrics) -> Vec<&'static str> {
    let mut flags = vec![];
    // Both recordings are 24 kHz. Exactly 25% in either direction is allowed.
    if b.sample_count.abs_diff(a.sample_count) > a.sample_count / 4 {
        flags.push("duration");
    }
    if (b.rms_dbfs - a.rms_dbfs).abs() > 6. {
        flags.push("level");
    }
    if b.longest_pause_ms.abs_diff(a.longest_pause_ms) > 400 {
        flags.push("pause");
    }
    if a.clipped > 0 || b.clipped > 0 {
        flags.push("clipping");
    }
    flags
}

// A bare BPE tokenizer can silently drop Mandarin while still encoding English.
fn validate_prompts(
    tokenize: impl Fn(&str) -> qwen3_tts_rs::Result<Vec<u32>>,
) -> anyhow::Result<()> {
    for case in CASES {
        for (field, input) in [("text", case.text), ("instruction", case.instruction)] {
            if input.is_empty() {
                continue;
            }
            let tokens = tokenize(input)
                .with_context(|| format!("{}: failed to tokenize {field}", case.name))?;
            ensure!(
                !tokens.is_empty(),
                "{}: {field} produced zero tokens. Generate tokenizer.json for this model before running quality.",
                case.name
            );
        }
    }
    Ok(())
}

fn render(
    model_path: &Path,
    dir: &Path,
    precision: Precision,
) -> anyhow::Result<Vec<SpeechMetrics>> {
    let model = TTSInference::new_with_precision(model_path, Device::Cpu, precision)?;
    ensure!(model.has_vocoder(), "missing speech tokenizer");
    Prosody::default()
        .validate(model.config(), CASES[0].instruction, false)
        .map_err(anyhow::Error::msg)?;
    validate_prompts(|input| model.tokenize(input))?;
    let mut metrics = vec![];
    for case in CASES {
        ensure!(
            model
                .config()
                .talker_config
                .spk_id
                .as_ref()
                .is_some_and(|s| s.contains_key(case.voice)),
            "missing speaker {}",
            case.voice
        );
        let (samples, sr) = model.generate_with_instruct(
            case.text,
            case.voice,
            case.language,
            case.instruction,
            0.,
            0,
            512,
        )?;
        let label = format!("{}-{precision}", case.name);
        ensure!(
            sr == 24000 && samples.len() < 512 * 1920,
            "{label}: invalid rate or frame limit reached"
        );
        let stats = SpeechMetrics::measure(&samples)
            .with_context(|| format!("{label}: empty, silent or invalid audio"))?;
        let path = dir.join(format!("{label}.wav"));
        write_wav_file(
            path.to_str().context("output path is not UTF-8")?,
            &samples,
            sr,
        )?;
        metrics.push(stats);
    }
    Ok(metrics)
}

// All text and filenames come from the fixed cases above.
fn listening_page(pairs: &[Pair]) -> String {
    let mut html = String::from(
        r#"<!doctype html><meta charset="utf-8">
<title>FP32 and INT8 listening checks</title>
<style>body{font:18px/1.6 system-ui;max-width:48rem;margin:2rem auto;padding:1rem}label{display:inline-grid;margin-right:1rem}</style>
<h1>FP32 and INT8 listening checks</h1>
<p>Check for missing or repeated words, number pronunciation, changes of emotion, pauses and distortion. Use the same playback volume for both clips.</p>
<p>Listen for 櫃檯 (guì tái) in the story. Acoustic checks can miss pronunciation errors.</p>"#,
    );
    for pair in pairs {
        let c = pair.case;
        html.push_str(&format!(
            "<h2>{} · {}</h2><p>{}</p><p><i>{}</i></p>",
            c.name, c.voice, c.text, c.instruction
        ));
        for precision in ["fp32", "int8"] {
            html.push_str(&format!(r#"<label>{precision}<audio controls preload="none" src="{}-{precision}.wav"></audio></label>"#, c.name));
        }
        if !pair.review.is_empty() {
            html.push_str(&format!("<p>Check {}</p>", pair.review.join(", ")));
        }
    }
    html
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    ensure!(
        cfg!(feature = "tch-backend"),
        "quality requires libtorch CPU"
    );
    #[cfg(feature = "tch-backend")]
    tch::set_num_threads(args.threads);
    write_report(&args.output_dir, args.strict, |dir, precision| {
        render(&args.model_path, dir, precision)
    })
}

fn write_report(
    output: &Path,
    strict: bool,
    render_pass: impl Fn(&Path, Precision) -> anyhow::Result<Vec<SpeechMetrics>>,
) -> anyhow::Result<()> {
    fs::create_dir_all(output)?;
    // Stage on the same filesystem. A failed synthesis leaves the last run intact.
    let staging = tempfile::tempdir_in(output)?;
    let dir = staging.path();
    let fp32 = render_pass(dir, Precision::Fp32)?;
    let int8 = render_pass(dir, Precision::Int8)?;
    let mut pairs = vec![];
    for ((case, fp32), int8) in CASES.iter().zip(fp32).zip(int8) {
        let review = review(&fp32, &int8);
        println!(
            "{}  duration {:.2}/{:.2} s  RMS {:.1}/{:.1} dBFS  longest pause {}/{} ms  review {:?}",
            case.name,
            fp32.seconds,
            int8.seconds,
            fp32.rms_dbfs,
            int8.rms_dbfs,
            fp32.longest_pause_ms,
            int8.longest_pause_ms,
            review
        );
        pairs.push(Pair {
            case,
            fp32,
            int8,
            review,
        });
    }
    fs::write(dir.join("metrics.json"), serde_json::to_vec_pretty(&pairs)?)?;
    fs::write(dir.join("index.html"), listening_page(&pairs))?;
    publish(dir, output)?;
    ensure!(
        !strict || pairs.iter().all(|p| p.review.is_empty()),
        "review flagged audio in {}",
        output.display()
    );
    Ok(())
}

fn publish(dir: &Path, output: &Path) -> anyhow::Result<()> {
    // Hide the previous reports before changing any clips, so even an I/O
    // error during publication cannot leave stale metrics beside new WAVs.
    let reports = ["metrics.json", "index.html"];
    for name in reports {
        match fs::remove_file(output.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    for case in CASES {
        for precision in [Precision::Fp32, Precision::Int8] {
            let name = format!("{}-{precision}.wav", case.name);
            fs::rename(dir.join(&name), output.join(&name))?;
        }
    }
    for name in reports {
        fs::rename(dir.join(name), output.join(name))?;
    }
    Ok(())
}

#[test]
fn rejects_discarded_mandarin_even_when_english_encodes() {
    let err =
        validate_prompts(|input| Ok(if input.is_ascii() { vec![1] } else { vec![] })).unwrap_err();
    assert!(err
        .to_string()
        .contains("question: text produced zero tokens"));
    assert!(err.to_string().contains("tokenizer.json"));
}

#[test]
fn validates_late_instructions_but_skips_intentionally_empty_ones() {
    let narration = CASES.iter().find(|case| case.name == "narration").unwrap();
    let err = validate_prompts(|input| {
        assert!(!input.is_empty());
        Ok(if input == narration.instruction {
            vec![]
        } else {
            vec![1]
        })
    })
    .unwrap_err();
    assert!(err
        .to_string()
        .contains("narration: instruction produced zero tokens"));
}

#[test]
fn review_distinguishes_large_changes_from_normal_variation() {
    let a = SpeechMetrics::measure(&[0.2; 2400]).unwrap();
    let b = SpeechMetrics::measure(&[0.21; 2640]).unwrap();
    assert!(review(&a, &b).is_empty());
    let mut b = SpeechMetrics::measure(&[0.21; 5280]).unwrap();
    b.rms_dbfs -= 9.;
    b.longest_pause_ms = 410;
    b.clipped = 1;
    assert_eq!(review(&a, &b), ["duration", "level", "pause", "clipping"]);
}

#[test]
fn duration_allows_exactly_a_quarter_in_either_direction() {
    let measure = |n| SpeechMetrics::measure(&vec![0.2; n]).unwrap();
    let baseline = measure(40 * 1920);
    for samples in [30 * 1920, 50 * 1920] {
        assert!(review(&baseline, &measure(samples)).is_empty());
    }
    for samples in [30 * 1920 - 1, 50 * 1920 + 1] {
        assert_eq!(review(&baseline, &measure(samples)), ["duration"]);
    }
}

#[test]
fn failed_int8_rerun_preserves_the_previous_report() -> anyhow::Result<()> {
    let out = tempfile::tempdir()?;
    for name in [
        "index.html",
        "metrics.json",
        "question-fp32.wav",
        "english-int8.wav",
    ] {
        fs::write(out.path().join(name), b"previous")?;
    }
    let result = write_report(out.path(), false, |dir, precision| {
        let mut metrics = Vec::new();
        for case in CASES {
            ensure!(
                precision != Precision::Int8 || case.name != "narration",
                "frame limit reached"
            );
            fs::write(dir.join(format!("{}-{precision}.wav", case.name)), b"new")?;
            metrics.push(SpeechMetrics::measure(&[0.5]).unwrap());
        }
        Ok(metrics)
    });
    assert_eq!(result.unwrap_err().to_string(), "frame limit reached");
    assert_eq!(fs::read_dir(out.path())?.count(), 4);
    for entry in fs::read_dir(out.path())? {
        assert_eq!(fs::read(entry?.path())?, b"previous");
    }
    Ok(())
}

#[test]
fn strict_saturation_failure_publishes_the_complete_new_report() -> anyhow::Result<()> {
    let out = tempfile::tempdir()?;
    fs::write(out.path().join("index.html"), b"previous")?;
    fs::write(out.path().join("metrics.json"), b"previous")?;
    fs::write(out.path().join("notes.txt"), b"keep")?;
    let result = write_report(out.path(), true, |dir, precision| {
        let samples = if precision == Precision::Int8 {
            [-1., 1.]
        } else {
            [-0.9, 0.9]
        };
        let mut metrics = Vec::new();
        for case in CASES {
            let path = dir.join(format!("{}-{precision}.wav", case.name));
            write_wav_file(path.to_str().unwrap(), &samples, 24000)?;
            metrics.push(SpeechMetrics::measure(&samples).unwrap());
        }
        Ok(metrics)
    });
    assert!(result
        .unwrap_err()
        .to_string()
        .contains("review flagged audio"));
    let json: serde_json::Value =
        serde_json::from_slice(&fs::read(out.path().join("metrics.json"))?)?;
    assert_eq!(json[0]["int8"]["clipped"], 2);
    assert_eq!(json[0]["review"], serde_json::json!(["clipping"]));
    assert!(fs::read_to_string(out.path().join("index.html"))?.contains("Check clipping"));
    assert_eq!(fs::read(out.path().join("notes.txt"))?, b"keep");
    assert_eq!(fs::read_dir(out.path())?.count(), CASES.len() * 2 + 3);
    Ok(())
}
