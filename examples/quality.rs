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
use std::{fs, path::PathBuf};

#[derive(Parser)]
struct Args {
    /// Qwen3-TTS 1.7B CustomVoice with a speech tokenizer.
    model_path: PathBuf,
    #[arg(long, default_value = "target/audio-quality")]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(i32).range(1..))]
    threads: i32,
    /// Also fail on large changes in timing, loudness or pause length.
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
    if (b.seconds / a.seconds - 1.).abs() > 0.25 {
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

fn render(args: &Args, precision: Precision) -> anyhow::Result<Vec<SpeechMetrics>> {
    let model = TTSInference::new_with_precision(&args.model_path, Device::Cpu, precision)?;
    ensure!(model.has_vocoder(), "missing speech tokenizer");
    Prosody::default()
        .validate(model.config(), CASES[0].instruction, false)
        .map_err(anyhow::Error::msg)?;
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
        let path = args.output_dir.join(format!("{label}.wav"));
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
<p>Check for missing or repeated words, number pronunciation, changes of emotion, pauses and distortion. Use the same playback volume for both clips.</p>"#,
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
    fs::create_dir_all(&args.output_dir)?;
    let fp32 = render(&args, Precision::Fp32)?;
    let int8 = render(&args, Precision::Int8)?;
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
    fs::write(
        args.output_dir.join("metrics.json"),
        serde_json::to_vec_pretty(&pairs)?,
    )?;
    fs::write(args.output_dir.join("index.html"), listening_page(&pairs))?;
    ensure!(
        !args.strict || pairs.iter().all(|p| p.review.is_empty()),
        "review flagged audio in {}",
        args.output_dir.display()
    );
    Ok(())
}

#[test]
fn review_distinguishes_large_changes_from_normal_variation() {
    let a = SpeechMetrics::measure(&[0.2; 2400]).unwrap();
    let mut b = SpeechMetrics::measure(&[0.21; 2640]).unwrap();
    assert!(review(&a, &b).is_empty());
    b.seconds *= 2.;
    b.rms_dbfs -= 9.;
    b.longest_pause_ms = 410;
    b.clipped = 1;
    assert_eq!(review(&a, &b), ["duration", "level", "pause", "clipping"]);
}
