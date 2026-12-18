// SPDX-License-Identifier: Apache-2.0

//! Blind listening test for sentence-level Mandarin narration instructions.

use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use clap::Parser;
use qwen3_tts_rs::{
    api::prosody::Prosody,
    audio::{analysis::SpeechMetrics, load_wav_bytes, write_wav_bytes},
    inference::TTSInference,
    tensor::{Device, Precision},
};
use serde::Serialize;
use std::{
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Parser)]
struct Args {
    /// Qwen3-TTS 1.7B CustomVoice with tokenizer.json and speech tokenizer.
    model_path: PathBuf,
    /// Compare Expressive v1 with v2 instead of comparing no instructions with v1.
    #[arg(long)]
    compare_v2: bool,
    /// New file for the self-contained listening page. Never overwrites an existing file.
    #[arg(
        long,
        default_value = "target/narration-ab.html",
        default_value_if("compare_v2", "true", "target/narration-v2.html")
    )]
    output: PathBuf,
    #[arg(long, value_enum, default_value_t = Precision::Int8)]
    precision: Precision,
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(i32).range(1..))]
    threads: i32,
}

const RATE: u32 = 24_000;
const FRAME_LIMIT: usize = 512;
const PAUSE_MS: u32 = 350;
const EXPRESSIVE: Prosody = Prosody {
    expressive: true,
    expressive_v2: false,
    max_pause_ms: Some(PAUSE_MS),
};

#[derive(Serialize)]
struct Passage {
    genre: &'static str,
    title: &'static str,
    text: &'static str,
}

const PASSAGES: &[Passage] = &[
    Passage {
        genre: "故事",
        title: "沒有人下車的那一站",
        text: "末班車駛進山裡的小站時，月台上只有一把撐開的紅傘。車門開了，沒有人上車，也沒有人下車。可是，當列車再度開動，紅傘卻出現在我對面的空位上。誰把它帶上來的？我正要伸手去拿，傘底忽然傳來一聲小小的貓叫。原來，躲了一路的乘客在這裡！",
    },
    Passage {
        genre: "Podcast",
        title: "雨停了，聲音還在",
        text: "你有沒有試過，閉上眼睛，猜猜窗外的雨有多大？昨天下午，我聽見屋頂上劈哩啪啦，還以為整條街都淹水了。結果推開窗一看，地面居然是乾的！隔壁的阿姨正在陽台上，一把一把地剝著花生。今天節目的開場，我想先放一小段錄音。這回，換你猜猜看。",
    },
    Passage {
        genre: "教學",
        title: "拍下窗邊的光",
        text: "先把桌上的檯燈關掉，再把一杯水放到窗邊。拿起手機，讓鏡頭和杯口差不多高。你看到玻璃邊緣那條亮亮的線了嗎？輕輕點一下螢幕上的亮線，然後把旁邊的小太陽往下拉一點。注意，手先別急著移開。等到杯子後面的影子慢慢浮出來，再按下快門。",
    },
    Passage {
        genre: "新聞",
        title: "老戲院重新開門",
        text: "休館三年的河岸戲院，將在這個星期六重新開放。這次整修保留了大廳裡的手繪海報，也修復了二樓的老放映機。不過，首場電影的票已經全部送完。還想進場的觀眾，可以在當天下午兩點，到一樓櫃檯登記候補。館方提醒，戶外廣場的音樂會照常舉行，民眾可以自由參加。",
    },
];

#[derive(Serialize)]
struct Clip {
    metrics: SpeechMetrics,
    gain_db: f64,
    sentence_ends: Vec<usize>,
    wav: String,
}

struct Sentence {
    text: String,
    control: String,
    instruction: String,
}

struct Trial {
    passage: &'static Passage,
    sentences: Vec<String>,
    control_instructions: Vec<String>,
    instructions: Vec<String>,
    control: Clip,
    candidate: Clip,
}

impl Trial {
    // Preserve the original report keys for the uncued vs v1 comparison.
    fn report(self, compare_v2: bool) -> serde_json::Value {
        if compare_v2 {
            serde_json::json!({
                "passage": self.passage, "sentences": self.sentences,
                "v1": self.control, "v2": self.candidate,
                "v1_instructions": self.control_instructions, "v2_instructions": self.instructions,
            })
        } else {
            serde_json::json!({
                "passage": self.passage, "sentences": self.sentences,
                "plain": self.control, "guided": self.candidate,
                "instructions": self.instructions,
            })
        }
    }
}

fn plan(passage: &Passage, compare_v2: bool) -> Result<Vec<Sentence>> {
    let v1 = EXPRESSIVE.plan(passage.text, "chinese", "", false);
    let mut sentences: Vec<_> = v1
        .into_iter()
        .map(|s| Sentence {
            text: s.text,
            control: String::new(),
            instruction: s.instruction,
        })
        .collect();
    if compare_v2 {
        let v2 = Prosody {
            expressive: false,
            expressive_v2: true,
            ..EXPRESSIVE
        };
        let other = v2.plan(passage.text, "chinese", "", false);
        ensure!(other.len() == sentences.len(), "different sentence counts");
        for (s, new) in sentences.iter_mut().zip(other) {
            ensure!(s.text == new.text, "different spoken text");
            s.control = std::mem::replace(&mut s.instruction, new.instruction);
        }
    }
    Ok(sentences)
}

// Measure the PCM that listeners will hear. Use only a single gain per
// passage to preserve differences in emphasis between sentences.
fn encode(mut samples: Vec<f32>, sentence_ends: Vec<usize>, gain_db: f64) -> Result<Clip> {
    let scale = 10_f64.powf(gain_db / 20.) as f32;
    for x in &mut samples {
        *x *= scale;
    }
    let bytes = write_wav_bytes(&samples, RATE)?;
    let (pcm, _) = load_wav_bytes(&bytes)?;
    let metrics = SpeechMetrics::measure(&pcm).context("invalid PCM after level matching")?;
    Ok(Clip {
        metrics,
        gain_db,
        sentence_ends,
        wav: STANDARD.encode(bytes),
    })
}

fn render(
    passage: &'static Passage,
    sentences: Vec<Sentence>,
    mut synthesize: impl FnMut(&str, &str) -> Result<(Vec<f32>, u32)>,
) -> Result<Trial> {
    let mut tracks = [Vec::new(), Vec::new()];
    let mut ends = [Vec::new(), Vec::new()];
    for (i, sentence) in sentences.iter().enumerate() {
        for (arm, cue) in [sentence.control.as_str(), sentence.instruction.as_str()]
            .into_iter()
            .enumerate()
        {
            let (mut samples, sr) = synthesize(&sentence.text, cue)
                .with_context(|| format!("sentence {}: {}", i + 1, sentence.text))?;
            ensure!(sr == RATE, "unexpected sample rate {sr}");
            ensure!(
                samples.len() < FRAME_LIMIT * 1920,
                "sentence {} reached frame limit",
                i + 1
            );
            ensure!(samples.iter().all(|s| s.is_finite()), "non-finite sample");
            EXPRESSIVE.limit_pauses(&mut samples, sr);
            ensure!(
                SpeechMetrics::measure(&samples).is_some(),
                "silent sentence {}",
                i + 1
            );
            tracks[arm].extend(samples);
            ends[arm].push(tracks[arm].len());
        }
    }

    // Attenuate only the louder arm, avoiding additional clipping.
    let [control, candidate] = tracks;
    let [control_ends, candidate_ends] = ends;
    let level = |x: &[f32]| {
        SpeechMetrics::measure(x)
            .context("invalid passage")
            .map(|m| m.rms_dbfs)
    };
    let (a, b) = (level(&control)?, level(&candidate)?);
    let control_instructions = sentences.iter().map(|s| s.control.clone()).collect();
    let (sentences, instructions) = sentences
        .into_iter()
        .map(|s| (s.text, s.instruction))
        .unzip();
    Ok(Trial {
        passage,
        sentences,
        instructions,
        control_instructions,
        control: encode(control, control_ends, a.min(b) - a)?,
        candidate: encode(candidate, candidate_ends, a.min(b) - b)?,
    })
}

fn publish(output: &Path, report: &impl Serialize) -> Result<()> {
    let data = serde_json::to_string(report)?.replace('<', "\\u003c");
    let (start, end) = include_str!("listen.html")
        .split_once("__REPORT__")
        .context("missing report slot")?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    write!(temp, "{start}{data}{end}")?;
    temp.persist_noclobber(output)?;
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        !args.output.try_exists()?,
        "{} exists, choose another --output",
        args.output.display()
    );
    ensure!(
        cfg!(feature = "tch-backend"),
        "narration_ab requires libtorch CPU"
    );
    ensure!(
        args.model_path.join("tokenizer.json").is_file(),
        "generate tokenizer.json before running narration_ab"
    );
    #[cfg(feature = "tch-backend")]
    tch::set_num_threads(args.threads);
    let model = TTSInference::new_with_precision(&args.model_path, Device::Cpu, args.precision)?;
    ensure!(model.has_vocoder(), "missing speech tokenizer");
    let config = &model.config().talker_config;
    ensure!(
        config
            .spk_id
            .as_ref()
            .is_some_and(|s| s.contains_key("vivian")),
        "missing Vivian"
    );
    ensure!(
        config
            .codec_language_id
            .as_ref()
            .is_some_and(|s| s.contains_key("chinese")),
        "missing Chinese language"
    );
    EXPRESSIVE
        .validate(model.config(), "", false)
        .map_err(anyhow::Error::msg)?;
    let plans = PASSAGES
        .iter()
        .map(|p| plan(p, args.compare_v2))
        .collect::<Result<Vec<_>>>()?;
    for sentences in &plans {
        for sentence in sentences {
            let control = args.compare_v2.then_some(&sentence.control);
            for input in [&sentence.text, &sentence.instruction]
                .into_iter()
                .chain(control)
            {
                ensure!(
                    !input.trim().is_empty() && !model.tokenize(input)?.is_empty(),
                    "tokenizer discarded {input}"
                );
            }
        }
    }
    let mut trials = Vec::new();
    for (passage, sentences) in PASSAGES.iter().zip(plans) {
        eprintln!(
            "Rendering {} ({} sentences)",
            passage.title,
            sentences.len()
        );
        let trial = render(passage, sentences, |text, cue| {
            Ok(model.generate_with_instruct(
                text,
                "vivian",
                "chinese",
                cue,
                0.,
                0,
                FRAME_LIMIT as i64,
            )?)
        })
        .with_context(|| passage.title)?;
        trials.push(trial.report(args.compare_v2));
    }
    let report = serde_json::json!({
        "model": "Qwen3-TTS-12Hz-1.7B-CustomVoice", "backend": "libtorch CPU",
        "version": env!("CARGO_PKG_VERSION"), "frame_limit": FRAME_LIMIT,
        "voice": "Vivian", "language": "chinese", "precision": args.precision.to_string(),
        "threads": args.threads, "sample_rate": RATE, "max_pause_ms": PAUSE_MS,
        "decoding": "greedy", "compare_v2": args.compare_v2, "trials": trials
    });
    publish(&args.output, &report)?;
    println!("Open {}", args.output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planned_sentences_cover_each_script_exactly() {
        assert_eq!(PASSAGES.len(), 4);
        for (passage, count) in PASSAGES.iter().zip([6, 6, 6, 5]) {
            let sentences = plan(passage, false).unwrap();
            assert_eq!(sentences.len(), count);
            assert!(sentences.iter().all(|s| !s.instruction.trim().is_empty()));
            let script: String = sentences.iter().map(|s| s.text.as_str()).collect();
            assert_eq!(script, passage.text);
        }
    }

    #[test]
    fn comparison_keeps_v1_and_v2_prompts_and_labels_distinct() {
        let args = Args::try_parse_from(["narration_ab", "model", "--compare-v2"]).unwrap();
        assert_eq!(args.output, Path::new("target/narration-v2.html"));
        let normal = Args::try_parse_from(["narration_ab", "model"]).unwrap();
        assert_eq!(normal.output, Path::new("target/narration-ab.html"));
        for passage in PASSAGES {
            let v1 = plan(passage, false).unwrap();
            let pair = plan(passage, true).unwrap();
            assert_eq!(v1.len(), pair.len());
            for (old, new) in v1.iter().zip(&pair) {
                assert_eq!(old.text, new.text);
                assert!(old.control.is_empty());
                assert_eq!(old.instruction, new.control);
                assert_ne!(new.instruction, new.control);
                assert!(!new.instruction.is_empty());
            }
            let mut cues = Vec::new();
            let report = render(passage, pair, |_, cue| {
                cues.push(cue.to_string());
                Ok((vec![0.1; 240], RATE))
            })
            .unwrap()
            .report(true);
            assert!(report.get("plain").is_none());
            assert!(report.get("guided").is_none());
            assert_eq!(cues.len(), v1.len() * 2);
            for (i, pair) in cues.chunks_exact(2).enumerate() {
                assert_eq!(report["v1_instructions"][i], pair[0]);
                assert_eq!(report["v2_instructions"][i], pair[1]);
            }
            assert!(report["v1"]["wav"].is_string());
            assert!(report["v2"]["wav"].is_string());
        }
    }

    #[test]
    fn both_tracks_share_text_and_pause_limits_but_keep_their_own_timing() {
        let passage = &PASSAGES[0];
        let mut calls = Vec::new();
        let trial = render(passage, plan(passage, false).unwrap(), |text, cue| {
            calls.push((text.to_owned(), cue.to_owned()));
            let n = if cue.is_empty() { 2400 } else { 4800 };
            Ok((
                [vec![0.; 6000], vec![0.1; n], vec![0.; 6000]].concat(),
                RATE,
            ))
        })
        .unwrap();
        for (i, pair) in calls.chunks_exact(2).enumerate() {
            assert_eq!(pair[0].0, trial.sentences[i]);
            assert_eq!(pair[1].0, trial.sentences[i]);
            assert!(pair[0].1.is_empty());
            assert_eq!(pair[1].1, trial.instructions[i]);
            // Each edge retains 175 ms, or 4200 samples.
            assert_eq!(trial.control.sentence_ends[i], (i + 1) * (2400 + 8400));
            assert_eq!(trial.candidate.sentence_ends[i], (i + 1) * (4800 + 8400));
        }
        for clip in [trial.control, trial.candidate] {
            assert_eq!(clip.sentence_ends.last(), Some(&clip.metrics.sample_count));
            assert_eq!(clip.metrics.longest_pause_ms, 350);
        }
    }

    #[test]
    fn matches_whole_passage_rms_without_flattening_emphasis() {
        let passage = &PASSAGES[0];
        let trial = render(passage, plan(passage, false).unwrap(), |text, cue| {
            let level = if text.ends_with('？') { 0.4 } else { 0.2 };
            let scale = if cue.is_empty() { 1. } else { 0.5 };
            Ok((vec![level * scale; 2400], RATE))
        })
        .unwrap();
        assert!((trial.control.gain_db + 6.0206).abs() < 0.001);
        assert_eq!(trial.candidate.gain_db, 0.);
        assert!((trial.control.metrics.rms_dbfs - trial.candidate.metrics.rms_dbfs).abs() < 0.001);
        let bytes = STANDARD.decode(trial.control.wav).unwrap();
        let (pcm, sr) = load_wav_bytes(&bytes).unwrap();
        assert_eq!(sr, RATE);
        assert_eq!(pcm.len(), trial.control.metrics.sample_count);
        let question = trial
            .sentences
            .iter()
            .position(|s| s.ends_with('？'))
            .unwrap();
        assert!((pcm[question * 2400] / pcm[0] - 2.).abs() < 0.001);
    }

    #[test]
    fn rejects_invalid_sentences_before_they_can_be_hidden_in_a_passage() {
        let passage = &PASSAGES[0];
        for (samples, rate) in [
            (vec![0.1; 2400], 16000),
            (vec![0.; 2400], RATE),
            (vec![f32::NAN; 2400], RATE),
            (vec![0.1; FRAME_LIMIT * 1920], RATE),
        ] {
            let result = render(passage, plan(passage, false).unwrap(), |_, cue| {
                if cue.is_empty() {
                    Ok((vec![0.1; 2400], RATE))
                } else {
                    Ok((samples.clone(), rate))
                }
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn embeds_json_safely_and_never_replaces_a_previous_report() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/listen.html");
        let text = "</script><script>試聽</script>";
        publish(&path, &text).unwrap();
        assert!(publish(&path, &"second run").is_err());
        let page = std::fs::read_to_string(path).unwrap();
        let (_, data) = page
            .split_once(r#"<script id="data" type="application/json">"#)
            .unwrap();
        let (json, _) = data.split_once("</script>").unwrap();
        assert!(!json.contains('<'));
        assert_eq!(serde_json::from_str::<String>(json).unwrap(), text);
    }
}
