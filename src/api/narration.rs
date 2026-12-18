// SPDX-License-Identifier: Apache-2.0

//! Turn paragraph directions and optional reference WAV measurements into
//! CustomVoice style instructions. Speaker conditioning stays unchanged.

use super::prosody::{v2, Prosody, Utterance};
use crate::audio::{
    analysis::{unpadded_range, SpeechMetrics},
    normalize_audio,
};
use anyhow::{ensure, Context};
use rubato::{FftFixedInOut, Resampler};
use std::io::{self, Read};
use unicode_segmentation::UnicodeSegmentation;

/// Speaking pace requested from the model before synthesis.
#[derive(Clone, Copy, Debug, clap::ValueEnum, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pace {
    /// Give each word more time.
    Slow,
    /// Use a conversational pace.
    Natural,
    /// Speak quickly with clear articulation.
    Brisk,
}

/// Optional narration directions shared by the CLI and the speech endpoint.
#[derive(Debug, Default, clap::Args, serde::Deserialize)]
pub struct Narration {
    /// One emotion for all paragraphs or repeat once per non-empty line.
    #[arg(long = "emotion")]
    #[serde(default)]
    pub emotions: Vec<String>,
    /// Stress a phrase where it occurs. Repeat to mark multiple phrases.
    #[arg(long)]
    #[serde(default)]
    pub emphasis: Vec<String>,
    /// Ask for a speaking pace without resampling the output.
    #[arg(long, value_enum)]
    pub pace: Option<Pace>,
}

impl Narration {
    pub(super) fn has_directions(&self, has_reference: bool) -> bool {
        !self.emotions.is_empty()
            || !self.emphasis.is_empty()
            || self.pace.is_some()
            || has_reference
    }

    /// Plan speech from non-empty lines. Without directions, preserve the
    /// existing text splitter, including its treatment of newlines.
    pub fn plan(
        &self,
        prosody: Prosody,
        text: &str,
        language: &str,
        instruction: &str,
        streaming: bool,
        reference_wav: Option<&[u8]>,
    ) -> anyhow::Result<Vec<Utterance>> {
        self.plan_with_reader(
            prosody,
            text,
            language,
            instruction,
            streaming,
            reference_wav,
        )
    }

    /// Like [`Self::plan`], with a WAV reader so a file can be validated
    /// before loading its samples.
    pub fn plan_with_reader(
        &self,
        prosody: Prosody,
        text: &str,
        language: &str,
        instruction: &str,
        streaming: bool,
        reference_wav: Option<impl Read>,
    ) -> anyhow::Result<Vec<Utterance>> {
        if !self.has_directions(reference_wav.is_some()) {
            return Ok(prosody.plan(text, language, instruction, streaming));
        }

        let paragraphs: Vec<_> = text.lines().filter(|s| !s.trim().is_empty()).collect();
        ensure!(
            self.emotions.len() <= 1 || self.emotions.len() == paragraphs.len(),
            "Provide one emotion for the whole text or one for each non-empty line"
        );
        ensure!(
            self.emotions
                .iter()
                .chain(&self.emphasis)
                .all(|s| !s.trim().is_empty() && s.chars().count() <= 80),
            "Each emotion and emphasis phrase must contain 1 to 80 characters"
        );
        ensure!(self.emphasis.len() <= 16, "Use at most 16 emphasis phrases");
        let zh = language.eq_ignore_ascii_case("chinese");
        let has_reference = reference_wav.is_some();
        let mut common = instruction.trim().to_owned();
        if let Some(wav) = reference_wav {
            let metrics = reference_metrics(wav)?;
            common.push_str(&reference_prompt(&metrics, zh)?);
        }
        if let Some(pace) = self.pace {
            common.push_str(match (pace, zh) {
                (Pace::Slow, true) => " 語速放慢，字句清楚。",
                (Pace::Natural, true) => " 用自然的對話速度。",
                (Pace::Brisk, true) => " 語速輕快，咬字清晰。",
                (Pace::Slow, false) => " Speak slowly and clearly.",
                (Pace::Natural, false) => " Use a conversational pace.",
                (Pace::Brisk, false) => " Speak briskly with clear articulation.",
            });
        }

        let mut emphasis: Vec<_> = self.emphasis.iter().map(|s| Emphasis::new(s, zh)).collect();
        let mut chunks = Vec::new();
        for (i, line) in paragraphs.into_iter().enumerate() {
            let mut style = common.clone();
            if let Some(emotion) = self.emotions.get(i).or_else(|| self.emotions.first()) {
                let mood = emotion.trim();
                if zh {
                    style.push_str(&format!(" 語氣帶著{mood}。"));
                } else {
                    style.push_str(&format!(" Convey {mood}."));
                }
            }
            let boundaries = (!emphasis.is_empty()).then(|| word_boundaries(line));
            let plan =
                prosody.plan_with_sources(line, language, &style, streaming && chunks.is_empty());
            for (source, mut chunk) in plan {
                if let Some(boundaries) = &boundaries {
                    let span = line
                        .substr_range(source)
                        .context("Invalid utterance source")?;
                    // The splitter trims spoken text. Match against the adjacent
                    // whitespace too, without crossing words or line breaks.
                    let start = line[..span.start].trim_end().len();
                    let end = line.len() - line[span.end..].trim_start().len();
                    for mark in &mut emphasis {
                        mark.apply(
                            &line[start..end],
                            &boundaries[start..=end],
                            &mut chunk.instruction,
                        );
                    }
                }
                chunks.push(chunk);
            }
        }
        for mark in emphasis {
            ensure!(
                mark.matched,
                "Emphasis phrase must occur within one utterance: {}",
                mark.phrase
            );
        }
        if prosody.expressive_v2 {
            v2::direct(
                &mut chunks,
                language,
                v2::Overrides {
                    pace: self.pace.is_some(),
                    emphasis: !self.emphasis.is_empty(),
                    reference: has_reference,
                },
            );
        }
        Ok(chunks)
    }
}

// Mark byte offsets in the original text so a chunk boundary inside a
// word or number cannot turn a substring into a standalone phrase.
fn word_boundaries(text: &str) -> Vec<bool> {
    let mut bounds = vec![false; text.len() + 1];
    for (i, _) in text.split_word_bound_indices() {
        bounds[i] = true;
    }
    bounds[text.len()] = true;
    bounds
}

struct Emphasis<'a> {
    phrase: &'a str,
    cue: String,
    matched: bool,
}

impl<'a> Emphasis<'a> {
    fn new(phrase: &'a str, zh: bool) -> Self {
        let cue = if zh {
            format!("重讀「{phrase}」。")
        } else {
            format!("Stress “{phrase}”.")
        };
        Self {
            phrase,
            cue,
            matched: false,
        }
    }

    fn apply(&mut self, source: &str, bounds: &[bool], instruction: &mut String) {
        if source.char_indices().any(|(i, _)| {
            bounds[i] && source[i..].starts_with(self.phrase) && bounds[i + self.phrase.len()]
        }) {
            self.matched = true;
            if !instruction.is_empty() {
                instruction.push(' ');
            }
            instruction.push_str(&self.cue);
        }
    }
}

// Use complete FFT blocks so even a short recording at an unusual sample
// rate produces output. The overlap adds a half-block delay at the start.
fn resample_reference(samples: &[f32], sr: u32) -> anyhow::Result<Vec<f32>> {
    // Keep digital padding out of the FFT so its boundary cannot shift the
    // resampling phase or spread low-level energy into the padding.
    let range = unpadded_range(samples).context("Reference speech is silent or invalid")?;
    let output_len = |n: usize| (n as f64 * 24000. / f64::from(sr)).round() as usize;
    let mut output = vec![0.; output_len(samples.len())];
    let len = output_len(range.len());
    let start = output_len(range.start).min(output.len() - len);
    let recording = &samples[range];
    let resampled = &mut output[start..start + len];
    let mut remaining = &mut *resampled;
    let mut resampler = FftFixedInOut::<f32>::new(sr as usize, 24000, 1024, 1)?;
    let mut delay = resampler.output_delay();
    let mut input = resampler.input_buffer_allocate(true);
    let mut block = resampler.output_buffer_allocate(true);
    let mut chunks = recording.chunks(resampler.input_frames_next());
    while !remaining.is_empty() {
        // After the last partial or full block, feed silence to flush the tail.
        let chunk = chunks.next().unwrap_or_default();
        input[0][..chunk.len()].copy_from_slice(chunk);
        input[0][chunk.len()..].fill(0.);
        let (_, written) = resampler.process_into_buffer(&input, &mut block, None)?;
        let count = (written - delay).min(remaining.len());
        remaining[..count].copy_from_slice(&block[0][delay..delay + count]);
        remaining = &mut remaining[count..];
        delay = 0;
    }

    // FFT ringing at an abrupt cut can make a silent frame look active.
    // Map both edges from the original sample positions to avoid drift.
    let mut gap_start = 0;
    for (i, &sample) in recording.iter().enumerate() {
        if sample == 0. {
            continue;
        }
        if i - gap_start >= digital_gap_samples(sr) {
            resampled[output_len(gap_start)..output_len(i)].fill(0.);
        }
        gap_start = i + 1;
    }
    Ok(output)
}

// One 10 ms activity frame of exact zeros separates recordings.
fn digital_gap_samples(sample_rate: u32) -> usize {
    sample_rate.div_ceil(100) as usize
}

// Find outer padding and gaps of at least 10 ms separately in each
// channel. A DC offset on one channel can hide the other's digital gaps.
fn remove_dc_offset<const N: usize>(mut frames: &mut [[f32; N]], ch: usize, sample_rate: u32) {
    let gap = digital_gap_samples(sample_rate);
    while let Some(first) = frames.iter().position(|frame| frame[ch] != 0.) {
        frames = &mut frames[first..];
        let mut end = 1;
        for (i, frame) in frames.iter().enumerate().skip(1) {
            if frame[ch] != 0. {
                end = i + 1;
            } else if i + 1 - end >= gap {
                break;
            }
        }
        let (recording, rest) = frames.split_at_mut(end);
        let mean = recording
            .iter()
            .map(|frame| f64::from(frame[ch]))
            .sum::<f64>()
            / recording.len() as f64;
        for frame in recording {
            frame[ch] = (f64::from(frame[ch]) - mean) as f32;
        }
        frames = rest;
    }
}

// Hound 3.5.1 skips unknown RIFF chunks without their word-alignment
// padding. Stream past metadata and replay just the format and data
// headers to hound, leaving the sample payload unread until validation.
fn reference_reader(mut wav: impl Read) -> anyhow::Result<hound::WavReader<impl Read>> {
    let file_size = hound::read_wave_header(&mut wav)?;
    let mut wav = wav.take(file_size.saturating_sub(12));
    let mut header = b"RIFF\0\0\0\0WAVE".to_vec();
    loop {
        let mut chunk = [0; 8];
        wav.read_exact(&mut chunk)?;
        let size = u32::from_le_bytes(chunk[4..].try_into().unwrap());
        let padded = u64::from(size).next_multiple_of(2);
        match &chunk[..4] {
            b"fmt " => {
                // PCM, WAVEFORMATEX and WAVEFORMATEXTENSIBLE.
                ensure!(
                    header.len() == 12 && matches!(size, 16 | 18 | 40),
                    "Invalid fmt chunk"
                );
                header.extend_from_slice(&chunk);
                header.resize(20 + size as usize, 0);
                let fmt = &mut header[20..];
                wav.read_exact(fmt)?;
                // Hound truncates block_align / channels when computing the
                // sample width, which can inflate the decoded duration.
                let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
                let block_align = u16::from_le_bytes([fmt[12], fmt[13]]);
                ensure!(
                    channels > 0 && block_align > 0 && block_align.is_multiple_of(channels),
                    "Invalid WAV block alignment"
                );
            }
            b"data" => {
                header.extend_from_slice(&chunk);
                let riff_size =
                    u32::try_from(padded + header.len() as u64 - 8).context("Invalid data size")?;
                header[4..8].copy_from_slice(&riff_size.to_le_bytes());
                return Ok(hound::WavReader::new(io::Cursor::new(header).chain(wav))?);
            }
            _ => {
                let skipped = io::copy(&mut wav.by_ref().take(padded), &mut io::sink())?;
                ensure!(skipped == padded, "Incomplete RIFF metadata");
            }
        }
    }
}

// WavReader::spec exposes valid bits only. The Sample hook also receives
// the container width, so it can distinguish packed PCM24 from 24-in-32.
struct ReferencePcm(i32);

impl hound::Sample for ReferencePcm {
    fn read<R: Read>(
        reader: &mut R,
        format: hound::SampleFormat,
        bytes: u16,
        bits: u16,
    ) -> hound::Result<Self> {
        // WAVEFORMATEXTENSIBLE left-aligns valid bits. Hound 3.5.1's
        // (4, 24) decoder keeps the low 24 bits instead.
        let value = match (bytes, bits) {
            (4, 24) => i32::read(reader, format, 4, 32)? >> 8,
            _ => i32::read(reader, format, bytes, bits)?,
        };
        Ok(Self(value))
    }

    fn as_i16(self) -> i16 {
        self.0.as_i16()
    }

    fn write<W: std::io::Write>(self, _: &mut W, _: u16) -> hound::Result<()> {
        Err(hound::Error::Unsupported)
    }

    fn write_padded<W: std::io::Write>(self, _: &mut W, _: u16, _: u16) -> hound::Result<()> {
        Err(hound::Error::Unsupported)
    }
}

fn downmix_reference(samples: &mut Vec<f32>, sample_rate: u32) {
    let (stereo, _) = samples.as_chunks_mut::<2>();
    remove_dc_offset(stereo, 0, sample_rate);
    remove_dc_offset(stereo, 1, sample_rate);
    let len = stereo.len();
    let (mut left, mut right, mut mix) = (0., 0., 0.);
    for &[l, r] in stereo.iter() {
        let (l, r) = (f64::from(l), f64::from(r));
        left += l * l;
        right += r * r;
        mix += ((l + r) * 0.5).powi(2);
    }

    // Fall back only if averaging loses more than 10 dB relative to
    // the mean channel power, as with opposite-polarity microphone pairs.
    let cancelled = mix < 0.1 * (left + right) * 0.5;
    let stronger = usize::from(right > left);
    for i in 0..len {
        samples[i] = if cancelled {
            samples[2 * i + stronger]
        } else {
            (samples[2 * i] + samples[2 * i + 1]) * 0.5
        };
    }
    samples.truncate(len);
}

fn reference_metrics(wav: impl Read) -> anyhow::Result<SpeechMetrics> {
    let reader = reference_reader(wav).context("Invalid prosody_reference WAV")?;
    let spec = reader.spec();
    ensure!(
        (1..=2).contains(&spec.channels) && (8000..=96000).contains(&spec.sample_rate),
        "Use a mono or stereo prosody_reference WAV at 8 to 96 kHz"
    );
    let duration = reader.duration();
    ensure!(
        (spec.sample_rate.div_ceil(2)..=30 * spec.sample_rate).contains(&duration),
        "Use 0.5 to 30 seconds of reference speech"
    );

    // Hound yields one Result per declared interleaved sample. Propagate
    // decoding errors before reducing stereo pairs to a mono waveform.
    let mut samples = match spec.sample_format {
        hound::SampleFormat::Float => reader.into_samples::<f32>().collect::<Result<Vec<_>, _>>(),
        hound::SampleFormat::Int => {
            let scale = 2f32.powi(1 - i32::from(spec.bits_per_sample));
            reader
                .into_samples::<ReferencePcm>()
                .map(|s| s.map(|x| x.0 as f32 * scale))
                .collect()
        }
    }
    .context("Incomplete or invalid prosody_reference WAV")?;
    if spec.sample_format == hound::SampleFormat::Float {
        ensure!(
            samples.iter().all(|v| v.is_finite()),
            "Non-finite prosody_reference sample"
        );
        // Even finite float WAVs can overflow the FFT. Preserve relative
        // levels without amplifying quiet material.
        if samples.iter().any(|v| v.abs() > 1.) {
            normalize_audio(&mut samples);
        }
    }
    if spec.channels == 2 {
        downmix_reference(&mut samples, spec.sample_rate);
    } else {
        remove_dc_offset(samples.as_chunks_mut::<1>().0, 0, spec.sample_rate);
    }
    if spec.sample_rate != 24000 {
        samples = resample_reference(&samples, spec.sample_rate)?;
    }
    SpeechMetrics::measure(&samples).context("Reference speech is silent or invalid")
}

fn reference_prompt(metrics: &SpeechMetrics, zh: bool) -> anyhow::Result<String> {
    let span = metrics
        .pitch_span
        .context("Use reference speech with clear voiced sounds")?;
    let pitch = match (span, zh) {
        (s, true) if s >= 9. => " 語調高低起伏鮮明。",
        (s, true) if s < 4. => " 語調平穩，起伏輕柔。",
        (_, true) => " 語調自然起伏。",
        (s, false) if s >= 9. => " Use pronounced pitch changes.",
        (s, false) if s < 4. => " Keep pitch changes subtle.",
        (_, false) => " Vary pitch naturally.",
    };
    let rhythm = match (metrics.longest_pause_ms, zh) {
        (500.., true) => " 在語意轉折處留出明顯停頓。",
        (ms, true) if ms >= 200 || metrics.pause_ratio >= 0.1 => " 分句間稍作停頓。",
        (_, true) => " 語句連貫，停頓短促。",
        (500.., false) => " Leave a distinct pause at a change of thought.",
        (ms, false) if ms >= 200 || metrics.pause_ratio >= 0.1 => " Pause briefly between phrases.",
        (_, false) => " Keep phrases connected with short pauses.",
    };
    Ok(format!("{pitch}{rhythm}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{api::types::SpeechRequest, audio::write_wav_bytes, config::Qwen3TTSConfig};

    #[test]
    fn paragraph_directions_stay_out_of_spoken_text() {
        let req: SpeechRequest = serde_json::from_value(serde_json::json!({
            "input":"你猜？還有多久？\n\n只要三分鐘！","voice":"vivian","expressive":true,
            "emotions":["期待","驚喜"],"emphasis":["三分鐘"],"pace":"brisk"
        }))
        .unwrap();
        for stream in [false, true] {
            let plan = req
                .narration
                .plan(
                    req.prosody,
                    &req.input,
                    "chinese",
                    "像朋友聊天。",
                    stream,
                    None,
                )
                .unwrap();
            assert_eq!(
                plan.iter().map(|u| u.text.as_str()).collect::<Vec<_>>(),
                ["你猜？", "還有多久？", "只要三分鐘！"]
            );
            for u in &plan[..2] {
                assert!(u.instruction.contains("期待") && u.instruction.contains("提問"));
                assert!(!u.instruction.contains("三分鐘"));
            }
            assert!(
                plan[2].instruction.contains("驚喜")
                    && plan[2].instruction.contains("重讀「三分鐘」")
            );
            assert!(plan
                .iter()
                .all(|u| u.instruction.contains("朋友") && u.instruction.contains("輕快")));
        }
    }

    #[test]
    fn no_directions_preserve_previous_chunking() {
        let p = Prosody::default();
        let text = "One.\nTwo.";
        let plan = Narration::default()
            .plan(p, text, "english", "Warm", false, None)
            .unwrap();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].text, text);
        assert_eq!(plan[0].instruction, "Warm");
    }

    #[test]
    fn emphasis_requires_whole_words_in_the_same_utterance() {
        let mut n = Narration {
            emphasis: vec!["he".into()],
            ..Default::default()
        };
        let plan =
            |n: &Narration, text| n.plan(Prosody::default(), text, "english", "", false, None);
        let chunks = plan(&n, "the house\nhe left").unwrap();
        assert!(chunks[0].instruction.is_empty());
        assert_eq!(chunks[1].instruction, "Stress “he”.");
        assert!(plan(&n, "the hero, he's here").is_err());
        assert!(plan(&n, "the hero said “he”.").is_ok());
        n.emphasis = vec!["he left".into()];
        assert!(plan(&n, "the left and he leftover").is_err());
        assert!(plan(&n, "then he left!").is_ok());
        n.emphasis = vec!["año".into()];
        assert!(plan(&n, "daño").is_err());
    }

    #[test]
    fn emphasis_preserves_whitespace_within_one_utterance() {
        let plan = |text: &str, phrase: &str| {
            Narration {
                emphasis: vec![phrase.into()],
                ..Default::default()
            }
            .plan(Prosody::default(), text, "english", "", false, None)
        };
        for (text, phrase) in [("he left\nhe!", "he "), ("then he\nhe!", " he")] {
            let chunks = plan(text, phrase).unwrap();
            assert!(chunks[0].instruction.contains("Stress"));
            assert!(chunks[1].instruction.is_empty());
        }
        assert!(plan("he\nleft", "he\n").is_err());
        assert!(plan("he left", " ").is_err());
    }

    #[test]
    fn line_edge_whitespace_guides_emphasis_but_is_not_spoken() {
        let n = Narration {
            emphasis: vec![" he".into(), "left ".into()],
            emotions: vec!["calm".into(), "happy".into(), "warm".into()],
            ..Default::default()
        };
        let text = " he left\r\n \t\r\nhe left \nhe left";
        for streaming in [false, true] {
            let chunks = n
                .plan(Prosody::default(), text, "english", "", streaming, None)
                .unwrap();
            assert_eq!(chunks.len(), 3);
            assert!(chunks.iter().all(|c| c.text == "he left,"));
            assert_eq!(chunks[0].instruction, "Convey calm. Stress “ he”.");
            assert_eq!(chunks[1].instruction, "Convey happy. Stress “left ”.");
            assert_eq!(chunks[2].instruction, "Convey warm.");
        }
    }

    #[test]
    fn emphasis_ignores_inserted_punctuation() {
        let n = Narration {
            emphasis: vec!["Hello,".into()],
            ..Default::default()
        };
        let plan = |text| n.plan(Prosody::default(), text, "english", "", false, None);
        assert!(plan("Hello").is_err());
        let chunks = plan("Hello\nHello,").unwrap();
        assert_eq!(chunks[0].text, chunks[1].text);
        assert!(chunks[0].instruction.is_empty());
        assert!(chunks[1].instruction.contains("Stress"));
    }

    #[test]
    fn emphasis_uses_original_word_boundaries_across_chunks() {
        let text = format!("1,000 dollars {}", "more ".repeat(100));
        for streaming in [false, true] {
            let plan = |text: &str, phrase: &str| {
                Narration {
                    emphasis: vec![phrase.into()],
                    ..Default::default()
                }
                .plan(Prosody::default(), text, "english", "", streaming, None)
            };
            // The first chunk ends at the comma inside the number.
            assert!(plan(&text, "000").is_err());
            assert!(plan(&text, "1,000").is_err());
            let chunks = plan(&format!("{text}\n000"), "000").unwrap();
            assert_eq!(chunks[0].text, "1,");
            let (last, other) = chunks.split_last().unwrap();
            assert!(other.iter().all(|c| c.instruction.is_empty()));
            assert!(last.instruction.contains("Stress"));
        }
    }

    #[test]
    fn checks_missing_phrases_and_late_directions() {
        let p = Prosody::default();
        let mut n = Narration {
            emphasis: vec!["Two".into()],
            ..Default::default()
        };
        assert!(n.plan(p, "One.", "english", "", false, None).is_err());
        let plan = n.plan(p, "One.\nTwo.", "english", "", false, None).unwrap();
        assert!(plan[0].instruction.is_empty() && plan[1].instruction.contains("Stress"));
        let mut cfg = Qwen3TTSConfig::default();
        assert!(p.validate_plan(&cfg, &plan, false).is_err());
        cfg.tts_model_type = Some("custom_voice".into());
        cfg.tts_model_size = Some("1b7".into());
        assert!(p.validate_plan(&cfg, &plan, true).is_err());
        assert!(p.validate_plan(&cfg, &plan, false).is_ok());
        n.emotions = vec!["warm".into(), "sad".into()];
        assert!(n.plan(p, "Two.", "english", "", false, None).is_err());
    }

    fn tone(hz: f32) -> Vec<f32> {
        (0..8000)
            .map(|i| (std::f32::consts::TAU * hz * i as f32 / 16000.).sin() * 0.5)
            .collect()
    }

    #[test]
    fn v2_uses_context_across_lines_and_respects_explicit_directions() {
        let req: SpeechRequest = serde_json::from_value(serde_json::json!({
            "input": "你猜要等多久？\n\n只要三分鐘！",
            "emotions": ["好奇", "驚喜"], "pace": "slow", "emphasis": ["只要"],
            "expressive_v2": true
        }))
        .unwrap();
        for stream in [false, true] {
            let plan = req
                .narration
                .plan(req.prosody, &req.input, "chinese", "輕聲。", stream, None)
                .unwrap();
            assert_eq!(plan.len(), 2);
            assert_eq!(plan[1].text, "只要三分鐘！");
            assert!(plan[0].instruction.contains("好奇"));
            assert!(plan[1].instruction.contains("驚喜"));
            assert!(plan[1].instruction.contains("揭曉答案"));
            assert!(plan[1].instruction.contains("重讀「只要」"));
            assert!(!plan[1].instruction.contains("三分鐘"));
            assert!(plan
                .iter()
                .all(|c| c.instruction.starts_with("輕聲。 語速放慢")));
            assert!(!plan[1].instruction.contains("起句乾脆"));
        }
    }

    #[test]
    fn v2_preserves_reference_pitch_and_pause_directions() {
        let v2 = Prosody {
            expressive_v2: true,
            ..Default::default()
        };
        let wav = write_wav_bytes(&tone(200.), 16000).unwrap();
        let plan = Narration::default()
            .plan(v2, "Ready? Yes!", "english", "", false, Some(&wav))
            .unwrap();
        assert!(plan
            .iter()
            .all(|c| c.instruction.contains("Keep pitch changes subtle")
                && c.instruction.contains("Keep phrases connected")));
        assert!(!plan[0].instruction.contains("Lift the ending"));
        assert!(plan[1].instruction.contains("Reveal the answer"));
    }

    fn delivery(samples: &[f32]) -> anyhow::Result<String> {
        let wav = write_wav_bytes(samples, 16000)?;
        let plan = Narration::default().plan(
            Prosody::default(),
            "What happened?",
            "english",
            "",
            false,
            Some(&wav),
        )?;
        let chunk = plan.into_iter().next().unwrap();
        assert_eq!(chunk.text, "What happened?");
        Ok(chunk.instruction)
    }

    #[test]
    fn reference_pitch_and_internal_silence_guide_delivery() {
        let broad = [tone(100.), vec![0.; 9600], tone(200.)].concat();
        for (samples, pitch, gap) in [
            (tone(200.), "subtle", "connected"),
            (broad, "pronounced", "distinct"),
        ] {
            let style = delivery(&samples).unwrap();
            assert!(style.contains(pitch) && style.contains(gap), "{style}");
        }
    }

    #[test]
    fn dc_offset_does_not_hide_an_internal_pause() {
        let audio = [tone(100.), vec![0.; 9600], tone(200.)].concat();
        let expected = delivery(&audio).unwrap();
        assert!(expected.contains("distinct"));
        for offset in [0.01, -0.01] {
            let shifted: Vec<_> = audio.iter().map(|x| x + offset).collect();
            assert_eq!(delivery(&shifted).unwrap(), expected);
        }
    }

    #[test]
    fn digital_padding_does_not_bias_dc_correction() {
        for (gap, cue) in [(9600, "distinct"), (2400, "Pause briefly")] {
            let audio = [tone(200.), vec![0.; gap], tone(200.)].concat();
            let expected = delivery(&audio).unwrap();
            assert!(expected.contains(cue));
            for offset in [0.01, -0.01] {
                let shifted: Vec<_> = audio.iter().map(|x| x + offset).collect();
                let padded = [vec![0.; 32000], shifted, vec![0.; 32000]].concat();
                assert_eq!(delivery(&padded).unwrap(), expected);
            }
        }
    }

    #[test]
    fn dc_correction_splits_at_one_silent_frame_but_keeps_zero_crossings() {
        let mut audio = [0.; 87];
        audio[1..4].copy_from_slice(&[0.25, 0., 0.5]);
        audio[84..86].copy_from_slice(&[-0.75, -0.25]);
        remove_dc_offset(audio.as_chunks_mut::<1>().0, 0, 8000);
        assert_eq!(&audio[..4], &[0., 0., -0.25, 0.25]);
        assert_eq!(&audio[4..84], &[0.; 80]);
        assert_eq!(&audio[84..], &[-0.25, 0.25, 0.]);
    }

    #[test]
    fn dc_correction_preserves_silence_between_recordings() {
        let recording = |offset: f32| {
            tone(200.)
                .into_iter()
                .map(|x| x + offset)
                .collect::<Vec<_>>()
        };
        for (gap, cue) in [(9600, "distinct"), (2400, "Pause briefly")] {
            let clean = [tone(200.), vec![0.; gap], tone(200.)].concat();
            let expected = delivery(&clean).unwrap();
            assert!(expected.contains(cue));
            for offset in [0.01, -0.01] {
                let joined = [recording(0.01), vec![0.; gap], recording(offset)].concat();
                assert_eq!(delivery(&joined).unwrap(), expected);
            }
        }
    }

    #[test]
    fn rejects_dc_only_recordings() {
        let err = delivery(&[0.75; 16000]).unwrap_err();
        assert!(err.to_string().contains("silent"));
        let padded = [vec![0.; 8000], vec![0.75; 16000], vec![0.; 8000]].concat();
        assert!(delivery(&padded)
            .unwrap_err()
            .to_string()
            .contains("silent"));
    }

    #[test]
    fn pause_ratio_ignores_recording_padding() {
        let audio = [tone(200.), vec![0.; 2400], tone(200.)].concat();
        let expected = delivery(&audio).unwrap();
        assert!(expected.contains("Pause briefly"));
        let padded = [vec![0.; 8000], audio, vec![0.; 8000]].concat();
        assert_eq!(delivery(&padded).unwrap(), expected);
    }

    #[test]
    fn partial_frame_padding_preserves_the_ten_percent_pause_cue() {
        for sr in [24000, 16000] {
            let tone = |ms: u32| {
                (0..ms * sr / 1000)
                    .map(|i| (std::f32::consts::TAU * 200. * i as f32 / sr as f32).sin() * 0.25)
                    .collect::<Vec<_>>()
            };
            let audio = [tone(405), vec![0.; (155 * sr / 1000) as usize], tone(940)].concat();
            let measure = |padding: usize| {
                let mut padded = vec![0.; padding];
                padded.extend_from_slice(&audio);
                padded.resize(padded.len() + padding, 0.);
                let wav = write_wav_bytes(&padded, sr).unwrap();
                reference_metrics(wav.as_slice()).unwrap()
            };
            let expected = measure(0);
            assert_eq!(expected.pause_ms, 150);
            assert_eq!(expected.pause_ratio, 0.1);
            let cue = reference_prompt(&expected, false).unwrap();
            assert!(cue.contains("Pause briefly"));
            for padding in [sr as usize / 200, 1, sr as usize / 100 - 1] {
                let actual = measure(padding);
                assert_eq!(
                    actual.pause_ms, expected.pause_ms,
                    "{sr} Hz, {padding} samples"
                );
                assert_eq!(
                    actual.pause_ratio, expected.pause_ratio,
                    "{sr} Hz, {padding} samples"
                );
                assert_eq!(reference_prompt(&actual, false).unwrap(), cue);
                assert!(actual.seconds > expected.seconds);
            }
        }
    }

    #[test]
    fn resampling_preserves_digital_gaps_at_the_pause_threshold() {
        for sr in [24000, 16000, 8000, 44100, 48000] {
            // Four 300 ms bursts with abrupt boundaries and three 100 ms gaps.
            let burst: Vec<_> = (0..sr * 3 / 10)
                .map(|i| (std::f32::consts::TAU * 200. * i as f32 / sr as f32).cos() * 0.3)
                .collect();
            let mut audio = burst.clone();
            for _ in 0..3 {
                audio.resize(audio.len() + (sr / 10) as usize, 0.);
                audio.extend_from_slice(&burst);
            }
            // Shift the activity grid without changing any of the three gaps.
            for lead in [0, 1, sr as usize / 200] {
                audio[..lead].fill(0.);
                let wav = write_wav_bytes(&audio, sr).unwrap();
                let metrics = reference_metrics(wav.as_slice()).unwrap();
                assert_eq!(metrics.seconds, 1.5);
                assert_eq!(
                    metrics.longest_pause_ms, 100,
                    "{sr} Hz, {lead} leading zeros"
                );
                assert_eq!(metrics.pause_ms, 300, "{sr} Hz, {lead} leading zeros");
                assert_eq!(metrics.pause_ratio, 0.2, "{sr} Hz, {lead} leading zeros");
                assert!(reference_prompt(&metrics, false)
                    .unwrap()
                    .contains("Pause briefly"));
            }
        }
    }

    #[test]
    fn resampling_keeps_reference_duration_and_voiced_ending() {
        for sr in [44101, 8000, 44100, 96000] {
            // A 550 ms recording with speech only in the final 150 ms.
            let len = (sr * 55 + 50) / 100;
            let audio: Vec<_> = (0..len)
                .map(|i| {
                    if i < sr * 4 / 10 {
                        0.
                    } else {
                        (std::f32::consts::TAU * 200. * i as f32 / sr as f32).sin() * 0.5
                    }
                })
                .collect();
            let wav = write_wav_bytes(&audio, sr).unwrap();
            let metrics =
                reference_metrics(wav.as_slice()).unwrap_or_else(|e| panic!("{sr} Hz: {e}"));
            let expected = (f64::from(len) * 24000. / f64::from(sr)).round();
            assert_eq!((metrics.seconds * 24000.).round(), expected, "{sr} Hz");
            assert_eq!(metrics.pitch_hz, Some(200.), "{sr} Hz");
            assert!(metrics.pitch_span.is_some(), "{sr} Hz");
        }
    }

    #[test]
    fn riff_metadata_is_word_aligned_before_format_and_audio() {
        let wav = write_wav_bytes(&tone(200.), 16000).unwrap();
        let expected = reference_metrics(wav.as_slice()).unwrap();
        // The pad byte is outside the chunk's declared payload. Include
        // even-length metadata and a false "data" tag in the payload too.
        let mut tagged = wav;
        tagged.splice(36..36, *b"JUNK\x01\0\0\0x\0JUNK\x04\0\0\0data");
        tagged.splice(12..12, *b"JUNK\x03\0\0\0abc\0");
        let size = (tagged.len() - 8) as u32;
        tagged[4..8].copy_from_slice(&size.to_le_bytes());
        let actual = reference_metrics(tagged.as_slice()).unwrap();
        assert_eq!(actual.seconds, expected.seconds);
        assert_eq!(actual.pitch_hz, expected.pitch_hz);
        assert_eq!(actual.rms_dbfs, expected.rms_dbfs);
        assert!(reference_metrics(&tagged[..23]).is_err());
        tagged.remove(23); // Missing pad byte before the fmt chunk.
        assert!(reference_metrics(tagged.as_slice()).is_err());
    }

    fn pcm24_reference(channels: u16, width: u16, samples: impl Iterator<Item = i32>) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: 24000,
            bits_per_sample: width,
            sample_format: hound::SampleFormat::Int,
        };
        let mut wav = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
        for sample in samples {
            writer.write_sample(sample << (width - 24)).unwrap();
        }
        writer.finalize().unwrap();
        let mut bytes = wav.into_inner();
        // Write full-width samples above so the valid bits are left-aligned.
        // In hound's WAVEFORMATEXTENSIBLE header wValidBitsPerSample is at 38.
        assert_eq!(&bytes[20..22], &0xfffeu16.to_le_bytes());
        bytes[38..40].copy_from_slice(&24u16.to_le_bytes());
        bytes
    }

    #[test]
    fn left_aligned_pcm24_matches_packed_pcm24() {
        let measure = |width| {
            let samples = (0..38400).map(|i| {
                // A quiet background during the 600 ms pause.
                let level = if (12000..26400).contains(&i) {
                    4096.
                } else {
                    4_000_000.
                };
                (level * (std::f32::consts::TAU * i as f32 / 120.).sin()) as i32
            });
            let wav = pcm24_reference(1, width, samples);
            reference_metrics(wav.as_slice()).unwrap()
        };
        let packed = measure(24);
        assert_eq!(packed.longest_pause_ms, 600);
        assert_eq!(packed.pitch_hz, Some(200.));
        let padded = measure(32);
        assert_eq!(padded.longest_pause_ms, packed.longest_pause_ms);
        assert_eq!(padded.pitch_hz, packed.pitch_hz);
        assert_eq!(padded.rms_dbfs, packed.rms_dbfs);
        assert_eq!(
            reference_prompt(&padded, false).unwrap(),
            reference_prompt(&packed, false).unwrap()
        );
    }

    #[test]
    fn channel_specific_dc_correction_preserves_digital_pauses() {
        let tone = (0..12000).map(|i| {
            420_000 + (2_000_000. * (std::f32::consts::TAU * i as f32 / 120.).sin()) as i32
        });
        let speech = tone
            .clone()
            .chain(std::iter::repeat_n(0, 14400))
            .chain(tone);
        // A single PCM16 step on the otherwise silent channel must not
        // hide the other channel's 600 ms digital pause.
        for (channel, dc) in [(0, 0), (0, 256), (1, -256)] {
            let stereo = speech.clone().flat_map(|x| {
                let mut frame = [dc; 2];
                frame[channel] = x;
                frame
            });
            let wav = pcm24_reference(2, 24, stereo);
            let metrics = reference_metrics(wav.as_slice()).unwrap();
            assert_eq!(
                metrics.longest_pause_ms, 600,
                "channel {channel}, offset {dc}"
            );
            assert!(reference_prompt(&metrics, false)
                .unwrap()
                .contains("distinct"));
        }
    }

    #[test]
    fn stereo_cancellation_uses_the_stronger_channel() {
        let tone = (0..12000)
            .map(|i| (1_000_000. * (std::f32::consts::TAU * i as f32 / 120.).sin()) as i32);
        let mono = pcm24_reference(1, 24, tone.clone().map(|x| x * 4));
        let expected = reference_metrics(mono.as_slice()).unwrap();
        // The third pair has a large DC offset on the weaker channel.
        // The last pair should still be averaged, giving the same mono level.
        for (left, right, dc) in [(4, -4, 0), (4, -3, 0), (-3, 4, 4_000_000), (3, 5, 0)] {
            let stereo = tone.clone().flat_map(|x| [left * x + dc, right * x]);
            let wav = pcm24_reference(2, 24, stereo);
            let actual = reference_metrics(wav.as_slice()).unwrap();
            assert_eq!(actual.pitch_hz, expected.pitch_hz);
            if left * right < 0 {
                assert_eq!(actual.rms_dbfs, expected.rms_dbfs);
            } else {
                // Each corrected channel rounds to f32 before averaging.
                assert!((actual.rms_dbfs - expected.rms_dbfs).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn stereo_cancellation_ignores_padding_around_dc_biased_speech() {
        let voice = (0..12000).flat_map(|i| {
            let x =
                0.025 * std::f32::consts::SQRT_2 * (std::f32::consts::TAU * i as f32 / 120.).sin();
            [0.1 + x, 0.1 - x].map(|s| (s * 8388608.) as i32)
        });
        let measure = |padding: usize| {
            let zeros = std::iter::repeat_n(0, padding * 2);
            let stereo = zeros.clone().chain(voice.clone()).chain(zeros);
            let wav = pcm24_reference(2, 24, stereo);
            reference_metrics(wav.as_slice()).unwrap()
        };
        let expected = measure(0);
        assert_eq!(expected.pitch_hz, Some(200.));
        // The 5 ms edges straddle 10 ms analysis windows.
        let padded = measure(120);
        assert_eq!(padded.seconds, 0.51);
        assert_eq!(padded.pitch_hz, expected.pitch_hz);
        assert_eq!(
            reference_prompt(&padded, false).unwrap(),
            reference_prompt(&expected, false).unwrap()
        );
    }

    fn float_reference(channels: u16, first: f32, amplitude: f32) -> Vec<u8> {
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels,
            sample_rate: 16000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
        for i in 0..8000 {
            let tone = (std::f32::consts::TAU * 200. * i as f32 / 16000.).sin() * amplitude;
            for ch in 0..channels {
                let value = if i == 0 && ch == 0 { first } else { tone };
                writer.write_sample(value).unwrap();
            }
        }
        writer.finalize().unwrap();
        wav.into_inner()
    }

    #[test]
    fn rejects_nonfinite_samples_before_resampling() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(reference_metrics(float_reference(1, value, 0.5).as_slice()).is_err());
        }
        let loud = float_reference(1, 0., f32::MAX);
        assert_eq!(
            reference_metrics(loud.as_slice()).unwrap().pitch_hz,
            Some(200.)
        );
    }

    #[test]
    fn rejects_long_recordings_after_reading_only_the_header() {
        let wav = write_wav_bytes(&vec![0.; 31 * 8000], 8000).unwrap();
        let mut reader = std::io::Cursor::new(wav);
        let err = reference_metrics(&mut reader).unwrap_err();
        assert!(err.to_string().contains("30 seconds"));
        assert_eq!(reader.position(), 44);
    }

    #[test]
    fn rejects_stereo_block_alignment_with_a_partial_channel() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 24000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        // 48,004 bytes leave a partial five-byte frame. Even 60,000 bytes
        // (a multiple of both four and five) cannot make that layout valid.
        for frames in [12001, 15000] {
            let mut wav = io::Cursor::new(Vec::new());
            let mut writer = hound::WavWriter::new(&mut wav, spec).unwrap();
            for i in 0..frames {
                let sample = (12000. * (std::f32::consts::TAU * i as f32 / 120.).sin()) as i16;
                writer.write_sample(sample).unwrap();
                writer.write_sample(sample).unwrap();
            }
            writer.finalize().unwrap();
            let mut bytes = wav.into_inner();
            let valid = reference_metrics(bytes.as_slice()).unwrap();
            assert_eq!(valid.seconds, frames as f64 / 24000.);

            // Keep the byte rate consistent with the malformed block size.
            bytes[28..32].copy_from_slice(&120000u32.to_le_bytes());
            bytes[32..34].copy_from_slice(&5u16.to_le_bytes());
            let mut reader = io::Cursor::new(bytes);
            let err = reference_metrics(&mut reader).unwrap_err();
            assert!(err.to_string().contains("Invalid prosody_reference WAV"));
            assert!(reader.position() <= 44);
        }
    }

    #[test]
    fn rejects_missing_final_stereo_channel() {
        let mut wav = float_reference(2, 0., 0.5);
        assert_eq!(
            reference_metrics(wav.as_slice()).unwrap().pitch_hz,
            Some(200.)
        );
        wav.truncate(wav.len() - 4);
        assert!(reference_metrics(wav.as_slice()).is_err());
    }

    #[test]
    fn invalid_reference_fails_before_synthesis() {
        for bad in [
            vec![1, 2],
            write_wav_bytes(&[0.; 16000], 16000).unwrap(),
            write_wav_bytes(&[0.2; 512], 24000).unwrap(),
            write_wav_bytes(&[0.1; 24000], 24000).unwrap(),
        ] {
            assert!(Narration::default()
                .plan(
                    Prosody::default(),
                    "Hello",
                    "english",
                    "",
                    false,
                    Some(&bad)
                )
                .is_err());
        }
    }
}
