// SPDX-License-Identifier: Apache-2.0

//! Turn paragraph directions and optional reference WAV measurements into
//! CustomVoice style instructions. Speaker conditioning stays unchanged.

use super::prosody::{Prosody, Utterance};
use crate::audio::{analysis::SpeechMetrics, load_wav_bytes, resample};
use anyhow::{ensure, Context};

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
        if self.emotions.is_empty()
            && self.emphasis.is_empty()
            && self.pace.is_none()
            && reference_wav.is_none()
        {
            return Ok(prosody.plan(text, language, instruction, streaming));
        }

        let paragraphs: Vec<_> = text
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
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
        let mut common = instruction.trim().to_owned();
        if let Some(bytes) = reference_wav {
            let metrics = reference_metrics(bytes)?;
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
            chunks.extend(prosody.plan(line, language, &style, streaming && chunks.is_empty()));
        }
        for phrase in &self.emphasis {
            let phrase = phrase.trim();
            let mut found = false;
            for chunk in &mut chunks {
                if chunk.text.contains(phrase) {
                    found = true;
                    let cue = if zh {
                        format!("重讀「{phrase}」。")
                    } else {
                        format!("Stress “{phrase}”.")
                    };
                    if !chunk.instruction.is_empty() {
                        chunk.instruction.push(' ');
                    }
                    chunk.instruction.push_str(&cue);
                }
            }
            ensure!(
                found,
                "Emphasis phrase must occur within one utterance: {phrase}"
            );
        }
        Ok(chunks)
    }
}

fn reference_metrics(bytes: &[u8]) -> anyhow::Result<SpeechMetrics> {
    let reader = hound::WavReader::new(std::io::Cursor::new(bytes))
        .context("Invalid prosody_reference WAV")?;
    let spec = reader.spec();
    ensure!(
        (1..=2).contains(&spec.channels) && (8000..=96000).contains(&spec.sample_rate),
        "Use a mono or stereo prosody_reference WAV at 8 to 96 kHz"
    );
    let duration = reader.duration();
    ensure!(
        (spec.sample_rate / 2..=30 * spec.sample_rate).contains(&duration),
        "Use 0.5 to 30 seconds of reference speech"
    );
    let (mut samples, sr) = load_wav_bytes(bytes)?;
    ensure!(
        samples.len() == duration as usize,
        "Incomplete prosody_reference WAV"
    );
    if sr != 24000 {
        samples = resample(&samples, sr, 24000)?;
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
    let gaps = metrics.pause_ms as f64 / (1000. * metrics.seconds);
    let rhythm = match (metrics.longest_pause_ms, zh) {
        (500.., true) => " 在語意轉折處留出明顯停頓。",
        (ms, true) if ms >= 200 || gaps >= 0.1 => " 分句間稍作停頓。",
        (_, true) => " 語句連貫，停頓短促。",
        (500.., false) => " Leave a distinct pause at a change of thought.",
        (ms, false) if ms >= 200 || gaps >= 0.1 => " Pause briefly between phrases.",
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

    #[test]
    fn reference_pitch_and_internal_silence_guide_delivery() {
        let tone = |hz: f32| {
            (0..8000)
                .map(|i| (std::f32::consts::TAU * hz * i as f32 / 16000.).sin() * 0.5)
                .collect::<Vec<_>>()
        };
        let broad = [tone(100.), vec![0.; 9600], tone(200.)].concat();
        for (samples, pitch, gap) in [
            (tone(200.), "subtle", "connected"),
            (broad, "pronounced", "distinct"),
        ] {
            let wav = write_wav_bytes(&samples, 16000).unwrap();
            let plan = Narration::default()
                .plan(
                    Prosody::default(),
                    "What happened?",
                    "english",
                    "",
                    false,
                    Some(&wav),
                )
                .unwrap();
            assert_eq!(plan[0].text, "What happened?");
            let style = &plan[0].instruction;
            assert!(style.contains(pitch) && style.contains(gap), "{style}");
        }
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
