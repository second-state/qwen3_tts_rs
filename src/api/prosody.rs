// SPDX-License-Identifier: Apache-2.0

//! Shared sentence prompts and pause control for preset voices and the speech API.

use super::chunking::{chunk_utterances, ensure_punctuation, CLOSERS};
use crate::config::{Qwen3TTSConfig, TTSModelType};

pub(super) mod v2;

/// Opt-in delivery controls, shared by CLI flags and JSON request fields.
#[derive(Clone, Copy, Debug, Default, clap::Args, serde::Deserialize)]
pub struct Prosody {
    /// Use sentence-specific delivery instructions with 1.7B CustomVoice.
    #[arg(long)]
    #[serde(default)]
    pub expressive: bool,

    /// Plan delivery across sentences with 1.7B CustomVoice. Takes precedence over --expressive.
    #[arg(long)]
    #[serde(default)]
    pub expressive_v2: bool,

    /// Limit long pauses in milliseconds (350 in expressive mode, 0 disables).
    #[arg(long)]
    pub max_pause_ms: Option<u32>,
}

/// One synthesis call. Instructions are always separate from spoken text.
#[derive(Debug)]
pub struct Utterance {
    /// Text spoken by the requested voice.
    pub text: String,
    /// Style prompt for this sentence.
    pub instruction: String,
}

impl Prosody {
    fn per_sentence(self) -> bool {
        self.expressive || self.expressive_v2
    }

    pub(super) fn pause_limit_ms(self) -> u32 {
        self.max_pause_ms
            .unwrap_or(if self.per_sentence() { 350 } else { 0 })
    }

    /// Check all generated directions, including emphasis on a later chunk.
    pub fn validate_plan(
        self,
        config: &Qwen3TTSConfig,
        chunks: &[Utterance],
        cloning: bool,
    ) -> Result<(), &'static str> {
        let has_instructions = chunks
            .iter()
            .any(|chunk| !chunk.instruction.trim().is_empty());
        self.validate_style(config, has_instructions, cloning)
    }

    /// Check capabilities before generating audio or starting an SSE response.
    pub fn validate(
        self,
        config: &Qwen3TTSConfig,
        instruction: &str,
        cloning: bool,
    ) -> Result<(), &'static str> {
        self.validate_style(config, !instruction.trim().is_empty(), cloning)
    }

    pub(super) fn validate_style(
        self,
        config: &Qwen3TTSConfig,
        has_instructions: bool,
        cloning: bool,
    ) -> Result<(), &'static str> {
        if self.per_sentence() || has_instructions {
            if cloning {
                return Err("audio_sample cannot be combined with expressive or instructions");
            }
            if config.get_tts_model_type() != TTSModelType::CustomVoice
                || config.tts_model_size.as_deref() != Some("1b7")
            {
                return Err("Style instructions require Qwen3-TTS-12Hz-1.7B-CustomVoice. Load that model or use max_pause_ms alone.");
            }
        }
        Ok(())
    }

    /// Keep a passage intact in normal mode. In expressive mode each sentence
    /// gets its own user turn while retaining the caller's overall direction.
    pub fn plan(
        self,
        text: &str,
        language: &str,
        instruction: &str,
        streaming: bool,
    ) -> Vec<Utterance> {
        let mut chunks: Vec<_> = self
            .plan_with_sources(text, language, instruction, streaming)
            .map(|(_, chunk)| chunk)
            .collect();
        if self.expressive_v2 {
            v2::direct(&mut chunks, language, v2::Overrides::default());
        }
        chunks
    }

    pub(super) fn plan_with_sources<'a>(
        self,
        text: &'a str,
        language: &str,
        instruction: &'a str,
        streaming: bool,
    ) -> impl Iterator<Item = (&'a str, Utterance)> {
        let chinese = language.eq_ignore_ascii_case("chinese");
        chunk_utterances(text, streaming, self.per_sentence())
            .into_iter()
            .map(move |source| {
                let text = ensure_punctuation(source);
                // V2 needs both neighbors, including across lines with their own directions.
                let instruction = if self.expressive && !self.expressive_v2 {
                    sentence_instruction(&text, chinese, instruction.trim())
                } else {
                    instruction.trim().to_owned()
                };
                (source, Utterance { text, instruction })
            })
    }

    /// Shorten only sustained quiet intervals. Each edge gets half the pause
    /// budget so adjacent chunks can be emitted independently, including SSE.
    pub fn limit_pauses(self, samples: &mut Vec<f32>, sample_rate: u32) {
        let ms = self.pause_limit_ms();
        if ms == 0 || samples.is_empty() {
            return;
        }
        let limit = (u64::from(sample_rate) * u64::from(ms) / 1000) as usize;
        let frame = (sample_rate as usize / 100).max(1); // 10 ms
        let mut quiet_start = 0;
        let mut copy_from = 0;
        let mut output = Vec::new();
        for (i, block) in samples.chunks(frame).enumerate() {
            // Mean-square threshold equivalent to -50 dBFS.
            if block.iter().map(|x| x * x).sum::<f32>() < 1e-5 * block.len() as f32 {
                continue;
            }
            let end = i * frame;
            if quiet_start == 0 {
                copy_from = end.saturating_sub(limit / 2);
            } else if end - quiet_start > limit {
                // Crossfade the quiet middle over up to 5 ms, leaving the
                // onset and release of the neighboring words untouched.
                let fade = (frame / 2).min(limit / 2);
                let left = quiet_start + (limit - fade) / 2;
                let right = left + (end - quiet_start - limit);
                output.extend_from_slice(&samples[copy_from..left]);
                for j in 0..fade {
                    let t = (j + 1) as f32 / (fade + 1) as f32;
                    output.push(samples[left + j] * (1.0 - t) + samples[right + j] * t);
                }
                copy_from = right + fade;
            }
            quiet_start = end + block.len();
        }
        let end = samples.len().min(quiet_start + limit / 2);
        if output.is_empty() {
            samples.truncate(end);
            samples.drain(..copy_from);
        } else {
            output.extend_from_slice(&samples[copy_from..end]);
            *samples = output;
        }
    }
}

fn sentence_instruction(text: &str, chinese: bool, base: &str) -> String {
    let base = match (base, chinese) {
        ("", true) => "像跟朋友分享故事，語調生動自然，語速有快有慢。",
        ("", false) => "Speak conversationally with lively, varied pitch and pacing.",
        _ => base,
    };
    let text = text.trim_end_matches(|c| CLOSERS.contains(c));
    let (zh, en) = if text.ends_with(['？', '?']) {
        (
            "帶著好奇提問，句尾微微上揚。",
            "Ask with curiosity and a slight lift at the end.",
        )
    } else if text.ends_with(['！', '!']) {
        (
            "突出關鍵詞，收尾有力。",
            "Stress the key words and finish with energy.",
        )
    } else if has_contrast(text) {
        (
            "轉折前稍停，強調後半句。",
            "Pause briefly before the contrast and emphasize the change.",
        )
    } else {
        (
            "重點稍放慢，自然收尾。",
            "Slow slightly on the main point and let the phrase settle.",
        )
    };
    let cue = if chinese { zh } else { en };
    format!("{base} {cue}")
}

fn has_contrast(text: &str) -> bool {
    const MARKERS: &[&str] = &[
        "但是", "不過", "不过", "然而", "其實", "其实", "結果", "结果", "可是", "卻", "却",
    ];
    MARKERS.iter().any(|marker| text.contains(marker))
        || text.split(|c: char| !c.is_ascii_alphabetic()).any(|word| {
            matches!(
                word.to_ascii_lowercase().as_str(),
                "but" | "yet" | "however" | "instead" | "actually"
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::types::SpeechRequest;

    const EXPRESSIVE: Prosody = Prosody {
        expressive: true,
        expressive_v2: false,
        max_pause_ms: None,
    };

    #[test]
    fn plain_requests_preserve_one_prompt_and_do_not_trim_audio() {
        let req: SpeechRequest = serde_json::from_str(r#"{"input":"真的嗎？太好了！"}"#).unwrap();
        let chunks = req.prosody.plan(&req.input, "chinese", "輕聲", false);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, req.input);
        assert_eq!(chunks[0].instruction, "輕聲");
        let mut audio = vec![0.0; 24000];
        req.prosody.limit_pauses(&mut audio, 24000);
        assert_eq!(audio.len(), 24000);
    }

    #[test]
    fn sentence_cues_retain_direction_and_stay_out_of_spoken_text() {
        let req: SpeechRequest = serde_json::from_str(r#"{"input":"「多久？」三分鐘！不過，還有一次機會。","expressive":true,"max_pause_ms":280}"#).unwrap();
        assert_eq!(req.prosody.max_pause_ms, Some(280));
        for streaming in [true, false] {
            let chunks = req
                .prosody
                .plan(&req.input, "Chinese", "溫柔地說", streaming);
            assert_eq!(chunks.len(), 3);
            assert_eq!(
                chunks.iter().map(|c| c.text.as_str()).collect::<String>(),
                req.input
            );
            assert!(chunks.iter().all(|c| c.instruction.starts_with("溫柔地說")));
            assert!(chunks[0].instruction.contains("提問"));
            assert!(chunks[1].instruction.contains("有力"));
            assert!(chunks[2].instruction.contains("轉折"));
        }
        let english = EXPRESSIVE.plan("Ready? Yes! But wait.", "english", "", false);
        assert_eq!(english.len(), 3);
        assert!(english[0].instruction.contains("curiosity"));
        assert!(english[1].instruction.contains("energy"));
        assert!(english[2].instruction.contains("contrast"));
    }

    #[test]
    fn unsupported_combinations_fail_before_synthesis() {
        let mut config = Qwen3TTSConfig {
            tts_model_type: Some("custom_voice".into()),
            tts_model_size: Some("1b7".into()),
            ..Default::default()
        };
        let v2 = Prosody {
            expressive_v2: true,
            ..Default::default()
        };
        assert!(v2.validate(&config, "", false).is_ok());
        assert!(v2.validate(&config, "", true).is_err());
        assert!(EXPRESSIVE.validate(&config, "", false).is_ok());
        assert!(EXPRESSIVE.validate(&config, "", true).is_err());
        assert!(Prosody::default().validate(&config, "happy", true).is_err());
        config.tts_model_size = Some("0b6".into());
        assert!(v2.validate(&config, "", false).is_err());
        assert!(EXPRESSIVE.validate(&config, "", false).is_err());
        assert!(Prosody::default()
            .validate(&config, "happy", false)
            .is_err());
        let pauses = Prosody {
            expressive: false,
            expressive_v2: false,
            max_pause_ms: Some(200),
        };
        assert!(pauses.validate(&config, "", false).is_ok());
        config.tts_model_type = Some("base".into());
        config.tts_model_size = Some("1b7".into());
        assert!(EXPRESSIVE.validate(&config, "", false).is_err());
        assert!(v2.validate(&config, "", false).is_err());
        assert!(pauses.validate(&config, "", true).is_ok());
    }

    #[test]
    fn pauses_preserve_speech_and_cap_both_sides_of_chunk_boundaries() {
        let mut samples = [
            vec![0.0; 500],
            vec![0.25; 100],
            vec![0.0; 600],
            vec![-0.4; 120],
            vec![0.0; 700],
        ]
        .concat();
        EXPRESSIVE.limit_pauses(&mut samples, 1000);
        let expected = [
            vec![0.0; 175],
            vec![0.25; 100],
            vec![0.0; 350],
            vec![-0.4; 120],
            vec![0.0; 175],
        ]
        .concat();
        assert_eq!(samples, expected);
        let original = samples.clone();
        let off = Prosody {
            max_pause_ms: Some(0),
            ..EXPRESSIVE
        };
        off.limit_pauses(&mut samples, 1000);
        assert_eq!(samples, original);
        let opt = Prosody {
            max_pause_ms: Some(100),
            ..Default::default()
        };
        let mut joined = Vec::new();
        for mut chunk in [
            [vec![0.1; 100], vec![0.0; 300]].concat(),
            [vec![0.0; 500], vec![0.2; 90]].concat(),
        ] {
            opt.limit_pauses(&mut chunk, 1000);
            joined.extend(chunk);
        }
        assert_eq!(
            joined,
            [vec![0.1; 100], vec![0.0; 100], vec![0.2; 90]].concat()
        );
    }

    #[test]
    fn short_gaps_and_quiet_speech_are_untouched() {
        let original = [vec![0.01; 24000], vec![0.0; 2400], vec![-0.01; 2413]].concat();
        let mut samples = original.clone();
        EXPRESSIVE.limit_pauses(&mut samples, 24000);
        assert_eq!(samples, original);
        let mut silent = vec![0.0; 48000];
        EXPRESSIVE.limit_pauses(&mut silent, 24000);
        assert_eq!(silent.len(), 4200);
        EXPRESSIVE.limit_pauses(&mut Vec::new(), 24000);
    }
}
