// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Reference voices kept as files in a folder.
//!
//! A voice is a speaker given by recordings instead of by an ID of the model.
//! The model continues a recording with the text to speak, so the speech has
//! the recording's voice and also its accent and language habits. A voice
//! that should speak two languages well therefore has a recording in each.
//!
//! | File | Content |
//! |------|---------|
//! | `<name>.wav`, `<name>.txt` | A recording and exactly what it says |
//! | `<name>.<language>.wav`, `<name>.<language>.txt` | A recording in one language (`en`, `zh`, ...), used for text in that language |
//! | `<name>.lang` | The language of requests that name none, such as `zh-TW` |
//! | `default` | The name of the voice that answers to names the folder does not have |

use crate::api::types::voice_choices;
use crate::error::{Qwen3TTSError::InvalidInput, Result};
use crate::inference::{is_language, language_name, CANTONESE};
use std::collections::BTreeMap;
use std::path::Path;

/// One recording of a voice.
#[derive(Debug, Clone)]
pub struct Recording {
    /// The language the recording is in, as the models name it (`chinese`),
    /// when the file name gives one.
    pub language: Option<String>,
    /// Mono samples.
    pub samples: Vec<f32>,
    /// Sample rate of `samples`.
    pub rate: u32,
    /// What the recording says, as the model reads it best
    /// (see [`crate::chinese::for_model`]).
    pub text: String,
}

/// A voice of a folder.
#[derive(Debug, Clone, Default)]
pub struct Voice {
    /// The language tag of `<name>.lang`: what a request with this voice
    /// uses when it names no language.
    pub language: Option<String>,
    /// The recordings, the one without a language first.
    pub recordings: Vec<Recording>,
}

impl Voice {
    /// The index of the recording to continue for text in `language`
    /// (a name or a code): the recording in that language, else the one
    /// without a language, else the first.
    pub fn recording_for(&self, language: &str) -> usize {
        let wanted = language_name(language);
        let of = |language: Option<&str>| {
            self.recordings
                .iter()
                .position(|r| match (r.language.as_deref(), language) {
                    (Some(have), Some(wanted)) => have.eq_ignore_ascii_case(wanted),
                    (None, None) => true,
                    _ => false,
                })
        };
        // Cantonese text is nearer to a Chinese recording than to any other.
        let chinese = || (wanted == CANTONESE).then(|| of(Some("chinese"))).flatten();
        of(Some(wanted))
            .or_else(chinese)
            .or_else(|| of(None))
            .unwrap_or(0)
    }

    /// The languages that have a recording of their own.
    pub fn languages(&self) -> Vec<String> {
        self.recordings
            .iter()
            .filter_map(|r| r.language.clone())
            .collect()
    }
}

/// The voices of a folder, by lower-case name.
#[derive(Debug, Clone, Default)]
pub struct VoiceFolder {
    /// The voices.
    pub voices: BTreeMap<String, Voice>,
    /// The voice named in the folder's `default` file.
    pub default: Option<String>,
}

/// Split a file stem into the voice name and the language of the recording:
/// `vivian.zh` is `vivian` in Chinese, `vivian` and `mr.smith` have none.
fn split_stem(stem: &str) -> (&str, Option<&str>) {
    match stem.rsplit_once('.') {
        Some((name, language)) if !name.is_empty() && is_language(language) => {
            (name, Some(language))
        }
        _ => (stem, None),
    }
}

impl VoiceFolder {
    /// Read every recording of `dir`. `check_language` says whether the
    /// model in use accepts a language tag; a tag it rejects is an error
    /// here and not in the first request that uses the voice.
    pub fn load(dir: &Path, check_language: impl Fn(&str) -> Result<()>) -> Result<Self> {
        let mut clips: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav")))
            .collect();
        clips.sort();
        let mut voices: BTreeMap<String, Voice> = BTreeMap::new();
        for clip in clips {
            let stem = clip
                .file_stem()
                .and_then(|s| s.to_str())
                .ok_or_else(|| InvalidInput(format!("Voice file name {clip:?} is not text")))?;
            let (file_name, own_language) = split_stem(stem);
            let name = file_name.to_lowercase();
            let text = std::fs::read_to_string(clip.with_extension("txt")).map_err(|e| {
                InvalidInput(format!(
                    "Voice '{name}' needs its transcript in {stem}.txt: {e}"
                ))
            })?;
            let text = text.trim();
            if text.is_empty() {
                return Err(InvalidInput(format!("Voice '{name}': {stem}.txt is empty")));
            }
            let voice = voices.entry(name.clone()).or_default();
            if voice.language.is_none() {
                if let Ok(tag) = std::fs::read_to_string(dir.join(format!("{file_name}.lang"))) {
                    let tag = tag.trim().to_owned();
                    check_language(&tag)?;
                    voice.language = Some(tag);
                }
            }
            if let Some(language) = own_language {
                check_language(language)?;
            }
            // The transcript as the model reads it best: see `chinese`.
            let text = match own_language.or(voice.language.as_deref()) {
                Some(tag) => crate::chinese::for_model(text, tag).into_owned(),
                None => text.to_owned(),
            };
            let (samples, rate) = crate::audio::load_wav_file(&clip.to_string_lossy())?;
            if samples.is_empty() {
                return Err(InvalidInput(format!(
                    "Voice '{name}': {stem}.wav contains no audio"
                )));
            }
            let recording = Recording {
                language: own_language.map(|l| language_name(l).to_lowercase()),
                samples,
                rate,
                text,
            };
            // The recording without a language goes first.
            if recording.language.is_none() {
                voice.recordings.insert(0, recording);
            } else {
                voice.recordings.push(recording);
            }
        }
        let default = match std::fs::read_to_string(dir.join("default")) {
            Ok(name) => {
                let name = name.trim().to_lowercase();
                if !voices.contains_key(&name) {
                    return Err(InvalidInput(format!(
                        "The default voice '{name}' (file 'default') has no recording in {}",
                        dir.display()
                    )));
                }
                Some(name)
            }
            Err(_) => None,
        };
        Ok(Self { voices, default })
    }

    /// The voice of the folder a name selects, with its name there, or
    /// `None` when the name is not for the folder. `presets` are the voices
    /// the model has of its own (lower case); those keep their names, so a
    /// folder with a recording of `vivian` changes nothing on a model that
    /// has `vivian` built in.
    ///
    /// In order: a preset of that name (`None`), the folder's voice of that
    /// name, and for an OpenAI name (`alloy`, `onyx`, ...) the model's preset
    /// for it (`None`), the first of [`voice_choices`] the folder has, and
    /// the default voice.
    pub fn resolve(&self, name: &str, presets: &[String]) -> Option<(&str, &Voice)> {
        let name = name.to_lowercase();
        if presets.contains(&name) {
            return None;
        }
        let choices = voice_choices(&name);
        let key = if self.voices.contains_key(&name) {
            Some(name)
        } else if choices.iter().any(|c| presets.iter().any(|p| p == c)) {
            None
        } else if let Some(choice) = choices.iter().find(|c| self.voices.contains_key(**c)) {
            Some((*choice).to_owned())
        } else if !choices.is_empty() {
            self.default.clone()
        } else {
            None
        }?;
        self.voices
            .get_key_value(&key)
            .map(|(k, v)| (k.as_str(), v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(files: &[(&str, &str)]) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qwen3_tts_voices_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, content) in files {
            let path = dir.join(name);
            if name.ends_with(".wav") {
                let samples = vec![0.1f32; content.len() * 100];
                crate::audio::write_wav_file(&path.to_string_lossy(), &samples, 24000).unwrap();
            } else {
                std::fs::write(path, content).unwrap();
            }
        }
        dir
    }

    fn any(_: &str) -> Result<()> {
        Ok(())
    }

    #[test]
    fn a_stem_ends_in_a_language_only_when_it_names_one() {
        assert_eq!(split_stem("vivian"), ("vivian", None));
        assert_eq!(split_stem("vivian.zh"), ("vivian", Some("zh")));
        assert_eq!(split_stem("vivian.zh-TW"), ("vivian", Some("zh-TW")));
        assert_eq!(split_stem("vivian.yue"), ("vivian", Some("yue")));
        assert_eq!(split_stem("vivian.english"), ("vivian", Some("english")));
        assert_eq!(split_stem("mr.smith"), ("mr.smith", None));
        assert_eq!(split_stem(".zh"), (".zh", None));
    }

    #[test]
    fn a_voice_gathers_its_recordings_and_picks_one_by_language() {
        let dir = folder(&[
            ("Vivian.en.wav", "a"),
            ("Vivian.en.txt", "Hello there."),
            ("vivian.zh.wav", "bb"),
            ("vivian.zh.txt", "歡迎光臨。"),
            ("yating.wav", "ccc"),
            ("yating.txt", "颱風來了。"),
            ("yating.lang", "zh-TW\n"),
            ("default", "Vivian\n"),
            ("README.md", "notes"),
        ]);
        let folder = VoiceFolder::load(&dir, any).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            folder.voices.keys().collect::<Vec<_>>(),
            ["vivian", "yating"]
        );
        let vivian = &folder.voices["vivian"];
        assert_eq!(vivian.languages(), ["english", "chinese"]);
        assert_eq!(vivian.language, None);
        // The transcript is rewritten for the model by the recording's language.
        assert_eq!(vivian.recordings[1].text, "欢迎光临。");
        assert_eq!(vivian.recording_for("zh-TW"), 1);
        assert_eq!(vivian.recording_for("Chinese"), 1);
        assert_eq!(vivian.recording_for("en"), 0);
        // No recording in Japanese and none without a language: the first.
        assert_eq!(vivian.recording_for("japanese"), 0);
        // Cantonese falls back on the Chinese recording.
        assert_eq!(vivian.recording_for("yue"), 1);
        let yating = &folder.voices["yating"];
        assert_eq!(yating.language.as_deref(), Some("zh-TW"));
        assert_eq!(yating.recordings[0].text, "台风来了。");
        assert_eq!(yating.recording_for("english"), 0);
        assert_eq!(folder.default.as_deref(), Some("vivian"));

        // By name, by OpenAI name of a voice the folder has, by default.
        let base: [String; 0] = [];
        assert_eq!(folder.resolve("YATING", &base).unwrap().0, "yating");
        assert_eq!(folder.resolve("fable", &base).unwrap().0, "vivian");
        // `alloy` is `serena` first, and `vivian` when there is no `serena`.
        assert_eq!(folder.resolve("alloy", &base).unwrap().0, "vivian");
        // `onyx` has none of its voices here: the default.
        assert_eq!(folder.resolve("onyx", &base).unwrap().0, "vivian");
        assert!(folder.resolve("yatin", &base).is_none());
        // A model with presets keeps them, by name and by OpenAI name.
        let presets = ["vivian".to_owned(), "eric".to_owned()];
        assert!(folder.resolve("Vivian", &presets).is_none());
        assert!(folder.resolve("fable", &presets).is_none());
        assert!(folder.resolve("onyx", &presets).is_none());
        assert_eq!(folder.resolve("yating", &presets).unwrap().0, "yating");
    }

    #[test]
    fn the_recording_without_a_language_serves_the_other_languages() {
        let dir = folder(&[
            ("anna.zh.wav", "a"),
            ("anna.zh.txt", "你好。"),
            ("anna.wav", "bb"),
            ("anna.txt", "Hello."),
        ]);
        let folder = VoiceFolder::load(&dir, any).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let anna = &folder.voices["anna"];
        assert_eq!(anna.recordings[0].language, None);
        assert_eq!(anna.recording_for("chinese"), 1);
        assert_eq!(anna.recording_for("english"), 0);
        assert!(folder.resolve("alloy", &[]).is_none());
    }

    #[test]
    fn broken_folders_are_reported_at_load() {
        let no_text = folder(&[("a.wav", "a")]);
        let empty_text = folder(&[("a.wav", "a"), ("a.txt", " \n")]);
        let bad_default = folder(&[("a.wav", "a"), ("a.txt", "Hi."), ("default", "b")]);
        let bad_language = folder(&[("a.wav", "a"), ("a.txt", "Hi."), ("a.lang", "xx")]);
        let reject = |tag: &str| Err(InvalidInput(format!("Unknown language '{tag}'")));
        let message = |dir: &Path, reject_all: bool| {
            let result = if reject_all {
                VoiceFolder::load(dir, reject)
            } else {
                VoiceFolder::load(dir, any)
            };
            std::fs::remove_dir_all(dir).unwrap();
            result.unwrap_err().to_string()
        };
        assert!(message(&no_text, false).contains("a.txt"));
        assert!(message(&empty_text, false).contains("empty"));
        assert!(message(&bad_default, false).contains("default voice 'b'"));
        assert!(message(&bad_language, true).contains("Unknown language 'xx'"));
    }
}
