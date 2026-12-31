// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Chinese text as the models read it best.
//!
//! The models take text, not phonemes, and they learned Chinese mostly from
//! Simplified text with Mainland readings. [`for_model`] rewrites Chinese
//! text before it is tokenized, in two steps. The result is for the model
//! only: do not show it to anyone.
//!
//! **Simplified characters** ([`simplified`]). The models misread a number
//! of Traditional characters that have a Simplified form: 颱風 came out as
//! a different word in every clip and could start a clip that never ends,
//! and 攜, 蝸, 偽, 綜, 驟, 噸 and 檳 were garbled. The same words in
//! Simplified characters are read correctly. The voice and its accent do not
//! depend on the script. The table is `resource/traditional_to_simplified.txt`.
//!
//! **Taiwan readings** ([`taiwan_readings`]), for the language `zh-TW`. A
//! reference recording of a Taiwanese speaker gives a voice a Taiwanese
//! accent, but 垃圾 is still read lājī and 星期 xīngqī, where a speaker from
//! Taiwan says lèsè and xīngqí. A reading can only be changed by writing the
//! word with other characters: 勒色 is read lèsè and 星旗 xīngqí. The table
//! is `resource/taiwan_readings.txt`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

static TAIWAN_READINGS: &str = include_str!("../resource/taiwan_readings.txt");
static SIMPLIFIED: &str = include_str!("../resource/traditional_to_simplified.txt");

/// What to write instead of a word, by the word's first character. The
/// longest words come first.
struct Rules {
    by_first: HashMap<char, Vec<(Vec<char>, String)>>,
}

impl Rules {
    /// Parse the table. Each line is `<word>[/<spelling>...] <replacement>`
    /// with an optional `#` comment. `=` as the replacement keeps the word.
    fn parse(table: &str) -> Result<Self, String> {
        let mut by_first: HashMap<char, Vec<(Vec<char>, String)>> = HashMap::new();
        for (number, line) in table.lines().enumerate() {
            let body = line.split('#').next().unwrap_or_default();
            let mut fields = body.split_whitespace();
            let (Some(words), replacement) = (fields.next(), fields.next()) else {
                continue;
            };
            let error = |what: &str| format!("line {}: {what}: {line}", number + 1);
            let replacement = replacement.ok_or_else(|| error("no replacement"))?;
            if fields.next().is_some() {
                return Err(error("more than two fields"));
            }
            for word in words.split('/') {
                let chars: Vec<char> = word.chars().collect();
                let to = if replacement == "=" {
                    word
                } else {
                    replacement
                };
                if chars.is_empty() || to.chars().count() != chars.len() {
                    return Err(error("a word and its replacement differ in length"));
                }
                let entries = by_first.entry(chars[0]).or_default();
                if entries.iter().any(|(known, _)| *known == chars) {
                    return Err(error("the word is listed twice"));
                }
                entries.push((chars, to.to_owned()));
            }
        }
        for entries in by_first.values_mut() {
            entries.sort_by_key(|(word, _)| std::cmp::Reverse(word.len()));
        }
        Ok(Self { by_first })
    }

    fn apply<'a>(&self, text: &'a str) -> Cow<'a, str> {
        if !text.chars().any(|c| self.by_first.contains_key(&c)) {
            return Cow::Borrowed(text);
        }
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        while at < chars.len() {
            let rule = self.by_first.get(&chars[at]).and_then(|entries| {
                entries
                    .iter()
                    .find(|(word, _)| chars[at..].starts_with(word))
            });
            match rule {
                Some((word, replacement)) => {
                    out.push_str(replacement);
                    at += word.len();
                }
                None => {
                    out.push(chars[at]);
                    at += 1;
                }
            }
        }
        Cow::Owned(out)
    }
}

// The tables are part of the crate; a test parses them.
fn taiwan_rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| Rules::parse(TAIWAN_READINGS).expect("resource/taiwan_readings.txt"))
}

fn simplified_rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| Rules::parse(SIMPLIFIED).expect("resource/traditional_to_simplified.txt"))
}

/// Whether a language, given by name or code, is Chinese that the models
/// read as Mandarin: `chinese`, `zh`, `zh-TW`, and the two dialects the
/// models name. `auto` is not: the text could be Japanese, whose characters
/// must stay as they are. Cantonese (`yue`, `zh-HK`) is not either.
pub fn is_chinese(language: &str) -> bool {
    let name = crate::inference::language_name(language);
    ["chinese", "beijing_dialect", "sichuan_dialect"]
        .iter()
        .any(|known| known.eq_ignore_ascii_case(name))
}

/// Whether a language tag names Chinese as spoken in Taiwan: `zh-TW`,
/// `zh_tw`, `zh-Hant-TW`. `zh`, `zh-Hant` and `chinese` do not.
pub fn is_taiwan(language: &str) -> bool {
    let mut parts = language.split(['-', '_']);
    parts.next().is_some_and(|p| p.eq_ignore_ascii_case("zh"))
        && parts.any(|p| p.eq_ignore_ascii_case("tw"))
}

/// Rewrite Chinese text so that the models read it with Taiwan's readings.
/// Text without a listed word is returned as it is.
pub fn taiwan_readings(text: &str) -> Cow<'_, str> {
    taiwan_rules().apply(text)
}

/// Traditional characters as Simplified ones, word by word where the
/// Simplified form depends on the word. Other text is returned as it is.
pub fn simplified(text: &str) -> Cow<'_, str> {
    simplified_rules().apply(text)
}

/// The text to give the model for `language`. Chinese is written in
/// Simplified characters, after [`taiwan_readings`] when the language is
/// `zh-TW`. Text in any other language is returned as it is.
pub fn for_model<'a>(text: &'a str, language: &str) -> Cow<'a, str> {
    if !is_chinese(language) {
        return Cow::Borrowed(text);
    }
    let text = if is_taiwan(language) {
        taiwan_readings(text)
    } else {
        Cow::Borrowed(text)
    };
    match simplified(&text) {
        Cow::Borrowed(_) => text,
        Cow::Owned(simplified) => Cow::Owned(simplified),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_tags_with_the_region_name_taiwan() {
        for tag in ["zh-TW", "zh_TW", "zh-tw", "ZH-Hant-TW"] {
            assert!(is_taiwan(tag), "{tag}");
        }
        for tag in ["zh", "zh-CN", "zh-Hant", "chinese", "tw", "en-TW", ""] {
            assert!(!is_taiwan(tag), "{tag}");
        }
    }

    #[test]
    fn chinese_is_recognized_by_name_and_by_code() {
        for language in [
            "chinese",
            "Chinese",
            "zh",
            "zh-TW",
            "zh_CN",
            "sichuan_dialect",
        ] {
            assert!(is_chinese(language), "{language}");
        }
        // Cantonese text stays as written: the models read it best that way.
        for language in [
            "english", "en", "ja", "japanese", "auto", "", "yue", "zh-HK",
        ] {
            assert!(!is_chinese(language), "{language}");
        }
    }

    #[test]
    fn taiwan_readings_rewrite_words_and_characters() {
        let text = "垃圾車星期五來，人質的品質。Hello";
        assert_eq!(taiwan_readings(text), "勒色車星旗五來，人質的品值。Hello");
        // Nothing to do: the same string comes back without a copy.
        assert!(matches!(
            taiwan_readings("今天天氣很好。"),
            Cow::Borrowed(_)
        ));
        // Simplified spellings share the rules.
        assert_eq!(taiwan_readings("质量和成绩"), "值量和成積");
    }

    #[test]
    fn traditional_characters_become_simplified_by_word_where_it_matters() {
        assert_eq!(
            simplified("颱風預計在星期五晚上登陸"),
            "台风预计在星期五晚上登陆"
        );
        // 乾 is 干 (dry) except in words that keep it; 瞭 is 了 in 瞭解 only.
        assert_eq!(simplified("乾淨的乾坤"), "干净的乾坤");
        assert_eq!(simplified("不瞭解就瞭望"), "不了解就瞭望");
        assert!(matches!(
            simplified("今天天气很好。Hello"),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn text_for_the_model_depends_on_the_language() {
        let text = "垃圾車星期五來，請攜帶證件。";
        assert_eq!(for_model(text, "zh-TW"), "勒色车星旗五来，请西带证件。");
        assert_eq!(for_model(text, "chinese"), "垃圾车星期五来，请携带证件。");
        assert_eq!(for_model(text, "zh"), for_model(text, "chinese"));
        // Japanese is written with some of the same characters.
        for language in ["japanese", "ja", "english", "auto"] {
            assert!(matches!(
                for_model("東京の學校", language),
                Cow::Borrowed(_)
            ));
        }
        assert!(matches!(
            for_model("今天天气很好。", "zh-TW"),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn the_longest_word_wins_and_a_rewrite_is_not_rewritten_again() {
        let rules = Rules::parse("甲乙 丙丁\n甲 戊\n丙 己\n乙丙丁 =\n").unwrap();
        assert_eq!(rules.apply("甲乙甲丙"), "丙丁戊己");
        // 乙丙丁 keeps its 丙.
        assert_eq!(rules.apply("乙丙丁丙"), "乙丙丁己");
    }

    #[test]
    fn a_malformed_table_is_reported_with_its_line() {
        for (table, problem) in [
            ("甲乙 丙\n", "differ in length"),
            ("甲\n", "no replacement"),
            ("甲 乙 丙\n", "more than two fields"),
            ("甲 乙\n甲 丙\n", "listed twice"),
        ] {
            let error = Rules::parse(table).err().expect(table);
            assert!(error.contains(problem), "{error}");
            assert!(error.starts_with("line "), "{error}");
        }
    }

    // A replacement must not be a character the table rewrites: its own
    // reading would then be one the table considers wrong for Taiwan, and
    // applying the table twice would change the text again.
    #[test]
    fn the_taiwan_table_parses_and_its_replacements_are_stable() {
        let rules = Rules::parse(TAIWAN_READINGS).unwrap();
        let mut count = 0;
        for entries in rules.by_first.values() {
            for (word, replacement) in entries {
                count += 1;
                let word: String = word.iter().collect();
                if word != *replacement {
                    assert_eq!(
                        rules.apply(replacement),
                        replacement.as_str(),
                        "{word} is rewritten to {replacement}, which the table rewrites again"
                    );
                }
            }
        }
        assert!(count > 80, "{count} entries");
        let text = "研究垃圾的品質，星期五休息。";
        let once = taiwan_readings(text).into_owned();
        assert_eq!(taiwan_readings(&once), once);
        // Neither does writing the result in Simplified characters bring a
        // rewritten character back.
        let simple = simplified(&once).into_owned();
        assert_eq!(taiwan_readings(&simple), simple);
    }

    #[test]
    fn the_simplified_table_parses_and_is_stable() {
        let rules = Rules::parse(SIMPLIFIED).unwrap();
        let count: usize = rules.by_first.values().map(Vec::len).sum();
        assert!(count > 3000, "{count} entries");
        for entries in rules.by_first.values() {
            for (word, replacement) in entries {
                // 苧 is the Simplified form of 薴 and the Traditional form
                // of 苎: the one character that cannot be told apart.
                if replacement == "苧" {
                    continue;
                }
                let again = rules.apply(replacement);
                assert_eq!(again, replacement.as_str(), "{word:?} to {replacement}");
            }
        }
    }
}
