// Copyright 2026 Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Unicode-safe text segmentation for the CLI and the speech API.

/// Maximum characters in the first streaming chunk.
pub const FIRST_CHUNK_MAX: usize = 60;

/// Maximum characters in a regular chunk.
pub const REST_CHUNK_MAX: usize = 400;

const SENTENCE_END: &str = ".!?。！？…";
const CLAUSE_END: &str = ",;:—，、；：";
pub(crate) const CLOSERS: &str = "」』”’）》】〉〕〗)]}\"'";

/// Keep short passages together so the model can use the surrounding context.
pub fn chunk_text(text: &str, max_len: usize) -> Vec<String> {
    split(text, max_len, max_len, false, false)
        .into_iter()
        .map(ensure_punctuation)
        .collect()
}

/// Prefer a short first clause to reduce time to first audio.
pub fn chunk_text_streaming(text: &str, first_max: usize, rest_max: usize) -> Vec<String> {
    split(text, first_max, rest_max, true, false)
        .into_iter()
        .map(ensure_punctuation)
        .collect()
}

/// Keep source slices available before adding punctuation for synthesis.
pub(super) fn chunk_utterances(text: &str, streaming: bool, expressive: bool) -> Vec<&str> {
    let first = if streaming {
        FIRST_CHUNK_MAX
    } else {
        REST_CHUNK_MAX
    };
    split(
        text,
        first,
        REST_CHUNK_MAX,
        streaming && !expressive,
        expressive,
    )
}

fn split(
    text: &str,
    first: usize,
    rest: usize,
    early_clause: bool,
    per_sentence: bool,
) -> Vec<&str> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let first = first.max(1);
    if !per_sentence && text.chars().count() <= first {
        return vec![text];
    }

    let mut chunks = Vec::new();
    for sentence in sentences(text) {
        let mut tail = sentence.trim();
        while !tail.is_empty() {
            let limit = if chunks.is_empty() {
                first
            } else {
                rest.max(1)
            };
            // All slices use byte offsets obtained from char_indices, even at a hard limit.
            let end = tail
                .char_indices()
                .nth(limit)
                .map_or(tail.len(), |(i, _)| i);
            let prefix = &tail[..end];
            let cut = if end < tail.len() || (early_clause && chunks.is_empty()) {
                prefix
                    .char_indices()
                    .rev()
                    .find(|&(_, c)| CLAUSE_END.contains(c))
                    .map(|(i, c)| i + c.len_utf8())
                    .or_else(|| {
                        prefix
                            .rfind(char::is_whitespace)
                            .filter(|_| end < tail.len())
                    })
                    .unwrap_or(end)
            } else {
                end
            };
            // Keep terminal punctuation and closing quotes attached at the limit.
            let mut end = cut;
            for c in tail[cut..].chars() {
                if !SENTENCE_END.contains(c) && !CLOSERS.contains(c) && !CLAUSE_END.contains(c) {
                    break;
                }
                end += c.len_utf8();
            }
            chunks.push(tail[..end].trim());
            tail = tail[end..].trim_start();
        }
    }
    chunks
}

// Keep punctuation runs and closing quotes together. A period inside a number,
// hostname or version is not a sentence boundary.
fn sentences(text: &str) -> Vec<&str> {
    let mut result = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((_, c)) = chars.next() {
        if c == '.'
            && chars
                .peek()
                .is_some_and(|(_, next)| next.is_ascii_alphanumeric())
        {
            continue;
        }
        if !SENTENCE_END.contains(c) && c != '\n' {
            continue;
        }
        while chars
            .peek()
            .is_some_and(|&(_, c)| SENTENCE_END.contains(c) || CLOSERS.contains(c))
        {
            chars.next();
        }
        let end = chars.peek().map_or(text.len(), |&(j, _)| j);
        result.push(&text[start..end]);
        start = end;
    }
    result.push(&text[start..]);
    result
}

/// Preserve existing punctuation, including full-width punctuation and quoted endings.
pub(super) fn ensure_punctuation(text: &str) -> String {
    match text.chars().last() {
        Some(c) if c.is_ascii_alphanumeric() => format!("{text},"),
        _ => text.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_short_text_single_chunk() {
        let chunks = chunk_text_streaming("Hello world!", 60, 400);
        assert_eq!(chunks, vec!["Hello world!"]);
    }

    #[test]
    fn test_aggressive_first_chunk() {
        let text = "Hello there, this is a much longer piece of text that should be split into multiple chunks for streaming.";
        let chunks = chunk_text_streaming(text, 60, 400);
        assert!(chunks.len() >= 2);
        // First chunk should split at a clause boundary
        assert!(chunks[0].len() <= 60);
    }

    #[test]
    fn test_three_chunks_comma_then_sentences() {
        let text =
            "Hello there, this is a streaming test. The quick brown fox jumps over the lazy dog.";
        let chunks = chunk_text_streaming(text, 60, 400);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0], "Hello there,");
        assert_eq!(chunks[1], "this is a streaming test.");
        assert_eq!(chunks[2], "The quick brown fox jumps over the lazy dog.");
    }

    #[test]
    fn test_sentence_splitting() {
        let text = "First sentence. Second sentence. Third sentence here that is also present. And a fourth one too.";
        let chunks = chunk_text_streaming(text, 20, 400);
        // First chunk at word boundary within 20 chars, then each sentence is its own chunk
        assert!(chunks.len() >= 3);
    }

    #[test]
    fn test_ensure_punctuation() {
        assert_eq!(ensure_punctuation("hello"), "hello,");
        assert_eq!(ensure_punctuation("hello."), "hello.");
        assert_eq!(ensure_punctuation("hello!"), "hello!");
        assert_eq!(ensure_punctuation("hello,"), "hello,");
    }

    #[test]
    fn test_empty_text() {
        let chunks = chunk_text_streaming("", 60, 400);
        assert!(chunks.is_empty());
    }

    #[test]
    fn chinese_punctuation_and_closing_quotes_survive() {
        for text in [
            "你猜，結果怎麼樣？",
            "真的！",
            "今天。",
            "等等……",
            "他說：「好。」",
            "第一，",
            "注意：",
            "再見；",
        ] {
            assert_eq!(chunk_text(text, 400), [text]);
            assert_eq!(chunk_text_streaming(text, 60, 400), [text]);
        }
        assert_eq!(
            chunk_utterances("他問：「真的嗎？！」是的。\n等一下……", false, true),
            ["他問：「真的嗎？！」", "是的。", "等一下……"]
        );
        assert_eq!(
            chunk_utterances("花了3.14秒！版本v1.2。", false, true),
            ["花了3.14秒！", "版本v1.2。"]
        );
    }

    #[test]
    fn lengths_are_characters_even_at_hard_splits() {
        let short = "今天我們來做個實驗。".repeat(14);
        assert_eq!(chunk_text(&short, 400), [short]);
        let long = "漢🦀文".repeat(312);
        let chunks = chunk_text(&long, 400);
        assert_eq!(chunks[0].chars().count(), 400);
        assert_eq!(chunks.concat(), long);
        assert_eq!(
            chunk_text_streaming("開始，第二句。結束！", 5, 5),
            ["開始，", "第二句。", "結束！"]
        );
        assert_eq!(chunk_text_streaming("語音", 0, 0), ["語", "音"]);
    }
}
