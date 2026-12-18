// SPDX-License-Identifier: Apache-2.0

//! Choose short delivery cues for a sequence of independent synthesis calls.
//! Only the role of a neighboring sentence is shared, never its spoken text.

use super::{has_contrast, Utterance, CLOSERS};

#[derive(Default)]
pub(crate) struct Overrides {
    pub pace: bool,
    pub emphasis: bool,
    pub reference: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Question,
    Turn,
    Exclamation,
    Statement,
}

fn role(text: &str) -> Role {
    let end = text.trim_end_matches(|c| CLOSERS.contains(c));
    if end.ends_with(['？', '?']) {
        Role::Question
    } else if has_contrast(text) {
        Role::Turn
    } else if end.ends_with(['！', '!']) {
        Role::Exclamation
    } else {
        Role::Statement
    }
}

// Prefer explicit quotes. Only copy a short, contiguous phrase from the
// current sentence, without punctuation or control characters.
fn focus(text: &str, zh: bool) -> Option<&str> {
    for (open, close) in [('「', '」'), ('『', '』'), ('“', '”'), ('"', '"')] {
        if let Some((_, rest)) = text.split_once(open) {
            if let Some((phrase, _)) = rest.split_once(close) {
                let phrase = phrase.trim();
                if (1..=16).contains(&phrase.chars().count())
                    && phrase.chars().all(|c| c.is_alphanumeric() || c == ' ')
                {
                    return Some(phrase);
                }
            }
        }
    }
    if zh {
        // A short subject immediately before 卻 is often the point of contrast.
        if let Some((before, _)) = text.split_once(['卻', '却']) {
            let subject = before.rsplit(['，', ',', '；', '：']).next()?.trim();
            if (2..=5).contains(&subject.chars().count())
                && subject.chars().all(char::is_alphanumeric)
            {
                return Some(subject);
            }
        }
        let first = text.split(['，', ',', '：', ':', '。', '！', '!']).next()?;
        if matches!(first, "注意" | "記住" | "记住") {
            return Some(first);
        }
        let statement = text.trim_end_matches(['。', '！', '!', '.']);
        for marker in ["答案是", "關鍵是", "关键是", "只要", "只需"] {
            if let Some(answer) = statement.strip_prefix(marker) {
                if (2..=8).contains(&answer.chars().count())
                    && answer.chars().all(char::is_alphanumeric)
                {
                    return Some(answer);
                }
            }
        }
    }
    None
}

// Keep the timing suggestion separate so explicit pace and reference
// directions can take precedence without losing the sentence's role.
fn cues(
    current: Role,
    prev: Option<Role>,
    next: Option<Role>,
    statements: usize,
    zh: bool,
) -> (&'static str, &'static str) {
    use Role::*;
    let cue = |zh_text, en_text| if zh { zh_text } else { en_text };

    match current {
        Question if prev == Some(Question) => (
            cue(
                "承接追問，突出疑問詞。",
                "Follow up with a more pointed question.",
            ),
            cue(
                "起句稍快，句末留白。",
                "Pick up the pace, then leave a beat.",
            ),
        ),
        Question => (
            cue(
                "像在等對方回答，問得自然。",
                "Ask as if waiting for a real answer.",
            ),
            cue("句尾輕揚，停一拍。", "Lift the ending slightly and pause."),
        ),
        Turn => (
            cue(
                "轉折後語氣一變，突出後半句。",
                "Change inflection at the turn and stress what follows.",
            ),
            cue(
                "轉折處稍停，放慢帶出重點。",
                "Pause at the turn and slow down on the key point.",
            ),
        ),
        Exclamation if prev == Some(Question) => (
            cue(
                "順勢揭曉答案，重音落在答案上。",
                "Reveal the answer with a clear accent.",
            ),
            cue(
                "起句乾脆，收尾俐落。",
                "Answer promptly and finish crisply.",
            ),
        ),
        Exclamation => (
            cue(
                "突出關鍵詞，情緒在重音處達到高點。",
                "Let the energy peak on the key word.",
            ),
            cue("短促有力，隨即放鬆。", "Give it a quick burst, then relax."),
        ),
        Statement if prev == Some(Question) => (
            cue(
                "接著回答，語氣由探詢轉為肯定。",
                "Respond to the question with quiet assurance.",
            ),
            cue("從容說出答案。", "Give the answer room to land."),
        ),
        Statement if next.is_none() => (
            cue(
                "語氣放鬆，完整收住最後一句。",
                "Relax into a settled conclusion.",
            ),
            cue(
                "最後幾個字稍慢，尾音自然落下。",
                "Ease the pace and let the final words fall.",
            ),
        ),
        Statement if next == Some(Turn) => (
            cue(
                "自然鋪陳，句末留點懸念。",
                "Set up the change without giving it away.",
            ),
            cue(
                "節奏漸快，末尾稍停。",
                "Build momentum and pause at the end.",
            ),
        ),
        Statement if prev.is_none() => (
            cue(
                "像跟聽眾打開話題，語氣親切。",
                "Open warmly as if starting a conversation.",
            ),
            cue(
                "從容起句，語調有起伏。",
                "Start unhurriedly with a gentle pitch variation.",
            ),
        ),
        Statement if matches!(prev, Some(Turn | Exclamation)) => (
            cue(
                "接住前句的情緒，再自然放鬆。",
                "Carry the previous emphasis into a softer follow-up.",
            ),
            cue("舒緩節奏。", "Ease back slightly."),
        ),
        Statement if statements.is_multiple_of(2) => (
            cue(
                "銜接前句，語氣保持連貫。",
                "Keep the thought moving forward.",
            ),
            cue(
                "語速稍快，縮短停頓。",
                "Move a little faster with short pauses.",
            ),
        ),
        Statement => (
            cue("帶出新細節，重音清楚。", "Bring the new detail into focus."),
            cue(
                "重點稍慢，接著恢復原速。",
                "Slow briefly on the detail, then resume.",
            ),
        ),
    }
}

pub(crate) fn direct(chunks: &mut [Utterance], language: &str, overrides: Overrides) {
    let zh = language.eq_ignore_ascii_case("chinese");
    let roles: Vec<_> = chunks.iter().map(|u| role(&u.text)).collect();
    let mut statements = 0;
    for (i, chunk) in chunks.iter_mut().enumerate() {
        let prev = i.checked_sub(1).map(|p| roles[p]);
        let next = roles.get(i + 1).copied();
        let current = roles[i];
        statements = if current == Role::Statement {
            statements + 1
        } else {
            0
        };
        let (delivery, rhythm) = cues(current, prev, next, statements, zh);
        let style = &mut chunk.instruction;
        if style.is_empty() {
            style.push_str(if zh {
                "像跟朋友分享故事，語調生動自然。"
            } else {
                "Speak naturally, as if sharing a story with a friend."
            });
        }
        style.push(' ');
        style.push_str(delivery);
        if !overrides.reference && !overrides.pace {
            if !zh {
                style.push(' ');
            }
            style.push_str(rhythm);
        }
        if !overrides.emphasis {
            if let Some(word) = focus(&chunk.text, zh) {
                if zh {
                    style.push_str(&format!(" 重讀「{word}」。"));
                } else {
                    style.push_str(&format!(" Stress “{word}”."));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{prosody::Prosody, types::SpeechRequest};

    const V2: Prosody = Prosody {
        expressive: false,
        expressive_v2: true,
        max_pause_ms: None,
    };

    #[test]
    fn responds_to_both_neighbors_without_reading_their_words() {
        for streaming in [false, true] {
            let input = "天黑了。車來了。可是，車上沒人。他問：「真的嗎？」在哪裡？只要三分鐘！";
            let chunks = V2.plan(input, "Chinese", "", streaming);
            assert_eq!(
                chunks.iter().map(|u| u.text.as_str()).collect::<String>(),
                input
            );
            assert_eq!(chunks.len(), 6);
            for (chunk, cue) in
                chunks
                    .iter()
                    .zip(["打開話題", "懸念", "轉折", "句尾輕揚", "追問", "揭曉"])
            {
                assert!(chunk.instruction.contains(cue), "{}", chunk.instruction);
            }
            assert!(chunks[5].instruction.contains("重讀「三分鐘」"));
            assert!(chunks[..5]
                .iter()
                .all(|u| !u.instruction.contains("三分鐘")));
            let uninterrupted = V2.plan("天黑了。車來了。天亮了。", "chinese", "", streaming);
            assert_ne!(uninterrupted[1].instruction, chunks[1].instruction);
            assert!(uninterrupted[2].instruction.contains("收住"));
        }
    }

    #[test]
    fn varies_statement_runs_and_handles_consecutive_questions() {
        let chunks = V2.plan(
            "First. Next. More. Last. Ready? Really? Yes.",
            "english",
            "Quiet.",
            false,
        );
        assert!(chunks.iter().all(|u| u.instruction.starts_with("Quiet.")));
        assert_ne!(chunks[1].instruction, chunks[2].instruction);
        assert_eq!(chunks[1].instruction, chunks[3].instruction);
        assert!(chunks[5].instruction.contains("Follow up"));
        assert!(chunks[6].instruction.contains("Respond"));
        assert!(V2.plan("", "english", "", true).is_empty());
    }

    #[test]
    fn bounds_automatic_focus_to_a_short_phrase_in_the_current_chunk() {
        assert_eq!(focus("他說「紅傘」很特別。", true), Some("紅傘"));
        assert_eq!(focus("He wrote “the key” on it.", false), Some("the key"));
        assert_eq!(focus("車走了，紅傘卻留了下來。", true), Some("紅傘"));
        assert_eq!(focus("注意，先等一下。", true), Some("注意"));
        assert_eq!(focus("答案是四十二。", true), Some("四十二"));
        assert_eq!(focus("答案是12,000。", true), None);
        for text in [
            "「」",
            "「a\nb」",
            "“12345678901234567”",
            "“broken",
            "再見。",
        ] {
            assert_eq!(focus(text, true), None);
        }
    }

    #[test]
    fn v2_supersedes_v1_without_changing_v1_prompts_or_pause_defaults() {
        let request: SpeechRequest =
            serde_json::from_str(r#"{"input":"真的嗎？","expressive_v2":true,"expressive":true}"#)
                .unwrap();
        let cue = |p: Prosody| {
            p.plan(&request.input, "chinese", "", false)
                .pop()
                .unwrap()
                .instruction
        };
        assert_eq!(cue(request.prosody), cue(V2));
        let v1 = Prosody {
            expressive: true,
            ..Default::default()
        };
        assert_eq!(
            cue(v1),
            "像跟朋友分享故事，語調生動自然，語速有快有慢。 帶著好奇提問，句尾微微上揚。"
        );
        assert_ne!(cue(v1), cue(V2));
        assert_eq!(V2.pause_limit_ms(), 350);
        let mut silence = vec![0.; 1000];
        Prosody {
            max_pause_ms: Some(0),
            ..V2
        }
        .limit_pauses(&mut silence, 1000);
        assert_eq!(silence.len(), 1000);
        V2.limit_pauses(&mut silence, 1000);
        assert_eq!(silence.len(), 175);
    }
}
