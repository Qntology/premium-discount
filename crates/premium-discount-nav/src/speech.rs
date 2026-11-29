//! 끊어 들어오는 발화 조각을 하나로 잇는다 (구음장애 · 말더듬 · 스크린리더 사용자의 끊어 말하기, AC-05).
//!
//! raon-zena `zena-core::reference` 의 `SpeechCoalescer` 를 옮겼다(raon-zena 는 이것을 다시 내보낸다). 더한 것: 아직 잇는 중인지
//! ([`SpeechCoalescer::in_flight`]): 잇는 동안에는 먼저 말을 걸지 않는다(조각 사이 침묵에 끼어들지 않게).
//!
//! - 조각이 끝나지 않았으면(말줄임 · 쉼표 · 간투사 · 종결 없는 두 낱말 이하) 기다리고, 끝났으면 모은 것을 낸다.
//! - 앞 조각에서 [`SPEECH_COALESCE_WINDOW_MS`] 가 지나면 모은 것을 버리고 새로 시작한다 ([`SpeechCoalescer::flush_if_due`] 는 낸다).
//! - 명시적 정정 · 취소("아니", "취소", "말고", "cancel", "stop" …)는 모은 것을 버리고 그 발화를 바로 낸다. 다만 "-지" 로 끝난
//!   낱말 뒤의 "말고"("제외하지 말고 보여줘": 금지의 "-지 말다")는 정정이 아니라 이어지는 말이다.

/// 조각을 잇는 창 (ms)
pub const SPEECH_COALESCE_WINDOW_MS: u64 = 2_500;

/// 문장을 끝맺지 않는 낱말 끝: 조사(은 · 는 · 을 · 를 · 에 · 에서 · 에게 · 한테 · 으로 · 로 · 랑 · 이랑 · 하고 · 도 · 만 · 부터 · 까지 ·
/// 보다 · 처럼)와 연결 어미(-는데 · -지만 · -거나 · -도록 · -려고 · -면서 · -해서 · -하면 · -으면 · -다면). 이것으로 끝난 조각은 낱말이
/// 몇 개든 뒤에 말이 더 온다("내 오타 수정만" 뒤에 "병합"). 명사 끝과 겹치는 '과 · 의 · 고 · 서 · 면'(결과 · 회의 · 경고 · 문서 ·
/// 화면)은 넣지 않는다: 잘못 기다리면 창만큼 늦을 뿐이지만, 잘못 끊으면 명령이 둘로 갈라진다
const OPEN_ENDINGS_KO: [&str; 29] = [
    "은", "는", "을", "를", "에", "에서", "에게", "한테", "으로", "로", "랑", "이랑", "하고", "도", "만", "부터", "까지", "보다", "처럼", "는데", "지만", "거나", "도록", "려고",
    "면서", "해서", "하면", "으면", "다면",
];
/// 문장을 끝맺지 않는 영어 낱말 ("keep their price and")
const OPEN_WORDS_EN: [&str; 12] = ["and", "or", "but", "to", "with", "of", "for", "the", "a", "an", "from", "into"];

/// 끊어 들어오는 발화 조각을 문장이 끝날 때까지 잇는다
#[derive(Debug, Clone, Default)]
pub struct SpeechCoalescer {
    fragments: Vec<String>,
    last_at_ms: Option<u64>,
    pub window_ms: u64,
}

/// 기획서의 이름
pub type SpeechChunkMerger = SpeechCoalescer;

/// 조각 하나를 넣은 결과
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoalesceOutcome {
    /// 아직 문장이 끝나지 않아 다음 조각을 기다린다
    Buffering,
    /// 이은 발화
    Ready(String),
    /// 정정 · 취소가 들어와 모은 것을 버리고 이 발화를 낸다
    CancelledAndReplaced(String),
}

/// 폭 없는 글자 (공백으로 치지 않아 `trim` 이 남긴다)
fn zero_width(c: char) -> bool {
    matches!(c, '\u{200B}'..='\u{200D}' | '\u{2060}' | '\u{FEFF}')
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl SpeechCoalescer {
    pub fn new() -> Self {
        Self {
            fragments: Vec::new(),
            last_at_ms: None,
            window_ms: SPEECH_COALESCE_WINDOW_MS,
        }
    }

    /// 정정 · 취소 발화인가. "말고" 로 시작하는 낱말은 앞 낱말이 "-지" 로 끝나면(금지의 "-지 말고") 정정이 아니다. 낱말마다 끊어
    /// 말하면 "말고" 가 홀로 들어오므로, 조각의 첫 낱말이면 `prev`(앞에 모아 둔 조각)의 끝을 본다
    fn is_cancel_or_correction(s: &str, prev: Option<&str>) -> bool {
        let t = s.trim().to_ascii_lowercase();
        let prohibitive = |before: &str| before.trim_end().ends_with('지');
        let words: Vec<&str> = t.split_whitespace().collect();
        let malgo = words
            .iter()
            .enumerate()
            .any(|(i, w)| w.starts_with("말고") && !if i == 0 { prev.is_some_and(prohibitive) } else { prohibitive(words[i - 1]) });
        ["아니", "취소", "그만", "cancel", "no wait", "stop"].iter().any(|k| t.starts_with(k)) || t.contains("취소") || malgo
    }

    fn is_incomplete_fragment(s: &str) -> bool {
        let t = s.trim();
        if t.is_empty() {
            return true;
        }
        if t.ends_with("...") || t.ends_with('…') || t.ends_with(',') {
            return true;
        }
        let stripped = t.trim_end_matches(|c: char| matches!(c, '.' | '…' | ',' | ' '));
        let filler = matches!(stripped, "어" | "음" | "그" | "저" | "이" | "그거" | "이거" | "uh" | "um" | "the");
        if filler {
            return true;
        }
        // 종결어미 · 물음표가 없고, 조사 · 연결 어미로 끝났거나 짧은(두 낱말 이하) 조각
        let ends_complete = stripped.ends_with('?')
            || stripped.ends_with('!')
            || stripped.ends_with('요')
            || stripped.ends_with('줘')
            || stripped.ends_with('해')
            || stripped.ends_with('야')
            || stripped.ends_with('까')
            || stripped.ends_with('다')
            || stripped.ends_with("press")
            || stripped.ends_with("click");
        if ends_complete {
            return false;
        }
        let last = stripped.split_whitespace().last().unwrap_or("");
        let open_ko = last.chars().count() >= 2 && OPEN_ENDINGS_KO.iter().any(|e| last.ends_with(e) && last != *e);
        let open_en = OPEN_WORDS_EN.contains(&last.to_ascii_lowercase().as_str());
        open_ko || open_en || stripped.split_whitespace().count() <= 2
    }

    fn clean_fragment(s: &str) -> String {
        let stripped = s.trim().trim_end_matches(|c: char| matches!(c, '.' | '…' | ',')).trim();
        // 말더듬 간투사 떼기 ("어... 2번" → "2번")
        let mut parts: Vec<&str> = stripped.split_whitespace().collect();
        while parts
            .first()
            .is_some_and(|w| matches!(w.trim_end_matches(|c: char| matches!(c, '.' | '…')), "어" | "음" | "uh" | "um"))
        {
            parts.remove(0);
        }
        parts.join(" ")
    }

    /// 조각 하나를 넣는다. 폭 없는 글자(U+200B ~ U+200D · U+2060 · U+FEFF, 음성 인식이 침묵 자리에 내기도 한다)는 먼저 지운다.
    /// 글자 · 숫자가 없는 조각(문장부호 · 말줄임 · 간투사뿐: "?", "...")은 아직 말하는 중으로 보고 창만 늘린다. 모으지도, 문장을
    /// 끝맺지도 않는다 (빈 발화 0, 끊어 말하는 중의 "?" 로 명령이 일찍 잘리지 않는다)
    pub fn push(&mut self, fragment: &str, now_ms: u64) -> CoalesceOutcome {
        let visible: String = fragment.chars().filter(|c| !zero_width(*c)).collect();
        let raw = visible.trim();
        if raw.is_empty() {
            return CoalesceOutcome::Buffering;
        }
        // 창 안의 앞 조각 (창이 지났으면 모은 것은 곧 버려진다)
        let prev = self.last_at_ms.filter(|p| now_ms.saturating_sub(*p) <= self.window_ms).and(self.fragments.last()).map(String::as_str);
        if Self::is_cancel_or_correction(raw, prev) {
            self.fragments.clear();
            self.last_at_ms = None;
            return CoalesceOutcome::CancelledAndReplaced(collapse_ws(raw));
        }
        if let Some(prev) = self.last_at_ms {
            if now_ms.saturating_sub(prev) > self.window_ms {
                self.fragments.clear();
            }
        }
        let cleaned = Self::clean_fragment(raw);
        self.last_at_ms = Some(now_ms);
        if !cleaned.chars().any(char::is_alphanumeric) {
            // 문장부호 · 말줄임 · 간투사뿐: 아직 말하는 중이다. 창만 늘리고, 모으지도 끝맺지도 않는다
            return CoalesceOutcome::Buffering;
        }
        self.fragments.push(cleaned);
        if Self::is_incomplete_fragment(raw) {
            CoalesceOutcome::Buffering
        } else {
            let out = collapse_ws(&self.fragments.join(" "));
            self.fragments.clear();
            self.last_at_ms = None;
            CoalesceOutcome::Ready(out)
        }
    }

    /// 창이 지나면 모은 조각을 낸다
    pub fn flush_if_due(&mut self, now_ms: u64) -> Option<String> {
        let last = self.last_at_ms?;
        if now_ms.saturating_sub(last) >= self.window_ms && !self.fragments.is_empty() {
            let out = collapse_ws(&self.fragments.join(" "));
            self.fragments.clear();
            self.last_at_ms = None;
            Some(out)
        } else {
            None
        }
    }

    /// 아직 잇는 중인가: 모은 조각이 있고 마지막 조각에서 창이 지나지 않았다. 참인 동안 먼저 말을 걸지 않는다
    /// (조각 사이의 침묵을 말이 끝난 것으로 보고 끼어들면 발화가 부딪친다)
    pub fn in_flight(&self, now_ms: u64) -> bool {
        !self.fragments.is_empty() && self.last_at_ms.is_some_and(|last| now_ms.saturating_sub(last) < self.window_ms)
    }
}

/// 같은 말 틀로 묶은 알림 ([`group_repeats`])
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatGroup {
    /// 처음 온 알림의 글
    pub text: String,
    /// 묶인 수
    pub count: usize,
    pub first_ms: i64,
    pub last_ms: i64,
}

/// 숫자 묶음을 `#` 하나로 바꾸고 빈칸을 줄인 말 틀: 재시도 번호 · 시각 · 줄 번호만 다른 같은 오류는 틀이 같다
pub fn repeat_template(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut digits, mut space) = (false, false);
    for c in text.trim().chars() {
        if c.is_ascii_digit() {
            if !digits {
                out.push('#');
            }
            (digits, space) = (true, false);
        } else if c.is_whitespace() {
            if !space {
                out.push(' ');
            }
            (digits, space) = (false, true);
        } else {
            out.push(c);
            (digits, space) = (false, false);
        }
    }
    out
}

/// 실시간 영역(`aria-live` 콘솔 · 로그)에 쏟아진 알림을 말 틀이 같은 것끼리 묶는다 (처음 온 차례). 같은 틀이 그 묶음의 마지막
/// 알림에서 `gap_ms` 안에 다시 오면 더하고, 더 늦으면 새 묶음이다. 하나씩 읽으면 새 알림이 앞 알림의 낭독을 끊으므로, 묶음마다
/// "같은 오류 n번" 으로 한 번 읽는다
pub fn group_repeats(messages: &[(i64, &str)], gap_ms: i64) -> Vec<RepeatGroup> {
    let mut groups: Vec<(String, RepeatGroup)> = Vec::new();
    for &(t, text) in messages {
        let key = repeat_template(text);
        match groups.iter_mut().rev().find(|(k, g)| *k == key && t - g.last_ms <= gap_ms) {
            Some((_, g)) => {
                g.count += 1;
                g.last_ms = g.last_ms.max(t);
            }
            None => groups.push((key, RepeatGroup { text: text.to_string(), count: 1, first_ms: t, last_ms: t })),
        }
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flood_of_the_same_errors_folds_into_one_group_per_template() {
        // 3 s at 50 errors a second, two kinds alternating, the retry counter and the column changing every time
        let msgs: Vec<(i64, String)> = (0..150)
            .map(|i| {
                let t = i as i64 * 20;
                let text = if i % 2 == 0 {
                    format!("GET https://api.example.com/v1/sync?attempt={i} net::ERR_CONNECTION_REFUSED")
                } else {
                    format!("Uncaught (in promise) TypeError: Failed to fetch at retry.js:42:{}", 10 + i % 7)
                };
                (t, text)
            })
            .collect();
        let refs: Vec<(i64, &str)> = msgs.iter().map(|(t, s)| (*t, s.as_str())).collect();
        let groups = group_repeats(&refs, 1_000);
        assert_eq!(groups.iter().map(|g| g.count).collect::<Vec<_>>(), vec![75, 75], "{groups:?}");
        assert_eq!(repeat_template("retry.js:42:13  x"), "retry.js:#:# x");
        // the same error long after the burst starts a new group; a different one is its own group
        let later = [(0, "boom 1"), (500, "boom 2"), (9_000, "boom 3"), (9_100, "other")];
        let g = group_repeats(&later, 1_000);
        assert_eq!(g.iter().map(|g| (g.count, g.first_ms)).collect::<Vec<_>>(), vec![(2, 0), (1, 9_000), (1, 9_100)]);
    }

    #[test]
    fn stuttered_fragments_merge_and_a_correction_replaces_them() {
        let mut coal = SpeechCoalescer::new();
        assert_eq!(coal.push("그...", 1_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("어... 2번", 1_900), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("눌러줘", 2_800), CoalesceOutcome::Ready("그 2번 눌러줘".to_string()));
        assert_eq!(coal.push("어... 3번", 5_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("아니 취소 1번으로", 5_700), CoalesceOutcome::CancelledAndReplaced("아니 취소 1번으로".to_string()));
        assert_eq!(coal.flush_if_due(10_000), None);
    }

    #[test]
    fn a_fragment_ending_in_a_particle_or_a_connective_waits_for_the_rest() {
        // "동료 단가 유지하고... 내 오타 수정만 병합해 줘" in three breaths (silences of 900 ~ 1,450 ms)
        let mut c = SpeechCoalescer::new();
        assert_eq!(c.push("동료 단가 유지하고...", 1_000), CoalesceOutcome::Buffering);
        assert_eq!(c.push("내 오타 수정만", 2_300), CoalesceOutcome::Buffering);
        assert_eq!(c.push("병합해 줘", 3_400), CoalesceOutcome::Ready("동료 단가 유지하고 내 오타 수정만 병합해 줘".into()));
        for open in ["결제 페이지 세 번째 칸을", "그 문서 맨 아래까지", "동료 단가는 그대로 유지하고", "keep their price and"] {
            assert_eq!(SpeechCoalescer::new().push(open, 0), CoalesceOutcome::Buffering, "{open}");
        }
        // nouns that end like a particle do not hold the utterance back
        for done in ["검색 결과 세 번째", "다음 주 오전 회의", "새 보고서 문서", "turn it on", "fix the typo only"] {
            assert!(matches!(SpeechCoalescer::new().push(done, 0), CoalesceOutcome::Ready(_)), "{done}");
        }
    }

    #[test]
    fn a_prohibitive_malgo_continues_the_utterance() {
        // "제외하지 말고 보여줘", said word by word: one utterance, nothing thrown away
        let mut c = SpeechCoalescer::new();
        let words = ["결제", "페이지는", "제외하지", "말고", "보여줘"];
        let outs: Vec<CoalesceOutcome> = words.iter().enumerate().map(|(i, w)| c.push(w, 1_000 + 1_200 * i as u64)).collect();
        assert!(outs[..4].iter().all(|o| *o == CoalesceOutcome::Buffering), "{outs:?}");
        assert_eq!(outs[4], CoalesceOutcome::Ready("결제 페이지는 제외하지 말고 보여줘".into()));
        // in one breath too
        assert_eq!(SpeechCoalescer::new().push("결제 페이지 제외하지 말고 보여줘", 0), CoalesceOutcome::Ready("결제 페이지 제외하지 말고 보여줘".into()));
        // "3번 말고 4번" is still a correction, split or whole
        let mut c = SpeechCoalescer::new();
        assert_eq!(c.push("3번", 0), CoalesceOutcome::Buffering);
        assert_eq!(c.push("말고 4번", 1_200), CoalesceOutcome::CancelledAndReplaced("말고 4번".into()));
        assert_eq!(SpeechCoalescer::new().push("3번 말고 4번 눌러 줘", 0), CoalesceOutcome::CancelledAndReplaced("3번 말고 4번 눌러 줘".into()));
    }

    #[test]
    fn it_is_in_flight_through_the_silence_between_fragments() {
        let mut coal = SpeechChunkMerger::new();
        assert!(!coal.in_flight(0), "nothing buffered");
        assert_eq!(coal.push("그 표의", 1_000), CoalesceOutcome::Buffering);
        // 1.2초 쉼 (낱말 사이 침묵): 아직 잇는 중이라 먼저 말을 걸지 않는다
        assert!(coal.in_flight(2_200));
        assert!(coal.in_flight(1_000 + SPEECH_COALESCE_WINDOW_MS - 1));
        assert!(!coal.in_flight(1_000 + SPEECH_COALESCE_WINDOW_MS), "the window ran out");
        assert_eq!(coal.push("셋째 칸 읽어줘", 2_300), CoalesceOutcome::Ready("그 표의 셋째 칸 읽어줘".to_string()));
        assert!(!coal.in_flight(2_400), "emitted");
        // 창이 지난 뒤의 낼 것
        assert_eq!(coal.push("음,", 10_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.flush_if_due(10_000 + SPEECH_COALESCE_WINDOW_MS), None, "a filler alone leaves nothing to emit");
    }

    #[test]
    fn zero_width_and_punctuation_only_fragments_never_become_an_utterance() {
        let mut coal = SpeechCoalescer::new();
        // a recognizer can put a zero-width space or a BOM where it heard silence
        for (i, blank) in ["", "   ", "\u{200B}", "\u{FEFF}", " \u{200B}\u{2060} "].iter().enumerate() {
            assert_eq!(coal.push(blank, 1_000 + i as u64 * 100), CoalesceOutcome::Buffering, "{blank:?}");
        }
        assert!(!coal.in_flight(1_600));
        assert_eq!(coal.flush_if_due(1_000 + 10 * SPEECH_COALESCE_WINDOW_MS), None);
        // a sentence end with nothing gathered emits nothing
        assert_eq!(coal.push("?", 20_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("!", 20_400), CoalesceOutcome::Buffering);
        assert_eq!(coal.flush_if_due(30_000), None);
        // a stray "?" between split words does not cut the command short
        assert_eq!(coal.push("3번", 31_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("?", 31_300), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("눌러 줘", 32_400), CoalesceOutcome::Ready("3번 눌러 줘".to_string()));
        // an ellipsis keeps the window open while the speaker is still going, and adds nothing
        assert_eq!(coal.push("2번", 40_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("...", 42_000), CoalesceOutcome::Buffering);
        assert!(coal.in_flight(42_000 + SPEECH_COALESCE_WINDOW_MS - 1));
        assert_eq!(coal.push("\u{FEFF}눌러줘", 44_000), CoalesceOutcome::Ready("2번 눌러줘".to_string()));
        // a correction hidden behind a zero-width space still cancels
        assert_eq!(coal.push("3번", 50_000), CoalesceOutcome::Buffering);
        assert_eq!(coal.push("\u{200B}취소 1번", 50_900), CoalesceOutcome::CancelledAndReplaced("취소 1번".to_string()));
    }
}
