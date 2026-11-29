//! IME 조합 관문. 한글 · 일본어 · 중국어 IME 가 글자를 조합하는 동안(브라우저 `compositionstart` ~ `compositionend`, Windows IMM32 · TSF
//! 의 조합 문자열이 있는 동안) 에이전트가 키를 보내거나 번호 영역을 누르면, 편집기는 조합 중인 글자를 잃거나(자모가 갈라진다) 새로
//! 만든 블록 · 칸으로 흘린다(슬래시 메뉴로 표를 넣으면 조합 중이던 '표' 가 새 표의 첫 칸에 들어간다). 그래서 조합이 끝날 때까지
//! 미루고(부르는 쪽은 처음 미룰 때 IME 에 조합 확정을 한 번 요청한다), 끝나면 받은 차례대로 보낸다. 조합 중 Esc 는 버린다(조합을
//! 지우거나 팝업을 닫지 않는다: louis-vision CX-08 과 같은 규약). 화면 가리기(개인정보 잠금 · F12)는 조합과 상관없이 바로 보내고,
//! 미뤄 둔 동작은 버린다. 조합 상태는 부르는 쪽(브라우저 이벤트 · IME API)이 알려 준다. 순수 상태 기계다

/// 에이전트가 화면에 보내려는 동작
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentAction {
    /// 번호 영역 누르기 (UIA Invoke · 클릭)
    Invoke(u8),
    /// Enter 키
    Enter,
    /// 글 넣기 (받아쓰기)
    Text(String),
    /// Esc (팝업 닫기 · 취소)
    Escape,
    /// 화면 가리기 (개인정보 잠금 · F12): 조합 중에도 바로 보낸다
    Blackout,
}

/// [`ImeGate::request`] 의 판정
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImeDecision {
    /// 지금 보낸다
    Send(AgentAction),
    /// 조합이 끝날 때까지 미뤘다. `first` 면 이번이 첫 미룸이다: 부르는 쪽이 IME 에 조합 확정을 요청한다
    /// (Windows `ImmNotifyIME(NI_COMPOSITIONSTR, CPS_COMPLETE)` · macOS `unmarkText`)
    Deferred { first: bool },
    /// 버렸다 (조합 중 Esc)
    Dropped,
}

/// 조합 확정을 요청하고 이만큼 지나도 조합이 끝나지 않으면, 미룬 동작을 보내지 않고 돌려준다 (사용자에게 "입력 중인 글자를 먼저
/// 마쳐 주세요" 라고 알린다)
pub const IME_COMMIT_WAIT_MS: i64 = 1_500;
/// 미뤄 둘 수 있는 동작 수. 넘치면 가장 오래된 것을 버린다 (말을 바꾼 마지막 명령이 남는다)
pub const IME_MAX_PENDING: usize = 4;

/// IME 조합 관문 ([모듈 설명](self))
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImeGate {
    composing: bool,
    /// 처음 미룬 시각 (조합 확정을 요청한 시각)
    asked_ms: Option<i64>,
    pending: Vec<AgentAction>,
}

impl ImeGate {
    pub fn new() -> ImeGate {
        ImeGate::default()
    }

    /// IME 가 글자를 조합하고 있는가
    pub fn composing(&self) -> bool {
        self.composing
    }

    /// 미뤄 둔 동작 수
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// 조합이 시작됐다 (`compositionstart`)
    pub fn composition_start(&mut self) {
        self.composing = true;
    }

    /// 조합이 끝났다 (`compositionend`): 미룬 동작을 받은 차례대로 돌려준다. 이제 보낸다
    pub fn composition_end(&mut self) -> Vec<AgentAction> {
        self.composing = false;
        self.asked_ms = None;
        std::mem::take(&mut self.pending)
    }

    /// 동작 하나를 보내도 되는가
    pub fn request(&mut self, action: AgentAction, now_ms: i64) -> ImeDecision {
        if action == AgentAction::Blackout {
            self.pending.clear();
            self.asked_ms = None;
            return ImeDecision::Send(action);
        }
        if !self.composing {
            return ImeDecision::Send(action);
        }
        if action == AgentAction::Escape {
            return ImeDecision::Dropped;
        }
        if self.pending.len() >= IME_MAX_PENDING {
            self.pending.remove(0);
        }
        self.pending.push(action);
        let first = self.asked_ms.is_none();
        if first {
            self.asked_ms = Some(now_ms);
        }
        ImeDecision::Deferred { first }
    }

    /// 조합 확정을 요청하고 [`IME_COMMIT_WAIT_MS`] 가 지나도 조합이 안 끝났으면, 미룬 동작을 거둬 돌려준다 (보내지 않는다). 조합은
    /// 사용자의 것이므로 그대로 둔다
    pub fn expired(&mut self, now_ms: i64) -> Vec<AgentAction> {
        match self.asked_ms {
            Some(t) if self.composing && now_ms - t >= IME_COMMIT_WAIT_MS => {
                self.asked_ms = None;
                std::mem::take(&mut self.pending)
            }
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actions_wait_for_the_composition_and_go_in_order() {
        let mut g = ImeGate::new();
        assert_eq!(g.request(AgentAction::Invoke(3), 0), ImeDecision::Send(AgentAction::Invoke(3)));
        g.composition_start();
        assert_eq!(g.request(AgentAction::Invoke(3), 100), ImeDecision::Deferred { first: true });
        assert_eq!(g.request(AgentAction::Enter, 150), ImeDecision::Deferred { first: false });
        // Esc while composing would cancel the syllable or close the popup under it
        assert_eq!(g.request(AgentAction::Escape, 200), ImeDecision::Dropped);
        assert_eq!(g.pending(), 2);
        assert_eq!(g.composition_end(), vec![AgentAction::Invoke(3), AgentAction::Enter]);
        assert!(!g.composing());
        assert_eq!(g.request(AgentAction::Escape, 300), ImeDecision::Send(AgentAction::Escape));
    }

    #[test]
    fn blackout_goes_at_once_and_a_stuck_composition_hands_the_actions_back() {
        let mut g = ImeGate::new();
        g.composition_start();
        g.request(AgentAction::Text("표".into()), 0);
        assert_eq!(g.request(AgentAction::Blackout, 10), ImeDecision::Send(AgentAction::Blackout));
        assert!(g.composition_end().is_empty(), "the blackout dropped what was waiting");
        g.composition_start();
        for k in 1..=6u8 {
            g.request(AgentAction::Invoke(k), 0);
        }
        assert!(g.expired(IME_COMMIT_WAIT_MS - 1).is_empty());
        assert_eq!(g.expired(IME_COMMIT_WAIT_MS), (3..=6u8).map(AgentAction::Invoke).collect::<Vec<_>>());
        assert!(g.composing(), "the composition stays the user's");
        assert_eq!(g.request(AgentAction::Invoke(2), 2_000), ImeDecision::Deferred { first: true });
    }
}
