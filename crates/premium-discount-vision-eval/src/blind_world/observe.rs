//! 비시각 격리 방화벽: 픽셀 · 사각형 · 원시 해시는 엔진([`EngineScreen`])만 갖고, 시각장애인 페르소나는
//! [`BlindObservation`] (1~9 번호 배지와 그 낭독 · 뱅크 · 낭독 문장 · 음향 단서)만 받는다.
//! 번호는 premium-discount-nav 의 [`StickyNumberer`] 가 매기고, 배지 낭독은 그 영역의 이름(없으면 역할)이다.

use std::collections::HashMap;

use premium_discount_nav::{FrameContext, Numbered, Region, StickyConfig, StickyNumberer, MERGE_IOU};
use premium_discount_verdict::Tier;

/// 엔진만 읽는 화면
#[derive(Debug, Clone, PartialEq)]
pub struct EngineScreen {
    pub key: String,
    /// 트리 · 비전 후보 영역 (사각형은 엔진 안에서만 쓴다)
    pub regions: Vec<Region>,
    /// 색 · 질감처럼 화면에만 있는 것
    pub pixel_seed: u64,
    /// 원시 DOM · UIA 해시
    pub raw_hash: String,
}

/// 시각장애인 페르소나가 받는 전부
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct BlindObservation {
    /// (번호 1~9, 낭독)
    pub badges: Vec<(u8, String)>,
    /// `#0` 뱅크 넘김 위치
    pub bank: u8,
    /// 화면 낭독 · 코칭 문장
    pub speech: Vec<String>,
    /// 보안 전환 등 음향 단서
    pub cue: Option<String>,
}

/// 화면마다 번호를 이어 매기는 관측기
pub struct Observer {
    numberer: StickyNumberer,
    tiers: HashMap<String, Tier>,
}

impl Default for Observer {
    fn default() -> Self {
        Observer {
            numberer: StickyNumberer::new(StickyConfig::default()),
            tiers: HashMap::new(),
        }
    }
}

impl Observer {
    /// 한 프레임: 엔진 화면 → 번호 매김 → 페르소나 관측 (번호 · 낭독만)
    pub fn observe(&mut self, screen: &EngineScreen, now_ms: i64, speech: Vec<String>, cue: Option<String>) -> (BlindObservation, Vec<Numbered>) {
        let ctx = FrameContext {
            screen_key: Some(screen.key.clone()),
            now_ms,
            scrolled: false,
            locked_numbers: 0,
            priority_anchor: None,
        };
        let (numbered, _) = self.numberer.update(screen.regions.clone(), &self.tiers, MERGE_IOU, &ctx);
        let badges = numbered
            .iter()
            .filter_map(|n| {
                let spoken = if n.region.name.trim().is_empty() { format!("{:?}", n.region.role) } else { n.region.name.clone() };
                n.number.map(|k| (k, spoken))
            })
            .collect();
        (BlindObservation { badges, bank: 0, speech, cue }, numbered)
    }
}

/// 화면에만 있는 것만 바꾼 쌍둥이 (픽셀 · 원시 해시). 트리 · 이름 · 사각형은 그대로
pub fn visual_twin(screen: &EngineScreen) -> EngineScreen {
    EngineScreen {
        pixel_seed: screen.pixel_seed ^ 0xA5A5_5A5A_DEAD_BEEF,
        raw_hash: format!("{}-twin", screen.raw_hash),
        ..screen.clone()
    }
}

/// 같은 정책을 원래 화면 열과 쌍둥이 화면 열에 돌려 행동이 갈린 횟수 (0 이어야 한다: 화면에만 있는 것이 행동을 바꾸면 누수)
pub fn visual_leakage_diff_actions<P: FnMut(&BlindObservation) -> String>(screens: &[EngineScreen], mut policy: P) -> usize {
    let (mut a, mut b) = (Observer::default(), Observer::default());
    screens
        .iter()
        .enumerate()
        .filter(|(i, s)| {
            let t = *i as i64 * 1_000;
            let (oa, _) = a.observe(s, t, Vec::new(), None);
            let (ob, _) = b.observe(&visual_twin(s), t, Vec::new(), None);
            policy(&oa) != policy(&ob)
        })
        .count()
}
