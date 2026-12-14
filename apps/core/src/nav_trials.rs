//! Login-free local check-point & course (`trial/1`) persistence and cloud sync (`GET/POST /nav/trials`).
//!
//! Works **without login** and **without loading the embedding model / LanceDB**:
//! - Active checkpoints for focused programs/pages are accumulated locally.
//! - Completed courses (`Run` with >= 2 checkpoints) are saved atomically in `<data_dir>/nav_trials_v1.json`.
//! - Anonymous users still get public ghost courses via `GET /nav/trials?app=0x...` and store runs locally.
//! - Once signed in, pending runs batch-upload to `POST /nav/trials` (up to 10 per request) automatically.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use premium_discount_identity::{detect_seed_phrase_span, wipe_string};
use premium_discount_nav::{
    app_hash, checkpoint_id, element_hash, page_hash, region_hash, screen_hash, scrub_name, Checkpoint, ChoiceOrigin, Collection,
    ForkChoice, ForkGhostPin, ForkGhostPinPolicy, ForkHints, Gesture, GhostSyncState, MarkType, PublicCourse,
    ReduceOptions, Run, StepKind, StepRef, UniversalChoiceBook, LABEL_SPACE, MAX_COURSES,
    PROTECTED_ACCESSIBLE_TRAITS, TRAIT_LOW_DENSITY_CALM,
};
use premium_discount_schema::normalize_cc;
use premium_discount_verdict::Tier;
use serde::{Deserialize, Serialize};

use crate::api::{EvalBackend, NavTrialsGetResponse, NavTrialsPostRequest};
use crate::embedding::l2_normalize;
use crate::error::AppError;
use crate::utils::write_file_atomic;

/// Space tag used when attaching local EmbeddingGemma vectors to course checkpoints.
pub const GEMMA_NAV_SPACE: &str = "embeddinggemma-2-text-v1";
/// Local storage cap per app (matches raon-zena local zone cap).
pub const LOCAL_MAX_COURSES: usize = 64;
/// Maximum queued unsynced runs kept locally when offline or logged out.
pub const MAX_PENDING_RUNS: usize = 200;
/// Idle gap after which a previous un-finished trace is closed before starting a new episode (5 minutes).
pub const EPISODE_IDLE_MS: i64 = 300_000;
/// Cache lifetime for public `GET /nav/trials` ghost courses.
pub const PUBLIC_CACHE_TTL_MS: i64 = 120_000;
/// Maturation delay before an in-memory label is flushed to persisted JSON labels.
pub const LABEL_MATURE_MS: i64 = 5_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NavSyncPolicy {
    pub allow_cloud_upload: bool,
    pub allow_public_fetch: bool,
}

impl Default for NavSyncPolicy {
    fn default() -> Self {
        Self {
            allow_cloud_upload: true,
            allow_public_fetch: true,
        }
    }
}

impl NavSyncPolicy {
    pub fn local_only() -> Self {
        Self {
            allow_cloud_upload: false,
            allow_public_fetch: true,
        }
    }
}

#[derive(Debug, Clone)]
struct StagedLabel {
    step_id: String,
    label: String,
    recorded_at_ms: i64,
}

#[derive(Debug, Clone)]
struct RecentFinishedRun {
    app: String,
    cc: String,
    course: String,
    finished_at_ms: i64,
    mark: Option<MarkType>,
    trace: ActiveTrace,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingTrialRun {
    pub cc: String,
    pub run: Run,
    pub recorded_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActiveTrace {
    pub cc: String,
    pub app: String,
    pub checkpoints: Vec<Checkpoint>,
    #[serde(default)]
    pub frozen_spans: Vec<(i64, i64)>,
    pub started_at_ms: i64,
    pub last_event_ms: i64,
    #[serde(default)]
    pub tracked_ghost: Option<String>,
    /// ForkGhostPinPolicy 가 명시 선택한 고스트를 고정했으면 true (record_action 의 자동 갱신으로 덮지 않는다)
    #[serde(default)]
    pub fork_ghost_pinned: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PublicCacheEntry {
    fetched_at_ms: i64,
    courses: Vec<PublicCourse>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct NavTrialPersisted {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    collection: Collection,
    #[serde(default)]
    pending_runs: Vec<PendingTrialRun>,
    /// Strictly local human-readable labels (`step_id` -> scrubbed display name). Never leaves the device.
    #[serde(default)]
    labels: BTreeMap<String, String>,
    /// Cloud runs (`mine`) merged on last authenticated GET, keyed by `app` hash.
    #[serde(default)]
    cloud_mine: BTreeMap<String, Vec<NavCourseView>>,
    #[serde(default)]
    synced_count: u64,
    #[serde(default)]
    last_sync_ms: Option<i64>,
    #[serde(default)]
    vectorized_step_ids: BTreeSet<String>,
    /// 기기 밖으로 나가지 않는 실행 로케이터 (5초 숙성 후 저장)
    #[serde(default)]
    locators: BTreeMap<String, LocalLocator>,
    /// 앱 해시 → 사용자가 고정한 코스 해시 (CN-51, 서버 전송 격리)
    #[serde(default)]
    pinned_courses: BTreeMap<String, BTreeSet<String>>,
}

fn default_version() -> u32 {
    1
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavCheckpointView {
    pub step_id: String,
    pub kind: String,
    pub hash: String,
    pub gesture: Option<String>,
    pub label: String,
    pub elapsed_ms: i64,
    pub committed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavCourseView {
    pub course: String,
    pub runs: u32,
    pub premium: u32,
    pub discount: u32,
    pub tier: String,
    pub best_ms: u32,
    pub last_ms: u32,
    pub pinned: bool,
    pub step_count: usize,
    pub step_labels: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavPublicCourseView {
    pub course: String,
    pub runs: u32,
    pub tier: String,
    pub average_ms: u32,
    pub record_ms: u32,
    pub step_count: usize,
    pub step_labels: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavLiveGuideView {
    pub course: String,
    pub passed: usize,
    pub length: usize,
    pub next_label: Option<String>,
    pub next_tier: String,
    pub vs_best_ms: Option<i64>,
    pub vs_average_ms: Option<i64>,
    pub live_overrun_ms: u32,
    pub sync_state: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavAppSnapshot {
    pub cc: String,
    pub app_hash: String,
    pub active_checkpoints: Vec<NavCheckpointView>,
    pub live_guide: Option<NavLiveGuideView>,
    pub local_courses: Vec<NavCourseView>,
    pub public_courses: Vec<NavPublicCourseView>,
    pub pending_sync_count: usize,
    pub pending_for_app_count: usize,
    pub synced_count: u64,
    pub last_sync_ms: Option<i64>,
    pub last_sync_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavActionOutcome {
    pub cc: String,
    pub app_hash: String,
    pub step_id: String,
    pub checkpoint_count: usize,
    pub auto_finished_course: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishCourseResult {
    pub cc: String,
    pub app_hash: String,
    pub course: String,
    pub step_count: usize,
    pub total_ms: u32,
    pub pending_sync_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavSyncReport {
    pub uploaded: usize,
    pub rejected: usize,
    pub remaining_pending: usize,
    pub fetched_public: usize,
    pub auth_required: bool,
    pub offline: bool,
    pub error: Option<String>,
}

/// 시민 UI 에 노출하지 않는 내부·전문 용어 16종 (CN-11 / Calm Compass).
pub const CITIZEN_FORBIDDEN_TERMS_16: [&str; 16] = [
    "LatticeDB",
    "LanceDB",
    "고위험",
    "확실",
    "마스킹",
    "암막",
    "스포트라이트",
    "고스트",
    "해시",
    "셀렉터",
    "로케이터",
    "에코 챔버",
    "arm_seq",
    "lease",
    "프롬프트",
    "임베딩",
];

/// 기기 밖으로 나가지 않는 실행 로케이터 (5초 숙성 후 로컬 저장).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalLocator {
    pub kind: StepKind,
    pub role: String,
    pub automation_id: Option<String>,
    pub selector_template: Option<String>,
    /// 창 내부 정규화 사각형 [x, y, w, h] (0.0..=1.0)
    pub norm_rect: Option<[f32; 4]>,
    #[serde(default)]
    pub virtualized_hint: bool,
    #[serde(default)]
    pub committed_hint: bool,
}

impl LocalLocator {
    /// PS-08: 힙 문자열 버퍼를 즉시 0 으로 덮어써 post_abort_unwiped_bytes == 0 을 보장한다.
    pub fn wipe(&mut self) {
        wipe_string(&mut self.role);
        if let Some(ref mut id) = self.automation_id {
            wipe_string(id);
        }
        self.automation_id = None;
        if let Some(ref mut sel) = self.selector_template {
            wipe_string(sel);
        }
        self.selector_template = None;
        self.norm_rect = Some([0.0; 4]);
        self.virtualized_hint = false;
        self.committed_hint = false;
    }
}

#[derive(Debug, Clone)]
struct StagedLocator {
    step_id: String,
    locator: LocalLocator,
    recorded_at_ms: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GroundingState {
    LiveBound,
    OffscreenLocatable,
    UnboundGhostHint,
}

/// 현재 화면에서 실시간 바인딩된 요소 (FocusProbeWorker / Tier 2 브리지 결과).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveForkBinding {
    pub step_id: String,
    pub label: String,
    pub role: String,
    pub screen_rect: Option<[i32; 4]>,
    #[serde(default)]
    pub needs_pre_scroll: bool,
    #[serde(default)]
    pub anchor_healed: bool,
    /// W25: 인접 파괴적 버튼 감지 시 가드 펜스·포인터 잠금
    #[serde(default)]
    pub adjacent_destructive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavForkChoiceView {
    pub slot: u8,
    pub step_id: String,
    /// CN-11 정제 완료 라벨 (0x 해시 절대 미포함)
    pub display_label: String,
    pub origin_badges: Vec<String>,
    pub tts_preview: String,
    pub role: String,
    pub tier: String,
    pub grounding: GroundingState,
    pub armable: bool,
    pub accessible_verified: bool,
    pub calm_verified: bool,
    pub faded_recall: bool,
    pub anchor_healed: bool,
    pub friction_trap: bool,
    pub commit_guard: bool,
    pub adjacent_destructive: bool,
    pub needs_realize_or_scroll: bool,
    pub screen_rect: Option<[i32; 4]>,
    pub accept_window_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArmLease {
    pub arm_seq: u64,
    pub slot: u8,
    pub step_id: String,
    pub course: Option<String>,
    pub course_start_cp: Option<String>,
    pub surface_sig_hash: u64,
    pub screen_rect: [i32; 4],
    pub commit_guard: bool,
    pub adjacent_destructive: bool,
    pub armed_at_ms: i64,
    pub expires_at_ms: i64,
}

fn contains_hex_hash(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 42 <= bytes.len() {
        if &bytes[i..i + 2] == b"0x" && bytes[i + 2..i + 42].iter().all(u8::is_ascii_hexdigit) {
            return true;
        }
        i += 1;
    }
    false
}

fn safe_display_label(raw: &str, fallback: &str) -> String {
    let label = scrub_local_label(raw, fallback);
    if contains_hex_hash(&label) {
        fallback.to_string()
    } else {
        label
    }
}

fn origin_badge(origin: &ChoiceOrigin, tier: Tier) -> String {
    match origin {
        ChoiceOrigin::MyPinned => "내 고정 코스".into(),
        ChoiceOrigin::MyHabit => "내 주행 코스".into(),
        ChoiceOrigin::PublicBest => match tier {
            Tier::Premium => "공개 추천 경로".into(),
            Tier::Unrated => "[주행 기록-판정전] 공개 주행 경로".into(),
            _ => "공개 주행 경로".into(),
        },
        ChoiceOrigin::AccessibleQuotaD => "접근성 검증 경로".into(),
        ChoiceOrigin::AccessibleFadedRecall => "이전 접근성 기록".into(),
        ChoiceOrigin::ShortcutUpgrade { .. } => "단축 경로".into(),
        ChoiceOrigin::ColdStartExplore { .. } => "화면 탐색 후보".into(),
    }
}

fn origin_phrase(origin: &ChoiceOrigin, tier: Tier) -> &'static str {
    match origin {
        ChoiceOrigin::MyPinned => "내가 고정한 코스입니다.",
        ChoiceOrigin::MyHabit => "내가 주행한 코스입니다.",
        ChoiceOrigin::PublicBest => match tier {
            Tier::Premium => "공개 추천 경로입니다.",
            Tier::Unrated => "공개 주행 경로입니다.",
            _ => "공개 주행 경로입니다.",
        },
        ChoiceOrigin::AccessibleQuotaD => "접근성 검증 경로입니다.",
        ChoiceOrigin::AccessibleFadedRecall => "이전에 접근성 검증을 받은 경로입니다.",
        ChoiceOrigin::ShortcutUpgrade { .. } => "단축 경로입니다.",
        ChoiceOrigin::ColdStartExplore { .. } => "화면에서 찾은 탐색 후보입니다.",
    }
}

fn grounding_phrase(grounding: GroundingState) -> &'static str {
    match grounding {
        GroundingState::LiveBound => "현재 화면에서 실행할 수 있습니다.",
        GroundingState::OffscreenLocatable => "스크롤 이동 후 실행합니다.",
        GroundingState::UnboundGhostHint => "현재 화면 밖 이동 단계라 자동 실행하지 않습니다.",
    }
}

/// 결정론적 TTS 문구 합성 (LLM 자유 생성 금지, CN-11 / Calm Compass).
fn compose_fork_tts(choice: &ForkChoice, grounding: GroundingState) -> String {
    let mut parts: Vec<String> = Vec::new();
    if choice.tier == Tier::Unrated {
        parts.push("[주행 기록-판정전]".into());
    }
    if choice.commit_guard {
        parts.push("최종 제출 주의.".into());
    }
    if choice.friction_trap {
        parts.push("이전 주행에서 마찰이 기록된 단계입니다.".into());
    }
    parts.push(origin_phrase(&choice.primary_origin, choice.tier).into());
    parts.push(grounding_phrase(grounding).into());
    parts.join(" ")
}

/// ForkChoice + 실시간 바인딩/로케이터를 시민 UI DTO 로 변환한다 (3단 그라운딩).
pub fn fork_choice_view(
    choice: &ForkChoice,
    binding: Option<&LiveForkBinding>,
    locator: Option<&LocalLocator>,
    _calm_compass: bool,
    accept_window_ms: u32,
) -> NavForkChoiceView {
    let step_id = checkpoint_id(&choice.step).unwrap_or_default();
    let (grounding, display_label, role, screen_rect, needs_pre_scroll, anchor_healed, adjacent_destructive) = match binding {
        Some(b) if b.needs_pre_scroll => (
            GroundingState::OffscreenLocatable,
            format!("{} (스크롤 이동 포함)", safe_display_label(&b.label, "스크롤 아래 다음 단계 요소")),
            b.role.clone(),
            None,
            true,
            b.anchor_healed,
            b.adjacent_destructive,
        ),
        Some(b) => (
            GroundingState::LiveBound,
            safe_display_label(&b.label, "현재 화면 요소"),
            b.role.clone(),
            b.screen_rect,
            b.needs_pre_scroll,
            b.anchor_healed,
            b.adjacent_destructive,
        ),
        None => match locator {
            Some(loc) => {
                let base = safe_display_label(&loc.role, "스크롤 아래 다음 단계 요소");
                (
                    GroundingState::OffscreenLocatable,
                    format!("{base} (스크롤 이동 포함)"),
                    loc.role.clone(),
                    None,
                    true,
                    false,
                    false,
                )
            }
            None => (
                GroundingState::UnboundGhostHint,
                "현재 화면 밖 이동 단계".to_string(),
                String::new(),
                None,
                false,
                false,
                false,
            ),
        },
    };
    let accessible_verified = choice.interaction_traits & PROTECTED_ACCESSIBLE_TRAITS == PROTECTED_ACCESSIBLE_TRAITS;
    let calm_verified = choice.interaction_traits & TRAIT_LOW_DENSITY_CALM != 0;
    let faded_recall = choice
        .merged_origins
        .iter()
        .any(|o| matches!(o, ChoiceOrigin::AccessibleFadedRecall));
    let mut origin_badges: Vec<String> = Vec::new();
    for origin in &choice.merged_origins {
        let badge = origin_badge(origin, choice.tier);
        if !origin_badges.contains(&badge) {
            origin_badges.push(badge);
        }
    }
    if origin_badges.is_empty() {
        origin_badges.push(origin_badge(&choice.primary_origin, choice.tier));
    }
    NavForkChoiceView {
        slot: choice.slot,
        step_id,
        display_label,
        origin_badges,
        tts_preview: compose_fork_tts(choice, grounding),
        role,
        tier: tier_name(choice.tier).into(),
        grounding,
        armable: grounding != GroundingState::UnboundGhostHint,
        accessible_verified,
        calm_verified,
        faded_recall,
        anchor_healed,
        friction_trap: choice.friction_trap,
        commit_guard: choice.commit_guard,
        adjacent_destructive,
        needs_realize_or_scroll: needs_pre_scroll,
        screen_rect,
        accept_window_ms,
    }
}

pub struct NavTrialStore {
    path: PathBuf,
    persisted: NavTrialPersisted,
    active: BTreeMap<String, ActiveTrace>,
    public_cache: BTreeMap<String, PublicCacheEntry>,
    staged_labels: VecDeque<StagedLabel>,
    staged_locators: VecDeque<StagedLocator>,
    recent_finished: VecDeque<RecentFinishedRun>,
    last_sync_error: Option<String>,
    fork_choices: Vec<ForkChoice>,
    fork_views: Vec<NavForkChoiceView>,
    arm_lease: Option<ArmLease>,
    arm_seq: u64,
    coaching_book: UniversalChoiceBook,
}

fn tier_name(t: Tier) -> &'static str {
    match t {
        Tier::Premium => "premium",
        Tier::Neutral => "neutral",
        Tier::Discount => "discount",
        Tier::Unrated => "unrated",
    }
}

fn canonical_cc_key(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    normalize_cc(trimmed)
        .map(|c| c.cc)
        .ok()
        .or_else(|| Some(trimmed.to_ascii_lowercase()))
}

fn scrub_local_label(raw: &str, fallback: &str) -> String {
    let scrubbed = scrub_name(raw);
    let trimmed = scrubbed.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.chars().take(60).collect()
    }
}

impl NavTrialStore {
    /// Opens the local `nav_trials_v1.json` store (works without login or embedding model).
    pub fn open(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let persisted = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<NavTrialPersisted>(&text).unwrap_or_default(),
            Err(_) => NavTrialPersisted { version: 1, ..Default::default() },
        };
        Self {
            path,
            persisted,
            active: BTreeMap::new(),
            public_cache: BTreeMap::new(),
            staged_labels: VecDeque::new(),
            staged_locators: VecDeque::new(),
            recent_finished: VecDeque::new(),
            last_sync_error: None,
            fork_choices: Vec::new(),
            fork_views: Vec::new(),
            arm_lease: None,
            arm_seq: 0,
            coaching_book: UniversalChoiceBook::default(),
        }
    }

    /// Moves staged labels older than `LABEL_MATURE_MS` into `persisted.labels`.
    pub fn promote_matured_labels(&mut self, now_ms: i64) -> usize {
        let mut promoted = 0;
        while let Some(front) = self.staged_labels.front() {
            if now_ms - front.recorded_at_ms < LABEL_MATURE_MS {
                break;
            }
            if let Some(item) = self.staged_labels.pop_front() {
                self.persisted.labels.insert(item.step_id, item.label);
                promoted += 1;
            }
        }
        promoted
    }

    /// 새 로케이터를 5초 숙성 큐에 넣는다 (즉시 디스크 기록 금지, PS-08).
    pub fn stage_locator(&mut self, step_id: String, locator: LocalLocator, now_ms: i64) {
        if self.persisted.locators.get(&step_id) == Some(&locator) {
            return;
        }
        if self
            .staged_locators
            .iter()
            .any(|s| s.step_id == step_id && s.locator == locator)
        {
            return;
        }
        let mut kept = VecDeque::with_capacity(self.staged_locators.len() + 1);
        while let Some(mut old) = self.staged_locators.pop_front() {
            if old.step_id == step_id {
                old.locator.wipe();
            } else {
                kept.push_back(old);
            }
        }
        kept.push_back(StagedLocator {
            step_id,
            locator,
            recorded_at_ms: now_ms,
        });
        self.staged_locators = kept;
    }

    /// 5초가 지난 로케이터를 로컬 영속 저장소로 승격한다.
    pub fn promote_matured_locators(&mut self, now_ms: i64) -> usize {
        let mut promoted = 0;
        while let Some(front) = self.staged_locators.front() {
            if now_ms - front.recorded_at_ms < LABEL_MATURE_MS {
                break;
            }
            if let Some(item) = self.staged_locators.pop_front() {
                self.persisted.locators.insert(item.step_id, item.locator);
                promoted += 1;
            }
        }
        promoted
    }

    pub fn locator(&self, step_id: &str) -> Option<&LocalLocator> {
        self.persisted.locators.get(step_id)
    }

    /// PS-08: 최근 window_ms 동안 숙성 중이던 로케이터를 힙에서 즉시 제로화한다.
    pub fn purge_staged_locators(&mut self, now_ms: i64, window_ms: i64) -> bool {
        let cutoff = now_ms.saturating_sub(window_ms.max(0));
        let mut kept = VecDeque::with_capacity(self.staged_locators.len());
        let mut changed = false;
        while let Some(mut item) = self.staged_locators.pop_front() {
            if item.recorded_at_ms >= cutoff {
                item.locator.wipe();
                changed = true;
            } else {
                kept.push_back(item);
            }
        }
        self.staged_locators = kept;
        changed
    }

    /// 갈림길 실행 성공 시 CN-08/CN2-45 정책으로 활성 주행의 고스트 핀을 갱신한다.
    pub fn apply_fork_ghost_pin(
        &mut self,
        cc_raw: &str,
        course: Option<&str>,
        course_start_cp: Option<&str>,
    ) -> Option<ForkGhostPin> {
        let cc = canonical_cc_key(cc_raw)?;
        let app = app_hash(&cc)?;
        let trace = self.active.get_mut(&app)?;
        let run_start_cp = trace.checkpoints.first().and_then(|cp| {
            checkpoint_id(&StepRef {
                kind: cp.kind,
                hash: cp.hash.clone(),
                gesture: cp.gesture,
            })
        });
        let decision = ForkGhostPinPolicy::decide_parts(
            run_start_cp.as_deref(),
            trace.tracked_ghost.as_deref(),
            course,
            course_start_cp,
        );
        match &decision {
            ForkGhostPin::Replace(c) => {
                trace.tracked_ghost = Some(c.clone());
                trace.fork_ghost_pinned = true;
            }
            ForkGhostPin::Clear => {
                trace.tracked_ghost = None;
                trace.fork_ghost_pinned = false;
            }
            ForkGhostPin::Keep => {}
        }
        Some(decision)
    }

    pub fn set_fork_choices(&mut self, choices: Vec<ForkChoice>) {
        self.fork_choices = choices;
    }

    pub fn fork_choices(&self) -> &[ForkChoice] {
        &self.fork_choices
    }

    /// 실시간 UIA/웹 요소를 StepRef 해시로 역매칭하기 위한 시드 (앱 해시, 직전 체크포인트 해시).
    pub fn binding_seed(&self, cc_raw: &str) -> Option<(String, String)> {
        let cc = canonical_cc_key(cc_raw)?;
        let app = app_hash(&cc)?;
        let prev = self
            .active
            .get(&app)
            .and_then(|t| t.checkpoints.last())
            .map(|c| c.hash.clone())
            .unwrap_or_else(|| app.clone());
        Some((app, prev))
    }

    /// 트래커가 기록할 때와 같은 규칙으로 프로브 요소의 체크포인트 id 를 만든다.
    pub fn probe_step_id(kind: StepKind, prev_hash: &str, anchor: &str) -> Option<String> {
        let hash = match kind {
            StepKind::Element => element_hash(prev_hash, anchor)?,
            StepKind::Region => region_hash(prev_hash, anchor)?,
            _ => return None,
        };
        checkpoint_id(&StepRef {
            kind,
            hash,
            gesture: None,
        })
    }

    /// 현재 활성 주행(또는 콜드스타트)에서 객관식 갈림길을 계산한다.
    pub fn fork_choices_for(&self, cc_raw: &str, now_ms: i64, hints: &ForkHints<'_>) -> Option<Vec<ForkChoice>> {
        let cc = canonical_cc_key(cc_raw)?;
        let app = app_hash(&cc)?;
        let trace = self.active.get(&app);
        let empty: [Checkpoint; 0] = [];
        let (progress, opts, committed) = match trace {
            Some(t) => (
                t.checkpoints.as_slice(),
                ReduceOptions {
                    frozen_spans: &t.frozen_spans,
                    ..ReduceOptions::default()
                },
                t.checkpoints
                    .iter()
                    .filter(|c| c.committed)
                    .map(|c| StepRef {
                        kind: c.kind,
                        hash: c.hash.clone(),
                        gesture: c.gesture,
                    })
                    .collect::<Vec<_>>(),
            ),
            None => (&empty[..], ReduceOptions::default(), Vec::new()),
        };
        let effective_hints = ForkHints {
            commit_guards: &committed,
            ..*hints
        };
        self.persisted.collection.guide_live_choices(
            &app,
            progress,
            self.public_for_app(&app),
            now_ms,
            &opts,
            &effective_hints,
        )
    }

    pub fn set_fork_views(&mut self, views: Vec<NavForkChoiceView>) {
        self.fork_views = views;
    }

    pub fn fork_views(&self) -> &[NavForkChoiceView] {
        &self.fork_views
    }

    /// ForkChoice + 바인딩을 시민 UI DTO 로 변환한다 (3단 그라운딩, CN-11).
    pub fn fork_choice_views(
        &self,
        choices: &[ForkChoice],
        bindings: &BTreeMap<String, LiveForkBinding>,
        calm_compass: bool,
        accept_window_ms: u32,
    ) -> Vec<NavForkChoiceView> {
        choices
            .iter()
            .map(|choice| {
                let step_id = checkpoint_id(&choice.step).unwrap_or_default();
                fork_choice_view(
                    choice,
                    bindings.get(&step_id),
                    self.persisted.locators.get(&step_id),
                    calm_compass,
                    accept_window_ms,
                )
            })
            .collect()
    }

    /// 1차 Armed: 단일 ArmLease 를 발급한다.
    pub fn arm_choice(
        &mut self,
        slot: u8,
        surface_sig_hash: u64,
        screen_rect: [i32; 4],
        adjacent_destructive: bool,
        now_ms: i64,
        ttl_ms: i64,
    ) -> Result<ArmLease, AppError> {
        let choice = self
            .fork_choices
            .iter()
            .find(|c| c.slot == slot)
            .cloned()
            .ok_or_else(|| AppError::InvalidInput("invalid_slot".into()))?;
        self.arm_seq = self.arm_seq.wrapping_add(1);
        let lease = ArmLease {
            arm_seq: self.arm_seq,
            slot,
            step_id: checkpoint_id(&choice.step).unwrap_or_default(),
            course: choice.course,
            course_start_cp: choice.course_start_cp,
            surface_sig_hash,
            screen_rect,
            commit_guard: choice.commit_guard,
            adjacent_destructive,
            armed_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(ttl_ms.max(0)),
        };
        self.arm_lease = Some(lease.clone());
        Ok(lease)
    }

    pub fn active_arm(&self) -> Option<&ArmLease> {
        self.arm_lease.as_ref()
    }

    pub fn cancel_arm(&mut self) -> bool {
        self.arm_lease.take().is_some()
    }

    /// 클릭 통과 직접 클릭 귀속: 활성 Lease 의 step_id 와 일치하면 동일하게 소비한다 (D-03 에코 챔버 차단).
    /// 호출부는 이 Lease 를 UniversalChoiceBook::observe_pick_with_coaching(..., coach_lit=true) 로 기록한다.
    pub fn take_arm_for_pass_through(&mut self, step_id: &str, now_ms: i64) -> Option<ArmLease> {
        let lease = self.arm_lease.as_ref()?;
        if lease.step_id == step_id && now_ms <= lease.expires_at_ms {
            self.arm_lease.take()
        } else {
            None
        }
    }

    /// 클릭 통과 직접 클릭 좌표가 활성 Lease 의 물리 사각형 안이면 소비하고 코칭 분리 풀에 귀속한다.
    pub fn consume_pass_through(&mut self, x: i32, y: i32, now_ms: i64) -> Option<ArmLease> {
        let lease = self.arm_lease.clone()?;
        let [rx, ry, rw, rh] = lease.screen_rect;
        let inside = x >= rx && y >= ry && x < rx.saturating_add(rw) && y < ry.saturating_add(rh);
        if !inside || now_ms > lease.expires_at_ms {
            return None;
        }
        self.arm_lease = None;
        self.record_coached_pick(&lease.step_id);
        Some(lease)
    }

    /// 코칭으로 점등된 선택은 자발적 원장이 아니라 분리된 코칭 풀에만 기록한다 (에코 챔버 차단).
    pub fn record_coached_pick(&mut self, step_id: &str) {
        let mut visible: Vec<String> = self.fork_views.iter().map(|v| v.step_id.clone()).collect();
        if !visible.iter().any(|s| s == step_id) {
            visible.push(step_id.to_string());
        }
        if visible.len() < 2 {
            visible.push("0x0000000000000000000000000000000000000000".to_string());
        }
        let refs: Vec<&str> = visible.iter().map(String::as_str).collect();
        let _ = self.coaching_book.observe_pick_with_coaching(step_id, &refs, false, true);
    }

    pub fn coaching_book(&self) -> &UniversalChoiceBook {
        &self.coaching_book
    }

    /// 2차 Executed: arm_seq 와 만료를 검증하고 Lease 를 소비한다.
    pub fn take_arm_for_execute(&mut self, arm_seq: u64, now_ms: i64) -> Result<ArmLease, AppError> {
        let lease = self
            .arm_lease
            .clone()
            .ok_or_else(|| AppError::InvalidInput("stale_arm_lease".into()))?;
        if lease.arm_seq != arm_seq {
            return Err(AppError::InvalidInput("stale_arm_lease".into()));
        }
        if now_ms > lease.expires_at_ms {
            self.arm_lease = None;
            return Err(AppError::InvalidInput("stale_arm_lease".into()));
        }
        self.arm_lease = None;
        Ok(lease)
    }

    fn promote_labels_for_trace(&mut self, trace: &ActiveTrace) {
        let trace_step_ids: BTreeSet<String> = trace
            .checkpoints
            .iter()
            .filter_map(|cp| {
                checkpoint_id(&StepRef {
                    kind: cp.kind,
                    hash: cp.hash.clone(),
                    gesture: cp.gesture,
                })
            })
            .collect();
        let mut remaining = VecDeque::with_capacity(self.staged_labels.len());
        while let Some(item) = self.staged_labels.pop_front() {
            if trace_step_ids.contains(&item.step_id) {
                self.persisted.labels.insert(item.step_id, item.label);
            } else {
                remaining.push_back(item);
            }
        }
        self.staged_labels = remaining;
    }

    /// Prunes persisted labels and vector markers no longer referenced by any active, local,
    /// pending, or cloud course.
    pub fn gc_orphan_labels(&mut self) -> usize {
        let mut referenced = BTreeSet::new();
        for trace in self.active.values() {
            for cp in &trace.checkpoints {
                if let Some(id) = checkpoint_id(&StepRef {
                    kind: cp.kind,
                    hash: cp.hash.clone(),
                    gesture: cp.gesture,
                }) {
                    referenced.insert(id);
                }
            }
        }
        for courses in self.persisted.collection.apps.values() {
            for c in courses {
                for s in &c.steps {
                    if let Some(id) = checkpoint_id(s) {
                        referenced.insert(id);
                    }
                }
            }
        }
        for pending in &self.persisted.pending_runs {
            for s in &pending.run.steps {
                referenced.insert(s.id.clone());
            }
        }
        for staged in &self.staged_labels {
            referenced.insert(staged.step_id.clone());
        }
        let before = self.persisted.labels.len();
        self.persisted.labels.retain(|id, _| referenced.contains(id));
        self.persisted.vectorized_step_ids.retain(|id| self.persisted.labels.contains_key(id));
        before.saturating_sub(self.persisted.labels.len())
    }

    /// Returns unvectorized `(step_id, label)` pairs from matured persisted labels for background EmbeddingGemma.
    pub fn claim_unvectorized_labels(&self, limit: usize) -> Vec<(String, String)> {
        self.persisted
            .labels
            .iter()
            .filter(|(id, _)| !self.persisted.vectorized_step_ids.contains(*id))
            .take(limit)
            .map(|(id, label)| (id.clone(), label.clone()))
            .collect()
    }

    /// Attaches background-computed 768d vectors to queued runs and marks `step_id`s vectorized.
    pub fn apply_step_vectors(&mut self, updates: &[(String, Vec<f32>)]) -> Result<usize, AppError> {
        if updates.is_empty() {
            return Ok(0);
        }
        let mut normalized: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for (step_id, raw_vec) in updates {
            if let Ok(norm) = l2_normalize(raw_vec.clone()) {
                normalized.insert(step_id.clone(), norm);
            }
        }
        if normalized.is_empty() {
            return Ok(0);
        }
        let mut applied = 0usize;
        for pending in &mut self.persisted.pending_runs {
            let mut attached_any = false;
            for idx in 0..pending.run.steps.len() {
                let sid = pending.run.steps[idx].id.clone();
                if let Some(vec) = normalized.get(&sid) {
                    if pending.run.attach_vectors(idx, &[(GEMMA_NAV_SPACE, vec.as_slice())]).is_ok() {
                        attached_any = true;
                    }
                }
            }
            if attached_any {
                applied += 1;
            }
        }
        for sid in normalized.keys() {
            self.persisted.vectorized_step_ids.insert(sid.clone());
        }
        let _ = applied;
        self.save()?;
        Ok(normalized.len())
    }

    /// Finishes all active traces with `>= 2` checkpoints on app exit and saves atomically.
    pub fn finish_all_active_on_exit(&mut self, now_ms: i64) -> usize {
        self.promote_matured_labels(now_ms);
        let finishable_ccs: Vec<String> = self
            .active
            .values()
            .filter(|t| t.checkpoints.len() >= 2)
            .map(|t| t.cc.clone())
            .collect();
        let mut finished = 0;
        for cc in finishable_ccs {
            if self.finish_course(&cc, None, now_ms, None).is_ok() {
                finished += 1;
            }
        }
        self.gc_orphan_labels();
        if finished > 0 || !self.staged_labels.is_empty() {
            let _ = self.save();
        }
        finished
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn pending_count(&self) -> usize {
        self.persisted.pending_runs.len()
    }

    pub fn save(&self) -> Result<(), AppError> {
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir)
                .map_err(|e| AppError::Storage(format!("failed to create nav trials dir {}: {e}", dir.display())))?;
        }
        let json = serde_json::to_vec(&self.persisted)
            .map_err(|e| AppError::Storage(format!("failed to serialize nav trials: {e}")))?;
        write_file_atomic(&self.path, &json)
            .map_err(|e| AppError::Storage(format!("failed to save nav trials {}: {e}", self.path.display())))
    }

    /// Records a checkpoint action log locally for `cc` (works 100% without login).
    pub fn record_action(
        &mut self,
        cc_raw: &str,
        kind: StepKind,
        target_template: &str,
        local_label: &str,
        gesture: Option<Gesture>,
        committed: bool,
        now_ms: i64,
        frozen_spans: &[(i64, i64)],
    ) -> Option<NavActionOutcome> {
        let cc = canonical_cc_key(cc_raw)?;
        let app = app_hash(&cc)?;
        let prev_hash = self
            .active
            .get(&app)
            .and_then(|t| t.checkpoints.last())
            .map(|c| c.hash.clone())
            .unwrap_or_else(|| app.clone());

        let template_clean = target_template.trim();
        let template_effective = if template_clean.is_empty() { cc.as_str() } else { template_clean };
        let step_hash = match kind {
            StepKind::Page => page_hash(template_effective).or_else(|| screen_hash(&cc, template_effective)),
            StepKind::Screen => screen_hash(&cc, template_effective),
            StepKind::Element => element_hash(&prev_hash, template_effective),
            StepKind::Region => region_hash(&prev_hash, template_effective),
        }?;

        let mut auto_finished_course = None;
        let should_split_idle = self
            .active
            .get(&app)
            .is_some_and(|t| now_ms - t.last_event_ms > EPISODE_IDLE_MS && t.checkpoints.len() >= 2);
        if should_split_idle {
            if let Some(done) = self.auto_finish_on_app_switch(&cc, now_ms) {
                auto_finished_course = Some(done.course);
            }
        }

        let step_ref = StepRef {
            kind,
            hash: step_hash.clone(),
            gesture,
        };
        let step_id = checkpoint_id(&step_ref)?;
        let promoted = self.promote_matured_labels(now_ms);
        let promoted_locators = self.promote_matured_locators(now_ms);
        let fallback_label = format!("{} · {}", kind.name(), &step_id[..8.min(step_id.len())]);
        let label = if detect_seed_phrase_span(local_label).is_some() {
            fallback_label
        } else {
            scrub_local_label(local_label, &fallback_label)
        };
        self.staged_labels.push_back(StagedLabel {
            step_id: step_id.clone(),
            label,
            recorded_at_ms: now_ms,
        });

        let public_courses = self
            .public_cache
            .get(&app)
            .map(|e| e.courses.as_slice())
            .unwrap_or(&[]);

        let trace = self.active.entry(app.clone()).or_insert_with(|| ActiveTrace {
            cc: cc.clone(),
            app: app.clone(),
            checkpoints: Vec::new(),
            frozen_spans: Vec::new(),
            started_at_ms: now_ms,
            last_event_ms: now_ms,
            tracked_ghost: None,
            fork_ghost_pinned: false,
        });
        for &span in frozen_spans {
            if span.1 > span.0 && !trace.frozen_spans.contains(&span) {
                trace.frozen_spans.push(span);
            }
        }
        trace.last_event_ms = now_ms;

        let same_as_last = trace.checkpoints.last().is_some_and(|last| {
            last.kind == kind && last.hash.eq_ignore_ascii_case(&step_hash) && last.gesture == gesture && !committed
        });
        if !same_as_last {
            trace.checkpoints.push(Checkpoint {
                at_ms: now_ms,
                kind,
                hash: step_hash,
                gesture,
                committed,
            });
            let opts = ReduceOptions {
                frozen_spans: &trace.frozen_spans,
                ..ReduceOptions::default()
            };
            if !trace.fork_ghost_pinned {
                if let Some(guide) = self
                    .persisted
                    .collection
                    .guide_live(&app, &trace.checkpoints, public_courses, now_ms, &opts)
                {
                    trace.tracked_ghost = guide.tracked_public_ghost;
                }
            }
        }

        let count = trace.checkpoints.len();
        if auto_finished_course.is_some() || promoted > 0 || promoted_locators > 0 {
            let _ = self.save();
        }
        Some(NavActionOutcome {
            cc,
            app_hash: app,
            step_id,
            checkpoint_count: count,
            auto_finished_course,
        })
    }

    /// Completes the active checkpoint trace into a course `Run`, saves it locally, and queues it for cloud sync.
    /// Does NOT require login.
    pub fn finish_course(
        &mut self,
        cc_raw: &str,
        mark: Option<MarkType>,
        now_ms: i64,
        step_vectors: Option<&[(usize, Vec<f32>)]>,
    ) -> Result<FinishCourseResult, AppError> {
        let cc = canonical_cc_key(cc_raw)
            .ok_or_else(|| AppError::InvalidInput("cc is required".into()))?;
        let app = app_hash(&cc)
            .ok_or_else(|| AppError::InvalidInput("cannot hash app cc".into()))?;
        let trace = self
            .active
            .get(&app)
            .cloned()
            .ok_or_else(|| AppError::InvalidInput("진행 중인 체크포인트가 없습니다 (2개 이상의 액션 필요)".into()))?;
        let opts = ReduceOptions {
            frozen_spans: &trace.frozen_spans,
            ..ReduceOptions::default()
        };
        let mut run = Run::from_checkpoints_with(&app, &trace.checkpoints, mark, &opts)
            .map_err(|e| AppError::InvalidInput(format!("코스를 만들 수 없습니다: {e}")))?;
        run.ghost = trace.tracked_ghost.clone();

        if let Some(vecs) = step_vectors {
            let space = if vecs.first().is_some_and(|(_, v)| v.len() == 384) {
                LABEL_SPACE
            } else {
                GEMMA_NAV_SPACE
            };
            for (idx, raw_vec) in vecs {
                if *idx < run.steps.len() {
                    if let Ok(norm) = l2_normalize(raw_vec.clone()) {
                        let _ = run.attach_vectors(*idx, &[(space, norm.as_slice())]);
                    }
                }
            }
        }

        let course = run.course.clone();
        let step_count = run.steps.len();
        let total_ms = run.total_ms;

        self.promote_labels_for_trace(&trace);
        self.persisted.collection.add_with_cap(&run, LOCAL_MAX_COURSES);
        self.persisted.pending_runs.push(PendingTrialRun {
            cc: cc.clone(),
            run,
            recorded_at_ms: now_ms,
        });
        while self.persisted.pending_runs.len() > MAX_PENDING_RUNS {
            self.persisted.pending_runs.remove(0);
        }
        self.recent_finished.push_back(RecentFinishedRun {
            app: app.clone(),
            cc: cc.clone(),
            course: course.clone(),
            finished_at_ms: now_ms,
            mark,
            trace,
        });
        while self.recent_finished.len() > 32 {
            self.recent_finished.pop_front();
        }
        self.active.remove(&app);
        self.gc_orphan_labels();
        self.save()?;

        Ok(FinishCourseResult {
            cc,
            app_hash: app,
            course,
            step_count,
            total_ms,
            pending_sync_count: self.persisted.pending_runs.len(),
        })
    }

    /// Automatically commits an active trace when the user switches to a different app (`>= 2` checkpoints).
    pub fn auto_finish_on_app_switch(&mut self, prev_cc: &str, now_ms: i64) -> Option<FinishCourseResult> {
        let cc = canonical_cc_key(prev_cc)?;
        let app = app_hash(&cc)?;
        if self.active.get(&app).is_none_or(|t| t.checkpoints.len() < 2) {
            return None;
        }
        self.finish_course(&cc, None, now_ms, None).ok()
    }

    /// Zero-Log guarantee: drops checkpoints, staged labels, and suffix-trims recently
    /// committed courses captured inside `[now_ms - window_ms, now_ms]`.
    pub fn purge_recent_on_privacy_lock(&mut self, now_ms: i64, window_ms: i64) -> bool {
        let cutoff = now_ms.saturating_sub(window_ms.max(0));
        let mut changed = false;

        let mut kept_labels = VecDeque::with_capacity(self.staged_labels.len());
        while let Some(mut item) = self.staged_labels.pop_front() {
            if item.recorded_at_ms >= cutoff {
                wipe_string(&mut item.label);
                changed = true;
            } else {
                kept_labels.push_back(item);
            }
        }
        self.staged_labels = kept_labels;
        if self.purge_staged_locators(now_ms, window_ms) {
            changed = true;
        }

        let mut emptied = Vec::new();
        for (app, trace) in &mut self.active {
            let before = trace.checkpoints.len();
            trace.checkpoints.retain(|cp| cp.at_ms < cutoff);
            if trace.checkpoints.len() != before {
                changed = true;
            }
            if trace.checkpoints.is_empty() {
                emptied.push(app.clone());
            }
        }
        for app in emptied {
            self.active.remove(&app);
        }

        let mut kept_recent = VecDeque::with_capacity(self.recent_finished.len());
        let mut dirty_persisted = false;
        while let Some(mut recent) = self.recent_finished.pop_front() {
            if recent.finished_at_ms >= cutoff {
                dirty_persisted = true;
                changed = true;
                let before_pending = self.persisted.pending_runs.len();
                self.persisted.pending_runs.retain(|p| {
                    !(p.recorded_at_ms == recent.finished_at_ms && p.run.course == recent.course && p.run.app == recent.app)
                });
                let _ = before_pending;
                if let Some(entries) = self.persisted.collection.apps.get_mut(&recent.app) {
                    if let Some(pos) = entries.iter().position(|e| e.course == recent.course) {
                        if entries[pos].runs <= 1 {
                            entries.remove(pos);
                        } else {
                            entries[pos].runs -= 1;
                            match recent.mark {
                                Some(MarkType::Premium) => entries[pos].premium = entries[pos].premium.saturating_sub(1),
                                Some(MarkType::Discount) => entries[pos].discount = entries[pos].discount.saturating_sub(1),
                                None => {}
                            }
                        }
                    }
                    if entries.is_empty() {
                        self.persisted.collection.apps.remove(&recent.app);
                    }
                }
                // If at least 2 checkpoints predate `cutoff`, preserve the safe suffix-trimmed prefix.
                recent.trace.checkpoints.retain(|cp| cp.at_ms < cutoff);
                if recent.trace.checkpoints.len() >= 2 {
                    let opts = ReduceOptions {
                        frozen_spans: &recent.trace.frozen_spans,
                        ..ReduceOptions::default()
                    };
                    if let Ok(mut trimmed_run) = Run::from_checkpoints_with(&recent.app, &recent.trace.checkpoints, recent.mark, &opts) {
                        trimmed_run.ghost = recent.trace.tracked_ghost.clone();
                        self.persisted.collection.add_with_cap(&trimmed_run, LOCAL_MAX_COURSES);
                        self.persisted.pending_runs.push(PendingTrialRun {
                            cc: recent.cc.clone(),
                            run: trimmed_run,
                            recorded_at_ms: recent.trace.checkpoints.last().map_or(cutoff, |c| c.at_ms),
                        });
                    }
                }
            } else {
                kept_recent.push_back(recent);
            }
        }
        self.recent_finished = kept_recent;

        let gc_removed = self.gc_orphan_labels();
        if dirty_persisted || gc_removed > 0 {
            let _ = self.save();
        }
        changed
    }

    pub fn pin_course(&mut self, cc_raw: &str, course: &str, pinned: bool) -> Result<bool, AppError> {
        let cc = canonical_cc_key(cc_raw)
            .ok_or_else(|| AppError::InvalidInput("cc is required".into()))?;
        let app = app_hash(&cc)
            .ok_or_else(|| AppError::InvalidInput("cannot hash app cc".into()))?;
        let course = course.trim();
        let ok = self.persisted.collection.pin_course(&app, course, pinned);
        if ok {
            let set = self.persisted.pinned_courses.entry(app).or_default();
            if pinned {
                set.insert(course.to_string());
            } else {
                set.remove(course);
            }
            self.save()?;
        }
        Ok(ok)
    }

    pub fn apply_remote_get(&mut self, app: &str, resp: NavTrialsGetResponse, now_ms: i64) {
        self.public_cache.insert(
            app.to_string(),
            PublicCacheEntry {
                fetched_at_ms: now_ms,
                courses: resp.others,
            },
        );
        if let Some(mine) = resp.mine {
            let views: Vec<NavCourseView> = mine
                .into_iter()
                .map(|m| {
                    let labels: Vec<String> = m
                        .steps
                        .iter()
                        .map(|s| self.step_label(s))
                        .collect();
                    NavCourseView {
                        course: m.course,
                        runs: m.runs,
                        premium: m.premium,
                        discount: m.discount,
                        tier: if m.tier.is_empty() { "unrated".into() } else { m.tier },
                        best_ms: m.best.last().copied().unwrap_or(0),
                        last_ms: m.last.last().copied().unwrap_or(0),
                        pinned: false,
                        step_count: m.steps.len(),
                        step_labels: labels,
                    }
                })
                .collect();
            self.persisted.cloud_mine.insert(app.to_string(), views);
        }
    }

    fn step_label(&self, step: &StepRef) -> String {
        let id = checkpoint_id(step).unwrap_or_default();
        self.persisted
            .labels
            .get(&id)
            .cloned()
            .or_else(|| {
                self.staged_labels
                    .iter()
                    .rev()
                    .find(|s| s.step_id == id)
                    .map(|s| s.label.clone())
            })
            .unwrap_or_else(|| format!("{} · {}", step.kind.name(), &id[..8.min(id.len())]))
    }

    fn public_for_app(&self, app: &str) -> &[PublicCourse] {
        self.public_cache.get(app).map_or(&[], |e| e.courses.as_slice())
    }

    pub fn needs_public_refresh(&self, cc_raw: &str, now_ms: i64) -> Option<String> {
        let cc = canonical_cc_key(cc_raw)?;
        let app = app_hash(&cc)?;
        let stale = self
            .public_cache
            .get(&app)
            .is_none_or(|e| now_ms - e.fetched_at_ms >= PUBLIC_CACHE_TTL_MS);
        stale.then_some(app)
    }

    /// Returns the strictly local course summary sidecar path (never included in cloud sync payloads).
    pub fn sidecar_summary_path(&self) -> PathBuf {
        self.path.with_file_name(crate::course_summary::COURSE_SUMMARY_SIDECAR_FILE)
    }

    /// Persists a generated course summary strictly to the local sidecar JSON (`I-3`).
    pub fn record_local_course_summary(
        &self,
        rec: crate::course_summary::LocalCourseSummaryRecord,
    ) -> Result<(), AppError> {
        let mut sidecar = crate::course_summary::CourseSummarySidecar::open(self.sidecar_summary_path());
        sidecar.upsert(rec)
    }

    /// Produces a snapshot of checkpoints, active live ghost guide, local courses, public courses, and sync state for UI.
    pub fn snapshot(&self, cc_raw: &str, now_ms: i64) -> NavAppSnapshot {
        let cc = canonical_cc_key(cc_raw).unwrap_or_else(|| "example.com".to_string());
        let app = app_hash(&cc).unwrap_or_default();
        let trace = self.active.get(&app);
        let active_checkpoints: Vec<NavCheckpointView> = trace
            .map(|t| {
                let start = t.started_at_ms;
                t.checkpoints
                    .iter()
                    .map(|cp| {
                        let r = StepRef {
                            kind: cp.kind,
                            hash: cp.hash.clone(),
                            gesture: cp.gesture,
                        };
                        let id = checkpoint_id(&r).unwrap_or_default();
                        NavCheckpointView {
                            label: self.step_label(&r),
                            step_id: id,
                            kind: cp.kind.name().into(),
                            hash: cp.hash.clone(),
                            gesture: cp.gesture.map(|g| g.name().into()),
                            elapsed_ms: (cp.at_ms - start).max(0),
                            committed: cp.committed,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        let public_slice = self.public_for_app(&app);
        let live_guide = trace.and_then(|t| {
            let opts = ReduceOptions {
                frozen_spans: &t.frozen_spans,
                ..ReduceOptions::default()
            };
            self.persisted
                .collection
                .guide_live(&app, &t.checkpoints, public_slice, now_ms, &opts)
                .map(|g| NavLiveGuideView {
                    course: g.base.course,
                    passed: g.base.passed,
                    length: g.base.length,
                    next_label: g.base.next.as_ref().map(|s| self.step_label(s)),
                    next_tier: tier_name(g.base.next_tier).into(),
                    vs_best_ms: g.base.vs_best,
                    vs_average_ms: g.base.vs_average,
                    live_overrun_ms: g.live_overrun_ms,
                    sync_state: match g.sync_state {
                        GhostSyncState::ExactPrefix => "exact".into(),
                        GhostSyncState::Detouring { .. } => "detour".into(),
                        GhostSyncState::Rejoined { .. } => "rejoined".into(),
                    },
                })
        });

        let mut merged: BTreeMap<String, NavCourseView> = BTreeMap::new();
        for c in self.persisted.collection.courses(&app) {
            merged.insert(
                c.course.clone(),
                NavCourseView {
                    course: c.course.clone(),
                    runs: c.runs,
                    premium: c.premium,
                    discount: c.discount,
                    tier: tier_name(c.tier()).into(),
                    best_ms: c.best_ms(),
                    last_ms: c.last.last().copied().unwrap_or(0),
                    pinned: c.pinned,
                    step_count: c.steps.len(),
                    step_labels: c.steps.iter().map(|s| self.step_label(s)).collect(),
                },
            );
        }
        if let Some(cloud_list) = self.persisted.cloud_mine.get(&app) {
            for cm in cloud_list {
                merged
                    .entry(cm.course.clone())
                    .and_modify(|local| {
                        if cm.runs > local.runs {
                            local.runs = cm.runs;
                            local.premium = cm.premium;
                            local.discount = cm.discount;
                            local.tier = cm.tier.clone();
                        }
                        if cm.best_ms > 0 && (local.best_ms == 0 || cm.best_ms < local.best_ms) {
                            local.best_ms = cm.best_ms;
                        }
                    })
                    .or_insert_with(|| cm.clone());
            }
        }
        let mut local_courses: Vec<NavCourseView> = merged.into_values().collect();
        local_courses.sort_by(|a, b| b.pinned.cmp(&a.pinned).then(b.runs.cmp(&a.runs)));

        let public_courses: Vec<NavPublicCourseView> = public_slice
            .iter()
            .map(|p| NavPublicCourseView {
                course: p.course.clone(),
                runs: p.runs,
                tier: tier_name(premium_discount_nav::tier(p.premium, p.discount)).into(),
                average_ms: p.average.last().copied().unwrap_or(0),
                record_ms: p.record.last().copied().unwrap_or(0),
                step_count: p.steps.len(),
                step_labels: p.steps.iter().map(|s| self.step_label(s)).collect(),
            })
            .collect();

        let pending_for_app_count = self
            .persisted
            .pending_runs
            .iter()
            .filter(|r| r.run.app == app)
            .count();

        NavAppSnapshot {
            cc,
            app_hash: app,
            active_checkpoints,
            live_guide,
            local_courses,
            public_courses,
            pending_sync_count: self.persisted.pending_runs.len(),
            pending_for_app_count,
            synced_count: self.persisted.synced_count,
            last_sync_ms: self.persisted.last_sync_ms,
            last_sync_error: self.last_sync_error.clone(),
        }
    }
}

/// Synchronizes public courses (`GET /nav/trials`) and pending local runs (`POST /nav/trials`)
/// under [`NavSyncPolicy::default()`].
pub async fn sync_nav_trials_store<B: EvalBackend + ?Sized>(
    store: &std::sync::Mutex<NavTrialStore>,
    backend: &B,
    active_cc: Option<&str>,
    now_ms: i64,
) -> NavSyncReport {
    sync_nav_trials_store_with_policy(store, backend, active_cc, now_ms, NavSyncPolicy::default()).await
}

/// Synchronizes navigation trials while enforcing explicit cloud-upload and public ghost-fetch policy.
pub async fn sync_nav_trials_store_with_policy<B: EvalBackend + ?Sized>(
    store: &std::sync::Mutex<NavTrialStore>,
    backend: &B,
    active_cc: Option<&str>,
    now_ms: i64,
    policy: NavSyncPolicy,
) -> NavSyncReport {
    let mut report = NavSyncReport::default();
    let signed_in = !backend.session().is_anonymous();

    let mut apps_to_refresh: Vec<String> = Vec::new();
    if let Some(cc) = active_cc.and_then(canonical_cc_key) {
        if let Some(app) = app_hash(&cc) {
            apps_to_refresh.push(app);
        }
    }

    // 1. Upload queued runs ONLY when explicitly permitted by policy AND signed in.
    if policy.allow_cloud_upload && signed_in {
        loop {
            let batch: Vec<(usize, Run)> = {
                let guard = store.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .persisted
                    .pending_runs
                    .iter()
                    .take(MAX_COURSES)
                    .enumerate()
                    .map(|(i, p)| (i, p.run.clone()))
                    .collect()
            };
            if batch.is_empty() {
                break;
            }
            let runs: Vec<Run> = batch.iter().map(|(_, r)| r.clone()).collect();
            let req = NavTrialsPostRequest { runs };
            match backend.nav_trials_post(&req).await {
                Ok(resp) => {
                    let count = batch.len().min(resp.results.len());
                    let mut remove_indices = Vec::new();
                    let mut uploaded_now = 0usize;
                    let mut rejected_now = 0usize;
                    for (idx, res) in batch.iter().zip(resp.results.iter()).take(count) {
                        match res.status.as_str() {
                            "stored" | "repeat" | "replaced" => {
                                remove_indices.push(idx.0);
                                uploaded_now += 1;
                                if !apps_to_refresh.contains(&idx.1.app) {
                                    apps_to_refresh.push(idx.1.app.clone());
                                }
                            }
                            "expired" | "invalid" => {
                                remove_indices.push(idx.0);
                                rejected_now += 1;
                            }
                            _ => {}
                        }
                    }
                    report.uploaded += uploaded_now;
                    report.rejected += rejected_now;
                    if remove_indices.is_empty() {
                        break;
                    }
                    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
                    for i in remove_indices.into_iter().rev() {
                        if i < guard.persisted.pending_runs.len() {
                            guard.persisted.pending_runs.remove(i);
                        }
                    }
                    guard.persisted.synced_count += uploaded_now as u64;
                    guard.persisted.last_sync_ms = Some(now_ms);
                    guard.last_sync_error = None;
                    let _ = guard.save();
                }
                Err(AppError::Offline(msg)) => {
                    report.offline = true;
                    report.error = Some(msg.clone());
                    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
                    guard.last_sync_error = Some(msg);
                    break;
                }
                Err(AppError::Server { status: 401, message }) => {
                    report.auth_required = true;
                    report.error = Some(message.clone());
                    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
                    guard.last_sync_error = Some(message);
                    break;
                }
                Err(e) => {
                    let msg = e.to_string();
                    report.error = Some(msg.clone());
                    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
                    guard.last_sync_error = Some(msg);
                    break;
                }
            }
        }
    }

    // 2. Fetch GET /nav/trials?app=... when public ghost fetch OR consented signed-in sync is enabled.
    let allow_get = policy.allow_public_fetch || (signed_in && policy.allow_cloud_upload);
    if allow_get {
        for app in apps_to_refresh {
            match backend.nav_trials_get(&app).await {
                Ok(resp) => {
                    report.fetched_public += resp.others.len();
                    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
                    guard.apply_remote_get(&app, resp, now_ms);
                    guard.last_sync_error = None;
                    if signed_in {
                        guard.persisted.last_sync_ms = Some(now_ms);
                    }
                    let _ = guard.save();
                }
                Err(AppError::Offline(msg)) => {
                    report.offline = true;
                    if report.error.is_none() {
                        report.error = Some(msg);
                    }
                }
                Err(e) => {
                    if report.error.is_none() {
                        report.error = Some(e.to_string());
                    }
                }
            }
        }
    }

    report.remaining_pending = store.lock().unwrap_or_else(|e| e.into_inner()).pending_count();
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{
        NavTrialMineCourse, NavTrialRunResult, NavTrialsGetResponse, NavTrialsPostRequest, NavTrialsPostResponse, SaveRequest, SaveResponse,
        SearchRequest, SearchResponse, Session, StatusResponse,
    };
    use async_trait::async_trait;
    use premium_discount_nav::UniversalChoiceBook;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    struct MockNavServer {
        session: std::sync::RwLock<Session>,
        offline: AtomicBool,
        uploaded: Mutex<Vec<Run>>,
        public_courses: Mutex<Vec<PublicCourse>>,
    }

    impl MockNavServer {
        fn new() -> Self {
            Self {
                session: std::sync::RwLock::new(Session::anonymous()),
                offline: AtomicBool::new(false),
                uploaded: Mutex::new(Vec::new()),
                public_courses: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl EvalBackend for MockNavServer {
        async fn save(&self, _: &SaveRequest) -> Result<SaveResponse, AppError> {
            unimplemented!()
        }
        async fn search(&self, _: &SearchRequest) -> Result<SearchResponse, AppError> {
            unimplemented!()
        }
        async fn status(&self, _: &str) -> Result<StatusResponse, AppError> {
            unimplemented!()
        }
        fn set_session(&self, session: Session) {
            *self.session.write().unwrap() = session;
        }
        fn session(&self) -> Session {
            self.session.read().unwrap().clone()
        }
        async fn nav_trials_get(&self, app_hash: &str) -> Result<NavTrialsGetResponse, AppError> {
            if self.offline.load(Ordering::SeqCst) {
                return Err(AppError::Offline("offline".into()));
            }
            let signed_in = !self.session().is_anonymous();
            Ok(NavTrialsGetResponse {
                app: app_hash.to_string(),
                account: signed_in.then(|| "session".into()),
                mine: signed_in.then(|| Vec::<NavTrialMineCourse>::new()),
                others: self.public_courses.lock().unwrap().clone(),
                policy: None,
            })
        }
        async fn nav_trials_post(&self, req: &NavTrialsPostRequest) -> Result<NavTrialsPostResponse, AppError> {
            if self.offline.load(Ordering::SeqCst) {
                return Err(AppError::Offline("offline".into()));
            }
            if self.session().is_anonymous() {
                return Err(AppError::Server { status: 401, message: "sign in".into() });
            }
            self.uploaded.lock().unwrap().extend(req.runs.clone());
            let results = req
                .runs
                .iter()
                .map(|r| NavTrialRunResult {
                    course: Some(r.course.clone()),
                    status: "stored".into(),
                    error: None,
                })
                .collect();
            Ok(NavTrialsPostResponse { account: "session".into(), results })
        }
    }

    fn temp_store_path(tag: &str) -> PathBuf {
        let dir = crate::local::test_support::temp_dir(&format!("nav-trials-{tag}"));
        dir.join("nav_trials_v1.json")
    }

    #[tokio::test]
    async fn login_free_checkpoints_and_courses_persist_locally_then_sync_on_login() {
        let path = temp_store_path("sync");
        let dir = path.parent().unwrap().to_path_buf();
        let store = Arc::new(std::sync::Mutex::new(NavTrialStore::open(&path)));
        let backend = Arc::new(MockNavServer::new());

        let base_day_ms = 1_780_000_000_000i64;
        {
            let mut s = store.lock().unwrap();
            let a = s.record_action("shop.example", StepKind::Page, "https://shop.example/", "홈", None, false, base_day_ms, &[]);
            assert!(a.is_some());
            let b = s.record_action("shop.example", StepKind::Page, "https://shop.example/cart", "장바구니", None, true, base_day_ms + 2_500, &[]);
            assert!(b.is_some());
            let done = s.finish_course("shop.example", Some(MarkType::Premium), base_day_ms + 4_000, None).unwrap();
            assert_eq!(done.step_count, 2);
            assert_eq!(done.pending_sync_count, 1);
        }

        // 1. Offline / logged out sync: fetches nothing when offline or only public when online, keeps pending queue
        let anon_sync = sync_nav_trials_store(&store, backend.as_ref(), Some("shop.example"), base_day_ms + 5_000).await;
        assert_eq!(anon_sync.uploaded, 0);
        assert_eq!(anon_sync.remaining_pending, 1, "logged-out run stays queued locally");
        assert!(backend.uploaded.lock().unwrap().is_empty());

        // Reopen from disk — local course & pending queue survive restart without login
        drop(store);
        let reopened = Arc::new(std::sync::Mutex::new(NavTrialStore::open(&path)));
        {
            let snap = reopened.lock().unwrap().snapshot("shop.example", base_day_ms + 6_000);
            assert_eq!(snap.local_courses.len(), 1);
            assert_eq!(snap.pending_sync_count, 1);
        }

        // 2. User logs in -> pending course syncs to cloud automatically
        backend.set_session(Session { hash: "ab".repeat(20), token: "cd".repeat(32) });
        let signed_sync = sync_nav_trials_store(&reopened, backend.as_ref(), Some("shop.example"), base_day_ms + 7_000).await;
        assert_eq!(signed_sync.uploaded, 1);
        assert_eq!(signed_sync.remaining_pending, 0);
        assert_eq!(backend.uploaded.lock().unwrap().len(), 1);
        let snap = reopened.lock().unwrap().snapshot("shop.example", base_day_ms + 8_000);
        assert_eq!(snap.synced_count, 1);
        assert_eq!(snap.pending_sync_count, 0);

        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn privacy_lock_purges_recent_active_checkpoints() {
        let path = temp_store_path("purge");
        let dir = path.parent().unwrap().to_path_buf();
        let mut s = NavTrialStore::open(&path);
        let t0 = 1_780_000_000_000i64;
        s.record_action("chrome.exe", StepKind::Page, "https://bank.example/a", "a", None, false, t0, &[]);
        s.record_action("chrome.exe", StepKind::Page, "https://bank.example/b", "b", None, false, t0 + 10_000, &[]);
        assert!(s.purge_recent_on_privacy_lock(t0 + 12_000, 5_000));
        let snap = s.snapshot("chrome.exe", t0 + 12_000);
        assert_eq!(snap.active_checkpoints.len(), 1, "last 5s purged, older preserved");
        // Label "b" recorded inside the 5s window was staged in memory only and wiped.
        assert!(!s.persisted.labels.values().any(|l| l == "b"));
        // Label "a" recorded >= 5s before t0 + 10_000 matured when action b arrived!
        assert!(s.persisted.labels.values().any(|l| l == "a"));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn exit_flush_and_orphan_gc_and_retro_course_purge() {
        let path = temp_store_path("exit-gc");
        let dir = path.parent().unwrap().to_path_buf();
        let mut s = NavTrialStore::open(&path);
        let t0 = 1_780_000_000_000i64;
        s.record_action("app.example", StepKind::Page, "https://app.example/home", "첫단계", None, false, t0, &[]);
        s.record_action("app.example", StepKind::Page, "https://app.example/cart", "둘째단계", None, true, t0 + 2_000, &[]);
        // Finish on exit commits >= 2 checkpoint course atomically.
        assert_eq!(s.finish_all_active_on_exit(t0 + 2_500), 1);
        assert_eq!(s.pending_count(), 1);
        // Retroactive privacy lock inside 5s window evicts recently finished course (< 2 safe prefix cps).
        assert!(s.purge_recent_on_privacy_lock(t0 + 3_000, 5_000));
        assert_eq!(s.pending_count(), 0);
        assert_eq!(s.snapshot("app.example", t0 + 3_000).local_courses.len(), 0);
        assert!(s.persisted.labels.is_empty(), "orphan labels removed after course eviction");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn consent_policy_blocks_upload_until_enabled() {
        let path = temp_store_path("policy");
        let dir = path.parent().unwrap().to_path_buf();
        let store = Arc::new(std::sync::Mutex::new(NavTrialStore::open(&path)));
        let backend = Arc::new(MockNavServer::new());
        backend.set_session(Session { hash: "ab".repeat(20), token: "cd".repeat(32) });
        let t0 = 1_780_000_000_000i64;
        {
            let mut s = store.lock().unwrap();
            s.record_action("shop.example", StepKind::Page, "https://shop.example/", "홈", None, false, t0, &[]);
            s.record_action("shop.example", StepKind::Page, "https://shop.example/pay", "결제", None, true, t0 + 1_500, &[]);
            s.finish_course("shop.example", None, t0 + 2_000, None).unwrap();
        }
        let blocked = sync_nav_trials_store_with_policy(
            &store,
            backend.as_ref(),
            Some("shop.example"),
            t0 + 3_000,
            NavSyncPolicy::local_only(),
        )
        .await;
        assert_eq!(blocked.uploaded, 0);
        assert!(backend.uploaded.lock().unwrap().is_empty());
        assert_eq!(blocked.remaining_pending, 1);

        let allowed = sync_nav_trials_store_with_policy(
            &store,
            backend.as_ref(),
            Some("shop.example"),
            t0 + 4_000,
            NavSyncPolicy::default(),
        )
        .await;
        assert_eq!(allowed.uploaded, 1);
        assert_eq!(allowed.remaining_pending, 0);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn sample_choice(slot: u8, tier: Tier, origin: ChoiceOrigin) -> ForkChoice {
        ForkChoice {
            slot,
            step: StepRef {
                kind: StepKind::Element,
                hash: format!("0x{:040x}", slot as usize + 0xabc),
                gesture: None,
            },
            course: Some(format!("0x{:040x}", slot as usize + 0xdef)),
            course_start_cp: Some(format!("0x{:040x}", slot as usize + 0x123)),
            tier,
            primary_origin: origin.clone(),
            merged_origins: vec![origin],
            interaction_traits: PROTECTED_ACCESSIBLE_TRAITS | TRAIT_LOW_DENSITY_CALM,
            friction_trap: false,
            commit_guard: false,
        }
    }

    #[test]
    fn fork_copy_is_safe_across_168_combinations() {
        let tiers = [Tier::Premium, Tier::Neutral, Tier::Discount, Tier::Unrated];
        let origins = [
            ChoiceOrigin::MyPinned,
            ChoiceOrigin::MyHabit,
            ChoiceOrigin::PublicBest,
            ChoiceOrigin::AccessibleQuotaD,
            ChoiceOrigin::AccessibleFadedRecall,
            ChoiceOrigin::ShortcutUpgrade { saved_ms: 4_500 },
            ChoiceOrigin::ColdStartExplore { bank_page: 0 },
        ];
        let locator = LocalLocator {
            kind: StepKind::Element,
            role: "결제 버튼".into(),
            automation_id: Some("pay".into()),
            selector_template: Some("button#pay".into()),
            norm_rect: Some([0.1, 0.2, 0.3, 0.4]),
            virtualized_hint: false,
            committed_hint: false,
        };
        let mut checked = 0;
        for tier in tiers {
            for origin in &origins {
                for grounding in 0..3 {
                    for calm in [false, true] {
                        let mut choice = sample_choice(1, tier, origin.clone());
                        choice.commit_guard = true;
                        choice.friction_trap = true;
                        let binding = LiveForkBinding {
                            step_id: checkpoint_id(&choice.step).unwrap(),
                            label: "결제 계속".into(),
                            role: "button".into(),
                            screen_rect: Some([1, 2, 3, 4]),
                            needs_pre_scroll: false,
                            anchor_healed: false,
                            adjacent_destructive: false,
                        };
                        let view = match grounding {
                            0 => fork_choice_view(&choice, Some(&binding), None, calm, 35_000),
                            1 => fork_choice_view(&choice, None, Some(&locator), calm, 35_000),
                            _ => fork_choice_view(&choice, None, None, calm, 35_000),
                        };
                        let all_text = format!("{} {}", view.tts_preview, view.origin_badges.join(" "));
                        assert!(!contains_hex_hash(&all_text), "{all_text}");
                        assert!(!all_text.contains("0x"), "{all_text}");
                        for term in CITIZEN_FORBIDDEN_TERMS_16 {
                            assert!(
                                !all_text.to_lowercase().contains(&term.to_lowercase()),
                                "금지어 {term}: {all_text}"
                            );
                        }
                        assert!(!all_text.contains("빠름") && !all_text.contains("느림"), "{all_text}");
                        if tier == Tier::Unrated {
                            assert!(view.tts_preview.contains("[주행 기록-판정전]"), "{}", view.tts_preview);
                            assert!(!all_text.contains("추천"), "{all_text}");
                        }
                        if grounding == 2 {
                            assert!(!view.armable);
                            assert_eq!(view.grounding, GroundingState::UnboundGhostHint);
                            assert_eq!(view.display_label, "현재 화면 밖 이동 단계");
                        } else {
                            assert!(view.armable);
                        }
                        if grounding == 1 {
                            assert_eq!(view.grounding, GroundingState::OffscreenLocatable);
                            assert!(view.needs_realize_or_scroll);
                        }
                        assert!(view.accessible_verified);
                        assert!(view.calm_verified);
                        assert_eq!(view.accept_window_ms, 35_000);
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 4 * 7 * 3 * 2);
    }

    #[test]
    fn locator_matures_after_five_seconds_and_wipe_clears_buffers() {
        let path = temp_store_path("locator-mature");
        let mut store = NavTrialStore::open(&path);
        let locator = LocalLocator {
            kind: StepKind::Element,
            role: "secret".into(),
            automation_id: Some("auto-secret".into()),
            selector_template: Some("div#secret".into()),
            norm_rect: Some([0.1, 0.2, 0.3, 0.4]),
            virtualized_hint: true,
            committed_hint: true,
        };
        store.stage_locator("0xstep".into(), locator.clone(), 10_000);
        // 같은 로케이터를 다시 관측해도 숙성 타이머를 리셋하지 않는다.
        store.stage_locator("0xstep".into(), locator, 12_000);
        assert!(store.locator("0xstep").is_none());
        assert_eq!(store.promote_matured_locators(14_999), 0);
        assert_eq!(store.promote_matured_locators(15_000), 1);
        assert!(store.locator("0xstep").is_some());

        let mut wiped = LocalLocator {
            kind: StepKind::Element,
            role: "secret".into(),
            automation_id: Some("auto-secret".into()),
            selector_template: Some("div#secret".into()),
            norm_rect: Some([0.1, 0.2, 0.3, 0.4]),
            virtualized_hint: true,
            committed_hint: true,
        };
        wiped.wipe();
        assert!(wiped.role.is_empty());
        assert!(wiped.automation_id.is_none());
        assert!(wiped.selector_template.is_none());
        assert_eq!(wiped.norm_rect, Some([0.0; 4]));
        assert!(!wiped.virtualized_hint && !wiped.committed_hint);

        store.stage_locator("0xrecent".into(), wiped, 20_000);
        assert!(store.purge_staged_locators(20_500, 5_000));
        assert_eq!(store.promote_matured_locators(30_000), 0, "파기된 로케이터는 승격되지 않는다");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn arm_lease_lifecycle_validates_seq_expiry_and_commit_guard() {
        let path = temp_store_path("arm-lease");
        let mut store = NavTrialStore::open(&path);
        let mut choice = sample_choice(1, Tier::Premium, ChoiceOrigin::PublicBest);
        choice.commit_guard = true;
        store.set_fork_choices(vec![choice]);
        let lease = store.arm_choice(1, 7, [1, 2, 3, 4], true, 1_000, 500).unwrap();
        assert_eq!(lease.arm_seq, 1);
        assert_eq!(lease.expires_at_ms, 1_500);
        assert!(lease.commit_guard && lease.adjacent_destructive);
        assert!(store.arm_choice(9, 7, [0; 4], false, 1_000, 500).is_err());
        assert!(store.take_arm_for_execute(999, 1_100).is_err());
        let taken = store.take_arm_for_execute(1, 1_100).unwrap();
        assert_eq!(taken.step_id, lease.step_id);
        assert!(store.active_arm().is_none());
        assert!(store.take_arm_for_execute(1, 1_100).is_err());

        let lease = store.arm_choice(1, 7, [0; 4], false, 2_000, 100).unwrap();
        assert!(store.take_arm_for_execute(lease.arm_seq, 2_101).is_err(), "만료된 Lease 거부");
        assert!(store.active_arm().is_none());

        store.arm_choice(1, 7, [0; 4], false, 3_000, 1_000).unwrap();
        assert!(store.cancel_arm());
        assert!(!store.cancel_arm());

        // 클릭 통과 직접 클릭도 같은 Lease 로 소비한다 (coach_lit=true 귀속용)
        let lease = store.arm_choice(1, 7, [0; 4], false, 4_000, 1_000).unwrap();
        assert!(store.take_arm_for_pass_through("0xother", 4_100).is_none());
        let direct = store.take_arm_for_pass_through(&lease.step_id, 4_100).unwrap();
        assert_eq!(direct.arm_seq, lease.arm_seq);
        assert!(store.active_arm().is_none());

        // 좌표 기반 클릭 통과 귀속: 사각형 밖은 무시, 안은 코칭 풀로 소비
        let lease = store.arm_choice(1, 7, [100, 200, 50, 30], false, 5_000, 1_000).unwrap();
        assert!(store.consume_pass_through(10, 10, 5_100).is_none());
        let hit = store.consume_pass_through(120, 210, 5_100).unwrap();
        assert_eq!(hit.arm_seq, lease.arm_seq);
        assert!(store.active_arm().is_none());
        assert!(!store.coaching_book().coach_entries.is_empty());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn fork_ghost_pin_updates_only_same_start_course() {
        let path = temp_store_path("ghost-pin");
        let mut store = NavTrialStore::open(&path);
        let t0 = 1_000;
        store
            .record_action("shop.example", StepKind::Screen, "start", "시작", None, false, t0, &[])
            .unwrap();
        store
            .record_action("shop.example", StepKind::Region, "next", "다음", None, false, t0 + 100, &[])
            .unwrap();
        let app = premium_discount_nav::app_hash("shop.example").unwrap();
        let start_cp = {
            let trace = store.active.get(&app).unwrap();
            let cp = &trace.checkpoints[0];
            checkpoint_id(&StepRef {
                kind: cp.kind,
                hash: cp.hash.clone(),
                gesture: cp.gesture,
            })
            .unwrap()
        };
        store.active.get_mut(&app).unwrap().tracked_ghost = Some("0xold".into());
        let decision = store
            .apply_fork_ghost_pin("shop.example", Some("0xnew"), Some(&start_cp))
            .unwrap();
        assert_eq!(decision, ForkGhostPin::Replace("0xnew".into()));
        assert_eq!(store.active.get(&app).unwrap().tracked_ghost.as_deref(), Some("0xnew"));

        let decision = store
            .apply_fork_ghost_pin("shop.example", Some("0xmid"), Some("0xother"))
            .unwrap();
        assert_eq!(decision, ForkGhostPin::Keep);
        assert_eq!(store.active.get(&app).unwrap().tracked_ghost.as_deref(), Some("0xnew"));

        // 다음 체크포인트가 기록돼도 명시 핀은 자동 갱신으로 덮이지 않는다 (CN-08)
        store
            .record_action("shop.example", StepKind::Region, "third", "세번째", None, false, t0 + 200, &[])
            .unwrap();
        assert_eq!(store.active.get(&app).unwrap().tracked_ghost.as_deref(), Some("0xnew"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn pass_through_execution_is_recorded_only_in_the_coaching_pool() {
        let path = temp_store_path("coach-pool");
        let mut store = NavTrialStore::open(&path);
        let mut choice = sample_choice(1, Tier::Premium, ChoiceOrigin::PublicBest);
        choice.commit_guard = false;
        store.set_fork_choices(vec![choice]);
        let lease = store.arm_choice(1, 1, [0; 4], false, 1_000, 1_000).unwrap();
        let direct = store.take_arm_for_pass_through(&lease.step_id, 1_100).unwrap();
        let mut book = UniversalChoiceBook::default();
        let visible = [direct.step_id.as_str(), "0xother"];
        assert!(book.observe_pick_with_coaching(&direct.step_id, &visible, false, true));
        assert!(book.entries.is_empty(), "자발적 탐색 풀은 오염되지 않는다");
        assert!(book.coach_entries.contains_key(&direct.step_id));
        assert!((book.effective_credit(true) - 0.35).abs() < 1e-9);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn fork_views_bind_live_locator_and_unbound_ghost_hint() {
        let path = temp_store_path("fork-views");
        let mut store = NavTrialStore::open(&path);
        let live_choice = sample_choice(1, Tier::Premium, ChoiceOrigin::PublicBest);
        let off_choice = sample_choice(2, Tier::Neutral, ChoiceOrigin::MyHabit);
        let ghost_choice = sample_choice(3, Tier::Unrated, ChoiceOrigin::PublicBest);
        let live_id = checkpoint_id(&live_choice.step).unwrap();
        let off_id = checkpoint_id(&off_choice.step).unwrap();
        let locator = LocalLocator {
            kind: StepKind::Element,
            role: "스크롤 아래 버튼".into(),
            automation_id: None,
            selector_template: None,
            norm_rect: None,
            virtualized_hint: false,
            committed_hint: false,
        };
        store.persisted.locators.insert(off_id.clone(), locator);
        let mut bindings = BTreeMap::new();
        bindings.insert(
            live_id,
            LiveForkBinding {
                step_id: checkpoint_id(&live_choice.step).unwrap(),
                label: "지금 실행".into(),
                role: "button".into(),
                screen_rect: Some([10, 20, 30, 40]),
                needs_pre_scroll: false,
                anchor_healed: true,
                adjacent_destructive: true,
            },
        );
        let views = store.fork_choice_views(&[live_choice, off_choice, ghost_choice], &bindings, true, 35_000);
        assert_eq!(views[0].grounding, GroundingState::LiveBound);
        assert_eq!(views[0].display_label, "지금 실행");
        assert!(views[0].anchor_healed);
        assert!(views[0].adjacent_destructive);
        assert_eq!(views[0].screen_rect, Some([10, 20, 30, 40]));
        assert_eq!(views[1].grounding, GroundingState::OffscreenLocatable);
        assert!(views[1].display_label.contains("스크롤 이동 포함"));
        assert_eq!(views[2].grounding, GroundingState::UnboundGhostHint);
        assert!(!views[2].armable);
        assert!(!views[2].display_label.contains("0x"));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn persisted_locators_and_pins_are_backward_compatible() {
        let mut persisted = NavTrialPersisted::default();
        persisted.locators.insert(
            "0xstep".into(),
            LocalLocator {
                kind: StepKind::Element,
                role: "r".into(),
                automation_id: None,
                selector_template: None,
                norm_rect: None,
                virtualized_hint: false,
                committed_hint: false,
            },
        );
        persisted
            .pinned_courses
            .entry("0xapp".into())
            .or_default()
            .insert("0xcourse".into());
        let json = serde_json::to_string(&persisted).unwrap();
        let back: NavTrialPersisted = serde_json::from_str(&json).unwrap();
        assert_eq!(back.locators, persisted.locators);
        assert_eq!(back.pinned_courses, persisted.pinned_courses);

        // 예전 파일에는 두 필드가 없다 → 기본값으로 즉시 로드
        let legacy: NavTrialPersisted = serde_json::from_str("{}").unwrap();
        assert!(legacy.locators.is_empty());
        assert!(legacy.pinned_courses.is_empty());
    }
}
