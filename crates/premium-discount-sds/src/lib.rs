//! # premium-discount-sds
//!
//! Score Dynamics (SDS, 상대 가치 판정): 고정 임계값 대신 스코프마다 적응하는 통계로 "이 점수가 *여기서* 드문가"를 본다.
//! Qntology/logis-center(`commerce/src-tauri/src/utils/score_dynamics.rs` 와 `ai_utils.rs` 의 배정 도구)에서 옮겨 온
//! raon-zena 의 `zena-sds` 를 이 crate 로 합쳤다(2026-11-17). raon-zena 의 `zena-sds` 는 이 crate 를 다시 내보낸다.
//!
//! * [`moments`] – 합치고 뺄 수 있는 평균 · 분산 [`Moments`] (모집단 · 표본)와 스코프 백오프 [`backoff`].
//!   premium-discount-nav 의 마찰 기준선이 쓴다.
//! * [`scope`]  – [`Scope`] `{ track, primary, secondary }`, 세 키와 트랙마다의 [`MinObs`].
//! * [`stats`]  – 합칠 수 있는 통계: [`Welford`] (μ, σ, n + 최근 값 고리, `drift_z`), 점수 목록의 [`decay_shape`],
//!   혼동 장부([`ConfusionStat`]), 거절 수([`RejectStat`]), [`ScopeStat`].
//! * [`ledger`] – [`Ledger`]: 저장된 바탕 + 이번 실행의 관측(프로세스마다 실행 파일 하나), secondary → primary →
//!   global → unscoped 백오프 읽기, 혼동 동점 깨기, 전이 사전확률.
//! * [`matrix`] – 이중 센터링과 마진 순 1:1 배정(동점 모양은 부르는 쪽이 정함).
//! * [`knots`]  – 단조 구간 선형 보정표와 그 역변환: 보정 눈금의 문턱을 원시 점수에 그대로 쓰게 한다.
//! * [`language`] – 질문의 벡터에서 언어의 몫을 덜어, 어느 언어의 글이든 뜻으로 찾게 한다.
//! * [`dimension`] · [`route`] – L0 차원 게이트(확정 · 프로브 1회 · 전환 시 면책과 핵심 맥락 이관)와 왕복 루프의
//!   연산자 5개 · 해결 구도 5개 라우팅, 루프 위반 검사.
//! * [`mechanics`] · [`degeneracy`] · [`chain`] – 보호 탐색 면책과 속도비 정규화, 서브프레임 반감기 · 시정수별 원인
//!   분리 · 루프 클로저 동점 거부, 조건부 연쇄의 최초 원인 계층.
//!
//! 전역 상태가 없다: [`Ledger`] 는 평범한 값(`Send + Sync`)이고, 함께 쓰려면 `Mutex` / `RwLock` 뒤에 둔다.
//! 표본이 모자라면 판정하지 않는다 — 단계가 [`MinObs`] 를 채우기 전에는 읽기가 모두 `None` 이다.

#[cfg(feature = "audit")]
pub mod audit;
pub mod chain;
pub mod consensus;
pub mod csls;
pub mod cross_domain;
pub mod degeneracy;
pub mod det_math;
pub mod dimension;
pub mod faceted;
pub mod geometry;
pub mod knots;
pub mod knots_f64;
pub mod language;
pub mod lapjv;
pub mod ledger;
pub mod matrix;
pub mod mechanics;
pub mod moments;
pub mod perforate;
pub mod place;
pub mod pool;
pub mod ring_moments;
pub mod route;
pub mod scope;
pub mod signal;
pub mod stats;
pub mod team_drift;
pub mod team_ess;
pub mod temporal;

mod persist;

pub use csls::{compute_gallery_rt, csls_score, QbBankAffineStats, QbNormStats};
pub use lapjv::{lapjv_exclusive_assign, lapjv_max, LapJvResult};
pub use ledger::{Band, Ledger, Level};
pub use ring_moments::RingMomentTracker;
pub use team_ess::{
    adaptive_team_quorum, eb_shrinkage, ising_saturated_ess, ising_saturated_ess_and_weights,
    nav_recipe_track_key, nnls_vote_weights, psd_project_corr,
    tally_ess_debiased_team_choices, BocpdRunLength, EpochCommittedTeamDrift,
    EpochPolarityBocpdTracker, MonotonePolarityCell, TeamChoiceBallot, TeamDriftDecision,
    BOCPD_BASE_HALF_LIFE_DAYS, BOCPD_CP_GAIN, BOCPD_MAX_RUN, BOCPD_MIN_HALF_LIFE_DAYS, EB_TAU0,
    ESS_WINS_MIN, ISING_LAMBDA,
};
pub use matrix::{
    bank_neutral_key_matrix, bank_neutral_key_matrix_spherical,
    bank_neutral_key_matrix_spherical_with_prejudice, bank_neutral_key_matrix_with_prejudice,
    AssignDiag, TieKind,
};
pub use moments::{backoff, Moments};
pub use place::{open_rivals, place, place_by_scores, place_scores};
pub use premium_discount_schema::N2sfGrade;
pub use scope::{team_fate, MinObs, RunRetire, Scope, TeamFate, WriteMode};
pub use stats::{
    adaptive_half_life_ms, bank_internal_cohesion, decay_shape, gumbel_expected_max_keff,
    spherical_beta_expected_max, spherical_beta_expected_max_keff, tie_verdict, CalibrationStat,
    ConfusionStat, DecayShape, DecayStat, GateStat, RejectStat, ScopeStat, Welford,
    CALIBRATION_SHRINK_K, DRIFT_HALF_LIFE_GAMMA, DRIFT_HALF_LIFE_TRIGGER_Z,
    DRIFT_MIN_HALF_LIFE_MS,
};

/// 장부 · 실행 파일에 적는 세대 표시. 다른 recipe 의 파일은 합치지 않고 비켜 둔다. 기기에 쌓인 장부를 그대로 읽도록
/// `zena-sds` 때의 값을 그대로 쓴다.
pub const RECIPE: &str = "zena-sds-v1:welford+ring/run-files/backoff/confusion/transition";

/// 역사적 승자 쪽으로 동점을 깨는 최소 승률 (과반이면 정말 번갈아 이기는 쌍이 굳어 버린다).
pub const TIE_WIN_RATE: f32 = 0.65;

/// 동점이 역사적 승자 쪽으로 가려면, 그 승자가 상대보다 거절된 비율이 이만큼을 넘지 않아야 한다
/// ([`Ledger::learned_specificity`]).
pub const TIE_SPECIFICITY_SLACK: f32 = 0.15;
