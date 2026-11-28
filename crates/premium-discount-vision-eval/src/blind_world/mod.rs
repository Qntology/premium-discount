//! 시각장애인 헤드리스 브라우징 하네스 (`contracts/blind_nav_v1.json`).
//!
//! 정안인 페이스메이커 코스(PM-P1 ~ PM-P8)를 BN 시나리오에 깔고, 시각장애인 페르소나가 비시각 관측([`observe::BlindObservation`])
//! 만으로 그 위를 달린다. 판정은 premium-discount 엔진이 하고, 판정마다 `ZenaSdsV1` 원장 한 줄([`trace`])을 남긴다.
//! 이 크레이트는 평가 전용이라 배포 앱(premium-discount-app) 크기는 늘지 않는다. 진단 분할(`diag`, 시드 20260501)만 돈다.

pub mod course;
pub mod observe;
pub mod persona;
pub mod rng;
pub mod suite;
pub mod trace;
pub mod wave_a;

pub use suite::{contract, run_cases, BlindNavReport, CaseOutcome, Check};

/// 지금 있는 모든 묶음을 돌린다 (`segment` 마다 `*_plan` · `*_results` · `*_sds_trace.jsonl`)
pub fn run_blind_nav_suite(split: &str, out_dir: Option<&std::path::Path>) -> anyhow::Result<BlindNavReport> {
    run_cases(split, wave_a::RUNNERS, out_dir, "blind_nav_wave_a")
}
