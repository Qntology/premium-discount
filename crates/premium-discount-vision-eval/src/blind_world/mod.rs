//! 시각장애인 헤드리스 브라우징 하네스 (`contracts/blind_nav_v1.json`).
//!
//! 정안인 페이스메이커 코스(PM-P1 ~ PM-P8)를 BN 시나리오에 깔고, 시각장애인 페르소나가 비시각 관측([`observe::BlindObservation`])
//! 만으로 그 위를 달린다. 판정은 premium-discount 엔진이 하고, 판정마다 `ZenaSdsV1` 원장 한 줄([`trace`])을 남긴다.
//! 이 크레이트는 평가 전용이라 배포 앱(premium-discount-app) 크기는 늘지 않는다. 진단 분할(`diag`, 시드 20260501)만 돈다.

pub mod course;
pub mod kit;
pub mod observe;
pub mod persona;
pub mod rng;
pub mod suite;
pub mod trace;
pub mod wave_a;
pub mod wave_aa;
pub mod wave_ab;
pub mod wave_ac;
pub mod wave_p;
pub mod wave_q;
pub mod wave_r;
pub mod wave_s;
pub mod wave_t;
pub mod wave_u;
pub mod wave_v;
pub mod wave_w;
pub mod wave_x;
pub mod wave_y;
pub mod wave_z;

pub use suite::{contract, run_cases, BlindNavReport, CaseOutcome, Check};

/// 묶음 (구간 이름, 사례 실행기). 구간마다 `*_plan` · `*_results` · `*_sds_trace.jsonl` 을 쓴다
pub const WAVES: &[(&str, &[(&str, suite::Runner)])] = &[
    ("blind_nav_wave_a", wave_a::RUNNERS),
    ("blind_nav_wave_p", wave_p::RUNNERS),
    ("blind_nav_wave_q", wave_q::RUNNERS),
    ("blind_nav_wave_r", wave_r::RUNNERS),
    ("blind_nav_wave_s", wave_s::RUNNERS),
    ("blind_nav_wave_t", wave_t::RUNNERS),
    ("blind_nav_wave_u", wave_u::RUNNERS),
    ("blind_nav_wave_v", wave_v::RUNNERS),
    ("blind_nav_wave_w", wave_w::RUNNERS),
    ("blind_nav_wave_x", wave_x::RUNNERS),
    ("blind_nav_wave_y", wave_y::RUNNERS),
    ("blind_nav_wave_z", wave_z::RUNNERS),
    ("blind_nav_wave_aa", wave_aa::RUNNERS),
    ("blind_nav_wave_ab", wave_ab::RUNNERS),
    ("blind_nav_wave_ac", wave_ac::RUNNERS),
];

/// 지금 있는 모든 묶음을 돌려 하나의 보고로 합친다 (원장 줄 수 · 위반 수는 묶음마다 더한다)
pub fn run_blind_nav_suite(split: &str, out_dir: Option<&std::path::Path>) -> anyhow::Result<BlindNavReport> {
    let mut all: Option<BlindNavReport> = None;
    for (segment, runners) in WAVES {
        let rep = run_cases(split, runners, out_dir, segment)?;
        all = Some(match all {
            None => rep,
            Some(mut acc) => {
                acc.passed &= rep.passed;
                acc.sds_lines += rep.sds_lines;
                for (name, v) in rep.sds_violations {
                    *acc.sds_violations.entry(name).or_default() += v;
                }
                acc.cases.extend(rep.cases);
                acc
            }
        });
    }
    all.ok_or_else(|| anyhow::anyhow!("no blind_nav wave"))
}
