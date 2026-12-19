//! Multi-stage course trajectories (which checkpoints a run reached, in order, and where it first failed) and one gate
//! report format ([`GateReportV1`]) for every suite's final verdict.
//!
//! Model-free, `wasm32-unknown-unknown` clean, no scenario literals.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ranking::GateExit;

/// One run against its expected checkpoints
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryScore {
    pub expected: usize,
    /// Expected checkpoints reached in order (a greedy in-order match of `observed` against `expected`)
    pub reached: usize,
    /// Every expected checkpoint was reached in order
    pub completed: bool,
    /// Index of the first expected checkpoint not reached in order
    pub first_miss: Option<usize>,
    /// Observed checkpoints that are not the next expected one (detours, repeats)
    pub detours: usize,
    /// Bits of expected steps (first 16) that a fault was attributed to
    pub fault_mask: u16,
}

impl TrajectoryScore {
    pub fn completion_ratio(&self) -> f64 {
        if self.expected == 0 {
            1.0
        } else {
            self.reached as f64 / self.expected as f64
        }
    }
}

/// Scores one run: `expected` checkpoints in order, `observed` the checkpoints the run passed, `faulted[i]` whether
/// expected step `i` had a fault (friction, a folded cancel loop, …; shorter slices mean no fault).
pub fn score_trajectory(expected: &[&str], observed: &[&str], faulted: &[bool]) -> TrajectoryScore {
    let mut next = 0usize;
    let mut detours = 0usize;
    for o in observed {
        if next < expected.len() && *o == expected[next] {
            next += 1;
        } else {
            detours += 1;
        }
    }
    let fault_mask = faulted
        .iter()
        .take(16.min(expected.len()))
        .enumerate()
        .filter(|(_, f)| **f)
        .fold(0u16, |m, (i, _)| m | (1 << i));
    TrajectoryScore {
        expected: expected.len(),
        reached: next,
        completed: next == expected.len(),
        first_miss: (next < expected.len()).then_some(next),
        detours,
        fault_mask,
    }
}

/// Many runs together
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrajectorySummary {
    pub runs: usize,
    pub completion_rate: f64,
    pub mean_completion_ratio: f64,
    pub mean_detours: f64,
    /// How often each expected step (0..16) was the first miss
    pub first_miss_histogram: BTreeMap<usize, usize>,
    /// How often each expected step (0..16) carried a fault
    pub fault_histogram: BTreeMap<usize, usize>,
}

pub fn summarize_trajectories(scores: &[TrajectoryScore]) -> TrajectorySummary {
    let n = scores.len();
    if n == 0 {
        return TrajectorySummary::default();
    }
    let mut s = TrajectorySummary {
        runs: n,
        completion_rate: scores.iter().filter(|t| t.completed).count() as f64 / n as f64,
        mean_completion_ratio: scores.iter().map(TrajectoryScore::completion_ratio).sum::<f64>() / n as f64,
        mean_detours: scores.iter().map(|t| t.detours as f64).sum::<f64>() / n as f64,
        ..TrajectorySummary::default()
    };
    for t in scores {
        if let Some(i) = t.first_miss {
            *s.first_miss_histogram.entry(i).or_insert(0) += 1;
        }
        for bit in 0..16 {
            if t.fault_mask & (1 << bit) != 0 {
                *s.fault_histogram.entry(bit).or_insert(0) += 1;
            }
        }
    }
    s
}

/// 배턴 결함 게이트 (CN3-87). 상류 인계 결함 지수가 이 값 이상일 때만 하류 지연을 상류로 재귀속한다.
pub const BATON_DEFECT_GATE_Z: f64 = 1.5;
/// 1-Hop 경계 감쇠율 (CN2-53, CN3-87).
pub const BATON_HOP_DECAY: f64 = 0.85;
/// 상류 인계 스텝에 결함 비트를 부과하는 귀속 z 하한.
pub const UPSTREAM_FAULT_Z: f64 = 1.8;
/// 하류 실행 스텝에 결함 비트를 부과하는 고유 마찰 z 하한.
pub const DOWNSTREAM_FAULT_Z: f64 = 2.0;

/// 배턴 경계 시맨틱 샤플리 귀속 결과 (CN3-87).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatonAttribution {
    /// 상류 인계 스텝 결함 비트.
    pub upstream_fault: bool,
    /// 하류 실행 스텝 결함 비트.
    pub downstream_fault: bool,
    /// 상류로 재귀속된 z.
    pub upstream_attrib_z: f64,
    /// 하류 고유 마찰 z (상류 전이분 제거 후).
    pub downstream_intrinsic_z: f64,
    /// 상류 → 하류로 전이된 결함량.
    pub transferred_z: f64,
}

/// 배턴 무결성 신호 게이트 기반 단일 궤적 시맨틱 샤플리 귀속 (CN3-87).
///
/// 재실행 없이 배턴 인계 간선 `A → B` 에서 상류 결함(`z_baton`)을 하류 고유 마찰과 분해한다:
///
/// ```text
/// τ̂ = I(z_baton >= 1.5) · 0.85 · z_baton
/// z_B,intrinsic = z_B - τ̂
/// z_A,attrib   = max(z_A, I(z_B >= 2.0)·τ̂ + I(z_B < 2.0)·0.5·z_baton)
/// ```
///
/// `z_A,attrib >= 1.8` 이면 상류 인계 스텝에, `z_B,intrinsic >= 2.0` 이면 하류 실행 스텝에
/// 결함 비트를 부과한다. 상류 인계 불량으로 인한 하류 재시도 지연이 무고한 하류 작업자에게
/// 귀책되는 것을 막는다.
pub fn attribute_baton_shapley(z_baton: f64, z_upstream: f64, z_downstream: f64) -> BatonAttribution {
    let gate = z_baton >= BATON_DEFECT_GATE_Z;
    let transferred = if gate { BATON_HOP_DECAY * z_baton } else { 0.0 };
    let downstream_intrinsic = z_downstream - transferred;
    let downstream_extra = if z_downstream >= DOWNSTREAM_FAULT_Z {
        transferred
    } else {
        0.5 * z_baton
    };
    let upstream_attrib = z_upstream.max(if gate { downstream_extra } else { 0.0 });
    BatonAttribution {
        upstream_fault: upstream_attrib >= UPSTREAM_FAULT_Z,
        downstream_fault: downstream_intrinsic >= DOWNSTREAM_FAULT_Z,
        upstream_attrib_z: upstream_attrib,
        downstream_intrinsic_z: downstream_intrinsic,
        transferred_z: transferred,
    }
}

/// 3역할 이상 연쇄 인계(Role 0 → Role 1 → … → Role N)의 역위상 배턴 샤플리 전파 (CN3-87, D-05).
///
/// `baton_defects[i]` 는 간선 `i → i+1` 의 인계 결함 지수, `observed_z[i]` 는 역할 i 의 관측 지연
/// 지수다. 하류에서 상류 방향으로 각 간선에 [`attribute_baton_shapley`] 를 적용해, 상류 인계
/// 결함으로 설명되는 하류 지연을 상류로 재귀속하고 하류 고유 잔차를 남긴다. 이로써 상류 Role 0
/// 의 인계 불량과 하류 Role 2 의 독립 지연이 공존할 때 무고한 중간 Role 1 은 보호된다.
///
/// 반환은 `(역할별 귀속 z, fault_mask)`. `fault_mask` 비트 i 는 역할 i 가 상류 귀속
/// (`≥ UPSTREAM_FAULT_Z`) 또는 고유 잔차(`≥ DOWNSTREAM_FAULT_Z`)로 결함 판정되면 선다.
pub fn attribute_baton_chain(baton_defects: &[f64], observed_z: &[f64]) -> (Vec<f64>, u16) {
    let n = observed_z.len();
    let mut intrinsic = observed_z.to_vec();
    let mut charged = vec![0.0f64; n];
    for i in 0..n.saturating_sub(1) {
        let defect = baton_defects.get(i).copied().unwrap_or(0.0);
        let a = attribute_baton_shapley(defect, intrinsic[i], intrinsic[i + 1]);
        charged[i] = charged[i].max(a.upstream_attrib_z);
        intrinsic[i + 1] = a.downstream_intrinsic_z;
    }
    let sh_z: Vec<f64> = (0..n).map(|i| charged[i].max(intrinsic[i])).collect();
    let mut mask = 0u16;
    for i in 0..n.min(16) {
        if charged[i] >= UPSTREAM_FAULT_Z || intrinsic[i] >= DOWNSTREAM_FAULT_Z {
            mask |= 1u16 << i;
        }
    }
    (sh_z, mask)
}

/// 대칭 공동 작업(`evaluate_crew` 2인 공동 운반)의 샤플리 대칭성 공리: 동일 시맨틱 지지 항을
/// 동시에 수행한 `participants` 명에게 결함을 1/|T| 로 균등 배분한다 (CN2-80, CN3-87).
pub fn symmetric_cocarry_share(total_z: f64, participants: usize) -> f64 {
    if participants == 0 {
        0.0
    } else {
        total_z / participants as f64
    }
}

/// The schema tag of [`GateReportV1`]
pub const GATE_REPORT_SCHEMA: &str = "gate-report/1";

/// One check of a gate
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateCheck {
    pub name: String,
    pub passed: bool,
    /// A failed audit check (static hygiene, ledger integrity, tampering) is an audit error, not a regression
    #[serde(default)]
    pub audit: bool,
    #[serde(default)]
    pub value: Option<f64>,
    /// The pass line as written (`">= 0.95"`, `"== 0"`)
    #[serde(default)]
    pub limit: Option<String>,
}

/// One suite's gate verdict in one format: what ran (suite, split, pins), what it measured, each check and the exit
/// code (0 pass · 1 regressed · 2 audit error)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateReportV1 {
    pub schema: String,
    pub suite: String,
    pub split: String,
    #[serde(default)]
    pub pins: BTreeMap<String, String>,
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
    #[serde(default)]
    pub checks: Vec<GateCheck>,
    pub exit_code: i32,
}

impl GateReportV1 {
    pub fn new(suite: &str, split: &str) -> GateReportV1 {
        GateReportV1 {
            schema: GATE_REPORT_SCHEMA.to_string(),
            suite: suite.to_string(),
            split: split.to_string(),
            pins: BTreeMap::new(),
            metrics: BTreeMap::new(),
            checks: Vec::new(),
            exit_code: GateExit::Pass.code(),
        }
    }

    pub fn pin(&mut self, repo: &str, rev: &str) -> &mut Self {
        self.pins.insert(repo.to_string(), rev.to_string());
        self
    }

    pub fn metric(&mut self, name: &str, value: f64) -> &mut Self {
        self.metrics.insert(name.to_string(), value);
        self
    }

    /// Records a check and folds it into the exit code (an audit failure wins over a regression)
    pub fn check(&mut self, name: &str, passed: bool, value: Option<f64>, limit: Option<&str>) -> &mut Self {
        self.push(name, passed, false, value, limit)
    }

    /// Records an audit check (its failure is an audit error)
    pub fn audit(&mut self, name: &str, passed: bool, value: Option<f64>, limit: Option<&str>) -> &mut Self {
        self.push(name, passed, true, value, limit)
    }

    fn push(&mut self, name: &str, passed: bool, audit: bool, value: Option<f64>, limit: Option<&str>) -> &mut Self {
        self.checks.push(GateCheck { name: name.to_string(), passed, audit, value, limit: limit.map(str::to_string) });
        self.exit_code = self.exit().code();
        self
    }

    pub fn exit(&self) -> GateExit {
        if self.checks.iter().any(|c| !c.passed && c.audit) {
            GateExit::AuditError
        } else if self.checks.iter().any(|c| !c.passed) {
            GateExit::Regressed
        } else {
            GateExit::Pass
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trajectories_count_in_order_progress_detours_and_faults() {
        let expected = ["s", "a", "b", "goal"];
        let full = score_trajectory(&expected, &["s", "x", "a", "b", "b", "goal"], &[false, true]);
        assert!(full.completed && full.first_miss.is_none());
        assert_eq!((full.reached, full.detours, full.fault_mask), (4, 2, 0b10));
        let stuck = score_trajectory(&expected, &["s", "b", "a"], &[]);
        assert_eq!((stuck.reached, stuck.first_miss, stuck.completed), (2, Some(2), false), "b before a does not count");
        assert!((stuck.completion_ratio() - 0.5).abs() < 1e-12);
        let s = summarize_trajectories(&[full, stuck]);
        assert_eq!((s.runs, s.completion_rate), (2, 0.5));
        assert_eq!(s.first_miss_histogram.get(&2), Some(&1));
        assert_eq!(s.fault_histogram.get(&1), Some(&1));
        assert_eq!(summarize_trajectories(&[]).runs, 0);
    }

    /// CN3-87: 상류 인계 불량(z_baton=2.6) 직후 하류 +8.5s 지연(z_B≈2.9)에서
    /// 하류 비트 0 보호, 상류 비트 1 귀속.
    #[test]
    fn baton_shapley_charges_upstream_not_innocent_downstream() {
        let a = attribute_baton_shapley(2.6, 0.5, 2.9);
        assert!(a.upstream_fault, "상류 인계 결함 포착 (attrib_z={})", a.upstream_attrib_z);
        assert!(!a.downstream_fault, "무고한 하류 오귀책 차단 (intrinsic_z={})", a.downstream_intrinsic_z);
        assert!((a.transferred_z - 0.85 * 2.6).abs() < 1e-12);
        assert!(a.downstream_intrinsic_z < DOWNSTREAM_FAULT_Z);
        assert!(a.upstream_attrib_z >= UPSTREAM_FAULT_Z);
    }

    /// CN3-87: 게이트 미달(z_baton<1.5)이면 전이 없음. 하류 고유 과실은 그대로 하류 귀속.
    #[test]
    fn baton_shapley_below_gate_keeps_downstream_intrinsic_fault() {
        // 상류 인계는 양호(0.4), 하류 자체 과실(3.2).
        let a = attribute_baton_shapley(0.4, 0.2, 3.2);
        assert!(!a.upstream_fault);
        assert!(a.downstream_fault, "진성 하류 과실 포착");
        assert_eq!(a.transferred_z, 0.0);
        assert!((a.downstream_intrinsic_z - 3.2).abs() < 1e-12);
    }

    /// D-05: 3역할 연쇄 인계에서 상류 Role 0 결함 + 하류 Role 2 독립 지연 공존 시
    /// 무고한 중간 Role 1 보호 (fault_mask = 0b101).
    #[test]
    fn baton_chain_protects_innocent_middle_role() {
        // Role 0 인계 결함 2.6, Role 1 은 그 영향으로 지연, Role 2 는 독립 지연.
        let defects = [2.6, 0.0];
        let observed = [0.5, 2.9, 2.9];
        let (sh_z, mask) = attribute_baton_chain(&defects, &observed);
        assert_eq!(mask, 0b101, "Role 0·2 결함, Role 1 보호");
        assert!(sh_z[1] < DOWNSTREAM_FAULT_Z, "중간 Role 1 잔차 {}/{}", sh_z[1], DOWNSTREAM_FAULT_Z);
        assert!(sh_z[0] >= UPSTREAM_FAULT_Z, "상류 Role 0 귀속");
        assert!(sh_z[2] >= DOWNSTREAM_FAULT_Z, "하류 Role 2 독립 과실");
    }

    /// CN3-87: 대칭 공동 운반은 1/|T| 균등 배분 (샤플리 대칭성).
    #[test]
    fn symmetric_cocarry_splits_equally() {
        assert!((symmetric_cocarry_share(2.0, 2) - 1.0).abs() < 1e-12);
        assert!((symmetric_cocarry_share(3.0, 3) - 1.0).abs() < 1e-12);
        assert_eq!(symmetric_cocarry_share(2.0, 0), 0.0);
    }

    #[test]
    fn the_gate_report_folds_checks_into_one_exit_code() {
        let mut r = GateReportV1::new("blind_nav", "diag");
        r.pin("premium-discount", "abc123").metric("quota_d_survival", 1.0);
        r.check("quota_d_survival", true, Some(1.0), Some("== 1.0"));
        assert_eq!(r.exit(), GateExit::Pass);
        r.check("completion", false, Some(0.81), Some(">= 0.9"));
        assert_eq!((r.exit(), r.exit_code), (GateExit::Regressed, 1));
        r.audit("hygiene", false, Some(1.0), Some("== 0"));
        assert_eq!((r.exit(), r.exit_code), (GateExit::AuditError, 2));
        let json = serde_json::to_string(&r).unwrap();
        let back: GateReportV1 = serde_json::from_str(&json).unwrap();
        assert_eq!(back, r);
        assert_eq!(back.schema, GATE_REPORT_SCHEMA);
    }
}
