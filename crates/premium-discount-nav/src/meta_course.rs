//! Meta-course v2 algorithms: epoch-aware loop folding, soft ERP funnel alignment,
//! and canonical lineage bucketing. These are additive to the trial/1 v1 APIs.

use std::collections::HashMap;

use premium_discount_schema::EpochScopeToken;
use serde::{Deserialize, Serialize};

use crate::hash::hash_id;
use crate::trial::{reduce_course_points, Checkpoint, ReduceOptions, StepRef};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaCheckpoint {
    pub base: Checkpoint,
    pub epoch: EpochScopeToken,
    /// Canonical anchor shared by UI-refactored variants. Defaults to `base.hash`.
    pub canonical_anchor: String,
}

impl MetaCheckpoint {
    pub fn new(
        base: Checkpoint,
        epoch: EpochScopeToken,
        canonical_anchor: impl Into<String>,
    ) -> Self {
        Self {
            base,
            epoch,
            canonical_anchor: canonical_anchor.into(),
        }
    }

    fn composite_key(&self) -> String {
        let anchor = if self.canonical_anchor.trim().is_empty() {
            self.base.hash.as_str()
        } else {
            self.canonical_anchor.as_str()
        };
        format!(
            "{anchor}|{}|{}",
            self.epoch.dag_epoch, self.epoch.puzzle_substate
        )
    }
}

/// Epoch-aware course reduction. The existing v1 reducer performs the timing,
/// scroll-unwind, committed-loop, and 10-step thinning logic; v2 only changes the
/// identity used for loop folding so narrative returns survive.
pub fn reduce_course_points_v2(
    checkpoints: &[MetaCheckpoint],
    opts: &ReduceOptions<'_>,
) -> Result<Vec<(i64, StepRef)>, crate::trial::TrialError> {
    let mut synthetic = Vec::with_capacity(checkpoints.len());
    let mut restore: HashMap<String, StepRef> = HashMap::new();
    for cp in checkpoints {
        let key = cp.composite_key();
        let syn_hash = hash_id(&key).ok_or(crate::trial::TrialError::Hash)?;
        restore.insert(
            syn_hash.clone(),
            StepRef {
                kind: cp.base.kind,
                hash: cp.base.hash.clone(),
                gesture: cp.base.gesture,
            },
        );
        synthetic.push(Checkpoint {
            at_ms: cp.base.at_ms,
            kind: cp.base.kind,
            hash: syn_hash,
            gesture: cp.base.gesture,
            committed: cp.base.committed,
        });
    }
    let reduced = reduce_course_points(&synthetic, opts)?;
    Ok(reduced
        .into_iter()
        .filter_map(|(ms, step)| {
            restore
                .get(&step.hash)
                .cloned()
                .map(|original| (ms, original))
        })
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunnelQuota {
    Standard,
    /// `?entry=` mid-course entry.
    QuotaA,
    /// Verified fast-track shortcut.
    QuotaB,
    /// Safe/accessibility detour.
    QuotaD,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FunnelMark {
    Match {
        run_index: usize,
        ghost_index: usize,
        p_eq: f64,
        credit: f64,
    },
    NeutralBypass {
        ghost_index: usize,
    },
    FrictionTrap {
        run_index: usize,
    },
    SafetyDetour {
        run_index: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunnelAlignment {
    pub quota: FunnelQuota,
    pub cost: f64,
    pub marks: Vec<FunnelMark>,
}

#[derive(Debug, Clone, Copy)]
pub struct FunnelOptions {
    pub fast_track: bool,
    pub entry_threshold: f64,
    pub match_threshold: f64,
    pub finish_threshold: f64,
}

impl Default for FunnelOptions {
    fn default() -> Self {
        Self {
            fast_track: false,
            entry_threshold: 0.82,
            match_threshold: 0.80,
            finish_threshold: 0.80,
        }
    }
}

/// Soft ERP alignment with `?entry=` suffix entry, FastTrack neutral bypass, and
/// friction/safety-detour attribution.
pub fn soft_funnel_dag_align_v2(
    run: &[StepRef],
    ghost: &[StepRef],
    friction_z: &[f64],
    p_eq: impl Fn(&StepRef, &StepRef) -> f64,
    opts: FunnelOptions,
) -> Option<FunnelAlignment> {
    if run.len() < 2 || ghost.len() < 2 {
        return None;
    }
    let fast_track = opts.fast_track && friction_z.iter().all(|z| *z < 0.5);
    if p_eq(run.last()?, ghost.last()?) < opts.finish_threshold {
        return None;
    }
    let start_exact = p_eq(&run[0], &ghost[0]) >= opts.match_threshold;
    let start = if start_exact {
        0
    } else {
        (1..ghost.len() - 1)
            .filter(|&s| p_eq(&run[0], &ghost[s]) >= opts.entry_threshold)
            .min_by(|&a, &b| {
                p_eq(&run[0], &ghost[b])
                    .partial_cmp(&p_eq(&run[0], &ghost[a]))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })?
    };
    let suffix = &ghost[start..];
    let n = run.len();
    let m = suffix.len();
    let mut dp = vec![vec![f64::INFINITY; m + 1]; n + 1];
    let mut back = vec![vec![0u8; m + 1]; n + 1];
    dp[0][0] = 0.0;
    for i in 1..=n {
        dp[i][0] =
            dp[i - 1][0] + 0.35 + 0.25 * friction_z.get(i - 1).copied().unwrap_or(0.0).max(0.0);
        back[i][0] = 1;
    }
    for j in 1..=m {
        dp[0][j] = dp[0][j - 1] + if fast_track { 0.08 } else { 0.45 };
        back[0][j] = 2;
    }
    for i in 1..=n {
        for j in 1..=m {
            let peq = p_eq(&run[i - 1], &suffix[j - 1]).clamp(0.0, 1.0);
            let sub_cost = if peq >= opts.match_threshold {
                1.0 - peq
            } else {
                1.5
            };
            let sub = dp[i - 1][j - 1] + sub_cost;
            let ins =
                dp[i - 1][j] + 0.35 + 0.25 * friction_z.get(i - 1).copied().unwrap_or(0.0).max(0.0);
            let skip = dp[i][j - 1] + if fast_track { 0.08 } else { 0.45 };
            let (best, op) = if sub <= ins && sub <= skip {
                (sub, 0)
            } else if ins <= skip {
                (ins, 1)
            } else {
                (skip, 2)
            };
            dp[i][j] = best;
            back[i][j] = op;
        }
    }
    let mut marks = Vec::new();
    let (mut i, mut j) = (n, m);
    let mut saw_safety = false;
    while i > 0 || j > 0 {
        match back[i][j] {
            0 if i > 0 && j > 0 => {
                let peq = p_eq(&run[i - 1], &suffix[j - 1]).clamp(0.0, 1.0);
                if peq >= opts.match_threshold {
                    marks.push(FunnelMark::Match {
                        run_index: i - 1,
                        ghost_index: start + j - 1,
                        p_eq: peq,
                        credit: peq,
                    });
                } else {
                    marks.push(FunnelMark::FrictionTrap { run_index: i - 1 });
                }
                i -= 1;
                j -= 1;
            }
            1 if i > 0 => {
                let z = friction_z.get(i - 1).copied().unwrap_or(0.0);
                if z >= 1.5 {
                    marks.push(FunnelMark::FrictionTrap { run_index: i - 1 });
                } else if z <= -0.3 {
                    saw_safety = true;
                    marks.push(FunnelMark::SafetyDetour { run_index: i - 1 });
                }
                i -= 1;
            }
            2 if j > 0 => {
                if fast_track {
                    marks.push(FunnelMark::NeutralBypass {
                        ghost_index: start + j - 1,
                    });
                }
                j -= 1;
            }
            _ => break,
        }
    }
    marks.reverse();
    let quota = if saw_safety {
        FunnelQuota::QuotaD
    } else if start > 0 {
        FunnelQuota::QuotaA
    } else if fast_track {
        FunnelQuota::QuotaB
    } else {
        FunnelQuota::Standard
    };
    Some(FunnelAlignment {
        quota,
        cost: dp[n][m],
        marks,
    })
}

/// `(account_or_wallet, 14d_epoch, canonical_lineage_id)` bucket used to merge
/// near-duplicate course variants without inflating run counts.
pub fn canonical_lineage_bucket(
    account_or_wallet: &str,
    day: i64,
    steps: &[StepRef],
) -> Option<(String, i64, String)> {
    let lineage = canonical_lineage_id(steps)?;
    let epoch = day.div_euclid(14);
    let bucket = hash_id(&format!("{account_or_wallet}|{epoch}|{lineage}"))?;
    Some((bucket, epoch, lineage))
}

pub fn canonical_lineage_id(steps: &[StepRef]) -> Option<String> {
    canonical_lineage_id_from_anchors(steps.iter().map(|step| step.key()))
}

/// Lineage over p_eq-recovered canonical anchors (not raw UI hashes). This is the
/// variant-tolerant CN2-77 identity: a refactor or gesture-only variant keeps the
/// same anchor and therefore the same lineage bucket.
pub fn canonical_lineage_id_from_anchors(
    anchors: impl IntoIterator<Item = impl AsRef<str>>,
) -> Option<String> {
    let mut acc = String::from("nav-lineage/1|");
    for anchor in anchors {
        acc.push_str(anchor.as_ref());
        acc.push('|');
    }
    hash_id(&acc)
}

pub fn canonical_lineage_bucket_from_anchors(
    account_or_wallet: &str,
    day: i64,
    anchors: impl IntoIterator<Item = impl AsRef<str>>,
) -> Option<(String, i64, String)> {
    let lineage = canonical_lineage_id_from_anchors(anchors)?;
    let epoch = day.div_euclid(14);
    let bucket = hash_id(&format!("{account_or_wallet}|{epoch}|{lineage}"))?;
    Some((bucket, epoch, lineage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::StepKind;

    fn h(n: u8) -> String {
        format!("0x{:040x}", n)
    }

    fn step(n: u8) -> StepRef {
        StepRef {
            kind: StepKind::Page,
            hash: h(n),
            gesture: None,
        }
    }

    fn cp(at_ms: i64, n: u8, epoch: u32, puzzle: u32) -> MetaCheckpoint {
        MetaCheckpoint::new(
            Checkpoint::new(at_ms, StepKind::Page, h(n), None),
            EpochScopeToken {
                dag_epoch: epoch,
                puzzle_substate: puzzle,
                ..Default::default()
            },
            format!("anchor-{n}"),
        )
    }

    #[test]
    fn epoch_change_preserves_narrative_backtrack_but_same_epoch_folds_loop() {
        let opts = ReduceOptions::default();
        let narrative = vec![
            cp(0, 1, 0, 0),
            cp(1_000, 2, 0, 0),
            cp(2_000, 1, 1, 0),
            cp(3_000, 3, 1, 0),
        ];
        let out = reduce_course_points_v2(&narrative, &opts).unwrap();
        assert_eq!(
            out.iter().map(|(_, s)| s.hash.clone()).collect::<Vec<_>>(),
            vec![h(1), h(2), h(1), h(3)]
        );

        let noise = vec![
            cp(0, 1, 1, 0),
            cp(1_000, 2, 1, 0),
            cp(2_000, 1, 1, 0),
            cp(3_000, 3, 1, 0),
        ];
        let folded = reduce_course_points_v2(&noise, &opts).unwrap();
        assert_eq!(
            folded
                .iter()
                .map(|(_, s)| s.hash.clone())
                .collect::<Vec<_>>(),
            vec![h(1), h(3)],
            "same-epoch A-B-A-C loop folds"
        );
    }

    #[test]
    fn funnel_accepts_deep_link_entry_and_fasttrack_neutral_bypass() {
        let run = vec![step(2), step(3), step(4)];
        let ghost = vec![step(1), step(2), step(3), step(4)];
        let peq = |a: &StepRef, b: &StepRef| if a == b { 1.0 } else { 0.0 };
        let entry =
            soft_funnel_dag_align_v2(&run, &ghost, &[0.0; 3], peq, FunnelOptions::default())
                .unwrap();
        assert_eq!(entry.quota, FunnelQuota::QuotaA);
        assert!(entry
            .marks
            .iter()
            .any(|m| matches!(m, FunnelMark::Match { .. })));

        let fast_run = vec![step(1), step(4)];
        let fast = soft_funnel_dag_align_v2(
            &fast_run,
            &ghost,
            &[0.0; 2],
            peq,
            FunnelOptions {
                fast_track: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fast.quota, FunnelQuota::QuotaB);
        assert!(fast
            .marks
            .iter()
            .any(|m| matches!(m, FunnelMark::NeutralBypass { .. })));

        let dirty = soft_funnel_dag_align_v2(
            &fast_run,
            &ghost,
            &[0.0, 2.0],
            peq,
            FunnelOptions {
                fast_track: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_ne!(dirty.quota, FunnelQuota::QuotaB);
        assert!(!dirty
            .marks
            .iter()
            .any(|m| matches!(m, FunnelMark::NeutralBypass { .. })));
    }

    #[test]
    fn canonical_lineage_merges_same_account_variants_in_one_epoch() {
        let a = vec![step(1), step(2), step(3)];
        let b = vec![step(1), step(2), step(3)];
        let c = vec![step(1), step(9), step(3)];
        let ba = canonical_lineage_bucket("account", 20_000, &a).unwrap();
        let bb = canonical_lineage_bucket("account", 20_001, &b).unwrap();
        let bc = canonical_lineage_bucket("account", 20_001, &c).unwrap();
        assert_eq!(ba, bb);
        assert_ne!(ba.0, bc.0);

        let anchors = ["anchor-a", "anchor-b", "anchor-c"];
        let refactor = ["anchor-a", "anchor-b", "anchor-c"];
        let other = ["anchor-a", "anchor-x", "anchor-c"];
        let va = canonical_lineage_bucket_from_anchors("account", 20_000, anchors).unwrap();
        let vb = canonical_lineage_bucket_from_anchors("account", 20_001, refactor).unwrap();
        let vc = canonical_lineage_bucket_from_anchors("account", 20_001, other).unwrap();
        assert_eq!(va, vb, "raw UI variants collapse onto canonical anchors");
        assert_ne!(va.0, vc.0);
    }
}
