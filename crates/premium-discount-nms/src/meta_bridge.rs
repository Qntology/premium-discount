//! `soft_checkpoint_bridge_v2`: scope-gated f64 double-centering + log-domain
//! Sinkhorn dustbin transport + monotone calibrated equivalence probability.
//!
//! The v1 bridge in [`crate::spatial`] is intentionally left unchanged for existing
//! callers. This module consumes MCDH descriptors and is the contract target for CN3.

use premium_discount_schema::MetaCheckpointDescriptor;
use premium_discount_sds::det_math::{det_exp_f64, det_ln_f64, det_logsumexp};
use premium_discount_sds::knots_f64::{default_cross_domain_knots, CrossDomainKnots};
use serde::{Deserialize, Serialize};

pub const SINKHORN_ITERS: usize = 20;
pub const SINKHORN_TEMPERATURE: f64 = 0.035;
pub const MIN_TRANSPORT_MASS: f64 = 0.50;
pub const MIN_EQUIV_PROB: f64 = 0.80;
const ABSENT: f64 = -1.0e6;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SoftMatch {
    pub live_index: usize,
    pub p_eq: f64,
    pub raw_cosine: f64,
    pub transport_mass: f64,
}

fn dot_unit_f64(a: &[f32; 256], b: &[f32; 256]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..256 {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 1e-24 || nb <= 1e-24 {
        0.0
    } else {
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
    }
}

/// f64 double centering over present cells. Absent cells are `ABSENT`.
pub fn double_center_f64(raw: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let rows = raw.len();
    let cols = raw.iter().map(Vec::len).max().unwrap_or(0);
    let mut out = vec![vec![ABSENT; cols]; rows];
    if rows == 0 || cols == 0 {
        return out;
    }
    let present = |v: f64| v.is_finite() && v > ABSENT / 2.0;
    let mut row_sum = vec![0.0; rows];
    let mut row_n = vec![0usize; rows];
    let mut col_sum = vec![0.0; cols];
    let mut col_n = vec![0usize; cols];
    let mut all_sum = 0.0;
    let mut all_n = 0usize;
    for r in 0..rows {
        for c in 0..cols {
            let v = raw
                .get(r)
                .and_then(|row| row.get(c))
                .copied()
                .unwrap_or(ABSENT);
            if !present(v) {
                continue;
            }
            row_sum[r] += v;
            row_n[r] += 1;
            col_sum[c] += v;
            col_n[c] += 1;
            all_sum += v;
            all_n += 1;
        }
    }
    let all_mean = if all_n > 0 {
        all_sum / all_n as f64
    } else {
        0.0
    };
    for r in 0..rows {
        for c in 0..cols {
            let v = raw
                .get(r)
                .and_then(|row| row.get(c))
                .copied()
                .unwrap_or(ABSENT);
            if !present(v) {
                continue;
            }
            let rm = if row_n[r] > 1 {
                row_sum[r] / row_n[r] as f64
            } else {
                all_mean
            };
            let cm = if col_n[c] > 1 {
                col_sum[c] / col_n[c] as f64
            } else {
                all_mean
            };
            out[r][c] = v - rm - cm + all_mean;
        }
    }
    out
}

fn logsumexp(values: impl Iterator<Item = f64>) -> f64 {
    det_logsumexp(values)
}

/// Log-domain Sinkhorn with one dustbin row and column. Real rows/cols have mass 1;
/// the dustbin row absorbs N unmatched columns and the dustbin column M unmatched rows.
pub fn sinkhorn_dustbin(score: &[Vec<f64>], iterations: usize, temperature: f64) -> Vec<Vec<f64>> {
    let rows = score.len();
    let cols = score.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let m = rows - 1;
    let n = cols - 1;
    let temp = temperature.max(1e-6);
    let mut log_p = vec![vec![0.0f64; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            log_p[r][c] = score[r][c] / temp;
        }
    }
    let mut log_u = vec![0.0f64; rows];
    let mut log_v = vec![0.0f64; cols];
    let row_target: Vec<f64> = (0..rows)
        .map(|r| if r < m { 1.0 } else { n.max(1) as f64 })
        .collect();
    let col_target: Vec<f64> = (0..cols)
        .map(|c| if c < n { 1.0 } else { m.max(1) as f64 })
        .collect();
    for _ in 0..iterations {
        for r in 0..rows {
            let lse = logsumexp((0..cols).map(|c| log_p[r][c] + log_v[c]));
            log_u[r] = det_ln_f64(row_target[r]) - lse;
        }
        for c in 0..cols {
            let lse = logsumexp((0..rows).map(|r| log_p[r][c] + log_u[r]));
            log_v[c] = det_ln_f64(col_target[c]) - lse;
        }
    }
    let mut p = vec![vec![0.0f64; cols]; rows];
    for r in 0..rows {
        for c in 0..cols {
            p[r][c] = det_exp_f64(log_p[r][c] + log_u[r] + log_v[c]);
        }
    }
    p
}

fn compatible(a: &MetaCheckpointDescriptor, b: &MetaCheckpointDescriptor) -> bool {
    a.domain == b.domain && a.scope_compatible(b)
}

pub fn soft_checkpoint_bridge_v2(
    ghosts: &[MetaCheckpointDescriptor],
    live: &[MetaCheckpointDescriptor],
) -> Vec<Option<SoftMatch>> {
    soft_checkpoint_bridge_v2_with_knots(ghosts, live, &default_cross_domain_knots())
}

pub fn soft_checkpoint_bridge_v2_with_knots(
    ghosts: &[MetaCheckpointDescriptor],
    live: &[MetaCheckpointDescriptor],
    knots: &CrossDomainKnots,
) -> Vec<Option<SoftMatch>> {
    let m = ghosts.len();
    let n = live.len();
    if m == 0 {
        return Vec::new();
    }
    if n == 0 {
        return vec![None; m];
    }
    let mut raw = vec![vec![ABSENT; n]; m];
    for (i, g) in ghosts.iter().enumerate() {
        for (j, l) in live.iter().enumerate() {
            if compatible(g, l) {
                raw[i][j] = dot_unit_f64(&g.mrl_vec, &l.mrl_vec);
            }
        }
    }
    let centered = if m == 1 || n == 1 {
        raw.clone()
    } else {
        double_center_f64(&raw)
    };
    let mut score = vec![vec![0.0f64; n + 1]; m + 1];
    let mut p_eq = vec![vec![0.0f64; n]; m];
    for i in 0..m {
        for j in 0..n {
            if raw[i][j] <= ABSENT / 2.0 {
                score[i][j] = ABSENT;
            } else {
                score[i][j] = centered[i][j];
                let table = knots.get(ghosts[i].domain.index(), live[j].domain.index());
                p_eq[i][j] = table.calibrate(centered[i][j]).clamp(0.0, 1.0);
            }
        }
    }
    // Same-domain matching is the v2 contract; the cross-domain gate is a separate
    // L0 step. Therefore one calibrated null level per domain pair is sufficient.
    for i in 0..m {
        let table = knots.get(ghosts[i].domain.index(), live[0].domain.index());
        score[i][n] = table.uncalibrate(0.55);
    }
    for j in 0..n {
        let table = knots.get(ghosts[0].domain.index(), live[j].domain.index());
        score[m][j] = table.uncalibrate(0.55);
    }
    score[m][n] = knots
        .get(ghosts[0].domain.index(), live[0].domain.index())
        .uncalibrate(0.55);

    let transport = sinkhorn_dustbin(&score, SINKHORN_ITERS, SINKHORN_TEMPERATURE);
    (0..m)
        .map(|i| {
            let mut best: Option<SoftMatch> = None;
            for j in 0..n {
                if raw[i][j] <= ABSENT / 2.0 {
                    continue;
                }
                let mass = transport[i][j];
                let candidate = SoftMatch {
                    live_index: j,
                    p_eq: p_eq[i][j],
                    raw_cosine: raw[i][j],
                    transport_mass: mass,
                };
                if mass >= MIN_TRANSPORT_MASS
                    && candidate.p_eq >= MIN_EQUIV_PROB
                    && best.is_none_or(|b| candidate.p_eq > b.p_eq)
                {
                    best = Some(candidate);
                }
            }
            best
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_schema::{EpochScopeToken, MetaDomainKind};

    fn vec_with(axis: usize, secondary: f32) -> [f32; 256] {
        let mut v = [0.0f32; 256];
        v[axis] = 1.0;
        v[(axis + 1) % 256] = secondary;
        v
    }

    fn desc(domain: MetaDomainKind, axis: usize, secondary: f32) -> MetaCheckpointDescriptor {
        MetaCheckpointDescriptor::new(
            format!("{domain:?}-{axis}"),
            domain,
            EpochScopeToken {
                domain: Some(domain),
                env_tier: 0,
                dag_epoch: 1,
                puzzle_substate: 0,
                ruleset: 3,
                privacy_locked: false,
            },
            vec_with(axis, secondary),
            false,
        )
    }

    #[test]
    fn recovers_refactored_vectors_and_rejects_epoch_homonyms() {
        let ghosts = vec![
            desc(MetaDomainKind::WebDocument, 0, 0.05),
            desc(MetaDomainKind::WebDocument, 10, 0.05),
        ];
        let live = vec![
            desc(MetaDomainKind::WebDocument, 10, 0.04),
            desc(MetaDomainKind::WebDocument, 0, 0.04),
        ];
        let matched = soft_checkpoint_bridge_v2(&ghosts, &live);
        assert_eq!(matched[0].map(|m| m.live_index), Some(1));
        assert_eq!(matched[1].map(|m| m.live_index), Some(0));
        assert!(matched
            .iter()
            .flatten()
            .all(|m| m.p_eq >= 0.8 && m.transport_mass >= 0.5));

        let mut wrong_epoch = live.clone();
        wrong_epoch[1].epoch.dag_epoch = 2;
        let rejected = soft_checkpoint_bridge_v2(&ghosts, &wrong_epoch);
        assert!(rejected[0].is_none());
    }

    #[test]
    fn privacy_locked_candidates_never_match() {
        let ghosts = vec![desc(MetaDomainKind::AccessibilityPrivacy, 2, 0.0)];
        let mut live = vec![desc(MetaDomainKind::AccessibilityPrivacy, 2, 0.0)];
        live[0].privacy_locked = true;
        assert!(soft_checkpoint_bridge_v2(&ghosts, &live)[0].is_none());
    }

    #[test]
    fn sinkhorn_mass_is_finite_and_rows_are_not_forced_to_match_noise() {
        let ghosts = vec![desc(MetaDomainKind::WebDocument, 0, 0.0)];
        let noise = vec![desc(MetaDomainKind::WebDocument, 100, 0.0)];
        let out = soft_checkpoint_bridge_v2(&ghosts, &noise);
        assert!(
            out[0].is_none(),
            "orthogonal candidate must go to dustbin: {out:?}"
        );
    }

    #[test]
    fn f64_double_center_removes_hub_level() {
        let raw = vec![
            vec![0.9, 0.8, 0.7],
            vec![0.85, 0.75, 0.65],
            vec![0.8, 0.7, 0.6],
        ];
        let centered = double_center_f64(&raw);
        for row in &centered {
            let mean = row.iter().sum::<f64>() / row.len() as f64;
            assert!(mean.abs() < 1e-12);
        }
    }
}
