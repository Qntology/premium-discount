//! Pure team-pooling statistics: heterogeneity, consensus reliability, and
//! small-sample-safe lineage branching.

use crate::det_math::det_ln_f64;
use serde::{Deserialize, Serialize};

/// Cochran/Higgins `I²` for `(mean, n, sample_variance)` groups.
///
/// Returns 0 when fewer than two groups have at least two observations.
pub fn heterogeneity_i2(groups: &[(f64, f64, f64)]) -> f64 {
    let valid: Vec<(f64, f64, f64)> = groups
        .iter()
        .copied()
        .filter(|(m, n, v)| m.is_finite() && n.is_finite() && v.is_finite() && *n >= 2.0)
        .collect();
    let j = valid.len();
    if j < 2 {
        return 0.0;
    }
    let n_tot: f64 = valid.iter().map(|(_, n, _)| *n).sum();
    let grand = valid.iter().map(|(m, n, _)| m * n).sum::<f64>() / n_tot.max(1e-12);
    let df_within: f64 = valid.iter().map(|(_, n, _)| (n - 1.0).max(0.0)).sum();
    let s2_within = valid
        .iter()
        .map(|(_, n, v)| (n - 1.0).max(0.0) * v.max(0.0))
        .sum::<f64>()
        / df_within.max(1.0);
    if s2_within <= 1e-12 {
        let spread = valid
            .iter()
            .map(|(m, _, _)| (m - grand).abs())
            .fold(0.0f64, f64::max);
        return if spread > 1e-6 { 1.0 } else { 0.0 };
    }
    let q: f64 = valid
        .iter()
        .map(|(m, n, _)| n * (m - grand).powi(2) / s2_within)
        .sum();
    if q <= 1e-12 {
        0.0
    } else {
        ((q - (j as f64 - 1.0)) / q).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeterogeneityBand {
    Insufficient,
    Homogeneous,
    Moderate,
    Heterogeneous,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BranchPolicy {
    pub min_groups: usize,
    pub min_observations_per_group: u64,
    pub moderate_i2: f64,
    pub heterogeneous_i2: f64,
}

impl Default for BranchPolicy {
    fn default() -> Self {
        Self {
            min_groups: 4,
            min_observations_per_group: 8,
            moderate_i2: 0.25,
            heterogeneous_i2: 0.50,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BranchDecision {
    pub band: HeterogeneityBand,
    pub i2: f64,
    pub split_lineage: bool,
}

pub fn classify_branch(groups: &[(f64, f64, f64)], policy: &BranchPolicy) -> BranchDecision {
    let enough = groups.len() >= policy.min_groups
        && groups
            .iter()
            .all(|(_, n, _)| *n >= policy.min_observations_per_group as f64);
    let i2 = heterogeneity_i2(groups);
    if !enough {
        return BranchDecision {
            band: HeterogeneityBand::Insufficient,
            i2,
            split_lineage: false,
        };
    }
    let (band, split_lineage) = if i2 >= policy.heterogeneous_i2 {
        (HeterogeneityBand::Heterogeneous, true)
    } else if i2 >= policy.moderate_i2 {
        (HeterogeneityBand::Moderate, false)
    } else {
        (HeterogeneityBand::Homogeneous, false)
    };
    BranchDecision {
        band,
        i2,
        split_lineage,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EvaluatorReliability {
    pub correct: u64,
    pub total: u64,
}

impl EvaluatorReliability {
    /// Beta(1,1)-smoothed accuracy used by the consensus gate.
    pub fn posterior_accuracy(self) -> f64 {
        (self.correct as f64 + 1.0) / (self.total as f64 + 2.0)
    }

    pub fn log_odds_weight(self) -> f64 {
        let p = self.posterior_accuracy().clamp(1e-6, 1.0 - 1e-6);
        det_ln_f64(p / (1.0 - p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heterogeneity_matches_homogeneous_and_mixed_groups() {
        let homogeneous = [(80.0, 20.0, 9.0), (80.5, 20.0, 9.0), (79.5, 20.0, 9.0)];
        assert!(heterogeneity_i2(&homogeneous) < 0.25);
        let heterogeneous = [(95.0, 20.0, 9.0), (60.0, 20.0, 9.0), (40.0, 20.0, 9.0)];
        assert!(heterogeneity_i2(&heterogeneous) > 0.85);
    }

    #[test]
    fn small_samples_never_auto_split_or_merge() {
        let policy = BranchPolicy::default();
        let mixed_but_small = [
            (6800.0, 5.0, 100.0),
            (2100.0, 3.0, 100.0),
            (2200.0, 3.0, 100.0),
            (6700.0, 5.0, 100.0),
        ];
        let decision = classify_branch(&mixed_but_small, &policy);
        assert_eq!(decision.band, HeterogeneityBand::Insufficient);
        assert!(!decision.split_lineage);

        let enough = [
            (6800.0, 20.0, 100.0),
            (2100.0, 20.0, 100.0),
            (2150.0, 20.0, 100.0),
            (6750.0, 20.0, 100.0),
        ];
        let decision = classify_branch(&enough, &policy);
        assert_eq!(decision.band, HeterogeneityBand::Heterogeneous);
        assert!(decision.split_lineage);
        assert!(decision.i2 >= 0.5);
    }

    #[test]
    fn evaluator_reliability_is_smoothed_and_bounded() {
        let rookie = EvaluatorReliability {
            correct: 0,
            total: 0,
        };
        assert!((rookie.posterior_accuracy() - 0.5).abs() < 1e-12);
        assert!(rookie.log_odds_weight().abs() < 1e-12);
        let expert = EvaluatorReliability {
            correct: 92,
            total: 100,
        };
        assert!(expert.log_odds_weight() > 2.0);
    }
}