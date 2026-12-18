//! Privacy-safe cloud cohort admission for offline recursive distillation.
//!
//! Cloudflare Workers never train the models. They only verify lineage/recipe,
//! enforce k-anonymity and DP timing aggregation, and export sanitized aggregates.

use std::collections::{BTreeMap, BTreeSet};

use premium_discount_schema::{N2sfGrade, PrivacyBudgetLedger, TeamScope};
use premium_discount_worker_common::jsv::V;
#[cfg(test)]
use premium_discount_worker_common::parse_str;
use serde::{Deserialize, Serialize};

pub const NAV_VERDICT_RECIPE: &str = "pd-verdict/3";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VectorLineage {
    pub vector_hash: String,
    pub checkpoint_id: String,
    pub course_id: String,
    pub app: String,
    pub kind: String,
    pub day: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortCandidate {
    pub lineage: VectorLineage,
    pub account_key: String,
    pub stored: bool,
    pub verdict_recipe: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CohortConfig {
    pub min_accounts: usize,
    pub min_distinct_days: usize,
    pub clip_min_ms: f64,
    pub clip_max_ms: f64,
    pub laplace_scale_ms: f64,
}

impl Default for CohortConfig {
    fn default() -> Self {
        Self {
            min_accounts: 15,
            min_distinct_days: 3,
            clip_min_ms: 200.0,
            clip_max_ms: 15_000.0,
            // epsilon = 2.0, sensitivity = 986.7 ms
            laplace_scale_ms: 493.3,
        }
    }
}

pub fn lineage_key(lineage: &VectorLineage) -> String {
    format!(
        "{}|{}|{}|{}",
        lineage.app, lineage.course_id, lineage.checkpoint_id, lineage.vector_hash
    )
}

/// Accepts a cohort only when every member is stored, judged by pd-verdict/3, and the
/// group has at least k independent accounts across at least three day epochs.
pub fn cohort_eligible(candidates: &[CohortCandidate], config: &CohortConfig) -> bool {
    if candidates.is_empty() {
        return false;
    }
    let mut accounts = BTreeSet::new();
    let mut days = BTreeSet::new();
    let mut lineage_groups: BTreeMap<String, usize> = BTreeMap::new();
    for c in candidates {
        if !c.stored || c.verdict_recipe != NAV_VERDICT_RECIPE {
            return false;
        }
        accounts.insert(c.account_key.clone());
        days.insert(c.lineage.day);
        *lineage_groups.entry(lineage_key(&c.lineage)).or_default() += 1;
    }
    lineage_groups.len() == 1
        && accounts.len() >= config.min_accounts
        && days.len() >= config.min_distinct_days
}

pub fn clip_timing_ms(value: f64, config: &CohortConfig) -> f64 {
    if !value.is_finite() {
        return config.clip_min_ms;
    }
    value.clamp(config.clip_min_ms, config.clip_max_ms)
}

/// Inverse-CDF Laplace sample from a caller-provided uniform in (0,1).
pub fn laplace_from_uniform(uniform: f64, scale_ms: f64) -> f64 {
    let u = uniform.clamp(1e-12, 1.0 - 1e-12) - 0.5;
    -scale_ms * u.signum() * (1.0 - 2.0 * u.abs()).ln()
}

pub fn dp_mean_ms(values: &[f64], config: &CohortConfig, uniform: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let clipped: Vec<f64> = values.iter().map(|&v| clip_timing_ms(v, config)).collect();
    let mean = clipped.iter().sum::<f64>() / clipped.len() as f64;
    Some((mean + laplace_from_uniform(uniform, config.laplace_scale_ms)).max(0.0))
}

/// Production DP mean: one contribution per account, k>=15, exact mean
/// sensitivity, and an explicit epsilon budget. `uniform` must come from the
/// Worker CSPRNG, never a deterministic or caller-chosen value.
pub fn dp_mean_ms_bounded(
    values: &[(String, f64)],
    config: &CohortConfig,
    uniform: f64,
    budget: &mut PrivacyBudgetLedger,
    epsilon: f64,
) -> Option<f64> {
    if values.is_empty() || !epsilon.is_finite() || epsilon <= 0.0 {
        return None;
    }
    let mut per_account: BTreeMap<String, f64> = BTreeMap::new();
    for (account, value) in values {
        if account.is_empty() {
            return None;
        }
        per_account
            .entry(account.clone())
            .or_insert_with(|| clip_timing_ms(*value, config));
    }
    if per_account.len() < config.min_accounts {
        return None;
    }
    budget.try_spend(epsilon).ok()?;
    let n = per_account.len() as f64;
    let mean = per_account.values().sum::<f64>() / n;
    let sensitivity = (config.clip_max_ms - config.clip_min_ms) / n;
    let scale = sensitivity / epsilon;
    Some((mean + laplace_from_uniform(uniform, scale)).max(0.0))
}

pub fn dp_mean_ms_bounded_secure(
    values: &[(String, f64)],
    config: &CohortConfig,
    budget: &mut PrivacyBudgetLedger,
    epsilon: f64,
) -> Option<f64> {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes).ok()?;
    let raw = u64::from_le_bytes(bytes) >> 11;
    let uniform = (raw as f64 + 0.5) / ((1u64 << 53) as f64);
    dp_mean_ms_bounded(values, config, uniform, budget, epsilon)
}

pub fn team_budget(team_id: &str, epoch: u64, epsilon_limit: f64) -> Option<PrivacyBudgetLedger> {
    PrivacyBudgetLedger::new(
        TeamScope {
            org_id: "premium-discount".into(),
            team_id: team_id.into(),
            epoch,
            role_trait_bucket: "cohort".into(),
            grade: N2sfGrade::Sensitive,
        },
        epsilon_limit,
    )
    .ok()
}

/// Strict payload allowlist: cross-domain fields must not be smuggled into trial/1.
pub fn has_only_fields(value: &V, allowed: &[&str]) -> bool {
    let keys = value.keys();
    !keys.is_empty() && keys.iter().all(|k| allowed.iter().any(|a| a == k))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(account: &str, day: i64) -> CohortCandidate {
        CohortCandidate {
            lineage: VectorLineage {
                vector_hash: "0xvec".into(),
                checkpoint_id: "0xcp".into(),
                course_id: "0xcourse".into(),
                app: "0xapp".into(),
                kind: "checkpoint".into(),
                day,
            },
            account_key: account.into(),
            stored: true,
            verdict_recipe: NAV_VERDICT_RECIPE.into(),
        }
    }

    #[test]
    fn cohort_requires_fifteen_accounts_three_days_and_stored_v3() {
        let cfg = CohortConfig::default();
        let mut rows: Vec<_> = (0..15)
            .map(|i| candidate(&format!("a{i}"), 20_000 + (i % 3) as i64))
            .collect();
        assert!(cohort_eligible(&rows, &cfg));
        assert!(!cohort_eligible(&rows[..14], &cfg));
        rows[3].stored = false;
        assert!(!cohort_eligible(&rows, &cfg));
        rows[3].stored = true;
        rows[4].verdict_recipe = "pd-verdict/2".into();
        assert!(!cohort_eligible(&rows, &cfg));
        let same_day: Vec<_> = (0..15)
            .map(|i| candidate(&format!("a{i}"), 20_000))
            .collect();
        assert!(!cohort_eligible(&same_day, &cfg));
        let mut mixed = rows.clone();
        mixed[7].lineage.course_id = "0xother".into();
        assert!(
            !cohort_eligible(&mixed, &cfg),
            "cohorts must be per canonical lineage"
        );
    }

    #[test]
    fn dp_timing_clips_and_adds_laplace_noise() {
        let cfg = CohortConfig::default();
        assert_eq!(clip_timing_ms(10.0, &cfg), 200.0);
        assert_eq!(clip_timing_ms(99_999.0, &cfg), 15_000.0);
        let mean = dp_mean_ms(&[1_000.0, 2_000.0], &cfg, 0.5).unwrap();
        assert_eq!(mean, 1_500.0, "median uniform gives zero Laplace noise");
        let noisy = dp_mean_ms(&[1_000.0, 2_000.0], &cfg, 0.9).unwrap();
        assert_ne!(noisy, mean);
    }

    #[test]
    fn strict_payload_rejects_cross_domain_fields() {
        let allowed = [
            "schema",
            "app",
            "course",
            "steps",
            "total_ms",
            "type",
            "day",
            "recipe",
            "ghost",
            "fault_mask",
        ];
        let ok = parse_str(r#"{"schema":"trial/1","app":"0x1"}"#).unwrap();
        assert!(has_only_fields(&ok, &allowed));
        let bad = parse_str(r#"{"schema":"trial/1","meta_bridge":{"from":"a","to":"b"}}"#).unwrap();
        assert!(!has_only_fields(&bad, &allowed));
    }

    #[test]
    fn bounded_dp_deduplicates_accounts_and_composes_epsilon() {
        let cfg = CohortConfig::default();
        let mut values = (0..15)
            .map(|i| (format!("account-{i}"), 1_000.0 + i as f64))
            .collect::<Vec<_>>();
        // Same account repeated 100 times must not increase its contribution or
        // satisfy k by itself.
        for _ in 0..100 {
            values.push(("account-0".into(), 9_000.0));
        }
        let mut budget = team_budget("team", 1, 2.0).unwrap();
        assert!(dp_mean_ms_bounded_secure(&values, &cfg, &mut budget, 0.25).is_some());
        let mut budget = team_budget("team", 1, 2.0).unwrap();
        let first = dp_mean_ms_bounded(&values, &cfg, 0.5, &mut budget, 1.0).unwrap();
        assert!((first - 1_007.0).abs() < 1e-9);
        assert_eq!(budget.queries, 1);
        assert!(dp_mean_ms_bounded(&values, &cfg, 0.5, &mut budget, 1.5).is_none());
        assert_eq!(budget.queries, 1);
        let too_few = (0..14)
            .map(|i| (format!("account-{i}"), 1_000.0))
            .collect::<Vec<_>>();
        assert!(dp_mean_ms_bounded(&too_few, &cfg, 0.5, &mut budget, 0.1).is_none());
    }
}
