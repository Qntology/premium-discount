//! Team-Distill v3 Workers D1 helpers (CN3-01/03/04/83/84/85/88).
//!
//! SQL is kept next to the migration so request handlers and tests use the same
//! monotone epoch-pulse and quota-lane rules. No raw account/IP is stored here.

use std::collections::BTreeSet;

use premium_discount_schema::team_wire::{
    is_quota_d_protected, volatile_zeroize_slice, SkellamSecAggPacket124, TeamScopeToken,
    ORG_EXPORT_MIN_ACTIVE_COHORT, TEAM_MEDOID_MIN_COHORT,
};
use premium_discount_sds::team_ess::{
    adaptive_team_quorum, ising_saturated_ess_and_weights, EpochPolarityBocpdTracker,
    ISING_LAMBDA,
};

pub const COHORT_SPHERICAL_DP_SIGMA: f64 = 0.044;
pub const DUEL_PROMOTION_MIN_ESS: f64 = 3.0;

/// D1 `nav_team_epoch_pulses` atomic Absent→First→Overridden transition.
pub const SQL_UPSERT_MONOTONE_TEAM_PULSE: &str = r#"
INSERT INTO nav_team_epoch_pulses
    (epoch_id, app_hash, course_hash, team_scope_hash, account_hash, polarity, override_used, updated_day)
VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, ?7)
ON CONFLICT (epoch_id, app_hash, course_hash, team_scope_hash, account_hash)
DO UPDATE SET
    polarity = excluded.polarity,
    override_used = 1,
    updated_day = excluded.updated_day
WHERE nav_team_epoch_pulses.override_used = 0
  AND nav_team_epoch_pulses.polarity != excluded.polarity;
"#;

pub const SQL_SELECT_PUBLIC_TEAM_GHOSTS_BY_LANE: &str = r#"
SELECT course_hash, trait_lane, steps_json, runs, total_ms_sum, record_ms,
       ess_quorum, grade, half_life_days
FROM nav_team_courses
WHERE app_hash = ?1
  AND team_scope_hash = ?2
  AND trait_lane = ?3
  AND is_public = 1
ORDER BY grade DESC, record_ms ASC
LIMIT 10;
"#;

#[inline]
pub fn classify_trait_lane(interaction_traits: u16) -> &'static str {
    if is_quota_d_protected(interaction_traits) {
        "quota_d"
    } else {
        "quota_b"
    }
}

/// k_min=5 log-free ephemeral cohort buffer. Individual vectors are never
/// persisted; after the fifth unique account only a noisy unit prototype leaves.
pub struct EphemeralCohortVectorBuffer {
    contributors: Vec<[u8; 16]>,
    sum_vec: [f64; 256],
    combined_traits: u16,
}

impl Default for EphemeralCohortVectorBuffer {
    fn default() -> Self {
        Self {
            contributors: Vec::with_capacity(TEAM_MEDOID_MIN_COHORT as usize),
            sum_vec: [0.0; 256],
            combined_traits: 0xFFFF,
        }
    }
}

impl EphemeralCohortVectorBuffer {
    fn next_u01(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }

    fn gaussian_pair(seed: &mut u64) -> (f64, f64) {
        let u1 = Self::next_u01(seed).clamp(1e-15, 1.0 - 1e-15);
        let u2 = Self::next_u01(seed);
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }

    pub fn push_ephemeral_and_maybe_commit(
        &mut self,
        account_tag: [u8; 16],
        unit_obs: &[f32; 256],
        obs_traits: u16,
        dp_rng_seed: u64,
    ) -> Option<([f64; 256], u16)> {
        if self.contributors.contains(&account_tag) {
            return None;
        }
        self.contributors.push(account_tag);
        for d in 0..256 {
            self.sum_vec[d] += unit_obs[d] as f64;
        }
        if self.contributors.len() == 1 {
            self.combined_traits = obs_traits;
        } else {
            self.combined_traits &= obs_traits;
        }
        if (self.contributors.len() as u16) < TEAM_MEDOID_MIN_COHORT {
            return None;
        }

        let inv_k = 1.0 / self.contributors.len() as f64;
        let mut seed = dp_rng_seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut noisy = [0.0f64; 256];
        let mut norm_sq = 0.0f64;
        for d in (0..256).step_by(2) {
            let (g0, g1) = Self::gaussian_pair(&mut seed);
            noisy[d] = self.sum_vec[d] * inv_k + COHORT_SPHERICAL_DP_SIGMA * g0;
            noisy[d + 1] = self.sum_vec[d + 1] * inv_k + COHORT_SPHERICAL_DP_SIGMA * g1;
            norm_sq += noisy[d] * noisy[d] + noisy[d + 1] * noisy[d + 1];
        }
        if norm_sq > 1e-18 {
            let inv_n = norm_sq.sqrt().recip();
            for v in &mut noisy {
                *v *= inv_n;
            }
        }
        let traits = self.combined_traits;
        let published = noisy;
        volatile_zeroize_slice(&mut noisy);
        volatile_zeroize_slice(&mut self.sum_vec);
        for tag in &mut self.contributors {
            volatile_zeroize_slice(tag);
        }
        self.contributors.clear();
        self.combined_traits = 0xFFFF;
        Some((published, traits))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TeamCourseSubmissionVerdict {
    pub trait_lane: &'static str,
    pub ess_quorum: f64,
    pub required_quorum: f64,
    pub is_public: bool,
    pub shortcut_promoted: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn evaluate_team_submission_and_duel(
    declared_team_n: u16,
    interaction_traits: u16,
    member_run_counts: &[u32],
    member_corr: &[Vec<f64>],
    canonical_saved_ms_avg: f64,
    baton_defect_max_z: f64,
) -> TeamCourseSubmissionVerdict {
    let trait_lane = classify_trait_lane(interaction_traits);
    let (ess_quorum, _) =
        ising_saturated_ess_and_weights(member_run_counts, member_corr, ISING_LAMBDA);
    let required_quorum = adaptive_team_quorum(declared_team_n);
    let is_public = ess_quorum >= required_quorum;
    let shortcut_promoted = ess_quorum >= DUEL_PROMOTION_MIN_ESS
        && canonical_saved_ms_avg >= 1_500.0
        && baton_defect_max_z < 1.5;
    TeamCourseSubmissionVerdict {
        trait_lane,
        ess_quorum,
        required_quorum,
        is_public,
        shortcut_promoted,
    }
}

/// Brewer-Nash gated mod-65536 aggregation of 124 B Skellam packets (CN3-88).
pub fn aggregate_org_export_skellam_packets(
    target_org_token: &TeamScopeToken,
    packets: &[(TeamScopeToken, SkellamSecAggPacket124)],
) -> Option<[f32; 32]> {
    let mut seen_teams = BTreeSet::new();
    let eligible: Vec<&SkellamSecAggPacket124> = packets
        .iter()
        .filter(|(tok, pkt)| {
            pkt.cohort_k >= ORG_EXPORT_MIN_ACTIVE_COHORT
                && target_org_token.can_export_or_merge_with(tok)
                && seen_teams.insert((tok.org_id.clone(), tok.team_id.clone()))
        })
        .map(|(_, pkt)| pkt)
        .collect();
    if (eligible.len() as u16) < ORG_EXPORT_MIN_ACTIVE_COHORT {
        return None;
    }
    let scale = eligible[0].residual_clip_scale;
    let mut mod_acc = [0u16; 32];
    for pkt in &eligible {
        for d in 0..32 {
            mod_acc[d] = mod_acc[d].wrapping_add(pkt.masked_mod65536[d]);
        }
    }
    let inv_n = 1.0 / eligible.len() as f32;
    let mut out = [0.0f32; 32];
    for d in 0..32 {
        let signed = if mod_acc[d] >= 32768 {
            mod_acc[d] as i32 - 65536
        } else {
            mod_acc[d] as i32
        };
        out[d] = signed as f32 * scale * inv_n;
    }
    Some(out)
}

pub fn cron_recompute_team_half_life(
    tracker: &EpochPolarityBocpdTracker,
    epoch_id: u32,
    team_scope_hash: &str,
    declared_team_n: u16,
) -> f64 {
    tracker.adaptive_half_life_days(epoch_id, team_scope_hash, declared_team_n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_lane_requires_full_0x0003_and_sql_is_monotone() {
        assert_eq!(classify_trait_lane(0x0001), "quota_b");
        assert_eq!(classify_trait_lane(0x0003), "quota_d");
        assert!(SQL_UPSERT_MONOTONE_TEAM_PULSE.contains("override_used = 0"));
        assert!(SQL_UPSERT_MONOTONE_TEAM_PULSE.contains("polarity != excluded.polarity"));
    }

    #[test]
    fn ephemeral_cohort_delays_until_five_and_zeroizes_buffer() {
        let mut buf = EphemeralCohortVectorBuffer::default();
        let mut center = [0.0f32; 256];
        center[0] = 1.0;
        for i in 0..4u8 {
            let mut v = center;
            v[1] = 0.001 * i as f32;
            assert!(buf.push_ephemeral_and_maybe_commit([i; 16], &v, 0x0003, 42).is_none());
        }
        let mut v = center;
        v[1] = 0.004;
        let (published, traits) = buf
            .push_ephemeral_and_maybe_commit([9; 16], &v, 0x0003, 42)
            .unwrap();
        assert_eq!(traits, 0x0003);
        let norm: f64 = published.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9);
        assert!(published[0] > 0.5);
        assert!(buf.contributors.is_empty());
        assert!(buf.sum_vec.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn team_submission_uses_ess_quorum_and_quota_d_lane() {
        let corr = vec![vec![1.0]];
        let verdict = evaluate_team_submission_and_duel(5, 0x0003, &[25], &corr, 2_000.0, 0.0);
        assert_eq!(verdict.trait_lane, "quota_d");
        assert!(!verdict.is_public);
        assert!(!verdict.shortcut_promoted);
        let corr4 = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0],
        ];
        let v2 = evaluate_team_submission_and_duel(5, 0, &[1, 2, 1, 3], &corr4, 2_000.0, 0.0);
        assert!(v2.is_public);
        assert!(v2.shortcut_promoted);
    }
}