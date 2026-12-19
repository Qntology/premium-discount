//! Privacy-gated, position-debiased causal verifier for automatically
//! discovered lexicon candidates.
//!
//! * `PrivacyLookbackGate`: 5,000 ms delayed commit + privacy-lock purge and
//!   rejected-hash zeroization.
//! * `PositionDebiasedTally`: Poisson-binomial exposure baseline for ranked
//!   choice lists (a non-pick is not an automatic `sign = -1`).
//! * `FrictionMoments`: low-variance-floor friction z score with the protected
//!   screen-reader pace lane.
//! * `LexiconQuarantineLedger`: ConditionDisjointGuard coexistence and CR-09
//!   automatic rehabilitation when a superseding term collapses.

use std::collections::{BTreeSet, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

/// Privacy lookback window (`behavior::PRIVACY_PURGE_MS`).
pub const PRIVACY_LOOKBACK_PURGE_MS: u64 = crate::PRIVACY_PURGE_MS as u64;
/// Protected accessible traits (`NO_FINE_GESTURE | TREE_ACCESSIBLE`).
pub const PROTECTED_ACCESSIBLE_TRAITS_MASK: u16 = 0x0003;

/// A staged OOV/canary observation. Nothing is persisted until it survives the
/// 5,000 ms privacy lookback window.
#[derive(Debug, Clone, Default)]
pub struct StagedLexiconEvent {
    pub at_ms: u64,
    pub candidate_key: String,
    pub winning_sibling_key: Option<String>,
    /// Zero-based rank in the visible choice list.
    pub rank_index: usize,
    pub visible_pool_len: usize,
    pub picked: bool,
    pub post_pick_friction: Option<f64>,
    pub route_committed: bool,
    pub loop_violated: bool,
    pub user_traits_mask: u16,
    pub pace_scale: f64,
    /// Sensitive identifiers scrubbed on rejection/privacy lock.
    pub content_bcc: Option<[u8; 20]>,
    pub text_sha256: Option<[u8; 32]>,
}

impl StagedLexiconEvent {
    /// Rejected/failed rows must not leave deterministic hashes behind:
    /// otherwise a third party can probe the hash to confirm a sensitive term.
    pub fn scrub_hashes_in_place(&mut self) {
        if let Some(ref mut bcc) = self.content_bcc {
            bcc.fill(0);
        }
        self.content_bcc = None;
        if let Some(ref mut th) = self.text_sha256 {
            th.fill(0);
        }
        self.text_sha256 = None;
        self.candidate_key.clear();
    }
}

/// `PrivacyStateMachine`-coupled delayed-commit gate.
#[derive(Debug, Default)]
pub struct PrivacyLookbackGate {
    ring: VecDeque<StagedLexiconEvent>,
    locked_until_clear: bool,
}

impl PrivacyLookbackGate {
    /// Password/payment/OTP/secure-keypad entry: purge events in the last
    /// 5,000 ms and refuse new events until the lock is released.
    pub fn trigger_privacy_lock(&mut self, lock_started_ms: u64) {
        self.locked_until_clear = true;
        let cutoff = lock_started_ms.saturating_sub(PRIVACY_LOOKBACK_PURGE_MS);
        for ev in &mut self.ring {
            if ev.at_ms >= cutoff {
                ev.scrub_hashes_in_place();
            }
        }
        self.ring
            .retain(|ev| ev.at_ms < cutoff && !ev.candidate_key.is_empty());
    }

    pub fn release_privacy_lock(&mut self) {
        self.locked_until_clear = false;
    }

    /// Host binding for `PrivacyStateMachine`: call on lock-state transitions.
    /// Repeated `locked=true` notifications are idempotent so the purge cutoff
    /// does not slide forward while the lock remains active.
    pub fn sync_privacy_state(&mut self, locked: bool, now_ms: u64) {
        if locked {
            if !self.locked_until_clear {
                self.trigger_privacy_lock(now_ms);
            }
        } else {
            self.release_privacy_lock();
        }
    }

    pub fn is_locked(&self) -> bool {
        self.locked_until_clear
    }

    pub fn staged_len(&self) -> usize {
        self.ring.len()
    }

    /// Adds an event and emits every event that has survived the full 5,000 ms
    /// lookback. Filter-rejected events are scrubbed immediately.
    pub fn push_and_drain_mature(
        &mut self,
        mut ev: StagedLexiconEvent,
        now_ms: u64,
        rejected_by_filter: bool,
    ) -> Vec<StagedLexiconEvent> {
        if self.locked_until_clear || rejected_by_filter {
            ev.scrub_hashes_in_place();
            return Vec::new();
        }
        self.ring.push_back(ev);

        let safe_horizon = now_ms.saturating_sub(PRIVACY_LOOKBACK_PURGE_MS);
        let mut mature = Vec::new();
        let mut pending = VecDeque::with_capacity(self.ring.len());
        while let Some(item) = self.ring.pop_front() {
            if item.at_ms <= safe_horizon {
                if !item.candidate_key.is_empty() {
                    mature.push(item);
                }
            } else {
                pending.push_back(item);
            }
        }
        self.ring = pending;
        mature
    }
}

/// Poisson-binomial position-debiased exposure tally.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PositionDebiasedTally {
    pub exposures: u64,
    pub picks: u64,
    pub expected_picks: f64,
    pub variance_sum: f64,
}

impl PositionDebiasedTally {
    /// Vertical-list baseline pi_k proportional to (k+1)^(-0.35), visible
    /// competitor pool clamped to 16.
    pub fn record_exposure(&mut self, rank_index: usize, pool_len: usize, picked: bool) {
        let n = pool_len.clamp(1, 16);
        let k = rank_index.min(n - 1);
        let denom: f64 = (0..n).map(|idx| ((idx + 1) as f64).powf(-0.35)).sum();
        let pi_k = (((k + 1) as f64).powf(-0.35)) / denom.max(1e-12);

        self.exposures += 1;
        if picked {
            self.picks += 1;
        }
        self.expected_picks += pi_k;
        self.variance_sum += pi_k * (1.0 - pi_k);
    }

    pub fn z_score(&self) -> Option<f64> {
        if self.variance_sum <= 1e-9 {
            return None;
        }
        Some(((self.picks as f64) - self.expected_picks) / self.variance_sum.sqrt())
    }

    /// Preference: z >= +2 and at least 3 picks. Avoidance: z <= -2 and
    /// expected picks >= 2.5. Everything else is deliberately undecided.
    pub fn exposure_verdict_sign(&self) -> Option<i8> {
        let z = self.z_score()?;
        if z >= 2.0 && self.picks >= 3 {
            Some(1)
        } else if z <= -2.0 && self.expected_picks >= 2.5 {
            Some(-1)
        } else {
            None
        }
    }
}

impl From<&crate::UniversalChoiceEntry> for PositionDebiasedTally {
    fn from(entry: &crate::UniversalChoiceEntry) -> Self {
        Self {
            exposures: entry.exposures as u64,
            picks: entry.picks as u64,
            expected_picks: entry.expected,
            variance_sum: entry.variance,
        }
    }
}

/// Welford friction moments with the production low-variance floor.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrictionMoments {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
}

impl FrictionMoments {
    pub fn push(&mut self, x: f64) {
        self.n += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.n as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    pub fn population_sd(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            (self.m2 / (self.n as f64)).sqrt()
        }
    }

    /// `LiveEpisodeWindow::flush_completed` 가 넘긴 `Episode` 를 바로 누적한다.
    pub fn observe_episode(
        &mut self,
        episode: &crate::Episode,
        params: &crate::BehaviorParams,
    ) -> f64 {
        let friction = episode.friction(params);
        self.push(friction);
        friction
    }

    /// `behavior.rs` low-variance floor + protected screen-reader PaceScale.
    pub fn judge_episode(
        &self,
        raw_friction: f64,
        pace_scale: f64,
        user_traits_mask: u16,
        committed: bool,
        loop_violated: bool,
        min_obs: u64,
    ) -> Option<i8> {
        if loop_violated {
            return Some(-1);
        }
        if self.n < min_obs {
            return None;
        }
        let normalized_friction = if (user_traits_mask & PROTECTED_ACCESSIBLE_TRAITS_MASK) != 0 {
            raw_friction / pace_scale.max(1.0)
        } else {
            raw_friction
        };

        let rel_sd_floor = 0.10;
        let abs_sd_floor = 0.05;
        let eps = 1e-6;
        let band = 1.0;

        let eff_sd = self
            .population_sd()
            .max(rel_sd_floor * self.mean.abs())
            .max(abs_sd_floor);
        let z = (normalized_friction - self.mean) / (eff_sd + eps);

        if committed && z <= -band {
            Some(1)
        } else if z >= band {
            Some(-1)
        } else {
            None
        }
    }
}

/// PD-Verdict v1 lexicon observation and output contracts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct VerdictObs {
    pub sign: i8,
    pub weight: f64,
    pub credit: f64,
    pub at_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerdictTier {
    Unrated,
    Neutral,
    Premium,
    Discount,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PdVerdictOut {
    pub tier: VerdictTier,
    pub grade: Option<i8>,
    pub evidence_e: f64,
    pub raw_value_v: f64,
    pub relative_r: f64,
}

/// Deterministic lexicon-local PD-Verdict v1 reference evaluation.
pub fn evaluate_pd_verdict_v1(
    obs_list: &[VerdictObs],
    now_ms: u64,
    superseded: bool,
    prev_tier: Option<VerdictTier>,
    baseline_mean_sd_n: Option<(f64, f64, u64)>,
) -> PdVerdictOut {
    let half_life_ms = 7.0 * 86_400_000.0;
    let k_prior = 1.0;
    let min_obs = 5u64;
    let min_evidence = 2.5;
    let enter_band = 0.35;
    let stay_band = 0.20;
    let strong_band = 0.75;
    let eps = 1e-6;

    let mut e_sum = 0.0f64;
    let mut signed_sum = 0.0f64;
    for o in obs_list {
        if o.sign == 0 {
            continue;
        }
        let age_ms = now_ms.saturating_sub(o.at_ms) as f64;
        let u = o.weight * o.credit * 2.0f64.powf(-age_ms / half_life_ms);
        e_sum += u;
        signed_sum += u * (o.sign as f64);
    }

    let v = signed_sum / (e_sum + k_prior);
    let r = match baseline_mean_sd_n {
        Some((mean, sd, n)) if n >= min_obs => ((v - mean) / (sd + eps)).tanh(),
        _ => (v / (0.25 + eps)).tanh(),
    };

    if superseded {
        return PdVerdictOut {
            tier: VerdictTier::Discount,
            grade: Some(-2),
            evidence_e: e_sum,
            raw_value_v: v,
            relative_r: r,
        };
    }
    if e_sum < min_evidence {
        return PdVerdictOut {
            tier: VerdictTier::Unrated,
            grade: None,
            evidence_e: e_sum,
            raw_value_v: v,
            relative_r: r,
        };
    }

    if r >= enter_band || (prev_tier == Some(VerdictTier::Premium) && r >= stay_band) {
        let grade = if r >= strong_band { 2 } else { 1 };
        return PdVerdictOut {
            tier: VerdictTier::Premium,
            grade: Some(grade),
            evidence_e: e_sum,
            raw_value_v: v,
            relative_r: r,
        };
    }
    if r <= -enter_band || (prev_tier == Some(VerdictTier::Discount) && r <= -stay_band) {
        let grade = if r <= -strong_band { -2 } else { -1 };
        return PdVerdictOut {
            tier: VerdictTier::Discount,
            grade: Some(grade),
            evidence_e: e_sum,
            raw_value_v: v,
            relative_r: r,
        };
    }

    PdVerdictOut {
        tier: VerdictTier::Neutral,
        grade: Some(0),
        evidence_e: e_sum,
        raw_value_v: v,
        relative_r: r,
    }
}

/// Local lexicon quarantine + sibling-prejudice candidate ledger.
#[derive(Debug, Clone, Default)]
pub struct LexiconQuarantineLedger {
    /// old key -> superseding new key
    quarantined_by: HashMap<String, String>,
    /// winning domain key -> misrouted phrases caught by confusion
    pub sibling_prejudice_candidates: HashMap<String, BTreeSet<String>>,
}

impl LexiconQuarantineLedger {
    /// ConditionDisjointGuard + PolarityFlip: disjoint qualifiers coexist and
    /// negation flips never merge.
    pub fn try_quarantine_local(
        &mut self,
        old_key: &str,
        old_qualifiers: &BTreeSet<String>,
        old_negated: bool,
        new_key: &str,
        new_qualifiers: &BTreeSet<String>,
        new_negated: bool,
    ) -> bool {
        if old_negated != new_negated {
            return false;
        }
        if !old_qualifiers.is_empty()
            && !new_qualifiers.is_empty()
            && old_qualifiers.is_disjoint(new_qualifiers)
        {
            return false;
        }
        self.quarantined_by
            .insert(old_key.to_string(), new_key.to_string());
        true
    }

    /// CR-09: if the superseding term falls to grade <= -1 with E >= 3.0,
    /// the locally quarantined old term is automatically rehabilitated.
    pub fn reconcile_rehabilitation(&mut self, latest_verdicts: &HashMap<String, PdVerdictOut>) {
        self.quarantined_by.retain(|_old_key, superseding_new_key| {
            if let Some(v_new) = latest_verdicts.get(superseding_new_key) {
                let collapsed = v_new.grade.map_or(false, |g| g <= -1) && v_new.evidence_e >= 3.0;
                !collapsed
            } else {
                true
            }
        });
    }

    pub fn is_superseded(&self, key: &str) -> bool {
        self.quarantined_by.contains_key(key)
    }

    pub fn record_sibling_prejudice(&mut self, winning_domain: &str, misrouted_phrase: &str) {
        self.sibling_prejudice_candidates
            .entry(winning_domain.to_string())
            .or_default()
            .insert(misrouted_phrase.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(at_ms: u64, key: &str) -> StagedLexiconEvent {
        StagedLexiconEvent {
            at_ms,
            candidate_key: key.into(),
            rank_index: 0,
            visible_pool_len: 5,
            picked: true,
            post_pick_friction: Some(0.1),
            route_committed: true,
            pace_scale: 1.0,
            content_bcc: Some([0xAA; 20]),
            text_sha256: Some([0xBB; 32]),
            ..Default::default()
        }
    }

    #[test]
    fn privacy_lock_purges_5_second_lookback_and_zeroizes_hashes() {
        let mut gate = PrivacyLookbackGate::default();
        let ev_safe = event(1_000, "기성청구서");
        let ev_tainted = event(8_500, "OTP-SECRET-TOKEN");
        let mut mature = Vec::new();

        mature.extend(gate.push_and_drain_mature(ev_safe, 2_000, false));
        mature.extend(gate.push_and_drain_mature(ev_tainted, 8_600, false));

        // The safe event is already committed; the tainted event is still in
        // the lookback window and must be purged by the lock.
        gate.trigger_privacy_lock(10_000);
        gate.release_privacy_lock();
        mature.extend(gate.push_and_drain_mature(event(20_000, "PTW"), 20_000, false));

        assert!(mature.iter().any(|e| e.candidate_key == "기성청구서"));
        assert!(!mature.iter().any(|e| e.candidate_key == "OTP-SECRET-TOKEN"));
    }

    #[test]
    fn rejected_events_are_hash_scrubbed_and_dropped() {
        let mut gate = PrivacyLookbackGate::default();
        let ev = event(1_000, "secret");
        let out = gate.push_and_drain_mature(ev, 7_000, true);
        assert!(out.is_empty());
        assert_eq!(gate.staged_len(), 0);
    }

    #[test]
    fn neutral_exposure_does_not_collapse_to_discount() {
        let mut tally = PositionDebiasedTally::default();
        // 5th rank, 10 exposures, one pick: close to the position baseline.
        for i in 0..10 {
            tally.record_exposure(4, 10, i == 0);
        }
        let z = tally.z_score().unwrap();
        assert!(z.abs() < 2.0, "z={z}");
        assert_eq!(tally.exposure_verdict_sign(), None);
    }

    #[test]
    fn quarantine_auto_rehabilitates_when_superseding_term_collapses() {
        let mut ledger = LexiconQuarantineLedger::default();
        let q1: BTreeSet<String> = ["확정기간".to_string()].into_iter().collect();
        let q2: BTreeSet<String> = ["전환기간".to_string()].into_iter().collect();

        assert!(!ledger.try_quarantine_local("cbam_v1", &q1, false, "cbam_v2", &q2, false));
        assert!(ledger.try_quarantine_local("cbam_v1", &q1, false, "cbam_bad_std", &q1, false));
        assert!(ledger.is_superseded("cbam_v1"));

        let mut verdicts = HashMap::new();
        verdicts.insert(
            "cbam_bad_std".to_string(),
            PdVerdictOut {
                tier: VerdictTier::Discount,
                grade: Some(-1),
                evidence_e: 3.4,
                raw_value_v: -0.5,
                relative_r: -0.65,
            },
        );
        ledger.reconcile_rehabilitation(&verdicts);
        assert!(!ledger.is_superseded("cbam_v1"));
    }

    #[test]
    fn verdict_requires_evidence_before_premium() {
        let now = 10 * 86_400_000u64;
        let obs = vec![
            VerdictObs {
                sign: 1,
                weight: 1.0,
                credit: 1.0,
                at_ms: now - 86_400_000,
            },
            VerdictObs {
                sign: 1,
                weight: 1.0,
                credit: 1.0,
                at_ms: now - 2 * 86_400_000,
            },
        ];
        let out = evaluate_pd_verdict_v1(&obs, now, false, None, None);
        assert_eq!(out.tier, VerdictTier::Unrated);
        assert_eq!(out.grade, None);
    }
}
