//! Protective probing is not friction.
//!
//! A body or a robot that cannot see ahead touches first: a light sweep, a short resistance pulse before a push, an
//! isometric preload before a lift, a settling hold after standing up. Those spans buy safety; they are not slowness.
//! [`ProbeVsTaskSplit`] separates them from the billable task time, and [`CovariateMoments`] judges what is left
//! against peers on a pace-normalised scale, with the actor's own history taken out of the peer pool
//! ([`Moments::without`]), so a controller that is always careful is not averaged into its own baseline.
//!
//! Model-free, `wasm32-unknown-unknown` clean, no global state.

use serde::{Deserialize, Serialize};

use crate::moments::Moments;

/// What a contact span was for
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactPhase {
    /// A light sweep or tap below the probe force cap (cane tip, toe, whisker, finger pad)
    ExploratoryProbe,
    /// A short resistance pulse before a push or a pull (impedance probing)
    ImpedancePulse,
    /// An isometric preload before a lift or a push: mass and resistance are read from the force slope
    IsometricPreload,
    /// The task itself: moving, carrying, manipulating
    TaskExecution,
    /// Settling after standing up, or rewinding after a modality switch
    RecoveryHold,
}

/// Limits of the exempt phases
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeSplitConfig {
    /// A sweep at or below this normal force is a probe (N)
    pub max_probe_force_n: f32,
    /// Longest exempt sweep; the rest of a longer sweep is task time (ms)
    pub max_probe_exempt_ms: u64,
    /// A resistance pulse at or below this force is a probe (N)
    pub max_pulse_force_n: f32,
    /// Longest exempt pulse (ms)
    pub max_pulse_exempt_ms: u64,
    /// Preload window: shorter or longer preloads are flagged; time past the upper end is task time (ms)
    pub preload_window_ms: (u64, u64),
    /// Longest exempt settling or rewind hold (ms)
    pub max_recovery_exempt_ms: u64,
    /// Added to a latency z when the task started on under-observed ground without any probe
    pub unprobed_rush_penalty_z: f64,
}

impl Default for ProbeSplitConfig {
    fn default() -> Self {
        ProbeSplitConfig {
            max_probe_force_n: 5.0,
            max_probe_exempt_ms: 250,
            max_pulse_force_n: 35.0,
            max_pulse_exempt_ms: 250,
            preload_window_ms: (70, 130),
            max_recovery_exempt_ms: 2_500,
            unprobed_rush_penalty_z: 2.0,
        }
    }
}

/// Exempt and billable time of one attempt
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeVsTaskSplit {
    pub exempted_probe_ms: u64,
    pub exempted_pulse_ms: u64,
    pub exempted_preload_ms: u64,
    pub exempted_recovery_ms: u64,
    pub billable_task_ms: u64,
    /// At least one probe, pulse or preload within its force cap ran before the task
    pub valid_probe_executed: bool,
    /// The task started on ground with fewer observations than its floor and no probe before it
    pub unprobed_rush_violation: bool,
    /// A sweep or pulse above its force cap (it counts as task time, not as a probe)
    pub overforce_probes: u32,
    /// Preloads shorter or longer than the window
    pub preloads_out_of_window: u32,
}

impl ProbeVsTaskSplit {
    /// Books one span. `terrain_observed_n` / `terrain_min_obs` describe what is known about the ground the span acts on.
    pub fn classify_span(
        &mut self,
        phase: ContactPhase,
        duration_ms: u64,
        peak_normal_force_n: f32,
        terrain_observed_n: u64,
        terrain_min_obs: u64,
        cfg: &ProbeSplitConfig,
    ) {
        let force_ok = |cap: f32| peak_normal_force_n.is_finite() && peak_normal_force_n >= 0.0 && peak_normal_force_n <= cap;
        match phase {
            ContactPhase::ExploratoryProbe => {
                if force_ok(cfg.max_probe_force_n) {
                    let exempt = duration_ms.min(cfg.max_probe_exempt_ms);
                    self.exempted_probe_ms += exempt;
                    self.billable_task_ms += duration_ms - exempt;
                    self.valid_probe_executed = true;
                } else {
                    self.overforce_probes += 1;
                    self.task(duration_ms, terrain_observed_n, terrain_min_obs);
                }
            }
            ContactPhase::ImpedancePulse => {
                if force_ok(cfg.max_pulse_force_n) {
                    let exempt = duration_ms.min(cfg.max_pulse_exempt_ms);
                    self.exempted_pulse_ms += exempt;
                    self.billable_task_ms += duration_ms - exempt;
                    self.valid_probe_executed = true;
                } else {
                    self.overforce_probes += 1;
                    self.task(duration_ms, terrain_observed_n, terrain_min_obs);
                }
            }
            ContactPhase::IsometricPreload => {
                let (lo, hi) = cfg.preload_window_ms;
                if duration_ms < lo || duration_ms > hi {
                    self.preloads_out_of_window += 1;
                }
                let exempt = duration_ms.min(hi);
                self.exempted_preload_ms += exempt;
                self.billable_task_ms += duration_ms - exempt;
                self.valid_probe_executed = true;
            }
            ContactPhase::RecoveryHold => {
                let exempt = duration_ms.min(cfg.max_recovery_exempt_ms);
                self.exempted_recovery_ms += exempt;
                self.billable_task_ms += duration_ms - exempt;
            }
            ContactPhase::TaskExecution => self.task(duration_ms, terrain_observed_n, terrain_min_obs),
        }
    }

    fn task(&mut self, duration_ms: u64, terrain_observed_n: u64, terrain_min_obs: u64) {
        if terrain_observed_n < terrain_min_obs && !self.valid_probe_executed {
            self.unprobed_rush_violation = true;
        }
        self.billable_task_ms += duration_ms;
    }

    /// Every exempt millisecond
    pub fn exempt_ms(&self) -> u64 {
        self.exempted_probe_ms + self.exempted_pulse_ms + self.exempted_preload_ms + self.exempted_recovery_ms
    }

    /// A latency z with the rush penalty applied (higher z is worse)
    pub fn penalized_z(&self, z: f64, cfg: &ProbeSplitConfig) -> f64 {
        if self.unprobed_rush_violation {
            z + cfg.unprobed_rush_penalty_z
        } else {
            z
        }
    }
}

/// Smallest pace ratio a normalisation divides by (a pace ratio says how many times slower than a sighted pacemaker)
pub const MIN_PACE_RATIO: f64 = 0.25;

/// `raw / ρu` with ρu held at [`MIN_PACE_RATIO`] or above; a non-finite ratio leaves the value as is
pub fn pace_normalized(raw: f64, rho_u: f64) -> f64 {
    if rho_u.is_finite() {
        raw / rho_u.max(MIN_PACE_RATIO)
    } else {
        raw
    }
}

/// Fewest peers a leave-self-out z is read from
pub const MIN_PEERS: u64 = 2;

/// Peer pool on a pace-normalised scale
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CovariateMoments {
    pub pool: Moments,
}

impl CovariateMoments {
    /// Adds one raw value of an actor whose pace ratio is `rho_u`
    pub fn push_normalized(&mut self, raw_value: f64, rho_u: f64) {
        self.pool.push(pace_normalized(raw_value, rho_u));
    }

    /// z of `raw_value` against the pool with `self_hist` taken out. `self_hist` must hold the actor's own
    /// normalised values that went into the pool (the actor is never its own peer). Abstains (None) while fewer than
    /// [`MIN_PEERS`] peers are left: one peer has no spread to judge against.
    pub fn peer_z(&self, raw_value: f64, rho_u: f64, self_hist: &Moments, eps: f64) -> Option<f64> {
        let peers = self.pool.without(self_hist);
        if peers.n < MIN_PEERS {
            return None;
        }
        peers.z(pace_normalized(raw_value, rho_u), eps)
    }
}

/// Stability margins of one posture or one step (values only; the limits belong to the caller)
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StabilityEnvelope {
    /// ZMP margin as a share of the support half-width (below 0 tips over)
    pub zmp_margin_ratio: f32,
    /// Lumbar shear force in body weights
    pub lumbar_shear_bw: f32,
    /// Required over available friction (1 or more slips)
    pub rcof_over_acof: f32,
    /// `(1 − rms_head / rms_pelvis) × 100`
    pub head_attenuation_pct: f32,
    /// How far the head reaches past the feet (m)
    pub head_overhang_m: f32,
}

impl StabilityEnvelope {
    pub fn tips_over(&self) -> bool {
        self.zmp_margin_ratio < 0.0
    }

    pub fn slips(&self) -> bool {
        self.rcof_over_acof >= 1.0
    }
}

/// `(1 − rms(head) / rms(pelvis)) × 100` over two acceleration series (any axis count, same length or shorter one wins)
pub fn head_attenuation_pct(pelvis_accel: &[[f32; 3]], head_accel: &[[f32; 3]]) -> f32 {
    let rms = |xs: &[[f32; 3]]| -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        let sum: f64 = xs.iter().map(|a| a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()).sum();
        (sum / xs.len() as f64).sqrt()
    };
    let n = pelvis_accel.len().min(head_accel.len());
    let (p, h) = (rms(&pelvis_accel[..n]), rms(&head_accel[..n]));
    if p <= 1e-9 {
        return 0.0;
    }
    ((1.0 - h / p) * 100.0) as f32
}

/// Minimum acclimation duration before post-adaptation performance stabilization (minutes).
pub const NOVICE_ACCLIMATION_MIN: f32 = 100.0;

/// Trial phase classification enforcing 4-trial protocol: Trial 1 habituation excluded,
/// Trials 2–4 averaged, Trial >= 5 banned for fatigue/motivation drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialPhase {
    HabituationTrial1,
    MeasuredTrials2To4,
    FatigueCapped5Plus,
}

pub fn classify_trial_phase(trial_1based: u32) -> Option<TrialPhase> {
    match trial_1based {
        0 => None,
        1 => Some(TrialPhase::HabituationTrial1),
        2..=4 => Some(TrialPhase::MeasuredTrials2To4),
        _ => Some(TrialPhase::FatigueCapped5Plus),
    }
}

/// Averages measured Trials 2..=4 (1-based), excluding Trial 1 habituation and Trial >= 5 fatigue drift.
pub fn measured_trial_mean(trials_in_order: &[f64]) -> Option<f64> {
    let vals: Vec<f64> = trials_in_order
        .iter()
        .enumerate()
        .filter(|&(idx, v)| {
            classify_trial_phase((idx + 1) as u32) == Some(TrialPhase::MeasuredTrials2To4) && v.is_finite()
        })
        .map(|(_, &v)| v)
        .collect();
    (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / vals.len() as f64)
}

pub fn is_acclimated(adaptation_duration_min: f32) -> bool {
    adaptation_duration_min.is_finite() && adaptation_duration_min >= NOVICE_ACCLIMATION_MIN
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ProbeSplitConfig {
        ProbeSplitConfig::default()
    }

    #[test]
    fn a_light_sweep_and_a_preload_are_exempt_and_the_task_alone_is_billed() {
        let mut s = ProbeVsTaskSplit::default();
        s.classify_span(ContactPhase::ExploratoryProbe, 200, 3.2, 0, 6, &cfg());
        s.classify_span(ContactPhase::IsometricPreload, 95, 40.0, 0, 6, &cfg());
        s.classify_span(ContactPhase::TaskExecution, 1_800, 120.0, 0, 6, &cfg());
        assert_eq!((s.exempted_probe_ms, s.exempted_preload_ms, s.billable_task_ms), (200, 95, 1_800));
        assert!(s.valid_probe_executed && !s.unprobed_rush_violation);
        assert_eq!(s.preloads_out_of_window, 0);
    }

    #[test]
    fn adding_probe_time_never_changes_the_billed_time() {
        let mut fast = ProbeVsTaskSplit::default();
        fast.classify_span(ContactPhase::ImpedancePulse, 200, 20.0, 9, 6, &cfg());
        fast.classify_span(ContactPhase::TaskExecution, 2_000, 210.0, 9, 6, &cfg());
        let mut careful = ProbeVsTaskSplit::default();
        careful.classify_span(ContactPhase::ExploratoryProbe, 250, 4.9, 9, 6, &cfg());
        careful.classify_span(ContactPhase::ImpedancePulse, 200, 20.0, 9, 6, &cfg());
        careful.classify_span(ContactPhase::RecoveryHold, 2_500, 0.0, 9, 6, &cfg());
        careful.classify_span(ContactPhase::TaskExecution, 2_000, 210.0, 9, 6, &cfg());
        assert_eq!(fast.billable_task_ms, careful.billable_task_ms);
        assert!(careful.exempt_ms() > fast.exempt_ms());
    }

    #[test]
    fn caps_turn_strikes_and_overlong_spans_into_task_time() {
        let mut s = ProbeVsTaskSplit::default();
        // a 30 N downward strike is not a probe
        s.classify_span(ContactPhase::ExploratoryProbe, 150, 30.0, 9, 6, &cfg());
        assert_eq!((s.exempted_probe_ms, s.billable_task_ms, s.overforce_probes), (0, 150, 1));
        // a 400 ms sweep: 250 exempt, 150 billed
        s.classify_span(ContactPhase::ExploratoryProbe, 400, 2.0, 9, 6, &cfg());
        assert_eq!((s.exempted_probe_ms, s.billable_task_ms), (250, 300));
        // a 200 ms preload is flagged and its tail past 130 ms is billed
        s.classify_span(ContactPhase::IsometricPreload, 200, 60.0, 9, 6, &cfg());
        assert_eq!((s.exempted_preload_ms, s.billable_task_ms, s.preloads_out_of_window), (130, 370, 1));
    }

    #[test]
    fn the_caps_are_exact_at_their_edges() {
        let mut s = ProbeVsTaskSplit::default();
        s.classify_span(ContactPhase::ExploratoryProbe, 250, 5.0, 9, 6, &cfg());
        s.classify_span(ContactPhase::ExploratoryProbe, 251, 5.0, 9, 6, &cfg());
        assert_eq!((s.exempted_probe_ms, s.billable_task_ms), (500, 1));
        s.classify_span(ContactPhase::ExploratoryProbe, 100, 5.1, 9, 6, &cfg());
        assert_eq!((s.billable_task_ms, s.overforce_probes), (101, 1));
        s.classify_span(ContactPhase::ImpedancePulse, 200, 35.1, 9, 6, &cfg());
        assert_eq!((s.exempted_pulse_ms, s.billable_task_ms, s.overforce_probes), (0, 301, 2));
        s.classify_span(ContactPhase::IsometricPreload, 69, 50.0, 9, 6, &cfg());
        s.classify_span(ContactPhase::IsometricPreload, 70, 50.0, 9, 6, &cfg());
        assert_eq!(s.preloads_out_of_window, 1);
        s.classify_span(ContactPhase::RecoveryHold, 2_600, 0.0, 9, 6, &cfg());
        assert_eq!((s.exempted_recovery_ms, s.billable_task_ms), (2_500, 401));
    }

    #[test]
    fn a_task_on_unknown_ground_without_a_probe_is_a_rush() {
        let mut rush = ProbeVsTaskSplit::default();
        rush.classify_span(ContactPhase::TaskExecution, 900, 80.0, 2, 6, &cfg());
        assert!(rush.unprobed_rush_violation);
        assert_eq!(rush.penalized_z(0.5, &cfg()), 2.5);
        let mut probed = ProbeVsTaskSplit::default();
        probed.classify_span(ContactPhase::ExploratoryProbe, 200, 3.0, 2, 6, &cfg());
        probed.classify_span(ContactPhase::TaskExecution, 900, 80.0, 2, 6, &cfg());
        assert!(!probed.unprobed_rush_violation);
        assert_eq!(probed.penalized_z(0.5, &cfg()), 0.5);
        // well-known ground needs no probe
        let mut known = ProbeVsTaskSplit::default();
        known.classify_span(ContactPhase::TaskExecution, 900, 80.0, 40, 6, &cfg());
        assert!(!known.unprobed_rush_violation);
    }

    #[test]
    fn a_slow_persona_normalised_by_its_pace_ratio_matches_the_pacemaker() {
        // 33 s at ρu 3.0 is 11 s of pacemaker time
        assert!((pace_normalized(33_000.0, 3.0) - 11_000.0).abs() < 1e-9);
        assert_eq!(pace_normalized(10.0, 0.1), 40.0);
        assert_eq!(pace_normalized(10.0, f64::NAN), 10.0);
        let mut pool = CovariateMoments::default();
        for (i, raw) in [9_000.0, 10_000.0, 11_000.0, 12_000.0, 13_000.0].iter().enumerate() {
            pool.push_normalized(*raw, 1.0 + i as f64 * 0.0);
        }
        let z_fast = pool.peer_z(11_000.0, 1.0, &Moments::default(), 1e-6).unwrap();
        let z_slow = pool.peer_z(33_000.0, 3.0, &Moments::default(), 1e-6).unwrap();
        assert!((z_fast - z_slow).abs() < 1e-9, "{z_fast} vs {z_slow}");
    }

    #[test]
    fn leaving_the_actor_out_keeps_an_always_careful_controller_premium() {
        // peers keep a 0.20 ± 0.05 stability margin; the careful controller keeps 0.40 and dominates the pool
        let mut pool = CovariateMoments::default();
        let mut own = Moments::default();
        for i in 0..20 {
            pool.push_normalized(0.15 + 0.1 * (i % 2) as f64, 1.0);
        }
        for _ in 0..80 {
            pool.push_normalized(0.40, 1.0);
            own.push(0.40);
        }
        let with_self = pool.pool.z(0.40, 1e-6).unwrap();
        let without_self = pool.peer_z(0.40, 1.0, &own, 1e-6).unwrap();
        assert!(with_self < 1.0, "the own history dilutes the margin to {with_self}");
        assert!(without_self > 3.9, "against its peers the margin stays premium: {without_self}");
    }

    #[test]
    fn too_few_peers_abstain() {
        let mut pool = CovariateMoments::default();
        let mut own = Moments::default();
        pool.push_normalized(1.0, 1.0);
        for _ in 0..3 {
            pool.push_normalized(2.0, 1.0);
            own.push(2.0);
        }
        assert_eq!(pool.peer_z(2.0, 1.0, &own, 1e-6), None, "one peer left");
        pool.push_normalized(1.5, 1.0);
        assert!(pool.peer_z(2.0, 1.0, &own, 1e-6).is_some(), "two peers");
        assert_eq!(pool.peer_z(2.0, 1.0, &pool.pool.clone(), 1e-6), None, "nobody but the actor");
    }

    #[test]
    fn head_attenuation_is_one_minus_the_rms_ratio() {
        let pelvis = vec![[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]];
        let head = vec![[0.0, 0.0, 1.3], [0.0, 0.0, -1.3]];
        assert!((head_attenuation_pct(&pelvis, &head) - 35.0).abs() < 1e-4);
        assert_eq!(head_attenuation_pct(&[], &head), 0.0);
        let env = StabilityEnvelope { zmp_margin_ratio: -0.1, lumbar_shear_bw: 0.5, rcof_over_acof: 1.2, head_attenuation_pct: 30.0, head_overhang_m: 0.113 };
        assert!(env.tips_over() && env.slips());
    }

    #[test]
    fn trial_phase_and_acclimation_follow_four_trial_protocol() {
        assert_eq!(classify_trial_phase(0), None);
        assert_eq!(classify_trial_phase(1), Some(TrialPhase::HabituationTrial1));
        assert_eq!(classify_trial_phase(2), Some(TrialPhase::MeasuredTrials2To4));
        assert_eq!(classify_trial_phase(4), Some(TrialPhase::MeasuredTrials2To4));
        assert_eq!(classify_trial_phase(5), Some(TrialPhase::FatigueCapped5Plus));
        // Trial 1 is slow (10.0), Trials 2-4 average to 4.0, Trial 5 drifted (9.0) -> excluded
        let mean = measured_trial_mean(&[10.0, 3.5, 4.0, 4.5, 9.0]).unwrap();
        assert!((mean - 4.0).abs() < 1e-12);
        assert!(!is_acclimated(99.5));
        assert!(is_acclimated(100.0));
    }
}
