//! Degenerate sensing: half-lives that shrink within a control tick, a residual shift attributed to its time scale,
//! and loop closures refused on places that all look alike.
//!
//! * [`SubFrameDriftGate`] – the existing drift compression ([`adaptive_half_life_ms`]) on a control track whose base
//!   half-life is milliseconds, plus how much a degraded camera may still be trusted.
//! * [`WearVsEnvSplit`] – three filters (tens of ms, minutes, hours) tell an acute hazard from a slow fatigue shift
//!   and from sensor wear. An acute shift latches and freezes the slow filters, so a hazard is never learned as the
//!   new normal; wear only moves the calibration anchor and never raises an alarm.
//! * [`OdometryTieGuard`] – a loop closure needs a decisive match and odometry that agrees; otherwise it asks for
//!   more probing steps.
//!
//! Model-free, `wasm32-unknown-unknown` clean, no global state: every time is a parameter.

use serde::{Deserialize, Serialize};

use crate::matrix::TieKind;
use crate::stats::{adaptive_half_life_ms, DRIFT_HALF_LIFE_TRIGGER_Z};

/// A stereo valid-pixel ratio below this is degraded vision
pub const STEREO_VALID_NOMINAL: f32 = 0.85;
/// At or below this ratio the camera earns no trust at all
pub const STEREO_VALID_FLOOR: f32 = 0.50;

/// Drift compression on a fast control track
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubFrameDriftGate {
    /// Half-life without drift (ms)
    pub base_half_life_ms: f64,
    /// Shortest half-life a drift may reach (ms)
    pub min_floor_ms: f64,
    /// Compression slope past the trigger
    pub gamma: f64,
}

impl SubFrameDriftGate {
    /// A gait or contact track: 800 ms base, 8 ms floor (half a 16.6 ms frame)
    pub const GAIT: SubFrameDriftGate = SubFrameDriftGate { base_half_life_ms: 800.0, min_floor_ms: 8.0, gamma: 12.0 };

    /// `|drift_z|` from which the half-life shrinks
    pub fn trigger_z(&self) -> f64 {
        DRIFT_HALF_LIFE_TRIGGER_Z
    }

    /// The base below the trigger, `base / (1 + γ (|z| − trigger))` above it, never below the floor
    pub fn effective_half_life_ms(&self, drift_z: f64) -> f64 {
        adaptive_half_life_ms(self.base_half_life_ms, drift_z, self.gamma, self.min_floor_ms)
    }

    /// Weight of the camera in a visuo-tactile fusion, in `[0, 1]`: falls linearly from [`STEREO_VALID_NOMINAL`] to
    /// [`STEREO_VALID_FLOOR`], then by the half-life ratio of the current drift
    pub fn visual_trust_alpha(&self, stereo_valid_ratio: f32, drift_z: f64) -> f32 {
        let valid = if stereo_valid_ratio.is_finite() { stereo_valid_ratio } else { 0.0 };
        let by_valid = ((valid - STEREO_VALID_FLOOR) / (STEREO_VALID_NOMINAL - STEREO_VALID_FLOOR)).clamp(0.0, 1.0);
        let base = self.base_half_life_ms.max(f64::MIN_POSITIVE);
        let by_drift = (self.effective_half_life_ms(drift_z) / base).clamp(0.0, 1.0) as f32;
        by_valid * by_drift
    }
}

/// Which time scale a residual shift belongs to
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShiftAttribution {
    Nominal,
    /// A jump within a few control ticks: ice, a drop-off, a trap (stop or slow down, report to the veto)
    AcuteTerrainHazard,
    /// A drift over minutes: user fatigue, for example magnified panning getting wider (a modality switch is exempt)
    MediumOcularFatigue,
    /// A creep over hours to days: probe tip or whisker wear (recalibrate only, no alarm)
    ChronicSensorWear,
}

/// Time constants and thresholds of [`WearVsEnvSplit`]. `baseline` and `noise_sigma` are commissioning values (a
/// specification), not something the filter learns.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WearVsEnvConfig {
    pub tau_fast_ms: f64,
    pub tau_medium_ms: f64,
    pub tau_slow_ms: f64,
    /// Residual level at commissioning
    pub baseline: f64,
    /// Residual noise σ at commissioning
    pub noise_sigma: f64,
    /// A sample this many σ from the medium level counts toward an acute shift
    pub k_acute: f64,
    /// Exceeding samples among the last `acute_window` that latch an acute shift
    pub acute_m: u8,
    pub acute_window: u8,
    /// One sample this many σ out latches at once
    pub k_extreme: f64,
    /// The latch clears after `clear_samples` samples in a row within `k_clear` σ of the frozen medium level
    pub k_clear: f64,
    pub clear_samples: u8,
    /// Medium vs slow separation (σ) that reads as a fatigue shift
    pub k_medium: f64,
    /// Slow vs anchor separation (σ) that reads as wear and moves the anchor
    pub k_wear: f64,
}

impl Default for WearVsEnvConfig {
    fn default() -> Self {
        WearVsEnvConfig {
            tau_fast_ms: 50.0,
            tau_medium_ms: 120_000.0,
            tau_slow_ms: 28_800_000.0,
            baseline: 0.0,
            noise_sigma: 1.0,
            k_acute: 5.0,
            acute_m: 2,
            acute_window: 3,
            k_extreme: 8.0,
            k_clear: 2.0,
            clear_samples: 3,
            k_medium: 4.0,
            k_wear: 3.0,
        }
    }
}

/// Short / medium / long residual filters and their verdict history
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WearVsEnvSplit {
    pub fast_ewma: f64,
    pub medium_ewma: f64,
    pub slow_ewma: f64,
    /// Where the slow filter stood at the last calibration
    pub anchor: f64,
    pub samples: u64,
    /// Bit history: did each of the last samples exceed `k_acute`
    pub recent_exceed: u8,
    pub acute_latched: bool,
    pub clear_run: u8,
    pub fatigue_active: bool,
    pub acute_alarms: u64,
    pub fatigue_alarms: u64,
    pub recalibrations: u64,
}

impl WearVsEnvSplit {
    /// Reads one residual `dt_ms` after the previous one. Non-finite input is ignored (Nominal).
    pub fn observe(&mut self, residual: f64, dt_ms: f64, cfg: &WearVsEnvConfig) -> ShiftAttribution {
        if !residual.is_finite() || !dt_ms.is_finite() || dt_ms < 0.0 {
            return ShiftAttribution::Nominal;
        }
        if self.samples == 0 {
            self.fast_ewma = cfg.baseline;
            self.medium_ewma = cfg.baseline;
            self.slow_ewma = cfg.baseline;
            self.anchor = cfg.baseline;
        }
        self.samples += 1;
        let sigma = cfg.noise_sigma.abs().max(1e-12);
        let alpha = |tau: f64| if tau > 0.0 { 1.0 - (-dt_ms / tau).exp() } else { 1.0 };
        let dev = (residual - self.medium_ewma) / sigma;
        let window = cfg.acute_window.clamp(1, 8);
        let mask = if window >= 8 { u8::MAX } else { (1u8 << window) - 1 };
        self.recent_exceed = ((self.recent_exceed << 1) | u8::from(dev.abs() >= cfg.k_acute)) & mask;
        self.fast_ewma += alpha(cfg.tau_fast_ms) * (residual - self.fast_ewma);

        if self.acute_latched {
            self.clear_run = if dev.abs() <= cfg.k_clear { self.clear_run.saturating_add(1) } else { 0 };
            if self.clear_run < cfg.clear_samples.max(1) {
                return ShiftAttribution::AcuteTerrainHazard;
            }
            self.acute_latched = false;
            self.clear_run = 0;
            self.recent_exceed = 0;
        } else if dev.abs() >= cfg.k_extreme || self.recent_exceed.count_ones() >= u32::from(cfg.acute_m.max(1)) {
            self.acute_latched = true;
            self.clear_run = 0;
            self.acute_alarms += 1;
            return ShiftAttribution::AcuteTerrainHazard;
        }

        self.medium_ewma += alpha(cfg.tau_medium_ms) * (residual - self.medium_ewma);
        self.slow_ewma += alpha(cfg.tau_slow_ms) * (residual - self.slow_ewma);
        if ((self.medium_ewma - self.slow_ewma) / sigma).abs() >= cfg.k_medium {
            if !self.fatigue_active {
                self.fatigue_active = true;
                self.fatigue_alarms += 1;
            }
            return ShiftAttribution::MediumOcularFatigue;
        }
        self.fatigue_active = false;
        if ((self.slow_ewma - self.anchor) / sigma).abs() >= cfg.k_wear {
            self.anchor = self.slow_ewma;
            self.recalibrations += 1;
            return ShiftAttribution::ChronicSensorWear;
        }
        ShiftAttribution::Nominal
    }

    /// Accepts `level` as the new normal (an operator's recalibration): clears the latch and moves every filter there
    pub fn rebase(&mut self, level: f64) {
        if level.is_finite() {
            self.fast_ewma = level;
            self.medium_ewma = level;
            self.slow_ewma = level;
            self.anchor = level;
        }
        self.acute_latched = false;
        self.fatigue_active = false;
        self.recent_exceed = 0;
        self.clear_run = 0;
    }
}

/// Refuses loop closures on places that all look alike
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OdometryTieGuard {
    /// Largest squared Mahalanobis distance between the odometry pose and the candidate (χ², 2 dof, 99 %)
    pub max_mahalanobis_sq: f64,
    /// Material transitions to walk through before a level match may become decisive
    pub required_transition_steps: usize,
}

impl Default for OdometryTieGuard {
    fn default() -> Self {
        OdometryTieGuard { max_mahalanobis_sq: 9.21, required_transition_steps: 5 }
    }
}

impl OdometryTieGuard {
    /// `Ok` only for a decisive match that the odometry agrees with. Otherwise `Err(steps)`: how many more probing
    /// steps to take (at least one; a level match is never accepted, however long the walk).
    pub fn allow_loop_closure(&self, curvature_tie: TieKind, odom_mahalanobis_sq: f64, observed_material_transitions: usize) -> Result<(), usize> {
        let remaining = self.required_transition_steps.saturating_sub(observed_material_transitions).max(1);
        if !odom_mahalanobis_sq.is_finite() || odom_mahalanobis_sq > self.max_mahalanobis_sq {
            return Err(remaining);
        }
        match curvature_tie {
            TieKind::Decisive => Ok(()),
            TieKind::PairConfusion | TieKind::Flat => Err(remaining),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test streams use their own generator, separate from the detector's settings
    struct Lcg(u64);
    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        /// Standard normal (Box–Muller)
        fn normal(&mut self) -> f64 {
            let (u1, u2) = (self.unit(), self.unit());
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    #[test]
    fn the_gait_track_compresses_within_its_own_floor() {
        let g = SubFrameDriftGate::GAIT;
        assert_eq!(g.effective_half_life_ms(0.0), 800.0);
        assert_eq!(g.effective_half_life_ms(1.5), 800.0);
        let h2 = g.effective_half_life_ms(2.0);
        assert!(h2 < 800.0 && h2 > 8.0, "{h2}");
        assert_eq!(g.effective_half_life_ms(200.0), 8.0);
        assert_eq!(g.effective_half_life_ms(f64::NAN), 800.0);
    }

    #[test]
    fn a_degraded_camera_loses_trust() {
        let g = SubFrameDriftGate::GAIT;
        assert_eq!(g.visual_trust_alpha(0.95, 0.0), 1.0);
        let fog = g.visual_trust_alpha(0.62, 0.0);
        assert!(fog > 0.3 && fog < 0.4, "stereo valid 0.62: {fog}");
        assert!(g.visual_trust_alpha(0.62, 4.0) < fog * 0.1);
        assert_eq!(g.visual_trust_alpha(0.40, 0.0), 0.0);
        assert_eq!(g.visual_trust_alpha(f32::NAN, 0.0), 0.0);
    }

    #[test]
    fn eight_days_of_tip_wear_raise_no_alarm_and_only_recalibrate() {
        let cfg = WearVsEnvConfig::default();
        let mut split = WearVsEnvSplit::default();
        let mut gen = Lcg(20260501);
        let day_ms = 86_400_000.0;
        let dt = 60_000.0;
        let steps = (8.0 * day_ms / dt) as usize;
        let mut counts = [0usize; 4];
        for i in 0..steps {
            let t = i as f64 * dt;
            // the generator: 10 σ of linear wear over 8 days, a 1 σ daily swing, noise growing from 0.9 to 1.1 σ
            let wear = 10.0 * t / (8.0 * day_ms);
            let daily = (2.0 * std::f64::consts::PI * t / day_ms).sin();
            let noise = (0.9 + 0.2 * t / (8.0 * day_ms)) * gen.normal();
            let a = split.observe(wear + daily + noise, dt, &cfg);
            counts[a as usize] += 1;
        }
        assert_eq!(split.acute_alarms, 0, "{counts:?}");
        assert_eq!(split.fatigue_alarms, 0, "{counts:?}");
        assert!(split.recalibrations >= 2, "the anchor follows the wear: {}", split.recalibrations);
    }

    #[test]
    fn an_ice_step_latches_within_two_ticks_and_is_not_learned() {
        let cfg = WearVsEnvConfig::default();
        let mut split = WearVsEnvSplit::default();
        let mut gen = Lcg(7);
        let dt = 16.6;
        for _ in 0..600 {
            assert_eq!(split.observe(0.8 * gen.normal(), dt, &cfg), ShiftAttribution::Nominal);
        }
        // stepping onto oil: the slip residual jumps by 6 σ and stays there for 2 s
        let first = split.observe(6.0 + 0.8 * gen.normal(), dt, &cfg);
        let second = split.observe(6.0 + 0.8 * gen.normal(), dt, &cfg);
        assert!(first == ShiftAttribution::AcuteTerrainHazard || second == ShiftAttribution::AcuteTerrainHazard);
        let medium_before = split.medium_ewma;
        for _ in 0..120 {
            assert_eq!(split.observe(6.0 + 0.8 * gen.normal(), dt, &cfg), ShiftAttribution::AcuteTerrainHazard);
        }
        assert_eq!(split.medium_ewma, medium_before, "the hazard is not absorbed into the baseline");
        assert_eq!(split.acute_alarms, 1);
        // back on dry ground the latch clears after three clean ticks
        let back: Vec<_> = (0..5).map(|_| split.observe(0.3 * gen.normal(), dt, &cfg)).collect();
        assert_eq!(back[..2], [ShiftAttribution::AcuteTerrainHazard; 2]);
        assert_eq!(back[3..], [ShiftAttribution::Nominal; 2]);
        // a 9 σ jump latches on the first tick
        let mut fresh = WearVsEnvSplit::default();
        fresh.observe(0.0, dt, &cfg);
        assert_eq!(fresh.observe(9.0, dt, &cfg), ShiftAttribution::AcuteTerrainHazard);
        // so does a hazard present from the very first sample (the filters start at the commissioning baseline)
        let mut cold = WearVsEnvSplit::default();
        assert_eq!(cold.observe(9.0, dt, &cfg), ShiftAttribution::AcuteTerrainHazard);
    }

    #[test]
    fn widening_panning_over_minutes_reads_as_fatigue_not_as_a_hazard() {
        let cfg = WearVsEnvConfig::default();
        let mut split = WearVsEnvSplit::default();
        let mut gen = Lcg(11);
        let dt = 1_000.0;
        let mut seen = Vec::new();
        for i in 0..1_200 {
            // 6 σ more panning dispersion, ramped over the first 10 minutes, then held
            let ramp = 6.0 * (i as f64 / 600.0).min(1.0);
            seen.push(split.observe(ramp + 0.5 * gen.normal(), dt, &cfg));
        }
        assert_eq!(split.acute_alarms, 0);
        assert_eq!(split.fatigue_alarms, 1);
        assert!(seen.contains(&ShiftAttribution::MediumOcularFatigue));
        split.rebase(6.0);
        assert_eq!(split.observe(6.0, dt, &cfg), ShiftAttribution::Nominal);
    }

    #[test]
    fn loop_closures_need_a_decisive_match_that_odometry_agrees_with() {
        let g = OdometryTieGuard::default();
        // four identical corners: refuse and ask for five more steps
        assert_eq!(g.allow_loop_closure(TieKind::Flat, 1.0, 0), Err(5));
        assert_eq!(g.allow_loop_closure(TieKind::Flat, 1.0, 3), Err(2));
        // a level match is never accepted, however far the walk went
        assert_eq!(g.allow_loop_closure(TieKind::Flat, 1.0, 9), Err(1));
        assert_eq!(g.allow_loop_closure(TieKind::PairConfusion, 1.0, 5), Err(1));
        // decisive but the odometry disagrees
        assert_eq!(g.allow_loop_closure(TieKind::Decisive, 12.0, 5), Err(1));
        assert_eq!(g.allow_loop_closure(TieKind::Decisive, f64::NAN, 5), Err(1));
        // the tile → carpet sequence broke the tie
        assert_eq!(g.allow_loop_closure(TieKind::Decisive, 3.0, 5), Ok(()));
    }
}
