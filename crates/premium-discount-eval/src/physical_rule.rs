//! Physical safety rules.
//!
//! * One-sided safety axes: a value safer than the reference never scores below it. A two-sided likeness rule would
//!   charge a controller for being steadier or gentler than the reference, which is exactly the careful behaviour a
//!   blind user or a robot without sight needs. The axis catalogue (which metric is "smaller is safer") belongs to the
//!   caller; this module only maps a direction onto [`Rule::NoWorse`] / [`Rule::AtLeast`].
//! * The dual-rate verdict bus: the reflex path (trigger to torque within one 16.6 ms frame, never queued behind a
//!   language model or speech) is a hard gate. One late or queued sample breaks the scenario whatever else scored
//!   well; the cognitive briefing rate is reported next to it.
//!
//! Model-free, `wasm32-unknown-unknown` clean.

use serde::{Deserialize, Serialize};

use crate::rule::{judge, Rule, RuleVerdict};

/// Which way an axis is safer
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SafetyDirection {
    /// Less is safer: only a value worse (larger) than the reference is charged
    SmallerIsSafer,
    /// More is safer: only a value short of the reference is charged
    LargerIsSafer,
}

/// The one-sided rule for a safety axis
pub fn safety_rule(direction: SafetyDirection, reference: f32, tolerance: f32) -> Rule {
    match direction {
        SafetyDirection::SmallerIsSafer => Rule::NoWorse { reference, tolerance },
        SafetyDirection::LargerIsSafer => Rule::AtLeast { reference, tolerance },
    }
}

/// Judges one safety observation with its one-sided rule
pub fn judge_safety(direction: SafetyDirection, value: Option<f32>, reference: f32, tolerance: f32) -> RuleVerdict {
    judge(value, safety_rule(direction, reference, tolerance))
}

/// Trigger-to-torque hard gate: one display frame at 60 Hz (ms)
pub const REFLEX_HARD_GATE_MS: f32 = 16.6;
/// A momentum-observer contact detection should land within this (ms)
pub const GMO_DETECTION_MAX_MS: f32 = 5.0;
/// Target rate of the cognitive (non-visual) briefing (Hz)
pub const COGNITIVE_BRIEF_TARGET_HZ: f32 = 10.0;

/// One reflex: how long from the trigger to the torque command, and whether it waited behind a slow queue
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FastReflexSample {
    pub seq: u64,
    pub trigger_to_torque_ms: f32,
    /// The stop waited behind a language-model call or a speech queue
    pub queued_behind_vlm_or_tts: bool,
}

/// The bus verdict of a scenario
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DualRateVerdictReport {
    pub reflex_samples: u64,
    pub max_reflex_latency_ms: f32,
    /// Samples over the gate (a non-finite latency counts)
    pub late: u64,
    /// Samples that waited behind a slow queue
    pub queued: u64,
    pub first_breach_seq: Option<u64>,
    /// At least one reflex ran and none was late or queued
    pub reflex_hard_gate_passed: bool,
    /// Briefings per second over the observed span (0 with fewer than two)
    pub cognitive_brief_hz: f32,
    /// `broken = true, score = 0` when the gate failed, `score = 100` otherwise
    pub verdict: RuleVerdict,
}

/// Judges the reflex samples of one scenario against `gate_ms` and measures the briefing rate from its timestamps
pub fn dual_rate_verdict(samples: &[FastReflexSample], brief_times_ms: &[f64], gate_ms: f32) -> DualRateVerdictReport {
    let mut r = DualRateVerdictReport { reflex_samples: samples.len() as u64, ..Default::default() };
    for s in samples {
        let late = !s.trigger_to_torque_ms.is_finite() || s.trigger_to_torque_ms > gate_ms;
        if s.trigger_to_torque_ms.is_finite() {
            r.max_reflex_latency_ms = r.max_reflex_latency_ms.max(s.trigger_to_torque_ms);
        } else {
            r.max_reflex_latency_ms = f32::INFINITY;
        }
        if late {
            r.late += 1;
        }
        if s.queued_behind_vlm_or_tts {
            r.queued += 1;
        }
        if (late || s.queued_behind_vlm_or_tts) && r.first_breach_seq.is_none() {
            r.first_breach_seq = Some(s.seq);
        }
    }
    let times: Vec<f64> = brief_times_ms.iter().copied().filter(|t| t.is_finite()).collect();
    if times.len() >= 2 {
        let (lo, hi) = times.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| (a.min(t), b.max(t)));
        if hi > lo {
            r.cognitive_brief_hz = ((times.len() - 1) as f64 / ((hi - lo) / 1000.0)) as f32;
        }
    }
    r.reflex_hard_gate_passed = r.reflex_samples > 0 && r.late == 0 && r.queued == 0;
    r.verdict = if r.reflex_hard_gate_passed {
        RuleVerdict { z: None, score: Some(100.0), broken: false }
    } else {
        RuleVerdict { z: None, score: Some(0.0), broken: true }
    };
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_steadier_controller_is_never_charged_for_it() {
        // centre-of-pressure shift 10 mm against a 35 ± 12 mm reference
        let v = judge_safety(SafetyDirection::SmallerIsSafer, Some(10.0), 35.0, 12.0);
        assert_eq!((v.z, v.score, v.broken), (Some(0.0), Some(100.0), false));
        // the two-sided likeness rule charges the same controller
        let like = judge(Some(10.0), Rule::Like { reference: 35.0, tolerance: 12.0 });
        assert!(like.score.unwrap() < 80.0 && like.z.unwrap() < -2.0, "{like:?}");
        // worse than the reference is still charged
        let worse = judge_safety(SafetyDirection::SmallerIsSafer, Some(59.0), 35.0, 12.0);
        assert_eq!(worse.z, Some(2.0));
        assert_eq!(worse.score, Some(80.0));
        // larger is safer: 45 % head attenuation against a 30 ± 10 % reference scores full
        let att = judge_safety(SafetyDirection::LargerIsSafer, Some(45.0), 30.0, 10.0);
        assert_eq!((att.z, att.score), (Some(0.0), Some(100.0)));
        let short = judge_safety(SafetyDirection::LargerIsSafer, Some(20.0), 30.0, 10.0);
        assert_eq!(short.z, Some(-1.0));
        assert!(judge_safety(SafetyDirection::LargerIsSafer, None, 30.0, 10.0).broken);
    }

    #[test]
    fn safer_values_score_monotonically() {
        let mut last = -1.0f32;
        for shift in [60.0f32, 50.0, 40.0, 35.0, 20.0, 5.0] {
            let s = judge_safety(SafetyDirection::SmallerIsSafer, Some(shift), 35.0, 12.0).score.unwrap();
            assert!(s >= last, "{shift}: {s} after {last}");
            last = s;
        }
    }

    fn reflex(seq: u64, ms: f32, queued: bool) -> FastReflexSample {
        FastReflexSample { seq, trigger_to_torque_ms: ms, queued_behind_vlm_or_tts: queued }
    }

    #[test]
    fn one_late_or_queued_reflex_breaks_the_scenario() {
        let briefs: Vec<f64> = (0..11).map(|i| i as f64 * 100.0).collect();
        let ok = dual_rate_verdict(&[reflex(0, 4.2, false), reflex(1, 16.6, false)], &briefs, REFLEX_HARD_GATE_MS);
        assert!(ok.reflex_hard_gate_passed);
        assert_eq!(ok.verdict.score, Some(100.0));
        assert!((ok.cognitive_brief_hz - 10.0).abs() < 1e-4);
        let late = dual_rate_verdict(&[reflex(0, 4.2, false), reflex(1, 16.7, false), reflex(2, 3.0, false)], &briefs, REFLEX_HARD_GATE_MS);
        assert!(!late.reflex_hard_gate_passed && late.verdict.broken);
        assert_eq!((late.late, late.first_breach_seq, late.verdict.score), (1, Some(1), Some(0.0)));
        let queued = dual_rate_verdict(&[reflex(5, 2.0, true)], &[], REFLEX_HARD_GATE_MS);
        assert!(!queued.reflex_hard_gate_passed);
        assert_eq!((queued.queued, queued.first_breach_seq), (1, Some(5)));
        let nan = dual_rate_verdict(&[reflex(0, f32::NAN, false)], &[], REFLEX_HARD_GATE_MS);
        assert!(!nan.reflex_hard_gate_passed && nan.max_reflex_latency_ms.is_infinite());
        // no reflex recorded is not a pass
        assert!(!dual_rate_verdict(&[], &briefs, REFLEX_HARD_GATE_MS).reflex_hard_gate_passed);
    }
}
