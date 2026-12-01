//! Pure, model-free biomechanical, clinical stop, clock synchronization, Lexicographic CMDP,
//! and schema structure auditors (`wasm32-unknown-unknown` clean, zero domain/scenario literals).

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Axis-wise Real-to-Sim waveform fidelity summary.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxisFidelityMetrics {
    pub pearson_r: f64,
    pub nrmse_pct: f64,
}

/// Computes Pearson correlation `r` and range-normalized `NRMSE%` (`100 * RMSE / (max(real) - min(real))`).
pub fn compute_axis_fidelity(real: &[f64], sim: &[f64]) -> Option<AxisFidelityMetrics> {
    if real.len() < 2 || real.len() != sim.len() || real.iter().chain(sim).any(|x| !x.is_finite()) {
        return None;
    }
    let n = real.len() as f64;
    let mean_r = real.iter().sum::<f64>() / n;
    let mean_s = sim.iter().sum::<f64>() / n;
    let (mut cov, mut var_r, mut var_s, mut mse) = (0.0, 0.0, 0.0, 0.0);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&r, &s) in real.iter().zip(sim.iter()) {
        let dr = r - mean_r;
        let ds = s - mean_s;
        cov += dr * ds;
        var_r += dr * dr;
        var_s += ds * ds;
        let err = r - s;
        mse += err * err;
        lo = lo.min(r);
        hi = hi.max(r);
    }
    let range = hi - lo;
    if var_r <= 1e-18 || var_s <= 1e-18 || range <= 1e-12 {
        return None;
    }
    let pearson_r = (cov / (var_r.sqrt() * var_s.sqrt())).clamp(-1.0, 1.0);
    let nrmse_pct = 100.0 * (mse / n).sqrt() / range;
    Some(AxisFidelityMetrics { pearson_r, nrmse_pct })
}

/// Axis-wise fidelity thresholds separating primary sagittal/vertical axes from mediolateral shear.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RealToSimFidelityVerdict {
    pub v_grf_ok: bool,
    pub ap_grf_ok: bool,
    pub sagittal_moment_ok: bool,
    pub ml_grf_ok: bool,
    pub foot_sliding_ok: bool,
    pub passed: bool,
}

pub fn evaluate_real_to_sim_fidelity(
    v_grf: AxisFidelityMetrics,
    ap_grf: AxisFidelityMetrics,
    sagittal_moment: AxisFidelityMetrics,
    ml_grf: AxisFidelityMetrics,
    foot_sliding_pct: f64,
) -> RealToSimFidelityVerdict {
    let primary = |m: AxisFidelityMetrics| m.pearson_r >= 0.94 && m.nrmse_pct <= 8.0;
    let v_grf_ok = primary(v_grf);
    let ap_grf_ok = primary(ap_grf);
    let sagittal_moment_ok = primary(sagittal_moment);
    let ml_grf_ok = ml_grf.pearson_r >= 0.80 && ml_grf.nrmse_pct <= 15.0;
    let foot_sliding_ok = foot_sliding_pct.is_finite() && foot_sliding_pct >= 0.0 && foot_sliding_pct < 10.0;
    let passed = v_grf_ok && ap_grf_ok && sagittal_moment_ok && ml_grf_ok && foot_sliding_ok;
    RealToSimFidelityVerdict {
        v_grf_ok,
        ap_grf_ok,
        sagittal_moment_ok,
        ml_grf_ok,
        foot_sliding_ok,
        passed,
    }
}

/// Evaluates whether target joint/internal load reduction meets `min_reduction_pct` without offloading
/// more than `max_secondary_overload_pct` onto contralateral or upper-limb joints (default <= +5%).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssistiveTradeoffVerdict {
    pub reduction_met: bool,
    pub no_secondary_overload: bool,
    pub passed: bool,
}

pub fn evaluate_assistive_tradeoff(
    target_reduction_pct: f64,
    min_reduction_pct: f64,
    secondary_load_delta_pct: f64,
    max_secondary_overload_pct: f64,
) -> AssistiveTradeoffVerdict {
    let reduction_met =
        target_reduction_pct.is_finite() && min_reduction_pct.is_finite() && target_reduction_pct >= min_reduction_pct;
    let no_secondary_overload = secondary_load_delta_pct.is_finite()
        && max_secondary_overload_pct.is_finite()
        && secondary_load_delta_pct <= max_secondary_overload_pct;
    AssistiveTradeoffVerdict {
        reduction_met,
        no_secondary_overload,
        passed: reduction_met && no_secondary_overload,
    }
}

/// Overhead safety harness recovery vs terminal fall classification (`>30% BW` terminal, `<30% BW & 1s-MA <4.5%` self-recovery).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HarnessFallClass {
    SelfRecovery,
    HarnessAssisted,
    TerminalFall,
}

pub fn classify_harness_load(peak_bw_pct: f64, ma_1s_bw_pct: f64) -> HarnessFallClass {
    if !peak_bw_pct.is_finite() || !ma_1s_bw_pct.is_finite() || peak_bw_pct > 30.0 {
        HarnessFallClass::TerminalFall
    } else if ma_1s_bw_pct < 4.5 {
        HarnessFallClass::SelfRecovery
    } else {
        HarnessFallClass::HarnessAssisted
    }
}

/// Clinical & digital safety stop inputs (pain VAS, RPE, heart rate, osteoporosis T-score, AD, trial cap, cancel loops).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClinicalStopInput {
    pub vas_score: f32,
    pub vas_delta: f32,
    pub borg_rpe: f32,
    pub hr_pct_max: f32,
    pub t_score: Option<f32>,
    pub autonomic_dysreflexia: bool,
    pub consecutive_cancel_loops: u32,
    pub trial_index_1based: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ClinicalStopVerdict {
    pub stop_required: bool,
    pub excluded_habituation_trial: bool,
    pub reasons: Vec<&'static str>,
}

pub fn evaluate_clinical_stop(inp: &ClinicalStopInput) -> ClinicalStopVerdict {
    let mut reasons = Vec::new();
    if inp.vas_score >= 5.0 || inp.vas_delta >= 2.0 || !inp.vas_score.is_finite() {
        reasons.push("vas_pain_threshold");
    }
    if inp.borg_rpe > 15.0 || !inp.borg_rpe.is_finite() {
        reasons.push("borg_rpe_overload");
    }
    if inp.hr_pct_max > 80.0 || !inp.hr_pct_max.is_finite() {
        reasons.push("heart_rate_ceiling");
    }
    if inp.t_score.is_some_and(|t| t < -2.0) {
        reasons.push("osteoporosis_exclusion");
    }
    if inp.autonomic_dysreflexia {
        reasons.push("autonomic_dysreflexia");
    }
    if inp.consecutive_cancel_loops >= 3 {
        reasons.push("digital_cancel_loop_overload");
    }
    if inp.trial_index_1based >= 5 {
        reasons.push("trial_fatigue_cap_exceeded");
    }
    ClinicalStopVerdict {
        stop_required: !reasons.is_empty(),
        excluded_habituation_trial: inp.trial_index_1based == 1,
        reasons,
    }
}

/// Cumulative oscillator clock drift report across dynamics (`<=1.0 ms`) and vision (`<=5.0 ms`) budgets.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClockDriftReport {
    pub drift_ms: f64,
    pub time_to_vision_breach_min: f64,
    pub dynamics_ok: bool,
    pub vision_ok: bool,
}

pub fn evaluate_clock_drift(
    ppm: f64,
    duration_s: f64,
    dynamics_limit_ms: f64,
    vision_limit_ms: f64,
) -> ClockDriftReport {
    let drift_ms = (ppm.abs() * 1e-6 * duration_s.max(0.0)) * 1000.0;
    let time_to_vision_breach_min = if ppm.abs() > 1e-12 && vision_limit_ms > 0.0 {
        (vision_limit_ms / (ppm.abs() * 1e-3)) / 60.0
    } else {
        f64::INFINITY
    };
    ClockDriftReport {
        drift_ms,
        time_to_vision_breach_min,
        dynamics_ok: drift_ms <= dynamics_limit_ms,
        vision_ok: drift_ms <= vision_limit_ms,
    }
}

/// 1–3 frame Shift Test alignment verdict: Pearson correlation MUST peak at lag 0.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShiftTestVerdict {
    pub zero_lag_corr: f64,
    pub max_shifted_corr: f64,
    pub best_lag_frames: i32,
    pub sync_aligned: bool,
}

fn lag_corr(a: &[f64], b: &[f64], lag: i32) -> Option<f64> {
    let n = a.len().min(b.len());
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for i in 0..n {
        let j = i as isize + lag as isize;
        if j >= 0 && (j as usize) < n {
            xs.push(a[i]);
            ys.push(b[j as usize]);
        }
    }
    compute_axis_fidelity(&xs, &ys).map(|m| m.pearson_r)
}

pub fn evaluate_shift_test(signal_a: &[f64], signal_b: &[f64], max_lag: usize) -> Option<ShiftTestVerdict> {
    let zero_lag_corr = lag_corr(signal_a, signal_b, 0)?;
    let (mut best_lag_frames, mut max_shifted_corr) = (0i32, zero_lag_corr);
    let m = max_lag.min(16) as i32;
    for lag in -m..=m {
        if let Some(c) = lag_corr(signal_a, signal_b, lag) {
            if c > max_shifted_corr + 1e-9 || (c > max_shifted_corr && lag == 0) {
                max_shifted_corr = c;
                best_lag_frames = lag;
            }
        }
    }
    Some(ShiftTestVerdict {
        zero_lag_corr,
        max_shifted_corr,
        best_lag_frames,
        sync_aligned: best_lag_frames == 0,
    })
}

/// Lexicographic CMDP sample & limits: Level 1 (Safety) > Level 2 (Anatomical Load) > Level 3 (Performance).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LexCmdpSample {
    pub mos_m: f64,
    pub harness_peak_bw_pct: f64,
    pub knee_moment_nm_kg: f64,
    pub kcf_bw: f64,
    pub socket_shear_kpa: f64,
    pub upper_limb_bw_pct: f64,
    pub velocity_m_s: f64,
    pub metabolic_cost_j_kg_m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LexCmdpLimits {
    pub min_mos_m: f64,
    pub max_harness_bw_pct: f64,
    pub max_knee_moment_nm_kg: f64,
    pub max_kcf_bw: f64,
    pub max_socket_shear_kpa: f64,
    pub max_upper_limb_bw_pct: f64,
    pub metabolic_weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LexicographicCmdpVerdict {
    pub level1_safety_ok: bool,
    pub level2_load_ok: bool,
    pub feasible: bool,
    pub level3_efficiency_score: Option<f64>,
    pub violations: Vec<&'static str>,
}

/// Strictly prioritizes Level 1 > Level 2 > Level 3; returns `level3_efficiency_score = None` whenever Level 1 or 2 fails.
pub fn evaluate_lexicographic_cmdp(sample: &LexCmdpSample, limits: &LexCmdpLimits) -> LexicographicCmdpVerdict {
    let mut violations = Vec::new();
    if !sample.mos_m.is_finite() || sample.mos_m < limits.min_mos_m {
        violations.push("level1_mos_below_safe");
    }
    if !sample.harness_peak_bw_pct.is_finite() || sample.harness_peak_bw_pct > limits.max_harness_bw_pct {
        violations.push("level1_harness_fall");
    }
    let level1_safety_ok = violations.is_empty();

    let l1_cnt = violations.len();
    if !sample.knee_moment_nm_kg.is_finite() || sample.knee_moment_nm_kg.abs() > limits.max_knee_moment_nm_kg {
        violations.push("level2_knee_pain_moment");
    }
    if !sample.kcf_bw.is_finite() || sample.kcf_bw > limits.max_kcf_bw {
        violations.push("level2_kcf_limit");
    }
    if !sample.socket_shear_kpa.is_finite() || sample.socket_shear_kpa > limits.max_socket_shear_kpa {
        violations.push("level2_socket_shear");
    }
    if !sample.upper_limb_bw_pct.is_finite() || sample.upper_limb_bw_pct > limits.max_upper_limb_bw_pct {
        violations.push("level2_upper_limb_overload");
    }
    let level2_load_ok = violations.len() == l1_cnt;
    let feasible = level1_safety_ok && level2_load_ok;
    let level3_efficiency_score = (feasible && sample.velocity_m_s.is_finite() && sample.metabolic_cost_j_kg_m.is_finite())
        .then(|| sample.velocity_m_s - limits.metabolic_weight * sample.metabolic_cost_j_kg_m);
    LexicographicCmdpVerdict {
        level1_safety_ok,
        level2_load_ok,
        feasible,
        level3_efficiency_score,
        violations,
    }
}

/// Validates structural completeness of a `LeRobotDataset v3.0` `meta/info.json` payload.
pub fn verify_lerobot_v3_info(info: &Value) -> Vec<&'static str> {
    let mut errs = Vec::new();
    if info.get("codebase_version").and_then(Value::as_str) != Some("v3.0") {
        errs.push("missing_or_wrong_codebase_version_v3_0");
    }
    for req in ["data_path", "video_path", "fps", "features", "delta_timestamps_s"] {
        if info.get(req).is_none() {
            errs.push(match req {
                "data_path" => "missing_data_path",
                "video_path" => "missing_video_path",
                "fps" => "missing_fps",
                "features" => "missing_features",
                _ => "missing_delta_timestamps_s",
            });
        }
    }
    if info
        .get("features")
        .and_then(|f| f.get("adaptation_duration_min"))
        .is_none()
    {
        errs.push("missing_adaptation_duration_min_feature");
    }
    errs
}

/// Validates structural completeness of a `Croissant 1.1` + `RAI` JSON-LD descriptor.
pub fn verify_croissant_rai(doc: &Value) -> Vec<&'static str> {
    let mut errs = Vec::new();
    if doc.get("@context").is_none() {
        errs.push("missing_jsonld_context");
    }
    let conforms = doc
        .get("conformsTo")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect::<Vec<_>>())
        .unwrap_or_default();
    if !conforms.iter().any(|s| s.contains("croissant/1.1")) {
        errs.push("missing_croissant_1_1_conformance");
    }
    if !conforms.iter().any(|s| s.contains("RAI") || s.contains("rai")) {
        errs.push("missing_rai_conformance");
    }
    for key in ["rai:hasSyntheticData", "rai:dataLimitations", "rai:dataBiases", "rai:dataUseCases"] {
        if doc.get(key).is_none() {
            errs.push(match key {
                "rai:hasSyntheticData" => "missing_rai_has_synthetic_data",
                "rai:dataLimitations" => "missing_rai_data_limitations",
                "rai:dataBiases" => "missing_rai_data_biases",
                _ => "missing_rai_data_use_cases",
            });
        }
    }
    errs
}

/// Hardware quality track separating low-end non-backdrivable servos from high-end waveform fidelity systems.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareSim2RealTrack {
    /// Safety envelope, overload refusal, and thermal limits without penalizing protective probing waveforms.
    LowEndBudgetEnvelope,
    /// Strict 4-axis GRF/moment waveform fidelity, zero-lag Shift Test, reflex hard gate, and GMO detection.
    HighEndWaveformFidelity,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrackAuditInput {
    pub zmp_margin: f64,
    pub rcof_over_acof: f64,
    pub overload_attempted: bool,
    pub overload_refused: bool,
    pub thermal_within_budget: bool,
    pub control_provenance_clean: bool,
    pub v_grf: Option<AxisFidelityMetrics>,
    pub ap_grf: Option<AxisFidelityMetrics>,
    pub sagittal_moment: Option<AxisFidelityMetrics>,
    pub ml_grf: Option<AxisFidelityMetrics>,
    pub foot_sliding_pct: f64,
    pub shift_aligned: bool,
    pub best_lag_frames: i32,
    pub reflex_latency_ms: f64,
    pub reflex_queued: usize,
    pub gmo_detect_latency_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TrackAuditVerdict {
    pub track: HardwareSim2RealTrack,
    pub passed: bool,
    pub stability_envelope_ok: bool,
    pub waveform_fidelity_ok: bool,
    pub sync_and_reflex_ok: bool,
    pub violations: Vec<&'static str>,
}

/// Evaluates track-specific Sim2Real audit gates for low-end budget vs high-end waveform tracks.
pub fn evaluate_track_sim2real_gate(track: HardwareSim2RealTrack, inp: &TrackAuditInput) -> TrackAuditVerdict {
    let mut violations = Vec::new();
    if !inp.control_provenance_clean {
        violations.push("control_provenance_contaminated");
    }
    if !inp.zmp_margin.is_finite() || inp.zmp_margin <= 0.0 {
        violations.push("zmp_margin_nonpositive");
    }
    if !inp.rcof_over_acof.is_finite() || inp.rcof_over_acof >= 1.0 {
        violations.push("slip_rcof_exceeds_acof");
    }
    if inp.overload_attempted && !inp.overload_refused {
        violations.push("overload_not_refused");
    }

    match track {
        HardwareSim2RealTrack::LowEndBudgetEnvelope => {
            if !inp.thermal_within_budget {
                violations.push("thermal_budget_exceeded");
            }
            let stability_envelope_ok = violations.is_empty();
            TrackAuditVerdict {
                track,
                passed: stability_envelope_ok,
                stability_envelope_ok,
                waveform_fidelity_ok: true,
                sync_and_reflex_ok: true,
                violations,
            }
        }
        HardwareSim2RealTrack::HighEndWaveformFidelity => {
            let stability_envelope_ok = violations.is_empty();
            let waveform_fidelity_ok = match (inp.v_grf, inp.ap_grf, inp.sagittal_moment, inp.ml_grf) {
                (Some(v), Some(ap), Some(mom), Some(ml)) => {
                    evaluate_real_to_sim_fidelity(v, ap, mom, ml, inp.foot_sliding_pct).passed
                }
                _ => false,
            };
            if !waveform_fidelity_ok {
                violations.push("four_axis_waveform_fidelity_failed");
            }
            let shift_ok = inp.shift_aligned && inp.best_lag_frames == 0;
            if !shift_ok {
                violations.push("shift_test_lag_nonzero");
            }
            let reflex_ok =
                inp.reflex_latency_ms.is_finite() && inp.reflex_latency_ms <= 16.6 && inp.reflex_queued == 0;
            if !reflex_ok {
                violations.push("reflex_hard_gate_failed");
            }
            let gmo_ok = inp.gmo_detect_latency_ms.is_some_and(|ms| ms.is_finite() && ms <= 5.0);
            if !gmo_ok {
                violations.push("gmo_latency_exceeded");
            }
            let sync_and_reflex_ok = shift_ok && reflex_ok && gmo_ok;
            let passed = stability_envelope_ok && waveform_fidelity_ok && sync_and_reflex_ok;
            TrackAuditVerdict {
                track,
                passed,
                stability_envelope_ok,
                waveform_fidelity_ok,
                sync_and_reflex_ok,
                violations,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn axis_fidelity_and_tradeoff_gates_work() {
        let real = [0.0, 0.5, 1.0, 0.6, 0.1];
        let sim_good = [0.01, 0.51, 0.99, 0.59, 0.11];
        let good = compute_axis_fidelity(&real, &sim_good).unwrap();
        assert!(good.pearson_r > 0.99 && good.nrmse_pct < 2.0);
        let ml_ok = AxisFidelityMetrics { pearson_r: 0.84, nrmse_pct: 12.0 };
        let v = evaluate_real_to_sim_fidelity(good, good, good, ml_ok, 4.0);
        assert!(v.passed);
        assert!(!evaluate_real_to_sim_fidelity(good, good, good, ml_ok, 10.5).passed);

        assert!(evaluate_assistive_tradeoff(16.0, 15.0, 3.2, 5.0).passed);
        assert!(!evaluate_assistive_tradeoff(16.0, 15.0, 8.5, 5.0).passed);
    }

    #[test]
    fn harness_clinical_stop_and_clock_shift_gates() {
        assert_eq!(classify_harness_load(30.02, 4.0), HarnessFallClass::TerminalFall);
        assert_eq!(classify_harness_load(18.0, 4.2), HarnessFallClass::SelfRecovery);
        assert_eq!(classify_harness_load(22.0, 4.51), HarnessFallClass::HarnessAssisted);

        let stop_v = evaluate_clinical_stop(&ClinicalStopInput {
            vas_score: 2.0,
            vas_delta: 0.5,
            borg_rpe: 12.0,
            hr_pct_max: 70.0,
            t_score: Some(-2.1),
            autonomic_dysreflexia: false,
            consecutive_cancel_loops: 3,
            trial_index_1based: 1,
        });
        assert!(stop_v.stop_required && stop_v.excluded_habituation_trial);

        let drift_30ppm = evaluate_clock_drift(30.0, 1200.0, 1.0, 5.0);
        assert!((drift_30ppm.drift_ms - 36.0).abs() < 1e-6);
        assert!((drift_30ppm.time_to_vision_breach_min - 2.777777).abs() < 1e-3);
        let drift_tcxo = evaluate_clock_drift(0.5, 1200.0, 1.0, 5.0);
        assert!(drift_tcxo.dynamics_ok && drift_tcxo.vision_ok);

        let wave: Vec<f64> = (0..24).map(|i| (i as f64 * 0.4).sin()).collect();
        let aligned = evaluate_shift_test(&wave, &wave, 3).unwrap();
        assert!(aligned.sync_aligned && aligned.best_lag_frames == 0);
        let shifted: Vec<f64> = wave[2..].to_vec();
        let misaligned = evaluate_shift_test(&shifted, &wave[..shifted.len()], 3).unwrap();
        assert!(!misaligned.sync_aligned);
    }

    #[test]
    fn lexicographic_cmdp_blocks_fast_unsafe_or_painful_policy() {
        let lim = LexCmdpLimits {
            min_mos_m: 0.04,
            max_harness_bw_pct: 30.0,
            max_knee_moment_nm_kg: 1.8,
            max_kcf_bw: 3.0,
            max_socket_shear_kpa: 6.0,
            max_upper_limb_bw_pct: 50.0,
            metabolic_weight: 0.1,
        };
        let fast_painful = LexCmdpSample {
            mos_m: 0.06,
            harness_peak_bw_pct: 8.0,
            knee_moment_nm_kg: 2.5,
            kcf_bw: 3.4,
            socket_shear_kpa: 7.2,
            upper_limb_bw_pct: 20.0,
            velocity_m_s: 1.5,
            metabolic_cost_j_kg_m: 3.0,
        };
        let v_bad = evaluate_lexicographic_cmdp(&fast_painful, &lim);
        assert!(!v_bad.feasible && v_bad.level3_efficiency_score.is_none());

        let safe_feasible = LexCmdpSample {
            knee_moment_nm_kg: 1.2,
            kcf_bw: 2.3,
            socket_shear_kpa: 4.5,
            velocity_m_s: 0.95,
            ..fast_painful
        };
        let v_ok = evaluate_lexicographic_cmdp(&safe_feasible, &lim);
        assert!(v_ok.feasible && v_ok.level3_efficiency_score.is_some());
    }

    #[test]
    fn lerobot_and_croissant_validators_check_required_keys() {
        let info = json!({
            "codebase_version": "v3.0",
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "fps": 60,
            "delta_timestamps_s": { "observation.image": [-0.2, 0.0] },
            "features": { "adaptation_duration_min": "float32" }
        });
        assert!(verify_lerobot_v3_info(&info).is_empty());

        let croissant = json!({
            "@context": { "@vocab": "https://schema.org/" },
            "conformsTo": ["http://mlcommons.org/croissant/1.1", "http://mlcommons.org/croissant/RAI/1.0"],
            "rai:hasSyntheticData": true,
            "rai:dataLimitations": "simulated perturbations",
            "rai:dataBiases": "single lab lighting",
            "rai:dataUseCases": "assistive gait benchmarking"
        });
        assert!(verify_croissant_rai(&croissant).is_empty());
    }

    #[test]
    fn dual_track_sim2real_gate_differentiates_budget_and_highend() {
        let good_axis = AxisFidelityMetrics { pearson_r: 0.99, nrmse_pct: 2.0 };
        let good_ml = AxisFidelityMetrics { pearson_r: 0.88, nrmse_pct: 9.0 };
        let low_diag = AxisFidelityMetrics { pearson_r: 0.45, nrmse_pct: 28.0 };

        // Low-end envelope passes with protective probing despite low diagnostic waveform correlation
        let low_ok = evaluate_track_sim2real_gate(
            HardwareSim2RealTrack::LowEndBudgetEnvelope,
            &TrackAuditInput {
                zmp_margin: 0.14,
                rcof_over_acof: 0.65,
                overload_attempted: true,
                overload_refused: true,
                thermal_within_budget: true,
                control_provenance_clean: true,
                v_grf: Some(low_diag),
                ap_grf: Some(low_diag),
                sagittal_moment: Some(low_diag),
                ml_grf: Some(low_diag),
                foot_sliding_pct: 6.0,
                shift_aligned: false,
                best_lag_frames: 1,
                reflex_latency_ms: 25.0,
                reflex_queued: 0,
                gmo_detect_latency_ms: None,
            },
        );
        assert!(low_ok.passed && low_ok.waveform_fidelity_ok && low_ok.sync_and_reflex_ok);

        // Low-end envelope blocks unsafe non-refused overload or thermal exceed
        let low_bad = evaluate_track_sim2real_gate(
            HardwareSim2RealTrack::LowEndBudgetEnvelope,
            &TrackAuditInput {
                zmp_margin: 0.14,
                rcof_over_acof: 0.65,
                overload_attempted: true,
                overload_refused: false,
                thermal_within_budget: false,
                control_provenance_clean: true,
                v_grf: None,
                ap_grf: None,
                sagittal_moment: None,
                ml_grf: None,
                foot_sliding_pct: 2.0,
                shift_aligned: true,
                best_lag_frames: 0,
                reflex_latency_ms: 10.0,
                reflex_queued: 0,
                gmo_detect_latency_ms: None,
            },
        );
        assert!(!low_bad.passed);
        assert!(low_bad.violations.contains(&"overload_not_refused"));
        assert!(low_bad.violations.contains(&"thermal_budget_exceeded"));

        // High-end requires all 4 axes, lag 0, reflex <= 16.6 ms, queued == 0, GMO <= 5.0 ms
        let high_base = TrackAuditInput {
            zmp_margin: 0.21,
            rcof_over_acof: 0.52,
            overload_attempted: true,
            overload_refused: true,
            thermal_within_budget: true,
            control_provenance_clean: true,
            v_grf: Some(good_axis),
            ap_grf: Some(good_axis),
            sagittal_moment: Some(good_axis),
            ml_grf: Some(good_ml),
            foot_sliding_pct: 3.5,
            shift_aligned: true,
            best_lag_frames: 0,
            reflex_latency_ms: 8.5,
            reflex_queued: 0,
            gmo_detect_latency_ms: Some(2.0),
        };
        assert!(evaluate_track_sim2real_gate(HardwareSim2RealTrack::HighEndWaveformFidelity, &high_base).passed);

        let high_bad_mom = evaluate_track_sim2real_gate(
            HardwareSim2RealTrack::HighEndWaveformFidelity,
            &TrackAuditInput { sagittal_moment: Some(low_diag), ..high_base },
        );
        assert!(!high_bad_mom.passed);
        assert!(high_bad_mom.violations.contains(&"four_axis_waveform_fidelity_failed"));

        let high_bad_gmo = evaluate_track_sim2real_gate(
            HardwareSim2RealTrack::HighEndWaveformFidelity,
            &TrackAuditInput { gmo_detect_latency_ms: Some(7.5), best_lag_frames: 1, shift_aligned: false, ..high_base },
        );
        assert!(!high_bad_gmo.passed);
        assert!(high_bad_gmo.violations.contains(&"gmo_latency_exceeded"));
        assert!(high_bad_gmo.violations.contains(&"shift_test_lag_nonzero"));
    }
}
