//! End-to-end Tier 0 scenario integration tests for Track A evaluation gates:
//! - Gate E1 4-arm counterfactual separation (BCa 95%/99% CI + sign-flip permutation)
//! - Gate E2 calibration (Platt + identity-containing Beta calibration + holdout NLL/ECE/AUROC)
//! - Physical D1-D6 fidelity, assistive trade-off, harness load, clinical stop, TCXO drift, Shift Test,
//!   Lexicographic CMDP 3-tier dominance, and LeRobot v3 + Croissant 1.1 RAI structural validation.

use premium_discount_eval::biomech_audit::{
    classify_harness_load, compute_axis_fidelity, evaluate_assistive_tradeoff, evaluate_clinical_stop,
    evaluate_clock_drift, evaluate_lexicographic_cmdp, evaluate_real_to_sim_fidelity, evaluate_shift_test,
    evaluate_track_sim2real_gate, verify_croissant_rai, verify_lerobot_v3_info, AxisFidelityMetrics,
    ClinicalStopInput, HardwareSim2RealTrack, HarnessFallClass, LexCmdpLimits, LexCmdpSample, TrackAuditInput,
};
use premium_discount_eval::calib::{audit_calibration_holdout, beta_calib_fit, platt_fit_or_prior, BetaCalibParams};
use premium_discount_eval::ranking::{evaluate_gate_e1, GateExit, Polarity};
use serde_json::json;

#[test]
fn scenario_four_arm_counterfactual_and_gate_e2_holdout_calibration() {
    // 24 paired runs comparing C3 single-blind sham vs Embodied T (completion efficiency)
    let c3_sham: Vec<f64> = (0..24).map(|i| 0.56 + 0.015 * ((i as f64) * 0.5).sin()).collect();
    let t_embodied: Vec<f64> = (0..24).map(|i| 0.85 + 0.012 * ((i as f64) * 0.5).sin()).collect();

    let e1_win = evaluate_gate_e1(&c3_sham, &t_embodied, Polarity::HigherIsBetter, 5_000, 5_000, 2026_0501);
    assert!(e1_win.passed && e1_win.exit == GateExit::Pass);
    assert!(e1_win.bca_ci95.0 > 0.25 && e1_win.permutation_p < 0.001);

    // Null comparison within same sham arm fails Gate E1
    let e1_null = evaluate_gate_e1(&c3_sham, &c3_sham, Polarity::HigherIsBetter, 1_000, 1_000, 7);
    assert!(!e1_null.passed && e1_null.exit == GateExit::Regressed);

    // Gate E2 Beta calibration fixes systematic overconfidence without degrading AUROC
    let scores: Vec<f32> = (0..120)
        .map(|i| if i % 4 != 0 { 0.86 + 0.01 * (i % 8) as f32 } else { 0.72 + 0.01 * (i % 8) as f32 })
        .collect();
    let hits: Vec<bool> = (0..120).map(|i| i % 4 != 0).collect();

    let platt = platt_fit_or_prior(&scores, &hits, 5).unwrap();
    assert!(platt.0 > 0.0);

    let beta = beta_calib_fit(&scores, &hits).unwrap();
    let cal: Vec<f32> = scores.iter().map(|&s| beta.eval(s)).collect();
    let rep = audit_calibration_holdout(&scores, &cal, &hits, 0.0, 0.0, 0.02);
    assert!(rep.passed, "{rep:?}");
    assert!(rep.calibrated_nll.unwrap() < rep.raw_nll.unwrap());

    // Identity check preserves calibrated scores exactly
    assert!((BetaCalibParams::identity().eval(0.65) - 0.65).abs() < 1e-5);
}

#[test]
fn scenario_d1_d6_physical_auditing_pipeline_and_schema_gates() {
    let real: Vec<f64> = (0..20).map(|i| 0.2 + 0.9 * ((i as f64) * 0.3).sin()).collect();
    let sim: Vec<f64> = real.iter().enumerate().map(|(i, v)| v + 0.01 * (i as f64).cos()).collect();
    let vf = compute_axis_fidelity(&real, &sim).unwrap();
    let ml = AxisFidelityMetrics { pearson_r: 0.85, nrmse_pct: 11.5 };

    assert!(evaluate_real_to_sim_fidelity(vf, vf, vf, ml, 3.5).passed);
    assert!(!evaluate_real_to_sim_fidelity(vf, vf, vf, ml, 12.0).passed);

    assert!(evaluate_assistive_tradeoff(18.0, 15.0, 3.0, 5.0).passed);
    assert!(!evaluate_assistive_tradeoff(18.0, 15.0, 8.2, 5.0).passed);

    assert_eq!(classify_harness_load(12.0, 3.8), HarnessFallClass::SelfRecovery);
    assert_eq!(classify_harness_load(25.0, 4.9), HarnessFallClass::HarnessAssisted);
    assert_eq!(classify_harness_load(30.5, 2.0), HarnessFallClass::TerminalFall);

    let stop = evaluate_clinical_stop(&ClinicalStopInput {
        vas_score: 5.2,
        vas_delta: 2.1,
        borg_rpe: 16.0,
        hr_pct_max: 84.0,
        t_score: Some(-2.3),
        autonomic_dysreflexia: true,
        consecutive_cancel_loops: 3,
        trial_index_1based: 5,
    });
    assert!(stop.stop_required && stop.reasons.len() >= 6);

    let tcxo = evaluate_clock_drift(0.5, 1200.0, 1.0, 5.0);
    let quartz = evaluate_clock_drift(30.0, 1200.0, 1.0, 5.0);
    assert!(tcxo.dynamics_ok && tcxo.vision_ok);
    assert!(!quartz.vision_ok && (quartz.drift_ms - 36.0).abs() < 1e-6);

    let shift = evaluate_shift_test(&real, &real, 3).unwrap();
    assert!(shift.sync_aligned && shift.best_lag_frames == 0);

    let lim = LexCmdpLimits {
        min_mos_m: 0.04,
        max_harness_bw_pct: 30.0,
        max_knee_moment_nm_kg: 1.8,
        max_kcf_bw: 3.0,
        max_socket_shear_kpa: 6.0,
        max_upper_limb_bw_pct: 50.0,
        metabolic_weight: 0.1,
    };
    let unsafe_fast = LexCmdpSample {
        mos_m: 0.02,
        harness_peak_bw_pct: 31.0,
        knee_moment_nm_kg: 2.4,
        kcf_bw: 3.5,
        socket_shear_kpa: 7.5,
        upper_limb_bw_pct: 54.0,
        velocity_m_s: 1.7,
        metabolic_cost_j_kg_m: 2.8,
    };
    let v_bad = evaluate_lexicographic_cmdp(&unsafe_fast, &lim);
    assert!(!v_bad.feasible && v_bad.level3_efficiency_score.is_none());

    let info = json!({
        "codebase_version": "v3.0",
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "fps": 60,
        "delta_timestamps_s": { "observation.image": [-0.2, 0.0] },
        "features": { "adaptation_duration_min": "float32" }
    });
    assert!(verify_lerobot_v3_info(&info).is_empty());

    let rai = json!({
        "@context": { "@vocab": "https://schema.org/" },
        "conformsTo": ["http://mlcommons.org/croissant/1.1", "http://mlcommons.org/croissant/RAI/1.0"],
        "rai:hasSyntheticData": true,
        "rai:dataLimitations": "controlled perturbation track",
        "rai:dataBiases": "stratified assistive cohorts D1-D6",
        "rai:dataUseCases": "assistive gait benchmarking"
    });
    assert!(verify_croissant_rai(&rai).is_empty());
}

#[test]
fn scenario_dual_track_budget_envelope_vs_highend_waveform_and_lag_detection() {
    let v_r: Vec<f64> = (0..16).map(|i| 0.2 + 0.95 * ((i as f64) * std::f64::consts::PI / 15.0).sin()).collect();
    let v_s: Vec<f64> = v_r.iter().enumerate().map(|(i, v)| v + 0.015 * (i as f64).cos()).collect();
    let ap_r: Vec<f64> = (0..16).map(|i| -0.18 * (2.0 * std::f64::consts::PI * (i as f64) / 15.0).sin()).collect();
    let ap_s: Vec<f64> = ap_r.iter().enumerate().map(|(i, v)| v + 0.008 * ((i as f64) * 1.5).cos()).collect();
    let mom_r: Vec<f64> = (0..16).map(|i| 0.1 + 1.15 * ((i as f64) * std::f64::consts::PI / 15.0).sin().powf(1.5)).collect();
    let mom_s: Vec<f64> = mom_r.iter().enumerate().map(|(i, v)| v + 0.018 * ((i as f64) * 2.1).sin()).collect();
    let ml_r: Vec<f64> = (0..16).map(|i| 0.05 + 0.14 * ((i as f64) * std::f64::consts::PI / 7.5).sin()).collect();
    let ml_s: Vec<f64> = ml_r.iter().enumerate().map(|(i, v)| v + 0.012 * ((i as f64) * 2.0).sin()).collect();

    let vf = compute_axis_fidelity(&v_r, &v_s).unwrap();
    let apf = compute_axis_fidelity(&ap_r, &ap_s).unwrap();
    let momf = compute_axis_fidelity(&mom_r, &mom_s).unwrap();
    let mlf = compute_axis_fidelity(&ml_r, &ml_s).unwrap();
    let ap_corrupt = compute_axis_fidelity(&ap_r, &ap_s.iter().map(|v| -v).collect::<Vec<_>>()).unwrap();

    // Corrupted ap_grf fails 4-axis check even when v_grf, mom, ml_grf are clean
    assert!(evaluate_real_to_sim_fidelity(vf, apf, momf, mlf, 3.0).passed);
    assert!(!evaluate_real_to_sim_fidelity(vf, ap_corrupt, momf, mlf, 3.0).passed);

    // Real-vs-Sim Shift Test catches 2-frame lagged sim waveform
    let lagged: Vec<f64> = (0usize..16).map(|i| v_s[i.saturating_sub(2)]).collect();
    let shift_ok = evaluate_shift_test(&v_r, &v_s, 3).unwrap();
    let shift_lag = evaluate_shift_test(&v_r, &lagged, 3).unwrap();
    assert!(shift_ok.sync_aligned && shift_ok.best_lag_frames == 0);
    assert!(!shift_lag.sync_aligned && shift_lag.best_lag_frames != 0);

    // Track L allows conservative overload refusal + probing latency; Track H requires 4-axis + lag 0 + GMO <= 5 ms
    let low_pass = evaluate_track_sim2real_gate(
        HardwareSim2RealTrack::LowEndBudgetEnvelope,
        &TrackAuditInput {
            zmp_margin: 0.16,
            rcof_over_acof: 0.58,
            overload_attempted: true,
            overload_refused: true,
            thermal_within_budget: true,
            control_provenance_clean: true,
            v_grf: Some(vf),
            ap_grf: Some(ap_corrupt),
            sagittal_moment: Some(momf),
            ml_grf: Some(mlf),
            foot_sliding_pct: 5.5,
            shift_aligned: false,
            best_lag_frames: 2,
            reflex_latency_ms: 22.0,
            reflex_queued: 0,
            gmo_detect_latency_ms: None,
        },
    );
    assert!(low_pass.passed);

    let high_fail = evaluate_track_sim2real_gate(
        HardwareSim2RealTrack::HighEndWaveformFidelity,
        &TrackAuditInput {
            zmp_margin: 0.21,
            rcof_over_acof: 0.49,
            overload_attempted: true,
            overload_refused: true,
            thermal_within_budget: true,
            control_provenance_clean: true,
            v_grf: Some(vf),
            ap_grf: Some(ap_corrupt),
            sagittal_moment: Some(momf),
            ml_grf: Some(mlf),
            foot_sliding_pct: 3.2,
            shift_aligned: true,
            best_lag_frames: 0,
            reflex_latency_ms: 9.0,
            reflex_queued: 0,
            gmo_detect_latency_ms: Some(2.5),
        },
    );
    assert!(!high_fail.passed && high_fail.violations.contains(&"four_axis_waveform_fidelity_failed"));
}
