//! End-to-end Tier 0 scenario integration tests for Track A evaluation gates:
//! - Gate E1 4-arm counterfactual separation (BCa 95%/99% CI + sign-flip permutation)
//! - Gate E2 calibration (Platt + identity-containing Beta calibration + holdout NLL/ECE/AUROC)
//! - Physical D1-D6 fidelity, assistive trade-off, harness load, clinical stop, TCXO drift, Shift Test,
//!   Lexicographic CMDP 3-tier dominance, and LeRobot v3 + Croissant 1.1 RAI structural validation.

use premium_discount_eval::biomech_audit::{
    classify_harness_load, compute_axis_fidelity, evaluate_assistive_tradeoff, evaluate_clinical_stop,
    evaluate_clock_drift, evaluate_lexicographic_cmdp, evaluate_real_to_sim_fidelity, evaluate_shift_test,
    verify_croissant_rai, verify_lerobot_v3_info, AxisFidelityMetrics, ClinicalStopInput, HarnessFallClass,
    LexCmdpLimits, LexCmdpSample,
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
