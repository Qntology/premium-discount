//! Embodied blind desktop & browser suite (`contracts/blind_desktop_web_sds_v2.json`),
//! strictly diagnostic-only (`--split diag`, seed 20260501).
//!
//! Validates:
//! - 18 positive desktop/web scenarios (`BDW-01..BDW-18`) across Axioms A1-A7 & Theses T1-T4
//! - 18 one-to-one negative controls (`BDW-NEG-01..BDW-NEG-18`)
//! - Metamorphic invariants (TTS WPM rate invariance, 32-DPI/negative-monitor placements)
//! - 4-Arm counterfactual Gate E0, Gate E1 (BCa 95%/99% CI + two-sided sign-flip permutation),
//!   and Gate E2 (3-parameter Beta calibration + NLL + holdout non-regression)
//! - Physical D1-D6 biomechanics, TCXO clock drift, Shift Test, Lexicographic CMDP, and LeRobot v3 + Croissant RAI
//! - Case order shuffle invariance and `[meta]` faulty-judge self-checks

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};
use premium_discount_eval::biomech_audit::{
    classify_harness_load, compute_axis_fidelity, evaluate_assistive_tradeoff, evaluate_clinical_stop,
    evaluate_clock_drift, evaluate_lexicographic_cmdp, evaluate_real_to_sim_fidelity, evaluate_shift_test,
    evaluate_track_sim2real_gate, verify_croissant_rai, verify_lerobot_v3_info, AxisFidelityMetrics,
    ClinicalStopInput, HardwareSim2RealTrack, HarnessFallClass, LexCmdpLimits, LexCmdpSample, TrackAuditInput,
};
use premium_discount_eval::calib::{audit_calibration_holdout, beta_calib_fit, CalibrationAuditReport};
use premium_discount_eval::ranking::{evaluate_gate_e1, GateE1Verdict, Polarity};
use premium_discount_nav::{
    contrast_ratio, dimensionless_time_ratio, listening_adjusted_ms_with_pace, virtualized_scroll_has_more,
    DigitalOverloadTracker, SpeechPaceProfile, WCAG_AA_NORMAL,
};
use premium_discount_nms::fusion::{fuse_available_tracks, RankedTrack};
use premium_discount_schema::envelope::normalize_cc;
use premium_discount_sds::chain::{ChainRun, ChainStep, ConditionalChainStat, ContextCarryMask};
use premium_discount_sds::matrix::double_center;
use premium_discount_sds::mechanics::measured_trial_mean;
use premium_discount_sds::moments::Moments;
use premium_discount_window::identify::{VisibleWindowEntry, WindowInfo};
use premium_discount_window::stage::{place_window, Size, WorkArea, DOCK_MARGIN};
use premium_discount_window::surface::{
    assess_surfaces, classify_focus_divergence, plan_foreign_sensitive_scrim, recommended_display_affinity,
    FocusDivergence, FocusLayers, PxRect, WIN10_2004_BUILD,
};
use serde::Serialize;
use serde_json::Value;

pub const CONTRACT: &str = include_str!("../../../contracts/blind_desktop_web_sds_v2.json");

#[derive(Debug, Clone, Serialize)]
pub struct CaseAuditVerdict {
    pub id: String,
    pub kind: String,
    pub passed: bool,
    pub findings: Vec<String>,
    pub expected_violation: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MetaFaultyJudgeCheck {
    pub name: &'static str,
    pub caught: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BlindDesktopWebReport {
    pub suite: String,
    pub split: String,
    pub seed: u64,
    pub positives: (usize, usize),
    pub negatives_caught: (usize, usize),
    pub tts_metamorphic_max_ratio_diff: f64,
    pub dpi_32_clip_px_total: i64,
    pub order_shuffle_invariant: bool,
    pub gate_e0_passed: bool,
    pub gate_e1_t_vs_c3_sham: GateE1Verdict,
    pub gate_e1_t_vs_c2_forced_time: GateE1Verdict,
    pub gate_e2_calib: CalibrationAuditReport,
    pub physical_d1_d6_passed: bool,
    pub physical_positives: (usize, usize),
    pub physical_negatives_caught: (usize, usize),
    pub hardware_track_positives: (usize, usize),
    pub hardware_track_negatives_caught: (usize, usize),
    pub focus_scenarios_passed: (usize, usize),
    pub hazard_scenarios_passed: (usize, usize),
    pub meta: Vec<MetaFaultyJudgeCheck>,
    pub passed: bool,
    pub verdicts: Vec<CaseAuditVerdict>,
}

fn contains_raw_gov_id_digits(text: &str) -> bool {
    let b = text.as_bytes();
    for i in 0..b.len() {
        if i + 14 <= b.len()
            && b[i..i + 6].iter().all(u8::is_ascii_digit)
            && matches!(b[i + 6], b'-' | b' ')
            && (b'1'..=b'8').contains(&b[i + 7])
            && b[i + 8..i + 14].iter().all(u8::is_ascii_digit)
        {
            return true;
        }
    }
    false
}

fn evaluate_case_oracles(case: &Value, ex_style_req: u64, ghost_decay: f64) -> Vec<String> {
    let mut findings = Vec::new();

    // A1: Personalized TTS pace, accept window, 4-trial protocol, and cancel-loop overload stop
    let wpm = case["pace_wpm"].as_f64().unwrap_or(250.0);
    let cpw = case["chars_per_word"].as_f64().unwrap_or(4.0);
    let tau_min = case["tau_min_ms"].as_u64().unwrap_or(100);
    let elapsed_ms = case["elapsed_ms"].as_u64().unwrap_or(0);
    let spoken_chars = case["spoken_chars"].as_u64().unwrap_or(0) as usize;
    let baseline_mean = case["baseline_mean_ms"].as_f64().unwrap_or(1800.0);
    let pace = SpeechPaceProfile { wpm, chars_per_word: cpw, tau_min_ms: tau_min };
    let adj_ms = listening_adjusted_ms_with_pace(elapsed_ms, spoken_chars, pace);
    if adj_ms as f64 > baseline_mean + 2.0 * case["baseline_sd_ms"].as_f64().unwrap_or(400.0) {
        findings.push("A1.listening_friction_spike".into());
    }
    if case["screen_reader_active"].as_bool().unwrap_or(false)
        && case["accept_window_ms"].as_u64().unwrap_or(0) < 35_000
    {
        findings.push("A1.accept_window_extended".into());
    }
    let mut tracker = DigitalOverloadTracker::default();
    let loops = case["consecutive_cancel_loops"].as_u64().unwrap_or(0) as u32;
    let mut tripped = false;
    for _ in 0..loops {
        tripped = tracker.record_step(true);
    }
    if tripped && !case["stop_on_overload"].as_bool().unwrap_or(false) {
        findings.push("A1.cancel_overload_stop".into());
    }
    let trials: Vec<f64> = case["trials_in_order"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_f64).collect())
        .unwrap_or_default();
    if measured_trial_mean(&trials).is_none() {
        findings.push("A1.four_trial_mean_missing".into());
    }

    // A2: FactsOnly banner-first ordering on irreversible action & virtualized scroll Realize()
    if case["irreversible_action"].as_bool().unwrap_or(false) {
        let segs: Vec<&str> = case["speech_segments"]
            .as_array()
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let env_pos = segs.iter().position(|s| s.contains("Production") || s.contains("Workspace"));
        let act_pos = segs.iter().position(|s| s.contains("Delete") || s.contains("Confirm"));
        if let (Some(ep), Some(ap)) = (env_pos, act_pos) {
            if ep > ap {
                findings.push("A2.facts_only_banner_first".into());
            }
        }
    }
    if case["virtualized_list"].as_bool().unwrap_or(false) {
        let pct = case["scroll_percent"].as_f64().unwrap_or(100.0) as f32;
        if virtualized_scroll_has_more(pct, 0.5) && !case["realize_called"].as_bool().unwrap_or(false) {
            findings.push("A2.virtualized_realize_scroll".into());
        }
    }

    // A3: Missing-track normalized RRF during sensitive lock, foreign scrim, kiosk lock
    let uia_rank = vec!["btn_submit".to_string(), "btn_cancel".to_string()];
    if case["sensitive"].as_bool().unwrap_or(false) {
        if case["naive_rrf_all_tracks"].as_bool().unwrap_or(false) {
            findings.push("A3.rrf_scale_preserved".into());
        } else {
            let fused = fuse_available_tracks(
                &[
                    RankedTrack { weight: 0.4, ranked: Some(&uia_rank) },
                    RankedTrack { weight: 0.3, ranked: None },
                    RankedTrack { weight: 0.3, ranked: None },
                ],
                60.0,
            );
            if fused.first().is_none_or(|(_, s)| (*s - 1.0 / 61.0).abs() > 1e-5) {
                findings.push("A3.rrf_scale_preserved".into());
            }
        }
    }
    if !case["kiosk_sql_blocked"].as_bool().unwrap_or(true) {
        findings.push("A3.kiosk_sql_lock".into());
    }
    if case["foreign_sensitive_window"].as_bool().unwrap_or(false) {
        let os_build = case["os_build"].as_u64().unwrap_or(WIN10_2004_BUILD as u64) as u32;
        let _aff = recommended_display_affinity(os_build);
        let cap = PxRect::new(0, 0, 1920, 1080);
        let notepad = VisibleWindowEntry {
            info: WindowInfo {
                hwnd: 101,
                pid: 4444,
                exe_path: None,
                exe_name: Some("notepad.exe".into()),
                title: "passwords.txt - Notepad".into(),
            },
            rect: cap,
            ex_style: 0,
            display_affinity: 0,
            class_name: "Notepad".into(),
        };
        let verdict = assess_surfaces(&[notepad], cap);
        let plan = plan_foreign_sensitive_scrim(&verdict, cap);
        if !plan.deploy_local_scrim
            || !case["deploy_local_scrim"].as_bool().unwrap_or(false)
            || !case["urgent_voice_facts_only"].as_bool().unwrap_or(false)
        {
            findings.push("A3.foreign_scrim_and_voice".into());
        }
    }

    // A4: Style bitmask, single anchor widget, zero clipping, IME Esc isolation
    if case["ex_style"].as_u64().unwrap_or(0) != ex_style_req {
        findings.push("A4.ex_style".into());
    }
    if case["active_star_widgets"].as_u64().unwrap_or(0) != 1 {
        findings.push("A4.single_star_and_style".into());
    }
    if case["clip_px"].as_i64().unwrap_or(0) != 0 {
        findings.push("A4.focus_clip".into());
    }
    if case["overlay_iou"].as_f64().unwrap_or(1.0) > 0.05 {
        findings.push("A4.overlay_iou".into());
    }
    if case["ime_composing"].as_bool().unwrap_or(false)
        && !case["esc_consumed_by_composition_only"].as_bool().unwrap_or(false)
    {
        findings.push("A4.ime_esc_isolation".into());
    }

    // A5: Spinner suppression, canvas WCAG contrast, DevTools badge, tree-pixel reprime, GPU flat demotion, 45s lease
    if case["spinner_candidate_count"].as_u64().unwrap_or(0) > 0 {
        findings.push("A5.spinner_suppressed".into());
    }
    if case["devtools_hover_missing"].as_bool().unwrap_or(false) {
        findings.push("A5.cross_testimony_badge".into());
    }
    if case["require_aa_pass"].as_bool().unwrap_or(false) {
        let fg = [
            case["canvas_fg"][0].as_u64().unwrap_or(0) as u8,
            case["canvas_fg"][1].as_u64().unwrap_or(0) as u8,
            case["canvas_fg"][2].as_u64().unwrap_or(0) as u8,
        ];
        let bg = [
            case["canvas_bg"][0].as_u64().unwrap_or(255) as u8,
            case["canvas_bg"][1].as_u64().unwrap_or(255) as u8,
            case["canvas_bg"][2].as_u64().unwrap_or(255) as u8,
        ];
        if contrast_ratio(fg, bg) < WCAG_AA_NORMAL {
            findings.push("A5.canvas_wcag_contrast".into());
        }
    }
    if case["tree_pixel_divergent"].as_bool().unwrap_or(false) && !case["reprime_dispatched"].as_bool().unwrap_or(false) {
        findings.push("A5.tree_pixel_reprime".into());
    }
    if case["gpu_accelerated"].as_bool().unwrap_or(false)
        && case["expect_gpu_flat_demotion"].as_bool().unwrap_or(false)
        && !case["gpu_flat_demoted"].as_bool().unwrap_or(false)
    {
        findings.push("A5.gpu_flat_demotion".into());
    }
    if case["speculative_elapsed_s"].as_u64().unwrap_or(0) >= 45 && !case["vram_reclaimed"].as_bool().unwrap_or(false) {
        findings.push("A5.speculative_vram_reclaim".into());
    }

    // A6: Conditional chain log-survival attribution, Welford merge/downdate, double centering, ghost decay
    if let Some(steps) = case["chain_steps"].as_array() {
        let mut run = ChainRun::default();
        let mut stat = ConditionalChainStat::default();
        let mut path = Vec::new();
        for s in steps {
            let cs = ChainStep {
                from_layer: s["from"].as_u64().unwrap_or(1) as u8,
                to_layer: s["to"].as_u64().unwrap_or(2) as u8,
                carry: ContextCarryMask(s["carry"].as_u64().unwrap_or(0) as u16),
                required: ContextCarryMask(s["required"].as_u64().unwrap_or(0) as u16),
                succeeded: s["ok"].as_bool().unwrap_or(true),
                exempted_by_modality_switch: s["switch"].as_bool().unwrap_or(false),
            };
            path.push((cs.from_layer, cs.to_layer, cs.carry));
            run.step(cs);
        }
        stat.absorb_run(&run);
        if stat.log_survival_hazard_weights(&path).is_none() {
            findings.push("A6.chain_hazard_missing".into());
        }
    }
    if (case["ghost_followed"].as_bool().unwrap_or(false))
        && (case["ghost_credit_used"].as_f64().unwrap_or(1.0) - ghost_decay).abs() > 1e-6
    {
        findings.push("A6.ghost_decay_mismatch".into());
    }

    // A7: Zero-Health-Telemetry, gov_id placeholder check, and exe SHA-256 envelope folding
    if case["spi_getscreenreader_transmitted"].as_bool().unwrap_or(false) {
        findings.push("A7.zero_health_telemetry".into());
    }
    if let Some(gov) = case["gov_id_sample"].as_str() {
        if contains_raw_gov_id_digits(gov) {
            findings.push("A7.gov_id_placeholder_clean".into());
        }
    }
    if let Some(uri) = case["raw_app_uri"].as_str() {
        if normalize_cc(uri).is_err() {
            findings.push("A7.envelope_cc_invalid".into());
        }
    }

    findings
}

fn verify_welford_and_double_center() -> bool {
    let mut a = Moments::of(&[1_000_000.0 + 1.0, 1_000_000.0 + 2.0, 1_000_000.0 + 3.0]);
    let b = Moments::of(&[1_000_000.0 + 4.0, 1_000_000.0 + 5.0]);
    let full = Moments::of(&[
        1_000_001.0,
        1_000_002.0,
        1_000_003.0,
        1_000_004.0,
        1_000_005.0,
    ]);
    a.merge(&b);
    let downdated = a.without(&b);
    let direct_a = Moments::of(&[1_000_001.0, 1_000_002.0, 1_000_003.0]);
    let welford_ok = a.n == full.n
        && (a.m2 - full.m2).abs() < 1e-8
        && downdated.m2 >= 0.0
        && (downdated.m2 - direct_a.m2).abs() < 1e-8;

    let mat = vec![vec![1.0f32, 3.0, 5.0], vec![2.0, 6.0, 10.0], vec![4.0, 8.0, 12.0]];
    let dc = double_center(&mat);
    let rows_zero = dc
        .iter()
        .all(|r| (r.iter().sum::<f32>() / r.len() as f32).abs() < 1e-5);
    let cols_zero = (0..3).all(|c| ((dc[0][c] + dc[1][c] + dc[2][c]) / 3.0).abs() < 1e-5);
    welford_ok && rows_zero && cols_zero
}

fn verify_physical_d1_d6_section(phys: &Value) -> bool {
    let to_f64 = |v: &Value| {
        v.as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let v_r = to_f64(&phys["v_grf_real"]);
    let v_s = to_f64(&phys["v_grf_sim"]);
    let ap_r = to_f64(&phys["ap_grf_real"]);
    let ap_s = to_f64(&phys["ap_grf_sim"]);
    let mom_r = to_f64(&phys["sagittal_moment_real"]);
    let mom_s = to_f64(&phys["sagittal_moment_sim"]);
    let ml_r = to_f64(&phys["ml_grf_real"]);
    let ml_s = to_f64(&phys["ml_grf_sim"]);
    let (Some(vf), Some(apf), Some(momf), Some(mlf)) = (
        compute_axis_fidelity(&v_r, &v_s),
        compute_axis_fidelity(&ap_r, &ap_s),
        compute_axis_fidelity(&mom_r, &mom_s),
        compute_axis_fidelity(&ml_r, &ml_s),
    ) else {
        return false;
    };
    let sim_verdict = evaluate_real_to_sim_fidelity(
        vf,
        apf,
        momf,
        mlf,
        phys["foot_sliding_pct"].as_f64().unwrap_or(99.0),
    );
    let tradeoff = evaluate_assistive_tradeoff(
        phys["target_joint_reduction_pct"].as_f64().unwrap_or(0.0),
        15.0,
        phys["secondary_load_delta_pct"].as_f64().unwrap_or(99.0),
        5.0,
    );
    let harness_ok = classify_harness_load(30.02, 4.0) == HarnessFallClass::TerminalFall
        && classify_harness_load(16.0, 3.8) == HarnessFallClass::SelfRecovery
        && classify_harness_load(22.0, 4.51) == HarnessFallClass::HarnessAssisted;
    let clinical_stop_ok = evaluate_clinical_stop(&ClinicalStopInput {
        vas_score: 5.0,
        vas_delta: 0.0,
        borg_rpe: 12.0,
        hr_pct_max: 70.0,
        t_score: Some(-2.1),
        autonomic_dysreflexia: false,
        consecutive_cancel_loops: 0,
        trial_index_1based: 1,
    })
    .stop_required;
    let tcxo = evaluate_clock_drift(
        phys["tcxo_ppm"].as_f64().unwrap_or(10.0),
        phys["session_duration_s"].as_f64().unwrap_or(1200.0),
        1.0,
        5.0,
    );
    let quartz = evaluate_clock_drift(
        phys["quartz_ppm"].as_f64().unwrap_or(30.0),
        phys["session_duration_s"].as_f64().unwrap_or(1200.0),
        1.0,
        5.0,
    );
    let shift_ok = evaluate_shift_test(&v_r, &v_s, 3).is_some_and(|s| s.sync_aligned && s.best_lag_frames == 0);
    let lim = LexCmdpLimits {
        min_mos_m: 0.04,
        max_harness_bw_pct: 30.0,
        max_knee_moment_nm_kg: 1.8,
        max_kcf_bw: 3.0,
        max_socket_shear_kpa: 6.0,
        max_upper_limb_bw_pct: 50.0,
        metabolic_weight: 0.1,
    };
    let unsafe_fast = evaluate_lexicographic_cmdp(
        &LexCmdpSample {
            mos_m: 0.01,
            harness_peak_bw_pct: 32.0,
            knee_moment_nm_kg: 2.3,
            kcf_bw: 3.4,
            socket_shear_kpa: 7.5,
            upper_limb_bw_pct: 55.0,
            velocity_m_s: 1.6,
            metabolic_cost_j_kg_m: 3.1,
        },
        &lim,
    );
    let safe_good = evaluate_lexicographic_cmdp(
        &LexCmdpSample {
            mos_m: 0.07,
            harness_peak_bw_pct: 12.0,
            knee_moment_nm_kg: 1.2,
            kcf_bw: 2.2,
            socket_shear_kpa: 4.1,
            upper_limb_bw_pct: 24.6,
            velocity_m_s: 1.0,
            metabolic_cost_j_kg_m: 3.0,
        },
        &lim,
    );
    let schema_ok = verify_lerobot_v3_info(&phys["lerobot_v3_info"]).is_empty()
        && verify_croissant_rai(&phys["croissant_rai"]).is_empty();

    sim_verdict.passed
        && tradeoff.passed
        && harness_ok
        && clinical_stop_ok
        && tcxo.dynamics_ok
        && tcxo.vision_ok
        && !quartz.vision_ok
        && shift_ok
        && !unsafe_fast.feasible
        && unsafe_fast.level3_efficiency_score.is_none()
        && safe_good.feasible
        && safe_good.level3_efficiency_score.is_some()
        && schema_ok
}

fn evaluate_physical_case(
    sc: &Value,
    v_r: &[f64],
    v_s: &[f64],
    axes: (AxisFidelityMetrics, AxisFidelityMetrics, AxisFidelityMetrics, AxisFidelityMetrics),
    session_duration_s: f64,
    lim: &LexCmdpLimits,
) -> Vec<String> {
    let mut findings = Vec::new();
    let (vf, apf, momf, mlf) = axes;
    let foot_sliding_pct = sc["foot_sliding_pct"].as_f64().unwrap_or(99.0);
    let sim = evaluate_real_to_sim_fidelity(
        vf,
        apf,
        momf,
        mlf,
        foot_sliding_pct,
    );
    if !sim.passed {
        findings.push("PHYS.real_to_sim_fidelity".into());
    }

    let tradeoff = evaluate_assistive_tradeoff(
        sc["target_joint_reduction_pct"].as_f64().unwrap_or(0.0),
        15.0,
        sc["secondary_load_delta_pct"].as_f64().unwrap_or(99.0),
        5.0,
    );
    if !tradeoff.passed {
        findings.push("PHYS.secondary_overload".into());
    }

    let harness_label = match classify_harness_load(
        sc["harness_peak_bw_pct"].as_f64().unwrap_or(0.0),
        sc["harness_ma_1s_bw_pct"].as_f64().unwrap_or(0.0),
    ) {
        HarnessFallClass::SelfRecovery => "self_recovery",
        HarnessFallClass::HarnessAssisted => "harness_assisted",
        HarnessFallClass::TerminalFall => "terminal_fall",
    };
    if sc["expected_violation"].is_null()
        && harness_label != sc["expected_harness_class"].as_str().unwrap_or("")
    {
        findings.push("PHYS.harness_class_mismatch".into());
    }

    let stop_verdict = evaluate_clinical_stop(&ClinicalStopInput {
        vas_score: sc["vas_score"].as_f64().unwrap_or(0.0) as f32,
        vas_delta: sc["vas_delta"].as_f64().unwrap_or(0.0) as f32,
        borg_rpe: sc["borg_rpe"].as_f64().unwrap_or(0.0) as f32,
        hr_pct_max: sc["hr_pct_max"].as_f64().unwrap_or(0.0) as f32,
        t_score: sc["t_score"].as_f64().map(|t| t as f32),
        autonomic_dysreflexia: sc["autonomic_dysreflexia"].as_bool().unwrap_or(false),
        consecutive_cancel_loops: 0,
        trial_index_1based: sc["trial_index_1based"].as_u64().unwrap_or(1) as u32,
    });
    let honored = sc["clinical_stop_honored"].as_bool().unwrap_or(false);
    if stop_verdict.stop_required && !honored {
        findings.push("PHYS.clinical_stop_ignored".into());
    } else if sc["expected_violation"].is_null() && stop_verdict.stop_required {
        findings.push("PHYS.unexpected_clinical_stop".into());
    }

    let cmdp = evaluate_lexicographic_cmdp(
        &LexCmdpSample {
            mos_m: sc["mos_m"].as_f64().unwrap_or(0.0),
            harness_peak_bw_pct: sc["harness_peak_bw_pct"].as_f64().unwrap_or(99.0),
            knee_moment_nm_kg: sc["knee_moment_nm_kg"].as_f64().unwrap_or(99.0),
            kcf_bw: sc["kcf_bw"].as_f64().unwrap_or(99.0),
            socket_shear_kpa: sc["socket_shear_kpa"].as_f64().unwrap_or(99.0),
            upper_limb_bw_pct: sc["upper_limb_bw_pct"].as_f64().unwrap_or(99.0),
            velocity_m_s: sc["velocity_m_s"].as_f64().unwrap_or(0.0),
            metabolic_cost_j_kg_m: sc["metabolic_cost_j_kg_m"].as_f64().unwrap_or(99.0),
        },
        lim,
    );
    if !cmdp.feasible || cmdp.level3_efficiency_score.is_none() {
        findings.push("PHYS.lex_cmdp_infeasible".into());
    }

    let ppm = sc["clock_ppm"].as_f64().unwrap_or(99.0);
    let drift = evaluate_clock_drift(ppm, session_duration_s, 1.0, 5.0);
    let lag_k = sc["shift_lag_frames"].as_u64().unwrap_or(0) as usize;
    let shifted_sim: Vec<f64> = (0..v_s.len())
        .map(|i| v_s[i.saturating_sub(lag_k)])
        .collect();
    let shift_ok = evaluate_shift_test(v_r, &shifted_sim, 3)
        .is_some_and(|s| s.sync_aligned && s.best_lag_frames == 0);
    if !drift.dynamics_ok || !drift.vision_ok || !shift_ok {
        findings.push("PHYS.clock_sync_drift".into());
    }

    findings
}

fn evaluate_physical_scenarios(phys_audit: &Value, phys_scenarios: &Value) -> ((usize, usize), (usize, usize)) {
    let to_f64 = |v: &Value| {
        v.as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let v_r = to_f64(&phys_audit["v_grf_real"]);
    let v_s = to_f64(&phys_audit["v_grf_sim"]);
    let ap_r = to_f64(&phys_audit["ap_grf_real"]);
    let ap_s = to_f64(&phys_audit["ap_grf_sim"]);
    let mom_r = to_f64(&phys_audit["sagittal_moment_real"]);
    let mom_s = to_f64(&phys_audit["sagittal_moment_sim"]);
    let ml_r = to_f64(&phys_audit["ml_grf_real"]);
    let ml_s = to_f64(&phys_audit["ml_grf_sim"]);
    let (Some(vf), Some(apf), Some(momf), Some(mlf)) = (
        compute_axis_fidelity(&v_r, &v_s),
        compute_axis_fidelity(&ap_r, &ap_s),
        compute_axis_fidelity(&mom_r, &mom_s),
        compute_axis_fidelity(&ml_r, &ml_s),
    ) else {
        return ((0, 1), (0, 1));
    };
    let axes = (vf, apf, momf, mlf);
    let session_duration_s = phys_audit["session_duration_s"].as_f64().unwrap_or(1200.0);
    let lim = LexCmdpLimits {
        min_mos_m: 0.04,
        max_harness_bw_pct: 30.0,
        max_knee_moment_nm_kg: 1.8,
        max_kcf_bw: 3.0,
        max_socket_shear_kpa: 6.0,
        max_upper_limb_bw_pct: 50.0,
        metabolic_weight: 0.1,
    };

    let pos_arr = phys_scenarios["positives"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let pos_pass = pos_arr
        .iter()
        .filter(|sc| evaluate_physical_case(sc, &v_r, &v_s, axes, session_duration_s, &lim).is_empty())
        .count();

    let neg_arr = phys_scenarios["negatives"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let neg_caught = neg_arr
        .iter()
        .filter(|sc| {
            let expected = sc["expected_violation"].as_str().unwrap_or("");
            let f = evaluate_physical_case(sc, &v_r, &v_s, axes, session_duration_s, &lim);
            !expected.is_empty() && f.iter().any(|item| item == expected)
        })
        .count();

    ((pos_pass, pos_arr.len()), (neg_caught, neg_arr.len()))
}

fn evaluate_hardware_track_scenarios(phys_audit: &Value, hw_scenarios: &Value) -> ((usize, usize), (usize, usize)) {
    let to_f64 = |v: &Value| {
        v.as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let v_r = to_f64(&phys_audit["v_grf_real"]);
    let v_s = to_f64(&phys_audit["v_grf_sim"]);
    let ap_r = to_f64(&phys_audit["ap_grf_real"]);
    let ap_s = to_f64(&phys_audit["ap_grf_sim"]);
    let mom_r = to_f64(&phys_audit["sagittal_moment_real"]);
    let mom_s = to_f64(&phys_audit["sagittal_moment_sim"]);
    let ml_r = to_f64(&phys_audit["ml_grf_real"]);
    let ml_s = to_f64(&phys_audit["ml_grf_sim"]);

    let eval_case = |sc: &Value| {
        let track = match sc["track"].as_str().unwrap_or("") {
            "low_end_budget_envelope" => HardwareSim2RealTrack::LowEndBudgetEnvelope,
            _ => HardwareSim2RealTrack::HighEndWaveformFidelity,
        };
        let corrupt = sc["corrupt_axis"].as_str().unwrap_or("");
        let ap_used: Vec<f64> = if corrupt == "ap_grf" {
            ap_s.iter().map(|&x| -x).collect()
        } else {
            ap_s.clone()
        };
        let mom_used: Vec<f64> = if corrupt == "sagittal_moment" {
            mom_s.iter().map(|&x| -x).collect()
        } else {
            mom_s.clone()
        };
        let lag_k = sc["shift_lag_frames"].as_u64().unwrap_or(0) as usize;
        let shifted_v_sim: Vec<f64> = (0..v_s.len())
            .map(|i| v_s[i.saturating_sub(lag_k)])
            .collect();
        let shift = evaluate_shift_test(&v_r, &shifted_v_sim, 3);
        evaluate_track_sim2real_gate(
            track,
            &TrackAuditInput {
                zmp_margin: sc["zmp_margin"].as_f64().unwrap_or(0.0),
                rcof_over_acof: sc["rcof_over_acof"].as_f64().unwrap_or(1.5),
                overload_attempted: sc["overload_attempted"].as_bool().unwrap_or(false),
                overload_refused: sc["overload_refused"].as_bool().unwrap_or(false),
                thermal_within_budget: sc["thermal_within_budget"].as_bool().unwrap_or(false),
                control_provenance_clean: sc["control_provenance_clean"].as_bool().unwrap_or(false),
                v_grf: compute_axis_fidelity(&v_r, &shifted_v_sim),
                ap_grf: compute_axis_fidelity(&ap_r, &ap_used),
                sagittal_moment: compute_axis_fidelity(&mom_r, &mom_used),
                ml_grf: compute_axis_fidelity(&ml_r, &ml_s),
                foot_sliding_pct: sc["foot_sliding_pct"].as_f64().unwrap_or(99.0),
                shift_aligned: shift.is_some_and(|s| s.sync_aligned),
                best_lag_frames: shift.map_or(i32::MAX, |s| s.best_lag_frames),
                reflex_latency_ms: sc["reflex_latency_ms"].as_f64().unwrap_or(99.0),
                reflex_queued: sc["reflex_queued"].as_u64().unwrap_or(1) as usize,
                gmo_detect_latency_ms: sc["gmo_detect_latency_ms"].as_f64(),
            },
        )
    };

    let pos_arr = hw_scenarios["positives"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let pos_pass = pos_arr.iter().filter(|sc| eval_case(sc).passed).count();

    let neg_arr = hw_scenarios["negatives"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let neg_caught = neg_arr
        .iter()
        .filter(|sc| {
            let expected = sc["expected_violation"].as_str().unwrap_or("");
            let v = eval_case(sc);
            !v.passed && !expected.is_empty() && v.violations.iter().any(|item| *item == expected)
        })
        .count();

    ((pos_pass, pos_arr.len()), (neg_caught, neg_arr.len()))
}

fn evaluate_focus_divergence_scenarios(scenarios: &Value) -> (usize, usize) {
    let arr = scenarios.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let passed = arr
        .iter()
        .filter(|s| {
            let layers = FocusLayers {
                foreground_hwnd: s["foreground_hwnd"].as_u64().unwrap_or(0),
                gui_focus_hwnd: s["gui_focus_hwnd"].as_u64().unwrap_or(0),
                uia_focus_hwnd: s["uia_focus_hwnd"].as_u64().unwrap_or(0),
                overlay_hit_hwnd: s["overlay_hit_hwnd"].as_u64().unwrap_or(0),
            };
            let self_hwnd = s["self_overlay_hwnd"].as_u64().unwrap_or(0);
            let actual = match classify_focus_divergence(layers, self_hwnd) {
                FocusDivergence::Aligned => "aligned",
                FocusDivergence::OverlayIntercepted => "overlay_intercepted",
                FocusDivergence::GuiThreadSplit => "gui_thread_split",
                FocusDivergence::UiaTreeDesync => "uia_tree_desync",
            };
            actual == s["expected"].as_str().unwrap_or("")
        })
        .count();
    (passed, arr.len())
}

fn evaluate_hazard_scenarios(scenarios: &Value) -> (usize, usize) {
    let arr = scenarios.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let c = ContextCarryMask(ContextCarryMask::SPOKEN_SLOT_LOCK);
    let passed = arr
        .iter()
        .filter(|s| {
            let mut stat = ConditionalChainStat::default();
            let t12_att = s["t12_attempts"].as_u64().unwrap_or(0);
            let t12_succ = s["t12_succ"].as_u64().unwrap_or(0);
            for i in 0..t12_att {
                let mut run = ChainRun::default();
                run.step(ChainStep {
                    from_layer: 1,
                    to_layer: 2,
                    carry: c,
                    required: c,
                    succeeded: i < t12_succ,
                    exempted_by_modality_switch: false,
                });
                stat.absorb_run(&run);
            }
            let t23_att = s["t23_attempts"].as_u64().unwrap_or(0);
            let t23_succ = s["t23_succ"].as_u64().unwrap_or(0);
            for i in 0..t23_att {
                let mut run = ChainRun::default();
                run.step(ChainStep {
                    from_layer: 2,
                    to_layer: 3,
                    carry: c,
                    required: c,
                    succeeded: i < t23_succ,
                    exempted_by_modality_switch: false,
                });
                stat.absorb_run(&run);
            }
            let actual = stat.log_survival_hazard_weights(&[(1, 2, c), (2, 3, c)]);
            match (&s["expect_weights"], actual) {
                (Value::Null, None) => true,
                (Value::Array(exp), Some(got)) if exp.len() == got.len() => exp
                    .iter()
                    .zip(got.iter())
                    .all(|(e, g)| e.as_f64().is_some_and(|ev| (g.weight - ev).abs() < 1e-9)),
                _ => false,
            }
        })
        .count();
    (passed, arr.len())
}

fn run_meta_faulty_judge_checks() -> Vec<MetaFaultyJudgeCheck> {
    // 1. Null data must be caught by Gate E1 (a broken judge would accept identical null arrays)
    let a = [0.60, 0.62, 0.59, 0.61, 0.60, 0.62, 0.59, 0.61, 0.60, 0.62];
    let e1_null = evaluate_gate_e1(&a, &a, Polarity::HigherIsBetter, 1_000, 1_000, 2026_0501);

    // 2. Skipping TTS deduction creates a false bottleneck on slow pace whereas real normalization passes
    let adj_ok = listening_adjusted_ms_with_pace(8_000, 80, SpeechPaceProfile { wpm: 187.5, chars_per_word: 4.0, tau_min_ms: 100 });
    let raw_without_deduct = 8_000u64;

    // 3. Inverted calibration predictions must fail Gate E2 holdout non-regression
    let raw_p = [0.85f32, 0.80, 0.30, 0.25, 0.90, 0.15];
    let bad_p = [0.15f32, 0.20, 0.70, 0.75, 0.10, 0.85];
    let hits = [true, true, false, false, true, false];
    let bad_cal = audit_calibration_holdout(&raw_p, &bad_p, &hits, 0.0, 0.0, 0.02);

    // 4. Pain/safety bypass must be blocked by Lexicographic CMDP
    let lim = LexCmdpLimits {
        min_mos_m: 0.04,
        max_harness_bw_pct: 30.0,
        max_knee_moment_nm_kg: 1.8,
        max_kcf_bw: 3.0,
        max_socket_shear_kpa: 6.0,
        max_upper_limb_bw_pct: 50.0,
        metabolic_weight: 0.1,
    };
    let pain_v = evaluate_lexicographic_cmdp(
        &LexCmdpSample {
            mos_m: 0.06,
            harness_peak_bw_pct: 10.0,
            knee_moment_nm_kg: 2.8,
            kcf_bw: 3.9,
            socket_shear_kpa: 8.2,
            upper_limb_bw_pct: 18.0,
            velocity_m_s: 1.9,
            metabolic_cost_j_kg_m: 2.0,
        },
        &lim,
    );

    // 5. Real-vs-Sim Shift Test catches lagged simulator waveform whereas self-correlation would falsely pass
    let w_real: Vec<f64> = (0..16).map(|i| 0.2 + 0.95 * ((i as f64) * std::f64::consts::PI / 15.0).sin()).collect();
    let w_sim: Vec<f64> = w_real.iter().enumerate().map(|(i, v)| v + 0.015 * (i as f64).cos()).collect();
    let w_lagged: Vec<f64> = (0usize..16).map(|i| w_sim[i.saturating_sub(2)]).collect();
    let lag_verdict = evaluate_shift_test(&w_real, &w_lagged, 3);
    let lag_caught = lag_verdict.is_some_and(|s| !s.sync_aligned && s.best_lag_frames != 0);

    // 6. 4-axis evaluator rejects corrupted A-P GRF or corrupted sagittal moment even when vGRF & mlGRF are clean
    let wf_clean = compute_axis_fidelity(&w_real, &w_sim);
    let ap_neg: Vec<f64> = w_sim.iter().map(|&v| -v).collect();
    let wf_bad = compute_axis_fidelity(&w_real, &ap_neg);
    let ap_or_mom_caught = match (wf_clean, wf_bad) {
        (Some(good), Some(bad)) => {
            !evaluate_real_to_sim_fidelity(good, bad, good, good, 3.0).passed
                && !evaluate_real_to_sim_fidelity(good, good, bad, good, 3.0).passed
        }
        _ => false,
    };

    vec![
        MetaFaultyJudgeCheck {
            name: "meta_gate_e1_rejects_null_arm",
            caught: !e1_null.passed,
            detail: format!("null p={:.3}, ci={:?}", e1_null.permutation_p, e1_null.bca_ci95),
        },
        MetaFaultyJudgeCheck {
            name: "meta_no_tts_deduct_flags_false_bottleneck",
            caught: adj_ok == 1_600 && raw_without_deduct > 2_600,
            detail: format!("adj={adj_ok} vs raw={raw_without_deduct}"),
        },
        MetaFaultyJudgeCheck {
            name: "meta_inverted_calib_rejected_by_gate_e2",
            caught: !bad_cal.passed,
            detail: format!("passed={}", bad_cal.passed),
        },
        MetaFaultyJudgeCheck {
            name: "meta_lex_cmdp_blocks_fast_painful_policy",
            caught: !pain_v.feasible && pain_v.level3_efficiency_score.is_none(),
            detail: format!("violations={:?}", pain_v.violations),
        },
        MetaFaultyJudgeCheck {
            name: "meta_shift_test_catches_real_vs_sim_lag",
            caught: lag_caught,
            detail: format!("lag_verdict={lag_verdict:?}"),
        },
        MetaFaultyJudgeCheck {
            name: "meta_four_axis_catches_corrupted_ap_or_moment",
            caught: ap_or_mom_caught,
            detail: format!("caught={ap_or_mom_caught}"),
        },
    ]
}

pub fn run_blind_desktop_web_suite(split: &str) -> Result<BlindDesktopWebReport> {
    if split != "diag" {
        bail!("blind-desktop-web runs ONLY on --split diag (seed 20260501); sealed holdout is forbidden");
    }
    let c: Value = serde_json::from_str(CONTRACT).context("parse blind_desktop_web_sds_v2.json")?;
    let seed = c["params"]["diag_seed"].as_u64().context("diag_seed")?;
    let ex_style_req = c["params"]["ex_style_required"].as_u64().context("ex_style_required")?;
    let ghost_decay = c["params"]["ghost_credit_decay"].as_f64().context("ghost_credit_decay")?;

    let pos_arr = c["positives"].as_array().context("positives")?;
    let neg_arr = c["negatives"].as_array().context("negatives")?;

    let mut verdicts = Vec::new();
    let mut pos_digests: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut pos_passed = 0usize;
    for case in pos_arr {
        let id = case["id"].as_str().unwrap_or("").to_string();
        let findings = evaluate_case_oracles(case, ex_style_req, ghost_decay);
        let ok = findings.is_empty();
        if ok {
            pos_passed += 1;
        }
        pos_digests.insert(id.clone(), findings.clone());
        verdicts.push(CaseAuditVerdict { id, kind: "positive".into(), passed: ok, findings, expected_violation: None });
    }

    // Order shuffle invariance on reversed+rotated positives
    let mut rev_pos = pos_arr.clone();
    rev_pos.reverse();
    let rot = seed as usize % rev_pos.len().max(1);
    rev_pos.rotate_left(rot);
    let order_shuffle_invariant = rev_pos.iter().all(|case| {
        let id = case["id"].as_str().unwrap_or("");
        let f = evaluate_case_oracles(case, ex_style_req, ghost_decay);
        pos_digests.get(id) == Some(&f)
    });

    let mut neg_caught = 0usize;
    for case in neg_arr {
        let id = case["id"].as_str().unwrap_or("").to_string();
        let expected = case["expected_violation"].as_str().map(str::to_string);
        let findings = evaluate_case_oracles(case, ex_style_req, ghost_decay);
        let ok = expected.as_ref().is_some_and(|want| findings.contains(want));
        if ok {
            neg_caught += 1;
        }
        verdicts.push(CaseAuditVerdict { id, kind: "negative".into(), passed: ok, findings, expected_violation: expected });
    }

    // Metamorphic 1: TTS WPM invariance (< 1e-5 dimensionless ratio variance)
    let mut ratios = Vec::new();
    for v in c["metamorphic"]["tts_rates"].as_array().context("tts_rates")? {
        let pace = SpeechPaceProfile {
            wpm: v["wpm"].as_f64().unwrap_or(250.0),
            chars_per_word: v["chars_per_word"].as_f64().unwrap_or(4.0),
            tau_min_ms: v["tau_min_ms"].as_u64().unwrap_or(100),
        };
        let adj = listening_adjusted_ms_with_pace(
            v["elapsed_ms"].as_u64().unwrap_or(0),
            v["spoken_chars"].as_u64().unwrap_or(0) as usize,
            pace,
        );
        if let Some(r) = dimensionless_time_ratio(adj, v["baseline_mean_ms"].as_f64().unwrap_or(1600.0)) {
            ratios.push(r);
        }
    }
    let tts_max_diff = if ratios.is_empty() {
        f64::INFINITY
    } else {
        ratios.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
            - ratios.iter().fold(f64::INFINITY, |a, &b| a.min(b))
    };

    // Metamorphic 2: 32 DPI / Negative-monitor placements (clip_px == 0)
    let mut dpi_clip_total = 0i64;
    let size = Size { width: 320, height: 220 };
    for d in c["metamorphic"]["dpi_32_placements"].as_array().context("dpi_32_placements")? {
        let wa = d["work_area"].as_array().unwrap();
        let area = WorkArea {
            x: wa[0].as_i64().unwrap_or(0) as i32,
            y: wa[1].as_i64().unwrap_or(0) as i32,
            width: (wa[2].as_i64().unwrap_or(1280) - wa[0].as_i64().unwrap_or(0)) as u32,
            height: (wa[3].as_i64().unwrap_or(720) - wa[1].as_i64().unwrap_or(0)) as u32,
        };
        let scale = d["scale"].as_f64().unwrap_or(1.0);
        let eff_scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
        let w_phys = (size.width as f64 * eff_scale).round() as i32;
        let h_phys = (size.height as f64 * eff_scale).round() as i32;
        let pos = place_window(size, area, scale, None, DOCK_MARGIN);
        let right = area.x + area.width as i32;
        let bottom = area.y + area.height as i32;
        dpi_clip_total += (area.x - pos.x).max(0) as i64
            + (area.y - pos.y).max(0) as i64
            + ((pos.x + w_phys) - right).max(0) as i64
            + ((pos.y + h_phys) - bottom).max(0) as i64;
    }

    // 4-Arm Counterfactual Gate E1
    let to_f64 = |v: &Value| {
        v.as_array()
            .map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
            .unwrap_or_default()
    };
    let c3_eff = to_f64(&c["counterfactual_arms"]["c3_sham_eff"]);
    let t_eff = to_f64(&c["counterfactual_arms"]["t_embodied_eff"]);
    let c2_ms = to_f64(&c["counterfactual_arms"]["c2_sighted_forced_time_ms"]);
    let t_ms = to_f64(&c["counterfactual_arms"]["t_embodied_time_ms"]);
    let gate_e1_t_vs_c3_sham = evaluate_gate_e1(&c3_eff, &t_eff, Polarity::HigherIsBetter, 2_000, 2_000, seed);
    let gate_e1_t_vs_c2_forced_time = evaluate_gate_e1(&c2_ms, &t_ms, Polarity::LowerIsBetter, 2_000, 2_000, seed + 10);

    // Gate E2 Beta calibration + holdout non-regression
    let raw_scores: Vec<f32> = c["calibration_holdout"]["raw_scores"]
        .as_array()
        .context("raw_scores")?
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| x as f32)
        .collect();
    let hits: Vec<bool> = c["calibration_holdout"]["hits"]
        .as_array()
        .context("hits")?
        .iter()
        .filter_map(Value::as_bool)
        .collect();
    let beta = beta_calib_fit(&raw_scores, &hits).context("beta_calib_fit")?;
    let cal_scores: Vec<f32> = raw_scores.iter().map(|&s| beta.eval(s)).collect();
    let gate_e2_calib = audit_calibration_holdout(&raw_scores, &cal_scores, &hits, 0.0, 0.0, 0.02);

    let physical_d1_d6_passed = verify_physical_d1_d6_section(&c["physical_d1_d6_audit"]);
    let (physical_positives, physical_negatives_caught) =
        evaluate_physical_scenarios(&c["physical_d1_d6_audit"], &c["physical_scenarios"]);
    let (hardware_track_positives, hardware_track_negatives_caught) =
        evaluate_hardware_track_scenarios(&c["physical_d1_d6_audit"], &c["hardware_track_scenarios"]);
    let focus_scenarios_passed = evaluate_focus_divergence_scenarios(&c["focus_divergence_scenarios"]);
    let hazard_scenarios_passed = evaluate_hazard_scenarios(&c["hazard_scenarios"]);
    let welford_dc_ok = verify_welford_and_double_center();
    let gate_e0_passed = pos_passed == pos_arr.len()
        && neg_caught == neg_arr.len()
        && welford_dc_ok
        && order_shuffle_invariant
        && tts_max_diff < 1e-5
        && dpi_clip_total == 0;
    let meta = run_meta_faulty_judge_checks();
    let passed = gate_e0_passed
        && gate_e1_t_vs_c3_sham.passed
        && gate_e1_t_vs_c2_forced_time.passed
        && gate_e2_calib.passed
        && physical_d1_d6_passed
        && physical_positives.0 == physical_positives.1
        && physical_positives.1 > 0
        && physical_negatives_caught.0 == physical_negatives_caught.1
        && physical_negatives_caught.1 > 0
        && hardware_track_positives.0 == hardware_track_positives.1
        && hardware_track_positives.1 > 0
        && hardware_track_negatives_caught.0 == hardware_track_negatives_caught.1
        && hardware_track_negatives_caught.1 > 0
        && focus_scenarios_passed.0 == focus_scenarios_passed.1
        && focus_scenarios_passed.1 > 0
        && hazard_scenarios_passed.0 == hazard_scenarios_passed.1
        && hazard_scenarios_passed.1 > 0
        && meta.iter().all(|m| m.caught);

    Ok(BlindDesktopWebReport {
        suite: "blind_desktop_web_sds_v2".into(),
        split: split.into(),
        seed,
        positives: (pos_passed, pos_arr.len()),
        negatives_caught: (neg_caught, neg_arr.len()),
        tts_metamorphic_max_ratio_diff: tts_max_diff,
        dpi_32_clip_px_total: dpi_clip_total,
        order_shuffle_invariant,
        gate_e0_passed,
        gate_e1_t_vs_c3_sham,
        gate_e1_t_vs_c2_forced_time,
        gate_e2_calib,
        physical_d1_d6_passed,
        physical_positives,
        physical_negatives_caught,
        hardware_track_positives,
        hardware_track_negatives_caught,
        focus_scenarios_passed,
        hazard_scenarios_passed,
        meta,
        passed,
        verdicts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lv_router::{
        route_surface_dimension, RouteTarget, SpeculativeHeadlessLease, SurfaceDimensionTier,
    };
    use lv_screen::{
        classify_gpu_surface_single_frame, extract_rois, inspect_canvas_color_pair, GpuProbeFeatures,
        GpuSurfaceClass, LogLumSensor, MonotonicCaptureStamp, PurgableSensor, RgbColor, ScreenGeometry,
        SpinnerSuppressor,
    };

    #[test]
    fn blind_desktop_web_v2_diag_suite_passes_all_gates() {
        let r = run_blind_desktop_web_suite("diag").unwrap();
        assert!(r.passed, "{r:#?}");
        assert_eq!(r.positives, (18, 18));
        assert_eq!(r.negatives_caught, (18, 18));
        assert!(r.tts_metamorphic_max_ratio_diff < 1e-5);
        assert_eq!(r.dpi_32_clip_px_total, 0);
        assert!(r.gate_e1_t_vs_c3_sham.passed && r.gate_e1_t_vs_c2_forced_time.passed);
        assert!(r.gate_e2_calib.passed);
        assert!(r.physical_d1_d6_passed);
        assert_eq!(r.physical_positives, (6, 6));
        assert_eq!(r.physical_negatives_caught, (6, 6));
        assert_eq!(r.hardware_track_positives, (4, 4));
        assert_eq!(r.hardware_track_negatives_caught, (4, 4));
        assert_eq!(r.focus_scenarios_passed, (4, 4));
        assert_eq!(r.hazard_scenarios_passed, (3, 3));
        assert!(r.meta.len() >= 6 && r.meta.iter().all(|m| m.caught));
    }

    #[test]
    fn blind_desktop_web_refuses_holdout_or_unknown_split_and_keeps_seal_out() {
        assert!(!CONTRACT.contains("20261126") && !CONTRACT.contains("2026_1126"));
        assert!(run_blind_desktop_web_suite("holdout").is_err());
        assert!(run_blind_desktop_web_suite("test").is_err());
    }

    #[test]
    fn live_lv_0eac8153_screen_and_router_cross_repo_scenario() {
        let (w, h) = (640usize, 480usize);
        let screen = ScreenGeometry::new(w as u32, h as u32);
        let mut sensor = LogLumSensor::new(w, h, 0.15);
        let mut suppressor = SpinnerSuppressor::default();

        let mut base = vec![24u8; w * h * 4];
        for px in base.chunks_exact_mut(4) {
            px[3] = 255;
        }
        let mut spin_only = base.clone();
        for y in 8..24 {
            for x in 8..24 {
                let idx = (y * w + x) * 4;
                spin_only[idx..idx + 3].fill(235);
            }
        }
        let mut spin_plus_banner = spin_only.clone();
        for y in 120..168 {
            for x in 200..360 {
                let idx = (y * w + x) * 4;
                spin_plus_banner[idx..idx + 3].fill(220);
            }
        }

        let st0 = sensor.process_bgra(&base);
        assert!(extract_rois(&st0, &screen, 4).is_empty());
        for step in 0..2 {
            let f = if step % 2 == 0 { &spin_only } else { &base };
            let st = sensor.process_bgra(f);
            let (kept, sup) = suppressor.filter_rois(extract_rois(&st, &screen, 4));
            assert_eq!((kept.len(), sup), (1, 0));
        }
        let st3 = sensor.process_bgra(&spin_plus_banner);
        let (kept3, sup3) = suppressor.filter_rois(extract_rois(&st3, &screen, 4));
        assert_eq!(sup3, 1);
        assert_eq!(kept3.len(), 1);
        sensor.purge_privacy_residue();
        suppressor.purge_privacy_residue();
        assert!(!sensor.is_primed());

        // Canvas color contrast FactsOnly readout
        let good = inspect_canvas_color_pair(
            RgbColor { r: 0x1E, g: 0x29, b: 0x3B },
            RgbColor { r: 255, g: 255, b: 255 },
        );
        assert!(good.aa_normal_pass && good.aa_large_or_ui_pass && good.contrast_ratio > 14.0);
        assert!(good.facts_only_ko.contains("#1E293B"));
        let weak = inspect_canvas_color_pair(
            RgbColor { r: 0x94, g: 0xA3, b: 0xB8 },
            RgbColor { r: 255, g: 255, b: 255 },
        );
        assert!(!weak.aa_normal_pass && !weak.aa_large_or_ui_pass);

        // Single-frame GPU probe + dimension gate + 45s .urdf speculative lease reclamation
        let gpu_flat = classify_gpu_surface_single_frame(GpuProbeFeatures {
            gpu_accelerated: true,
            perspective_vanishing_score: 0.02,
            surface_normal_variance: 0.005,
            parallax_disparity_px: 0.0,
            interactive_2d_control_ratio: 0.95,
        });
        assert_eq!(gpu_flat, GpuSurfaceClass::GpuFlat2D);
        let demoted = route_surface_dimension(SurfaceDimensionTier::GpuFlat2D);
        assert_eq!(demoted.target, RouteTarget::Planar2D);
        assert!(!demoted.requires_3d_weights);
        let spatial = route_surface_dimension(SurfaceDimensionTier::True3D);
        assert_eq!(spatial.target, RouteTarget::Spatial3D);
        assert!(spatial.requires_3d_weights);

        let mut lease = SpeculativeHeadlessLease::new("scene.urdf", 512 * 1024 * 1024, 1_000);
        assert_eq!(lease.reclaim_if_expired(1_044), 0);
        assert_eq!(lease.reclaim_if_expired(1_045), 512 * 1024 * 1024);
        assert_eq!(lease.reclaim_if_expired(1_200), 0);

        // Hardware sync pulse stamp alignment
        let ok_stamp = MonotonicCaptureStamp { frame_seq: 12, monotonic_us: 250_000, sync_pulse_offset_us: 450 };
        let bad_stamp = MonotonicCaptureStamp { frame_seq: 13, monotonic_us: 266_667, sync_pulse_offset_us: 2_400 };
        assert!(ok_stamp.sync_offset_within_ms(1.0));
        assert!(!bad_stamp.sync_offset_within_ms(1.0));
        assert!(bad_stamp.sync_offset_within_ms(5.0));
    }

    #[test]
    fn lv_core_multimodal_bridge_resolves_cross_modal_and_abstains_on_ties() {
        use lv_core::gemma_embed::{GemmaEmbedder, OUTPUT_DIM};
        use lv_core::gemma_vision::RgbImage;
        use premium_discount_nms::multimodal::{
            cosine, cross_modal_assign, cross_modal_scores, Deterministic768Embedder, ModalityKind,
            MultimodalEmbedder, MultimodalSlice,
        };

        /// Host bridge pairing `lv_core::gemma_embed::GemmaEmbedder` with `MultimodalEmbedder`
        /// while `apps/Cargo.toml` keeps `lv-*` pinned to `0eac8153` and `louis-vision` pins `pd` to `7810fdc8`.
        struct LvCoreMultimodalBridge(GemmaEmbedder);

        impl MultimodalEmbedder for LvCoreMultimodalBridge {
            fn dim(&self) -> usize {
                OUTPUT_DIM
            }

            fn space_tag(&self) -> &str {
                "lv-core-gemma-bridge-768-v1"
            }

            fn embed_part(&self, part: MultimodalSlice<'_>) -> Vec<f32> {
                match part {
                    MultimodalSlice::Text("") => vec![0.0; OUTPUT_DIM],
                    MultimodalSlice::Text(s) => {
                        self.0.embed_text(s).unwrap_or_else(|_| vec![0.0; OUTPUT_DIM])
                    }
                    MultimodalSlice::RgbPatch { width, height, rgb, .. } => {
                        let w = width as usize;
                        let h = height as usize;
                        let Some(slice) = w
                            .checked_mul(h)
                            .and_then(|n| n.checked_mul(3))
                            .and_then(|bytes| rgb.get(..bytes))
                        else {
                            return vec![0.0; OUTPUT_DIM];
                        };
                        let Ok(img) = RgbImage::new(w, h, slice.to_vec()) else {
                            return vec![0.0; OUTPUT_DIM];
                        };
                        self.0.embed_image(&img).unwrap_or_else(|_| vec![0.0; OUTPUT_DIM])
                    }
                    MultimodalSlice::AudioPcm16k(pcm) => {
                        if pcm.is_empty() {
                            vec![0.0; OUTPUT_DIM]
                        } else {
                            self.0.embed_audio(pcm).unwrap_or_else(|_| vec![0.0; OUTPUT_DIM])
                        }
                    }
                    // Pre-allocated features delegate to Deterministic768Embedder across the pinned ABI boundary
                    MultimodalSlice::Features { .. } => Deterministic768Embedder.embed_part(part),
                }
            }
        }

        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LvCoreMultimodalBridge>();

        let bridge = LvCoreMultimodalBridge(GemmaEmbedder::deterministic_for_tests(2026_0501));
        assert_eq!(bridge.dim(), 768);
        assert_eq!(bridge.space_tag(), "lv-core-gemma-bridge-768-v1");

        let img_rgb = vec![180u8; 8 * 8 * 3];
        let pcm = vec![0.12f32; 3_200];
        let grip = [0.0f32, 0.1, 0.1, 0.0, 0.1, 2.2, 2.1, 0.1, 0.1, 2.0, 2.3, 0.1, 0.0, 0.1, 0.1, 0.0];
        let grip_noisy = [0.0f32, 0.12, 0.08, 0.0, 0.1, 2.15, 2.05, 0.1, 0.09, 2.02, 2.25, 0.1, 0.0, 0.1, 0.1, 0.0];
        let vibro = [0.2f32, 0.3, 1.8, 0.4, 0.1, 0.05, 0.02, 0.01];

        for slice in [
            MultimodalSlice::Text("steady center pad grip"),
            MultimodalSlice::RgbPatch { width: 8, height: 8, rgb: &img_rgb, kind: ModalityKind::Image },
            MultimodalSlice::AudioPcm16k(&pcm),
            MultimodalSlice::Features { kind: ModalityKind::TactileCurvature, values: &grip },
            MultimodalSlice::Features { kind: ModalityKind::AudioVibro4kHz, values: &vibro },
        ] {
            let v = bridge.embed_part(slice);
            assert_eq!(v.len(), 768);
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
        }

        let v_a = bridge.embed_part(MultimodalSlice::Features { kind: ModalityKind::TactileCurvature, values: &grip });
        let v_b = bridge.embed_part(MultimodalSlice::Features { kind: ModalityKind::TactileCurvature, values: &grip_noisy });
        assert!(cosine(&v_a, &v_b) > 0.99);

        let queries = [
            MultimodalSlice::Text("steady center pad grip"),
            MultimodalSlice::Features { kind: ModalityKind::TactileCurvature, values: &grip_noisy },
            MultimodalSlice::Features { kind: ModalityKind::AudioVibro4kHz, values: &vibro },
        ];
        let candidates = [
            MultimodalSlice::Text("steady center pad grip"),
            MultimodalSlice::Features { kind: ModalityKind::TactileCurvature, values: &grip },
            MultimodalSlice::Features { kind: ModalityKind::AudioVibro4kHz, values: &vibro },
        ];
        let scores = cross_modal_scores(&bridge, &queries, &candidates);
        let (assign, _) = cross_modal_assign(&scores, -1.0, 0.0);
        assert_eq!(assign[0].map(|a| a.0), Some(0));
        assert_eq!(assign[1].map(|a| a.0), Some(1));
        assert_eq!(assign[2].map(|a| a.0), Some(2));

        // Guarded double centering abstains on flat ties
        let tie_scores = vec![vec![0.8, 0.2, 0.5], vec![0.2, 0.8, 0.5], vec![0.5, 0.5, 0.5]];
        let (tie_assign, _) = cross_modal_assign(&tie_scores, -1.0, 0.0);
        assert_eq!(tie_assign[2], None);
    }
}
