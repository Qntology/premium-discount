//! Deterministic Coachmark UI + Dark Mode Cross-Verification Evaluator (`Milestone 1 & Milestone 2`).
//!
//! Validates:
//! - Optical ring contrast regimes (`Regime-D/M/L`), `3.5px dashed (8 4)` WCAG SC 2.4.13 perimeter area (`>= 480 px^2`),
//!   CVD-safe badge palette (`BadgeShape`), low-sample `"추천"` suppression (`confidence_sufficient`), and `DesktopTransparent` vs `WebShadowTopLayer`.
//! - Asymmetric `destructive_neighbors` clamping (`min(6, max(0, gap - 2))`) + `4px` Guard Fence + `<=18x18` Rectilinear Union (`0` re-darkening overlaps).
//! - Plane B `PAVA + 2-Opt` non-crossing boundary rail layout (`0` crossings on clustered targets).
//! - Coaching self-fulfilling loop protection (`GHOST_FOLLOWED = 0.35`, pool separation in `DebiasedChoiceBook` / `UniversalChoiceBook`).
//! - Eval Gates: `sds_audit` 8 invariants, `Gate A/B`, `Gate E1` (BCa + perm), `Gate E2` (holdout calibration on selector self-healing),
//!   and `Gate E3` (`P1/P2/P5` subgroup non-regression), plus `Quick Peek` / `ConditionDisjointGuard` / `REINSTATE_MIN_EVIDENCE`.

use premium_discount_analytic::event::Element;
use premium_discount_analytic::funnel::{canonical_of, DebiasedChoiceBook, WebElementKind};
use premium_discount_analytic::report::{AnalyticBrief, ConversionComparison};
use premium_discount_analytic::time::ComparisonWindow;
use premium_discount_eval::calib::{audit_calibration_holdout, beta_calib_fit, CalibrationAuditReport};
use premium_discount_eval::gate_ab::{compare_gate_arms, ArmRunSummary, DetectionCounters, GateAbVerdict};
use premium_discount_eval::ranking::{
    check_e3_polarity_split, evaluate_gate_e1, E3Criteria, E3Outcome, GateE1Verdict, GateExit, Polarity,
};
use premium_discount_eval::sds_audit::{verify_sds_trace_stream, SdsDialect, SdsInvariantReport, SdsTraceLineV1};
use premium_discount_nav::coachmark::{
    clamp_cutout_with_guard_fence, count_rail_crossings, evaluate_selector_heal, plan_coachmark_step,
    present_badge, rectilinear_union_evenodd_path, skill_polarization_badge, solve_boundary_rails,
    solve_ring_optics, surface_render_policy, BadgeShape, CoachSurfaceKind, IllusionBadgeKind, OpticalRegime,
    PaletteMode, PrivacyMode, PxBox, RailAnchor,
};
use premium_discount_nav::{page_hash, sensory_trust_bound, DomNode, LiveEpisodeWindow, ReadingGrace, UniversalChoiceBook, UniversalChoiceKind};
use premium_discount_nms::spatial::{soft_checkpoint_bridge, SoftCheckpointCandidate};
use premium_discount_relay::{
    condition_disjoint, Claim, ConditionDisjointGuard, PROVISIONAL_RECALL_PASS, REINSTATE_MIN_EVIDENCE,
};
use premium_discount_verdict::{credits, AdaptiveHalfLifeCfg, Params, Tier};

#[derive(Debug, Clone)]
pub struct CoachmarkEvalReport {
    pub m1_optics_ok: bool,
    pub m1_cutout_union_contours: usize,
    pub m1_guard_fences: usize,
    pub m2_rail_crossings: usize,
    pub sds_audit_clean: bool,
    pub gate_ab: GateAbVerdict,
    pub gate_e1: GateE1Verdict,
    pub gate_e2: CalibrationAuditReport,
    pub gate_e3: E3Outcome,
    pub passed: bool,
}

/// Evaluates Milestones 1 & 2 end-to-end with zero stochasticity.
pub fn run_coachmark_eval_harness() -> CoachmarkEvalReport {
    // 1. Optical Regimes D / M / L + Dashed WCAG area (>= 480 px^2) + Palette / Confidence Suppression
    let d = solve_ring_optics([18, 20, 26], 120.0, 40.0, 8.0, false);
    let m_dashed = solve_ring_optics([128, 130, 134], 120.0, 40.0, 8.0, true);
    let l = solve_ring_optics([244, 245, 248], 120.0, 40.0, 8.0, false);
    let low_sample_badge = present_badge(Tier::Premium, PaletteMode::CvdSafe, false, false, false, false);
    let dt_policy = surface_render_policy(CoachSurfaceKind::DesktopTransparent, false);
    let web_policy = surface_render_policy(CoachSurfaceKind::WebShadowTopLayer, true);
    let blocked_under_cover = plan_coachmark_step(
        0,
        PrivacyMode::IncognitoZeroLog,
        0.22,
        Tier::Premium,
        PaletteMode::BaseDark,
        false,
        false,
        false,
        true,
        false,
        true,
        IllusionBadgeKind::PeekAndReturn,
    )
    .expect("visible card planned with scroll gate");

    let m1_optics_ok = d.regime == OpticalRegime::RegimeD
        && m_dashed.regime == OpticalRegime::RegimeM
        && l.regime == OpticalRegime::RegimeL
        && m_dashed.meets_wcag_focus_area
        && d.min_ring_contrast >= 4.25
        && l.min_ring_contrast >= 4.25
        && low_sample_badge.shape == BadgeShape::CircleNeutral
        && low_sample_badge.label != "추천"
        && !dt_policy.apply_backdrop_blur
        && dt_policy.exclude_from_capture
        && dt_policy.no_activate_dormant
        && dt_policy.body_font_weight == 400
        && web_policy.apply_backdrop_blur
        && web_policy.portal_into_active_dialog
        && blocked_under_cover.require_pre_scroll
        && !blocked_under_cover.allow_cutout
        && blocked_under_cover.calm_compass;

    // 2. Asymmetric Guard Fence Clamping + Rectilinear Union (0 re-darkening intersections)
    let clamped = clamp_cutout_with_guard_fence(
        PxBox { x: 200.0, y: 120.0, w: 120.0, h: 40.0 },
        &[PxBox { x: 324.0, y: 120.0, w: 90.0, h: 40.0 }],
        6.0,
        24.0,
    );
    let holes = [
        clamped.hole,
        PxBox { x: 240.0, y: 135.0, w: 95.0, h: 45.0 },
        PxBox { x: 260.0, y: 125.0, w: 70.0, h: 50.0 },
    ];
    let union_res = rectilinear_union_evenodd_path(1440.0, 900.0, &holes, 4.0);

    // 3. Plane B Boundary Rails (PAVA + 2-Opt -> 0 crossings) + soft_checkpoint_bridge + Margin Gate
    let anchors: Vec<RailAnchor> = (0..9)
        .map(|i| RailAnchor {
            id: i + 1,
            cx: if i < 5 { 180.0 + ((i * 53) % 190) as f32 } else { 960.0 + ((i * 61) % 210) as f32 },
            cy: 160.0 + (i as f32) * 24.0,
            badge: if i == 0 {
                skill_polarization_badge(10.0, 0.02, 0.45, 0.45)
            } else {
                IllusionBadgeKind::PeekAndReturn
            },
        })
        .collect();
    let placed = solve_boundary_rails(&anchors, 1440.0, 900.0, 240.0, 68.0, 10.0, 58.0, 16.0);
    let m2_rail_crossings = count_rail_crossings(&placed);

    // 4. Coaching Bias Separation + Quick Peek exemption + Half-life parity + Reinstate constants
    let page = page_hash("https://shop.example/cart").unwrap();
    let e_lit = Element {
        chain: vec![DomNode { tag: "button".into(), id: Some("lit".into()), classes: vec!["btn".into()], attrs: vec![], nth_of_type: 1 }],
        pug: "button | 빠른 진행".into(),
    };
    let e_alt = Element {
        chain: vec![DomNode { tag: "button".into(), id: Some("alt".into()), classes: vec!["btn".into()], attrs: vec![], nth_of_type: 2 }],
        pug: "button | 기본 진행".into(),
    };
    let c_lit = canonical_of(&page, &e_lit);
    let c_alt = canonical_of(&page, &e_alt);
    let mut debiased = DebiasedChoiceBook::default();
    for _ in 0..8 {
        assert!(debiased.observe_canonical_with_coaching(&page, (&c_lit, 0), &[(&c_alt, 1)], true, true));
    }
    assert!(debiased.diagnose(&c_lit.stable_key).is_none());
    let coached = debiased.diagnose_coaching(&c_lit.stable_key).unwrap();
    let obs = coached.implicit_obs_with_coaching(&Params::v2(), 1_000, true).unwrap();
    assert!((obs.credit - credits::GHOST_FOLLOWED).abs() < 1e-12);
    assert_eq!(coached.kind, WebElementKind::GoldenPath);

    let mut ubook = UniversalChoiceBook::default();
    for _ in 0..8 {
        assert!(ubook.observe_pick_with_coaching("lit", &["lit", "other"], false, true));
    }
    assert_eq!(ubook.classify("lit"), UniversalChoiceKind::UnratedCold);
    assert_eq!(ubook.classify_coaching_pool("lit"), UniversalChoiceKind::GoldenPath);

    let mut win = LiveEpisodeWindow::new("shop.example", "0xs", 0);
    win.begin_quick_peek(500);
    win.note_activity(9_000);
    win.end_quick_peek(9_000);
    assert_eq!(win.probe_spans(), 1);
    assert_eq!(win.active_unacted_search_ms(), 500);
    assert!(ReadingGrace::new(40, 2_000).is_benign_dwell(11_000));
    assert!(sensory_trust_bound(1.0, 0.5, 0.2) < sensory_trust_bound(1.0, 0.1, 0.0));
    assert!((REINSTATE_MIN_EVIDENCE - 3.0).abs() < 1e-12);
    assert!((PROVISIONAL_RECALL_PASS - credits::PROVISIONAL_RECALL_PASS).abs() < 1e-12);
    let hl_cfg = AdaptiveHalfLifeCfg::live_coaching();
    assert!((hl_cfg.drift_z_trigger - 1.5).abs() < 1e-12);

    let mut old_claim = Claim::default();
    let mut new_claim = Claim::default();
    old_claim.qualifiers.insert("v1".into());
    new_claim.qualifiers.insert("v2".into());
    assert!(condition_disjoint(&old_claim, &new_claim));
    assert!(ConditionDisjointGuard::are_disjoint(&old_claim, &new_claim));

    let comp = ConversionComparison::new(
        ComparisonWindow {
            current_start_ms: 0,
            current_end_ms: 3_600_000,
            previous_start_ms: -86_400_000,
            previous_end_ms: -86_400_000 + 3_600_000,
            pace_matched: true,
            label: "w".into(),
            current_key: "cur".into(),
            previous_key: "prev".into(),
        },
        (5, 2),
        (5, 1),
    );
    let brief = AnalyticBrief::from_comparison(&comp);
    assert!(!brief.confidence_sufficient);

    // 5. Eval Gates: sds_audit, Gate A/B, Gate E1, Gate E2 (selector heal calibration), Gate E3 (P1/P2/P5)
    let trace_lines = vec![
        SdsTraceLineV1 {
            seq: 1,
            dialect: SdsDialect::ZenaSdsV1,
            recipe: "zena-sds-v1".into(),
            scope_key: "primary:shop.example|coaching:separated".into(),
            resolved_level: Some("primary".into()),
            min_obs_required: 3,
            observed_n: 8,
            effective_n: 5.5,
            peek_live_z: Some(-2.14),
            committed_z: Some(-2.14),
            drift_z: -2.4,
            effective_half_life_ms: Some(6.0 * 86_400_000.0),
            decay_shape_5d: Some([0.14, 0.25, 0.08, 0.42, 0.72]),
            tie_kind: Some("decisive".into()),
            assigned_accepted: true,
            reject_gate: None,
            open_cell_ratio: Some(0.45),
            budget_fallback_full: false,
            provenance_in_control: Some("experience".into()),
            base_half_life_ms: Some(14.0 * 86_400_000.0),
            prejudice_deducted: false,
            uncatalogued_axis_writes: 0,
            input_mode: Some("".into()),
            min_half_life_floor_ms: None,
            drift_trigger_z: Some(1.5),
        },
    ];
    let audit: SdsInvariantReport = verify_sds_trace_stream(&trace_lines);

    let gate_ab = compare_gate_arms(
        &ArmRunSummary {
            runs: 24,
            done: 24,
            wasted: 2,
            ticks: 48,
            counters: DetectionCounters { tp: 22, fp: 1, fn_: 1, tn: 20 },
        },
        &ArmRunSummary {
            runs: 24,
            done: 24,
            wasted: 9,
            ticks: 64,
            counters: DetectionCounters { tp: 19, fp: 3, fn_: 4, tn: 18 },
        },
    );

    let base_lat = [14.0, 15.0, 16.0, 15.5, 14.8, 17.2, 16.4, 15.9, 18.0, 15.2, 16.8, 17.5];
    let cand_lat = [10.2, 10.8, 11.4, 11.0, 10.5, 11.9, 11.5, 11.1, 12.6, 10.7, 11.8, 12.1];
    let subgroups = ["P1", "P2", "P5", "P1", "P2", "P5", "P1", "P2", "P5", "P1", "P2", "P5"];
    let gate_e1 = evaluate_gate_e1(&base_lat, &cand_lat, Polarity::LowerIsBetter, 500, 500, 2026_0501);
    let gate_e3 = check_e3_polarity_split(
        &base_lat,
        &cand_lat,
        Some(&subgroups),
        &E3Criteria::lower(0.5, Some(13.0)),
        500,
        2026_0501,
    );

    // soft_checkpoint_bridge + double_center gate verification
    let g_cps = vec![
        SoftCheckpointCandidate {
            id: "cp1".into(),
            label_vec: Some(vec![1.0, 0.0, 0.0]),
            vision_vec: Some(vec![0.9, 0.1, 0.0]),
            role_id: 1,
            ord_norm: 0.2,
        },
        SoftCheckpointCandidate {
            id: "cp2".into(),
            label_vec: Some(vec![0.0, 1.0, 0.0]),
            vision_vec: Some(vec![0.1, 0.9, 0.0]),
            role_id: 2,
            ord_norm: 0.8,
        },
    ];
    let matched = soft_checkpoint_bridge(&g_cps, &g_cps, 0.78, 0.08);
    assert!(matched[0].is_some() && matched[1].is_some());
    let reject_low_bridge = evaluate_selector_heal(0.60, 0.12, false);
    assert!(!reject_low_bridge.auto_restore_plane_a && reject_low_bridge.plane_b_repair_warning);

    // Gate E2 calibration over selector heal confidence scores
    let raw_probs = vec![0.20, 0.28, 0.35, 0.42, 0.62, 0.74, 0.81, 0.88, 0.92, 0.96, 0.18, 0.79];
    let hits = vec![false, false, false, false, false, true, true, true, true, true, false, true];
    let fitted = beta_calib_fit(&raw_probs, &hits).expect("beta calib fit");
    let cal_probs: Vec<f32> = raw_probs.iter().map(|&p| fitted.eval(p)).collect();
    let gate_e2 = audit_calibration_holdout(&raw_probs, &cal_probs, &hits, 0.05, 0.05, 0.02);

    let passed = m1_optics_ok
        && union_res.contour_count == 1
        && clamped.guard_fences.len() == 1
        && m2_rail_crossings == 0
        && audit.clean()
        && gate_ab.passed
        && gate_e1.passed
        && gate_e2.passed
        && gate_e3.exit == GateExit::Pass;

    CoachmarkEvalReport {
        m1_optics_ok,
        m1_cutout_union_contours: union_res.contour_count,
        m1_guard_fences: clamped.guard_fences.len(),
        m2_rail_crossings,
        sds_audit_clean: audit.clean(),
        gate_ab,
        gate_e1,
        gate_e2,
        gate_e3,
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coachmark_milestones_and_eval_gates_pass_end_to_end() {
        let report = run_coachmark_eval_harness();
        assert!(report.passed, "coachmark eval harness failed: {report:#?}");
    }
}
