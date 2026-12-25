//! Universal model-free evaluation library for the Qntology ecosystem (`premium-discount`,
//! `louis-vision`, `logis-center`, and `noto-sandbox`).

pub mod accel_tol;
pub mod biomech_audit;
pub mod calib;
pub mod course_nn;
pub mod gate_ab;
pub mod host_gate;
#[cfg(feature = "hygiene")]
pub mod hygiene;
pub mod physical_rule;
pub mod ranking;
pub mod rule;
pub mod sds_audit;
pub mod synth_audit;
pub mod trajectory;

pub use accel_tol::{verify_tensor_parity, RelErrorReport, ToleranceTier};
pub use biomech_audit::{
    classify_harness_load, compute_axis_fidelity, evaluate_assistive_tradeoff, evaluate_clinical_stop, evaluate_clock_drift,
    evaluate_lexicographic_cmdp, evaluate_real_to_sim_fidelity, evaluate_shift_test, verify_croissant_rai, verify_lerobot_v3_info,
    AssistiveTradeoffVerdict, AxisFidelityMetrics, ClinicalStopInput, ClinicalStopVerdict, ClockDriftReport, HarnessFallClass,
    LexCmdpLimits, LexCmdpSample, LexicographicCmdpVerdict, RealToSimFidelityVerdict, ShiftTestVerdict,
};
pub use calib::{
    audit_calibration_holdout, auroc, average_precision, beta_calib_fit, ece, evaluate_multilabel_rank_book, fit_label, nll,
    platt_fit, platt_fit_or_prior, threshold_for_fpr, threshold_for_precision, BetaCalibParams, CalibTable,
    CalibrationAuditReport, LabelCalib, LabelRank, MultilabelRankBook, ECE_BINS,
};
pub use course_nn::{
    course_matches_step_scoped_predicate, first_matching_step, CanonicalCourse, ComplianceMeta,
    CourseStep, StepGesture, StepScopedPredicate, StepTier, CBAM_STANDARD_MASS_THRESHOLD_KG,
    CBAM_ZERO_THRESHOLD_CATEGORIES, COA_MAX_CFU_EXP10,
};
pub use gate_ab::{compare_gate_arms, ArmRunSummary, DetectionCounters, GateAbVerdict};
pub use host_gate::{
    verify_host_obligations, HostGateReport, HostObligationContract, HostObligationSpec, HostReceiptLine,
};
pub use physical_rule::{
    dual_rate_verdict, judge_safety, safety_rule, DualRateVerdictReport, FastReflexSample, SafetyDirection, COGNITIVE_BRIEF_TARGET_HZ,
    GMO_DETECTION_MAX_MS, REFLEX_HARD_GATE_MS,
};
#[cfg(feature = "hygiene")]
pub use hygiene::{cargo_tree_duplicates, contains_ident_bounded, scan_engine_tree, verify_contract_sha256, CrateCopy, DuplicateCrate, HygieneFinding};
pub use ranking::{
    cer_char_level, check_e3_non_inferiority, check_e3_polarity_split, check_e3_slices, check_expansion_and_non_reversal,
    effective_ms_1, evaluate_gate_e1, group_means, mrr, ndcg_at_k, paired_bootstrap_bca_ci, paired_bootstrap_ci95,
    chosen_lower_bound, paired_group_bootstrap_ci, recall_at_k, sign_flip_permutation_p, slices_shown_worse, E3Criteria, E3Outcome, EquivalenceTier, GateE1Verdict, GateExit, Polarity, SplitMix64,
};
pub use sds_audit::{
    parse_sds_trace_jsonl, sd_mode_matches, summarize_sds_trace, verify_sds_trace_stream, SdsDialect, SdsInvariantReport,
    SdsTraceLineV1, UnifiedSdsAuditSummary,
};
pub use synth_audit::{
    audit_fold_atomic_split, audit_fold_atomic_split_with_cfg, audit_synthetic_corpus,
    audit_team_corpus, audit_team_corpus_v2, audit_visual_fold_atomic_corpus,
    canonicalize_visual_scene_root, project_correlation_psd, team_corpus_fingerprint,
    visual_corpus_sha256_fingerprint, FoldAtomicSplitCfg, SynthAuditCfg, SynthAuditReport,
    SynthDoc, SynthQuery, SynthVerdict, SynthVerdictV2, TeamAuditCfg, TeamAuditCfgV2,
    TeamSynthQuery, TeamSynthQueryV2, VisualCorpusAuditReport, VisualFoldAtomicCfg,
    VisualSynthAuditRecord,
};
pub use trajectory::{
    attribute_baton_chain, attribute_baton_shapley, score_trajectory, summarize_trajectories,
    symmetric_cocarry_share, BatonAttribution, GateCheck, GateReportV1, TrajectoryScore,
    TrajectorySummary, BATON_DEFECT_GATE_Z, BATON_HOP_DECAY, DOWNSTREAM_FAULT_Z, UPSTREAM_FAULT_Z,
};
pub use rule::{judge, likeness, median, sd, summarize_scenarios, EvalCell, Rule, RuleVerdict, ScenarioSummary, SdMode};
