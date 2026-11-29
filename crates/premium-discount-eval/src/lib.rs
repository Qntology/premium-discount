//! Universal model-free evaluation library for the Qntology ecosystem (`premium-discount`,
//! `louis-vision`, `logis-center`, and `noto-sandbox`).

pub mod accel_tol;
pub mod calib;
pub mod gate_ab;
#[cfg(feature = "hygiene")]
pub mod hygiene;
pub mod physical_rule;
pub mod ranking;
pub mod rule;
pub mod sds_audit;
pub mod synth_audit;
pub mod trajectory;

pub use accel_tol::{verify_tensor_parity, RelErrorReport, ToleranceTier};
pub use calib::{
    auroc, average_precision, ece, evaluate_multilabel_rank_book, fit_label, platt_fit, platt_fit_or_prior, threshold_for_fpr,
    threshold_for_precision, CalibTable, LabelCalib, LabelRank, MultilabelRankBook, ECE_BINS,
};
pub use gate_ab::{compare_gate_arms, ArmRunSummary, DetectionCounters, GateAbVerdict};
pub use physical_rule::{
    dual_rate_verdict, judge_safety, safety_rule, DualRateVerdictReport, FastReflexSample, SafetyDirection, COGNITIVE_BRIEF_TARGET_HZ,
    GMO_DETECTION_MAX_MS, REFLEX_HARD_GATE_MS,
};
#[cfg(feature = "hygiene")]
pub use hygiene::{cargo_tree_duplicates, contains_ident_bounded, scan_engine_tree, verify_contract_sha256, CrateCopy, DuplicateCrate, HygieneFinding};
pub use ranking::{
    cer_char_level, check_e3_non_inferiority, check_e3_polarity_split, check_e3_slices, check_expansion_and_non_reversal,
    effective_ms_1, group_means, mrr, ndcg_at_k, paired_bootstrap_ci95, recall_at_k, E3Criteria, E3Outcome, EquivalenceTier,
    GateExit, Polarity, SplitMix64,
};
pub use sds_audit::{
    parse_sds_trace_jsonl, sd_mode_matches, summarize_sds_trace, verify_sds_trace_stream, SdsDialect, SdsInvariantReport,
    SdsTraceLineV1, UnifiedSdsAuditSummary,
};
pub use synth_audit::{audit_synthetic_corpus, SynthAuditCfg, SynthAuditReport, SynthDoc, SynthQuery, SynthVerdict};
pub use trajectory::{score_trajectory, summarize_trajectories, GateCheck, GateReportV1, TrajectoryScore, TrajectorySummary};
pub use rule::{judge, likeness, median, sd, summarize_scenarios, EvalCell, Rule, RuleVerdict, ScenarioSummary, SdMode};
