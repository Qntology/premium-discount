//! Cross-repo verifier for `louis-vision` `vision_sim_nn_v2` evaluation outputs (`--vision-sim-v2-dir`).

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use premium_discount_eval::sds_audit::{verify_sds_trace_stream, SdsTraceLineV1};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VisionSimV2ReportInput {
    pub schema_version: String,
    pub v2_defs_rev: Vec<String>,
    pub split: String,
    pub seed: u64,
    pub forms_evaluated: usize,
    pub scenarios_evaluated: usize,
    pub selftest_axioms_passed: usize,
    pub sds_lines: u64,
    pub sds_violations_total: u64,
    pub bench_ok_count: usize,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionSimV2Audit {
    pub schema_version: String,
    pub split: String,
    pub seed: u64,
    pub sds_lines_verified: u64,
    pub sds_violations: u64,
    pub selftest_axioms_passed: usize,
    pub passed: bool,
}

/// Validates `vision_sim_v2_report.json` + `vision_sim_v2_sds_trace.jsonl` inside `dir`.
pub fn verify_vision_sim_v2_dir(dir: &Path, allow_holdout_seal: bool) -> Result<VisionSimV2Audit> {
    let rep_path = dir.join("vision_sim_v2_report.json");
    let trace_path = dir.join("vision_sim_v2_sds_trace.jsonl");
    let rep_raw = std::fs::read_to_string(&rep_path)
        .with_context(|| format!("missing {}", rep_path.display()))?;
    let report: VisionSimV2ReportInput =
        serde_json::from_str(&rep_raw).context("parse vision_sim_v2_report.json")?;

    ensure!(
        report.schema_version == "vision_sim_nn_v2",
        "unexpected vision_sim_v2 schema '{}'",
        report.schema_version
    );
    if report.split == "holdout_vh" && !allow_holdout_seal {
        bail!("holdout_vh report detected without --release-seal");
    }
    ensure!(report.passed, "vision_sim_v2_report reported passed=false");
    ensure!(report.forms_evaluated >= 4, "expected >= 4 evaluated canonical forms");
    ensure!(
        report.selftest_axioms_passed == 9,
        "expected 9 selftest axioms passed, got {}",
        report.selftest_axioms_passed
    );

    let trace_raw = std::fs::read_to_string(&trace_path)
        .with_context(|| format!("missing {}", trace_path.display()))?;
    let mut lines = Vec::new();
    for (idx, line) in trace_raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let parsed: SdsTraceLineV1 = serde_json::from_str(line)
            .with_context(|| format!("parse SdsTraceLineV1 line {}", idx + 1))?;
        lines.push(parsed);
    }
    ensure!(!lines.is_empty(), "vision_sim_v2_sds_trace.jsonl must not be empty");
    let sds_rep = verify_sds_trace_stream(&lines);
    let total_v: u64 = sds_rep.violations.iter().sum();
    ensure!(
        sds_rep.clean() && total_v == 0,
        "SDS trace stream reported {} invariant violations: {:?}",
        total_v,
        sds_rep.violations
    );

    Ok(VisionSimV2Audit {
        schema_version: report.schema_version,
        split: report.split,
        seed: report.seed,
        sds_lines_verified: sds_rep.lines,
        sds_violations: total_v,
        selftest_axioms_passed: report.selftest_axioms_passed,
        passed: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_eval::sds_audit::SdsDialect;

    fn sample_line(seq: u64) -> SdsTraceLineV1 {
        SdsTraceLineV1 {
            seq,
            dialect: SdsDialect::SandboxFacetedV2,
            recipe: "sandbox-sds-v2".into(),
            scope_key: "balance|humanfoot_5f:S1|S1".into(),
            resolved_level: Some("primary".into()),
            min_obs_required: 6,
            observed_n: 8,
            effective_n: 8.0,
            peek_live_z: Some(0.1),
            committed_z: Some(0.1),
            drift_z: 0.4,
            effective_half_life_ms: Some(800.0),
            decay_shape_5d: Some([0.2, 0.1, 0.3, 0.4, 0.8]),
            tie_kind: Some("decisive".into()),
            assigned_accepted: true,
            reject_gate: None,
            open_cell_ratio: None,
            budget_fallback_full: false,
            provenance_in_control: Some("experience".into()),
            base_half_life_ms: Some(800.0),
            prejudice_deducted: false,
            uncatalogued_axis_writes: 0,
            input_mode: None,
            min_half_life_floor_ms: Some(8.0),
            drift_trigger_z: Some(1.5),
        }
    }

    #[test]
    fn vision_sim_v2_verifier_accepts_clean_bundle_and_rejects_tamper_or_holdout() {
        let dir = std::env::temp_dir().join(format!("pd_vision_v2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let rep = VisionSimV2ReportInput {
            schema_version: "vision_sim_nn_v2".into(),
            v2_defs_rev: vec!["h0".into(); 8],
            split: "diag_core4".into(),
            seed: 2026_0501,
            forms_evaluated: 4,
            scenarios_evaluated: 48,
            selftest_axioms_passed: 9,
            sds_lines: 1,
            sds_violations_total: 0,
            bench_ok_count: 48,
            passed: true,
        };
        std::fs::write(dir.join("vision_sim_v2_report.json"), serde_json::to_string_pretty(&rep).unwrap()).unwrap();
        std::fs::write(dir.join("vision_sim_v2_sds_trace.jsonl"), format!("{}\n", serde_json::to_string(&sample_line(1)).unwrap())).unwrap();

        let ok = verify_vision_sim_v2_dir(&dir, false).unwrap();
        assert!(ok.passed && ok.sds_violations == 0);

        // Tamper provenance in control path -> must fail verification
        let mut bad_line = sample_line(1);
        bad_line.provenance_in_control = Some("truth".into());
        std::fs::write(dir.join("vision_sim_v2_sds_trace.jsonl"), format!("{}\n", serde_json::to_string(&bad_line).unwrap())).unwrap();
        assert!(verify_vision_sim_v2_dir(&dir, false).is_err());

        // Restore clean trace, inject unsealed holdout -> must reject unless allow_holdout_seal
        std::fs::write(dir.join("vision_sim_v2_sds_trace.jsonl"), format!("{}\n", serde_json::to_string(&sample_line(1)).unwrap())).unwrap();
        let mut hold = rep.clone();
        hold.split = "holdout_vh".into();
        std::fs::write(dir.join("vision_sim_v2_report.json"), serde_json::to_string_pretty(&hold).unwrap()).unwrap();
        assert!(verify_vision_sim_v2_dir(&dir, false).is_err());
        assert!(verify_vision_sim_v2_dir(&dir, true).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
