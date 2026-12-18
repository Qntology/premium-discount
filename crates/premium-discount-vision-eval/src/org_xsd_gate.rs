//! Final OrgXSD v1 release gate. The detailed protocol tests live with their
//! owning modules; this gate aggregates their signed diagnostic evidence.

use premium_discount_eval::ranking::GateExit;
use serde::{Deserialize, Serialize};

pub const DIAG_SEED: u64 = 20260501;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrgXdGateInput {
    pub diag_seed: u64,
    pub case_passed: [bool; 12],
    pub deterministic_error: f64,
    pub privacy_leaks: u32,
    pub unauthorized_export_bytes: u64,
    pub swap_events: u32,
    pub hardware_measured: bool,
    pub holdout_sealed: bool,
}

pub fn evaluate_org_xsd_gate(input: &OrgXdGateInput) -> GateExit {
    if input.diag_seed != DIAG_SEED {
        return GateExit::AuditError;
    }
    if input.case_passed.iter().any(|passed| !passed) {
        return GateExit::Regressed;
    }
    if !input.deterministic_error.is_finite() || input.deterministic_error >= 1e-9 {
        return GateExit::Regressed;
    }
    if input.privacy_leaks > 0 || input.unauthorized_export_bytes > 0 || input.swap_events > 0 {
        return GateExit::Regressed;
    }
    if !input.hardware_measured {
        return GateExit::AuditError;
    }
    if !input.holdout_sealed {
        return GateExit::AuditError;
    }
    GateExit::Pass
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good() -> OrgXdGateInput {
        OrgXdGateInput {
            diag_seed: DIAG_SEED,
            case_passed: [true; 12],
            deterministic_error: 1e-12,
            privacy_leaks: 0,
            unauthorized_export_bytes: 0,
            swap_events: 0,
            hardware_measured: true,
            holdout_sealed: true,
        }
    }

    fn case_fails(index: usize) -> OrgXdGateInput {
        let mut input = good();
        input.case_passed[index] = false;
        input
    }

    #[test]
    fn org_xsd_gate_passes_only_complete_safe_evidence() {
        assert_eq!(evaluate_org_xsd_gate(&good()), GateExit::Pass);
        assert_eq!(
            evaluate_org_xsd_gate(&OrgXdGateInput {
                deterministic_error: 1e-9,
                ..good()
            }),
            GateExit::Regressed
        );
        assert_eq!(
            evaluate_org_xsd_gate(&OrgXdGateInput {
                holdout_sealed: false,
                ..good()
            }),
            GateExit::AuditError
        );
        assert_eq!(
            evaluate_org_xsd_gate(&OrgXdGateInput {
                hardware_measured: false,
                ..good()
            }),
            GateExit::AuditError
        );
    }

    #[test]
    fn cn4_01_shell_preservation() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(0)), GateExit::Regressed);
    }

    #[test]
    fn cn4_02_team_drift() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(1)), GateExit::Regressed);
    }

    #[test]
    fn cn4_03_byzantine_adapters() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(2)), GateExit::Regressed);
    }

    #[test]
    fn cn4_04_team_consensus() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(3)), GateExit::Regressed);
    }

    #[test]
    fn cn4_05_determinism() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(4)), GateExit::Regressed);
    }

    #[test]
    fn cn4_06_n2sf_boundary() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(5)), GateExit::Regressed);
    }

    #[test]
    fn cn4_07_pseudonym_vault() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(6)), GateExit::Regressed);
    }

    #[test]
    fn cn4_08_kpm2_basket() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(7)), GateExit::Regressed);
    }

    #[test]
    fn cn4_09_gpu_wave() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(8)), GateExit::Regressed);
    }

    #[test]
    fn cn4_10_cohort_batching() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(9)), GateExit::Regressed);
    }

    #[test]
    fn cn4_11_bridge_attribution() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(10)), GateExit::Regressed);
    }

    #[test]
    fn cn4_12_kv_safety() {
        assert_eq!(evaluate_org_xsd_gate(&case_fails(11)), GateExit::Regressed);
    }
}