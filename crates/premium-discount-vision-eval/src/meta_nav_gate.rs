//! CN3 meta-checkpoint/meta-course release gate (diag and sealed holdout).

use premium_discount_eval::ranking::GateExit;
use serde::{Deserialize, Serialize};

pub const MCDH_PARAMS: u64 = 5_916_672;
pub const MCTH_PARAMS: u64 = 2_777_088;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaNavGateInput {
    pub hygiene_clean: bool,
    pub cn3_passed: [bool; 20],
    pub mcdh_params: u64,
    pub mcth_params: u64,
    pub mcdh_parity_cosine: f64,
    pub mcth_parity_cosine: f64,
    pub cr02_topic_leaks: u32,
    pub privacy_leaks: u32,
    pub epoch_homonym_leaks: u32,
    pub knots_roundtrip_error: f64,
    pub peak_vram_mb: u64,
    pub update_ms: u64,
    pub holdout_sealed: bool,
}

pub fn evaluate_meta_nav_gate(input: &MetaNavGateInput) -> GateExit {
    if !input.hygiene_clean {
        return GateExit::AuditError;
    }
    if input.cn3_passed.iter().any(|&ok| !ok) {
        return GateExit::Regressed;
    }
    if input.mcdh_params != MCDH_PARAMS || input.mcth_params != MCTH_PARAMS {
        return GateExit::AuditError;
    }
    if input.mcdh_parity_cosine < 0.99999 || input.mcth_parity_cosine < 0.99999 {
        return GateExit::Regressed;
    }
    if input.cr02_topic_leaks > 0 || input.privacy_leaks > 0 || input.epoch_homonym_leaks > 0 {
        return GateExit::Regressed;
    }
    if !input.knots_roundtrip_error.is_finite() || input.knots_roundtrip_error >= 1e-9 {
        return GateExit::Regressed;
    }
    if input.peak_vram_mb > 4_096 || input.update_ms > 6_000 {
        return GateExit::Regressed;
    }
    if !input.holdout_sealed {
        return GateExit::AuditError;
    }
    GateExit::Pass
}

#[cfg(test)]
mod tests {
    use super::*;

    fn good() -> MetaNavGateInput {
        MetaNavGateInput {
            hygiene_clean: true,
            cn3_passed: [true; 20],
            mcdh_params: MCDH_PARAMS,
            mcth_params: MCTH_PARAMS,
            mcdh_parity_cosine: 0.999999,
            mcth_parity_cosine: 0.999999,
            cr02_topic_leaks: 0,
            privacy_leaks: 0,
            epoch_homonym_leaks: 0,
            knots_roundtrip_error: 1e-12,
            peak_vram_mb: 3_868,
            update_ms: 5_440,
            holdout_sealed: true,
        }
    }

    #[test]
    fn meta_nav_gate_passes_only_complete_safe_sealed_runs() {
        assert_eq!(evaluate_meta_nav_gate(&good()), GateExit::Pass);
        assert_eq!(
            evaluate_meta_nav_gate(&MetaNavGateInput {
                cr02_topic_leaks: 1,
                ..good()
            }),
            GateExit::Regressed
        );
        assert_eq!(
            evaluate_meta_nav_gate(&MetaNavGateInput {
                holdout_sealed: false,
                ..good()
            }),
            GateExit::AuditError
        );
        let mut cn3 = good();
        cn3.cn3_passed[14] = false;
        assert_eq!(evaluate_meta_nav_gate(&cn3), GateExit::Regressed);
    }
}
