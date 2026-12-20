// crates/premium-discount-vision-eval/src/louis_vision_nn_bridge.rs
//! Tier 2-A cross-repo bridge for the vision N:N synthetic-distillation closed
//! loop (`LV-VNN-15`, `LV-VNN-16`, `LV-VNN-18`).
//!
//! Owner contract: `louis-vision/contracts/vision_nn_distill_v1.json`.
//! This module lives in the `apps/` workspace member
//! `premium-discount-vision-eval` (Tier 2-A), so the Tier 0 air-gap stays
//! intact: it reuses the canonical fixed wire types in
//! `premium-discount-schema` instead of duplicating the 944 B stratified
//! descriptor or the 2,368 B baton.
//!
//! - `LV-VNN-15`: Quota D (`0x0003`) Slot 1 pin on the 944 B descriptor,
//!   on-device `PaceScale` normalization, zero raw-health telemetry export.
//! - `LV-VNN-16`: Brewer-Nash N2SF conflict export block, spherical-cohort
//!   DP `k_min = 5`, FullLockdown 2,368 B baton volatile zeroize.
//! - `LV-VNN-18`: stateful Gen 0 -> Gen 1 -> Gen 2 subgroup paired-bootstrap
//!   promotion, poisoned-canary rollback, standard-course reinstatement and
//!   `nn-panel.js` B1/B2/B3 snapshot sync.

use std::collections::BTreeMap;
use std::mem::size_of;

use premium_discount_eval::ranking::paired_bootstrap_ci95;
use premium_discount_nav::PaceScale;
use premium_discount_schema::team_wire::{
    is_quota_d_protected, MetaTeamBatonCarry, StratifiedTeamDescriptor, StratifiedVmfSlotWire,
    PROTECTED_ACCESSIBLE_TRAITS,
};

/// Quota D accessibility protection bits (`TRAIT_NO_FINE_GESTURE | TRAIT_TREE_ACCESSIBLE`).
pub const PROTECTED_QUOTA_D_TRAITS: u16 = PROTECTED_ACCESSIBLE_TRAITS;
pub const STRATIFIED_TEAM_DESCRIPTOR_BYTES: usize = StratifiedTeamDescriptor::WIRE_BYTES;
pub const META_TEAM_BATON_CARRY_BYTES: usize = MetaTeamBatonCarry::WIRE_BYTES;
pub const QUOTA_D_SLOT_INDEX: usize = StratifiedTeamDescriptor::QUOTA_D_SLOT_IDX;
pub const COHORT_SPHERICAL_DP_K_MIN: usize = 5;
pub const ORG_EXPORT_MIN_ACTIVE_COHORT: usize = 3;
pub const CANARY_DRIFT_Z_MAX: f64 = 1.50;
pub const ORG_XSD_DETERMINISTIC_ERROR_GATE: f64 = 1e-9;
pub const PRIVACY_RETROACTIVE_WINDOW_MS: u64 = 5_000;
pub const VISION_NN_DIAG_SEED: u64 = 20_260_501;
pub const VISION_NN_HOLDOUT_EPISODES: usize = 240;
pub const VISION_NN_BOOTSTRAP_ITERATIONS: usize = 10_000;
pub const VISION_NN_SUBGROUPS: [&str; 3] = ["P1", "P2", "P5"];
pub const NN_PANEL_B3_GRID_DIM: (usize, usize) = (7, 7);
/// B1 scenario-state label from `louis-vision/apps/vision/ui/js/nn-panel.js`.
pub const NN_PANEL_B1_OBSERVING_KO: &str = "관측";
/// `LV-VNN-15`: `PaceScale` normalization is on-device only; nothing is exported.
pub const RAW_HEALTH_TELEMETRY_EXPORT_BYTES: u64 = 0;

const _: () = assert!(size_of::<StratifiedTeamDescriptor>() == STRATIFIED_TEAM_DESCRIPTOR_BYTES);
const _: () = assert!(STRATIFIED_TEAM_DESCRIPTOR_BYTES == 944);
const _: () = assert!(size_of::<MetaTeamBatonCarry>() == META_TEAM_BATON_CARRY_BYTES);
const _: () = assert!(META_TEAM_BATON_CARRY_BYTES == 2368);

/// `LV-VNN-15`: a 944 B stratified team descriptor with a stateful Slot 1 pin.
///
/// A sighted-majority wave may replace the elite course in Slot 0, but Slot 1
/// (Quota D, `0x0003`) is structurally immutable and survives every wave.
#[derive(Debug, Clone, PartialEq)]
pub struct QuotaDDescriptorLedger {
    pub descriptor: StratifiedTeamDescriptor,
    pub sighted_majority_waves: u32,
    pub quota_d_survived_waves: u32,
    pub raw_health_export_bytes: u64,
}

impl QuotaDDescriptorLedger {
    pub fn new(descriptor: StratifiedTeamDescriptor) -> Self {
        Self {
            descriptor,
            sighted_majority_waves: 0,
            quota_d_survived_waves: 0,
            raw_health_export_bytes: RAW_HEALTH_TELEMETRY_EXPORT_BYTES,
        }
    }

    /// `quota_d_slot1_pinned == true`: Slot 1 is reserved, active and protected.
    pub fn quota_d_slot1_pinned(&self) -> bool {
        self.descriptor.quota_d_pinned_slot as usize == QUOTA_D_SLOT_INDEX
            && self.descriptor.active_mask & (1u8 << QUOTA_D_SLOT_INDEX) != 0
            && self.descriptor.slots[QUOTA_D_SLOT_INDEX].active == 1
            && is_quota_d_protected(self.descriptor.slots[QUOTA_D_SLOT_INDEX].trait_mask)
    }

    /// `LV-VNN-15`: a sighted-majority wave may replace Slot 0 only. Returns
    /// whether Slot 1 was preserved byte-for-byte.
    pub fn ingest_sighted_majority_wave(
        &mut self,
        sighted_runs: u32,
        replacement_elite_slot: StratifiedVmfSlotWire,
    ) -> bool {
        if sighted_runs < 10 {
            return false;
        }
        let slot1_before = self.descriptor.slots[QUOTA_D_SLOT_INDEX];
        self.descriptor.slots[0] = replacement_elite_slot;
        self.sighted_majority_waves += 1;
        let preserved = self.descriptor.slots[QUOTA_D_SLOT_INDEX] == slot1_before
            && self.quota_d_slot1_pinned();
        if preserved {
            self.quota_d_survived_waves += 1;
        }
        preserved
    }

    /// `quota_d_survival_rate == 1.0` means every applied wave kept Slot 1.
    pub fn quota_d_survival_rate(&self) -> f64 {
        if self.sighted_majority_waves == 0 {
            1.0
        } else {
            self.quota_d_survived_waves as f64 / self.sighted_majority_waves as f64
        }
    }
}

/// `LV-VNN-15` on-device `PaceScale` normalization: `rho_u = 3.0` turns a raw
/// 15,000 ms into 5,000 ms. Raw health telemetry never leaves the device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnDevicePaceScale {
    scale: PaceScale,
}

impl OnDevicePaceScale {
    pub fn from_rho_u(rho_u: f64) -> Self {
        Self {
            scale: PaceScale::from_rho_u(rho_u),
        }
    }

    pub fn normalize_split_ms(&self, raw_ms: u32) -> f64 {
        self.scale.normalize_split_ms(raw_ms)
    }

    pub fn exported_raw_health_bytes(&self) -> u64 {
        RAW_HEALTH_TELEMETRY_EXPORT_BYTES
    }
}

pub fn normalize_on_device_pacescale(raw_ms: u32, rho_u: f64) -> f64 {
    OnDevicePaceScale::from_rho_u(rho_u).normalize_split_ms(raw_ms)
}

/// `LV-VNN-16`: Brewer-Nash N2SF export gate.
///
/// Any conflicting-org bitmap overlap, Classified -> Open crossing, active
/// cohort below 3 or spherical-DP cohort below `k_min = 5` exports 0 bytes.
pub fn evaluate_brewer_nash_n2sf_export_bytes(
    conflict_bitmap_overlap: u64,
    from_classified_to_open: bool,
    active_cohort_n: usize,
    dp_cohort_n: usize,
    payload_bytes: usize,
) -> usize {
    if conflict_bitmap_overlap != 0
        || from_classified_to_open
        || active_cohort_n < ORG_EXPORT_MIN_ACTIVE_COHORT
        || dp_cohort_n < COHORT_SPHERICAL_DP_K_MIN
    {
        0
    } else {
        payload_bytes
    }
}

/// View a fixed-layout plain-data wire struct as its raw bytes.
pub fn wire_bytes<T>(value: &T) -> &[u8] {
    // SAFETY: callers pass fixed-layout plain integer/f32 wire structs whose
    // `size_of` equals the contracted byte length. Reading a `&T` as bytes is
    // always in-bounds for `size_of::<T>()` bytes.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

pub fn baton_nonzero_bytes(carry: &MetaTeamBatonCarry) -> usize {
    wire_bytes(carry).iter().filter(|&&byte| byte != 0).count()
}

/// FullLockdown: volatile-zeroize all 2,368 B of the team baton and return the
/// remaining nonzero byte count (must be 0).
pub fn full_lockdown_zeroize_baton(carry: &mut MetaTeamBatonCarry) -> usize {
    carry.volatile_zeroize();
    baton_nonzero_bytes(carry)
}

/// FullLockdown 5-second retroactive privacy window: drop ring-buffer entries
/// whose timestamp lies inside `(lock_at_ms - 5_000, lock_at_ms]`.
pub fn retain_outside_retroactive_privacy_window<T>(
    ring: &mut Vec<(u64, T)>,
    lock_at_ms: u64,
) -> usize {
    let before = ring.len();
    ring.retain(|(ts, _)| ts.saturating_add(PRIVACY_RETROACTIVE_WINDOW_MS) < lock_at_ms);
    before - ring.len()
}

/// The five `nn-panel.js` B1 scenario states (`STATE_KO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NnPanelB1State {
    Active,
    Seen,
    Unseen,
    SkippedForm,
    NoRecord,
}

impl NnPanelB1State {
    pub const fn ko_label(self) -> &'static str {
        match self {
            Self::Active => "진행",
            Self::Seen => "관측",
            Self::Unseen => "미관측",
            Self::SkippedForm => "형태 생략",
            Self::NoRecord => "미기록",
        }
    }
}

/// `louis-vision` `nn-panel.js` B1/B2/B3 synchronization snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NnPanelSyncSnapshot {
    pub b1_state_ko: &'static str,
    pub b2_active_gen: u32,
    pub b2_e3_gate_passed: bool,
    pub b2_canary_rolled_back: bool,
    pub b3_grid_dim: (usize, usize),
}

impl NnPanelSyncSnapshot {
    pub fn observing(active_gen: u32, e3_gate_passed: bool, canary_rolled_back: bool) -> Self {
        Self {
            b1_state_ko: NN_PANEL_B1_OBSERVING_KO,
            b2_active_gen: active_gen,
            b2_e3_gate_passed: e3_gate_passed,
            b2_canary_rolled_back: canary_rolled_back,
            b3_grid_dim: NN_PANEL_B3_GRID_DIM,
        }
    }
}

/// Result of one `LV-VNN-18` generation evaluation (diagnostic detail; the
/// boolean `VisionClosedLoopLedger::evaluate_candidate_generation` API is the
/// contract-facing promotion decision).
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationGateReport {
    pub candidate_generation: u32,
    pub orthonormality_gate_passed: bool,
    pub e3_gate_passed: bool,
    pub canary_gate_passed: bool,
    pub subgroup_ci975_ms: BTreeMap<String, f64>,
    pub worst_subgroup_ci975_ms: f64,
    pub promoted: bool,
    pub rolled_back: bool,
    pub active_generation_after: u32,
    pub active_standard_course_after: String,
    pub standard_course_reinstated: bool,
}

/// `LV-VNN-18`: stateful multi-generation promotion / poisoned-canary rollback
/// ledger. `active_generation` only moves forward on a passing candidate; a
/// failing candidate leaves the pointer where it was and reinstates the
/// displaced standard course.
#[derive(Debug, Clone)]
pub struct VisionClosedLoopLedger {
    pub active_generation: u32,
    pub active_latencies_by_subgroup: BTreeMap<String, Vec<f64>>,
    pub active_standard_course: String,
    pub superseded_standard_course: Option<String>,
    pub last_panel_snapshot: NnPanelSyncSnapshot,
    pub last_gate_report: Option<GenerationGateReport>,
    pub standard_course_reinstated: bool,
}

impl VisionClosedLoopLedger {
    pub fn new(gen0_by_subgroup: BTreeMap<String, Vec<f64>>, initial_course: &str) -> Self {
        Self {
            active_generation: 0,
            active_latencies_by_subgroup: gen0_by_subgroup,
            active_standard_course: initial_course.to_string(),
            superseded_standard_course: None,
            last_panel_snapshot: NnPanelSyncSnapshot::observing(0, true, false),
            last_gate_report: None,
            standard_course_reinstated: false,
        }
    }

    /// Contract-facing promotion decision. See
    /// [`Self::evaluate_candidate_generation_detailed`] for the gate breakdown.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_candidate_generation(
        &mut self,
        candidate_gen: u32,
        cand_by_subgroup: BTreeMap<String, Vec<f64>>,
        candidate_course: &str,
        canary_drift_z: f64,
        orthonormality_error: f64,
        diag_seed: u64,
        bootstrap_iters: usize,
    ) -> bool {
        self.evaluate_candidate_generation_detailed(
            candidate_gen,
            cand_by_subgroup,
            candidate_course,
            canary_drift_z,
            orthonormality_error,
            diag_seed,
            bootstrap_iters,
        )
        .promoted
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_candidate_generation_detailed(
        &mut self,
        candidate_gen: u32,
        cand_by_subgroup: BTreeMap<String, Vec<f64>>,
        candidate_course: &str,
        canary_drift_z: f64,
        orthonormality_error: f64,
        diag_seed: u64,
        bootstrap_iters: usize,
    ) -> GenerationGateReport {
        let orthonormality_gate_passed = orthonormality_error.is_finite()
            && orthonormality_error < ORG_XSD_DETERMINISTIC_ERROR_GATE;
        let generation_is_newer = candidate_gen > self.active_generation;

        // OrgXSD deterministic gate consumes the basis orthonormality error,
        // never the intentional truncated reconstruction residual. A candidate
        // that fails this pre-gate is rejected without touching the active
        // pointer or the reinstatement ledger.
        if !orthonormality_gate_passed || !generation_is_newer {
            let report = GenerationGateReport {
                candidate_generation: candidate_gen,
                orthonormality_gate_passed,
                e3_gate_passed: false,
                canary_gate_passed: false,
                subgroup_ci975_ms: BTreeMap::new(),
                worst_subgroup_ci975_ms: f64::INFINITY,
                promoted: false,
                rolled_back: false,
                active_generation_after: self.active_generation,
                active_standard_course_after: self.active_standard_course.clone(),
                standard_course_reinstated: false,
            };
            self.last_gate_report = Some(report.clone());
            return report;
        }

        let mut subgroup_ci975_ms: BTreeMap<String, f64> = BTreeMap::new();
        let mut e3_gate_passed = !cand_by_subgroup.is_empty()
            && cand_by_subgroup.len() == self.active_latencies_by_subgroup.len()
            && cand_by_subgroup
                .keys()
                .all(|subgroup| self.active_latencies_by_subgroup.contains_key(subgroup));

        if e3_gate_passed {
            for (subgroup, reference) in &self.active_latencies_by_subgroup {
                let candidate = &cand_by_subgroup[subgroup];
                if candidate.is_empty()
                    || candidate.len() != reference.len()
                    || candidate
                        .iter()
                        .chain(reference.iter())
                        .any(|ms| !ms.is_finite())
                {
                    e3_gate_passed = false;
                    continue;
                }
                let ci975 =
                    paired_bootstrap_ci975(candidate, reference, diag_seed, bootstrap_iters);
                subgroup_ci975_ms.insert(subgroup.clone(), ci975);
                if !(ci975 <= 0.0) {
                    e3_gate_passed = false;
                }
            }
        }

        let worst_subgroup_ci975_ms = if subgroup_ci975_ms.is_empty() {
            f64::INFINITY
        } else {
            subgroup_ci975_ms
                .values()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        };

        let canary_gate_passed = canary_drift_z.is_finite() && canary_drift_z < CANARY_DRIFT_Z_MAX;
        let gate_passed = e3_gate_passed && canary_gate_passed;

        if !gate_passed {
            // Automatic canary rollback + QuarantineLedger standard-course
            // reinstatement. The active generation pointer is left untouched.
            let standard_course_reinstated =
                if let Some(previous_standard) = self.superseded_standard_course.take() {
                    self.active_standard_course = previous_standard;
                    true
                } else {
                    false
                };
            self.standard_course_reinstated = standard_course_reinstated;
            self.last_panel_snapshot =
                NnPanelSyncSnapshot::observing(self.active_generation, false, true);
            let report = GenerationGateReport {
                candidate_generation: candidate_gen,
                orthonormality_gate_passed,
                e3_gate_passed,
                canary_gate_passed,
                subgroup_ci975_ms,
                worst_subgroup_ci975_ms,
                promoted: false,
                rolled_back: true,
                active_generation_after: self.active_generation,
                active_standard_course_after: self.active_standard_course.clone(),
                standard_course_reinstated,
            };
            self.last_gate_report = Some(report.clone());
            return report;
        }

        if self.superseded_standard_course.is_none() {
            self.superseded_standard_course = Some(self.active_standard_course.clone());
        }
        self.active_generation = candidate_gen;
        self.active_latencies_by_subgroup = cand_by_subgroup;
        self.active_standard_course = candidate_course.to_string();
        self.standard_course_reinstated = false;
        self.last_panel_snapshot = NnPanelSyncSnapshot::observing(candidate_gen, true, false);
        let report = GenerationGateReport {
            candidate_generation: candidate_gen,
            orthonormality_gate_passed,
            e3_gate_passed,
            canary_gate_passed,
            subgroup_ci975_ms,
            worst_subgroup_ci975_ms,
            promoted: true,
            rolled_back: false,
            active_generation_after: candidate_gen,
            active_standard_course_after: self.active_standard_course.clone(),
            standard_course_reinstated: false,
        };
        self.last_gate_report = Some(report.clone());
        report
    }
}

/// One-sided 97.5% paired-bootstrap bound for `candidate - reference`.
/// Lower is better: a candidate is non-inferior when the bound is `<= 0.0`.
pub fn paired_bootstrap_ci975(
    candidate_ms: &[f64],
    reference_ms: &[f64],
    seed: u64,
    iterations: usize,
) -> f64 {
    assert_eq!(candidate_ms.len(), reference_ms.len());
    assert!(!candidate_ms.is_empty());
    let diffs: Vec<f64> = candidate_ms
        .iter()
        .zip(reference_ms)
        .map(|(candidate, reference)| candidate - reference)
        .collect();
    paired_bootstrap_ci95(&diffs, iterations, seed).1
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_schema::team_wire::ZeroFp16Q8Block;

    fn basis_slot(axis: usize, trait_mask: u16, hits: u32) -> StratifiedVmfSlotWire {
        let mut mu_q8 = [ZeroFp16Q8Block::default(); 8];
        let mut block = [0.0f32; 32];
        block[axis % 32] = 1.0;
        mu_q8[axis / 32] = ZeroFp16Q8Block::quantize(&block);
        StratifiedVmfSlotWire {
            mu_q8,
            kappa: 18.0,
            weight: 4.0,
            hits,
            trait_mask,
            role_id: 0,
            active: 1,
        }
    }

    fn fully_populated_baton() -> MetaTeamBatonCarry {
        // Every one of the 2,368 bytes is deliberately non-zero (including the
        // f32 scale bytes 0x3f 0x80 0x80 0x80) so the zeroize proof is total.
        let block = ZeroFp16Q8Block {
            scale: f32::from_bits(0x3f80_8080),
            qs: [1i8; 32],
        };
        MetaTeamBatonCarry {
            source_cp_hash20: [0x11; 20],
            target_cp_hash20: [0x22; 20],
            epoch_scope_tag: [0x33; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: u16::from_le_bytes([0x11, 0x11]),
            flags: 0x0101_0101,
            reserved: [0x44; 8],
            blocks: [block; 64],
        }
    }

    fn latency_group(base: f64) -> Vec<f64> {
        (0..80).map(|i| base + ((i % 7) as f64) * 15.0).collect()
    }

    #[test]
    fn lv_vnn_15_quota_d_slot1_pin_and_zero_health_telemetry() {
        assert_eq!(size_of::<StratifiedTeamDescriptor>(), 944);
        assert_eq!(STRATIFIED_TEAM_DESCRIPTOR_BYTES, 944);
        assert_eq!(PROTECTED_QUOTA_D_TRAITS, 0x0003);
        assert_eq!(QUOTA_D_SLOT_INDEX, 1);

        let mut descriptor = StratifiedTeamDescriptor::empty([0xA5; 20], [0x5A; 8]);
        descriptor.slots[0] = basis_slot(0, 0x0001, 60);
        descriptor.slots[1] = basis_slot(1, PROTECTED_QUOTA_D_TRAITS, 4);
        descriptor.active_mask = 0b011;
        let slot1_before = descriptor.slots[1];

        let mut ledger = QuotaDDescriptorLedger::new(descriptor);
        assert!(
            ledger.quota_d_slot1_pinned(),
            "quota_d_slot1_pinned == true"
        );
        assert_eq!(
            ledger.descriptor.quota_d_pinned_slot as usize,
            QUOTA_D_SLOT_INDEX
        );

        // 60 sighted-majority runs may replace the elite course in Slot 0 only.
        let replacement = basis_slot(2, 0x0001, 60);
        for _ in 0..60 {
            assert!(ledger.ingest_sighted_majority_wave(60, replacement));
        }
        assert_eq!(ledger.sighted_majority_waves, 60);
        assert_eq!(ledger.descriptor.slots[0], replacement);
        assert_eq!(ledger.descriptor.slots[1], slot1_before);
        assert!(ledger.quota_d_slot1_pinned());
        assert_eq!(
            ledger.quota_d_survival_rate(),
            1.0,
            "quota_d_survival_rate == 1.0"
        );
        assert_eq!(
            ledger.raw_health_export_bytes, 0,
            "raw_health_export_bytes == 0"
        );
        assert_eq!(RAW_HEALTH_TELEMETRY_EXPORT_BYTES, 0);

        // Only a caller with both Quota D bits reaches the protected slot.
        let mut quota_d_obs = [0.0f32; 256];
        quota_d_obs[1] = 1.0;
        assert!(ledger
            .descriptor
            .evaluate_stratified_gate(&quota_d_obs, 0x0001, 0.90)
            .is_none());
        assert!(matches!(
            ledger
                .descriptor
                .evaluate_stratified_gate(&quota_d_obs, PROTECTED_QUOTA_D_TRAITS, 0.90),
            Some((slot, cos)) if slot == QUOTA_D_SLOT_INDEX && cos > 0.99
        ));

        // P2 rho_u = 3.0: 15,000 ms -> 5,000 ms, on-device only.
        let p2 = OnDevicePaceScale::from_rho_u(3.0);
        assert!((p2.normalize_split_ms(15_000) - 5_000.0).abs() < 1e-6);
        assert_eq!(p2.exported_raw_health_bytes(), 0);
        assert!((normalize_on_device_pacescale(15_000, 3.0) - 5_000.0).abs() < 1e-6);
    }

    #[test]
    fn lv_vnn_16_lockdown_baton_zeroize_and_brewer_nash_block() {
        assert_eq!(size_of::<MetaTeamBatonCarry>(), 2368);
        assert_eq!(META_TEAM_BATON_CARRY_BYTES, 2368);
        assert_eq!(COHORT_SPHERICAL_DP_K_MIN, 5);
        assert_eq!(ORG_EXPORT_MIN_ACTIVE_COHORT, 3);

        assert_eq!(
            evaluate_brewer_nash_n2sf_export_bytes(1, false, 6, 6, 944),
            0,
            "brewer_nash_conflict_export_bytes == 0"
        );
        assert_eq!(
            evaluate_brewer_nash_n2sf_export_bytes(0, true, 6, 6, 944),
            0
        );
        assert_eq!(
            evaluate_brewer_nash_n2sf_export_bytes(0, false, 2, 6, 944),
            0
        );
        assert_eq!(
            evaluate_brewer_nash_n2sf_export_bytes(0, false, 6, 4, 944),
            0
        );
        assert_eq!(
            evaluate_brewer_nash_n2sf_export_bytes(0, false, 6, 6, 944),
            944
        );
        assert!(COHORT_SPHERICAL_DP_K_MIN >= 5, "dp_k_min >= 5");

        let mut baton = fully_populated_baton();
        assert_eq!(baton_nonzero_bytes(&baton), META_TEAM_BATON_CARRY_BYTES);
        let baton_nonzero_bytes_after_lockdown = full_lockdown_zeroize_baton(&mut baton);
        assert_eq!(
            baton_nonzero_bytes_after_lockdown, 0,
            "baton_nonzero_bytes_after_lockdown == 0"
        );
        assert!(wire_bytes(&baton).iter().all(|&byte| byte == 0));

        // FullLockdown is retroactive for five seconds (CL-OVF-05/06 privacy).
        let mut ring = vec![
            (18_500u64, "safe_coa_header"),
            (21_200, "pre_otp_token_hint"),
            (24_900, "otp_digits_visible"),
        ];
        let erased = retain_outside_retroactive_privacy_window(&mut ring, 25_000);
        assert_eq!(erased, 2);
        assert_eq!(ring, vec![(18_500, "safe_coa_header")]);
    }

    #[test]
    fn lv_vnn_18_stateful_gen_promotion_and_poisoned_canary_reinstatement() {
        let gen0 = BTreeMap::from([
            ("P1".to_string(), latency_group(7300.0)),
            ("P2".to_string(), latency_group(7150.0)),
            ("P5".to_string(), latency_group(6750.0)),
        ]);
        let gen1 = BTreeMap::from([
            ("P1".to_string(), latency_group(6520.0)),
            ("P2".to_string(), latency_group(6340.0)),
            ("P5".to_string(), latency_group(6010.0)),
        ]);
        let gen2 = BTreeMap::from([
            ("P1".to_string(), latency_group(5560.0)),
            ("P2".to_string(), latency_group(5400.0)),
            ("P5".to_string(), latency_group(5130.0)),
        ]);
        let gen2b_poisoned = BTreeMap::from([
            ("P1".to_string(), latency_group(7010.0)),
            ("P2".to_string(), latency_group(6720.0)),
            ("P5".to_string(), latency_group(5050.0)),
        ]);

        let mut ledger = VisionClosedLoopLedger::new(gen0, "course_std_v0");
        assert_eq!(ledger.active_generation, 0);
        assert_eq!(ledger.active_standard_course, "course_std_v0");

        assert!(ledger.evaluate_candidate_generation(
            1,
            gen1,
            "course_distilled_v1",
            0.35,
            1.0e-15,
            VISION_NN_DIAG_SEED,
            2000,
        ));
        assert_eq!(ledger.active_generation, 1);
        assert_eq!(ledger.active_standard_course, "course_distilled_v1");

        assert!(ledger.evaluate_candidate_generation(
            2,
            gen2,
            "course_distilled_v2",
            0.40,
            9.9e-16,
            VISION_NN_DIAG_SEED,
            2000,
        ));
        assert_eq!(ledger.active_generation, 2);
        assert_eq!(ledger.active_standard_course, "course_distilled_v2");

        let gen2_report = ledger.last_gate_report.as_ref().unwrap();
        assert!(gen2_report.e3_gate_passed);
        assert!(
            gen2_report.worst_subgroup_ci975_ms <= 0.0,
            "gen2_bootstrap_ci975_ms <= 0.0: {}",
            gen2_report.worst_subgroup_ci975_ms
        );
        assert_eq!(gen2_report.subgroup_ci975_ms.len(), 3);
        assert!(gen2_report.subgroup_ci975_ms.values().all(|ci| *ci <= 0.0));

        let promoted = ledger.evaluate_candidate_generation(
            3,
            gen2b_poisoned,
            "course_canary_poisoned_v2b",
            2.15,
            9.9e-16,
            VISION_NN_DIAG_SEED,
            2000,
        );
        assert!(!promoted);
        assert_eq!(ledger.active_generation, 2, "gen2b_rolled_back_to_gen == 2");
        assert_eq!(ledger.active_standard_course, "course_std_v0");
        assert!(
            ledger.standard_course_reinstated,
            "standard_course_reinstated == true"
        );
        assert!(ledger.last_panel_snapshot.b2_canary_rolled_back);
        assert_eq!(ledger.last_panel_snapshot.b2_active_gen, 2);
        assert_eq!(ledger.last_panel_snapshot.b3_grid_dim, (7, 7));
        assert_eq!(ledger.last_panel_snapshot.b1_state_ko, "관측");
        assert!(!ledger.last_panel_snapshot.b2_e3_gate_passed);

        let rollback_report = ledger.last_gate_report.as_ref().unwrap();
        assert!(rollback_report.rolled_back);
        assert!(!rollback_report.canary_gate_passed);
        assert!(rollback_report.standard_course_reinstated);
    }

    #[test]
    fn bridge_rejects_orthonormality_failure_without_moving_the_pointer() {
        let gen0 = BTreeMap::from([("P1".to_string(), latency_group(7300.0))]);
        let gen1 = BTreeMap::from([("P1".to_string(), latency_group(6520.0))]);
        let mut ledger = VisionClosedLoopLedger::new(gen0, "course_std_v0");

        let report = ledger.evaluate_candidate_generation_detailed(
            1,
            gen1,
            "course_distilled_v1",
            0.35,
            1.0e-9, // must be strictly below the deterministic gate
            VISION_NN_DIAG_SEED,
            500,
        );
        assert!(!report.promoted);
        assert!(!report.rolled_back);
        assert!(!report.orthonormality_gate_passed);
        assert_eq!(ledger.active_generation, 0);
        assert_eq!(ledger.active_standard_course, "course_std_v0");
    }

    #[test]
    fn bridge_canary_drift_alone_rolls_back_a_statistically_clean_candidate() {
        let gen0 = BTreeMap::from([("P1".to_string(), latency_group(7300.0))]);
        let gen1 = BTreeMap::from([("P1".to_string(), latency_group(6520.0))]);
        let gen2 = BTreeMap::from([("P1".to_string(), latency_group(5560.0))]);
        let mut ledger = VisionClosedLoopLedger::new(gen0, "course_std_v0");
        assert!(ledger.evaluate_candidate_generation(
            1,
            gen1,
            "course_distilled_v1",
            0.35,
            1.0e-15,
            VISION_NN_DIAG_SEED,
            500,
        ));
        let report = ledger.evaluate_candidate_generation_detailed(
            2,
            gen2,
            "course_distilled_v2",
            CANARY_DRIFT_Z_MAX,
            1.0e-15,
            VISION_NN_DIAG_SEED,
            500,
        );
        assert!(report.e3_gate_passed);
        assert!(!report.canary_gate_passed);
        assert!(!report.promoted);
        assert!(report.rolled_back);
        assert_eq!(ledger.active_generation, 1);
        assert_eq!(ledger.active_standard_course, "course_std_v0");
    }
}
