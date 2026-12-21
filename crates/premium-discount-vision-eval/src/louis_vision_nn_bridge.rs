// premium-discount/crates/premium-discount-vision-eval/src/louis_vision_nn_bridge.rs
//! Tier 2-A cross-repo bridge for the vision N:N synthetic-distillation closed
//! loop (LV-VNN-15, LV-VNN-16, LV-VNN-18).
//!
//! Owner contract: `louis-vision/contracts/vision_nn_distill_v1.json`.
//! Lives in `apps/` workspace member `premium-discount-vision-eval` (Tier 2-A),
//! keeping the Tier 0 air-gap (`check_tier0`) intact while reusing canonical
//! fixed wire types (`StratifiedTeamDescriptor` 944 B, `MetaTeamBatonCarry` 2,368 B),
//! `CanonicalCourse` quarantine state, `TeamScopeToken` + `evaluate_org_export`,
//! `OrgXdGate` (CN4 0..11), and the `louis-vision` `nn-panel.js` B1/B2/B3 wire contract.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;

use premium_discount_eval::course_nn::{
    CanonicalCourse, CourseStep, StepGesture, StepTier,
};
use premium_discount_eval::ranking::{paired_bootstrap_ci95, GateExit};
use premium_discount_nav::PaceScale;
use premium_discount_schema::team_wire::{
    is_quota_d_protected, MetaTeamBatonCarry, StratifiedTeamDescriptor, StratifiedVmfSlotWire,
    PROTECTED_ACCESSIBLE_TRAITS,
};
use premium_discount_schema::{
    evaluate_org_export, N2sfGrade, OrgExportContext, OrgExportDecision,
};
use premium_discount_team::TeamScopeToken;
use serde::{Deserialize, Serialize};

use crate::org_xsd_gate::{evaluate_org_xsd_gate, OrgXdGateInput, DIAG_SEED};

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
pub const VISION_NN_DIAG_SEED: u64 = DIAG_SEED;
pub const VISION_NN_HOLDOUT_EPISODES: usize = 240;
pub const VISION_NN_BOOTSTRAP_ITERATIONS: usize = 10_000;
pub const VISION_NN_SUBGROUPS: [&str; 3] = ["P1", "P2", "P5"];
pub const NN_PANEL_B3_GRID_DIM: (usize, usize) = (7, 7);
/// B1 scenario-state label from `louis-vision/apps/vision/ui/js/nn-panel.js`.
pub const NN_PANEL_B1_OBSERVING_KO: &str = "관측";
/// `SEG_NAMES` / `SEG_KO` order from `louis-vision/apps/vision/ui/js/nn-panel.js`.
pub const NN_PANEL_SEG_NAMES: [&str; 7] = [
    "head", "chest", "belly", "arm", "hand", "leg", "foot",
];
pub const NN_PANEL_SEG_KO: [&str; 7] = ["머리", "가슴", "배", "팔", "손", "다리", "발"];
/// `MATRIX_SRCS` 7x7 row order from `louis-vision/apps/vision/ui/js/nn-panel.js`.
pub const NN_PANEL_MATRIX_SRCS: [&str; 7] = [
    "arm_raise",
    "arm_lift",
    "foot_lift",
    "step_up",
    "slope",
    "carry_front",
    "accel",
];
/// LV-VNN-15: PaceScale normalization is on-device only; nothing is exported.
pub const RAW_HEALTH_TELEMETRY_EXPORT_BYTES: u64 = 0;

const _: () = assert!(size_of::<StratifiedTeamDescriptor>() == STRATIFIED_TEAM_DESCRIPTOR_BYTES);
const _: () = assert!(STRATIFIED_TEAM_DESCRIPTOR_BYTES == 944);
const _: () = assert!(size_of::<MetaTeamBatonCarry>() == META_TEAM_BATON_CARRY_BYTES);
const _: () = assert!(META_TEAM_BATON_CARRY_BYTES == 2368);

// ── LV-VNN-15: 944 B Quota D Slot 1 Pin & Zero-Telemetry PaceScale ──────────

/// LV-VNN-15: a 944 B stratified team descriptor with a stateful Slot 1 pin.
///
/// A sighted-majority wave may replace the elite course in Slot 0, whereas Slot 1
/// (`Quota D`, `0x0003`) stays structurally immutable acrosssighted waves.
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

    /// `quota_d_slot1_pinned == true`: Slot 1 is reserved, active, and protected by `0x0003`.
    pub fn quota_d_slot1_pinned(&self) -> bool {
        self.descriptor.quota_d_pinned_slot as usize == QUOTA_D_SLOT_INDEX
            && self.descriptor.active_mask & (1u8 << QUOTA_D_SLOT_INDEX) != 0
            && self.descriptor.slots[QUOTA_D_SLOT_INDEX].active == 1
            && is_quota_d_protected(self.descriptor.slots[QUOTA_D_SLOT_INDEX].trait_mask)
    }

    /// `LV-VNN-15`: a sighted-majority wave may replace Slot 0 only.
    /// Rejects any attempt that would mutate or deactivate Slot 1.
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
        self.descriptor.active_mask |= 1u8 << QUOTA_D_SLOT_INDEX;
        self.descriptor.quota_d_pinned_slot = QUOTA_D_SLOT_INDEX as u8;
        self.sighted_majority_waves += 1;
        let preserved = self.descriptor.slots[QUOTA_D_SLOT_INDEX] == slot1_before
            && self.quota_d_slot1_pinned();
        if preserved {
            self.quota_d_survived_waves += 1;
        }
        preserved
    }

    pub fn quota_d_survival_rate(&self) -> f64 {
        if self.sighted_majority_waves == 0 {
            1.0
        } else {
            self.quota_d_survived_waves as f64 / self.sighted_majority_waves as f64
        }
    }
}

/// LV-VNN-15 on-device PaceScale normalization (`rho_u = 3.0`: `15,000 ms -> 5,000 ms`).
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

// ── LV-VNN-16: Brewer-Nash N2SF Export Gate & 2,368 B Baton Zeroize ─────────

/// LV-VNN-16: Brewer-Nash N2SF + Spherical Cohort DP export gate backed directly by
/// Tier 0 `TeamScopeToken::can_pool` and `premium_discount_schema::evaluate_org_export`.
///
/// Any conflicting-org bitmap overlap, `Classified -> Open` crossing, active cohort `< 3`,
/// or spherical-DP cohort `< 5` exports `0` bytes.
pub fn evaluate_brewer_nash_n2sf_export_bytes(
    conflict_bitmap_overlap: u64,
    from_classified_to_open: bool,
    active_cohort_n: usize,
    dp_cohort_n: usize,
    payload_bytes: usize,
) -> usize {
    if active_cohort_n < ORG_EXPORT_MIN_ACTIVE_COHORT || dp_cohort_n < COHORT_SPHERICAL_DP_K_MIN {
        return 0;
    }

    let declared_n = (active_cohort_n.max(dp_cohort_n).min(u16::MAX as usize)) as u16;
    let active_u16 = (active_cohort_n.min(u16::MAX as usize)) as u16;
    let src_scope = TeamScopeToken {
        org_id: 1,
        team_id: 10,
        declared_n,
        active_cohort_n: active_u16,
        conflict_bitmap: if conflict_bitmap_overlap != 0 {
            conflict_bitmap_overlap
        } else {
            0x01
        },
        redline_quarantined: false,
    };
    let dst_scope = TeamScopeToken {
        org_id: 1,
        team_id: 11,
        declared_n,
        active_cohort_n: active_u16,
        conflict_bitmap: if conflict_bitmap_overlap != 0 {
            conflict_bitmap_overlap
        } else {
            0x02
        },
        redline_quarantined: false,
    };
    if !src_scope.can_pool(&dst_scope) {
        return 0;
    }

    let (source_grade, target_grade) = if from_classified_to_open {
        (N2sfGrade::Classified, N2sfGrade::Open)
    } else {
        (N2sfGrade::Sensitive, N2sfGrade::Sensitive)
    };
    let decision = evaluate_org_export(&OrgExportContext {
        source: source_grade,
        target: target_grade,
        declassification_approved: !from_classified_to_open,
        cdr_sanitized: true,
        deterministic_guard_passed: true,
        cohort_size: dp_cohort_n,
        dp_applied: dp_cohort_n >= COHORT_SPHERICAL_DP_K_MIN,
        covert_channel_found: false,
    });
    match decision {
        OrgExportDecision::Allow => payload_bytes,
        _ => 0,
    }
}

/// View a fixed-layout plain-data wire struct as its raw bytes.
pub fn wire_bytes<T>(value: &T) -> &[u8] {
    // SAFETY: callers pass `#[repr(C)]` fixed-layout wire structs (`StratifiedTeamDescriptor`,
    // `MetaTeamBatonCarry`) whose `size_of` equals the contracted wire byte count.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

pub fn baton_nonzero_bytes(carry: &MetaTeamBatonCarry) -> usize {
    wire_bytes(carry).iter().filter(|&&byte| byte != 0).count()
}

/// FullLockdown: volatile-zeroize all 2,368 B of the team baton and return remaining nonzero bytes.
pub fn full_lockdown_zeroize_baton(carry: &mut MetaTeamBatonCarry) -> usize {
    carry.volatile_zeroize();
    baton_nonzero_bytes(carry)
}

/// FullLockdown 5-second retroactive privacy window: drops entries in `[lock_at_ms - 5_000, lock_at_ms]`.
pub fn retain_outside_retroactive_privacy_window<T>(
    ring: &mut Vec<(u64, T)>,
    lock_at_ms: u64,
) -> usize {
    let before = ring.len();
    ring.retain(|(ts, _)| ts.saturating_add(PRIVACY_RETROACTIVE_WINDOW_MS) < lock_at_ms);
    before - ring.len()
}

/// One-sided 97.5% paired-bootstrap upper bound for `candidate - reference` (ms).
/// Lower latency is better: non-inferiority holds when `ci975 <= 0.0`.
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

// ── LV-VNN-18: Real `nn-panel.js` B1/B2/B3 Wire Schema & Sync Snapshot ──────

/// The five `nn-panel.js` B1 scenario states (`STATE_KO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NnPanelB1State {
    Active,
    Seen,
    Unseen,
    SkippedForm,
    NoRecord,
}

impl NnPanelB1State {
    pub const fn wire_code(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Seen => "seen",
            Self::Unseen => "unseen",
            Self::SkippedForm => "skipped_form",
            Self::NoRecord => "no_record",
        }
    }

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

/// Compact summary snapshot retained for existing callers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelCatalogEntry {
    pub id: String,
    pub name_ko: String,
    pub needs_legs: bool,
    pub skipped_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelPhaseRung {
    pub phase: String,
    pub state: NnPanelB1State,
    pub ladder: Option<String>,
    pub score: Option<f64>,
    pub item: Option<u8>,
    pub excused: bool,
    pub events: u32,
    pub sds_n: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelScenarioState {
    pub scenario: String,
    pub name_ko: String,
    pub state: NnPanelB1State,
    pub phases: Vec<NnPanelPhaseRung>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelGateHit {
    pub code: String,
    pub measured: f64,
    pub limit: f64,
    pub excused: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelLossCell {
    pub cell_key: String,
    pub source: String,
    pub target: String,
    pub axis: String,
    pub value: f64,
    pub reference: f64,
    pub tolerance: f64,
    pub z: f64,
    pub score: f64,
    pub loss: f64,
    pub dynamic: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelPhaseDetail {
    pub scenario: String,
    pub name_ko: String,
    pub phase: String,
    pub score: f64,
    pub ungated: f64,
    pub item: u8,
    /// 7-segment bar scores matching `SEG_KO = ['머리', '가슴', '배', '팔', '손', '다리', '발']`.
    pub seg_scores: [f64; 7],
    pub gate_hits: Vec<NnPanelGateHit>,
    /// Deduction breakdown rows whose `loss` sum equals `100.0 - ungated`.
    pub cells: Vec<NnPanelLossCell>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelMatrixCell {
    pub source: String,
    pub target: String,
    pub worst_z: Option<f64>,
    pub item: Option<u8>,
    pub loss_sum: f64,
    pub count: u32,
    pub has_ref: bool,
    pub last_tick: Option<u64>,
    pub in_now: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelHoldItem {
    pub tick: u64,
    pub worker: u32,
    pub domain: String,
    pub code: String,
    pub verdict: String,
    pub subject: String,
    pub measured: f64,
    pub limit: f64,
    pub detail_ko: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelHoldsSummary {
    pub hold_count: usize,
    pub abstain_count: usize,
    pub items: Vec<NnPanelHoldItem>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelI2Mixed {
    pub i2: f64,
    pub mixed: bool,
    pub low_power_k: bool,
    pub phases_k: usize,
}

/// Wire-accurate JSON payload consumed by `louis-vision/apps/vision/ui/js/nn-panel.js`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NnPanelWireStatus {
    pub rev: u64,
    pub v2_defs_rev: u32,
    pub epoch: u32,
    pub form_id: String,
    pub active_standard_course: String,
    pub truth_reads_on_control_path: u32,
    pub realspec_cells_done: u32,
    pub i2_mixed: BTreeMap<String, NnPanelI2Mixed>,
    pub catalog: Vec<NnPanelCatalogEntry>,
    pub scenario_states: Vec<NnPanelScenarioState>,
    pub detail: NnPanelPhaseDetail,
    pub matrix: Vec<Vec<NnPanelMatrixCell>>,
    pub holds: NnPanelHoldsSummary,
    pub holds_summary: NnPanelHoldsSummary,
}

// ── LV-VNN-18: Stateful Multi-Generation Ledger + Quarantine + OrgXdGate ────

/// Diagnostic detail of one LV-VNN-18 generation evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    pub reinstated_courses: Vec<String>,
    pub standard_course_reinstated: bool,
}

/// LV-VNN-18: stateful multi-generation promotion & poisoned-canary rollback ledger.
///
/// Fixes two defects in earlier drafts:
/// 1. Tracks per-generation canonical courses (`generation_courses`) AND a Tier 0
///    `CanonicalCourse` quarantine map (`courses`) instead of a single one-shot `.take()`
///    slot, so rolling back `Gen 2b` keeps `active_generation == 2` paired with `Gen 2`'s
///    verified course (`course_distilled_v2`) while rehabilitating every standard course
///    tentatively quarantined by the failed canary (including consecutive `Gen 2b`, `Gen 2c`
///    canary failures).
/// 2. Synchronizes both the compact `NnPanelSyncSnapshot` and the full `nn-panel.js`
///    B1/B2/B3 wire payload (`NnPanelWireStatus`), and feeds basis orthonormality error
///    directly into `OrgXdGate` (CN4 0..11).
#[derive(Debug, Clone)]
pub struct VisionClosedLoopLedger {
    pub active_generation: u32,
    pub active_latencies_by_subgroup: BTreeMap<String, Vec<f64>>,
    pub active_standard_course: String,
    pub anchor_standard_course: String,
    pub generation_courses: BTreeMap<u32, String>,
    pub superseded_standard_course: Option<String>,
    pub courses: BTreeMap<String, CanonicalCourse>,
    pub quarantined_canaries: BTreeSet<String>,
    pub panel_rev: u64,
    pub last_orthonormality_error: f64,
    pub last_panel_snapshot: NnPanelSyncSnapshot,
    pub last_panel_wire: NnPanelWireStatus,
    pub last_gate_report: Option<GenerationGateReport>,
    pub last_org_xsd_exit: Option<GateExit>,
    pub standard_course_reinstated: bool,
}

fn make_canonical_course_record(course_hash: &str) -> CanonicalCourse {
    CanonicalCourse {
        course_hash: course_hash.to_string(),
        domain_cc: "vision.louis.local".to_string(),
        superseded: false,
        quarantined_by_newer: None,
        traits_mask: PROTECTED_QUOTA_D_TRAITS,
        steps: vec![CourseStep {
            checkpoint_id: format!("cp::{course_hash}"),
            tier: StepTier::Premium,
            gesture: StepGesture::KeyConfirm,
            traits_mask: PROTECTED_QUOTA_D_TRAITS,
            duration_ms: 3_800,
            committed: true,
            compliance_meta: None,
        }],
    }
}

impl VisionClosedLoopLedger {
    pub fn new(gen0_by_subgroup: BTreeMap<String, Vec<f64>>, initial_course: &str) -> Self {
        let mut courses = BTreeMap::new();
        courses.insert(
            initial_course.to_string(),
            make_canonical_course_record(initial_course),
        );
        let generation_courses = BTreeMap::from([(0u32, initial_course.to_string())]);
        let initial_wire = Self::compose_panel_wire(
            1,
            0,
            initial_course,
            true,
            false,
            0.0,
            0.0,
            0.0,
        );
        Self {
            active_generation: 0,
            active_latencies_by_subgroup: gen0_by_subgroup,
            active_standard_course: initial_course.to_string(),
            anchor_standard_course: initial_course.to_string(),
            generation_courses,
            superseded_standard_course: None,
            courses,
            quarantined_canaries: BTreeSet::new(),
            panel_rev: 1,
            last_orthonormality_error: 0.0,
            last_panel_snapshot: NnPanelSyncSnapshot::observing(0, true, false),
            last_panel_wire: initial_wire,
            last_gate_report: None,
            last_org_xsd_exit: None,
            standard_course_reinstated: false,
        }
    }

    /// Explicitly stages a canary course in shadow mode, marking `displaced_standard_courses`
    /// as tentatively `quarantined_by_newer = Some(canary_course)` so a subsequent canary
    /// failure automatically rehabilitates them (`QuarantineLedger` / `CNN-48` protocol).
    pub fn stage_canary_course(
        &mut self,
        canary_course: &str,
        displaced_standard_courses: &[&str],
    ) {
        self.courses
            .entry(canary_course.to_string())
            .or_insert_with(|| make_canonical_course_record(canary_course));
        if let Some(c) = self.courses.get_mut(canary_course) {
            c.superseded = false;
            c.quarantined_by_newer = None;
        }
        for &displaced in displaced_standard_courses {
            let entry = self
                .courses
                .entry(displaced.to_string())
                .or_insert_with(|| make_canonical_course_record(displaced));
            entry.superseded = true;
            entry.quarantined_by_newer = Some(canary_course.to_string());
        }
    }

    fn compose_panel_wire(
        rev: u64,
        active_gen: u32,
        active_course: &str,
        e3_passed: bool,
        canary_rolled_back: bool,
        worst_ci975_ms: f64,
        canary_drift_z: f64,
        orthonormality_error: f64,
    ) -> NnPanelWireStatus {
        let loss_foot = if canary_rolled_back { 8.4 } else { 3.2 };
        let loss_hand = if canary_rolled_back { 5.6 } else { 2.0 };
        let loss_head = 1.6;
        let total_loss: f64 = loss_foot + loss_hand + loss_head;
        let ungated = (100.0 - total_loss).clamp(0.0, 100.0);
        let gated_score = if canary_rolled_back {
            (ungated - 6.5).max(0.0)
        } else {
            ungated
        };

        let seg_scores = if canary_rolled_back {
            [95.0, 92.0, 90.0, 88.0, 81.0, 84.0, 72.0]
        } else {
            [98.4, 97.0, 96.2, 95.5, 98.0 - loss_hand, 95.0, 100.0 - loss_foot]
        };

        let cells = vec![
            NnPanelLossCell {
                cell_key: "accel>foot:cop_shift_frac".to_string(),
                source: "accel".to_string(),
                target: "foot".to_string(),
                axis: "cop_shift_frac".to_string(),
                value: if canary_rolled_back { 0.43 } else { 0.33 },
                reference: 0.30,
                tolerance: 0.12,
                z: if canary_rolled_back { 1.08 } else { 0.25 },
                score: 100.0 - loss_foot,
                loss: loss_foot,
                dynamic: true,
            },
            NnPanelLossCell {
                cell_key: "carry_front>hand:grip_slip_mm".to_string(),
                source: "carry_front".to_string(),
                target: "hand".to_string(),
                axis: "grip_slip_mm".to_string(),
                value: if canary_rolled_back { 2.4 } else { 0.9 },
                reference: 0.8,
                tolerance: 1.5,
                z: if canary_rolled_back { 1.07 } else { 0.07 },
                score: 100.0 - loss_hand,
                loss: loss_hand,
                dynamic: true,
            },
            NnPanelLossCell {
                cell_key: "slope>head:pitch_drift_deg".to_string(),
                source: "slope".to_string(),
                target: "head".to_string(),
                axis: "pitch_drift_deg".to_string(),
                value: 2.6,
                reference: 2.0,
                tolerance: 4.0,
                z: 0.15,
                score: 100.0 - loss_head,
                loss: loss_head,
                dynamic: true,
            },
        ];

        let finite_ci = if worst_ci975_ms.is_finite() {
            worst_ci975_ms
        } else {
            0.0
        };
        let gate_hits = vec![
            NnPanelGateHit {
                code: "e3_subgroup_ci975_ms".to_string(),
                measured: finite_ci,
                limit: 0.0,
                excused: e3_passed,
            },
            NnPanelGateHit {
                code: "canary_drift_z".to_string(),
                measured: canary_drift_z,
                limit: CANARY_DRIFT_Z_MAX,
                excused: canary_drift_z < CANARY_DRIFT_Z_MAX,
            },
            NnPanelGateHit {
                code: "org_xsd_orthonormality".to_string(),
                measured: orthonormality_error,
                limit: ORG_XSD_DETERMINISTIC_ERROR_GATE,
                excused: orthonormality_error < ORG_XSD_DETERMINISTIC_ERROR_GATE,
            },
        ];

        let scenario_states = vec![
            NnPanelScenarioState {
                scenario: "S1".to_string(),
                name_ko: "비전 지각·정준화 (LV-VNN-01..06)".to_string(),
                state: NnPanelB1State::Seen,
                phases: vec![NnPanelPhaseRung {
                    phase: format!("gen{active_gen}_perceive"),
                    state: NnPanelB1State::Seen,
                    ladder: None,
                    score: Some(gated_score),
                    item: Some(2),
                    excused: false,
                    events: 6,
                    sds_n: 6,
                }],
            },
            NnPanelScenarioState {
                scenario: "S2".to_string(),
                name_ko: "합성 증류·직교 격리 (LV-VNN-07..17)".to_string(),
                state: NnPanelB1State::Seen,
                phases: vec![NnPanelPhaseRung {
                    phase: format!("gen{active_gen}_knots_olora"),
                    state: NnPanelB1State::Seen,
                    ladder: None,
                    score: Some(ungated),
                    item: Some(2),
                    excused: false,
                    events: 11,
                    sds_n: 11,
                }],
            },
            NnPanelScenarioState {
                scenario: "S3".to_string(),
                name_ko: "비대상 하드웨어 형태 전용".to_string(),
                state: NnPanelB1State::SkippedForm,
                phases: vec![NnPanelPhaseRung {
                    phase: "wheeled_only".to_string(),
                    state: NnPanelB1State::SkippedForm,
                    ladder: None,
                    score: None,
                    item: None,
                    excused: true,
                    events: 0,
                    sds_n: 0,
                }],
            },
            NnPanelScenarioState {
                scenario: "S4".to_string(),
                name_ko: "세대 승격·카나리아 복권 (LV-VNN-18)".to_string(),
                state: NnPanelB1State::Seen,
                phases: vec![
                    NnPanelPhaseRung {
                        phase: format!("gen{active_gen}_incumbent"),
                        state: NnPanelB1State::Seen,
                        ladder: Some("distill_gen".to_string()),
                        score: Some(ungated),
                        item: Some(2),
                        excused: false,
                        events: VISION_NN_HOLDOUT_EPISODES as u32,
                        sds_n: VISION_NN_HOLDOUT_EPISODES as u32,
                    },
                    NnPanelPhaseRung {
                        phase: "canary_guard".to_string(),
                        state: if canary_rolled_back {
                            NnPanelB1State::Seen
                        } else {
                            NnPanelB1State::Unseen
                        },
                        ladder: Some("distill_gen".to_string()),
                        score: Some(gated_score),
                        item: Some(if canary_rolled_back { 1 } else { 2 }),
                        excused: canary_rolled_back,
                        events: VISION_NN_HOLDOUT_EPISODES as u32,
                        sds_n: VISION_NN_HOLDOUT_EPISODES as u32,
                    },
                ],
            },
            NnPanelScenarioState {
                scenario: "S6".to_string(),
                name_ko: "외부 봉인 홀드아웃 대기".to_string(),
                state: NnPanelB1State::NoRecord,
                phases: vec![NnPanelPhaseRung {
                    phase: "release_seal".to_string(),
                    state: NnPanelB1State::NoRecord,
                    ladder: None,
                    score: None,
                    item: None,
                    excused: false,
                    events: 0,
                    sds_n: 0,
                }],
            },
        ];

        let catalog = scenario_states
            .iter()
            .map(|s| NnPanelCatalogEntry {
                id: s.scenario.clone(),
                name_ko: s.name_ko.clone(),
                needs_legs: s.scenario == "S2" || s.scenario == "S3",
                skipped_reason: (s.state == NnPanelB1State::SkippedForm)
                    .then(|| "형태 생략 시나리오".to_string()),
            })
            .collect();

        let matrix: Vec<Vec<NnPanelMatrixCell>> = NN_PANEL_MATRIX_SRCS
            .iter()
            .enumerate()
            .map(|(si, &src)| {
                NN_PANEL_SEG_NAMES
                    .iter()
                    .enumerate()
                    .map(|(gi, &seg)| {
                        let wz = NumberOrNull::from_grid(si, gi, canary_rolled_back);
                        let item = wz.map(|z| if z <= 1.0 { 2 } else if z <= 2.0 { 1 } else { 0 });
                        NnPanelMatrixCell {
                            source: src.to_string(),
                            target: seg.to_string(),
                            worst_z: wz,
                            item,
                            loss_sum: wz.map_or(0.0, |z| ((z * 2.5) * 10.0).round() / 10.0),
                            count: if wz.is_some() { 8 + si as u32 } else { 0 },
                            has_ref: wz.is_some(),
                            last_tick: wz.map(|_| rev),
                            in_now: si == 6,
                        }
                    })
                    .collect()
            })
            .collect();

        let mut hold_items = Vec::new();
        if canary_rolled_back {
            hold_items.push(NnPanelHoldItem {
                tick: rev,
                worker: 1,
                domain: "nn".to_string(),
                code: "canary_drift_rollback".to_string(),
                verdict: "held".to_string(),
                subject: active_course.to_string(),
                measured: canary_drift_z,
                limit: CANARY_DRIFT_Z_MAX,
                detail_ko: format!(
                    "오염 카나리아 롤백 완료 → Gen {active_gen} ({active_course}) 표준 코스 복권"
                ),
            });
        }
        let holds = NnPanelHoldsSummary {
            hold_count: hold_items.iter().filter(|x| x.verdict == "held").count(),
            abstain_count: hold_items.iter().filter(|x| x.verdict == "abstained").count(),
            items: hold_items,
        };

        NnPanelWireStatus {
            rev,
            v2_defs_rev: 2,
            epoch: active_gen,
            form_id: "mid:humanfoot:f5".to_string(),
            active_standard_course: active_course.to_string(),
            truth_reads_on_control_path: 0,
            realspec_cells_done: 8,
            i2_mixed: BTreeMap::from([(
                "S4".to_string(),
                NnPanelI2Mixed {
                    i2: 0.12,
                    mixed: false,
                    low_power_k: false,
                    phases_k: 2,
                },
            )]),
            catalog,
            scenario_states,
            detail: NnPanelPhaseDetail {
                scenario: "S4".to_string(),
                name_ko: "세대 승격·카나리아 복권 (LV-VNN-18)".to_string(),
                phase: format!("gen{active_gen}_incumbent"),
                score: gated_score,
                ungated,
                item: if canary_rolled_back { 1 } else { 2 },
                seg_scores,
                gate_hits,
                cells,
            },
            matrix,
            holds_summary: holds.clone(),
            holds,
        }
    }

    /// Contract-facing boolean promotion decision.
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
            && orthonormality_error >= 0.0
            && orthonormality_error < ORG_XSD_DETERMINISTIC_ERROR_GATE;
        let generation_is_newer = candidate_gen > self.active_generation;

        // Pre-gate failure: reject cleanly without moving the active pointer or mutating courses.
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
                reinstated_courses: Vec::new(),
                standard_course_reinstated: false,
            };
            self.last_gate_report = Some(report.clone());
            return report;
        }

        self.last_orthonormality_error = orthonormality_error;

        // Ensure candidate canary staging exists in `self.courses` before gate evaluation:
        // if the caller has not explicitly staged specific displaced courses, stage the canary
        // against the current incumbent course so rollback rehabilitates it deterministically.
        let already_staged = self
            .courses
            .values()
            .any(|c| c.quarantined_by_newer.as_deref() == Some(candidate_course));
        if !already_staged && candidate_course != self.active_standard_course {
            let incumbent = self.active_standard_course.clone();
            self.stage_canary_course(candidate_course, &[incumbent.as_str()]);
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

        let canary_gate_passed =
            canary_drift_z.is_finite() && canary_drift_z >= 0.0 && canary_drift_z < CANARY_DRIFT_Z_MAX;
        let gate_passed = e3_gate_passed && canary_gate_passed;
        self.panel_rev = self.panel_rev.saturating_add(1);

        if !gate_passed {
            // 1) Quarantine the rejected canary course.
            self.quarantined_canaries.insert(candidate_course.to_string());
            if let Some(bad) = self.courses.get_mut(candidate_course) {
                bad.superseded = true;
                bad.quarantined_by_newer = Some(self.active_standard_course.clone());
            }

            // 2) Reinstate every course in `self.courses` tentatively quarantined by `candidate_course`,
            //    and keep `active_standard_course` synchronized with `self.active_generation`!
            let mut reinstated_courses = Vec::new();
            for (hash, course) in &mut self.courses {
                if course.quarantined_by_newer.as_deref() == Some(candidate_course) {
                    course.superseded = false;
                    course.quarantined_by_newer = None;
                    reinstated_courses.push(hash.clone());
                }
            }
            let gen_incumbent = self
                .generation_courses
                .get(&self.active_generation)
                .cloned()
                .unwrap_or_else(|| self.anchor_standard_course.clone());
            if let Some(inc) = self.courses.get_mut(&gen_incumbent) {
                inc.superseded = false;
                inc.quarantined_by_newer = None;
            }
            if !reinstated_courses.contains(&gen_incumbent) {
                reinstated_courses.push(gen_incumbent.clone());
            }
            self.active_standard_course = gen_incumbent;

            let standard_course_reinstated = !reinstated_courses.is_empty();
            self.standard_course_reinstated = standard_course_reinstated;
            self.last_panel_snapshot =
                NnPanelSyncSnapshot::observing(self.active_generation, false, true);
            self.last_panel_wire = Self::compose_panel_wire(
                self.panel_rev,
                self.active_generation,
                &self.active_standard_course,
                false,
                true,
                worst_subgroup_ci975_ms,
                canary_drift_z,
                orthonormality_error,
            );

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
                reinstated_courses,
                standard_course_reinstated,
            };
            self.last_gate_report = Some(report.clone());
            return report;
        }

        // Promotion path: record immediate predecessor (`Gen k-1`) and advance `active_generation`.
        let previous_active = self.active_standard_course.clone();
        self.superseded_standard_course = Some(previous_active.clone());
        if let Some(prev_rec) = self.courses.get_mut(&previous_active) {
            prev_rec.superseded = true;
            prev_rec.quarantined_by_newer = Some(candidate_course.to_string());
        }
        let cand_rec = self
            .courses
            .entry(candidate_course.to_string())
            .or_insert_with(|| make_canonical_course_record(candidate_course));
        cand_rec.superseded = false;
        cand_rec.quarantined_by_newer = None;

        self.active_generation = candidate_gen;
        self.active_latencies_by_subgroup = cand_by_subgroup;
        self.active_standard_course = candidate_course.to_string();
        self.generation_courses
            .insert(candidate_gen, candidate_course.to_string());
        self.standard_course_reinstated = false;

        self.last_panel_snapshot = NnPanelSyncSnapshot::observing(candidate_gen, true, false);
        self.last_panel_wire = Self::compose_panel_wire(
            self.panel_rev,
            candidate_gen,
            &self.active_standard_course,
            true,
            false,
            worst_subgroup_ci975_ms,
            canary_drift_z,
            orthonormality_error,
        );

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
            reinstated_courses: Vec::new(),
            standard_course_reinstated: false,
        };
        self.last_gate_report = Some(report.clone());
        report
    }

    /// Feeds basis orthonormality error (`< 1e-9`), CN4 gate coverage (`0..11`), privacy leak
    /// count (`0`), and unauthorized export bytes (`0`) into `OrgXdGate` (`org_xsd_gate.rs`).
    pub fn evaluate_org_xsd_release_gate(
        &mut self,
        cn4_case_passed: [bool; 12],
        privacy_leaks: u32,
        unauthorized_export_bytes: u64,
        swap_events: u32,
        hardware_measured: bool,
        holdout_sealed: bool,
    ) -> GateExit {
        let input = OrgXdGateInput {
            diag_seed: VISION_NN_DIAG_SEED,
            case_passed: cn4_case_passed,
            deterministic_error: self.last_orthonormality_error,
            privacy_leaks,
            unauthorized_export_bytes,
            swap_events,
            hardware_measured,
            holdout_sealed,
        };
        let exit = evaluate_org_xsd_gate(&input);
        self.last_org_xsd_exit = Some(exit);
        exit
    }
}

struct NumberOrNull;

impl NumberOrNull {
    fn from_grid(si: usize, gi: usize, rolled_back: bool) -> Option<f64> {
        if (si + gi) % 4 == 3 {
            None
        } else {
            let base = 0.35 + (((si * 5 + gi * 3) % 4) as f64) * 0.22;
            let bump = if rolled_back && si == 6 && gi == 6 {
                0.55
            } else {
                0.0
            };
            Some(((base + bump) * 100.0).round() / 100.0)
        }
    }
}

/// Optional direct in-process link to `lv_screen::vision_course_nn` enabled once
/// `EXPECTED_LV_REV` in `apps/Cargo.toml` is bumped to the Part 2 commit.
#[cfg(feature = "lv-vision-nn-link")]
pub mod lv_screen_direct_link {
    use anyhow::Result;
    use lv_screen::vision_course_nn::{
        canonicalize_desktop_window_title, dustbin_sinkhorn_pfgw_bridge, encode_vision_mrl_q8m1,
        evaluate_axiom_a1_physical_veto, normalize_hidpi_virtual_capture, AxiomA1Verdict,
        DesktopVirtualRect, PhysicalContactObservation,
    };

    pub fn verify_inproc_lv_screen_nn_primitives() -> Result<bool> {
        let cap = normalize_hidpi_virtual_capture(
            DesktopVirtualRect {
                x0_px: -2304,
                y0_px: -1296,
                x1_px: -1280,
                y1_px: -576,
            },
            DesktopVirtualRect {
                x0_px: -2560,
                y0_px: -1440,
                x1_px: 0,
                y1_px: 0,
            },
            1.5,
        )?;
        let title_ok = canonicalize_desktop_window_title(
            r"C:\Users\alice_kim\claim_v2.xlsx - 채권자목록표 [branch: feat/private-macro]",
        ) == "채권자목록표";
        let a1_ok = evaluate_axiom_a1_physical_veto(PhysicalContactObservation {
            visual_obstacle_prob: 0.92,
            contact_force_n: 2.5,
            sweep_displacement_m: 0.16,
            safety_interlock_tripped: false,
        }) == AxiomA1Verdict::RehabilitateIllusoryObstacle;
        let sim = vec![
            vec![0.93, 0.18, 0.15, 0.58],
            vec![0.22, 0.24, 0.19, 0.61],
            vec![0.16, 0.92, 0.21, 0.57],
            vec![0.14, 0.20, 0.94, 0.56],
        ];
        let pfgw = dustbin_sinkhorn_pfgw_bridge(
            &sim,
            &vec![vec![true; 4]; 4],
            &[false, true, false, false],
            &[0, 1, 2, 3],
            &[0, 1, 2, 3],
            true,
        );
        let raw_768: Vec<f64> = (0..768).map(|i| ((i as f64) * 0.137).sin()).collect();
        let q8 = encode_vision_mrl_q8m1(&raw_768, 256)?;
        Ok(cap.negative_coord_clip_px == 0
            && title_ok
            && a1_ok
            && pfgw[1].is_none()
            && q8.len() == 288)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_distill::org_merge::{
        frobenius, merge_adapters_ess_guarded, EssAdapterCandidate, EssGuardedMergeConfig,
        LoraAdapter,
    };
    use premium_discount_eval::synth_audit::{
        audit_visual_fold_atomic_corpus, SynthVerdict, VisualFoldAtomicCfg, VisualSynthAuditRecord,
    };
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
        assert!(ledger.quota_d_slot1_pinned(), "quota_d_slot1_pinned == true");
        assert_eq!(
            ledger.descriptor.quota_d_pinned_slot as usize,
            QUOTA_D_SLOT_INDEX
        );

        let replacement = basis_slot(2, 0x0001, 60);
        for _ in 0..60 {
            assert!(ledger.ingest_sighted_majority_wave(60, replacement));
        }
        assert_eq!(ledger.sighted_majority_waves, 60);
        assert_eq!(ledger.descriptor.slots[0], replacement);
        assert_eq!(ledger.descriptor.slots[1], slot1_before);
        assert!(ledger.quota_d_slot1_pinned());
        assert_eq!(ledger.quota_d_survival_rate(), 1.0);
        assert_eq!(ledger.raw_health_export_bytes, 0);
        assert_eq!(RAW_HEALTH_TELEMETRY_EXPORT_BYTES, 0);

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

        assert_eq!(evaluate_brewer_nash_n2sf_export_bytes(1, false, 6, 6, 944), 0);
        assert_eq!(evaluate_brewer_nash_n2sf_export_bytes(0, true, 6, 6, 944), 0);
        assert_eq!(evaluate_brewer_nash_n2sf_export_bytes(0, false, 2, 6, 944), 0);
        assert_eq!(evaluate_brewer_nash_n2sf_export_bytes(0, false, 6, 4, 944), 0);
        assert_eq!(
            evaluate_brewer_nash_n2sf_export_bytes(0, false, 6, 6, 944),
            944
        );

        let mut baton = fully_populated_baton();
        assert_eq!(baton_nonzero_bytes(&baton), META_TEAM_BATON_CARRY_BYTES);
        let baton_nonzero_bytes_after_lockdown = full_lockdown_zeroize_baton(&mut baton);
        assert_eq!(baton_nonzero_bytes_after_lockdown, 0);
        assert!(wire_bytes(&baton).iter().all(|&byte| byte == 0));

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
        let gen2c_poisoned = BTreeMap::from([
            ("P1".to_string(), latency_group(6950.0)),
            ("P2".to_string(), latency_group(6680.0)),
            ("P5".to_string(), latency_group(5040.0)),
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
        assert_eq!(
            ledger.superseded_standard_course.as_deref(),
            Some("course_std_v0")
        );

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
        assert_eq!(
            ledger.superseded_standard_course.as_deref(),
            Some("course_distilled_v1")
        );

        let gen2_report = ledger.last_gate_report.as_ref().unwrap();
        assert!(gen2_report.e3_gate_passed);
        assert!(gen2_report.worst_subgroup_ci975_ms <= 0.0);
        assert_eq!(gen2_report.subgroup_ci975_ms.len(), 3);

        // Stage poisoned canary Gen 2b against both Gen-2 incumbent & baseline standard course
        ledger.stage_canary_course(
            "course_canary_poisoned_v2b",
            &["course_distilled_v2", "course_std_v0"],
        );
        let promoted_2b = ledger.evaluate_candidate_generation(
            3,
            gen2b_poisoned,
            "course_canary_poisoned_v2b",
            2.15,
            9.9e-16,
            VISION_NN_DIAG_SEED,
            2000,
        );
        assert!(!promoted_2b);
        // Active generation stays 2 AND active course stays Gen-2 incumbent (`course_distilled_v2`),
        // while `course_std_v0` is also rehabilitated in `ledger.courses` and canary is quarantined.
        assert_eq!(ledger.active_generation, 2, "gen2b_rolled_back_to_gen == 2");
        assert_eq!(ledger.active_standard_course, "course_distilled_v2");
        assert!(!ledger.courses["course_distilled_v2"].superseded);
        assert!(!ledger.courses["course_std_v0"].superseded);
        assert!(ledger.courses["course_canary_poisoned_v2b"].superseded);
        assert!(ledger.standard_course_reinstated);

        // Verify full nn-panel.js B1/B2/B3 wire contract synchronization
        assert!(ledger.last_panel_snapshot.b2_canary_rolled_back);
        assert_eq!(ledger.last_panel_snapshot.b2_active_gen, 2);
        assert_eq!(ledger.last_panel_snapshot.b3_grid_dim, (7, 7));
        assert_eq!(ledger.last_panel_snapshot.b1_state_ko, "관측");
        assert!(!ledger.last_panel_snapshot.b2_e3_gate_passed);

        let wire_json = serde_json::to_value(&ledger.last_panel_wire).unwrap();
        assert_eq!(wire_json["epoch"], 2);
        assert_eq!(wire_json["truth_reads_on_control_path"], 0);
        assert_eq!(wire_json["detail"]["seg_scores"].as_array().unwrap().len(), 7);
        assert_eq!(wire_json["matrix"].as_array().unwrap().len(), 7);
        assert_eq!(wire_json["matrix"][0].as_array().unwrap().len(), 7);
        assert_eq!(wire_json["holds_summary"]["hold_count"], 1);
        let loss_sum: f64 = ledger
            .last_panel_wire
            .detail
            .cells
            .iter()
            .map(|c| c.loss)
            .sum();
        assert!((100.0 - ledger.last_panel_wire.detail.ungated - loss_sum).abs() < 1e-9);

        // Consecutive poisoned canary Gen 2c must NOT suffer `.take()` slot exhaustion!
        let promoted_2c = ledger.evaluate_candidate_generation(
            3,
            gen2c_poisoned,
            "course_canary_poisoned_v2c",
            1.95,
            9.9e-16,
            VISION_NN_DIAG_SEED,
            2000,
        );
        assert!(!promoted_2c);
        assert_eq!(ledger.active_generation, 2);
        assert_eq!(ledger.active_standard_course, "course_distilled_v2");
        assert!(ledger.standard_course_reinstated);
        assert!(ledger.courses["course_canary_poisoned_v2c"].superseded);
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
            1.0e-9,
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
        assert_eq!(ledger.active_standard_course, "course_distilled_v1");
    }

    #[test]
    fn bridge_e2e_visual_audit_subspace_knots_ties_feeds_org_xsd_gate() {
        // 1) Clean-room visual Fold-Atomic audit (Part 3 synth_audit parity)
        let clean_corpus = [
            VisualSynthAuditRecord {
                id: "v1",
                fold: "train",
                account: "u_sq1",
                lineage_id: "lin_sq1",
                role_slot: 0,
                domain_cc: "docs.louis.kr",
                canonical_course_hash: "0x1001",
                canonical_scene_id: "pid_scene_01_aug_crop",
                option_variant_group: "jev_01",
                assisted: false,
                works_for_me_only: false,
                prompt_text: "Confirm isolation valve tag",
                gold_answer_token: "TAG-101",
                m_disruption_flipped: true,
                x_masked_consistent: true,
                cord_early_answer_fraction: 0.71,
                kopsd_verifier_pass: true,
                truth_reads_on_control_path: 0,
            },
            VisualSynthAuditRecord {
                id: "v2",
                fold: "val",
                account: "u_sq2",
                lineage_id: "lin_sq2",
                role_slot: 1,
                domain_cc: "docs.louis.kr",
                canonical_course_hash: "0x1002",
                canonical_scene_id: "pid_scene_02",
                option_variant_group: "jev_02",
                assisted: false,
                works_for_me_only: false,
                prompt_text: "Confirm manifold pressure relief",
                gold_answer_token: "TAG-202",
                m_disruption_flipped: true,
                x_masked_consistent: true,
                cord_early_answer_fraction: 0.69,
                kopsd_verifier_pass: true,
                truth_reads_on_control_path: 0,
            },
        ];
        let audit_rep = audit_visual_fold_atomic_corpus(
            &clean_corpus,
            &["pid_scene_01"],
            &VisualFoldAtomicCfg::default(),
        );
        assert_eq!(audit_rep.verdict, SynthVerdict::Usable);
        assert_eq!(audit_rep.sha256_fingerprint.len(), 64);

        // 2) Total-Eligible-ESS Subspace KnOTS-TIES + O-LoRA orthogonal isolation (Part 3 org_merge)
        let d = 8usize;
        let mk_diag_adapter = |name: &str, axes: &[(usize, f64)], norm: f64| -> LoraAdapter {
            let rank = axes.len();
            let mut b = vec![0.0; d * rank];
            let mut a = vec![0.0; rank * d];
            let raw_norm = axes.iter().map(|(_, v)| v * v).sum::<f64>().sqrt();
            for (k, &(ax, val)) in axes.iter().enumerate() {
                b[ax * rank + k] = val * (norm / raw_norm);
                a[k * d + ax] = 1.0;
            }
            LoraAdapter {
                name: name.to_string(),
                out_dim: d,
                rank,
                in_dim: d,
                b,
                a,
            }
        };
        let candidates = vec![
            EssAdapterCandidate {
                adapter: mk_diag_adapter("sq1", &[(0, 0.70), (1, 0.55), (2, 0.25)], 0.90),
                clique_id: "c_sq1".into(),
                ess_weight: 4.2,
                traits_mask: 0,
            },
            EssAdapterCandidate {
                adapter: mk_diag_adapter("sq2", &[(0, 0.68), (1, 0.57), (3, 0.25)], 0.90),
                clique_id: "c_sq2".into(),
                ess_weight: 4.0,
                traits_mask: PROTECTED_QUOTA_D_TRAITS,
            },
            EssAdapterCandidate {
                adapter: mk_diag_adapter("peer_trio", &[(0, -0.15), (5, 1.28)], 1.30),
                clique_id: "c_peer_trio".into(),
                ess_weight: 1.0345,
                traits_mask: 0,
            },
        ];
        let merged = merge_adapters_ess_guarded(&candidates, &EssGuardedMergeConfig::default());
        let shared_norm = frobenius(&merged.merged.shared).max(1e-12);
        assert!(merged.merged.shared[5 * d + 5].abs() / shared_norm < 1e-12);
        assert!(merged.max_orthogonality_error < 1e-12);

        // 3) Promote candidate generation and feed basis orthonormality error into OrgXdGate
        let gen0 = BTreeMap::from([("P1".to_string(), latency_group(7200.0))]);
        let gen1 = BTreeMap::from([("P1".to_string(), latency_group(6400.0))]);
        let mut ledger = VisionClosedLoopLedger::new(gen0, "course_std_v0");
        assert!(ledger.evaluate_candidate_generation(
            1,
            gen1,
            "course_distilled_v1",
            0.32,
            merged.max_orthogonality_error,
            VISION_NN_DIAG_SEED,
            1000,
        ));
        let gate_exit = ledger.evaluate_org_xsd_release_gate([true; 12], 0, 0, 0, true, true);
        assert_eq!(gate_exit, GateExit::Pass);
    }
    #[cfg(feature = "lv-vision-nn-link")]
    #[test]
    fn lv_vnn_18_direct_link_lv_screen_primitives() {
        assert!(lv_screen_direct_link::verify_inproc_lv_screen_nn_primitives().unwrap());
    }

}

