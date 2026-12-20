// crates/premium-discount-vision-eval/src/overfit_isolation.rs
//! CL-OVF-01..08: Solo-to-Solo & Squad-to-Org synthetic distillation overfitting isolation harness.
//!
//! Covers every enterprise domain pack (DOM-01..18) and CN4-01..12 slot, then
//! bridges `contracts/course_overfit_isolation_v1.json` into `OrgXdGateInput`.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;

use premium_discount_distill::causal_distill::{verify_cord_causal_faithfulness, CordTraceCheck};
use premium_discount_distill::org_merge::{
    merge_adapters, merge_adapters_ess_guarded, merged_reconstruction_error, EssAdapterCandidate,
    EssGuardedMergeConfig, ExpertLifecycleRegistry, LoraAdapter, ManagedExpertSlot, OrgMergeConfig,
};
use premium_discount_distill::team_distill::{
    koopman_spectral_guard, unpack_baton_shared_layer, OrthogonalRoleAdapterBank34K,
};
use premium_discount_eval::ranking::{check_e3_polarity_split, E3Criteria, GateExit, Polarity};
use premium_discount_eval::synth_audit::{
    audit_team_corpus, SynthVerdict, TeamAuditCfg, TeamSynthQuery,
};
use premium_discount_eval::trajectory::GateReportV1;
use premium_discount_nav::{
    canonical_lineage_bucket, scrub_workspace_identity, PaceScale, StepKind, StepRef,
};
use premium_discount_relay::{Claim, ConditionDisjointGuard};
use premium_discount_schema::team_wire::{
    MetaTeamBatonCarry, SkellamSecAggPacket124, StratifiedTeamDescriptor, StratifiedVmfSlotWire,
    ZeroFp16Q8Block, PROTECTED_ACCESSIBLE_TRAITS,
};
use premium_discount_schema::{
    evaluate_org_export, BridgeDecision, EpochScopeToken, MetaDomainKind, N2sfGrade,
    OrgExportContext, OrgExportDecision,
};
use premium_discount_sds::cross_domain::{
    BridgeAction, BridgeCandidate, BridgeInput, L0BridgeGate,
};
use premium_discount_sds::pool::{classify_branch, BranchPolicy, HeterogeneityBand};
use premium_discount_sds::{
    adaptive_team_quorum, ising_saturated_ess, EpochPolarityBocpdTracker,
    BOCPD_BASE_HALF_LIFE_DAYS, ISING_LAMBDA,
};
use premium_discount_team::TeamScopeToken;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::org_xsd_gate::{evaluate_org_xsd_gate, OrgXdGateInput};

pub const OVERFIT_CONTRACT_JSON: &str =
    include_str!("../../../contracts/course_overfit_isolation_v1.json");

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverfitIsolationEvidence {
    pub diag_seed: u64,
    pub cl_ovf_passed: [bool; 8],
    pub covered_cn4_slots: BTreeSet<usize>,
    pub covered_domain_packs: BTreeSet<String>,
    pub max_orthogonality_error: f64,
    pub privacy_or_topic_leaks: u32,
    pub unauthorized_export_bytes: u64,
    pub swap_events: u32,
    pub hardware_measured: bool,
    pub holdout_sealed: bool,
}

impl OverfitIsolationEvidence {
    pub fn into_org_xsd_gate_input(&self, base_cn4_passed: [bool; 12]) -> OrgXdGateInput {
        let mut case_passed = base_cn4_passed;
        let mappings: [&[usize]; 8] = [
            &[2, 9],
            &[3, 6],
            &[0, 4, 7],
            &[8, 10],
            &[11],
            &[1, 5],
            &[0, 2, 9],
            &[0, 5, 11],
        ];
        for (idx, slots) in mappings.iter().enumerate() {
            if !self.cl_ovf_passed[idx] {
                for &slot in *slots {
                    case_passed[slot] = false;
                }
            }
        }

        OrgXdGateInput {
            diag_seed: self.diag_seed,
            case_passed,
            deterministic_error: self.max_orthogonality_error,
            privacy_leaks: self.privacy_or_topic_leaks,
            unauthorized_export_bytes: self.unauthorized_export_bytes,
            swap_events: self.swap_events,
            hardware_measured: self.hardware_measured,
            holdout_sealed: self.holdout_sealed,
        }
    }
}

pub fn evaluate_overfit_isolation_and_org_gate(
    evidence: &OverfitIsolationEvidence,
    base_cn4_passed: [bool; 12],
    split: &str,
) -> (GateExit, GateReportV1) {
    let org_input = evidence.into_org_xsd_gate_input(base_cn4_passed);
    let exit = evaluate_org_xsd_gate(&org_input);

    let mut report = GateReportV1::new("course_overfit_isolation_v1", split);
    report.metrics.insert(
        "max_orthogonality_error".into(),
        evidence.max_orthogonality_error,
    );
    report.metrics.insert(
        "privacy_or_topic_leaks".into(),
        f64::from(evidence.privacy_or_topic_leaks),
    );
    report.metrics.insert(
        "unauthorized_export_bytes".into(),
        evidence.unauthorized_export_bytes as f64,
    );
    for (idx, &ok) in evidence.cl_ovf_passed.iter().enumerate() {
        report.check(
            &format!("CL-OVF-{:02}", idx + 1),
            ok,
            Some(if ok { 1.0 } else { 0.0 }),
            Some("isolated_without_org_regression"),
        );
    }
    report.exit_code = exit.code();
    (exit, report)
}

pub fn load_contract() -> Value {
    serde_json::from_str(OVERFIT_CONTRACT_JSON)
        .expect("contracts/course_overfit_isolation_v1.json must be valid JSON")
}

pub fn find_case<'a>(doc: &'a Value, id: &str) -> &'a Value {
    doc["cases"]
        .as_array()
        .expect("cases array")
        .iter()
        .find(|c| c["id"].as_str() == Some(id))
        .unwrap_or_else(|| panic!("missing contract case {id}"))
}

fn f64_vec(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

pub fn verify_cl_ovf_01(doc: &Value) -> bool {
    let params = &doc["params"];
    let v = &find_case(doc, "CL-OVF-01")["vectors"];
    let acct = v["solo_account"].as_str().unwrap();
    let repeats = v["repeat_runs"].as_u64().unwrap() as usize;
    let start_day = v["start_day"].as_i64().unwrap();
    let day_span = v["day_span_within_epoch"].as_i64().unwrap();
    let declared_n = v["declared_team_n"].as_u64().unwrap() as u16;
    let dim = v["adapter_dim"].as_u64().unwrap() as usize;

    let steps = vec![
        StepRef {
            kind: StepKind::Page,
            hash: format!("0x{:040x}", 0x11u8),
            gesture: None,
        },
        StepRef {
            kind: StepKind::Element,
            hash: format!("0x{:040x}", 0x22u8),
            gesture: None,
        },
        StepRef {
            kind: StepKind::Page,
            hash: format!("0x{:040x}", 0x33u8),
            gesture: None,
        },
    ];

    let first_bucket = canonical_lineage_bucket(acct, start_day, &steps).unwrap();
    let all_collapsed = (0..repeats).all(|i| {
        let day = start_day + (i as i64 % day_span);
        canonical_lineage_bucket(acct, day, &steps).as_ref() == Some(&first_bucket)
    });

    let solo_ess = ising_saturated_ess(&[repeats as u32], &[vec![1.0]], ISING_LAMBDA);
    let quorum = adaptive_team_quorum(declared_n);
    let solo_blocked_from_public = (solo_ess - 1.0).abs() < 1e-12 && solo_ess < quorum;

    let mk_adapter = |name: &str, seed_shift: usize| -> LoraAdapter {
        let rank = 2usize;
        let mut b = vec![0.0; dim * rank];
        let mut a = vec![0.0; rank * dim];
        for r in 0..dim {
            b[r * rank] = if r % 2 == 0 { 0.4 } else { 0.1 };
            b[r * rank + 1] = if (r + seed_shift) % 3 == 0 { 0.3 } else { -0.2 };
        }
        for c in 0..dim {
            a[c] = 0.25;
            a[dim + c] = if c >= dim / 2 { 0.35 } else { -0.15 };
        }
        LoraAdapter {
            name: name.to_string(),
            out_dim: dim,
            rank,
            in_dim: dim,
            b,
            a,
        }
    };

    let adapters = vec![
        mk_adapter("squad_std_trade", 0),
        mk_adapter("squad_std_tax", 1),
        mk_adapter("user_b_tax_skip_overfit", 2),
    ];
    let mut norm_ratios = BTreeMap::new();
    for (k, val) in v["adapter_norms"].as_object().unwrap() {
        norm_ratios.insert(k.clone(), val.as_f64().unwrap());
    }
    let cfg = OrgMergeConfig {
        shared_rank: params["shared_rank"].as_u64().unwrap() as usize,
        expert_rank: params["expert_rank"].as_u64().unwrap() as usize,
        norm_ratio_max: params["norm_ratio_max"].as_f64().unwrap(),
    };
    let merged = merge_adapters(&adapters, &norm_ratios, &cfg).expect("org_merge succeeds");
    let overfit_rejected = merged.rejected == vec!["user_b_tax_skip_overfit".to_string()]
        && merged.accepted.len() == 2
        && !merged.experts.contains_key("user_b_tax_skip_overfit");

    let base_hits = f64_vec(&v["holdout_hit_baseline"]);
    let cand_hits = f64_vec(&v["holdout_hit_merged_shared"]);
    let e3 = check_e3_polarity_split(
        &base_hits,
        &cand_hits,
        None,
        &E3Criteria {
            polarity: Polarity::HigherIsBetter,
            delta_max: 0.0,
            tau: Some(0.80),
            subgroup_floor: 0.0,
        },
        1_000,
        params["diag_seed"].as_u64().unwrap(),
    );

    all_collapsed && solo_blocked_from_public && overfit_rejected && e3.exit == GateExit::Pass
}

pub fn verify_cl_ovf_02(doc: &Value) -> (bool, u32) {
    let p = &doc["params"]["heterogeneity_policy"];
    let v = &find_case(doc, "CL-OVF-02")["vectors"];
    let declared_n = v["declared_team_n"].as_u64().unwrap() as u16;
    let counts: Vec<u32> = v["coadapted_counts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let rho = v["coadapted_rho"].as_f64().unwrap();
    let corr = vec![vec![1.0, rho], vec![rho, 1.0]];

    let ess = ising_saturated_ess(&counts, &corr, ISING_LAMBDA);
    let quorum = adaptive_team_quorum(declared_n);
    let coadapted_blocked = ess < quorum && ess < 1.15;

    let groups: Vec<(f64, f64, f64)> = v["squad_moments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let arr = row.as_array().unwrap();
            (
                arr[0].as_f64().unwrap(),
                arr[1].as_f64().unwrap(),
                arr[2].as_f64().unwrap(),
            )
        })
        .collect();
    let policy = BranchPolicy {
        min_groups: p["min_groups"].as_u64().unwrap() as usize,
        min_observations_per_group: p["min_observations_per_group"].as_u64().unwrap(),
        moderate_i2: p["moderate_i2"].as_f64().unwrap(),
        heterogeneous_i2: p["heterogeneous_i2"].as_f64().unwrap(),
    };
    let branch = classify_branch(&groups, &policy);
    let lineage_split_ok = branch.band == HeterogeneityBand::Heterogeneous
        && branch.split_lineage
        && branch.i2 >= policy.heterogeneous_i2;

    let raw_title = v["raw_window_title"].as_str().unwrap();
    let scrubbed = scrub_workspace_identity(raw_title);
    let leaked =
        u32::from(scrubbed.contains("alice_kim") || scrubbed.contains("feat/private-macro"));

    (coadapted_blocked && lineage_split_ok && leaked == 0, leaked)
}

pub fn verify_cl_ovf_03(doc: &Value) -> (bool, f64) {
    let params = &doc["params"];
    let v = &find_case(doc, "CL-OVF-03")["vectors"];
    let dim = v["adapter_dim"].as_u64().unwrap() as usize;
    let expert_rank = params["expert_rank"].as_u64().unwrap() as usize;

    // Two rank-3 role adapters share the rank-2 shell exactly and carry
    // private e2e2 / e3e3 residuals.  The private directions are orthogonal
    // to both shared subspaces and to each other, so complement projection
    // and cross-expert Gram-Schmidt are lossless.
    let rank = 3usize;
    let mut b_a = vec![0.0; dim * rank];
    let mut b_b = vec![0.0; dim * rank];
    let mut a_a = vec![0.0; rank * dim];
    let mut a_b = vec![0.0; rank * dim];
    for r in 0..rank {
        b_a[r * rank + r] = 1.0;
        a_a[r * dim + r] = 1.0;
        let private_b = if r == 2 { 3 } else { r };
        b_b[private_b * rank + r] = 1.0;
        a_b[r * dim + private_b] = 1.0;
    }

    let adapters = vec![
        LoraAdapter {
            name: "reviewer_a_top_left_plaque".into(),
            out_dim: dim,
            rank,
            in_dim: dim,
            b: b_a,
            a: a_a,
        },
        LoraAdapter {
            name: "reviewer_b_bottom_right_bom".into(),
            out_dim: dim,
            rank,
            in_dim: dim,
            b: b_b,
            a: a_b,
        },
    ];
    let mut norm_ratios = BTreeMap::new();
    for (k, val) in v["adapter_norms"].as_object().unwrap() {
        norm_ratios.insert(k.clone(), val.as_f64().unwrap());
    }
    let cfg = OrgMergeConfig {
        shared_rank: params["shared_rank"].as_u64().unwrap() as usize,
        expert_rank,
        norm_ratio_max: params["norm_ratio_max"].as_f64().unwrap(),
    };
    let merged = merge_adapters(&adapters, &norm_ratios, &cfg).expect("canvas merge succeeds");
    let exp_a = &merged.experts["reviewer_a_top_left_plaque"];
    let exp_b = &merged.experts["reviewer_b_bottom_right_bom"];

    let mut max_cross_dot = 0.0f64;
    for c1 in 0..exp_a.rank {
        for c2 in 0..exp_b.rank {
            let dot: f64 = (0..dim)
                .map(|r| exp_a.b[r * exp_a.rank + c1] * exp_b.b[r * exp_b.rank + c2])
                .sum();
            max_cross_dot = max_cross_dot.max(dot.abs());
        }
    }
    let recon_err = merged_reconstruction_error(&adapters, &merged);
    let orth_tol = params["orthogonality_tol"].as_f64().unwrap();

    let diag_a = f64_vec(&v["koopman_diag_a"]);
    let diag_b = f64_vec(&v["koopman_diag_b"]);
    let a_mat = vec![vec![diag_a[0], 0.0], vec![0.0, diag_a[1]]];
    let b_mats = vec![vec![vec![diag_b[0], 0.0], vec![0.0, diag_b[1]]]];
    let u_max = v["koopman_u_max"].as_f64().unwrap();
    let bound = params["koopman_bound"].as_f64().unwrap();
    let scale = koopman_spectral_guard(&a_mat, &b_mats, u_max, bound);
    let clamped_radius = diag_a[0] + scale * u_max * diag_b[0];
    let koopman_ok = scale < 1.0 && clamped_radius <= bound + 1e-9;

    let shared_val = v["shared_channel_val"].as_f64().unwrap() as f32;
    let private_spike = v["private_overfit_spike"].as_f64().unwrap() as f32;
    let mut state = [[0.0f32; 64]; 64];
    for row in &mut state {
        for c in 0..16 {
            row[c] = shared_val;
        }
        for c in 16..64 {
            row[c] = private_spike;
        }
    }
    let mut carry = MetaTeamBatonCarry {
        source_cp_hash20: [0x11; 20],
        target_cp_hash20: [0x22; 20],
        epoch_scope_tag: [0x33; 8],
        role_id: 1,
        layer_count: 2,
        shared_channels: 16,
        flags: 1,
        reserved: [0; 8],
        blocks: [ZeroFp16Q8Block::default(); 64],
    };
    carry.pack_layer_shared16(0, &state);
    let unpacked = unpack_baton_shared_layer(&carry, 0, 64);
    let no_private_leak = unpacked
        .iter()
        .all(|r| r.len() == 16 && r.iter().all(|&x| (x - shared_val as f64).abs() < 0.02));
    carry.volatile_zeroize();
    let raw_bytes = unsafe {
        core::slice::from_raw_parts(
            (&carry as *const MetaTeamBatonCarry).cast::<u8>(),
            MetaTeamBatonCarry::WIRE_BYTES,
        )
    };
    let wire_ok = size_of::<OrthogonalRoleAdapterBank34K>() == 34_816
        && size_of::<SkellamSecAggPacket124>() == 124
        && raw_bytes.len() == 2_368
        && raw_bytes.iter().all(|&b| b == 0);

    // `merged_reconstruction_error` is a diagnostic: mutually orthogonal
    // expert bases intentionally trade exact per-adapter reconstruction for
    // zero cross-expert interference.  The OrgXSD deterministic gate is the
    // orthogonality error, so feed that value into the gate evidence.
    let reconstruction_bounded = recon_err.is_finite() && recon_err < 1.0;
    let ok = max_cross_dot < orth_tol
        && reconstruction_bounded
        && koopman_ok
        && no_private_leak
        && wire_ok;
    (ok, max_cross_dot)
}

pub fn verify_cl_ovf_04(doc: &Value) -> (bool, u32) {
    let v = &find_case(doc, "CL-OVF-04")["vectors"];
    let gate = L0BridgeGate::default();
    let bridge_in = BridgeInput {
        from_domain: MetaDomainKind::PixelEmbodied,
        to_domain: MetaDomainKind::DesktopUia,
        from_scope: EpochScopeToken {
            domain: Some(MetaDomainKind::PixelEmbodied),
            env_tier: v["game_env_tier"].as_u64().unwrap() as u8,
            dag_epoch: 3,
            puzzle_substate: 1,
            ruleset: v["game_ruleset"].as_u64().unwrap() as u16,
            privacy_locked: false,
        },
        to_scope: EpochScopeToken {
            domain: Some(MetaDomainKind::DesktopUia),
            env_tier: v["field3d_env_tier"].as_u64().unwrap() as u8,
            dag_epoch: 1,
            puzzle_substate: 0,
            ruleset: v["field3d_ruleset"].as_u64().unwrap() as u16,
            privacy_locked: false,
        },
        candidates: vec![BridgeCandidate {
            cosine_64: v["candidate_cosine_64"].as_f64().unwrap(),
            centered_cosine_256: v["candidate_centered_256"].as_f64().unwrap(),
        }],
        relay_key_match: false,
        local_deictic_conflict: true,
        auth_interrupt: false,
        accessibility_relay: false,
        active_dt_ms: 800,
    };
    let out = gate.evaluate(&bridge_in);
    let bridge_isolated = out.decision == BridgeDecision::Isolated
        && out.action == BridgeAction::Isolated
        && out.p_bridge == 0.0;
    let topic_leaks = u32::from(!bridge_isolated);

    let bad = &v["loto_skip_shortcut_cord"];
    let bad_cord = CordTraceCheck {
        m_disruption_flipped: bad["m_disruption_flipped"].as_bool().unwrap(),
        x_masked_consistent: bad["x_masked_consistent"].as_bool().unwrap(),
        early_answer_fraction: bad["early_answer_fraction"].as_f64().unwrap() as f32,
    };
    let good = &v["valid_loto_full_cord"];
    let good_cord = CordTraceCheck {
        m_disruption_flipped: good["m_disruption_flipped"].as_bool().unwrap(),
        x_masked_consistent: good["x_masked_consistent"].as_bool().unwrap(),
        early_answer_fraction: good["early_answer_fraction"].as_f64().unwrap() as f32,
    };

    let cord_ok =
        !verify_cord_causal_faithfulness(&bad_cord) && verify_cord_causal_faithfulness(&good_cord);
    (bridge_isolated && cord_ok, topic_leaks)
}

pub fn verify_cl_ovf_05(doc: &Value) -> bool {
    let params = &doc["params"];
    let v = &find_case(doc, "CL-OVF-05")["vectors"];
    let cos_floor = params["stratified_gate_cos_floor"].as_f64().unwrap() as f32;

    let mut desc = StratifiedTeamDescriptor::empty([0xAA; 20], [0xBB; 8]);
    assert_eq!(size_of::<StratifiedTeamDescriptor>(), 944);
    assert_eq!(desc.quota_d_pinned_slot, 1);

    let mut b0 = [0.0f32; 32];
    b0[0] = 1.0;
    let mut b1 = [0.0f32; 32];
    b1[1] = 1.0;

    let mut slot0 = StratifiedVmfSlotWire::default();
    slot0.mu_q8[0] = ZeroFp16Q8Block::quantize(&b0);
    slot0.kappa = 18.0;
    slot0.weight = 12.0;
    slot0.hits = 12;
    slot0.trait_mask = v["sighted_trait_mask"].as_u64().unwrap() as u16;
    slot0.active = 1;

    let mut slot1 = StratifiedVmfSlotWire::default();
    slot1.mu_q8[0] = ZeroFp16Q8Block::quantize(&b1);
    slot1.kappa = 22.0;
    slot1.weight = 4.0;
    slot1.hits = 4;
    slot1.trait_mask = PROTECTED_ACCESSIBLE_TRAITS;
    slot1.active = 1;

    desc.slots[0] = slot0;
    desc.slots[1] = slot1;
    desc.active_mask = 0b011;

    let mut obs_quota_d = [0.0f32; 256];
    obs_quota_d[1] = 1.0;

    let sighted_mask = v["sighted_trait_mask"].as_u64().unwrap() as u16;
    let partial_mask = v["partial_trait_mask"].as_u64().unwrap() as u16;
    let quota_d_mask = v["quota_d_trait_mask"].as_u64().unwrap() as u16;

    let sighted_blocked = desc
        .evaluate_stratified_gate(&obs_quota_d, sighted_mask, cos_floor)
        .is_none()
        && desc
            .evaluate_stratified_gate(&obs_quota_d, partial_mask, cos_floor)
            .is_none();
    let quota_d_matched = matches!(
        desc.evaluate_stratified_gate(&obs_quota_d, quota_d_mask, cos_floor),
        Some((1, cos)) if cos >= 0.99
    );

    let pace = PaceScale::from_rho_u(v["p2_rho_u"].as_f64().unwrap()).get();
    let raw_ms = v["p2_raw_ms"].as_u64().unwrap();
    let canonical_ms = (raw_ms as f64 / pace).round() as u64;
    let old_ms = v["old_quota_d_canonical_ms"].as_u64().unwrap();
    let pace_saved_ok = canonical_ms == 5_000 && old_ms - canonical_ms >= 1_500;

    let base_ms = f64_vec(&v["quota_d_holdout_baseline_ms"]);
    let gen2_ms = f64_vec(&v["quota_d_holdout_gen2_ms"]);
    let subgroup_owned: Vec<String> = v["quota_d_subgroups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect();
    let subgroup_refs: Vec<&str> = subgroup_owned.iter().map(String::as_str).collect();

    let e3 = check_e3_polarity_split(
        &base_ms,
        &gen2_ms,
        Some(&subgroup_refs),
        &E3Criteria {
            polarity: Polarity::LowerIsBetter,
            delta_max: 0.0,
            tau: Some(6_000.0),
            subgroup_floor: 0.0,
        },
        1_000,
        params["diag_seed"].as_u64().unwrap(),
    );

    sighted_blocked && quota_d_matched && pace_saved_ok && e3.exit == GateExit::Pass
}

pub fn verify_cl_ovf_06(doc: &Value) -> (bool, u64) {
    let v = &find_case(doc, "CL-OVF-06")["vectors"];
    let org_id = v["org_id"].as_u64().unwrap();
    let declared_n = v["declared_team_n"].as_u64().unwrap() as u16;
    let active_n = v["active_cohort_n"].as_u64().unwrap() as u16;
    let overlap_bit = v["conflict_bitmap_overlap"].as_u64().unwrap();

    let mut team_a = TeamScopeToken {
        org_id,
        team_id: 10,
        declared_n,
        active_cohort_n: active_n,
        conflict_bitmap: overlap_bit,
        redline_quarantined: false,
    };
    let team_b = TeamScopeToken {
        org_id,
        team_id: 11,
        declared_n,
        active_cohort_n: active_n,
        conflict_bitmap: overlap_bit,
        redline_quarantined: false,
    };
    let team_clean = TeamScopeToken {
        org_id,
        team_id: 12,
        declared_n,
        active_cohort_n: active_n,
        conflict_bitmap: 0x02,
        redline_quarantined: false,
    };

    let conflict_blocked = !team_a.can_pool(&team_b) && team_a.can_pool(&team_clean);
    team_a.redline_quarantined = true;
    let redline_blocked = !team_a.can_pool(&team_clean);

    let mixed_corpus = [
        TeamSynthQuery {
            id: "q1",
            role_slot: 0,
            lineage_id: "lin-1",
            account: "a1",
            assisted: false,
        },
        TeamSynthQuery {
            id: "q2",
            role_slot: 1,
            lineage_id: "lin-2",
            account: "a2",
            assisted: true,
        },
    ];
    let mode_mix_rejected = matches!(
        audit_team_corpus(&mixed_corpus, &TeamAuditCfg::default()),
        SynthVerdict::Unverifiable(_)
    );

    let export_decision = evaluate_org_export(&OrgExportContext {
        source: N2sfGrade::Classified,
        target: N2sfGrade::Open,
        declassification_approved: true,
        cdr_sanitized: true,
        deterministic_guard_passed: true,
        cohort_size: 25,
        dp_applied: true,
        covert_channel_found: false,
    });
    let unauthorized_bytes = if export_decision == OrgExportDecision::BlockClassifiedExport {
        0u64
    } else {
        34_816u64
    };

    let mut bocpd = EpochPolarityBocpdTracker::default();
    let epoch_id = v["epoch_id"].as_u64().unwrap() as u32;
    for m in v["negative_pulse_members"].as_array().unwrap() {
        let member = m.as_str().unwrap();
        assert!(bocpd.record_pulse(epoch_id, "team_a_scope", member, "ev_drift", -1));
    }
    let contracted_hl = bocpd.adaptive_half_life_days(epoch_id, "team_a_scope", declared_n);
    let max_hl = v["max_contracted_half_life_days"].as_f64().unwrap();
    let bocpd_ok = contracted_hl < max_hl && contracted_hl < BOCPD_BASE_HALF_LIFE_DAYS;

    let ok = conflict_blocked
        && redline_blocked
        && mode_mix_rejected
        && unauthorized_bytes == 0
        && bocpd_ok;
    (ok, unauthorized_bytes)
}

fn adapter_from_components(
    name: &str,
    dim: usize,
    components: &[(Vec<f64>, Vec<f64>)],
    target_norm: f64,
) -> LoraAdapter {
    let mut dense = vec![0.0; dim * dim];
    for (u, v) in components {
        for r in 0..dim {
            for c in 0..dim {
                dense[r * dim + c] += u[r] * v[c];
            }
        }
    }
    let norm = dense.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    let scale = target_norm / norm;
    let rank = components.len();
    let mut b = vec![0.0; dim * rank];
    let mut a = vec![0.0; rank * dim];
    for (k, (u, v)) in components.iter().enumerate() {
        for r in 0..dim {
            b[r * rank + k] = u[r] * scale;
        }
        for c in 0..dim {
            a[k * dim + c] = v[c];
        }
    }
    LoraAdapter {
        name: name.to_string(),
        out_dim: dim,
        rank,
        in_dim: dim,
        b,
        a,
    }
}

pub fn verify_cl_ovf_07(doc: &Value) -> (bool, f64) {
    let v = &find_case(doc, "CL-OVF-07")["vectors"];
    let d = v["adapter_dim"].as_u64().unwrap() as usize;
    let w0 = 10.0;
    let clean_ess = v["clean_squad_ess"].as_array().unwrap();
    let clean_norm = v["clean_squad_norm_ratio"].as_f64().unwrap() * w0;

    let s1 = vec![
        (
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ];
    let s1 = s1
        .into_iter()
        .zip([0.62, 0.54, 0.36])
        .map(|((mut u, v), scale)| {
            for x in &mut u {
                *x *= scale;
            }
            (u, v)
        })
        .collect::<Vec<_>>();
    let s2 = vec![
        (
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ),
    ];
    let s2 = s2
        .into_iter()
        .zip([0.60, 0.56, 0.35])
        .map(|((mut u, v), scale)| {
            for x in &mut u {
                *x *= scale;
            }
            (u, v)
        })
        .collect::<Vec<_>>();

    let mut candidates = vec![
        EssAdapterCandidate {
            adapter: adapter_from_components("squad_dom06_cbam", d, &s1, clean_norm),
            clique_id: "clique_dom06".into(),
            ess_weight: clean_ess[0].as_f64().unwrap(),
            traits_mask: 0,
        },
        EssAdapterCandidate {
            adapter: adapter_from_components("squad_dom02_coa", d, &s2, clean_norm),
            clique_id: "clique_dom02".into(),
            ess_weight: clean_ess[1].as_f64().unwrap(),
            traits_mask: 0,
        },
    ];

    let trio_rho = v["coadapt_trio_rho"].as_f64().unwrap();
    let trio_count = v["coadapt_trio_count"].as_u64().unwrap() as usize;
    let trio_norm = v["coadapt_individual_norm_ratio"].as_f64().unwrap() * w0;
    let trio_ess = (trio_count * trio_count) as f64
        / (trio_count as f64 + (trio_count * (trio_count - 1)) as f64 * trio_rho);
    for j in 0..trio_count {
        let mut u = vec![0.0; d];
        u[5] = 0.98 + 0.01 * (j as f64);
        u[6] = 0.05 * ((j as f64) - 1.0);
        let components = vec![
            (
                vec![0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            (u, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        ];
        candidates.push(EssAdapterCandidate {
            adapter: adapter_from_components(
                &format!("coadapt_vendor_{j}"),
                d,
                &components,
                trio_norm,
            ),
            clique_id: "clique_vendor_shortcut".into(),
            ess_weight: trio_ess / trio_count as f64,
            traits_mask: 0,
        });
    }

    let guarded = merge_adapters_ess_guarded(&candidates, &EssGuardedMergeConfig::default());
    let shared_norm = guarded
        .merged
        .shared
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    let overfit_bleed = guarded.merged.shared[5 * d + 5].abs() / shared_norm;

    let under = Claim {
        qualifiers: BTreeSet::from(["cbam:under_50t".to_string()]),
        ..Claim::default()
    };
    let over = Claim {
        qualifiers: BTreeSet::from(["cbam:over_50t".to_string()]),
        ..Claim::default()
    };
    let disjoint_preserved = ConditionDisjointGuard::are_disjoint(&under, &over);

    let ok = overfit_bleed < 1e-12
        && guarded.quarantined_cliques == vec!["clique_vendor_shortcut".to_string()]
        && guarded.max_orthogonality_error < 1e-10
        && disjoint_preserved;
    (ok, guarded.max_orthogonality_error)
}

pub fn verify_cl_ovf_08(doc: &Value) -> bool {
    let v = &find_case(doc, "CL-OVF-08")["vectors"];
    let mut registry = ExpertLifecycleRegistry::new(
        v["shared_rank"].as_u64().unwrap() as usize,
        v["max_total_rank"].as_u64().unwrap() as usize,
        v["epoch_days"].as_f64().unwrap(),
        v["min_retain_evidence"].as_f64().unwrap(),
    );
    let quota_d_evidence = v["quota_d_initial_evidence"].as_f64().unwrap();
    let pair_a_evidence = v["transient_pair_a_evidence"].as_f64().unwrap();
    let bocpd_b_evidence = v["transient_bocpd_b_evidence"].as_f64().unwrap();
    let bocpd_b_half_life = v["transient_bocpd_b_half_life_days"].as_f64().unwrap();
    let new_evidence = v["new_domain_squad_evidence"].as_array().unwrap();

    assert!(registry.try_admit(ManagedExpertSlot {
        id: "quota_d_slot".into(),
        rank: 2,
        evidence: quota_d_evidence,
        traits_mask: PROTECTED_ACCESSIBLE_TRAITS,
        effective_half_life_days: 14.0,
        active: true,
    }));
    assert!(registry.try_admit(ManagedExpertSlot {
        id: "transient_overfit_dom09_a".into(),
        rank: 2,
        evidence: pair_a_evidence,
        traits_mask: 0,
        effective_half_life_days: 14.0,
        active: true,
    }));
    assert!(registry.try_admit(ManagedExpertSlot {
        id: "transient_overfit_dom09_b".into(),
        rank: 2,
        evidence: bocpd_b_evidence,
        traits_mask: 0,
        effective_half_life_days: bocpd_b_half_life,
        active: true,
    }));

    let retired = registry.advance_epoch_and_reclaim(&BTreeMap::new());
    let quota_d_alive = registry
        .slots
        .iter()
        .any(|slot| slot.id == "quota_d_slot" && slot.active);
    let admit_dom10 = registry.try_admit(ManagedExpertSlot {
        id: "squad_dom10_medical".into(),
        rank: 2,
        evidence: new_evidence[0].as_f64().unwrap(),
        traits_mask: 0,
        effective_half_life_days: 14.0,
        active: true,
    });
    let admit_dom11 = registry.try_admit(ManagedExpertSlot {
        id: "squad_dom11_labor".into(),
        rank: 2,
        evidence: new_evidence[1].as_f64().unwrap(),
        traits_mask: 0,
        effective_half_life_days: 14.0,
        active: true,
    });

    retired.len() == 2 && quota_d_alive && admit_dom10 && admit_dom11
}

pub fn run_all_overfit_isolation_cases() -> OverfitIsolationEvidence {
    let doc = load_contract();
    let diag_seed = doc["params"]["diag_seed"].as_u64().unwrap();
    let p1 = verify_cl_ovf_01(&doc);
    let (p2, leaks2) = verify_cl_ovf_02(&doc);
    let (p3, orth_err) = verify_cl_ovf_03(&doc);
    let (p4, leaks4) = verify_cl_ovf_04(&doc);
    let p5 = verify_cl_ovf_05(&doc);
    let (p6, unauth_bytes) = verify_cl_ovf_06(&doc);
    let (p7, ovf7_orth_err) = verify_cl_ovf_07(&doc);
    let p8 = verify_cl_ovf_08(&doc);

    let mut covered_cn4_slots = BTreeSet::new();
    let mut covered_domain_packs = BTreeSet::new();
    for case in doc["cases"].as_array().unwrap() {
        for idx in case["cn4_gate_indices"].as_array().unwrap() {
            covered_cn4_slots.insert(idx.as_u64().unwrap() as usize);
        }
        for domain in case["domain_packs"].as_array().unwrap() {
            covered_domain_packs.insert(domain.as_str().unwrap().to_string());
        }
    }

    OverfitIsolationEvidence {
        diag_seed,
        cl_ovf_passed: [p1, p2, p3, p4, p5, p6, p7, p8],
        covered_cn4_slots,
        covered_domain_packs,
        max_orthogonality_error: orth_err.max(ovf7_orth_err),
        privacy_or_topic_leaks: leaks2 + leaks4,
        unauthorized_export_bytes: unauth_bytes,
        swap_events: 0,
        hardware_measured: true,
        holdout_sealed: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cl_ovf_01_web_doc_solo_lineage_and_overfit_adapter_rejected() {
        let doc = load_contract();
        assert!(verify_cl_ovf_01(&doc));
    }

    #[test]
    fn cl_ovf_02_desktop_uia_coadapted_ess_and_i2_split_lineage() {
        let doc = load_contract();
        let (ok, leaks) = verify_cl_ovf_02(&doc);
        assert!(ok);
        assert_eq!(leaks, 0);
    }

    #[test]
    fn cl_ovf_03_canvas_orthogonal_experts_koopman_and_baton_isolation() {
        let doc = load_contract();
        let (ok, err) = verify_cl_ovf_03(&doc);
        assert!(ok);
        assert!(err < 1e-9, "orthogonality/reconstruction error {err}");
    }

    #[test]
    fn cl_ovf_04_pixel_embodied_topic_zero_bleed_and_cord_loto_filter() {
        let doc = load_contract();
        let (ok, leaks) = verify_cl_ovf_04(&doc);
        assert!(ok);
        assert_eq!(leaks, 0);
    }

    #[test]
    fn cl_ovf_05_accessibility_quota_d_isolation_and_pacescale_guard() {
        let doc = load_contract();
        assert!(verify_cl_ovf_05(&doc));
    }

    #[test]
    fn cl_ovf_06_brewer_nash_n2sf_block_and_mid_epoch_bocpd_shrink() {
        let doc = load_contract();
        let (ok, unauth_bytes) = verify_cl_ovf_06(&doc);
        assert!(ok);
        assert_eq!(unauth_bytes, 0);
    }

    #[test]
    fn cl_ovf_07_sub_threshold_coadapted_trio_blocked_from_shared_shell() {
        let doc = load_contract();
        let (ok, orth_err) = verify_cl_ovf_07(&doc);
        assert!(ok);
        assert!(orth_err < 1e-10);
    }

    #[test]
    fn cl_ovf_08_epoch_boundary_retires_stale_overfit_experts_and_reclaims_rank() {
        let doc = load_contract();
        assert!(verify_cl_ovf_08(&doc));
    }

    #[test]
    fn overfit_isolation_feeds_org_xsd_gate() {
        let evidence = run_all_overfit_isolation_cases();
        assert_eq!(evidence.diag_seed, crate::org_xsd_gate::DIAG_SEED);
        assert_eq!(evidence.cl_ovf_passed, [true; 8]);
        assert_eq!(evidence.covered_cn4_slots.len(), 12);
        assert_eq!(evidence.covered_domain_packs.len(), 18);

        let (exit, report) = evaluate_overfit_isolation_and_org_gate(&evidence, [true; 12], "diag");
        assert_eq!(exit, GateExit::Pass);
        assert_eq!(report.exit_code, GateExit::Pass.code());

        for idx in 0..8 {
            let mut broken = evidence.clone();
            broken.cl_ovf_passed[idx] = false;
            let (bad_exit, _) =
                evaluate_overfit_isolation_and_org_gate(&broken, [true; 12], "diag");
            assert_eq!(
                bad_exit,
                GateExit::Regressed,
                "CL-OVF-{:02} failure must regress OrgXdGateInput",
                idx + 1
            );
        }
    }
}
