//! Tier 2-A meta-course runtime: MCDH/MCTH inference + L0 bridge + local-only chain.
//!
//! The Tier 0 crates never link this module. It loads model weights, produces value
//! descriptors, and persists only fixed-size summaries/edges on the local device.

use std::path::{Path, PathBuf};

use premium_discount_distill::mcdh::{McdhHead, McdhInput, McdhOutput, MCDH_PARAM_COUNT};
use premium_discount_distill::mcth::{
    step_mcth_two_layer_symmetric, McthHead, McthInput, McthOutput, MCTH_PARAM_COUNT,
};
use premium_discount_distill::team_distill::{
    OrthogonalRoleAdapterBank34K, GDN_DK, GDN_DV,
};
use premium_discount_schema::team_wire::{
    volatile_zeroize_slice, MetaTeamBatonCarry, StratifiedTeamDescriptor,
};
use premium_discount_schema::{
    EpochScopeToken, MetaBridgeEdge, MetaCheckpointDescriptor, MetaContextCarry, MetaCourseChain,
    MetaDomainKind, RouteOpKind,
};
use premium_discount_sds::cross_domain::{BridgeInput, BridgeOutcome, L0BridgeGate};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::AppError;
use crate::utils::write_file_atomic;

pub const META_CHAIN_FILE: &str = "meta_course_chain_v1.json";
pub const META_HEADS_MANIFEST: &str = "meta_heads_manifest.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetaHeadManifest {
    pub format: String,
    pub seed: u64,
    pub split: String,
    #[serde(default)]
    pub synthetic_smoke: bool,
    pub mcdh_params: u64,
    pub mcth_params: u64,
    pub mcdh_sha256: String,
    pub mcth_sha256: String,
    #[serde(default)]
    pub mcdh_q8_0_sha256: String,
    #[serde(default)]
    pub mcth_q8_0_sha256: String,
}

fn sha256_file(path: &Path) -> Result<String, AppError> {
    let bytes = std::fs::read(path)
        .map_err(|e| AppError::Storage(format!("read {}: {e}", path.display())))?;
    Ok(Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

pub fn verify_meta_head_manifest(dir: &Path) -> Result<MetaHeadManifest, AppError> {
    let manifest_path = dir.join(META_HEADS_MANIFEST);
    let manifest: MetaHeadManifest = serde_json::from_str(
        &std::fs::read_to_string(&manifest_path)
            .map_err(|e| AppError::Storage(format!("read {}: {e}", manifest_path.display())))?,
    )
    .map_err(|e| AppError::Storage(format!("parse {}: {e}", manifest_path.display())))?;
    if manifest.format != "mcdh-mcth-x-v1" {
        return Err(AppError::Storage(format!(
            "unsupported meta head manifest format {}",
            manifest.format
        )));
    }
    if manifest.mcdh_params != MCDH_PARAM_COUNT as u64
        || manifest.mcth_params != MCTH_PARAM_COUNT as u64
    {
        return Err(AppError::Storage(
            "meta head manifest parameter count mismatch".into(),
        ));
    }
    let mcdh_sha = sha256_file(&dir.join("meta_checkpoint_distill_head.safetensors"))?;
    let mcth_sha = sha256_file(&dir.join("meta_course_trajectory_head.safetensors"))?;
    if mcdh_sha != manifest.mcdh_sha256 || mcth_sha != manifest.mcth_sha256 {
        return Err(AppError::Storage("meta head SHA-256 mismatch".into()));
    }
    if !manifest.mcdh_q8_0_sha256.is_empty() {
        let q8 = sha256_file(&dir.join("meta_checkpoint_distill_head.q8_0.bin"))?;
        if q8 != manifest.mcdh_q8_0_sha256 {
            return Err(AppError::Storage("MCDH Q8_0 cache SHA-256 mismatch".into()));
        }
    }
    if !manifest.mcth_q8_0_sha256.is_empty() {
        let q8 = sha256_file(&dir.join("meta_course_trajectory_head.q8_0.bin"))?;
        if q8 != manifest.mcth_q8_0_sha256 {
            return Err(AppError::Storage("MCTH Q8_0 cache SHA-256 mismatch".into()));
        }
    }
    Ok(manifest)
}

pub const L0_STRATIFIED_BRIDGE_GATE_COS: f32 = 0.80;

/// Tier 2 팀 추론 컨텍스트: 2계층 GDN 상태, 대기 배턴, 34 KiB 역할 어댑터.
#[derive(Debug, Clone)]
pub struct TeamMetaRuntimeContext {
    pub state_l0: [[f32; GDN_DK]; GDN_DV],
    pub state_l1: [[f32; GDN_DK]; GDN_DV],
    pub pending_baton: Option<MetaTeamBatonCarry>,
    pub role_adapters: OrthogonalRoleAdapterBank34K,
    pub active_role_id: u8,
    pub caller_trait_mask: u16,
    pub privacy_locked: bool,
}

impl Default for TeamMetaRuntimeContext {
    fn default() -> Self {
        Self {
            state_l0: [[0.0; GDN_DK]; GDN_DV],
            state_l1: [[0.0; GDN_DK]; GDN_DV],
            pending_baton: None,
            role_adapters: OrthogonalRoleAdapterBank34K::default(),
            active_role_id: 0,
            caller_trait_mask: 0,
            privacy_locked: false,
        }
    }
}

impl TeamMetaRuntimeContext {
    pub fn stage_incoming_baton(&mut self, mut carry: MetaTeamBatonCarry) -> bool {
        if self.privacy_locked {
            carry.volatile_zeroize();
            return false;
        }
        self.pending_baton = Some(carry);
        true
    }

    pub fn on_dual_plane_privacy_interrupt(&mut self, locked: bool) {
        self.privacy_locked = locked;
        if !locked {
            return;
        }
        if let Some(ref mut carry) = self.pending_baton {
            carry.volatile_zeroize();
        }
        self.pending_baton = None;
        for row in &mut self.state_l0 {
            volatile_zeroize_slice(row);
        }
        for row in &mut self.state_l1 {
            volatile_zeroize_slice(row);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_team_inference(
        &mut self,
        op: RouteOpKind,
        descriptor: &StratifiedTeamDescriptor,
        z256_obs: &[f32; 256],
        backbone_in384: &[f32; 384],
        k_l0: &[f32; GDN_DK],
        v_l0: &[f32; GDN_DV],
        alpha_l0: f32,
        beta_l0: f32,
        k_l1: &[f32; GDN_DK],
        v_l1: &[f32; GDN_DV],
        alpha_l1: f32,
        beta_l1: f32,
    ) -> Option<([f32; 384], [f32; 256], usize)> {
        if self.privacy_locked {
            self.on_dual_plane_privacy_interrupt(true);
            return None;
        }
        let (matched_slot, _) =
            descriptor.evaluate_stratified_gate(z256_obs, self.caller_trait_mask, L0_STRATIFIED_BRIDGE_GATE_COS)?;
        let mut baton = if op == RouteOpKind::HandoffBaton {
            self.pending_baton.take()
        } else {
            None
        };
        if let Some(ref carry) = baton {
            self.active_role_id = carry.role_id;
        }
        step_mcth_two_layer_symmetric(
            &mut self.state_l0,
            &mut self.state_l1,
            op,
            baton.as_ref(),
            k_l0,
            v_l0,
            alpha_l0,
            beta_l0,
            k_l1,
            v_l1,
            alpha_l1,
            beta_l1,
        );
        if let Some(ref mut carry) = baton {
            carry.volatile_zeroize();
        }
        let mut h_out = *backbone_in384;
        let mut z_bridge = *z256_obs;
        self.role_adapters.apply_role_delta(
            self.active_role_id as usize,
            backbone_in384,
            &mut h_out,
            &mut z_bridge,
        );
        Some((h_out, z_bridge, matched_slot))
    }
}

#[derive(Debug)]
pub struct MetaRuntime {
    pub mcdh: McdhHead,
    pub mcth: McthHead,
    pub gate: L0BridgeGate,
    pub chain: MetaCourseChain,
    pub chain_path: PathBuf,
    pub team: TeamMetaRuntimeContext,
}

impl MetaRuntime {
    pub fn from_heads(mcdh: McdhHead, mcth: McthHead, data_dir: impl Into<PathBuf>) -> Self {
        let data_dir = data_dir.into();
        let chain_path = data_dir.join(META_CHAIN_FILE);
        let chain = std::fs::read_to_string(&chain_path)
            .ok()
            .and_then(|text| serde_json::from_str::<MetaCourseChain>(&text).ok())
            .unwrap_or_default();
        Self {
            mcdh,
            mcth,
            gate: L0BridgeGate::default(),
            chain,
            chain_path,
            team: TeamMetaRuntimeContext::default(),
        }
    }

    pub fn from_dir(dir: &Path, data_dir: impl Into<PathBuf>) -> Result<Self, AppError> {
        verify_meta_head_manifest(dir)?;
        let mcdh =
            McdhHead::from_safetensors(&dir.join("meta_checkpoint_distill_head.safetensors"))
                .map_err(|e| AppError::Storage(format!("MCDH load failed: {e}")))?;
        let mcth = McthHead::from_safetensors(&dir.join("meta_course_trajectory_head.safetensors"))
            .map_err(|e| AppError::Storage(format!("MCTH load failed: {e}")))?;
        Ok(Self::from_heads(mcdh, mcth, data_dir))
    }

    pub fn embed_checkpoint(
        &self,
        raw_hash: impl Into<String>,
        domain: MetaDomainKind,
        epoch: EpochScopeToken,
        input: &McdhInput,
    ) -> Result<(MetaCheckpointDescriptor, McdhOutput), AppError> {
        if epoch.privacy_locked {
            return Err(AppError::InvalidInput(
                "privacy-locked checkpoints cannot be embedded or persisted".into(),
            ));
        }
        let out = self.mcdh.forward(input);
        let mut z256 = [0.0f32; 256];
        z256.copy_from_slice(&out.z256);
        Ok((
            MetaCheckpointDescriptor::new(raw_hash, domain, epoch, z256, false),
            out,
        ))
    }

    pub fn evaluate_bridge(&self, input: &BridgeInput) -> BridgeOutcome {
        self.gate.evaluate(input)
    }

    pub fn predict_next(&self, input: &McthInput) -> McthOutput {
        self.mcth.forward(input)
    }

    /// 팀 메타-코스 추론 경로: 944 B vMF 게이트 → 2계층 대칭 GDN/WY 배턴 → 역할 어댑터.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_team_step(
        &mut self,
        op: RouteOpKind,
        descriptor: &StratifiedTeamDescriptor,
        z256_obs: &[f32; 256],
        backbone_in384: &[f32; 384],
        k_l0: &[f32; GDN_DK],
        v_l0: &[f32; GDN_DV],
        alpha_l0: f32,
        beta_l0: f32,
        k_l1: &[f32; GDN_DK],
        v_l1: &[f32; GDN_DV],
        alpha_l1: f32,
        beta_l1: f32,
    ) -> Option<([f32; 384], [f32; 256], usize)> {
        self.team.step_team_inference(
            op, descriptor, z256_obs, backbone_in384, k_l0, v_l0, alpha_l0, beta_l0, k_l1, v_l1,
            alpha_l1, beta_l1,
        )
    }

    pub fn record_transition(
        &mut self,
        edge: MetaBridgeEdge,
        carry: MetaContextCarry,
    ) -> Result<(), AppError> {
        self.chain.push(edge, carry);
        self.save_chain()
    }

    pub fn save_chain(&self) -> Result<(), AppError> {
        if let Some(parent) = self
            .chain_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| AppError::Storage(format!("meta chain directory: {e}")))?;
        }
        let json = serde_json::to_vec(&self.chain)
            .map_err(|e| AppError::Storage(format!("meta chain serialize: {e}")))?;
        write_file_atomic(&self.chain_path, &json)
            .map_err(|e| AppError::Storage(format!("meta chain write: {e}")))
    }

    /// Builds a local-only bridge edge. No raw cross-site graph is ever sent to the
    /// cloud Run path.
    pub fn local_edge(
        from_cc_hash: impl Into<String>,
        to_cc_hash: impl Into<String>,
        route_op: RouteOpKind,
        p_bridge: f64,
        active_dt_ms: u32,
        frozen_deduct_ms: u32,
    ) -> MetaBridgeEdge {
        MetaBridgeEdge {
            from_cc_hash: from_cc_hash.into(),
            to_cc_hash: to_cc_hash.into(),
            route_op,
            p_bridge_milli: (p_bridge.clamp(0.0, 1.0) * 1000.0).round() as u16,
            active_dt_ms,
            frozen_deduct_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_schema::SlotPresence;

    #[test]
    fn external_smoke_manifest_loads_when_provided() {
        let Ok(dir) = std::env::var("META_HEADS_SMOKE_DIR") else {
            return;
        };
        let dir = PathBuf::from(dir);
        let manifest = verify_meta_head_manifest(&dir).unwrap();
        assert_eq!(manifest.mcdh_params, MCDH_PARAM_COUNT as u64);
        assert_eq!(manifest.mcth_params, MCTH_PARAM_COUNT as u64);
        let data = crate::local::test_support::temp_dir("meta-runtime-smoke");
        let rt = MetaRuntime::from_dir(&dir, &data).unwrap();
        assert_eq!(rt.mcdh.parameter_count(), MCDH_PARAM_COUNT);
        assert_eq!(rt.mcth.parameter_count(), MCTH_PARAM_COUNT);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn manifest_verifies_parameter_counts_and_sha256() {
        let dir = crate::local::test_support::temp_dir("meta-manifest");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("meta_checkpoint_distill_head.safetensors"),
            b"mcdh",
        )
        .unwrap();
        std::fs::write(dir.join("meta_course_trajectory_head.safetensors"), b"mcth").unwrap();
        let manifest = MetaHeadManifest {
            format: "mcdh-mcth-x-v1".into(),
            seed: 20260501,
            split: "diag".into(),
            synthetic_smoke: true,
            mcdh_params: MCDH_PARAM_COUNT as u64,
            mcth_params: MCTH_PARAM_COUNT as u64,
            mcdh_sha256: sha256_file(&dir.join("meta_checkpoint_distill_head.safetensors"))
                .unwrap(),
            mcth_sha256: sha256_file(&dir.join("meta_course_trajectory_head.safetensors")).unwrap(),
            mcdh_q8_0_sha256: String::new(),
            mcth_q8_0_sha256: String::new(),
        };
        std::fs::write(
            dir.join(META_HEADS_MANIFEST),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert_eq!(verify_meta_head_manifest(&dir).unwrap(), manifest);
        std::fs::write(
            dir.join("meta_checkpoint_distill_head.safetensors"),
            b"tampered",
        )
        .unwrap();
        assert!(verify_meta_head_manifest(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn team_runtime_gates_infers_and_zeroizes_on_dualplane_lock() {
        use premium_discount_distill::team_distill::StratifiedVmfRoleBank;
        use premium_discount_schema::team_wire::{MetaTeamBatonCarry, ZeroFp16Q8Block};
        let mut bank = StratifiedVmfRoleBank::<3>::new();
        let mut z64 = [0.0f64; 256];
        z64[0] = 1.0;
        bank.observe(&z64, 0, 0.86);
        let descriptor = bank.export_wire_descriptor([1; 20], [2; 8], 5);
        let mut z = [0.0f32; 256];
        z[0] = 1.0;
        let mut ctx = TeamMetaRuntimeContext::default();
        ctx.state_l0[0][0] = 1.0;
        ctx.state_l1[0][0] = 1.0;
        let carry = MetaTeamBatonCarry {
            source_cp_hash20: [0; 20],
            target_cp_hash20: [0; 20],
            epoch_scope_tag: [0; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: 16,
            flags: 0,
            reserved: [0; 8],
            blocks: [ZeroFp16Q8Block::default(); 64],
        };
        assert!(ctx.stage_incoming_baton(carry));
        let k = [0.0f32; GDN_DK];
        let v = [0.0f32; GDN_DV];
        let out = ctx.step_team_inference(
            RouteOpKind::ConsultToExecute,
            &descriptor,
            &z,
            &[0.0; 384],
            &k,
            &v,
            0.9,
            0.5,
            &k,
            &v,
            0.9,
            0.5,
        );
        assert!(out.is_some());
        ctx.on_dual_plane_privacy_interrupt(true);
        assert!(ctx.pending_baton.is_none());
        assert!(ctx.state_l0.iter().flatten().all(|&x| x == 0.0));
        assert!(ctx.state_l1.iter().flatten().all(|&x| x == 0.0));
    }

    #[test]
    fn runtime_embeds_predicts_and_persists_local_chain() {
        let dir = crate::local::test_support::temp_dir("meta-runtime");
        let mut rt = MetaRuntime::from_heads(
            McdhHead::synthetic_for_tests(1),
            McthHead::synthetic_for_tests(2),
            &dir,
        );
        let epoch = EpochScopeToken {
            domain: Some(MetaDomainKind::WebDocument),
            ..Default::default()
        };
        let input = McdhInput::zero(SlotPresence::ALL);
        let (descriptor, out) = rt
            .embed_checkpoint("0xabc", MetaDomainKind::WebDocument, epoch, &input)
            .unwrap();
        assert_eq!(descriptor.mrl_vec.len(), 256);
        assert_eq!(out.z64.len(), 64);
        let locked = EpochScopeToken {
            privacy_locked: true,
            ..epoch
        };
        assert!(rt
            .embed_checkpoint("0xsecret", MetaDomainKind::WebDocument, locked, &input)
            .is_err());

        let bridge_input = BridgeInput {
            from_domain: MetaDomainKind::WebDocument,
            to_domain: MetaDomainKind::PixelEmbodied,
            from_scope: epoch,
            to_scope: EpochScopeToken {
                domain: Some(MetaDomainKind::PixelEmbodied),
                ..Default::default()
            },
            candidates: vec![premium_discount_sds::cross_domain::BridgeCandidate {
                cosine_64: 0.4,
                centered_cosine_256: 0.4,
            }],
            relay_key_match: false,
            local_deictic_conflict: false,
            auth_interrupt: false,
            accessibility_relay: false,
            active_dt_ms: 1_000,
        };
        let outcome = rt.evaluate_bridge(&bridge_input);
        assert_eq!(
            outcome.decision,
            premium_discount_schema::BridgeDecision::Confirmed
        );
        let edge = MetaRuntime::local_edge("a", "b", outcome.route_op, outcome.p_bridge, 1_000, 0);
        let carry = MetaContextCarry {
            course_summary: [0.0; 256],
            route_op: outcome.route_op,
            active_dt_ms: 1_000,
            frozen_deduct_ms: 0,
        };
        rt.record_transition(edge, carry).unwrap();
        assert!(rt.chain_path.is_file());
        let reloaded = MetaRuntime::from_heads(
            McdhHead::synthetic_for_tests(1),
            McthHead::synthetic_for_tests(2),
            &dir,
        );
        assert_eq!(reloaded.chain.edges.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
