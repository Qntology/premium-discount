//! Tier 2-A meta-course runtime: MCDH/MCTH inference + L0 bridge + local-only chain.
//!
//! The Tier 0 crates never link this module. It loads model weights, produces value
//! descriptors, and persists only fixed-size summaries/edges on the local device.

use std::path::{Path, PathBuf};

use premium_discount_distill::mcdh::{McdhHead, McdhInput, McdhOutput, MCDH_PARAM_COUNT};
use premium_discount_distill::mcth::{McthHead, McthInput, McthOutput, MCTH_PARAM_COUNT};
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

#[derive(Debug)]
pub struct MetaRuntime {
    pub mcdh: McdhHead,
    pub mcth: McthHead,
    pub gate: L0BridgeGate,
    pub chain: MetaCourseChain,
    pub chain_path: PathBuf,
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
