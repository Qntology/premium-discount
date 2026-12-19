//! L2 team coordinator state machine (protocol-level, transport agnostic).

use crate::rfa::{geometric_median, RfaConfig};
use crate::secagg::{secure_sum, SecAggConfig, SecAggResult};
use hmac::{Hmac, Mac};
use premium_discount_schema::{
    evaluate_org_export, OrgExportContext, OrgExportDecision, PrivacyBudgetLedger,
    ReflexCandidate, ReflexDeployment, ReflexDeploymentState, TeamScope,
};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::collections::BTreeMap;

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinatorConfig {
    pub min_reflex_quorum: usize,
    pub secagg_threshold: usize,
    pub secagg_vector_len: usize,
    pub secagg_round: u64,
    pub rfa: RfaConfig,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        Self {
            min_reflex_quorum: 3,
            secagg_threshold: 3,
            secagg_vector_len: 4,
            secagg_round: 1,
            rfa: RfaConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinatorSnapshot {
    pub scope: TeamScope,
    pub config: CoordinatorConfig,
    pub candidates: BTreeMap<String, ReflexCandidate>,
    pub deployments: BTreeMap<String, ReflexDeployment>,
    pub privacy: PrivacyBudgetLedger,
}

pub struct TeamCoordinator {
    scope: TeamScope,
    config: CoordinatorConfig,
    signing_key: [u8; 32],
    candidates: BTreeMap<String, ReflexCandidate>,
    deployments: BTreeMap<String, ReflexDeployment>,
    privacy: PrivacyBudgetLedger,
}

impl TeamCoordinator {
    pub fn new(
        scope: TeamScope,
        config: CoordinatorConfig,
        signing_key: [u8; 32],
        epsilon_limit: f64,
    ) -> Result<Self, String> {
        let privacy = PrivacyBudgetLedger::new(scope.clone(), epsilon_limit)?;
        Ok(Self {
            scope,
            config,
            signing_key,
            candidates: BTreeMap::new(),
            deployments: BTreeMap::new(),
            privacy,
        })
    }

    pub fn scope(&self) -> &TeamScope {
        &self.scope
    }

    pub fn privacy_remaining(&self) -> f64 {
        self.privacy.remaining()
    }

    pub fn submit_reflex(&mut self, candidate: ReflexCandidate) -> Result<bool, String> {
        candidate.header.validate()?;
        if !candidate.header.scope.same_partition(&self.scope) {
            return Err("candidate belongs to another team partition".into());
        }
        let accepted = candidate.quorum_met(self.config.min_reflex_quorum);
        if accepted {
            self.candidates
                .insert(candidate.header.lineage_id.clone(), candidate);
        }
        Ok(accepted)
    }

    pub fn promote_reflex(
        &mut self,
        lineage_id: &str,
        canary_passed: bool,
    ) -> Result<ReflexDeploymentState, String> {
        let candidate = self
            .candidates
            .get(lineage_id)
            .cloned()
            .ok_or_else(|| "quorum-verified candidate not found".to_string())?;
        let mut deployment = ReflexDeployment {
            header: candidate.header,
            state: ReflexDeploymentState::QuorumVerified,
            signature_hex: None,
            previous_generation: self
                .deployments
                .get(lineage_id)
                .map(|existing| existing.header.generation),
        };
        if !canary_passed {
            deployment.state = ReflexDeploymentState::Revoked;
            self.deployments.insert(lineage_id.into(), deployment);
            return Ok(ReflexDeploymentState::Revoked);
        }
        deployment.state = ReflexDeploymentState::CanaryPassed;
        let mut mac = HmacSha256::new_from_slice(&self.signing_key)
            .expect("HMAC accepts any key length");
        mac.update(&deployment.header.signing_material());
        deployment.signature_hex = Some(hex::encode(mac.finalize().into_bytes()));
        deployment.state = ReflexDeploymentState::Signed;
        self.deployments
            .insert(lineage_id.into(), deployment);
        Ok(ReflexDeploymentState::Signed)
    }

    pub fn deployment(&self, lineage_id: &str) -> Option<&ReflexDeployment> {
        self.deployments.get(lineage_id)
    }

    pub fn rollback_reflex(&mut self, lineage_id: &str) -> Option<u64> {
        let deployment = self.deployments.get_mut(lineage_id)?;
        deployment.state = ReflexDeploymentState::Revoked;
        deployment.previous_generation
    }

    pub fn aggregate(
        &self,
        values: &[Vec<f64>],
        dropouts: &[usize],
    ) -> Result<SecAggResult, String> {
        let config = SecAggConfig {
            participants: values.len(),
            threshold: self.config.secagg_threshold,
            vector_len: self.config.secagg_vector_len,
            round_id: self.config.secagg_round,
        };
        secure_sum(values, dropouts, &config, self.config.secagg_round)
    }

    pub fn robust_aggregate(&self, vectors: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        geometric_median(vectors, &self.config.rfa)
    }

    pub fn spend_privacy(&mut self, epsilon: f64) -> Result<(), String> {
        self.privacy.try_spend(epsilon)
    }

    pub fn export_decision(&self, ctx: &OrgExportContext) -> OrgExportDecision {
        evaluate_org_export(ctx)
    }

    /// Derives a scope/epoch-separated blinding key from the coordinator
    /// signing key, then computes the lexicon concept tag. The long-lived
    /// signing key itself is never used directly as the HMAC blinding key.
    pub fn blind_lexicon_concept_tag(
        &self,
        scope_bitmap: u64,
        epoch_id: u32,
        normalized_term: &str,
    ) -> [u8; 20] {
        let mut mac =
            HmacSha256::new_from_slice(&self.signing_key).expect("HMAC accepts any key length");
        mac.update(b"PD-LEXICON-EPOCH-KEY-V1:");
        mac.update(&scope_bitmap.to_le_bytes());
        mac.update(&epoch_id.to_le_bytes());
        let derived = mac.finalize().into_bytes();
        let mut epoch_secret = [0u8; 32];
        epoch_secret.copy_from_slice(&derived);
        crate::lexicon_federation::compute_blinded_concept_tag(
            &epoch_secret,
            scope_bitmap,
            epoch_id,
            normalized_term,
        )
    }

    pub fn lexicon_export_decision(
        &self,
        input: &crate::lexicon_federation::OrgExportAuditInput,
    ) -> crate::lexicon_federation::LexiconOrgExportDecision {
        crate::lexicon_federation::evaluate_lexicon_org_export(input)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn aggregate_lexicon_cohort(
        &self,
        scope_bitmap: u64,
        concept_tag: [u8; 20],
        assisted_flags: &[bool],
        member_run_counts: &[u32],
        pairwise_corr: f64,
        mrl_unit_vectors: &[Vec<f32>],
        gaussian_noise_z: &[f32],
        quorum_ess_min: f64,
        budget_ledger: &mut crate::lexicon_federation::ScopePrivacyBudgetLedger,
    ) -> Result<Vec<f32>, String> {
        crate::lexicon_federation::aggregate_cohort_rfa_spherical_dp(
            scope_bitmap,
            concept_tag,
            assisted_flags,
            member_run_counts,
            pairwise_corr,
            mrl_unit_vectors,
            gaussian_noise_z,
            quorum_ess_min,
            budget_ledger,
        )
        .map_err(|e| e.to_string())
    }

    pub fn snapshot(&self) -> CoordinatorSnapshot {
        CoordinatorSnapshot {
            scope: self.scope.clone(),
            config: self.config.clone(),
            candidates: self.candidates.clone(),
            deployments: self.deployments.clone(),
            privacy: self.privacy.clone(),
        }
    }

    pub fn restore(
        snapshot: CoordinatorSnapshot,
        signing_key: [u8; 32],
    ) -> Result<Self, String> {
        snapshot.scope.validate()?;
        if snapshot.privacy.scope != snapshot.scope {
            return Err("snapshot privacy scope does not match coordinator scope".into());
        }
        if snapshot
            .candidates
            .values()
            .any(|candidate| candidate.header.scope != snapshot.scope)
            || snapshot
                .deployments
                .values()
                .any(|deployment| deployment.header.scope != snapshot.scope)
        {
            return Err("snapshot artifact scope does not match coordinator scope".into());
        }
        Ok(Self {
            scope: snapshot.scope,
            config: snapshot.config,
            signing_key,
            candidates: snapshot.candidates,
            deployments: snapshot.deployments,
            privacy: snapshot.privacy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_schema::{
        AnonymousAcceptance, ArtifactHeader, ArtifactKind, N2sfGrade, TeamScope,
    };

    fn scope() -> TeamScope {
        TeamScope {
            org_id: "org".into(),
            team_id: "team".into(),
            epoch: 5,
            role_trait_bucket: "fast-track".into(),
            grade: N2sfGrade::Sensitive,
        }
    }

    fn candidate(accepts: usize) -> ReflexCandidate {
        ReflexCandidate {
            header: ArtifactHeader {
                schema_version: 1,
                kind: ArtifactKind::ReflexRule,
                recipe: "org-xsd/1".into(),
                scope: scope(),
                lineage_id: "lineage-a".into(),
                generation: 1,
                parent_generation: None,
                payload_sha256: "cd".repeat(32),
            },
            accepts: (0..accepts)
                .map(|i| AnonymousAcceptance {
                    epoch: 5,
                    token_hash: format!("token-{i}"),
                    accepted_at_ms: i as u64,
                })
                .collect(),
            condition_disjoint_ok: true,
            polarity_conflicts: 0,
            receipt_clean: true,
        }
    }

    fn coordinator() -> TeamCoordinator {
        TeamCoordinator::new(scope(), CoordinatorConfig::default(), [3u8; 32], 2.0).unwrap()
    }

    #[test]
    fn reflex_requires_quorum_and_canary_before_signing() {
        let mut coordinator = coordinator();
        assert!(!coordinator.submit_reflex(candidate(2)).unwrap());
        assert!(coordinator.submit_reflex(candidate(3)).unwrap());
        assert_eq!(
            coordinator.promote_reflex("lineage-a", true).unwrap(),
            ReflexDeploymentState::Signed
        );
        let deployment = coordinator.deployment("lineage-a").unwrap();
        assert!(deployment.signature_hex.is_some());
        assert_eq!(deployment.state, ReflexDeploymentState::Signed);
    }

    #[test]
    fn failed_canary_revokes_and_rollback_returns_previous_generation() {
        let mut coordinator = coordinator();
        assert!(coordinator.submit_reflex(candidate(3)).unwrap());
        assert_eq!(
            coordinator.promote_reflex("lineage-a", false).unwrap(),
            ReflexDeploymentState::Revoked
        );
        assert!(coordinator.deployment("lineage-a").unwrap().signature_hex.is_none());
        assert_eq!(coordinator.rollback_reflex("lineage-a"), None);
    }

    #[test]
    fn snapshot_round_trip_preserves_state_without_exporting_the_key() {
        let mut coordinator = coordinator();
        assert!(coordinator.submit_reflex(candidate(3)).unwrap());
        assert_eq!(
            coordinator.promote_reflex("lineage-a", true).unwrap(),
            ReflexDeploymentState::Signed
        );
        let snapshot = coordinator.snapshot();
        let json = serde_json::to_string(&snapshot).unwrap();
        assert!(!json.contains(&hex::encode([3u8; 32])));
        let restored = TeamCoordinator::restore(snapshot, [3u8; 32]).unwrap();
        assert_eq!(
            restored.deployment("lineage-a").unwrap().state,
            ReflexDeploymentState::Signed
        );
    }

    #[test]
    fn aggregation_privacy_and_export_gates_are_enforced() {
        let mut coordinator = coordinator();
        let values = (0..4)
            .map(|i| vec![i as f64, 1.0, -1.0, 0.5])
            .collect::<Vec<_>>();
        let result = coordinator.aggregate(&values, &[1]).unwrap();
        assert_eq!(result.online_participants, 3);
        assert_eq!(result.recovered_dropouts, 1);
        assert!(coordinator.spend_privacy(1.0).is_ok());
        assert!(coordinator.spend_privacy(1.5).is_err());
        let decision = coordinator.export_decision(&OrgExportContext {
            source: N2sfGrade::Classified,
            target: N2sfGrade::Open,
            declassification_approved: true,
            cdr_sanitized: true,
            deterministic_guard_passed: true,
            cohort_size: 100,
            dp_applied: true,
            covert_channel_found: false,
        });
        assert_eq!(decision, OrgExportDecision::BlockClassifiedExport);
    }
}