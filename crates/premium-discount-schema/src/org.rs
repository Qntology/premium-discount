//! Organization/team contracts shared by Tier-0, L1 devices, L2 coordinators, and L3 workers.
//!
//! This module deliberately contains values and pure policy decisions only. It has no
//! network, database, model runtime, or filesystem dependency.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// N2SF information grade. Ordering is intentional: `Open < Sensitive < Classified`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum N2sfGrade {
    #[default]
    Open,
    Sensitive,
    Classified,
}

impl N2sfGrade {
    pub const fn rank(self) -> u8 {
        match self {
            Self::Open => 0,
            Self::Sensitive => 1,
            Self::Classified => 2,
        }
    }

    pub const fn is_downgrade_to(self, target: Self) -> bool {
        self.rank() > target.rank()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    LedgerDelta,
    CheckpointHead,
    CourseHead,
    Adapter,
    ReflexRule,
    CalibrationTable,
    CohortShard,
    AuditReceipt,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TeamScope {
    pub org_id: String,
    pub team_id: String,
    pub epoch: u64,
    pub role_trait_bucket: String,
    pub grade: N2sfGrade,
}

impl TeamScope {
    pub fn validate(&self) -> Result<(), String> {
        if self.org_id.trim().is_empty() || self.team_id.trim().is_empty() {
            return Err("org_id and team_id are required".into());
        }
        if self.role_trait_bucket.trim().is_empty() {
            return Err("role_trait_bucket is required".into());
        }
        Ok(())
    }

    pub fn same_partition(&self, other: &Self) -> bool {
        self.org_id == other.org_id
            && self.team_id == other.team_id
            && self.epoch == other.epoch
            && self.role_trait_bucket == other.role_trait_bucket
            && self.grade == other.grade
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactHeader {
    pub schema_version: u16,
    pub kind: ArtifactKind,
    pub recipe: String,
    pub scope: TeamScope,
    pub lineage_id: String,
    pub generation: u64,
    pub parent_generation: Option<u64>,
    pub payload_sha256: String,
}

impl ArtifactHeader {
    pub fn validate(&self) -> Result<(), String> {
        self.scope.validate()?;
        if self.schema_version == 0 {
            return Err("schema_version must be positive".into());
        }
        if self.recipe.trim().is_empty() || self.lineage_id.trim().is_empty() {
            return Err("recipe and lineage_id are required".into());
        }
        if self.generation == 0 {
            return Err("generation must be positive".into());
        }
        if self.parent_generation.is_some_and(|p| p >= self.generation) {
            return Err("parent_generation must be older than generation".into());
        }
        if self.payload_sha256.len() != 64
            || !self
                .payload_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit())
        {
            return Err("payload_sha256 must be 64 hexadecimal characters".into());
        }
        Ok(())
    }

    /// Canonical byte string signed by the L2 coordinator. It binds the team
    /// partition, generation, recipe, and payload digest so a deployment cannot
    /// be replayed into another team or epoch.
    pub fn signing_material(&self) -> Vec<u8> {
        fn push(out: &mut Vec<u8>, bytes: &[u8]) {
            out.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
            out.extend_from_slice(bytes);
        }
        let mut out = Vec::new();
        out.extend_from_slice(&self.schema_version.to_be_bytes());
        out.push(match self.kind {
            ArtifactKind::LedgerDelta => 1,
            ArtifactKind::CheckpointHead => 2,
            ArtifactKind::CourseHead => 3,
            ArtifactKind::Adapter => 4,
            ArtifactKind::ReflexRule => 5,
            ArtifactKind::CalibrationTable => 6,
            ArtifactKind::CohortShard => 7,
            ArtifactKind::AuditReceipt => 8,
        });
        push(&mut out, self.recipe.as_bytes());
        push(&mut out, self.scope.org_id.as_bytes());
        push(&mut out, self.scope.team_id.as_bytes());
        out.extend_from_slice(&self.scope.epoch.to_be_bytes());
        push(&mut out, self.scope.role_trait_bucket.as_bytes());
        out.push(self.scope.grade.rank());
        push(&mut out, self.lineage_id.as_bytes());
        out.extend_from_slice(&self.generation.to_be_bytes());
        out.extend_from_slice(&self.parent_generation.unwrap_or(u64::MAX).to_be_bytes());
        push(&mut out, self.payload_sha256.as_bytes());
        out
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeamLedgerDelta {
    pub header: ArtifactHeader,
    pub observations: u64,
    pub mean: f64,
    pub m2: f64,
    pub friction_count: u64,
    pub clipped_pace_ms: f64,
}

impl TeamLedgerDelta {
    pub fn validate(&self) -> Result<(), String> {
        self.header.validate()?;
        if self.header.kind != ArtifactKind::LedgerDelta {
            return Err("wrong artifact kind for ledger delta".into());
        }
        if self.observations == 0 {
            return Err("observations must be positive".into());
        }
        if !self.mean.is_finite() || !self.m2.is_finite() || self.m2 < 0.0 {
            return Err("invalid Welford sufficient statistics".into());
        }
        if !self.clipped_pace_ms.is_finite() || self.clipped_pace_ms < 0.0 {
            return Err("invalid clipped pace".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnonymousAcceptance {
    pub epoch: u64,
    pub token_hash: String,
    pub accepted_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflexCandidate {
    pub header: ArtifactHeader,
    pub accepts: Vec<AnonymousAcceptance>,
    pub condition_disjoint_ok: bool,
    pub polarity_conflicts: u32,
    pub receipt_clean: bool,
}

impl ReflexCandidate {
    pub fn independent_accepts(&self) -> usize {
        self.accepts
            .iter()
            .filter(|a| a.epoch == self.header.scope.epoch && !a.token_hash.is_empty())
            .map(|a| a.token_hash.as_str())
            .collect::<BTreeSet<_>>()
            .len()
    }

    pub fn quorum_met(&self, minimum: usize) -> bool {
        self.header.kind == ArtifactKind::ReflexRule
            && self.independent_accepts() >= minimum
            && self.condition_disjoint_ok
            && self.polarity_conflicts == 0
            && self.receipt_clean
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReflexDeploymentState {
    Candidate,
    QuorumVerified,
    CanaryPassed,
    Signed,
    Revoked,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflexDeployment {
    pub header: ArtifactHeader,
    pub state: ReflexDeploymentState,
    pub signature_hex: Option<String>,
    pub previous_generation: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterManifest {
    pub header: ArtifactHeader,
    pub base_sha256: String,
    pub rank: usize,
    pub layer_shapes: BTreeMap<String, (usize, usize)>,
    pub norm_ratio: f64,
}

impl AdapterManifest {
    pub fn validate(&self) -> Result<(), String> {
        self.header.validate()?;
        if self.header.kind != ArtifactKind::Adapter {
            return Err("wrong artifact kind for adapter".into());
        }
        if self.rank == 0 || self.layer_shapes.is_empty() {
            return Err("adapter rank and layers are required".into());
        }
        if self.base_sha256.len() != 64
            || !self.base_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err("base_sha256 must be 64 hexadecimal characters".into());
        }
        if !self.norm_ratio.is_finite() || self.norm_ratio < 0.0 {
            return Err("invalid adapter norm ratio".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeAttestation {
    pub generation: u64,
    pub accepted_squads: Vec<String>,
    pub rejected_squads: Vec<String>,
    pub reasons: BTreeMap<String, String>,
    pub canary_digest: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrivacyBudgetLedger {
    pub scope: TeamScope,
    pub epsilon_limit: f64,
    pub epsilon_spent: f64,
    pub queries: u64,
}

impl PrivacyBudgetLedger {
    pub fn new(scope: TeamScope, epsilon_limit: f64) -> Result<Self, String> {
        scope.validate()?;
        if !epsilon_limit.is_finite() || epsilon_limit <= 0.0 {
            return Err("epsilon_limit must be positive and finite".into());
        }
        Ok(Self {
            scope,
            epsilon_limit,
            epsilon_spent: 0.0,
            queries: 0,
        })
    }

    pub fn remaining(&self) -> f64 {
        (self.epsilon_limit - self.epsilon_spent).max(0.0)
    }

    pub fn try_spend(&mut self, epsilon: f64) -> Result<(), String> {
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err("epsilon spend must be positive and finite".into());
        }
        if epsilon > self.remaining() {
            return Err(format!(
                "privacy budget exhausted: requested {epsilon}, remaining {}",
                self.remaining()
            ));
        }
        self.epsilon_spent += epsilon;
        self.queries += 1;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrgExportContext {
    pub source: N2sfGrade,
    pub target: N2sfGrade,
    pub declassification_approved: bool,
    pub cdr_sanitized: bool,
    pub deterministic_guard_passed: bool,
    pub cohort_size: usize,
    pub dp_applied: bool,
    pub covert_channel_found: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrgExportDecision {
    Allow,
    BlockCovertChannel,
    BlockClassifiedExport,
    BlockMissingApproval,
    BlockMissingCdr,
    BlockDeterministicGuard,
    BlockCohortTooSmall,
    BlockMissingDp,
}

impl OrgExportDecision {
    pub const fn is_allowed(self) -> bool {
        matches!(self, Self::Allow)
    }
}

/// Organization-distillation export policy. This is intentionally stricter than the
/// general document declassification helper in `lv-domain`: C artifacts never leave
/// the classified enclave as part of OrgXSD.
pub fn evaluate_org_export(ctx: &OrgExportContext) -> OrgExportDecision {
    if ctx.covert_channel_found {
        return OrgExportDecision::BlockCovertChannel;
    }
    if ctx.source == N2sfGrade::Classified && ctx.target != N2sfGrade::Classified {
        return OrgExportDecision::BlockClassifiedExport;
    }
    if !ctx.source.is_downgrade_to(ctx.target) {
        return OrgExportDecision::Allow;
    }
    if !ctx.declassification_approved {
        return OrgExportDecision::BlockMissingApproval;
    }
    if !ctx.cdr_sanitized {
        return OrgExportDecision::BlockMissingCdr;
    }
    if !ctx.deterministic_guard_passed {
        return OrgExportDecision::BlockDeterministicGuard;
    }
    if ctx.cohort_size < 15 {
        return OrgExportDecision::BlockCohortTooSmall;
    }
    if !ctx.dp_applied {
        return OrgExportDecision::BlockMissingDp;
    }
    OrgExportDecision::Allow
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(grade: N2sfGrade) -> TeamScope {
        TeamScope {
            org_id: "org".into(),
            team_id: "team".into(),
            epoch: 7,
            role_trait_bucket: "sop".into(),
            grade,
        }
    }

    fn header(kind: ArtifactKind) -> ArtifactHeader {
        ArtifactHeader {
            schema_version: 1,
            kind,
            recipe: "org-xsd/1".into(),
            scope: scope(N2sfGrade::Sensitive),
            lineage_id: "lineage".into(),
            generation: 2,
            parent_generation: Some(1),
            payload_sha256: "ab".repeat(32),
        }
    }

    #[test]
    fn n2sf_order_and_org_export_are_strict() {
        assert!(N2sfGrade::Classified > N2sfGrade::Sensitive);
        let mut ctx = OrgExportContext {
            source: N2sfGrade::Classified,
            target: N2sfGrade::Open,
            declassification_approved: true,
            cdr_sanitized: true,
            deterministic_guard_passed: true,
            cohort_size: 100,
            dp_applied: true,
            covert_channel_found: false,
        };
        assert_eq!(
            evaluate_org_export(&ctx),
            OrgExportDecision::BlockClassifiedExport
        );

        ctx.source = N2sfGrade::Sensitive;
        assert_eq!(evaluate_org_export(&ctx), OrgExportDecision::Allow);
        ctx.cohort_size = 14;
        assert_eq!(
            evaluate_org_export(&ctx),
            OrgExportDecision::BlockCohortTooSmall
        );
        ctx.cohort_size = 15;
        ctx.covert_channel_found = true;
        assert_eq!(
            evaluate_org_export(&ctx),
            OrgExportDecision::BlockCovertChannel
        );
    }

    #[test]
    fn reflex_quorum_counts_unique_epoch_tokens_only() {
        let mut candidate = ReflexCandidate {
            header: header(ArtifactKind::ReflexRule),
            accepts: vec![
                AnonymousAcceptance {
                    epoch: 7,
                    token_hash: "a".into(),
                    accepted_at_ms: 1,
                },
                AnonymousAcceptance {
                    epoch: 7,
                    token_hash: "a".into(),
                    accepted_at_ms: 2,
                },
                AnonymousAcceptance {
                    epoch: 6,
                    token_hash: "b".into(),
                    accepted_at_ms: 3,
                },
            ],
            condition_disjoint_ok: true,
            polarity_conflicts: 0,
            receipt_clean: true,
        };
        assert_eq!(candidate.independent_accepts(), 1);
        assert!(!candidate.quorum_met(3));
        candidate.accepts.push(AnonymousAcceptance {
            epoch: 7,
            token_hash: "b".into(),
            accepted_at_ms: 4,
        });
        candidate.accepts.push(AnonymousAcceptance {
            epoch: 7,
            token_hash: "c".into(),
            accepted_at_ms: 5,
        });
        assert!(candidate.quorum_met(3));
        candidate.polarity_conflicts = 1;
        assert!(!candidate.quorum_met(3));
    }

    #[test]
    fn privacy_budget_composes_and_rejects_overdraft() {
        let mut ledger = PrivacyBudgetLedger::new(scope(N2sfGrade::Sensitive), 2.0).unwrap();
        ledger.try_spend(0.75).unwrap();
        ledger.try_spend(1.25).unwrap();
        assert_eq!(ledger.queries, 2);
        assert_eq!(ledger.remaining(), 0.0);
        assert!(ledger.try_spend(0.01).is_err());
        assert!(ledger.try_spend(f64::NAN).is_err());
    }

    #[test]
    fn artifact_headers_reject_bad_generation_and_digest() {
        let mut h = header(ArtifactKind::Adapter);
        assert!(h.validate().is_ok());
        h.parent_generation = Some(2);
        assert!(h.validate().is_err());
        h.parent_generation = Some(1);
        h.payload_sha256 = "xyz".into();
        assert!(h.validate().is_err());
    }

    #[test]
    fn signing_material_binds_team_epoch_and_payload() {
        let h = header(ArtifactKind::ReflexRule);
        let mut other_team = h.clone();
        other_team.scope.team_id = "other".into();
        assert_ne!(h.signing_material(), other_team.signing_material());
        let mut other_epoch = h.clone();
        other_epoch.scope.epoch += 1;
        assert_ne!(h.signing_material(), other_epoch.signing_material());
        let mut other_payload = h.clone();
        other_payload.payload_sha256 = "ef".repeat(32);
        assert_ne!(h.signing_material(), other_payload.signing_material());
    }
}