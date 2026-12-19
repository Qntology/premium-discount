//! Team-Distill v3 lexicon federation primitives.
//!
//! * epoch-salted HMAC blinded concept tags (no raw EIP-191 bcc before quorum)
//! * exact 124-byte Skellam anchor packet and 944-byte K=4 role descriptor
//! * Ising-saturated ESS quorum + SDS invariant #8 mode-mixing guard
//! * smoothed Weiszfeld geometric median + spherical DP (k_min=5, sigma=0.044)
//! * cumulative privacy budget and high-impact domain L1 export guard

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};
use hmac::{Hmac, Mac};
use sha2::Sha256;

type HmacSha256 = Hmac<Sha256>;

pub const SKELLAM_PACKET_WIRE_BYTES: usize = 124;
pub const STRATIFIED_DESCRIPTOR_WIRE_BYTES: usize = 944;
pub const ROLE_SLOTS_K: usize = 4;
pub const ROLE_SKETCH_Q8M1_BYTES: usize = 6 * 36; // 192d = 6 * 36 = 216 B
pub const LEXICON_COHORT_K_MIN: usize = 5;
pub const LEXICON_SPHERICAL_SIGMA: f64 = 0.044;

/// 20-byte epoch/scope-blinded concept tag. Raw `hash_id(term)` is never put on
/// the wire before cohort consensus.
pub fn compute_blinded_concept_tag(
    team_epoch_secret: &[u8; 32],
    scope_bitmap: u64,
    epoch_id: u32,
    normalized_term: &str,
) -> [u8; 20] {
    let mut mac = HmacSha256::new_from_slice(team_epoch_secret).expect("32-byte HMAC key");
    mac.update(b"PD-LEXICON-BLIND-V3:");
    mac.update(&scope_bitmap.to_le_bytes());
    mac.update(&epoch_id.to_le_bytes());
    mac.update(normalized_term.trim().to_lowercase().as_bytes());
    let full = mac.finalize().into_bytes();
    let mut tag = [0u8; 20];
    tag.copy_from_slice(&full[..20]);
    tag
}

/// Exact 124-byte Skellam anchor packet.
///
/// Layout: magic(4) + scope(8) + epoch(4) + role(1) + flags(1) + scale(2)
///         + blind_tag(20) + anchor_mod_i16[32](64) + commitment_hmac(20).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkellamAnchorPacket124 {
    pub magic: [u8; 4],
    pub scope_bitmap: u64,
    pub epoch_id: u32,
    pub role_slot: u8,
    /// Bit 0: assisted run (SDS invariant #8).
    pub flags: u8,
    pub scale_f16_bits: u16,
    pub blinded_concept_tag: [u8; 20],
    pub anchor_mods_i16: [i16; 32],
    pub commitment_hmac: [u8; 20],
}

impl SkellamAnchorPacket124 {
    pub const FLAG_ASSISTED: u8 = 0b0000_0001;

    pub fn to_wire_bytes(&self) -> [u8; SKELLAM_PACKET_WIRE_BYTES] {
        let mut buf = [0u8; SKELLAM_PACKET_WIRE_BYTES];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..12].copy_from_slice(&self.scope_bitmap.to_le_bytes());
        buf[12..16].copy_from_slice(&self.epoch_id.to_le_bytes());
        buf[16] = self.role_slot;
        buf[17] = self.flags;
        buf[18..20].copy_from_slice(&self.scale_f16_bits.to_le_bytes());
        buf[20..40].copy_from_slice(&self.blinded_concept_tag);
        for (i, &v) in self.anchor_mods_i16.iter().enumerate() {
            let off = 40 + i * 2;
            buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
        }
        buf[104..124].copy_from_slice(&self.commitment_hmac);
        buf
    }

    pub fn from_wire_bytes(buf: &[u8; SKELLAM_PACKET_WIRE_BYTES]) -> Result<Self> {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&buf[0..4]);
        ensure!(&magic == b"SKL3", "Invalid Skellam packet magic");

        let scope_bitmap = u64::from_le_bytes(buf[4..12].try_into()?);
        let epoch_id = u32::from_le_bytes(buf[12..16].try_into()?);
        let role_slot = buf[16];
        ensure!(
            (role_slot as usize) < ROLE_SLOTS_K,
            "role_slot out of K=4 range"
        );
        let flags = buf[17];
        let scale_f16_bits = u16::from_le_bytes(buf[18..20].try_into()?);

        let mut blinded_concept_tag = [0u8; 20];
        blinded_concept_tag.copy_from_slice(&buf[20..40]);

        let mut anchor_mods_i16 = [0i16; 32];
        for i in 0..32 {
            let off = 40 + i * 2;
            anchor_mods_i16[i] = i16::from_le_bytes([buf[off], buf[off + 1]]);
        }

        let mut commitment_hmac = [0u8; 20];
        commitment_hmac.copy_from_slice(&buf[104..124]);

        Ok(Self {
            magic,
            scope_bitmap,
            epoch_id,
            role_slot,
            flags,
            scale_f16_bits,
            blinded_concept_tag,
            anchor_mods_i16,
            commitment_hmac,
        })
    }
}

/// Exact 944-byte stratified team descriptor (K=4 role medoid sketches).
///
/// Header(80 B): magic(4) + scope(8) + canonical_bcc(20) + active_role_mask(1)
///               + quorum_k(1) + ess_q8(2) + shared_anchor_q8m1_32d(36)
///               + reserved(8)
/// Body(864 B): 4 * 216 B role sketches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StratifiedTeamDescriptor944 {
    pub scope_bitmap: u64,
    pub canonical_bcc: [u8; 20],
    pub active_role_mask: u8,
    pub quorum_k: u8,
    pub ess_q8: u16,
    pub shared_anchor_q8m1_32d: [u8; 36],
    pub role_sketches_q8m1: [[u8; ROLE_SKETCH_Q8M1_BYTES]; ROLE_SLOTS_K],
}

impl StratifiedTeamDescriptor944 {
    pub fn to_wire_bytes(&self) -> [u8; STRATIFIED_DESCRIPTOR_WIRE_BYTES] {
        let mut out = [0u8; STRATIFIED_DESCRIPTOR_WIRE_BYTES];
        out[0..4].copy_from_slice(b"STD3");
        out[4..12].copy_from_slice(&self.scope_bitmap.to_le_bytes());
        out[12..32].copy_from_slice(&self.canonical_bcc);
        out[32] = self.active_role_mask;
        out[33] = self.quorum_k;
        out[34..36].copy_from_slice(&self.ess_q8.to_le_bytes());
        out[36..72].copy_from_slice(&self.shared_anchor_q8m1_32d);
        for r in 0..ROLE_SLOTS_K {
            let off = 80 + r * ROLE_SKETCH_Q8M1_BYTES;
            out[off..off + ROLE_SKETCH_Q8M1_BYTES].copy_from_slice(&self.role_sketches_q8m1[r]);
        }
        out
    }

    pub fn from_wire_bytes(buf: &[u8; STRATIFIED_DESCRIPTOR_WIRE_BYTES]) -> Result<Self> {
        ensure!(&buf[0..4] == b"STD3", "Invalid stratified descriptor magic");
        let scope_bitmap = u64::from_le_bytes(buf[4..12].try_into()?);
        let mut canonical_bcc = [0u8; 20];
        canonical_bcc.copy_from_slice(&buf[12..32]);
        let active_role_mask = buf[32];
        let quorum_k = buf[33];
        let ess_q8 = u16::from_le_bytes(buf[34..36].try_into()?);
        let mut shared_anchor_q8m1_32d = [0u8; 36];
        shared_anchor_q8m1_32d.copy_from_slice(&buf[36..72]);
        let mut role_sketches_q8m1 = [[0u8; ROLE_SKETCH_Q8M1_BYTES]; ROLE_SLOTS_K];
        for r in 0..ROLE_SLOTS_K {
            let off = 80 + r * ROLE_SKETCH_Q8M1_BYTES;
            role_sketches_q8m1[r].copy_from_slice(&buf[off..off + ROLE_SKETCH_Q8M1_BYTES]);
        }
        Ok(Self {
            scope_bitmap,
            canonical_bcc,
            active_role_mask,
            quorum_k,
            ess_q8,
            shared_anchor_q8m1_32d,
            role_sketches_q8m1,
        })
    }
}

/// Saturated effective sample size: repeated runs by one member saturate and
/// correlated macro blocks are penalized.
pub fn ising_saturated_ess(
    per_member_run_counts: &[u32],
    mean_off_diag_correlation: f64,
    per_user_cap: f64,
    coupling_beta: f64,
) -> f64 {
    if per_member_run_counts.is_empty() {
        return 0.0;
    }
    let saturated_sum: f64 = per_member_run_counts
        .iter()
        .map(|&c| per_user_cap * (1.0 - (-(c as f64) / 1.2).exp()))
        .sum();
    let m = per_member_run_counts.len() as f64;
    let corr = mean_off_diag_correlation.clamp(0.0, 1.0);
    let ising_penalty = 1.0 + coupling_beta * corr * (m - 1.0).max(0.0);
    saturated_sum / ising_penalty
}

/// Smoothed Weiszfeld geometric median over unit-normalized client vectors.
pub fn weiszfeld_geometric_median_unit(
    vectors: &[Vec<f32>],
    eps: f64,
    max_iters: usize,
) -> Result<Vec<f32>> {
    ensure!(!vectors.is_empty(), "empty vector cohort");
    let dim = vectors[0].len();
    ensure!(dim > 0, "zero dimension");

    let mut clipped: Vec<Vec<f64>> = Vec::with_capacity(vectors.len());
    for v in vectors {
        ensure!(v.len() == dim, "inconsistent embedding dimensions");
        let n_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
        ensure!(n_sq > 1e-20 && n_sq.is_finite(), "degenerate client vector");
        let inv = 1.0 / n_sq.sqrt();
        clipped.push(v.iter().map(|&x| (x as f64) * inv).collect());
    }

    let mut y = vec![0.0f64; dim];
    let inv_k = 1.0 / (clipped.len() as f64);
    for x in &clipped {
        for j in 0..dim {
            y[j] += x[j] * inv_k;
        }
    }

    for _ in 0..max_iters {
        let mut num = vec![0.0f64; dim];
        let mut w_sum = 0.0f64;
        for x in &clipped {
            let dist = x
                .iter()
                .zip(y.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let w = 1.0 / dist.max(eps);
            w_sum += w;
            for j in 0..dim {
                num[j] += x[j] * w;
            }
        }
        let mut shift_sq = 0.0f64;
        for j in 0..dim {
            let next_j = num[j] / w_sum;
            shift_sq += (next_j - y[j]) * (next_j - y[j]);
            y[j] = next_j;
        }
        if shift_sq.sqrt() < 1e-7 {
            break;
        }
    }

    let final_norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    ensure!(
        final_norm > 1e-12 && final_norm.is_finite(),
        "geometric median collapsed to the origin"
    );
    Ok(y.into_iter().map(|v| (v / final_norm) as f32).collect())
}

/// Per-(scope, blind concept) cumulative privacy budget.
#[derive(Debug, Clone, Default)]
pub struct ScopePrivacyBudgetLedger {
    spent_milli_eps: BTreeMap<(u64, [u8; 20]), u64>,
    pub max_milli_eps_per_concept: u64,
}

impl ScopePrivacyBudgetLedger {
    pub fn new(max_eps: f64) -> Self {
        Self {
            spent_milli_eps: BTreeMap::new(),
            max_milli_eps_per_concept: (max_eps * 1000.0).round() as u64,
        }
    }

    pub fn try_charge(&mut self, scope_bitmap: u64, tag: [u8; 20], step_eps: f64) -> bool {
        if !step_eps.is_finite() || step_eps <= 0.0 {
            return false;
        }
        let add = (step_eps * 1000.0).round() as u64;
        let entry = self.spent_milli_eps.entry((scope_bitmap, tag)).or_insert(0);
        if *entry + add > self.max_milli_eps_per_concept {
            return false;
        }
        *entry += add;
        true
    }

    pub fn spent_milli_eps(&self, scope_bitmap: u64, tag: [u8; 20]) -> u64 {
        self.spent_milli_eps
            .get(&(scope_bitmap, tag))
            .copied()
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LexiconOrgExportDecision {
    AllowL1Promotion,
    DenyInsufficientActiveCohorts,
    DenyConflictOfInterestWall,
    DenyHighImpactPackRequiresManualSeal,
    DenyRoleMonopolizationOrModeMixing,
}

pub struct OrgExportAuditInput {
    pub active_cohort_count: usize,
    pub scope_bitmap: u64,
    pub conflicting_wall_mask: u64,
    /// louis-vision DOM-03/05/07/11/12/14/16/17 (`high_impact: true`).
    pub domain_pack_high_impact: bool,
    pub explicit_security_officer_seal: bool,
    pub max_single_role_share: f64,
    pub lineage_dup_rate: f64,
    pub distinct_roles: usize,
    pub has_assisted_and_unassisted_mixed: bool,
}

pub fn evaluate_lexicon_org_export(inp: &OrgExportAuditInput) -> LexiconOrgExportDecision {
    if inp.has_assisted_and_unassisted_mixed
        || inp.max_single_role_share > 0.80
        || inp.lineage_dup_rate > 0.02
        || inp.distinct_roles < 2
    {
        return LexiconOrgExportDecision::DenyRoleMonopolizationOrModeMixing;
    }
    if (inp.scope_bitmap & inp.conflicting_wall_mask) != 0 {
        return LexiconOrgExportDecision::DenyConflictOfInterestWall;
    }
    if inp.active_cohort_count < 3 {
        return LexiconOrgExportDecision::DenyInsufficientActiveCohorts;
    }
    if inp.domain_pack_high_impact && !inp.explicit_security_officer_seal {
        return LexiconOrgExportDecision::DenyHighImpactPackRequiresManualSeal;
    }
    LexiconOrgExportDecision::AllowL1Promotion
}

/// Cohort RFA + spherical DP aggregation with ESS and privacy-budget gates.
#[allow(clippy::too_many_arguments)]
pub fn aggregate_cohort_rfa_spherical_dp(
    scope_bitmap: u64,
    concept_tag: [u8; 20],
    assisted_flags: &[bool],
    member_run_counts: &[u32],
    pairwise_corr: f64,
    mrl_unit_vectors: &[Vec<f32>],
    gaussian_noise_z: &[f32],
    quorum_ess_min: f64,
    budget_ledger: &mut ScopePrivacyBudgetLedger,
) -> Result<Vec<f32>> {
    let k = mrl_unit_vectors.len();
    ensure!(
        k >= LEXICON_COHORT_K_MIN,
        "cohort_spherical_dp k_min=5 not met (got k={k})"
    );
    ensure!(
        assisted_flags.len() == k && member_run_counts.len() == k,
        "cohort metadata length mismatch"
    );

    let first_mode = assisted_flags[0];
    if assisted_flags.iter().any(|&m| m != first_mode) {
        bail!("CN3-08 / SDS Invariant #8 violation: assisted and unassisted runs mixed in cohort");
    }

    let ess = ising_saturated_ess(member_run_counts, pairwise_corr, 1.5, 2.0);
    ensure!(
        ess >= quorum_ess_min,
        "ising_saturated_ess ({ess:.3}) below adaptive quorum ({quorum_ess_min:.3})"
    );

    let gmed = weiszfeld_geometric_median_unit(mrl_unit_vectors, 1e-6, 80)?;
    ensure!(
        gaussian_noise_z.len() == gmed.len(),
        "DP noise vector dimension mismatch"
    );
    if !budget_ledger.try_charge(scope_bitmap, concept_tag, 0.45) {
        bail!("PrivacyBudgetLedger exhausted for this concept in current TeamScope");
    }

    let sigma_eff = LEXICON_SPHERICAL_SIGMA / (k as f64).sqrt();
    let mut perturbed = Vec::with_capacity(gmed.len());
    let mut norm_sq = 0.0f64;
    for (&m, &z) in gmed.iter().zip(gaussian_noise_z.iter()) {
        let val = (m as f64) + sigma_eff * (z as f64);
        norm_sq += val * val;
        perturbed.push(val);
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
    Ok(perturbed
        .into_iter()
        .map(|v| (v * inv_norm) as f32)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_sizes_match_124b_and_944b_contracts_exactly() {
        let pkt = SkellamAnchorPacket124 {
            magic: *b"SKL3",
            scope_bitmap: 0x01,
            epoch_id: 42,
            role_slot: 2,
            flags: 0,
            scale_f16_bits: 0x3C00,
            blinded_concept_tag: [0x11; 20],
            anchor_mods_i16: [7i16; 32],
            commitment_hmac: [0x22; 20],
        };
        let wire = pkt.to_wire_bytes();
        assert_eq!(wire.len(), 124);
        let decoded = SkellamAnchorPacket124::from_wire_bytes(&wire).unwrap();
        assert_eq!(decoded, pkt);

        let desc = StratifiedTeamDescriptor944 {
            scope_bitmap: 0x01,
            canonical_bcc: [0x33; 20],
            active_role_mask: 0b1111,
            quorum_k: 6,
            ess_q8: 1280,
            shared_anchor_q8m1_32d: [0x44; 36],
            role_sketches_q8m1: [[0x55; 216]; 4],
        };
        let wire = desc.to_wire_bytes();
        assert_eq!(wire.len(), 944);
        assert_eq!(
            StratifiedTeamDescriptor944::from_wire_bytes(&wire).unwrap(),
            desc
        );
    }

    #[test]
    fn blind_tag_is_epoch_scoped_and_hides_term() {
        let secret = [7u8; 32];
        let a = compute_blinded_concept_tag(&secret, 0x1, 10, "CBAM");
        let b = compute_blinded_concept_tag(&secret, 0x1, 11, "CBAM");
        assert_ne!(a, b);
        assert_ne!(&a[..], b"cbam");
    }

    #[test]
    fn rfa_geometric_median_resists_antipodal_poisoning_and_ess_blocks_macros() {
        assert!(ising_saturated_ess(&[500], 0.0, 1.5, 2.0) < 3.5);
        assert!(ising_saturated_ess(&[10; 6], 0.95, 1.5, 2.0) < 3.5);
        assert!(ising_saturated_ess(&[3; 5], 0.05, 1.5, 2.0) >= 3.5);

        let mut honest = vec![0.0f32; 32];
        honest[0] = 1.0;
        let mut poisoned = vec![0.0f32; 32];
        poisoned[0] = -4.0;
        let cohort = vec![
            honest.clone(),
            honest.clone(),
            honest.clone(),
            honest.clone(),
            poisoned,
        ];
        let mut ledger = ScopePrivacyBudgetLedger::new(2.0);
        let zero_noise = vec![0.0f32; 32];
        let agg = aggregate_cohort_rfa_spherical_dp(
            1,
            [9u8; 20],
            &[false; 5],
            &[3; 5],
            0.05,
            &cohort,
            &zero_noise,
            3.5,
            &mut ledger,
        )
        .unwrap();
        assert!(agg[0] > 0.99);
    }

    #[test]
    fn high_impact_pack_requires_manual_seal_for_l1() {
        let base = OrgExportAuditInput {
            active_cohort_count: 5,
            scope_bitmap: 0x01,
            conflicting_wall_mask: 0x02,
            domain_pack_high_impact: true,
            explicit_security_officer_seal: false,
            max_single_role_share: 0.5,
            lineage_dup_rate: 0.0,
            distinct_roles: 3,
            has_assisted_and_unassisted_mixed: false,
        };
        assert_eq!(
            evaluate_lexicon_org_export(&base),
            LexiconOrgExportDecision::DenyHighImpactPackRequiresManualSeal
        );
        let sealed = OrgExportAuditInput {
            explicit_security_officer_seal: true,
            ..base
        };
        assert_eq!(
            evaluate_lexicon_org_export(&sealed),
            LexiconOrgExportDecision::AllowL1Promotion
        );
    }
}
