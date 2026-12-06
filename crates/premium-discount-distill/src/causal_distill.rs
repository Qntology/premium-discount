//! Causal inverse-distillation verification, triple temporal residual dynamics,
//! CausalNeg counterfactual filtering, 4-gate safe-learn ledger recycling into `GDR1`,
//! and Merge-Closed tokenizer Trim Certificate gates.

use std::collections::BTreeSet;

use crate::mrl::FULL_DIM;
use crate::shards::{Gdr1Crop, Gdr1Record, NegKind};
use half::bf16;

/// Triple document/vision transition residual components:
/// chromatic/ink stroke residual, red markup residual, structural AST diff, and blank-surge veto.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DocTemporalResidualInput {
    pub ink_diff: f32,
    pub chroma_diff: f32,
    pub ast_diff: f32,
    pub blank_surge: bool,
}

/// Computes `phi_doc = max(ink_diff, chroma_diff, ast_diff) * I[!blank_surge]`.
#[inline]
pub fn doc_temporal_residual(inp: &DocTemporalResidualInput) -> f32 {
    if inp.blank_surge {
        return 0.0;
    }
    inp.ink_diff
        .max(inp.chroma_diff)
        .max(inp.ast_diff)
        .clamp(0.0, 1.0)
}

/// Surrogate L1 temporal consistency loss `|delta_s - phi_doc|`.
#[inline]
pub fn temporal_consistency_loss(delta_s: f32, inp: &DocTemporalResidualInput) -> f32 {
    (delta_s.clamp(0.0, 1.0) - doc_temporal_residual(inp)).abs()
}

/// Triggers Logical Override only when not under a blank-surge blur condition,
/// triple residual meets `override_thresh`, and shadow margin satisfies `>= 0.08`.
#[inline]
pub fn should_logical_override(
    inp: &DocTemporalResidualInput,
    shadow_margin: f32,
    override_thresh: f32,
) -> bool {
    !inp.blank_surge && shadow_margin >= 0.08 && doc_temporal_residual(inp) >= override_thresh
}

/// CORD dual-perturbation causal faithfulness verification for inverse-distilled traces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CordTraceCheck {
    pub m_disruption_flipped: bool,
    pub x_masked_consistent: bool,
    /// Normalized trace position `[0, 1]` where the final answer becomes invariant;
    /// shortcuts typically commit at `<= 0.30` (post-hoc rationalization).
    pub early_answer_fraction: f32,
}

pub fn verify_cord_causal_faithfulness(check: &CordTraceCheck) -> bool {
    check.m_disruption_flipped
        && check.x_masked_consistent
        && check.early_answer_fraction.is_finite()
        && check.early_answer_fraction > 0.30
}

/// Computes normalized query-view Shannon entropy over softmaxed hard-negative similarities
/// (CausalNeg objective preventing synthetic distribution shortcuts).
pub fn causal_neg_query_view_entropy(neg_sims: &[f32], temperature: f32) -> f32 {
    if neg_sims.len() <= 1 || !temperature.is_finite() || temperature <= 0.0 {
        return 0.0;
    }
    let max_s = neg_sims
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_s.is_finite() {
        return 0.0;
    }
    let mut exps = Vec::with_capacity(neg_sims.len());
    let mut sum = 0.0f64;
    for &s in neg_sims {
        let e = if s.is_finite() {
            (((s - max_s) / temperature) as f64).exp()
        } else {
            0.0
        };
        exps.push(e);
        sum += e;
    }
    if sum <= 0.0 {
        return 0.0;
    }
    let mut ent = 0.0f64;
    for e in exps {
        let p = e / sum;
        if p > 1e-12 {
            ent -= p * p.ln();
        }
    }
    (ent / (neg_sims.len() as f64).ln()) as f32
}

/// Filters out likely unmarked false negatives (top-similar candidates too close to `pos_sim`)
/// and benign equivalent variants before emitting counterfactual shards.
pub fn is_valid_causal_neg(
    pos_sim: f32,
    neg_sim: f32,
    fn_margin_floor: f32,
    benign_mismatch: bool,
) -> bool {
    !benign_mismatch
        && pos_sim.is_finite()
        && neg_sim.is_finite()
        && (pos_sim - neg_sim) >= fn_margin_floor
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafeLearnConfig {
    pub min_score: f32,
    pub min_margin: f32,
    pub promote_sessions: u32,
    pub revoke_rejects: u32,
}

impl Default for SafeLearnConfig {
    fn default() -> Self {
        Self {
            min_score: 0.72,
            min_margin: 0.10,
            promote_sessions: 3,
            revoke_rejects: 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SafeLearnCandidate<'a> {
    pub session_id: &'a str,
    pub raw_text: &'a str,
    pub score: f32,
    pub margin: f32,
    pub benign_mismatch: bool,
    pub rejected_in_audit: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SafeLearnPromotionState {
    pub accepted_sessions: BTreeSet<String>,
    pub audit_rejects: u32,
    pub revoked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafeLearnDecision {
    RejectedPiiOrAirGap,
    RejectedBenignMismatch,
    RejectedLowConfidence,
    RevokedByAudit,
    StagedForSessionQuorum,
    Promoted,
}

/// Detects PII, URLs, long hex hashes, 6+ consecutive digits, and shell injection payloads
/// so zero raw sensitive text enters safe-learn recycling shards.
pub fn contains_pii_or_airgap_violation(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    if lower.contains('@')
        || lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("$(")
        || lower.contains('`')
        || lower.contains("rm -rf")
        || lower.contains("curl ")
        || lower.contains("wget ")
        || lower.contains("powershell")
    {
        return true;
    }
    let bytes = lower.as_bytes();
    let mut digit_run = 0usize;
    for &b in bytes {
        if b.is_ascii_digit() {
            digit_run += 1;
            if digit_run >= 6 {
                return true;
            }
        } else {
            digit_run = 0;
        }
    }
    // 0x followed by >= 8 hex chars
    let mut i = 0usize;
    while i + 2 < bytes.len() {
        if bytes[i] == b'0' && bytes[i + 1] == b'x' {
            let mut hex_len = 0usize;
            while i + 2 + hex_len < bytes.len() && bytes[i + 2 + hex_len].is_ascii_hexdigit() {
                hex_len += 1;
            }
            if hex_len >= 8 {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Runs the 4-gate safe-learn check:
/// 1) benign mismatch check, 2) PII/air-gap scrub, 3) score/margin quality gate,
/// 4) independent 3-session promotion & 2-reject revocation rule.
pub fn check_safe_learn_gates(
    cand: &SafeLearnCandidate<'_>,
    state: &mut SafeLearnPromotionState,
    cfg: &SafeLearnConfig,
) -> SafeLearnDecision {
    if cand.rejected_in_audit {
        state.audit_rejects = state.audit_rejects.saturating_add(1);
        if state.audit_rejects >= cfg.revoke_rejects {
            state.revoked = true;
            return SafeLearnDecision::RevokedByAudit;
        }
    }
    if state.revoked {
        return SafeLearnDecision::RevokedByAudit;
    }
    if cand.benign_mismatch {
        return SafeLearnDecision::RejectedBenignMismatch;
    }
    if contains_pii_or_airgap_violation(cand.raw_text) {
        return SafeLearnDecision::RejectedPiiOrAirGap;
    }
    if !cand.score.is_finite()
        || !cand.margin.is_finite()
        || cand.score < cfg.min_score
        || cand.margin < cfg.min_margin
    {
        return SafeLearnDecision::RejectedLowConfidence;
    }
    if !cand.session_id.trim().is_empty() {
        state.accepted_sessions.insert(cand.session_id.to_string());
    }
    if (state.accepted_sessions.len() as u32) >= cfg.promote_sessions {
        SafeLearnDecision::Promoted
    } else {
        SafeLearnDecision::StagedForSessionQuorum
    }
}

/// Converts a verified confusion / stale-prior event into a string-free `Gdr1Record` counterfactual shard.
pub fn recycle_confusion_to_gdr1(
    doc_id_hash: u64,
    y_crop_768: &[f32],
    pos_phrase_id: u32,
    hard_neg_phrase_ids: [u32; 4],
    neg_kinds: [NegKind; 4],
    role_kind: u8,
) -> anyhow::Result<Gdr1Record> {
    if y_crop_768.len() != FULL_DIM {
        anyhow::bail!(
            "recycle_confusion_to_gdr1 requires {FULL_DIM} floats, got {}",
            y_crop_768.len()
        );
    }
    let y_crop_768_bf16 = y_crop_768
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    Ok(Gdr1Record {
        doc_id_hash,
        crops: vec![Gdr1Crop {
            bbox_px: [0, 0, 0, 0],
            role_kind,
            y_crop_768_bf16,
            pos_phrase_id,
            hard_neg_phrase_ids,
            neg_kinds: [
                neg_kinds[0] as u8,
                neg_kinds[1] as u8,
                neg_kinds[2] as u8,
                neg_kinds[3] as u8,
            ],
        }],
    })
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrimCertificate {
    pub orphan_bpe_tokens: usize,
    pub schema_keys_preserved: bool,
    pub sample_lines: usize,
    pub baseline_tokens: usize,
    pub trimmed_tokens: usize,
    pub resplit_rate: f32,
    pub passed: bool,
}

/// Evaluates Merge-Closed vocabulary trim certificate requiring:
/// - 0 unreachable orphan BPE tokens,
/// - all structural schema keys preserved,
/// - >= 200 verification lines,
/// - real re-split overhead rate `<= 1.0%` (`0.01`).
pub fn evaluate_trim_certificate(
    orphan_bpe_tokens: usize,
    schema_keys_preserved: bool,
    baseline_tokens: usize,
    trimmed_tokens: usize,
    sample_lines: usize,
) -> TrimCertificate {
    let resplit_rate = if baseline_tokens == 0 {
        1.0
    } else {
        trimmed_tokens.saturating_sub(baseline_tokens) as f32 / (baseline_tokens as f32)
    };
    let passed = orphan_bpe_tokens == 0
        && schema_keys_preserved
        && sample_lines >= 200
        && baseline_tokens > 0
        && resplit_rate <= 0.01;
    TrimCertificate {
        orphan_bpe_tokens,
        schema_keys_preserved,
        sample_lines,
        baseline_tokens,
        trimmed_tokens,
        resplit_rate,
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triple_residual_blocks_blank_surge_and_triggers_logical_override() {
        let blur = DocTemporalResidualInput {
            ink_diff: 0.85,
            chroma_diff: 0.1,
            ast_diff: 0.0,
            blank_surge: true,
        };
        assert_eq!(doc_temporal_residual(&blur), 0.0);
        assert!(!should_logical_override(&blur, 0.25, 0.30));

        let edit = DocTemporalResidualInput {
            ink_diff: 0.15,
            chroma_diff: 0.72,
            ast_diff: 0.0,
            blank_surge: false,
        };
        assert!((doc_temporal_residual(&edit) - 0.72).abs() < 1e-6);
        assert!(should_logical_override(&edit, 0.09, 0.30));
        assert!(!should_logical_override(&edit, 0.05, 0.30));
        assert!((temporal_consistency_loss(1.0, &edit) - 0.28).abs() < 1e-6);
    }

    #[test]
    fn cord_and_causal_neg_filters_enforce_faithfulness() {
        assert!(!verify_cord_causal_faithfulness(&CordTraceCheck {
            m_disruption_flipped: true,
            x_masked_consistent: true,
            early_answer_fraction: 0.28,
        }));
        assert!(verify_cord_causal_faithfulness(&CordTraceCheck {
            m_disruption_flipped: true,
            x_masked_consistent: true,
            early_answer_fraction: 0.72,
        }));
        let ent = causal_neg_query_view_entropy(&[0.5, 0.5, 0.5, 0.5], 0.1);
        assert!((ent - 1.0).abs() < 1e-5);
        assert!(!is_valid_causal_neg(0.85, 0.83, 0.05, false));
        assert!(is_valid_causal_neg(0.85, 0.70, 0.05, false));
    }

    #[test]
    fn safe_learn_gates_and_trim_certificate_behave_strictly() {
        let cfg = SafeLearnConfig::default();
        let mut st = SafeLearnPromotionState::default();
        assert_eq!(
            check_safe_learn_gates(
                &SafeLearnCandidate {
                    session_id: "s1",
                    raw_text: "contact a@b.com",
                    score: 0.9,
                    margin: 0.2,
                    benign_mismatch: false,
                    rejected_in_audit: false,
                },
                &mut st,
                &cfg
            ),
            SafeLearnDecision::RejectedPiiOrAirGap
        );
        for sid in ["s1", "s2"] {
            assert_eq!(
                check_safe_learn_gates(
                    &SafeLearnCandidate {
                        session_id: sid,
                        raw_text: "clean phrase token",
                        score: 0.85,
                        margin: 0.15,
                        benign_mismatch: false,
                        rejected_in_audit: false,
                    },
                    &mut st,
                    &cfg
                ),
                SafeLearnDecision::StagedForSessionQuorum
            );
        }
        assert_eq!(
            check_safe_learn_gates(
                &SafeLearnCandidate {
                    session_id: "s3",
                    raw_text: "clean phrase token",
                    score: 0.85,
                    margin: 0.15,
                    benign_mismatch: false,
                    rejected_in_audit: false,
                },
                &mut st,
                &cfg
            ),
            SafeLearnDecision::Promoted
        );
        // 2 audit rejects revoke promotion permanently
        for sid in ["s4", "s5"] {
            let _ = check_safe_learn_gates(
                &SafeLearnCandidate {
                    session_id: sid,
                    raw_text: "clean phrase token",
                    score: 0.85,
                    margin: 0.15,
                    benign_mismatch: false,
                    rejected_in_audit: true,
                },
                &mut st,
                &cfg,
            );
        }
        assert!(st.revoked);

        let cert_ok = evaluate_trim_certificate(0, true, 1000, 1009, 200);
        assert!(cert_ok.passed && cert_ok.resplit_rate <= 0.01);
        let cert_bad = evaluate_trim_certificate(1, true, 1000, 1005, 200);
        assert!(!cert_bad.passed);
    }
}
