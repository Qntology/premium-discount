//! Dual-backbone (768d EmbeddingGemma / 384d Granite) MRL slicing, F64
//! re-normalization, and 36-byte Unit-RMS `Q8M1` blocks.
//!
//! Also contains the lexicon-aware output-vocabulary plan used by the local
//! Qwen draft path: PD-Verdict `grade == +2` tokens are inserted after the
//! required core and before page/frequency-fill tokens.

use std::collections::BTreeSet;

use anyhow::{bail, ensure, Result};
use half::f16;
use sha2::{Digest, Sha256};

pub const Q8M1_BLOCK_DIM: usize = 32;
pub const Q8M1_BLOCK_BYTES: usize = 36; // scale_f16 (2) + unit_rms_f16 (2) + qs[32]

/// One Unit-RMS Q8_0 block (36 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8m1Block36 {
    pub scale_bits: u16,
    pub rms_bits: u16,
    pub qs: [i8; Q8M1_BLOCK_DIM],
}

const _: () = assert!(core::mem::size_of::<Q8m1Block36>() == Q8M1_BLOCK_BYTES);

impl Q8m1Block36 {
    pub fn to_le_bytes(&self) -> [u8; Q8M1_BLOCK_BYTES] {
        let mut out = [0u8; Q8M1_BLOCK_BYTES];
        out[0..2].copy_from_slice(&self.scale_bits.to_le_bytes());
        out[2..4].copy_from_slice(&self.rms_bits.to_le_bytes());
        for (i, &q) in self.qs.iter().enumerate() {
            out[4 + i] = q as u8;
        }
        out
    }

    pub fn from_le_bytes(buf: &[u8; Q8M1_BLOCK_BYTES]) -> Self {
        let scale_bits = u16::from_le_bytes([buf[0], buf[1]]);
        let rms_bits = u16::from_le_bytes([buf[2], buf[3]]);
        let mut qs = [0i8; Q8M1_BLOCK_DIM];
        for i in 0..Q8M1_BLOCK_DIM {
            qs[i] = buf[4 + i] as i8;
        }
        Self {
            scale_bits,
            rms_bits,
            qs,
        }
    }
}

/// Truncates a 768d/384d source vector to a multiple-of-64 MRL prefix, L2
/// normalizes with F64 accumulation, and serializes to Q8M1 blocks.
pub fn encode_mrl_q8m1_unit64(raw: &[f32], target_dim: usize) -> Result<Vec<u8>> {
    ensure!(
        target_dim >= 256 && target_dim % 64 == 0,
        "MRL unit_64 violation: target_dim ({target_dim}) must be >= 256 and a multiple of 64"
    );
    ensure!(
        raw.len() >= target_dim,
        "Input embedding dim ({}) is smaller than target MRL dim ({target_dim})",
        raw.len()
    );

    let slice = &raw[..target_dim];
    let norm_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
    if norm_sq <= 1e-24 || !norm_sq.is_finite() {
        bail!("NormWatchdog rejection: degenerate or non-finite embedding norm");
    }
    let inv_norm = 1.0 / norm_sq.sqrt();

    let n_blocks = target_dim / Q8M1_BLOCK_DIM;
    let mut out = Vec::with_capacity(n_blocks * Q8M1_BLOCK_BYTES);

    for b in 0..n_blocks {
        let start = b * Q8M1_BLOCK_DIM;
        let mut unit_block = [0.0f64; Q8M1_BLOCK_DIM];
        let mut max_abs = 0.0f64;
        let mut sum_sq = 0.0f64;

        for i in 0..Q8M1_BLOCK_DIM {
            let v = (slice[start + i] as f64) * inv_norm;
            unit_block[i] = v;
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            sum_sq += v * v;
        }

        let rms = (sum_sq / (Q8M1_BLOCK_DIM as f64)).sqrt();
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };

        let mut qs = [0i8; Q8M1_BLOCK_DIM];
        for i in 0..Q8M1_BLOCK_DIM {
            qs[i] = (unit_block[i] * inv_scale).round().clamp(-127.0, 127.0) as i8;
        }

        let blk = Q8m1Block36 {
            scale_bits: f16::from_f64(scale).to_bits(),
            rms_bits: f16::from_f64(rms).to_bits(),
            qs,
        };
        out.extend_from_slice(&blk.to_le_bytes());
    }

    Ok(out)
}

/// Decodes Q8M1 blocks back to F32 for verification/tools.
pub fn decode_q8m1_f32(q8m1_bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        q8m1_bytes.len() % Q8M1_BLOCK_BYTES == 0,
        "Invalid Q8M1 byte length {}",
        q8m1_bytes.len()
    );
    let n_blocks = q8m1_bytes.len() / Q8M1_BLOCK_BYTES;
    let mut out = Vec::with_capacity(n_blocks * Q8M1_BLOCK_DIM);
    for b in 0..n_blocks {
        let off = b * Q8M1_BLOCK_BYTES;
        let buf: &[u8; Q8M1_BLOCK_BYTES] = q8m1_bytes[off..off + Q8M1_BLOCK_BYTES]
            .try_into()
            .expect("exact 36-byte chunk");
        let blk = Q8m1Block36::from_le_bytes(buf);
        let scale = f16::from_bits(blk.scale_bits).to_f32();
        for &q in &blk.qs {
            out.push(q as f32 * scale);
        }
    }
    Ok(out)
}

/// Fused dequantize-dot kernel: Q8M1 payload against an F32 unit query.
pub fn dot_q8m1_f32(q8m1_bytes: &[u8], query_unit: &[f32]) -> Result<f32> {
    ensure!(
        q8m1_bytes.len() % Q8M1_BLOCK_BYTES == 0,
        "Invalid Q8M1 byte length {}",
        q8m1_bytes.len()
    );
    let n_blocks = q8m1_bytes.len() / Q8M1_BLOCK_BYTES;
    ensure!(
        query_unit.len() >= n_blocks * Q8M1_BLOCK_DIM,
        "Query dim smaller than Q8M1 vector dim"
    );

    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let off = b * Q8M1_BLOCK_BYTES;
        let buf: &[u8; Q8M1_BLOCK_BYTES] = q8m1_bytes[off..off + Q8M1_BLOCK_BYTES]
            .try_into()
            .expect("exact 36-byte chunk");
        let blk = Q8m1Block36::from_le_bytes(buf);
        let scale = f16::from_bits(blk.scale_bits).to_f32();
        let q_base = b * Q8M1_BLOCK_DIM;

        let mut block_sum = 0.0f32;
        for i in 0..Q8M1_BLOCK_DIM {
            block_sum += (blk.qs[i] as f32) * query_unit[q_base + i];
        }
        acc += scale * block_sum;
    }
    Ok(acc)
}

/// Dynamic-lexicon-aware output vocabulary plan (64-row alignment).
#[derive(Debug, Clone)]
pub struct OverlayAwareVocabPlan {
    /// Common core: ASCII, byte fallback, JSON/structure, static L0 tokens.
    pub required: Vec<u32>,
    /// Frequency-fill tokens used after protected and page tokens.
    pub fill: Vec<u32>,
    /// Maximum output rows (must itself be a multiple of 64).
    pub size: usize,
}

impl OverlayAwareVocabPlan {
    pub fn new(required: Vec<u32>, fill: Vec<u32>, size: usize) -> Result<Self> {
        ensure!(
            size >= 64 && size % 64 == 0,
            "VocabPlan size ({size}) must be a multiple of 64"
        );
        ensure!(
            required.len() <= size,
            "required tokens ({}) exceed target VocabPlan size ({size})",
            required.len()
        );
        Ok(Self {
            required,
            fill,
            size,
        })
    }

    /// Priority: required -> promoted lexicon -> page -> frequency fill.
    ///
    /// This is the infallible convenience wrapper for callers that maintain a
    /// sufficiently large `fill` pool (the normal `plan_vocab` invariant). Use
    /// [`Self::try_ids_for_with_overlay`] when the pool can be sparse.
    pub fn ids_for_with_overlay(
        &self,
        promoted_lexicon_ids: &[u32],
        page_ids: &[u32],
    ) -> (Vec<u32>, [u8; 32]) {
        self.try_ids_for_with_overlay(promoted_lexicon_ids, page_ids)
            .expect("overlay vocab plan cannot satisfy 64-row alignment")
    }

    /// Fallible form of [`Self::ids_for_with_overlay`]. Protected tokens are
    /// never dropped merely to reach alignment.
    pub fn try_ids_for_with_overlay(
        &self,
        promoted_lexicon_ids: &[u32],
        page_ids: &[u32],
    ) -> Result<(Vec<u32>, [u8; 32])> {
        build_overlay_vocab_ids(
            &self.required,
            &self.fill,
            self.size,
            promoted_lexicon_ids,
            page_ids,
        )
    }
}

/// Borrowed-slice form of the overlay vocab planner, suitable for the large
/// `plan_vocab` fill pool without cloning it per draft request.
pub fn build_overlay_vocab_ids(
    required: &[u32],
    fill: &[u32],
    size: usize,
    promoted_lexicon_ids: &[u32],
    page_ids: &[u32],
) -> Result<(Vec<u32>, [u8; 32])> {
    ensure!(
        size >= 64 && size % 64 == 0,
        "VocabPlan size ({size}) must be a multiple of 64"
    );
    ensure!(
        required.len() <= size,
        "required tokens ({}) exceed VocabPlan size ({size})",
        required.len()
    );

    let mut protected: BTreeSet<u32> = required.iter().copied().collect();
    for &id in promoted_lexicon_ids {
        if protected.len() >= size {
            break;
        }
        protected.insert(id);
    }
    ensure!(
        protected.len() <= size,
        "required + promoted lexicon tokens ({}) exceed VocabPlan size ({size})",
        protected.len()
    );

    let mut optional: Vec<u32> = Vec::new();
    let mut seen = protected.clone();
    for &id in page_ids.iter().chain(fill.iter()) {
        if seen.insert(id) {
            optional.push(id);
        }
    }

    let total = protected.len() + optional.len();
    let target = if total >= size {
        size
    } else {
        let aligned = (total / 64) * 64;
        if aligned >= protected.len() {
            aligned
        } else {
            let needed = protected.len().div_ceil(64) * 64;
            ensure!(
                needed <= size && needed <= total,
                "cannot align VocabPlan without dropping protected tokens (protected={}, total={}, size={})",
                protected.len(),
                total,
                size
            );
            needed
        }
    };

    let optional_needed = target.saturating_sub(protected.len());
    ensure!(
        optional_needed <= optional.len(),
        "insufficient fill tokens for VocabPlan target {target}"
    );

    let mut set = protected;
    set.extend(optional.into_iter().take(optional_needed));
    let ids: Vec<u32> = set.into_iter().collect();
    ensure!(
        ids.len() == target && ids.len() % 64 == 0,
        "internal VocabPlan alignment failure"
    );

    let mut hasher = Sha256::new();
    for &id in &ids {
        hasher.update(id.to_le_bytes());
    }
    let audit_sha256: [u8; 32] = hasher.finalize().into();
    Ok((ids, audit_sha256))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g768_slices_cleanly_to_256d_q8m1_288_bytes() {
        let raw_768: Vec<f32> = (0..768).map(|i| ((i as f32) * 0.031).sin()).collect();
        let encoded = encode_mrl_q8m1_unit64(&raw_768, 256).unwrap();
        assert_eq!(encoded.len(), 8 * 36);
        assert_eq!(encoded.len(), 288);

        let norm = raw_768[..256]
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let query: Vec<f32> = raw_768[..256].iter().map(|x| *x / norm).collect();
        let sim = dot_q8m1_f32(&encoded, &query).unwrap();
        assert!(sim > 0.999, "expected >0.999 self cosine, got {sim}");
    }

    #[test]
    fn g384_can_emit_384d_q8m1_432_bytes() {
        let raw_384: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.017).cos()).collect();
        let encoded = encode_mrl_q8m1_unit64(&raw_384, 384).unwrap();
        assert_eq!(encoded.len(), 12 * 36);
        assert_eq!(encoded.len(), 432);
        let decoded = decode_q8m1_f32(&encoded).unwrap();
        assert_eq!(decoded.len(), 384);
    }

    #[test]
    fn vocab_plan_prioritizes_promoted_lexicon_tokens_within_64_multiple() {
        let req: Vec<u32> = (0..60).collect();
        let fill: Vec<u32> = (1000..1200).collect();
        let plan = OverlayAwareVocabPlan::new(req, fill, 128).unwrap();
        let lexicon_tokens = vec![90_001, 90_002, 90_003];
        let page_tokens: Vec<u32> = (500..600).collect();

        let (kept, audit) = plan.ids_for_with_overlay(&lexicon_tokens, &page_tokens);
        assert_eq!(kept.len(), 128);
        assert_eq!(kept.len() % 64, 0);
        assert!(kept.contains(&90_001) && kept.contains(&90_002) && kept.contains(&90_003));
        assert_ne!(audit, [0u8; 32]);
    }

    #[test]
    fn sparse_fill_never_drops_required_or_promoted_tokens() {
        let req: Vec<u32> = (0..60).collect();
        let plan = OverlayAwareVocabPlan::new(req, vec![1000, 1001, 1002, 1003], 128).unwrap();
        let promoted = vec![90_001, 90_002];
        let (kept, _) = plan.ids_for_with_overlay(&promoted, &[2000]);
        assert_eq!(kept.len() % 64, 0);
        assert!(kept.contains(&90_001) && kept.contains(&90_002));
        for id in 0..60 {
            assert!(kept.contains(&id));
        }
    }
}
