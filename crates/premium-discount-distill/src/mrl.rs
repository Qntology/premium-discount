//! F64 L2 normalization (`unit_64`) and Matryoshka Representation Learning (MRL) truncation
//! enforcing the `>= 256` preservation floor.

use anyhow::{bail, Result};

pub const FULL_DIM: usize = 768;
pub const MRL_MIN_DIM: usize = 256;
pub const FIXED_384_DIM: usize = 384;

/// Embedding model family distinguishing native Matryoshka spaces (`768d -> >=256d`)
/// from non-MRL fixed-dimension spaces (`384d`, truncation forbidden).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbedModelFamily {
    MrlNative768,
    Fixed384NonMrl,
}

/// Rejects `F16`/`float16` precision for models prone to activation overflow (e.g., EmbeddingGemma-2).
pub fn reject_f16_embedding_dtype(dtype_name: &str) -> Result<()> {
    let norm = dtype_name.trim().to_ascii_lowercase();
    if matches!(norm.as_str(), "f16" | "float16" | "half") {
        bail!("embedding dtype '{dtype_name}' is forbidden (use bf16 or f32)");
    }
    Ok(())
}

/// Normalizes `v` in place using F64 squared-norm accumulation (`unit_64`).
pub fn unit_64_inplace(v: &mut [f32]) {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 && norm.is_finite() {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x = ((*x as f64) * inv) as f32;
        }
    }
}

/// Returns an F64 L2-normalized copy of `v`.
pub fn unit_64(v: &[f32]) -> Vec<f32> {
    let mut out = v.to_vec();
    unit_64_inplace(&mut out);
    out
}

/// Truncates `v` to leading `target_dim` MRL dimensions and re-normalizes in F64 (`unit_64`).
/// Rejects `target_dim < MRL_MIN_DIM (256)` to prevent multimodal MRL cliff collapse.
pub fn truncate_mrl_unit_64(v: &[f32], target_dim: usize) -> Result<Vec<f32>> {
    if target_dim < MRL_MIN_DIM {
        bail!("target_dim {target_dim} is below MRL preservation floor {MRL_MIN_DIM}");
    }
    if target_dim > v.len() {
        bail!("target_dim {target_dim} exceeds embedding length {}", v.len());
    }
    Ok(unit_64(&v[..target_dim]))
}

/// Family-guarded MRL projection: forbids truncating non-MRL `384d` models (e.g. Granite-97M-R2).
pub fn truncate_mrl_checked(
    v: &[f32],
    target_dim: usize,
    family: EmbedModelFamily,
) -> Result<Vec<f32>> {
    match family {
        EmbedModelFamily::Fixed384NonMrl => {
            if v.len() != FIXED_384_DIM {
                bail!("Fixed384NonMrl expects {FIXED_384_DIM} dims, got {}", v.len());
            }
            if target_dim != FIXED_384_DIM {
                bail!(
                    "Fixed384NonMrl forbids MRL truncation from {FIXED_384_DIM} to {target_dim}"
                );
            }
            Ok(unit_64(v))
        }
        EmbedModelFamily::MrlNative768 => truncate_mrl_unit_64(v, target_dim),
    }
}
