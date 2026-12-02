//! F64 L2 normalization (`unit_64`) and Matryoshka Representation Learning (MRL) truncation
//! enforcing the `>= 256` preservation floor.

use anyhow::{bail, Result};

pub const FULL_DIM: usize = 768;
pub const MRL_MIN_DIM: usize = 256;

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
