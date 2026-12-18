//! Nested block-orthogonal Procrustes alignment for zero-backfill MRL upgrades.
//!
//! The implementation uses an FP64 Newton-Schulz polar iteration, avoiding a BLAS/LAPACK
//! dependency in Tier 0. It is intended for offline folding; runtime inference only sees
//! the already-folded F32/Q8_0 matrix.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockRotation {
    pub dims: Vec<usize>,
    /// Row-major orthogonal blocks, one per MRL shell.
    pub blocks: Vec<Vec<f64>>,
}

impl BlockRotation {
    pub fn identity(dims: &[usize]) -> Self {
        let blocks = dims
            .iter()
            .map(|&d| {
                let mut m = vec![0.0; d * d];
                for i in 0..d {
                    m[i * d + i] = 1.0;
                }
                m
            })
            .collect();
        Self {
            dims: dims.to_vec(),
            blocks,
        }
    }

    pub fn total_dim(&self) -> usize {
        self.dims.iter().sum()
    }

    pub fn apply(&self, rows: &[f32]) -> Vec<f32> {
        let total = self.total_dim();
        assert_eq!(rows.len() % total, 0, "row width must match rotation");
        let mut out = vec![0.0f32; rows.len()];
        for (row_index, row) in rows.chunks_exact(total).enumerate() {
            let mut offset = 0;
            for (&dim, block) in self.dims.iter().zip(&self.blocks) {
                for r in 0..dim {
                    let mut acc = 0.0f64;
                    for c in 0..dim {
                        acc += row[offset + c] as f64 * block[c * dim + r];
                    }
                    out[row_index * total + offset + r] = acc as f32;
                }
                offset += dim;
            }
        }
        out
    }

    /// FP64 form used by the offline folding audit and its prefix-norm contract.
    pub fn apply_f64(&self, rows: &[f64]) -> Vec<f64> {
        let total = self.total_dim();
        assert_eq!(rows.len() % total, 0, "row width must match rotation");
        let mut out = vec![0.0f64; rows.len()];
        for (row_index, row) in rows.chunks_exact(total).enumerate() {
            let mut offset = 0;
            for (&dim, block) in self.dims.iter().zip(&self.blocks) {
                for r in 0..dim {
                    let mut acc = 0.0f64;
                    for c in 0..dim {
                        acc += row[offset + c] * block[c * dim + r];
                    }
                    out[row_index * total + offset + r] = acc;
                }
                offset += dim;
            }
        }
        out
    }

    /// Sparse FP64 application for block-diagonal rotations with many zero entries.
    /// It is mathematically identical to [`Self::apply_f64`] and is used by the
    /// full-shell, multi-generation contract fixture.
    pub fn apply_f64_nonzero(&self, rows: &[f64]) -> Vec<f64> {
        let total = self.total_dim();
        assert_eq!(rows.len() % total, 0, "row width must match rotation");
        let sparse: Vec<Vec<(usize, f64)>> = self
            .blocks
            .iter()
            .map(|block| {
                block
                    .iter()
                    .enumerate()
                    .filter_map(|(flat, &value)| (value != 0.0).then_some((flat, value)))
                    .collect()
            })
            .collect();
        let mut out = vec![0.0f64; rows.len()];
        for (row_index, row) in rows.chunks_exact(total).enumerate() {
            let mut offset = 0;
            for (&dim, entries) in self.dims.iter().zip(&sparse) {
                for &(flat, value) in entries {
                    let r = flat / dim;
                    let c = flat % dim;
                    out[row_index * total + offset + r] += row[offset + c] * value;
                }
                offset += dim;
            }
        }
        out
    }

    /// Folds a row-major `[out_dim, in_dim]` linear map so `W x` becomes `R^T W x`.
    pub fn fold_linear(&self, weight: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert_eq!(out_dim, self.total_dim());
        let mut out = vec![0.0f32; weight.len()];
        let mut row_offset = 0;
        for (&dim, block) in self.dims.iter().zip(&self.blocks) {
            for o in 0..dim {
                for i in 0..in_dim {
                    let mut acc = 0.0f64;
                    for k in 0..dim {
                        // R^T[o, k] = R[k, o]
                        acc += block[k * dim + o] as f64
                            * weight[(row_offset + k) * in_dim + i] as f64;
                    }
                    out[(row_offset + o) * in_dim + i] = acc as f32;
                }
            }
            row_offset += dim;
        }
        out
    }
}

fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += aik * b[k * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = a[i * n + j];
        }
    }
    out
}

fn determinant(mut a: Vec<f64>, n: usize) -> f64 {
    let mut det = 1.0;
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
            .unwrap();
        if a[pivot * n + col].abs() < 1e-18 {
            return 0.0;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            det = -det;
        }
        let diag = a[col * n + col];
        det *= diag;
        for row in col + 1..n {
            let factor = a[row * n + col] / diag;
            for k in col + 1..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
        }
    }
    det
}

/// Polar factor `U V^T` of a square matrix via Newton-Schulz iteration.
pub fn polar_orthogonal(matrix: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(matrix.len(), n * n);
    let fro = matrix.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-18);
    let mut x: Vec<f64> = matrix.iter().map(|&v| v / fro).collect();
    let mut identity = vec![0.0f64; n * n];
    for i in 0..n {
        identity[i * n + i] = 1.0;
    }
    for _ in 0..12 {
        let xt = transpose(&x, n);
        let xtx = matmul(&xt, &x, n);
        let mut correction = identity.clone();
        for i in 0..n * n {
            correction[i] = 3.0 * identity[i] - xtx[i];
        }
        let next = matmul(&x, &correction, n);
        x = next.into_iter().map(|v| 0.5 * v).collect();
    }
    // det(UV^T) = -1 means a reflection; flip the last column to land in SO(d).
    if determinant(x.clone(), n) < 0.0 {
        for r in 0..n {
            x[r * n + (n - 1)] = -x[r * n + (n - 1)];
        }
    }
    x
}

pub fn fit_block_procrustes(
    reference_rows: &[f32],
    candidate_rows: &[f32],
    row_width: usize,
    dims: &[usize],
    ridge: f64,
) -> BlockRotation {
    assert_eq!(dims.iter().sum::<usize>(), row_width);
    assert_eq!(reference_rows.len(), candidate_rows.len());
    assert_eq!(reference_rows.len() % row_width, 0);
    let n_rows = reference_rows.len() / row_width;
    let mut blocks = Vec::with_capacity(dims.len());
    let mut offset = 0;
    for &dim in dims {
        let mut cross = vec![0.0f64; dim * dim];
        for r in 0..n_rows {
            let base = r * row_width + offset;
            for i in 0..dim {
                let c = candidate_rows[base + i] as f64;
                for j in 0..dim {
                    cross[i * dim + j] += c * reference_rows[base + j] as f64;
                }
            }
        }
        for i in 0..dim {
            cross[i * dim + i] += ridge;
        }
        blocks.push(polar_orthogonal(&cross, dim));
        offset += dim;
    }
    BlockRotation {
        dims: dims.to_vec(),
        blocks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation(dim: usize, angle: f64) -> Vec<f64> {
        let mut r = vec![0.0; dim * dim];
        for i in 0..dim {
            r[i * dim + i] = 1.0;
        }
        r[0] = angle.cos();
        r[1] = -angle.sin();
        r[dim] = angle.sin();
        r[dim + 1] = angle.cos();
        r
    }

    #[test]
    fn block_procrustes_recovers_rotated_prefixes_without_cross_shell_leakage() {
        let dims = [8usize, 16, 24];
        let total: usize = dims.iter().sum();
        let n = 128;
        let mut reference = vec![0.0f32; n * total];
        for r in 0..n {
            for c in 0..total {
                reference[r * total + c] = ((r * 17 + c * 13) as f32 * 0.01).sin();
            }
        }
        let truth = BlockRotation {
            dims: dims.to_vec(),
            blocks: dims.iter().map(|&d| rotation(d, 0.31)).collect(),
        };
        let mut candidate = vec![0.0f32; reference.len()];
        for r in 0..n {
            let row = &reference[r * total..(r + 1) * total];
            let rotated = truth.apply(row);
            candidate[r * total..(r + 1) * total].copy_from_slice(&rotated);
        }
        let fitted = fit_block_procrustes(&reference, &candidate, total, &dims, 1e-8);
        let restored = fitted.apply(&candidate);
        for r in 0..n {
            for c in 0..total {
                let a = reference[r * total + c];
                let b = restored[r * total + c];
                assert!((a - b).abs() < 2e-3, "row={r} col={c} a={a} b={b}");
            }
        }
        // A dense rotation would mix shell 0 into shell 1; block rotation must not.
        let mut shell = vec![0.0f32; total];
        shell[0] = 1.0;
        let rotated = fitted.apply(&shell);
        assert!(rotated[dims[0]..].iter().all(|&x| x.abs() < 1e-6));
    }

    #[test]
    fn fp64_prefix_norms_are_preserved_by_block_rotation() {
        let dims = [8usize, 16, 24];
        let total: usize = dims.iter().sum();
        let truth = BlockRotation {
            dims: dims.to_vec(),
            blocks: dims.iter().map(|&d| rotation(d, 0.31)).collect(),
        };
        let rows: Vec<f64> = (0..total).map(|i| (i as f64 * 0.17).sin()).collect();
        let rotated = truth.apply_f64(&rows);
        for prefix in [8usize, 24, 48] {
            let before = rows[..prefix].iter().map(|x| x * x).sum::<f64>().sqrt();
            let after = rotated[..prefix].iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(
                (before - after).abs() < 1e-12,
                "prefix={prefix} {before} {after}"
            );
        }
    }

    #[test]
    fn full_shell_15_generation_prefix_and_recall_fixture() {
        let dims = [64usize, 192, 512];
        let total: usize = dims.iter().sum();
        let rows_count = 600usize;
        let mut gallery = vec![0.0f64; rows_count * total];
        for r in 0..rows_count {
            for c in 0..total {
                gallery[r * total + c] = (((r * 17 + c * 13) % 101) as f64 / 50.0) - 1.0;
            }
        }
        let truth = BlockRotation {
            dims: dims.to_vec(),
            blocks: dims.iter().map(|&d| rotation(d, 0.31)).collect(),
        };
        let inverse = BlockRotation {
            dims: dims.to_vec(),
            blocks: dims.iter().map(|&d| rotation(d, -0.31)).collect(),
        };
        let mut rotated = gallery.clone();
        let query_count = 16usize;
        for generation in 1..=15usize {
            rotated = truth.apply_f64_nonzero(&rotated);
            for r in 0..rows_count {
                let source = &gallery[r * total..(r + 1) * total];
                let current = &rotated[r * total..(r + 1) * total];
                for prefix in [64usize, 256, 768] {
                    let before = source[..prefix].iter().map(|x| x * x).sum::<f64>().sqrt();
                    let after = current[..prefix].iter().map(|x| x * x).sum::<f64>().sqrt();
                    assert!((before - after).abs() < 1e-12);
                }
            }

            // A fixed Gen-1 gallery is queried by the folded vectors. Folding is
            // the inverse block rotation; retrieval must remain exact.
            let mut aligned = rotated.clone();
            for _ in 0..generation {
                aligned = inverse.apply_f64_nonzero(&aligned);
            }
            for qi in 0..query_count {
                let q = &aligned[qi * total..(qi + 1) * total];
                let mut best = 0usize;
                let mut best_score = f64::NEG_INFINITY;
                for (gi, g) in gallery.chunks_exact(total).enumerate() {
                    let score = q.iter().zip(g).map(|(a, b)| a * b).sum::<f64>();
                    if score > best_score {
                        best_score = score;
                        best = gi;
                    }
                }
                assert_eq!(best, qi, "generation={generation} query={qi}");
            }
        }
    }

    #[test]
    fn folded_linear_matches_explicit_rotation() {
        let dims = [4usize, 4];
        let rot = BlockRotation {
            dims: dims.to_vec(),
            blocks: dims.iter().map(|&d| rotation(d, 0.2)).collect(),
        };
        let weight: Vec<f32> = (0..64).map(|i| i as f32 * 0.01).collect();
        let folded = rot.fold_linear(&weight, 8, 8);
        let x: Vec<f32> = (0..8).map(|i| i as f32 * 0.1).collect();
        let explicit = {
            let mut y = vec![0.0f32; 8];
            for o in 0..8 {
                for i in 0..8 {
                    y[o] += weight[o * 8 + i] * x[i];
                }
            }
            rot.apply(&y)
        };
        let mut via_fold = vec![0.0f32; 8];
        for o in 0..8 {
            for i in 0..8 {
                via_fold[o] += folded[o * 8 + i] * x[i];
            }
        }
        for i in 0..8 {
            assert!(
                (explicit[i] - via_fold[i]).abs() < 1e-4,
                "{explicit:?} vs {via_fold:?}"
            );
        }
    }
}
