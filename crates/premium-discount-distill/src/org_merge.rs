//! Shell-aware CoDe-KnOTS-OLoRA candidate merger.
//!
//! The implementation is intentionally dependency-free so the same offline merge
//! can run on a workstation or in a CI fixture. It separates a shared low-rank
//! component from department-specific components whose B bases are mutually
//! orthonormal. A norm gate rejects high-energy outliers before factorization.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraAdapter {
    pub name: String,
    pub out_dim: usize,
    pub rank: usize,
    pub in_dim: usize,
    /// Row-major `[out_dim, rank]`.
    pub b: Vec<f64>,
    /// Row-major `[rank, in_dim]`.
    pub a: Vec<f64>,
}

impl LoraAdapter {
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() || self.out_dim == 0 || self.in_dim == 0 || self.rank == 0 {
            return Err("adapter name/dimensions/rank are required".into());
        }
        if self.b.len() != self.out_dim * self.rank || self.a.len() != self.rank * self.in_dim {
            return Err(format!("adapter {} has inconsistent factor shapes", self.name));
        }
        Ok(())
    }

    pub fn delta(&self) -> Vec<f64> {
        matmul(&self.b, &self.a, self.out_dim, self.rank, self.in_dim)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrgMergeConfig {
    pub shared_rank: usize,
    pub expert_rank: usize,
    pub norm_ratio_max: f64,
}

impl Default for OrgMergeConfig {
    fn default() -> Self {
        Self {
            shared_rank: 8,
            expert_rank: 8,
            norm_ratio_max: 0.15,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergedOrg {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Row-major shared matrix.
    pub shared: Vec<f64>,
    pub experts: BTreeMap<String, LoraAdapter>,
    pub accepted: Vec<String>,
    pub rejected: Vec<String>,
}

impl MergedOrg {
    pub fn reconstruct(&self, name: &str) -> Option<Vec<f64>> {
        let expert = self.experts.get(name)?;
        let delta = expert.delta();
        Some(
            self.shared
                .iter()
                .zip(delta.iter())
                .map(|(s, d)| s + d)
                .collect(),
        )
    }
}

pub fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            if av == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i * n + j] += av * b[p * n + j];
            }
        }
    }
    out
}

pub fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = a[i * n + j];
        }
    }
    out
}

pub fn frobenius(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn jacobi_eigen_symmetric(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = matrix.to_vec();
    let mut vectors = vec![vec![0.0; n]; n];
    for (i, row) in vectors.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..(100 * n.max(1)) {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut largest = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > largest {
                    largest = v;
                    p = i;
                    q = j;
                }
            }
        }
        if largest < 1e-14 {
            break;
        }
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let theta = (aqq - app) / (2.0 * apq);
        let t = if theta >= 0.0 {
            1.0 / (theta + (theta * theta + 1.0).sqrt())
        } else {
            -1.0 / (-theta + (theta * theta + 1.0).sqrt())
        };
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for k in 0..n {
            if k == p || k == q {
                continue;
            }
            let akp = a[k * n + p];
            let akq = a[k * n + q];
            a[k * n + p] = c * akp - s * akq;
            a[p * n + k] = a[k * n + p];
            a[k * n + q] = s * akp + c * akq;
            a[q * n + k] = a[k * n + q];
        }
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;
        for row in &mut vectors {
            let vkp = row[p];
            let vkq = row[q];
            row[p] = c * vkp - s * vkq;
            row[q] = s * vkp + c * vkq;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let values = order.iter().map(|&i| a[i * n + i].max(0.0)).collect();
    let vectors = order
        .into_iter()
        .map(|i| {
            (0..n)
                .map(|r| vectors[r][i])
                .collect::<Vec<f64>>()
        })
        .collect();
    (values, vectors)
}

struct Svd {
    singular_values: Vec<f64>,
    /// Left singular vectors, each of length `m`.
    u: Vec<Vec<f64>>,
    /// Right singular vectors transposed: each row has length `n`.
    vt: Vec<Vec<f64>>,
}

fn svd(a: &[f64], m: usize, n: usize) -> Svd {
    if m <= n {
        let at = transpose(a, m, n);
        let aat = matmul(a, &at, m, n, m);
        let (eigenvalues, eigenvectors) = jacobi_eigen_symmetric(&aat, m);
        let mut singular_values = Vec::new();
        let mut u = Vec::new();
        let mut vt = Vec::new();
        for (sigma2, left) in eigenvalues.into_iter().zip(eigenvectors) {
            if sigma2 <= 1e-24 {
                continue;
            }
            let sigma = sigma2.sqrt();
            let mut right = vec![0.0; n];
            for j in 0..n {
                let mut acc = 0.0;
                for i in 0..m {
                    acc += left[i] * a[i * n + j];
                }
                right[j] = acc / sigma;
            }
            singular_values.push(sigma);
            u.push(left);
            vt.push(right);
        }
        Svd {
            singular_values,
            u,
            vt,
        }
    } else {
        let at = transpose(a, m, n);
        let ata = matmul(&at, a, n, m, n);
        let (eigenvalues, eigenvectors) = jacobi_eigen_symmetric(&ata, n);
        let mut singular_values = Vec::new();
        let mut u = Vec::new();
        let mut vt = Vec::new();
        for (sigma2, right) in eigenvalues.into_iter().zip(eigenvectors) {
            if sigma2 <= 1e-24 {
                continue;
            }
            let sigma = sigma2.sqrt();
            let mut left = vec![0.0; m];
            for i in 0..m {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += a[i * n + j] * right[j];
                }
                left[i] = acc / sigma;
            }
            singular_values.push(sigma);
            u.push(left);
            vt.push(right);
        }
        Svd {
            singular_values,
            u,
            vt,
        }
    }
}

fn project_complement(
    residual: &[f64],
    m: usize,
    n: usize,
    shared_u: &[Vec<f64>],
    shared_v: &[Vec<f64>],
) -> Vec<f64> {
    let mut tmp = residual.to_vec();
    for u in shared_u {
        let coeff = matmul(&transpose(u, m, 1), residual, 1, m, n);
        let proj = matmul(u, &coeff, m, 1, n);
        for (t, p) in tmp.iter_mut().zip(proj) {
            *t -= p;
        }
    }
    let mut out = tmp.clone();
    for v in shared_v {
        let coeff = matmul(&tmp, &transpose(v, n, 1), m, n, 1);
        let proj = matmul(&coeff, v, m, 1, n);
        for (o, p) in out.iter_mut().zip(proj) {
            *o -= p;
        }
    }
    out
}

fn orthonormalize_columns(
    candidate: &[f64],
    rows: usize,
    rank: usize,
    previous: &[Vec<f64>],
) -> Vec<f64> {
    let mut basis: Vec<Vec<f64>> = previous.to_vec();
    let mut out = vec![0.0; rows * rank];
    for col in 0..rank {
        let mut v: Vec<f64> = (0..rows).map(|r| candidate[r * rank + col]).collect();
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
        let mut norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < 1e-10 {
            // Deterministic completion with the first coordinate direction that
            // is not already in the span.
            for axis in 0..rows {
                v = vec![0.0; rows];
                v[axis] = 1.0;
                for b in &basis {
                    let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                    for (x, y) in v.iter_mut().zip(b) {
                        *x -= dot * y;
                    }
                }
                norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm >= 1e-10 {
                    break;
                }
            }
        }
        if norm < 1e-10 {
            continue;
        }
        for x in &mut v {
            *x /= norm;
        }
        for r in 0..rows {
            out[r * rank + col] = v[r];
        }
        basis.push(v);
    }
    out
}

pub fn merge_adapters(
    adapters: &[LoraAdapter],
    norm_ratios: &BTreeMap<String, f64>,
    config: &OrgMergeConfig,
) -> Result<MergedOrg, String> {
    if adapters.is_empty() {
        return Err("at least one adapter is required".into());
    }
    let out_dim = adapters[0].out_dim;
    let in_dim = adapters[0].in_dim;
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    let mut deltas: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for adapter in adapters {
        adapter.validate()?;
        if adapter.out_dim != out_dim || adapter.in_dim != in_dim {
            return Err("all adapters must share dimensions".into());
        }
        let ratio = norm_ratios.get(&adapter.name).copied().unwrap_or(f64::INFINITY);
        if !ratio.is_finite() || ratio > config.norm_ratio_max {
            rejected.push(adapter.name.clone());
            continue;
        }
        accepted.push(adapter.name.clone());
        deltas.insert(adapter.name.clone(), adapter.delta());
    }
    if accepted.is_empty() {
        return Err("all adapters failed the norm gate".into());
    }

    let mut mean = vec![0.0; out_dim * in_dim];
    for name in &accepted {
        for (m, d) in mean.iter_mut().zip(&deltas[name]) {
            *m += d / accepted.len() as f64;
        }
    }
    let mean_svd = svd(&mean, out_dim, in_dim);
    let shared_rank = config
        .shared_rank
        .min(mean_svd.singular_values.len())
        .min(out_dim)
        .min(in_dim);
    let shared_u = mean_svd.u[..shared_rank].to_vec();
    let shared_v = mean_svd.vt[..shared_rank].to_vec();
    let mut shared = vec![0.0; out_dim * in_dim];
    for i in 0..shared_rank {
        let sigma = mean_svd.singular_values[i];
        for r in 0..out_dim {
            for c in 0..in_dim {
                shared[r * in_dim + c] += sigma * shared_u[i][r] * shared_v[i][c];
            }
        }
    }

    let mut experts = BTreeMap::new();
    let mut previous_bases: Vec<Vec<f64>> = Vec::new();
    for name in &accepted {
        let residual = deltas[name]
            .iter()
            .zip(&shared)
            .map(|(d, s)| d - s)
            .collect::<Vec<_>>();
        let projected = project_complement(&residual, out_dim, in_dim, &shared_u, &shared_v);
        let projected_svd = svd(&projected, out_dim, in_dim);
        let rank = config
            .expert_rank
            .min(projected_svd.singular_values.len())
            .min(out_dim)
            .min(in_dim);
        let mut candidate = vec![0.0; out_dim * rank];
        for col in 0..rank {
            for r in 0..out_dim {
                candidate[r * rank + col] = projected_svd.u[col][r];
            }
        }
        let b = orthonormalize_columns(&candidate, out_dim, rank, &previous_bases);
        let mut a = vec![0.0; rank * in_dim];
        for col in 0..rank {
            let basis: Vec<f64> = (0..out_dim).map(|r| b[r * rank + col]).collect();
            previous_bases.push(basis);
        }
        for col in 0..rank {
            for c in 0..in_dim {
                let mut acc = 0.0;
                for r in 0..out_dim {
                    acc += b[r * rank + col] * projected[r * in_dim + c];
                }
                a[col * in_dim + c] = acc;
            }
        }
        experts.insert(
            name.clone(),
            LoraAdapter {
                name: name.clone(),
                out_dim,
                rank,
                in_dim,
                b,
                a,
            },
        );
    }

    Ok(MergedOrg {
        out_dim,
        in_dim,
        shared,
        experts,
        accepted,
        rejected,
    })
}

pub fn naive_average_error(adapters: &[LoraAdapter]) -> f64 {
    if adapters.is_empty() {
        return 0.0;
    }
    let dims = (adapters[0].out_dim, adapters[0].in_dim);
    let mut mean = vec![0.0; dims.0 * dims.1];
    for adapter in adapters {
        for (m, d) in mean.iter_mut().zip(adapter.delta()) {
            *m += d / adapters.len() as f64;
        }
    }
    adapters
        .iter()
        .map(|adapter| {
            let delta = adapter.delta();
            let err = frobenius(
                &mean
                    .iter()
                    .zip(&delta)
                    .map(|(m, d)| m - d)
                    .collect::<Vec<_>>(),
            );
            err / frobenius(&delta).max(1e-12)
        })
        .sum::<f64>()
        / adapters.len() as f64
}

pub fn merged_reconstruction_error(adapters: &[LoraAdapter], merged: &MergedOrg) -> f64 {
    let mut total = 0.0;
    let mut count = 0usize;
    for adapter in adapters {
        let Some(reconstructed) = merged.reconstruct(&adapter.name) else {
            continue;
        };
        let delta = adapter.delta();
        let err = frobenius(
            &reconstructed
                .iter()
                .zip(&delta)
                .map(|(r, d)| r - d)
                .collect::<Vec<_>>(),
        );
        total += err / frobenius(&delta).max(1e-12);
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        total / count as f64
    }
}

pub fn shared_only_error(adapters: &[LoraAdapter], merged: &MergedOrg) -> f64 {
    let mut total = 0.0;
    for adapter in adapters {
        let delta = adapter.delta();
        let err = frobenius(
            &merged
                .shared
                .iter()
                .zip(&delta)
                .map(|(s, d)| s - d)
                .collect::<Vec<_>>(),
        );
        total += err / frobenius(&delta).max(1e-12);
    }
    total / adapters.len().max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_adapter(name: &str, out: usize, rank: usize, input: usize, seed: usize) -> LoraAdapter {
        let mut b = vec![0.0; out * rank];
        let mut a = vec![0.0; rank * input];
        for i in 0..out {
            for r in 0..rank {
                b[i * rank + r] = ((i * 7 + r * 13 + seed) as f64 * 0.07).sin();
            }
        }
        for r in 0..rank {
            for j in 0..input {
                a[r * input + j] = ((r * 11 + j * 3 + seed) as f64 * 0.05).cos();
            }
        }
        LoraAdapter {
            name: name.into(),
            out_dim: out,
            rank,
            in_dim: input,
            b,
            a,
        }
    }

    #[test]
    fn code_knots_olora_beats_naive_average_and_shared_only() {
        let out = 12;
        let input = 10;
        let shared = synthetic_adapter("shared", out, 2, input, 1);
        let shared_delta = shared.delta();
        let mut adapters = Vec::new();
        for i in 0..4 {
            let mut specific = synthetic_adapter(&format!("dept{i}"), out, 1, input, 10 + i);
            // Use a different frequency for department-specific structure so it
            // is not already contained in the shared low-frequency subspace.
            for r in 0..out {
                specific.b[r] = (r as f64 * 0.13 + i as f64).cos();
            }
            for c in 0..input {
                specific.a[c] = (c as f64 * 0.17 + i as f64).sin();
            }
            let mut delta = shared_delta.clone();
            for (d, s) in delta.iter_mut().zip(specific.delta()) {
                *d += 0.35 * s;
            }
            // Re-factor the synthetic sum through its own SVD to keep the input a
            // valid low-rank adapter.
            let svd = svd(&delta, out, input);
            let rank = 3;
            let mut b = vec![0.0; out * rank];
            let mut a = vec![0.0; rank * input];
            for r in 0..rank {
                for i in 0..out {
                    b[i * rank + r] = svd.u[r][i] * svd.singular_values[r].sqrt();
                }
                for j in 0..input {
                    a[r * input + j] = svd.vt[r][j] * svd.singular_values[r].sqrt();
                }
            }
            specific = LoraAdapter {
                name: format!("dept{i}"),
                out_dim: out,
                rank,
                in_dim: input,
                b,
                a,
            };
            adapters.push(specific);
        }
        let ratios = adapters
            .iter()
            .map(|a| (a.name.clone(), 0.1))
            .collect::<BTreeMap<_, _>>();
        let merged = merge_adapters(
            &adapters,
            &ratios,
            &OrgMergeConfig {
                shared_rank: 2,
                expert_rank: 2,
                norm_ratio_max: 0.15,
            },
        )
        .unwrap();
        let merged_err = merged_reconstruction_error(&adapters, &merged);
        let naive_err = naive_average_error(&adapters);
        let shared_err = shared_only_error(&adapters, &merged);
        assert!(merged_err < naive_err, "merged={merged_err} naive={naive_err}");
        assert!(merged_err < shared_err, "merged={merged_err} shared={shared_err}");
        assert_eq!(merged.accepted.len(), 4);
        assert!(merged.rejected.is_empty());
    }

    #[test]
    fn norm_gate_rejects_outliers_and_expert_bases_are_orthogonal() {
        let adapters = (0..4)
            .map(|i| synthetic_adapter(&format!("d{i}"), 10, 2, 8, i + 2))
            .collect::<Vec<_>>();
        let mut ratios = adapters
            .iter()
            .map(|a| (a.name.clone(), 0.1))
            .collect::<BTreeMap<_, _>>();
        ratios.insert("d3".into(), 0.16);
        let merged = merge_adapters(
            &adapters,
            &ratios,
            &OrgMergeConfig {
                shared_rank: 1,
                expert_rank: 2,
                norm_ratio_max: 0.15,
            },
        )
        .unwrap();
        assert_eq!(merged.rejected, vec!["d3"]);
        let names = merged.experts.keys().cloned().collect::<Vec<_>>();
        for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let bi = &merged.experts[&names[i]];
                let bj = &merged.experts[&names[j]];
                for ci in 0..bi.rank {
                    for cj in 0..bj.rank {
                        let mut dot = 0.0;
                        for r in 0..bi.out_dim {
                            dot += bi.b[r * bi.rank + ci] * bj.b[r * bj.rank + cj];
                        }
                        assert!(dot.abs() < 1e-9, "{} {} dot={dot}", names[i], names[j]);
                    }
                }
            }
        }
    }

    #[test]
    fn svd_reconstructs_small_matrix() {
        let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let decomp = svd(&a, 2, 3);
        let mut rebuilt = vec![0.0; 6];
        for i in 0..decomp.singular_values.len() {
            for r in 0..2 {
                for c in 0..3 {
                    rebuilt[r * 3 + c] += decomp.singular_values[i]
                        * decomp.u[i][r]
                        * decomp.vt[i][c];
                }
            }
        }
        for (x, y) in a.iter().zip(&rebuilt) {
            assert!((x - y).abs() < 1e-9, "{a:?} vs {rebuilt:?}");
        }
    }
}