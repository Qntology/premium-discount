// premium-discount/crates/premium-discount-distill/src/org_merge.rs
//! Shell-aware CoDe-KnOTS-OLoRA & Total-Eligible-ESS Subspace KnOTS-TIES candidate merger.
//!
//! Dependency-free and deterministic (`wasm32-unknown-unknown` clean). Separates a
//! quorum-verified shared low-rank backbone from squad-private and quarantined-clique
//! components whose `B` bases are mutually orthonormal via Double Modified Gram-Schmidt,
//! with permanent Slot 1 priority for Quota D (`0x0003`) accessibility lanes.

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
            return Err(format!(
                "adapter {} has inconsistent factor shapes",
                self.name
            ));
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
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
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
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]).then_with(|| i.cmp(&j)));
    let values = order.iter().map(|&i| a[i * n + i].max(0.0)).collect();
    let vectors = order
        .into_iter()
        .map(|i| (0..n).map(|r| vectors[r][i]).collect::<Vec<f64>>())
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
            for axis in 0..rows {
                v = vec![0.0; rows];
                v[axis] = 1.0;
                for _ in 0..2 {
                    for b in &basis {
                        let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                        for (x, y) in v.iter_mut().zip(b) {
                            *x -= dot * y;
                        }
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
        let ratio = norm_ratios
            .get(&adapter.name)
            .copied()
            .unwrap_or(f64::INFINITY);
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

// ── Total-Eligible-ESS Subspace KnOTS-TIES & Multi-Epoch Rank Reclamation ────

/// Accessibility protection trait bits (`Quota D`: blind screen-reader & assistive lane).
pub const PROTECTED_ACCESSIBLE_TRAITS: u16 = 0x0003;

/// Adapter candidate paired with its behavioral correlation clique and decorrelated Ising ESS weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssAdapterCandidate {
    pub adapter: LoraAdapter,
    /// Same account-lineage bucket or behavioral correlation (`rho >= 0.85`) cluster ID.
    pub clique_id: String,
    /// Decorrelated effective sample weight produced by `ising_saturated_ess_and_weights`.
    pub ess_weight: f64,
    pub traits_mask: u16,
}

/// ESS-quorum & sign-consensus organization merge configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssGuardedMergeConfig {
    pub base: OrgMergeConfig,
    /// Minimum clique-summed Ising ESS required for shared-shell voting rights.
    pub min_shared_clique_ess: f64,
    /// Minimum ESS-weighted sign-consensus ratio over `total_eligible_ess`.
    pub min_shared_sign_consensus: f64,
    /// Hard budget cap over `shared_rank + sum(active expert ranks)`.
    pub max_total_rank: usize,
    /// Reference base weight Frobenius norm used for `norm_ratio` and Koopman clamping.
    pub base_weight_norm: f64,
}

impl Default for EssGuardedMergeConfig {
    fn default() -> Self {
        Self {
            base: OrgMergeConfig {
                shared_rank: 2,
                expert_rank: 2,
                norm_ratio_max: 0.15,
            },
            min_shared_clique_ess: 2.0,
            min_shared_sign_consensus: 0.67,
            max_total_rank: 8,
            base_weight_norm: 10.0,
        }
    }
}

/// Subspace KnOTS-TIES trimming and Koopman spectral clamp options (Python parity with `ess_guarded_knots_ties.py`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SubspaceKnotsMergeOptions {
    /// Quantile threshold `[0.0, 1.0)` applied over the noise-floored `out_dim * in_dim` coupling matrix.
    pub singular_trim_quantile: f64,
    /// Maximum spectral / row-norm ratio relative to `base_weight_norm` (`<= 0.98`).
    pub koopman_bound: f64,
}

impl Default for SubspaceKnotsMergeOptions {
    fn default() -> Self {
        Self {
            singular_trim_quantile: 0.50,
            koopman_bound: 0.98,
        }
    }
}

/// Extended ESS-guarded merge output with orthogonality diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssGuardedMergedOrg {
    pub merged: MergedOrg,
    pub shared_voter_cliques: Vec<String>,
    pub quarantined_cliques: Vec<String>,
    /// Maximum deviation `max |Q^T Q - I|` over combined basis `Q = [U_shared, B_1, ..., B_m]`.
    pub max_orthogonality_error: f64,
    pub used_total_rank: usize,
}

/// Multi-epoch orthogonal expert slot lifecycle entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManagedExpertSlot {
    pub id: String,
    pub rank: usize,
    pub evidence: f64,
    pub traits_mask: u16,
    /// Normal 14.0 days; contracted to `<= 5.0` days upon BOCPD drift detection.
    pub effective_half_life_days: f64,
    pub active: bool,
}

/// Multi-epoch orthogonal rank reclamation registry (CL-OVF-08, LV-VNN-17).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertLifecycleRegistry {
    pub shared_rank: usize,
    pub max_total_rank: usize,
    pub epoch_days: f64,
    pub min_retain_evidence: f64,
    pub slots: Vec<ManagedExpertSlot>,
}

impl ExpertLifecycleRegistry {
    pub fn new(
        shared_rank: usize,
        max_total_rank: usize,
        epoch_days: f64,
        min_retain_evidence: f64,
    ) -> Self {
        Self {
            shared_rank,
            max_total_rank,
            epoch_days,
            min_retain_evidence,
            slots: Vec::new(),
        }
    }

    pub fn used_rank(&self) -> usize {
        self.shared_rank
            + self
                .slots
                .iter()
                .filter(|s| s.active)
                .map(|s| s.rank)
                .sum::<usize>()
    }

    /// Advances an epoch boundary: decays evidence by `2^(-epoch_days / half_life)`, adds replay
    /// evidence, and retires expired non-protected slots. Quota D (`0x0003`) slots are permanently exempt.
    pub fn advance_epoch_and_reclaim(
        &mut self,
        replay_evidence_by_id: &BTreeMap<String, f64>,
    ) -> Vec<String> {
        let mut retired = Vec::new();
        for slot in &mut self.slots {
            if !slot.active {
                continue;
            }
            let half_life = slot.effective_half_life_days.max(0.5);
            let decay = 2.0f64.powf(-self.epoch_days / half_life);
            let replay = replay_evidence_by_id.get(&slot.id).copied().unwrap_or(0.0);
            slot.evidence = slot.evidence * decay + replay;

            let protected =
                (slot.traits_mask & PROTECTED_ACCESSIBLE_TRAITS) == PROTECTED_ACCESSIBLE_TRAITS;
            if !protected && slot.evidence < self.min_retain_evidence {
                slot.active = false;
                retired.push(slot.id.clone());
            }
        }
        retired
    }

    pub fn try_admit(&mut self, candidate: ManagedExpertSlot) -> bool {
        let is_protected =
            (candidate.traits_mask & PROTECTED_ACCESSIBLE_TRAITS) == PROTECTED_ACCESSIBLE_TRAITS;
        if self.used_rank() + candidate.rank <= self.max_total_rank {
            if is_protected {
                self.slots.insert(0, candidate);
            } else {
                self.slots.push(candidate);
            }
            return true;
        }
        // Quota D (0x0003) preemption: evict lowest-evidence non-protected active slots if needed
        // so transient sighted overfit slots cannot starve an accessibility expert lane.
        if is_protected && self.shared_rank + candidate.rank <= self.max_total_rank {
            let mut evictable: Vec<(usize, f64, usize)> = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    s.active
                        && (s.traits_mask & PROTECTED_ACCESSIBLE_TRAITS)
                            != PROTECTED_ACCESSIBLE_TRAITS
                })
                .map(|(idx, s)| (idx, s.evidence, s.rank))
                .collect();
            evictable.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            let mut reclaimable = 0usize;
            let needed = (self.used_rank() + candidate.rank).saturating_sub(self.max_total_rank);
            let mut chosen = Vec::new();
            for (idx, _, r) in evictable {
                chosen.push(idx);
                reclaimable += r;
                if reclaimable >= needed {
                    break;
                }
            }
            if reclaimable >= needed {
                for idx in chosen {
                    self.slots[idx].active = false;
                }
                self.slots.insert(0, candidate);
                return true;
            }
        }
        false
    }
}

fn bilinear_dot(u: &[f64], w: &[f64], v: &[f64], out_dim: usize, in_dim: usize) -> f64 {
    let mut acc = 0.0;
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        for c in 0..in_dim {
            acc += u[r] * row[c] * v[c];
        }
    }
    acc
}

fn residual_against_shared(
    delta: &[f64],
    shared: &[f64],
    basis_cols: &[Vec<f64>],
    out_dim: usize,
    in_dim: usize,
) -> Vec<f64> {
    let mut residual: Vec<f64> = delta.iter().zip(shared).map(|(d, s)| d - s).collect();
    for _ in 0..2 {
        for q in basis_cols {
            for c in 0..in_dim {
                let mut projection = 0.0;
                for r in 0..out_dim {
                    projection += q[r] * residual[r * in_dim + c];
                }
                for r in 0..out_dim {
                    residual[r * in_dim + c] -= projection * q[r];
                }
            }
        }
    }
    residual
}

fn orthonormalize_against(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in basis {
            let dot: f64 = v.iter().zip(q).map(|(x, y)| x * y).sum();
            for (x, y) in v.iter_mut().zip(q) {
                *x -= dot * y;
            }
        }
    }
}

fn canonicalize_sign(v: &mut [f64]) {
    let mut best_idx = 0usize;
    let mut best_abs = -1.0f64;
    for (i, &value) in v.iter().enumerate() {
        if value.abs() > best_abs + 1e-14 {
            best_abs = value.abs();
            best_idx = i;
        }
    }
    if !v.is_empty() && v[best_idx] < 0.0 {
        for x in v {
            *x = -*x;
        }
    }
}

fn build_orthogonal_expert(
    id: &str,
    residual: &[f64],
    out_dim: usize,
    in_dim: usize,
    max_rank: usize,
    max_row_norm: f64,
    active_basis_cols: &mut Vec<Vec<f64>>,
) -> Option<LoraAdapter> {
    if max_rank == 0 || frobenius(residual) <= 1e-9 {
        return None;
    }
    let residual_svd = svd(residual, out_dim, in_dim);
    let mut b_cols: Vec<Vec<f64>> = Vec::new();
    for (sigma, col) in residual_svd
        .singular_values
        .iter()
        .zip(residual_svd.u.iter())
    {
        if *sigma <= 1e-9 {
            continue;
        }
        let mut candidate = col.clone();
        orthonormalize_against(&mut candidate, active_basis_cols);
        orthonormalize_against(&mut candidate, &b_cols);
        let norm = frobenius(&candidate);
        if norm <= 1e-9 {
            continue;
        }
        for x in &mut candidate {
            *x /= norm;
        }
        canonicalize_sign(&mut candidate);
        active_basis_cols.push(candidate.clone());
        b_cols.push(candidate);
        if b_cols.len() == max_rank {
            break;
        }
    }
    if b_cols.is_empty() {
        return None;
    }

    let rank = b_cols.len();
    let mut b = vec![0.0; out_dim * rank];
    for (col_idx, col) in b_cols.iter().enumerate() {
        for r in 0..out_dim {
            b[r * rank + col_idx] = col[r];
        }
    }
    let mut a = vec![0.0; rank * in_dim];
    for (col_idx, col) in b_cols.iter().enumerate() {
        let mut row_sq = 0.0f64;
        for c in 0..in_dim {
            let mut sum = 0.0;
            for r in 0..out_dim {
                sum += col[r] * residual[r * in_dim + c];
            }
            a[col_idx * in_dim + c] = sum;
            row_sq += sum * sum;
        }
        let row_norm = row_sq.sqrt();
        if row_norm > max_row_norm && max_row_norm > 0.0 {
            let scale = max_row_norm / row_norm;
            for c in 0..in_dim {
                a[col_idx * in_dim + c] *= scale;
            }
        }
    }
    Some(LoraAdapter {
        name: id.to_string(),
        out_dim,
        rank,
        in_dim,
        b,
        a,
    })
}

fn quantile_sorted_nonneg(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let q_clamped = q.clamp(0.0, 1.0);
    let pos = q_clamped * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Maximum orthonormality deviation `max |Q^T Q - I|` over combined basis columns.
pub fn max_orthonormality_deviation(cols: &[Vec<f64>]) -> f64 {
    let mut max_err = 0.0f64;
    for (i, a) in cols.iter().enumerate() {
        for (j, b) in cols.iter().enumerate() {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - expected).abs());
        }
    }
    max_err
}

/// Blocks sub-threshold (`norm_ratio <= 0.15`) co-adapted cliques AND single-squad private UI
/// quirks from polluting the organization shared shell via Joint KnOTS Gram orientation +
/// `total_eligible_ess` sign consensus, isolating residuals into mutually orthogonal O-LoRA slots.
pub fn merge_adapters_ess_guarded(
    candidates: &[EssAdapterCandidate],
    cfg: &EssGuardedMergeConfig,
) -> EssGuardedMergedOrg {
    merge_adapters_subspace_knots_ties(candidates, cfg, &SubspaceKnotsMergeOptions::default())
}

/// Explicit Subspace KnOTS-TIES merger with configurable singular-coupling trim quantile and Koopman bound.
pub fn merge_adapters_subspace_knots_ties(
    candidates: &[EssAdapterCandidate],
    cfg: &EssGuardedMergeConfig,
    opts: &SubspaceKnotsMergeOptions,
) -> EssGuardedMergedOrg {
    assert!(!candidates.is_empty(), "candidates must not be empty");
    let out_dim = candidates[0].adapter.out_dim;
    let in_dim = candidates[0].adapter.in_dim;
    let base_norm = cfg.base_weight_norm.max(1e-12);
    let max_spectral_norm = opts.koopman_bound.clamp(0.05, 1.0) * base_norm;

    let mut rejected = Vec::new();
    let mut admitted = Vec::new();
    let mut admitted_deltas = Vec::new();

    for candidate in candidates {
        assert_eq!(candidate.adapter.out_dim, out_dim);
        assert_eq!(candidate.adapter.in_dim, in_dim);
        let delta = candidate.adapter.delta();
        let ratio = frobenius(&delta) / base_norm;
        if !ratio.is_finite() || ratio > cfg.base.norm_ratio_max {
            rejected.push(candidate.adapter.name.clone());
        } else {
            admitted.push(candidate.clone());
            admitted_deltas.push(delta);
        }
    }

    if admitted.is_empty() {
        return EssGuardedMergedOrg {
            merged: MergedOrg {
                out_dim,
                in_dim,
                shared: vec![0.0; out_dim * in_dim],
                experts: BTreeMap::new(),
                accepted: Vec::new(),
                rejected,
            },
            shared_voter_cliques: Vec::new(),
            quarantined_cliques: Vec::new(),
            max_orthogonality_error: 0.0,
            used_total_rank: 0,
        };
    }

    let mut clique_ess: BTreeMap<String, f64> = BTreeMap::new();
    for candidate in &admitted {
        *clique_ess.entry(candidate.clique_id.clone()).or_insert(0.0) +=
            candidate.ess_weight.max(0.0);
    }

    let mut shared_voter_cliques = Vec::new();
    let mut quarantined_cliques = Vec::new();
    for (clique_id, ess) in &clique_ess {
        if *ess >= cfg.min_shared_clique_ess {
            shared_voter_cliques.push(clique_id.clone());
        } else {
            quarantined_cliques.push(clique_id.clone());
        }
    }

    let voter_indices: Vec<usize> = (0..admitted.len())
        .filter(|&idx| {
            clique_ess
                .get(&admitted[idx].clique_id)
                .copied()
                .unwrap_or(0.0)
                >= cfg.min_shared_clique_ess
        })
        .collect();

    let max_rank_cap = cfg.max_total_rank.min(out_dim).min(in_dim);
    let target_shared_rank = cfg.base.shared_rank.min(max_rank_cap);
    let mut shared = vec![0.0; out_dim * in_dim];
    let mut shared_u_cols: Vec<Vec<f64>> = Vec::new();

    if !voter_indices.is_empty() && target_shared_rank > 0 {
        let total_eligible_ess: f64 = voter_indices
            .iter()
            .map(|&idx| admitted[idx].ess_weight.max(1e-12))
            .sum::<f64>()
            .max(1e-12);

        // 1) ESS-weighted Joint KnOTS Left & Right Gram eigenspaces (U_K, V_K)
        let mut g_left = vec![0.0f64; out_dim * out_dim];
        let mut g_right = vec![0.0f64; in_dim * in_dim];
        for &idx in &voter_indices {
            let ess = admitted[idx].ess_weight.max(1e-12);
            let w = &admitted_deltas[idx];
            let wt = transpose(w, out_dim, in_dim);
            let w_wt = matmul(w, &wt, out_dim, in_dim, out_dim);
            let wt_w = matmul(&wt, w, in_dim, out_dim, in_dim);
            for (dst, &val) in g_left.iter_mut().zip(&w_wt) {
                *dst += ess * val;
            }
            for (dst, &val) in g_right.iter_mut().zip(&wt_w) {
                *dst += ess * val;
            }
        }
        let (_, u_k) = jacobi_eigen_symmetric(&g_left, out_dim);
        let (_, v_k) = jacobi_eigen_symmetric(&g_right, in_dim);

        // 2) Noise-floored singular-coupling coordinate TIES trimming
        let mut trimmed_couplings: Vec<(Vec<f64>, f64)> = Vec::with_capacity(voter_indices.len());
        for &idx in &voter_indices {
            let ess = admitted[idx].ess_weight.max(1e-12);
            let w = &admitted_deltas[idx];
            let mut c_mat = vec![0.0f64; out_dim * in_dim];
            let mut peak = 0.0f64;
            for i in 0..out_dim {
                for j in 0..in_dim {
                    let val = bilinear_dot(&u_k[i], w, &v_k[j], out_dim, in_dim);
                    peak = peak.max(val.abs());
                    c_mat[i * in_dim + j] = val;
                }
            }
            let noise_floor = 1e-12f64.max(1e-6 * peak);
            let mut abs_sorted: Vec<f64> = c_mat
                .iter()
                .map(|v| {
                    let a = v.abs();
                    if a < noise_floor {
                        0.0
                    } else {
                        a
                    }
                })
                .collect();
            abs_sorted.sort_by(|a, b| a.total_cmp(b));
            let q_thr = if opts.singular_trim_quantile > 0.0 {
                quantile_sorted_nonneg(&abs_sorted, opts.singular_trim_quantile)
            } else {
                0.0
            };
            let thr = noise_floor.max(q_thr.min(peak));
            for v in &mut c_mat {
                if v.abs() < thr {
                    *v = 0.0;
                }
            }
            trimmed_couplings.push((c_mat, ess));
        }

        // 3) Sign consensus with `total_eligible_ess` denominator (blocks single-squad quirks)
        let mut c_merged = vec![0.0f64; out_dim * in_dim];
        for cell in 0..(out_dim * in_dim) {
            let mut pos_ess = 0.0f64;
            let mut neg_ess = 0.0f64;
            for (c_mat, ess) in &trimmed_couplings {
                let v = c_mat[cell];
                if v > 0.0 {
                    pos_ess += *ess;
                } else if v < 0.0 {
                    neg_ess += *ess;
                }
            }
            let act_ess = pos_ess + neg_ess;
            if act_ess <= 0.0 {
                continue;
            }
            let consensus = pos_ess.max(neg_ess) / total_eligible_ess;
            if consensus < cfg.min_shared_sign_consensus {
                continue;
            }
            let dom_positive = pos_ess >= neg_ess;
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for (c_mat, ess) in &trimmed_couplings {
                let v = c_mat[cell];
                if (dom_positive && v > 0.0) || (!dom_positive && v < 0.0) {
                    num += v * (*ess);
                    den += *ess;
                }
            }
            if den > 1e-12 {
                c_merged[cell] = num / den;
            }
        }

        // Reconstruct W_knots = U_K * C_merged * V_K^T and extract top `target_shared_rank` modes
        let mut w_knots = vec![0.0f64; out_dim * in_dim];
        for i in 0..out_dim {
            for j in 0..in_dim {
                let cij = c_merged[i * in_dim + j];
                if cij.abs() <= 1e-15 {
                    continue;
                }
                for r in 0..out_dim {
                    let u_ir = u_k[i][r] * cij;
                    for c in 0..in_dim {
                        w_knots[r * in_dim + c] += u_ir * v_k[j][c];
                    }
                }
            }
        }

        let knots_svd = svd(&w_knots, out_dim, in_dim);
        for k in 0..target_shared_rank.min(knots_svd.singular_values.len()) {
            let raw_sigma = knots_svd.singular_values[k];
            if raw_sigma <= 1e-9 {
                continue;
            }
            let sigma = raw_sigma.min(max_spectral_norm);
            let mut uk = knots_svd.u[k].clone();
            let mut vk = knots_svd.vt[k].clone();
            orthonormalize_against(&mut uk, &shared_u_cols);
            let unorm = frobenius(&uk);
            if unorm <= 1e-9 {
                continue;
            }
            for x in &mut uk {
                *x /= unorm;
            }
            // Keep sign pairing intact when canonicalizing uk
            let prev_head = uk.first().copied().unwrap_or(1.0);
            canonicalize_sign(&mut uk);
            if prev_head != 0.0 && (uk[0].signum() != prev_head.signum()) {
                for x in &mut vk {
                    *x = -*x;
                }
            }
            shared_u_cols.push(uk.clone());
            for r in 0..out_dim {
                for c in 0..in_dim {
                    shared[r * in_dim + c] += sigma * uk[r] * vk[c];
                }
            }
        }
    }

    // 4) Unified O-LoRA orthogonal complement isolation:
    //    Quota D (`0x0003`) slots ALWAYS mount first (even if in a minority quarantined clique),
    //    preventing sighted squads from starving assistive expert rank capacity.
    #[derive(Clone)]
    struct PendingExpertTask {
        slot_name: String,
        delta: Vec<f64>,
        protected_quota_d: bool,
        is_quarantined_clique: bool,
        ess_priority: f64,
        max_slot_rank: usize,
    }

    let mut pending_tasks: Vec<PendingExpertTask> = Vec::new();
    let mut quarantined_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, candidate) in admitted.iter().enumerate() {
        let c_ess = clique_ess
            .get(&candidate.clique_id)
            .copied()
            .unwrap_or(0.0);
        if c_ess >= cfg.min_shared_clique_ess {
            let protected = (candidate.traits_mask & PROTECTED_ACCESSIBLE_TRAITS)
                == PROTECTED_ACCESSIBLE_TRAITS;
            pending_tasks.push(PendingExpertTask {
                slot_name: candidate.adapter.name.clone(),
                delta: admitted_deltas[idx].clone(),
                protected_quota_d: protected,
                is_quarantined_clique: false,
                ess_priority: candidate.ess_weight,
                max_slot_rank: cfg.base.expert_rank,
            });
        } else {
            quarantined_groups
                .entry(candidate.clique_id.clone())
                .or_default()
                .push(idx);
        }
    }

    for (clique_id, member_indices) in quarantined_groups {
        let mut mean_delta = vec![0.0; out_dim * in_dim];
        let mut group_protected = false;
        let mut group_ess = 0.0f64;
        for &idx in &member_indices {
            for (m, d) in mean_delta.iter_mut().zip(&admitted_deltas[idx]) {
                *m += d / member_indices.len() as f64;
            }
            group_protected |= (admitted[idx].traits_mask & PROTECTED_ACCESSIBLE_TRAITS)
                == PROTECTED_ACCESSIBLE_TRAITS;
            group_ess += admitted[idx].ess_weight.max(0.0);
        }
        let max_slot_rank = if group_protected {
            cfg.base.expert_rank
        } else {
            cfg.base.expert_rank.min(1)
        };
        pending_tasks.push(PendingExpertTask {
            slot_name: format!("quarantined::{clique_id}"),
            delta: mean_delta,
            protected_quota_d: group_protected,
            is_quarantined_clique: true,
            ess_priority: group_ess,
            max_slot_rank,
        });
    }

    pending_tasks.sort_by(|a, b| {
        b.protected_quota_d
            .cmp(&a.protected_quota_d)
            .then_with(|| a.is_quarantined_clique.cmp(&b.is_quarantined_clique))
            .then_with(|| b.ess_priority.total_cmp(&a.ess_priority))
            .then_with(|| a.slot_name.cmp(&b.slot_name))
    });

    let mut active_basis_cols = shared_u_cols;
    let mut experts = BTreeMap::new();

    for task in pending_tasks {
        let remaining = max_rank_cap.saturating_sub(active_basis_cols.len());
        let alloc_rank = task.max_slot_rank.min(remaining);
        if alloc_rank == 0 {
            if !task.protected_quota_d {
                continue;
            }
            break;
        }
        let residual = residual_against_shared(
            &task.delta,
            &shared,
            &active_basis_cols,
            out_dim,
            in_dim,
        );
        if let Some(expert) = build_orthogonal_expert(
            &task.slot_name,
            &residual,
            out_dim,
            in_dim,
            alloc_rank,
            max_spectral_norm,
            &mut active_basis_cols,
        ) {
            experts.insert(expert.name.clone(), expert);
        }
    }

    let max_orthogonality_error = max_orthonormality_deviation(&active_basis_cols);
    let used_total_rank = active_basis_cols.len();
    let accepted = admitted
        .iter()
        .map(|candidate| candidate.adapter.name.clone())
        .collect();

    EssGuardedMergedOrg {
        merged: MergedOrg {
            out_dim,
            in_dim,
            shared,
            experts,
            accepted,
            rejected,
        },
        shared_voter_cliques,
        quarantined_cliques,
        max_orthogonality_error,
        used_total_rank,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_adapter(
        name: &str,
        out: usize,
        rank: usize,
        input: usize,
        seed: usize,
    ) -> LoraAdapter {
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
            let svd = svd(&delta, out, input);
            let rank = 3;
            let mut b = vec![0.0; out * rank];
            let mut a = vec![0.0; rank * input];
            for r in 0..rank {
                for row in 0..out {
                    b[row * rank + r] = svd.u[r][row] * svd.singular_values[r].sqrt();
                }
                for col in 0..input {
                    a[r * input + col] = svd.vt[r][col] * svd.singular_values[r].sqrt();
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
                    rebuilt[r * 3 + c] +=
                        decomp.singular_values[i] * decomp.u[i][r] * decomp.vt[i][c];
                }
            }
        }
        for (x, y) in a.iter().zip(&rebuilt) {
            assert!((x - y).abs() < 1e-9, "{a:?} vs {rebuilt:?}");
        }
    }

    fn adapter_from_dense(
        name: &str,
        dim: usize,
        dense: Vec<f64>,
        target_norm: f64,
    ) -> LoraAdapter {
        let norm = frobenius(&dense).max(1e-12);
        let scaled: Vec<f64> = dense.into_iter().map(|x| x * target_norm / norm).collect();
        let decomp = svd(&scaled, dim, dim);
        let rank = decomp.singular_values.len();
        let mut b = vec![0.0; dim * rank];
        let mut a = vec![0.0; rank * dim];
        for k in 0..rank {
            let sqrt_sigma = decomp.singular_values[k].sqrt();
            for r in 0..dim {
                b[r * rank + k] = decomp.u[k][r] * sqrt_sigma;
            }
            for c in 0..dim {
                a[k * dim + c] = decomp.vt[k][c] * sqrt_sigma;
            }
        }
        LoraAdapter {
            name: name.into(),
            out_dim: dim,
            rank,
            in_dim: dim,
            b,
            a,
        }
    }

    #[test]
    fn sub_threshold_coadaptation_blocked_from_shared_shell() {
        let d = 8usize;
        let w0 = 10.0;

        let mut s1 = vec![0.0; d * d];
        s1[0] = 0.62;
        s1[d + 1] = 0.54;
        s1[2 * d + 2] = 0.36;
        let mut s2 = vec![0.0; d * d];
        s2[0] = 0.60;
        s2[d + 1] = 0.56;
        s2[3 * d + 3] = 0.35;

        let mut candidates = vec![
            EssAdapterCandidate {
                adapter: adapter_from_dense("squad_dom06_std", d, s1, 0.09 * w0),
                clique_id: "clique_std_1".into(),
                ess_weight: 4.2,
                traits_mask: 0,
            },
            EssAdapterCandidate {
                adapter: adapter_from_dense("squad_dom02_std", d, s2, 0.09 * w0),
                clique_id: "clique_std_2".into(),
                ess_weight: 4.0,
                traits_mask: 0,
            },
        ];

        let trio_ess = 9.0 / (3.0 + 6.0 * 0.95);
        for j in 0..3 {
            let mut c = vec![0.0; d * d];
            c[0] = 0.12;
            c[5 * d + 5] = 0.98 + 0.01 * (j as f64);
            c[6 * d + 5] = 0.05 * ((j as f64) - 1.0);
            candidates.push(EssAdapterCandidate {
                adapter: adapter_from_dense(&format!("solo_coadapt_{j}"), d, c, 0.13 * w0),
                clique_id: "clique_coadapt_millsheet".into(),
                ess_weight: trio_ess / 3.0,
                traits_mask: 0,
            });
        }

        let raw_adapters: Vec<LoraAdapter> = candidates
            .iter()
            .map(|candidate| candidate.adapter.clone())
            .collect();
        let ratios = raw_adapters
            .iter()
            .map(|adapter| (adapter.name.clone(), frobenius(&adapter.delta()) / w0))
            .collect::<BTreeMap<_, _>>();
        let naive = merge_adapters(
            &raw_adapters,
            &ratios,
            &OrgMergeConfig {
                shared_rank: 2,
                expert_rank: 2,
                norm_ratio_max: 0.15,
            },
        )
        .unwrap();
        let naive_bleed = naive.shared[5 * d + 5].abs() / frobenius(&naive.shared);
        assert!(
            naive_bleed > 0.85,
            "naive unweighted SVD must be polluted: {naive_bleed}"
        );

        // Even with spare shared_rank = 4, neither the peer clique (axis 5) nor single-squad
        // private UI quirks (axes 2 and 3) may leak into the shared backbone (`< 1e-12`).
        let mut spare_rank_cfg = EssGuardedMergeConfig::default();
        spare_rank_cfg.base.shared_rank = 4;
        let guarded = merge_adapters_ess_guarded(&candidates, &spare_rank_cfg);
        let shared_norm = frobenius(&guarded.merged.shared).max(1e-12);
        let clique_bleed = guarded.merged.shared[5 * d + 5].abs() / shared_norm;
        let sq1_quirk_bleed = guarded.merged.shared[2 * d + 2].abs() / shared_norm;
        let sq2_quirk_bleed = guarded.merged.shared[3 * d + 3].abs() / shared_norm;

        assert_eq!(
            guarded.quarantined_cliques,
            vec!["clique_coadapt_millsheet".to_string()]
        );
        assert!(clique_bleed < 1e-12, "clique polluted shared shell: {clique_bleed}");
        assert!(
            sq1_quirk_bleed < 1e-12,
            "single-squad quirk 1 leaked under spare rank: {sq1_quirk_bleed}"
        );
        assert!(
            sq2_quirk_bleed < 1e-12,
            "single-squad quirk 2 leaked under spare rank: {sq2_quirk_bleed}"
        );
        assert!(guarded.max_orthogonality_error < 1e-12);
        assert!(guarded.used_total_rank <= 8);
        assert!(guarded
            .merged
            .experts
            .contains_key("quarantined::clique_coadapt_millsheet"));
    }

    #[test]
    fn quota_d_minority_clique_preempts_sighted_rank_starvation() {
        let d = 8usize;
        let w0 = 10.0;
        let mut candidates = Vec::new();
        // Three sighted voter squads would consume shared_rank(2) + 3 * expert_rank(2) = 8 ranks
        // if Quota D were not prioritized ahead of non-protected voter residuals.
        for idx in 0..3 {
            let mut m = vec![0.0; d * d];
            m[0] = 0.65;
            m[d + 1] = 0.55;
            m[(2 + idx) * d + (2 + idx)] = 0.35;
            candidates.push(EssAdapterCandidate {
                adapter: adapter_from_dense(&format!("sighted_sq_{idx}"), d, m, 0.09 * w0),
                clique_id: format!("clique_sighted_{idx}"),
                ess_weight: 4.0,
                traits_mask: 0,
            });
        }
        let mut qd = vec![0.0; d * d];
        qd[6 * d + 6] = 0.80;
        qd[7 * d + 7] = 0.60;
        candidates.push(EssAdapterCandidate {
            adapter: adapter_from_dense("blind_screenreader_solo", d, qd, 0.11 * w0),
            clique_id: "clique_quota_d_minority".into(),
            ess_weight: 1.0, // Below min_shared_clique_ess (2.0), so quarantined
            traits_mask: PROTECTED_ACCESSIBLE_TRAITS,
        });

        let guarded = merge_adapters_ess_guarded(&candidates, &EssGuardedMergeConfig::default());
        assert!(
            guarded
                .merged
                .experts
                .contains_key("quarantined::clique_quota_d_minority"),
            "Quota D minority expert slot was starved by sighted squads"
        );
        assert_eq!(
            guarded.merged.experts["quarantined::clique_quota_d_minority"].rank,
            2
        );
        assert!(guarded.max_orthogonality_error < 1e-12);
    }

    #[test]
    fn multi_epoch_reclamation_prevents_rank_starvation() {
        let mut registry = ExpertLifecycleRegistry::new(2, 8, 14.0, 2.0);
        assert!(registry.try_admit(ManagedExpertSlot {
            id: "quota_d_0x0003".into(),
            rank: 2,
            evidence: 4.2,
            traits_mask: PROTECTED_ACCESSIBLE_TRAITS,
            effective_half_life_days: 14.0,
            active: true,
        }));
        assert!(registry.try_admit(ManagedExpertSlot {
            id: "transient_overfit_pair_a".into(),
            rank: 2,
            evidence: 2.1,
            traits_mask: 0,
            effective_half_life_days: 14.0,
            active: true,
        }));
        assert!(registry.try_admit(ManagedExpertSlot {
            id: "transient_overfit_bocpd_b".into(),
            rank: 2,
            evidence: 2.4,
            traits_mask: 0,
            effective_half_life_days: 4.5,
            active: true,
        }));
        assert_eq!(registry.used_rank(), 8);

        assert!(!registry.try_admit(ManagedExpertSlot {
            id: "squad_dom10_med_claim".into(),
            rank: 2,
            evidence: 4.9,
            traits_mask: 0,
            effective_half_life_days: 14.0,
            active: true,
        }));

        let retired = registry.advance_epoch_and_reclaim(&BTreeMap::new());
        assert_eq!(retired.len(), 2);
        assert_eq!(registry.used_rank(), 4);
        assert!(registry
            .slots
            .iter()
            .any(|slot| slot.id == "quota_d_0x0003" && slot.active));

        assert!(registry.try_admit(ManagedExpertSlot {
            id: "squad_dom10_med_claim".into(),
            rank: 2,
            evidence: 4.9,
            traits_mask: 0,
            effective_half_life_days: 14.0,
            active: true,
        }));
        assert!(registry.try_admit(ManagedExpertSlot {
            id: "squad_dom11_labor_payroll".into(),
            rank: 2,
            evidence: 4.6,
            traits_mask: 0,
            effective_half_life_days: 14.0,
            active: true,
        }));
        assert_eq!(registry.used_rank(), 8);
    }
}

