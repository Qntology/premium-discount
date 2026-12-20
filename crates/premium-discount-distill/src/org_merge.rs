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

// ── ESS-quorum guarded merge and multi-epoch rank reclamation ──────────────

/// 접근성 보호 특성 비트 (Quota D: 전맹 스크린리더 및 보조공학 보호 레인).
pub const PROTECTED_ACCESSIBLE_TRAITS: u16 = 0x0003;

/// 행동 상관 클리크와 탈상관 Ising ESS 가중치가 결합된 어댑터 후보.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssAdapterCandidate {
    pub adapter: LoraAdapter,
    /// 동일 계정 계보 버킷 또는 행동 상관계수(ρ >= 0.85) 동조 클러스터 ID.
    pub clique_id: String,
    /// `ising_saturated_ess_and_weights`가 산출한 개별 유효 표본 가중치.
    pub ess_weight: f64,
    pub traits_mask: u16,
}

/// ESS-정족수 및 부호 합의가 강화된 조직 병합 설정.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssGuardedMergeConfig {
    pub base: OrgMergeConfig,
    /// 공유 백본 SVD 투표권을 얻기 위한 최소 클리크 합산 Ising ESS.
    pub min_shared_clique_ess: f64,
    /// 공유 특이 성분별 최소 ESS 가중 부호 합의 비율.
    pub min_shared_sign_consensus: f64,
    /// 공유 랭크 + 모든 활성 전문가 랭크 합계의 상한.
    pub max_total_rank: usize,
    /// 노름 비율 계산에 쓰는 기준 모델 프로베니우스 노름.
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

/// ESS-정족수 및 직교 진단 메타데이터가 포함된 확장 병합 결과물.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EssGuardedMergedOrg {
    pub merged: MergedOrg,
    pub shared_voter_cliques: Vec<String>,
    pub quarantined_cliques: Vec<String>,
    /// 결합 직교 기저 Q = [U_shared, B_1, ..., B_m]의 최대 비직교 오차.
    pub max_orthogonality_error: f64,
    pub used_total_rank: usize,
}

/// 다중 에폭 직교 전문가 슬롯 생명주기 항목.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManagedExpertSlot {
    pub id: String,
    pub rank: usize,
    pub evidence: f64,
    pub traits_mask: u16,
    /// 평시 14일, BOCPD 변화점 감지 시 <= 5일로 수축된 유효 반감기.
    pub effective_half_life_days: f64,
    pub active: bool,
}

/// 다중 에폭 직교 랭크 예산 회수 레지스트리 (CL-OVF-08).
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

    /// 에폭 경계 전환: 재주행 근거를 반영하고 미달 과적합 슬롯을 퇴역시킨다.
    /// `0x0003` Quota D 접근성 보호 슬롯은 퇴역에서 영구 면제한다.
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
        if self.used_rank() + candidate.rank <= self.max_total_rank {
            self.slots.push(candidate);
            true
        } else {
            false
        }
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
    active_basis_cols: &mut Vec<Vec<f64>>,
) -> Option<LoraAdapter> {
    let residual_svd = svd(residual, out_dim, in_dim);
    let mut b_cols: Vec<Vec<f64>> = Vec::new();
    for col in residual_svd.u.iter().take(max_rank) {
        let mut candidate = col.clone();
        orthonormalize_against(&mut candidate, active_basis_cols);
        orthonormalize_against(&mut candidate, &b_cols);
        let norm = frobenius(&candidate);
        if norm <= 1e-10 {
            continue;
        }
        for x in &mut candidate {
            *x /= norm;
        }
        canonicalize_sign(&mut candidate);
        active_basis_cols.push(candidate.clone());
        b_cols.push(candidate);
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
        for c in 0..in_dim {
            let mut sum = 0.0;
            for r in 0..out_dim {
                sum += col[r] * residual[r * in_dim + c];
            }
            a[col_idx * in_dim + c] = sum;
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

/// 결합 직교 기저의 최대 비직교 편차 `max |Q^T Q - I|`.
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

/// 임계치 미만(`norm_ratio <= 0.15`) 동조 과적합 클리크의 공유 백본 오염을
/// ESS 정족수 + 부호 합의로 차단하고 상호 직교 전문가 여공간으로 격리한다.
pub fn merge_adapters_ess_guarded(
    candidates: &[EssAdapterCandidate],
    cfg: &EssGuardedMergeConfig,
) -> EssGuardedMergedOrg {
    assert!(!candidates.is_empty(), "candidates must not be empty");
    let out_dim = candidates[0].adapter.out_dim;
    let in_dim = candidates[0].adapter.in_dim;
    let base_norm = cfg.base_weight_norm.max(1e-12);

    let mut rejected = Vec::new();
    let mut admitted = Vec::new();
    for candidate in candidates {
        assert_eq!(candidate.adapter.out_dim, out_dim);
        assert_eq!(candidate.adapter.in_dim, in_dim);
        let ratio = frobenius(&candidate.adapter.delta()) / base_norm;
        if !ratio.is_finite() || ratio > cfg.base.norm_ratio_max {
            rejected.push(candidate.adapter.name.clone());
        } else {
            admitted.push(candidate.clone());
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

    let voters: Vec<&EssAdapterCandidate> = admitted
        .iter()
        .filter(|candidate| {
            clique_ess.get(&candidate.clique_id).copied().unwrap_or(0.0)
                >= cfg.min_shared_clique_ess
        })
        .collect();

    let max_rank_cap = cfg.max_total_rank.min(out_dim).min(in_dim);
    let target_shared_rank = cfg.base.shared_rank.min(max_rank_cap);
    let mut shared = vec![0.0; out_dim * in_dim];
    let mut shared_u_cols: Vec<Vec<f64>> = Vec::new();

    if !voters.is_empty() && target_shared_rank > 0 {
        let total_ess: f64 = voters
            .iter()
            .map(|candidate| candidate.ess_weight.max(1e-12))
            .sum();
        let mut mean = vec![0.0; out_dim * in_dim];
        for voter in &voters {
            let weight = voter.ess_weight.max(1e-12) / total_ess;
            for (m, d) in mean.iter_mut().zip(voter.adapter.delta()) {
                *m += weight * d;
            }
        }

        let mean_svd = svd(&mean, out_dim, in_dim);
        for k in 0..target_shared_rank.min(mean_svd.singular_values.len()) {
            let uk = &mean_svd.u[k];
            let vk = &mean_svd.vt[k];
            let sigma = mean_svd.singular_values[k];

            let mut pos_ess = 0.0;
            let mut neg_ess = 0.0;
            for voter in &voters {
                let projection = bilinear_dot(uk, &voter.adapter.delta(), vk, out_dim, in_dim);
                if projection > 1e-12 {
                    pos_ess += voter.ess_weight.max(1e-12);
                } else if projection < -1e-12 {
                    neg_ess += voter.ess_weight.max(1e-12);
                }
            }
            let agreement = pos_ess.max(neg_ess) / total_ess;
            if agreement < cfg.min_shared_sign_consensus {
                continue;
            }

            shared_u_cols.push(uk.clone());
            for r in 0..out_dim {
                for c in 0..in_dim {
                    shared[r * in_dim + c] += sigma * uk[r] * vk[c];
                }
            }
        }
    }

    let mut active_basis_cols = shared_u_cols;
    let mut experts = BTreeMap::new();
    let mut normal_indices = Vec::new();
    let mut quarantined_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, candidate) in admitted.iter().enumerate() {
        if clique_ess.get(&candidate.clique_id).copied().unwrap_or(0.0) >= cfg.min_shared_clique_ess
        {
            normal_indices.push(idx);
        } else {
            quarantined_groups
                .entry(candidate.clique_id.clone())
                .or_default()
                .push(idx);
        }
    }
    normal_indices.sort_by(|&ia, &ib| {
        let a = &admitted[ia];
        let b = &admitted[ib];
        let a_protected =
            (a.traits_mask & PROTECTED_ACCESSIBLE_TRAITS) == PROTECTED_ACCESSIBLE_TRAITS;
        let b_protected =
            (b.traits_mask & PROTECTED_ACCESSIBLE_TRAITS) == PROTECTED_ACCESSIBLE_TRAITS;
        b_protected
            .cmp(&a_protected)
            .then_with(|| a.adapter.name.cmp(&b.adapter.name))
    });

    for idx in normal_indices {
        let remaining = max_rank_cap.saturating_sub(active_basis_cols.len());
        let alloc_rank = cfg.base.expert_rank.min(remaining);
        if alloc_rank == 0 {
            break;
        }
        let candidate = &admitted[idx];
        let residual = residual_against_shared(
            &candidate.adapter.delta(),
            &shared,
            &active_basis_cols,
            out_dim,
            in_dim,
        );
        if let Some(expert) = build_orthogonal_expert(
            &candidate.adapter.name,
            &residual,
            out_dim,
            in_dim,
            alloc_rank,
            &mut active_basis_cols,
        ) {
            experts.insert(expert.name.clone(), expert);
        }
    }

    for (clique_id, member_indices) in quarantined_groups {
        let remaining = max_rank_cap.saturating_sub(active_basis_cols.len());
        let alloc_rank = cfg.base.expert_rank.min(1).min(remaining);
        if alloc_rank == 0 {
            break;
        }
        let mut mean_delta = vec![0.0; out_dim * in_dim];
        for &idx in &member_indices {
            for (m, d) in mean_delta.iter_mut().zip(admitted[idx].adapter.delta()) {
                *m += d / member_indices.len() as f64;
            }
        }
        let residual =
            residual_against_shared(&mean_delta, &shared, &active_basis_cols, out_dim, in_dim);
        if let Some(expert) = build_orthogonal_expert(
            &format!("quarantined::{clique_id}"),
            &residual,
            out_dim,
            in_dim,
            alloc_rank,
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
        assert!(
            merged_err < naive_err,
            "merged={merged_err} naive={naive_err}"
        );
        assert!(
            merged_err < shared_err,
            "merged={merged_err} shared={shared_err}"
        );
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

        let guarded = merge_adapters_ess_guarded(&candidates, &EssGuardedMergeConfig::default());
        let guarded_bleed =
            guarded.merged.shared[5 * d + 5].abs() / frobenius(&guarded.merged.shared);
        assert_eq!(
            guarded.quarantined_cliques,
            vec!["clique_coadapt_millsheet".to_string()]
        );
        assert!(
            guarded_bleed < 1e-12,
            "shared shell polluted: {guarded_bleed}"
        );
        assert!(guarded.max_orthogonality_error < 1e-12);
        assert!(guarded.used_total_rank <= 8);
        assert!(guarded
            .merged
            .experts
            .contains_key("quarantined::clique_coadapt_millsheet"));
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
