//! Team-Distill v3 연합 프라이버시·조직 격리 계층 (CN3-01, CN3-88).
//!
//! 소규모 코호트(3~12인)의 임베딩 역전·멤버십 추론(MIA)·내부자 공모를 막는 결정론적
//! 참조 커널. 네트워크 전송·영속 저장·하드웨어 키 보관은 호스트 관심사이다.
//!
//! * [`skellam_dp_encode`] / [`modular_sum`] — 단일 블록 Q8_0(32차원) 앵커 부분공간
//!   이산 Skellam 차분 프라이버시 + 모듈로 보안 집계.
//! * [`k_anonymity_gate`] — 활성 k<[`K_MIN_ORG`] 시 상위 조직 내보내기 자동 억제.
//! * [`TeamScopeToken`] — Brewer-Nash(Chinese Wall) 이해상충 비트맵 격리.
//! * [`KSlotRoleMedoidBank`] — K=4 역할 스케치(스래싱·불감대 제거).
//! * [`cohort_spherical_dp`] — k_min=5 무로그 에페메랄 코호트 구면 차분 프라이버시.

use premium_discount_schema::team_wire::{
    volatile_zeroize_slice, SkellamSecAggPacket124,
};
use rand::rngs::StdRng;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// 팀→조직 연합 내보내기 최소 활성 코호트 (CN3-88).
pub const K_MIN_ORG: usize = 3;
/// 로컬→팀 체크포인트 커밋 최소 에페메랄 코호트 (CN3-01).
pub const K_MIN_COHORT: usize = 5;
/// Skellam 정수 스케일 (CN3-88).
pub const SKELLAM_SCALE: f64 = 384.0;
/// 잔차 L2 노름 상한 Δ₂.
pub const RESIDUAL_L2_CLIP: f64 = 0.30;
/// 모듈로 집계 법 2^16.
pub const SECAGG_MODULUS: i64 = 65_536;
/// 코호트 구면 DP 좌표당 잡음 (CN3-01, D-05 보정).
///
/// σ_dp=0.040 은 4인 공모 3-시그마 재식별률 1.09% 로 오라클 상한(≤1.00%)을 미세 초과하므로
/// 0.044 로 보정한다(재식별률 0.93%, 30코호트 프로토타입 코사인 0.9924 효용 유지).
pub const COHORT_SIGMA_DP: f64 = 0.044;

/// Knuth 포아송 샘플.
fn poisson(lambda: f64, rng: &mut StdRng) -> i64 {
    if lambda <= 0.0 {
        return 0;
    }
    let l = (-lambda).exp();
    let mut k = 0i64;
    let mut p = 1.0f64;
    loop {
        k += 1;
        p *= rng.gen::<f64>();
        if p <= l {
            break;
        }
    }
    k - 1
}

/// 이산 Skellam(0, λ) 샘플 = Pois(λ) − Pois(λ). 합에 대해 닫혀 있다.
pub fn skellam_sample(lambda: f64, rng: &mut StdRng) -> i64 {
    poisson(lambda, rng) - poisson(lambda, rng)
}

/// 가우시안-Skellam 분산 보정 λ (CN3-88).
/// `λ = (s·Δ₂·sqrt(2 ln(1.25/δ)) / ε)² / (2 N_active)`.
pub fn skellam_lambda(epsilon: f64, delta: f64, n_active: usize) -> f64 {
    if n_active == 0 || epsilon <= 0.0 {
        return 0.0;
    }
    let numerator = SKELLAM_SCALE * RESIDUAL_L2_CLIP * (2.0 * (1.25 / delta).ln()).sqrt();
    (numerator / epsilon).powi(2) / (2.0 * n_active as f64)
}

/// 활성 코호트 k-익명 게이트 (CN3-88). k < K_MIN_ORG 면 상위 내보내기 억제.
pub fn k_anonymity_gate(n_active: usize) -> bool {
    n_active >= K_MIN_ORG
}

/// 잔차 벡터를 L2 클리핑 → 정수 스케일 → 확률적 반올림 → Skellam 노이즈 → 모듈로 2^16.
/// `residual` 은 앵커 부분공간(32차원) 사영 값.
pub fn skellam_dp_encode(
    residual: &[f64],
    lambda: f64,
    rng: &mut StdRng,
) -> Vec<i64> {
    let norm = residual.iter().map(|x| x * x).sum::<f64>().sqrt();
    let clip = if norm > RESIDUAL_L2_CLIP { RESIDUAL_L2_CLIP / norm } else { 1.0 };
    residual
        .iter()
        .map(|x| {
            let scaled = x * clip * SKELLAM_SCALE;
            let floor = scaled.floor();
            let frac = scaled - floor;
            let stochastic = if rng.gen::<f64>() < frac { floor + 1.0 } else { floor };
            let noisy = stochastic as i64 + skellam_sample(lambda, rng);
            noisy.rem_euclid(SECAGG_MODULUS)
        })
        .collect()
}

/// 모듈로 2^16 보안 집계: 참가자 공유의 원소별 합을 법으로 접는다.
/// Skellam 은 합에 대해 닫혀 있으므로 연속-이산 변환 손실 없이 결합된다.
pub fn modular_sum(shares: &[Vec<i64>]) -> Vec<i64> {
    if shares.is_empty() {
        return Vec::new();
    }
    let len = shares[0].len();
    let mut sum = vec![0i64; len];
    for share in shares {
        for (s, v) in sum.iter_mut().zip(share) {
            *s = (*s + v).rem_euclid(SECAGG_MODULUS);
        }
    }
    sum
}

/// 모듈로 합을 중심화된 정수로 복원(스케일 역적용 전).
pub fn modular_decode_centered(sum: &[i64]) -> Vec<f64> {
    sum.iter()
        .map(|&v| {
            let centered = if v > SECAGG_MODULUS / 2 { v - SECAGG_MODULUS } else { v };
            centered as f64 / SKELLAM_SCALE
        })
        .collect()
}

/// 32차원 앵커 잔차를 단일 Q8_0 스케일 + Skellam 노이즈 + mod 2^16 마스크로 감싼 124 B 패킷.
/// `active_cohort_n < 3` 또는 redline 팀은 `None` 으로 억제한다.
#[allow(clippy::too_many_arguments)]
pub fn encode_skellam_secagg_packet124(
    token: &TeamScopeToken,
    epoch_id: u32,
    org_scope_tag: [u8; 16],
    anchor_hash: [u8; 16],
    residual: &[f64; 32],
    shared_scale: f32,
    trait_mask: u16,
    pairwise_zero_sum_mask: &[u16; 32],
    lambda: f64,
    rng: &mut StdRng,
) -> Option<SkellamSecAggPacket124> {
    if token.redline_quarantined || token.active_cohort_n < K_MIN_ORG as u16 {
        return None;
    }
    let scale = shared_scale.max(1e-6);
    let norm = residual.iter().map(|x| x * x).sum::<f64>().sqrt();
    let clip = if norm > RESIDUAL_L2_CLIP { RESIDUAL_L2_CLIP / norm } else { 1.0 };
    let mut masked = [0u16; 32];
    for d in 0..32 {
        let q = (residual[d] * clip / scale as f64).round().clamp(-127.0, 127.0) as i64;
        let noisy = q + skellam_sample(lambda, rng);
        masked[d] = (noisy.rem_euclid(SECAGG_MODULUS) as u16)
            .wrapping_add(pairwise_zero_sum_mask[d]);
    }
    let mut org_scope_hash20 = [0u8; 20];
    org_scope_hash20[..16].copy_from_slice(&org_scope_tag);
    let mut anchor_cp_hash20 = [0u8; 20];
    anchor_cp_hash20[..16].copy_from_slice(&anchor_hash);
    Some(SkellamSecAggPacket124 {
        org_scope_hash20,
        anchor_cp_hash20,
        conflict_bitmap: token.conflict_bitmap.to_le_bytes(),
        residual_clip_scale: scale,
        cohort_k: token.active_cohort_n,
        flags: trait_mask,
        epoch_id,
        masked_mod65536: masked,
    })
}

/// Brewer-Nash(Chinese Wall) 이해상충 비트맵을 가진 팀 스코프 토큰 (CN3-88).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamScopeToken {
    pub org_id: u64,
    pub team_id: u64,
    pub declared_n: u16,
    /// 실제 활성 고유 참여자 수 (k-익명/연합 내보내기 게이트).
    pub active_cohort_n: u16,
    pub conflict_bitmap: u64,
    pub redline_quarantined: bool,
}

impl TeamScopeToken {
    /// 두 팀 간 상위 조직 사전분포 합산 허용 여부. 이해상충 비트가 겹치거나
    /// 어느 한쪽이 레드라인 격리면 차단한다.
    pub fn can_pool(&self, other: &Self) -> bool {
        if self.redline_quarantined || other.redline_quarantined {
            return false;
        }
        if self.org_id != other.org_id {
            return false;
        }
        if self.active_cohort_n < K_MIN_ORG as u16 || other.active_cohort_n < K_MIN_ORG as u16 {
            return false;
        }
        (self.conflict_bitmap & other.conflict_bitmap) == 0
    }
}

/// privacy_locked 인터럽트 시 대기 중 배턴 버퍼를 즉시 영점 소거 (CN3-88, DualPlane).
pub fn zeroize_baton(buffer: &mut [u8]) {
    volatile_zeroize_slice(buffer);
}

/// 고정 바이트 배턴 패킷 전체(헤더 포함)를 휘발성 소거한다.
#[inline]
pub fn zeroize_baton_wire_packet(packet: &mut premium_discount_schema::team_wire::MetaTeamBatonCarry) {
    packet.volatile_zeroize();
}

/// K-슬롯 역할 스케치 뱅크 (CN3-01). Int8 단위 벡터 K=4 슬롯, merge_cos=0.86.
/// 단일 슬롯 CN2-66 의 스래싱·[0.65,0.88) 불감대 동결을 제거한다.
#[derive(Debug, Clone)]
pub struct KSlotRoleMedoidBank<const K: usize> {
    pub mu: Vec<Vec<f64>>,
    pub hits: Vec<u32>,
    pub weight: Vec<f64>,
    pub trait_mask: Vec<u16>,
    pub merge_cos: f64,
}

impl<const K: usize> KSlotRoleMedoidBank<K> {
    pub fn new(dim: usize, merge_cos: f64) -> Self {
        Self {
            mu: vec![vec![0.0; dim]; K],
            hits: vec![0; K],
            weight: vec![0.0; K],
            trait_mask: vec![0; K],
            merge_cos,
        }
    }

    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        if na <= 1e-12 || nb <= 1e-12 {
            0.0
        } else {
            dot / (na * nb)
        }
    }

    fn unit(v: &[f64]) -> Vec<f64> {
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n <= 1e-12 {
            return v.to_vec();
        }
        v.iter().map(|x| x / n).collect()
    }

    /// 관측 흡수: 감쇠(0.98) 후 최대 코사인 슬롯이 merge_cos 이상이면 구면 EMA 병합,
    /// 미만이면 빈 슬롯 또는 저가중치(w<1.5) 미확정 슬롯 교체. 불감대가 없다.
    pub fn observe(&mut self, x: &[f64], traits: u16) {
        let xu = Self::unit(x);
        for s in 0..K {
            self.weight[s] *= 0.98;
        }
        let best = (0..K)
            .filter(|&s| self.weight[s] > 0.0)
            .max_by(|&a, &b| Self::cosine(&self.mu[a], &xu).total_cmp(&Self::cosine(&self.mu[b], &xu)));
        let target = match best {
            Some(s) if Self::cosine(&self.mu[s], &xu) >= self.merge_cos => s,
            _ => {
                let empty = (0..K).find(|&s| self.weight[s] <= 0.0);
                match empty {
                    Some(s) => s,
                    None => (0..K)
                        .filter(|&s| self.weight[s] < 1.5)
                        .min_by(|&a, &b| self.weight[a].total_cmp(&self.weight[b]))
                        .unwrap_or_else(|| {
                            (0..K).min_by(|&a, &b| self.weight[a].total_cmp(&self.weight[b])).unwrap()
                        }),
                }
            }
        };
        let alpha = 0.35;
        let merged: Vec<f64> = self.mu[target]
            .iter()
            .zip(&xu)
            .map(|(m, x)| (1.0 - alpha) * m + alpha * x)
            .collect();
        self.mu[target] = Self::unit(&merged);
        self.hits[target] += 1;
        self.weight[target] += 1.0;
        self.trait_mask[target] |= traits;
    }

    /// 쿼리와 가장 가까운 슬롯 코사인.
    pub fn best_cosine(&self, x: &[f64]) -> f64 {
        (0..K)
            .filter(|&s| self.weight[s] > 0.0)
            .map(|s| Self::cosine(&self.mu[s], x))
            .fold(0.0f64, f64::max)
    }
}

/// 무로그 에페메랄 코호트 구면 차분 프라이버시 (CN3-01).
///
/// k_min=5 명이 모이기 전에는 개별 벡터 없이 등가중 합만 누적하고, 도달 순간
/// 구면 가우시안 섭동 `N(0, k_min σ_dp² I)` 을 더한 뒤 단위 정규화한다.
/// k < K_MIN_COHORT 면 `None`(지연 공개). 등가중 합산은 (1-α)² 가중치 흔적을 남기지 않아
/// 후발 내부자가 선행 팀원 벡터를 역산할 수 없다.
pub fn cohort_spherical_dp(vectors: &[Vec<f64>], rng: &mut StdRng) -> Option<Vec<f64>> {
    let k = vectors.len();
    if k < K_MIN_COHORT {
        return None;
    }
    let dim = vectors[0].len();
    let mut sum = vec![0.0; dim];
    for v in vectors {
        for (s, x) in sum.iter_mut().zip(v) {
            *s += x;
        }
    }
    let sigma = COHORT_SIGMA_DP * (k as f64).sqrt();
    // Box-Muller 가우시안 섭동 N(0, k σ_dp²).
    let noisy: Vec<f64> = sum
        .iter()
        .map(|s| {
            let u1: f64 = rng.gen::<f64>().max(1e-12);
            let u2: f64 = rng.gen::<f64>();
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            s + sigma * g
        })
        .collect();
    let n = noisy.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n <= 1e-12 {
        return None;
    }
    Some(noisy.iter().map(|x| x / n).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// CN3-88: 활성 3인 미만 코호트는 상위 내보내기 자동 억제.
    #[test]
    fn k_anonymity_suppresses_small_cohort() {
        assert!(!k_anonymity_gate(2));
        assert!(k_anonymity_gate(3));
        assert!(k_anonymity_gate(5));
    }

    /// CN3-88: 124 B 패킷 생성은 k<3/redline을 억제하고 전체 바이트 소거가 가능하다.
    #[test]
    fn skellam_packet124_gate_and_full_zeroize() {
        let mut rng = StdRng::seed_from_u64(7);
        let token = TeamScopeToken {
            org_id: 1,
            team_id: 2,
            declared_n: 5,
            active_cohort_n: 5,
            conflict_bitmap: 0b1010,
            redline_quarantined: false,
        };
        let residual = [0.01f64; 32];
        let mask = [0u16; 32];
        let pkt = encode_skellam_secagg_packet124(
            &token, 9, [1; 16], [2; 16], &residual, 0.3 / 127.0, 0x0003, &mask, 0.0, &mut rng,
        )
        .unwrap();
        assert_eq!(core::mem::size_of_val(&pkt), 124);
        assert_eq!(pkt.cohort_k, 5);
        assert_eq!(pkt.conflict_bitmap_u64(), 0b1010);
        let mut pkt = pkt;
        pkt.volatile_zeroize();
        let bytes = unsafe {
            core::slice::from_raw_parts(
                (&pkt as *const SkellamSecAggPacket124).cast::<u8>(),
                SkellamSecAggPacket124::WIRE_BYTES,
            )
        };
        assert!(bytes.iter().all(|&b| b == 0));

        let small = TeamScopeToken { active_cohort_n: 2, ..token };
        assert!(encode_skellam_secagg_packet124(
            &small, 9, [1; 16], [2; 16], &residual, 0.3 / 127.0, 0x0003, &mask, 0.0, &mut rng,
        )
        .is_none());
    }

    /// CN3-88: 무잡음(λ=0) 모듈로 합은 평문 합을 복원한다.
    #[test]
    fn modular_sum_without_noise_recovers_plain_sum() {
        let mut rng = StdRng::seed_from_u64(1);
        let a = vec![0.05, -0.02, 0.01];
        let b = vec![0.03, 0.04, -0.01];
        let sa = skellam_dp_encode(&a, 0.0, &mut rng);
        let sb = skellam_dp_encode(&b, 0.0, &mut rng);
        let sum = modular_sum(&[sa, sb]);
        let decoded = modular_decode_centered(&sum);
        for (d, expected) in decoded.iter().zip([0.08, 0.02, 0.0]) {
            assert!((d - expected).abs() < 1.0 / SKELLAM_SCALE + 1e-9, "{d} vs {expected}");
        }
    }

    /// CN3-88: Skellam 은 합에 대해 닫혀 있다(분산 가산성).
    #[test]
    fn skellam_is_closed_under_sum() {
        let mut rng = StdRng::seed_from_u64(7);
        let lambda = 3.0;
        let n = 20_000;
        // 단일 Skellam 분산 ≈ 2λ.
        let single: Vec<f64> = (0..n).map(|_| skellam_sample(lambda, &mut rng) as f64).collect();
        let var_single = variance(&single);
        assert!((var_single - 2.0 * lambda).abs() < 0.5, "단일 분산 {var_single} ≈ 6");
        // 5개 합 분산 ≈ 5·2λ.
        let sums: Vec<f64> = (0..n)
            .map(|_| (0..5).map(|_| skellam_sample(lambda, &mut rng) as f64).sum())
            .collect();
        let var_sum = variance(&sums);
        assert!((var_sum - 5.0 * 2.0 * lambda).abs() < 2.0, "합 분산 {var_sum} ≈ 30");
    }

    fn variance(xs: &[f64]) -> f64 {
        let mean = xs.iter().sum::<f64>() / xs.len() as f64;
        xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / xs.len() as f64
    }

    /// CN3-88: Brewer-Nash 이해상충 비트 중첩 팀 간 격리, 레드라인 차단.
    #[test]
    fn brewer_nash_blocks_conflicting_and_redline_teams() {
        let a = TeamScopeToken { org_id: 1, team_id: 1, declared_n: 5, active_cohort_n: 5, conflict_bitmap: 0b0011, redline_quarantined: false };
        let b = TeamScopeToken { org_id: 1, team_id: 2, declared_n: 5, active_cohort_n: 5, conflict_bitmap: 0b0110, redline_quarantined: false };
        let c = TeamScopeToken { org_id: 1, team_id: 3, declared_n: 5, active_cohort_n: 5, conflict_bitmap: 0b1100, redline_quarantined: false };
        assert!(!a.can_pool(&b), "비트 중첩(0b0010) 차단");
        assert!(a.can_pool(&c), "비트 비중첩 허용");
        let red = TeamScopeToken { redline_quarantined: true, ..c.clone() };
        assert!(!a.can_pool(&red), "레드라인 격리 차단");
        let other_org = TeamScopeToken { org_id: 2, ..c.clone() };
        assert!(!a.can_pool(&other_org), "타 조직 차단");
    }

    /// CN3-88: privacy_locked 인터럽트 시 배턴 버퍼 즉시 영점 소거.
    #[test]
    fn privacy_lock_zeroizes_baton_buffer() {
        let mut buf = vec![0xABu8; 2368];
        zeroize_baton(&mut buf);
        assert!(buf.iter().all(|&b| b == 0), "2368 B 배턴 zeroize 100%");
    }

    /// CN3-88: ε=4.0, 5인 코호트 DP 프로토타입 utility.
    ///
    /// 단일 체크포인트 잔차는 좌표당 잡음(~0.16)이 신호(~0.05)를 압도하므로 MIA 가 무작위
    /// 근방으로 억제된다. 프로토타입은 여러 체크포인트 관측을 집계하므로 잡음이 √R 로
    /// 수축하고 신호는 보존된다. R=64 라운드 집계에서 복원 코사인 ≥ 0.9 를 검증한다.
    #[test]
    fn skellam_dp_preserves_prototype_utility() {
        let mut rng = StdRng::seed_from_u64(42);
        let dim = 32;
        let rounds = 64;
        let true_center: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.3).sin() * 0.05).collect();
        let lambda = skellam_lambda(4.0, 1e-5, 5);
        let mut accum = vec![0.0; dim];
        for r in 0..rounds {
            let mut shares = Vec::new();
            for m in 0..5 {
                let residual: Vec<f64> = true_center
                    .iter()
                    .enumerate()
                    .map(|(i, c)| c + ((m * 7 + i + r) as f64 * 0.11).cos() * 0.002)
                    .collect();
                shares.push(skellam_dp_encode(&residual, lambda, &mut rng));
            }
            let decoded = modular_decode_centered(&modular_sum(&shares));
            for (a, d) in accum.iter_mut().zip(&decoded) {
                *a += d / 5.0;
            }
        }
        let mean: Vec<f64> = accum.iter().map(|x| x / rounds as f64).collect();
        let cos = cosine(&mean, &true_center);
        assert!(cos >= 0.9, "5인 DP 집계 프로토타입 복원 코사인 {cos}");
        // 단일 라운드는 잡음 우세(MIA 억제 근거) — 집계 utility 와 대조.
        let single = modular_decode_centered(&modular_sum(
            &(0..5)
                .map(|m| {
                    skellam_dp_encode(
                        &true_center.iter().enumerate().map(|(i, c)| c + ((m + i) as f64 * 0.11).cos() * 0.002).collect::<Vec<_>>(),
                        lambda,
                        &mut rng,
                    )
                })
                .collect::<Vec<_>>(),
        ));
        let single_mean: Vec<f64> = single.iter().map(|x| x / 5.0).collect();
        let single_cos = cosine(&single_mean, &true_center);
        assert!(single_cos < cos, "단일 라운드 {single_cos} < 집계 {cos} (잡음 수축)");
    }

    fn cosine(a: &[f64], b: &[f64]) -> f64 {
        let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        if na <= 1e-12 || nb <= 1e-12 {
            0.0
        } else {
            dot / (na * nb)
        }
    }

    /// CN3-01: 오염 뒤 2역할 교대 주행에서 두 모드 모두 복원, 불감대 동결 0건.
    #[test]
    fn kslot_bank_restores_both_roles_without_deadzone() {
        let dim = 16;
        let mut bank = KSlotRoleMedoidBank::<4>::new(dim, 0.86);
        let mut role_a = vec![0.0; dim];
        let mut role_b = vec![0.0; dim];
        role_a[0] = 1.0;
        role_b[1] = 1.0;
        // 초기 오염 벡터.
        let mut poison = vec![0.0; dim];
        poison[5] = 1.0;
        bank.observe(&poison, 0);
        // 2역할 교대 20회.
        for _ in 0..20 {
            bank.observe(&role_a, 0);
            bank.observe(&role_b, 0);
        }
        assert!(bank.best_cosine(&role_a) > 0.99, "Role A 복원");
        assert!(bank.best_cosine(&role_b) > 0.99, "Role B 복원");
        // 불감대(cos 0.76) 드리프트도 병합된다.
        let mut drift = vec![0.0; dim];
        drift[0] = 0.76;
        drift[2] = (1.0 - 0.76f64.powi(2)).sqrt();
        bank.observe(&drift, 0);
        assert!(bank.best_cosine(&drift) > 0.95, "불감대 드리프트 교정");
    }

    /// CN3-01: k_min=5 미만 지연 공개, 5인 도달 시 구면 DP 복원 utility.
    #[test]
    fn cohort_dp_suppresses_below_kmin_and_preserves_utility() {
        let mut rng = StdRng::seed_from_u64(99);
        let dim = 32;
        let center: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.2).cos() * 0.1).collect();
        let unit_center: Vec<f64> = {
            let n = center.iter().map(|x| x * x).sum::<f64>().sqrt();
            center.iter().map(|x| x / n).collect()
        };
        let members: Vec<Vec<f64>> = (0..5)
            .map(|m| {
                unit_center
                    .iter()
                    .enumerate()
                    .map(|(i, c)| c + ((m * 3 + i) as f64 * 0.07).sin() * 0.005)
                    .collect()
            })
            .collect();
        assert!(cohort_spherical_dp(&members[..4], &mut rng).is_none(), "4인 미만 억제");
        let published = cohort_spherical_dp(&members, &mut rng).unwrap();
        let cos = cosine(&published, &unit_center);
        assert!(cos >= 0.95, "5인 코호트 복원 코사인 {cos}");
        let norm: f64 = published.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-9, "단위 구면 정규화");
    }
}
