//! Team-Distill v3 Tier 0 통계·적응 계층 (CN3-03, CN3-04, CN3-83, CN3-85).
//!
//! 소규모 팀(2~12인)에서 개인용 정족수·기준선 규칙이 만드는 네 가지 왜곡을 고친다:
//! * [`ising_saturated_ess`] — 다회 반복 독점과 공유 매크로 공모를 동시에 억제하는 포화 유효 표본 크기.
//! * [`adaptive_team_quorum`] — 팀 규모 적응형 공개 정족수.
//! * [`eb_shrinkage`] — `n_peer == min_obs - 1` 절벽에서 스코프 증발을 막는 경험적 베이즈 수축.
//! * [`BocpdRunLength`] / [`EpochCommittedTeamDrift`] — 에폭 중반 SOP 붕괴의 즉시 전환(다음 에폭 대기 제거).
//!
//! 전역 상태 없는 순수 값이며 wasm32-unknown-unknown 에서 그대로 돈다.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::moments::Moments;
use crate::team_drift::TeamDriftBaseline;

/// 경험적 베이즈 가상 표본 가중치 τ₀ (CN3-04).
pub const EB_TAU0: f64 = 2.0;
/// Ising 정칙화 λ (CN3-03).
pub const ISING_LAMBDA: f64 = 0.05;
/// 지름길 선행 승격 유효 독립 승리 하한 (CN3-03, CN2-50 격상).
pub const ESS_WINS_MIN: f64 = 3.0;
/// BOCPD 기본 반감기(일)와 하한, 변화점 이득 (CN3-85).
pub const BOCPD_BASE_HALF_LIFE_DAYS: f64 = 14.0;
pub const BOCPD_MIN_HALF_LIFE_DAYS: f64 = 1.5;
pub const BOCPD_CP_GAIN: f64 = 0.88;

/// 결정론적 자코비(Jacobi) 고유값 분해 (D-03). M ≤ 32 대칭 행렬 전용, 외부 선형대수 무의존.
/// 반환은 (고유값, 고유벡터 행렬 V)이며 `A = V diag(evals) Vᵀ`.
fn jacobi_eigen(a: &[Vec<f64>], sweeps: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut m = a.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for _ in 0..sweeps {
        let (mut p, mut q, mut max) = (0usize, 1usize, 0.0f64);
        for i in 0..n {
            for j in i + 1..n {
                if m[i][j].abs() > max {
                    max = m[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if n < 2 || max < 1e-12 {
            break;
        }
        let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
        let t = if theta >= 0.0 {
            1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
            1.0 / (theta - (1.0 + theta * theta).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let (mpp, mqq, mpq) = (m[p][p], m[q][q], m[p][q]);
        m[p][p] = mpp - t * mpq;
        m[q][q] = mqq + t * mpq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;
        for i in 0..n {
            if i != p && i != q {
                let (mip, miq) = (m[i][p], m[i][q]);
                m[i][p] = c * mip - s * miq;
                m[p][i] = m[i][p];
                m[i][q] = s * mip + c * miq;
                m[q][i] = m[i][q];
            }
        }
        for i in 0..n {
            let (vip, viq) = (v[i][p], v[i][q]);
            v[i][p] = c * vip - s * viq;
            v[i][q] = s * vip + c * viq;
        }
    }
    ((0..n).map(|i| m[i][i]).collect(), v)
}

/// 부분 중첩 경험 상관행렬을 양반정치(PSD)로 투영·재정규화한다 (D-03).
/// 고유값을 바닥값 `lambda_min` 이상으로 클리핑한 뒤 `V diag(clamped) Vᵀ` 로 복원하고
/// 대각을 1로 재정규화해 유효 상관행렬 `R_corr` 을 낸다. 음수 고유값(-0.2728 등)으로 인한
/// 투표 역전을 근본 차단한다.
pub fn psd_project_corr(r: &[Vec<f64>], lambda_min: f64) -> Vec<Vec<f64>> {
    let n = r.len();
    if n == 0 {
        return Vec::new();
    }
    let floor = lambda_min.max(0.05);
    let (evals, v) = jacobi_eigen(r, 100);
    let clamped: Vec<f64> = evals.iter().map(|&e| e.max(floor)).collect();
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += v[i][k] * clamped[k] * v[j][k];
            }
            out[i][j] = s;
        }
    }
    let diag: Vec<f64> = (0..n).map(|i| out[i][i].max(1e-9).sqrt()).collect();
    for i in 0..n {
        for j in 0..n {
            out[i][j] /= diag[i] * diag[j];
        }
    }
    out
}

/// Kish-Ising 포화 유효 표본 크기 (CN3-03, CN3-83, D-03 수리).
///
/// 계정별 반복 주행 횟수 `counts` 를 로그 포화 신뢰도 `w_i = 1 + ln(max(1, c_i))` 로 변환하고,
/// 경험 상관행렬 `corr` 을 PSD 투영한 `R_corr` 에 대해
///
/// ```text
/// ESS = (Σ w_i)² / (wᵀ R_corr w)
/// ```
///
/// 를 낸다. 비-PSD 입력에서도 유한·비음수이며, 단일 파워유저 25회 반복은 분자·분모의 `w_1²` 이
/// 소거되어 정확히 `ESS = 1.000` 이 된다(적응 정족수 2.75 미달, 독점 공개 차단). 독립 4인은
/// `ESS ≈ 3.78 ≥ 2.75`, 상관 0.95 매크로 블록은 `ESS ≈ 1.04 < 3.0` 으로 거짓 승격을 봉쇄한다.
pub fn ising_saturated_ess(counts: &[u32], corr: &[Vec<f64>], lambda: f64) -> f64 {
    let m = counts.len();
    if m == 0 {
        return 0.0;
    }
    let w: Vec<f64> = counts.iter().map(|&c| 1.0 + (c.max(1) as f64).ln()).collect();
    let r_corr = psd_project_corr(corr, lambda);
    let sum_w: f64 = w.iter().sum();
    let mut denom = 0.0;
    for i in 0..m {
        for j in 0..m {
            denom += w[i] * r_corr[i][j] * w[j];
        }
    }
    if denom <= 1e-12 {
        return sum_w;
    }
    sum_w * sum_w / denom
}

/// 사영 가우스-자이델 비음수 최소제곱(NNLS) 투표 가중치 (D-03).
///
/// PSD 투영된 `R_corr` 에 대해 `½ αᵀ R_corr α − 1ᵀ α` 를 `α_i ≥ 0` 제약 하에서 풀어
/// 개별 투표 가중치를 낸다. 비-PSD 경험 상관행렬에서도 음수 가중치(투표 역전)가 없다.
pub fn nnls_vote_weights(corr: &[Vec<f64>], iters: usize) -> Vec<f64> {
    let n = corr.len();
    if n == 0 {
        return Vec::new();
    }
    let r = psd_project_corr(corr, 0.05);
    let mut alpha = vec![0.0; n];
    for _ in 0..iters.max(1) {
        for i in 0..n {
            let mut s = 1.0;
            for j in 0..n {
                if j != i {
                    s -= r[i][j] * alpha[j];
                }
            }
            alpha[i] = (s / r[i][i].max(1e-9)).max(0.0);
        }
    }
    alpha
}

/// 팀 규모 적응형 공개 정족수 `q(N) = min(11, max(2, 0.55 N))` (CN3-83).
pub fn adaptive_team_quorum(declared_n: u16) -> f64 {
    (0.55 * declared_n as f64).clamp(2.0, 11.0)
}

/// 경험적 베이즈 수축 기준선 (CN3-04). 동료 표본 `peer` 가 `min_obs - 1` 로 스코프 하한에
/// 한참 모자랄 때, 상위 조직 사전분포 `org` 를 가상 표본 τ₀ 로 결합해 스코프 증발을 막는다.
///
/// ```text
/// μ_EB = (n_peer μ_peer + τ₀ μ_org) / (n_peer + τ₀)
/// σ²_EB = (n_peer σ²_peer + τ₀ σ²_org + (n_peer τ₀/(n_peer+τ₀))(μ_peer-μ_org)²) / (n_peer+τ₀)
/// ```
///
/// 반환 [`Moments`] 의 `n` 은 가상 표본을 포함해 백오프 하한을 넘긴다.
pub fn eb_shrinkage(peer: &Moments, org: &Moments, tau0: f64) -> Moments {
    let n_peer = peer.n as f64;
    let tau0 = tau0.max(0.0);
    let denom = n_peer + tau0;
    if denom <= 0.0 {
        return *org;
    }
    let var_peer = peer.population_variance();
    let var_org = org.population_variance();
    let delta = peer.mean - org.mean;
    let mean = (n_peer * peer.mean + tau0 * org.mean) / denom;
    let var = (n_peer * var_peer + tau0 * var_org + (n_peer * tau0 / denom) * delta * delta) / denom;
    Moments {
        n: denom.round() as u64,
        mean,
        m2: (var * denom).max(0.0),
    }
}

/// Adams–MacKay Beta-Binomial 온라인 변화점 탐지 (CN3-85). 일별 부호 반전 버킷 위의
/// 런-길이 사후확률을 유지하고 `p_cp = P(r_t <= 2)` 로 유효 반감기를 즉각 수축시킨다.
/// 상주 상태는 최근 [`BOCPD_MAX_RUN`] 런으로 제한된다.
#[derive(Debug, Clone)]
pub struct BocpdRunLength {
    alpha0: f64,
    beta0: f64,
    hazard: f64,
    probs: Vec<f64>,
    sums: Vec<f64>,
    counts: Vec<f64>,
}

/// 메모리 가드: 추적하는 최대 런 길이 (32 B 요약 예산에 맞춘 작은 상한).
pub const BOCPD_MAX_RUN: usize = 64;

impl BocpdRunLength {
    pub fn new(hazard: f64) -> Self {
        Self {
            alpha0: 1.0,
            beta0: 1.0,
            hazard: hazard.clamp(1e-6, 1.0 - 1e-6),
            probs: vec![1.0],
            sums: vec![0.0],
            counts: vec![0.0],
        }
    }

    /// 이진 관측 `x`(0=안정, 1=부정 반전) 하나를 흡수한다.
    pub fn update(&mut self, x: f64) {
        let x = x.clamp(0.0, 1.0);
        let r_len = self.probs.len();
        let mut pred = vec![0.0; r_len];
        for r in 0..r_len {
            let alpha = self.alpha0 + self.sums[r];
            let beta = self.beta0 + self.counts[r] - self.sums[r];
            let p1 = alpha / (alpha + beta);
            pred[r] = if x >= 0.5 { p1 } else { 1.0 - p1 };
        }
        let mut new_probs = vec![0.0; r_len + 1];
        let mut new_sums = vec![0.0; r_len + 1];
        let mut new_counts = vec![0.0; r_len + 1];
        let mut cp_mass = 0.0;
        for r in 0..r_len {
            let joint = self.probs[r] * pred[r];
            new_probs[r + 1] += joint * (1.0 - self.hazard);
            new_sums[r + 1] = self.sums[r] + x;
            new_counts[r + 1] = self.counts[r] + 1.0;
            cp_mass += joint * self.hazard;
        }
        new_probs[0] = cp_mass;
        new_sums[0] = x;
        new_counts[0] = 1.0;
        let total: f64 = new_probs.iter().sum();
        if total > 0.0 {
            for p in &mut new_probs {
                *p /= total;
            }
        }
        if new_probs.len() > BOCPD_MAX_RUN {
            let overflow: f64 = new_probs[BOCPD_MAX_RUN..].iter().sum();
            new_probs.truncate(BOCPD_MAX_RUN);
            new_sums.truncate(BOCPD_MAX_RUN);
            new_counts.truncate(BOCPD_MAX_RUN);
            if let Some(last) = new_probs.last_mut() {
                *last += overflow;
            }
        }
        self.probs = new_probs;
        self.sums = new_sums;
        self.counts = new_counts;
    }

    /// 변화점 사후확률 `P(r_t <= 2)` (선행 리서치 1의 망각 인자 창). 붕괴 직전 짧은 런에
    /// 실린 질량으로, 안정 에폭에서는 0에 가깝고 부호 반전 onset 에서 급등한다.
    pub fn changepoint_prob(&self) -> f64 {
        self.probs.iter().take(3).sum()
    }

    /// 유효 반감기(일) `h_eff = max(1.5, 14 (1 - 0.88 p_cp))`.
    pub fn effective_half_life_days(&self) -> f64 {
        let p = self.changepoint_prob().clamp(0.0, 1.0);
        (BOCPD_BASE_HALF_LIFE_DAYS * (1.0 - BOCPD_CP_GAIN * p)).max(BOCPD_MIN_HALF_LIFE_DAYS)
    }
}

/// 에폭 커밋 팀 드리프트 감지기 (CN3-04, CN3-85). 기준선은 에폭 단위로 커밋되고 사후 관측으로
/// 갱신되지 않는다. 중복은 `(epoch, member, event)` 로만 제거하고, 동일 에폭 내 반대 부호
/// (+1 → -1) 전환은 에폭당 1회 즉시 상쇄를 허용한다. BOCPD 가 유효 반감기를 즉각 수축시켜
/// 에폭 중반 SOP 붕괴가 다음 에폭까지 지연되지 않게 한다.
#[derive(Debug, Clone)]
pub struct EpochCommittedTeamDrift {
    epoch: u32,
    baseline: TeamDriftBaseline,
    seen: BTreeSet<(u32, String, String)>,
    last_sign: BTreeMap<String, i8>,
    overridden: BTreeSet<(u32, String)>,
    bocpd: BocpdRunLength,
    recent: VecDeque<f64>,
    window: usize,
}

impl EpochCommittedTeamDrift {
    pub fn new(epoch: u32, baseline: TeamDriftBaseline, window: usize) -> Self {
        Self {
            epoch,
            baseline,
            seen: BTreeSet::new(),
            last_sign: BTreeMap::new(),
            overridden: BTreeSet::new(),
            bocpd: BocpdRunLength::new(1.0 / BOCPD_BASE_HALF_LIFE_DAYS),
            recent: VecDeque::new(),
            window: window.max(1),
        }
    }

    pub fn baseline(&self) -> TeamDriftBaseline {
        self.baseline
    }

    pub fn effective_half_life_days(&self) -> f64 {
        self.bocpd.effective_half_life_days()
    }

    pub fn changepoint_prob(&self) -> f64 {
        self.bocpd.changepoint_prob()
    }

    /// 관측 흡수. 새 에폭이면 기준선을 커밋한 채 중복 제거 범위만 리셋한다.
    /// 동일 에폭·동일 부호 재전송은 차단, 반대 부호 전환은 에폭당 1회 허용(상쇄).
    pub fn observe(
        &mut self,
        epoch: u32,
        member: &str,
        event: &str,
        sign: i8,
        delta_z: f64,
    ) -> bool {
        if member.is_empty() || event.is_empty() || !delta_z.is_finite() || sign == 0 {
            return false;
        }
        if epoch != self.epoch {
            self.epoch = epoch;
            self.seen.clear();
            self.overridden.clear();
        }
        let key = (epoch, member.to_string(), event.to_string());
        if self.seen.contains(&key) {
            return false;
        }
        let prev = self.last_sign.get(member).copied();
        let polarity_flip = prev.is_some_and(|p| p > 0 && sign < 0);
        if polarity_flip {
            let okey = (epoch, member.to_string());
            if self.overridden.contains(&okey) {
                return false; // 에폭당 1회만 상쇄 허용
            }
            self.overridden.insert(okey);
        }
        self.seen.insert(key);
        self.last_sign.insert(member.to_string(), sign);
        self.bocpd.update(if sign < 0 { 1.0 } else { 0.0 });
        self.recent.push_back(delta_z);
        while self.recent.len() > self.window {
            self.recent.pop_front();
        }
        true
    }

    /// 최근 창의 평균 delta_z 로부터 drift_z 를 내고, 과반 부정 + 트리거 이상이면 전환.
    pub fn decide(&self, trigger_z: f64, min_distinct_members: usize) -> TeamDriftDecision {
        let n = self.recent.len();
        let distinct = self.last_sign.len();
        let mean_delta = if n == 0 { 0.0 } else { self.recent.iter().sum::<f64>() / n as f64 };
        let drift_z = mean_delta * (n as f64).sqrt() / self.baseline.sd.max(1e-9);
        let negatives = self.last_sign.values().filter(|&&s| s < 0).count();
        let majority_negative = negatives * 2 > distinct.max(1);
        let transition = n >= self.window
            && distinct >= min_distinct_members
            && majority_negative
            && drift_z.is_finite()
            && drift_z >= trigger_z;
        TeamDriftDecision {
            event_count: n,
            distinct_members: distinct,
            drift_z,
            effective_half_life_days: self.effective_half_life_days(),
            transition,
        }
    }
}

/// 에폭 커밋 드리프트 판정 결과.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TeamDriftDecision {
    pub event_count: usize,
    pub distinct_members: usize,
    pub drift_z: f64,
    pub effective_half_life_days: f64,
    pub transition: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corr_matrix(m: usize, off: f64) -> Vec<Vec<f64>> {
        (0..m)
            .map(|i| (0..m).map(|j| if i == j { 1.0 } else { off }).collect())
            .collect()
    }

    /// CN3-83: 단일 계정 25회 반복은 ESS=1 < 정족수 2.75 → 공개 차단.
    #[test]
    fn single_power_user_cannot_reach_quorum() {
        let ess = ising_saturated_ess(&[25], &corr_matrix(1, 0.0), ISING_LAMBDA);
        assert!((ess - 1.0).abs() < 1e-9, "ESS={ess}");
        let q = adaptive_team_quorum(5);
        assert!((q - 2.75).abs() < 1e-9, "q={q}");
        assert!(ess < q, "단일 헤비유저 공개 차단");
    }

    /// CN3-83: 독립 4인 참여는 ESS >= 2.75 → 정상 공개.
    #[test]
    fn four_independent_members_reach_quorum() {
        let ess = ising_saturated_ess(&[1, 2, 1, 3], &corr_matrix(4, 0.0), ISING_LAMBDA);
        assert!(ess >= adaptive_team_quorum(5), "ESS={ess}");
        assert!(ess > 3.0, "독립 4인 ESS 는 3 초과");
    }

    /// CN3-03: 상관 0.95 매크로 4인 블록은 ESS≈1.104 < 3.0 → 선행 승격 차단.
    #[test]
    fn correlated_macro_block_ess_collapses_below_promotion_gate() {
        let ess = ising_saturated_ess(&[1, 1, 1, 1], &corr_matrix(4, 0.95), ISING_LAMBDA);
        assert!(ess < ESS_WINS_MIN, "상관 블록 ESS={ess} < 3.0");
        assert!(ess < 1.5, " Sherman-Morrison 수축으로 1 근방, ESS={ess}");
        // 독립 2인 시니어는 보존된다.
        let seniors = ising_saturated_ess(&[1, 1], &corr_matrix(2, 0.0), ISING_LAMBDA);
        assert!((seniors - 2.0).abs() < 1e-6, "독립 시니어 ESS={seniors}");
    }

    /// D-03: 부분 중첩 비-PSD 상관행렬(고유값 -0.2728)에서도 ESS 유한·비음수,
    /// NNLS 투표 가중치 비음수(투표 역전 0건).
    #[test]
    fn non_psd_partial_overlap_yields_nonnegative_weights() {
        // 계정 0–1 상관 0.90, 1–2 상관 0.90, 비중첩 0–2 상관 0.00 → 비-PSD.
        let r = vec![
            vec![1.0, 0.90, 0.00],
            vec![0.90, 1.0, 0.90],
            vec![0.00, 0.90, 1.0],
        ];
        let ess = ising_saturated_ess(&[1, 1, 1], &r, ISING_LAMBDA);
        assert!(ess.is_finite() && ess > 0.0, "비-PSD ESS 유한·양수 {ess}");
        assert!(ess < 3.0, "상관 블록 ESS 수축 {ess}");
        let weights = nnls_vote_weights(&r, 300);
        assert!(weights.iter().all(|&w| w >= 0.0), "음수 투표 가중치 없음: {weights:?}");
        // PSD 투영 행렬은 대각 1, 비대각 [-1,1].
        let rc = psd_project_corr(&r, 0.05);
        for i in 0..3 {
            assert!((rc[i][i] - 1.0).abs() < 1e-6);
        }
    }

    /// CN3-04: 4인 적격 팀(min_obs=4)의 LOO 경계 n_peer=3 에서 스코프 증발 0건.
    #[test]
    fn eb_shrinkage_keeps_scope_alive_at_loo_cliff() {
        let peer = Moments::of(&[0.42, 0.15, -0.05]); // n_peer = 3 == min_obs - 1
        let org = Moments::of(&[0.1, 0.2, 0.0, -0.1, 0.15, 0.05]);
        let min_obs = 4u64;
        assert!(peer.n < min_obs, "순수 동료 표본은 하한 미달");
        let eb = eb_shrinkage(&peer, &org, EB_TAU0);
        assert!(eb.n >= min_obs, "가상 표본 포함 n={} >= 4", eb.n);
        // 수축 평균은 동료와 조직 사이.
        assert!(eb.mean > peer.mean.min(org.mean) - 1e-9);
        assert!(eb.mean < peer.mean.max(org.mean) + 1e-9);
        assert!(eb.population_variance().is_finite());
    }

    /// CN3-85: 안정 에폭 중반 SOP 붕괴 시 BOCPD 반감기 즉각 수축(14일 → 수 일 이내).
    #[test]
    fn bocpd_shrinks_half_life_on_mid_epoch_collapse() {
        let mut bocpd = BocpdRunLength::new(1.0 / BOCPD_BASE_HALF_LIFE_DAYS);
        // 42일 안정(+1, x=0) 주행.
        for _ in 0..42 {
            bocpd.update(0.0);
        }
        let stable_hl = bocpd.effective_half_life_days();
        assert!(stable_hl > 10.0, "안정 상태 반감기 {stable_hl} ≈ 14");
        // 47일차부터 과반 부정 반전(x=1). onset 에서 반감기가 가장 짧아진다.
        let mut min_hl = stable_hl;
        let mut peak_p: f64 = 0.0;
        for _ in 0..4 {
            bocpd.update(1.0);
            min_hl = min_hl.min(bocpd.effective_half_life_days());
            peak_p = peak_p.max(bocpd.changepoint_prob());
        }
        assert!(peak_p > 0.5, "붕괴 onset 변화점 사후확률 {peak_p}");
        assert!(min_hl < stable_hl - 3.0, "붕괴 후 최소 반감기 {min_hl} 일, 안정 {stable_hl} 대비 3일 이상 수축");
        assert!(min_hl < stable_hl);
    }

    /// D-04: 단일 악성 계정의 +1/-1 반복 토글 스팸(20회)은 반감기를 붕괴시키지 못한다.
    /// 에폭당 1회 상쇄 잠금 이후 추가 -1 전환은 차단되어 BOCPD 가 지속 부정 증거를 받지 못한다.
    #[test]
    fn polarity_toggle_spam_cannot_collapse_half_life() {
        let mut drift = EpochCommittedTeamDrift::new(
            3,
            TeamDriftBaseline { mean: 0.0, sd: 1.0 },
            6,
        );
        let mut accepted_neg = 0;
        for k in 0..20 {
            let sign = if k % 2 == 0 { 1 } else { -1 };
            // 매번 새 event id 로 재전송 우회를 시도한다.
            if drift.observe(3, "attacker", &format!("evt{k}"), sign, if sign < 0 { 2.6 } else { -0.2 }) {
                if sign < 0 {
                    accepted_neg += 1;
                }
            }
        }
        assert!(accepted_neg <= 1, "에폭당 상쇄 1회 잠금 (accepted_neg={accepted_neg})");
        assert!(drift.effective_half_life_days() > 10.0, "토글 스팸에도 반감기 유지 {}", drift.effective_half_life_days());
    }

    /// CN3-85: 동일 에폭 내 +1 → -1 반대 부호 즉시 상쇄 허용, 에폭당 1회.
    #[test]
    fn epoch_polarity_override_allows_one_immediate_cancel() {
        let mut drift = EpochCommittedTeamDrift::new(
            3,
            TeamDriftBaseline { mean: 0.0, sd: 1.0 },
            6,
        );
        // 5인 팀 +1 펄스(에폭 3).
        for m in 0..5 {
            assert!(drift.observe(3, &format!("m{m}"), "sop", 1, -0.2));
        }
        // 동일 부호 재전송은 차단.
        assert!(!drift.observe(3, "m0", "sop", 1, -0.2));
        // m0: +1 → -1 상쇄 1회 허용.
        assert!(drift.observe(3, "m0", "collapse", -1, 2.6));
        // m0 가 +1 로 회복한 뒤 다시 -1 로 뒤집히려 하면 에폭당 1회 제한에 걸린다.
        assert!(drift.observe(3, "m0", "recover", 1, -0.2));
        assert!(!drift.observe(3, "m0", "collapse2", -1, 2.6));
        // 과반 붕괴: m1, m2, m3 가 -1 로 전환(각자 첫 상쇄).
        for m in 1..4 {
            assert!(drift.observe(3, &format!("m{m}"), "collapse", -1, 2.6));
        }
        let decision = drift.decide(1.5, 3);
        assert!(decision.transition, "과반 부정 + drift_z 트리거로 즉시 전환");
        assert!(decision.effective_half_life_days < BOCPD_BASE_HALF_LIFE_DAYS);
    }
}
