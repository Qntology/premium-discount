//! Team-Distill v3 Tier 2 신경망 증류 커널 (CN3-05, CN3-06, CN3-86).
//!
//! MCTH-X의 2계층 Gated-Delta 백본을 다중 역할 팀으로 확장할 때 필요한 수치 커널을
//! 참조 스캔과 출력 계약 변경 없이 제공하는 ADDITIVE 모듈이다:
//! * [`gdn_symmetric_step`] — 대칭 비확장 소거 커널(단위 키, `β∈(0,2)`, `α∈(0,1)`).
//! * [`wy_chunk_operator`] / [`compose_wy_baton`] — 어파인 WY 배턴 합성(공유 16채널).
//! * [`StratifiedVmfRoleBank`] — 역할·특성 계층화 von Mises-Fisher 다중 프로토타입.
//! * [`koopman_spectral_guard`] — 쌍선형 Koopman 합동 스펙트럼 가드.
//!
//! 모든 커널은 f64 참조 구현이며 결정론적이다. fused WY/FlashMask 커널로 무계약 교체 가능하다.

use core::mem::size_of;

use premium_discount_schema::team_wire::{
    is_quota_d_protected, MetaTeamBatonCarry, StratifiedTeamDescriptor, StratifiedVmfSlotWire,
    ZeroFp16Q8Block, PROTECTED_ACCESSIBLE_TRAITS,
};

pub const GDN_DV: usize = 64;
pub const GDN_DK: usize = 64;
pub const GDN_SHARED_CH: usize = 16;

/// 대칭 비확장 Gated-Delta 한 스텝 (고정 64×64 상태).
pub fn gdn_symmetric_step_inplace(
    state: &mut [[f32; GDN_DK]; GDN_DV],
    k_raw: &[f32; GDN_DK],
    v: &[f32; GDN_DV],
    alpha: f32,
    beta: f32,
) {
    let alpha = alpha.clamp(0.0, 1.0);
    let beta = beta.clamp(0.0, 2.0);
    let norm_sq: f32 = k_raw.iter().map(|x| x * x).sum();
    if norm_sq <= 1e-12 {
        for row in state.iter_mut() {
            for x in row.iter_mut() {
                *x *= alpha;
            }
        }
        return;
    }
    let inv = norm_sq.sqrt().recip();
    let mut k = [0.0f32; GDN_DK];
    for c in 0..GDN_DK {
        k[c] = k_raw[c] * inv;
    }
    for r in 0..GDN_DV {
        let mut sk = 0.0f32;
        for c in 0..GDN_DK {
            sk += state[r][c] * k[c];
        }
        for c in 0..GDN_DK {
            state[r][c] = alpha * (state[r][c] - beta * sk * k[c]) + beta * v[r] * k[c];
        }
    }
}

/// 행렬 곱 `A(m×k) · B(k×n)`.
fn mat_mul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = a.len();
    let k = b.len();
    let n = if k == 0 { 0 } else { b[0].len() };
    let mut out = vec![vec![0.0; n]; m];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i][p];
            if aip == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += aip * b[p][j];
            }
        }
    }
    out
}

fn transpose(a: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if a.is_empty() {
        return Vec::new();
    }
    let m = a.len();
    let n = a[0].len();
    let mut out = vec![vec![0.0; m]; n];
    for i in 0..m {
        for j in 0..n {
            out[j][i] = a[i][j];
        }
    }
    out
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        out[i][i] = 1.0;
    }
    out
}

fn frobenius(a: &[Vec<f64>]) -> f64 {
    a.iter().flat_map(|r| r.iter()).map(|x| x * x).sum::<f64>().sqrt()
}

fn unit_vec(v: &[f64]) -> Vec<f64> {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n <= 1e-12 {
        return v.to_vec();
    }
    v.iter().map(|x| x / n).collect()
}

/// 대칭 비확장 Gated-Delta 소거 커널 한 스텝 (CN3-05).
///
/// `S_t = α S_{t-1}(I - β k̂ k̂ᵀ) + β v k̂ᵀ`, 단위 키 `‖k̂‖=1`, `β∈(0,2)`, `α∈(0,1)`.
/// 전이 연산자 `M = α(I - β k̂ k̂ᵀ)` 의 스펙트럼 노름은 `α·max(1,|1-β|) ≤ α < 1` 이므로
/// 무쓰기 구간에서 상태 노름이 발산하지 않고 단조 수축한다. `state` 는 `d_v×d_k` 행 우선.
pub fn gdn_symmetric_step(
    state: &mut [Vec<f64>],
    k: &[f64],
    v: &[f64],
    alpha: f64,
    beta: f64,
) {
    let d_v = state.len();
    if d_v == 0 {
        return;
    }
    let d_k = state[0].len();
    let k_hat = unit_vec(k);
    let alpha = alpha.clamp(0.0, 1.0);
    let beta = beta.clamp(0.0, 2.0);
    // state_k = S k̂  (d_v)
    let mut state_k = vec![0.0; d_v];
    for i in 0..d_v {
        state_k[i] = state[i].iter().zip(&k_hat).map(|(s, kv)| s * kv).sum();
    }
    // S ← α S + (-α β (S k̂) + β v) k̂ᵀ
    for i in 0..d_v {
        let coeff = -alpha * beta * state_k[i] + beta * v[i];
        for j in 0..d_k {
            state[i][j] = alpha * state[i][j] + coeff * k_hat[j];
        }
    }
}

/// 청크 어파인 WY 연산자 `T(S0) = S0·P + ΔS` (CN3-86).
///
/// 길이 C 청크의 Gated-Delta 전이를 Bischof-Van Loan WY 표현 + 감쇠 누적곱 `γ_t=∏α` 로
/// 축약한다. 참조 스캔과 배정밀도 오차 이내로 일치한다.
///
/// * `keys`: C×d_k (행이 `k_tᵀ`, 단위 노름 권장)
/// * `values`: C×d_v
/// * `alphas`,`betas`: 길이 C
///
/// 반환 `(P, ΔS)` 는 `d_k×d_k`, `d_v×d_k`.
pub fn wy_chunk_operator(
    keys: &[Vec<f64>],
    values: &[Vec<f64>],
    alphas: &[f64],
    betas: &[f64],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let c = keys.len();
    let d_k = keys[0].len();
    let d_v = values[0].len();
    // 감쇠 누적곱 γ_t.
    let mut gamma = vec![1.0; c];
    let mut acc = 1.0;
    for t in 0..c {
        acc *= alphas[t];
        gamma[t] = acc;
    }
    let gamma_c = acc;
    // L = strictLower(diag(β) K Kᵀ), M = I + L.
    let kk_t = mat_mul(keys, &transpose(keys));
    let mut m_mat = identity(c);
    for t in 0..c {
        for s in 0..t {
            m_mat[t][s] = betas[t] * kk_t[t][s];
        }
    }
    // T_wy = M⁻¹ diag(β): 단위 하삼각 forward substitution.
    let mut t_wy = vec![vec![0.0; c]; c];
    for col in 0..c {
        // M x = e_col * β_col
        let mut x = vec![0.0; c];
        for t in 0..c {
            let rhs = if t == col { betas[col] } else { 0.0 };
            let mut sum = rhs;
            for s in 0..t {
                sum -= m_mat[t][s] * x[s];
            }
            x[t] = sum; // M[t][t] = 1
        }
        for t in 0..c {
            t_wy[t][col] = x[t];
        }
    }
    // W = T_wy · K  (C×d_k)
    let w = mat_mul(&t_wy, keys);
    // P = γ_C (I - Wᵀ K)
    let wt_k = mat_mul(&transpose(&w), keys);
    let mut p = identity(d_k);
    for i in 0..d_k {
        for j in 0..d_k {
            p[i][j] = gamma_c * (p[i][j] - wt_k[i][j]);
        }
    }
    // Ṽ_t = (γ_C/γ_t) v_t, U = T_wy · Ṽ, ΔS = Uᵀ K.
    let v_tilde: Vec<Vec<f64>> = (0..c)
        .map(|t| values[t].iter().map(|x| x * (gamma_c / gamma[t])).collect())
        .collect();
    let u = mat_mul(&t_wy, &v_tilde);
    let delta_s = mat_mul(&transpose(&u), keys);
    let _ = d_v;
    (p, delta_s)
}

/// 어파인 연산자 적용 `T(S0) = S0·P + ΔS`.
pub fn apply_affine(s0: &[Vec<f64>], p: &[Vec<f64>], delta_s: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut out = mat_mul(s0, p);
    for i in 0..out.len() {
        for j in 0..out[0].len() {
            out[i][j] += delta_s[i][j];
        }
    }
    out
}

/// 참조 순차 스캔 (CN3-86 패리티 기준). `S_t = α_t S_{t-1}(I-β_t k_t k_tᵀ)+β_t v_t k_tᵀ`.
pub fn gdn_reference_scan(
    s0: &[Vec<f64>],
    keys: &[Vec<f64>],
    values: &[Vec<f64>],
    alphas: &[f64],
    betas: &[f64],
) -> Vec<Vec<f64>> {
    let mut state = s0.to_vec();
    for t in 0..keys.len() {
        gdn_symmetric_step(&mut state, &keys[t], &values[t], alphas[t], betas[t]);
    }
    state
}

/// 역할 직교 WY-배턴 합성 (CN3-86). 상류 상태 `s_a` 에 하류 청크 연산자를 적용하되
/// 공유 채널(`shared_channels`, 예: 0..16)만 배턴으로 전달하고 사적 채널은 격리한다.
/// `s_a` 와 하류 연산자는 같은 d_k 를 쓴다. 반환은 합성된 팀 상태.
pub fn compose_wy_baton(
    s_a: &[Vec<f64>],
    keys_b: &[Vec<f64>],
    values_b: &[Vec<f64>],
    alphas_b: &[f64],
    betas_b: &[f64],
    shared_channels: usize,
) -> Vec<Vec<f64>> {
    let (p, delta_s) = wy_chunk_operator(keys_b, values_b, alphas_b, betas_b);
    let full = apply_affine(s_a, &p, &delta_s);
    let d_k = s_a[0].len();
    let shared = shared_channels.min(d_k);
    // 공유 채널만 하류 갱신을 수용하고 사적 채널은 상류 상태를 보존한다.
    let mut out = s_a.to_vec();
    for i in 0..out.len() {
        for j in 0..shared {
            out[i][j] = full[i][j];
        }
    }
    out
}

/// Q8_0 단일 블록(32원소) 인코딩: f32 스케일 + i8. 제로-FP16 규약.
pub fn encode_q8_block(block: &[f64]) -> (f32, Vec<i8>) {
    let amax = block.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    let scale = (amax / 127.0) as f32;
    let inv = if scale > 0.0 { 1.0 / scale as f64 } else { 0.0 };
    let q = block
        .iter()
        .map(|x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (scale, q)
}

/// Q8_0 블록 디코딩.
pub fn decode_q8_block(scale: f32, q: &[i8]) -> Vec<f64> {
    q.iter().map(|&v| v as f64 * scale as f64).collect()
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

/// 배턴 carry 의 Q8_0 왕복 코사인 (CN3-86, ≥0.999). 상태의 공유 채널 슬라이스를
/// 32원소 블록으로 양자화한 뒤 복원해 원본과의 코사인을 낸다.
pub fn baton_q8_cosine(state: &[Vec<f64>], shared_channels: usize) -> f64 {
    let mut original = Vec::new();
    let mut restored = Vec::new();
    for row in state {
        for &v in row.iter().take(shared_channels) {
            original.push(v);
        }
    }
    for chunk in original.chunks(32) {
        let (scale, q) = encode_q8_block(chunk);
        restored.extend(decode_q8_block(scale, &q));
    }
    cosine(&original, &restored)
}

/// 지정 계층(`layer_idx` 0/1)의 공유 16채널 Q8_0 상태를 복원한다 (D-02, CN3-86).
pub fn unpack_baton_shared_layer(
    carry: &MetaTeamBatonCarry,
    layer_idx: usize,
    d_v: usize,
) -> Vec<Vec<f64>> {
    let need = d_v * MetaTeamBatonCarry::SHARED_CHANNELS;
    let mut flat: Vec<f64> = Vec::with_capacity(need);
    for b in carry.layer_blocks(layer_idx) {
        for &q in &b.qs {
            flat.push(b.scale as f64 * q as f64);
        }
    }
    flat.resize(need, 0.0);
    (0..d_v)
        .map(|i| flat[i * 16..(i + 1) * 16].to_vec())
        .collect()
}

/// 하위 호환: Layer 0 공유 상태만 주입한다. 실제 하류 전이까지 포함하려면
/// [`compose_wy_baton_layer_q8`] 를 사용한다.
pub fn unpack_baton_shared(carry: &MetaTeamBatonCarry, d_v: usize) -> Vec<Vec<f64>> {
    unpack_baton_shared_layer(carry, 0, d_v)
}

/// 계층별 어파인 WY-배턴 합성 (D-02, CN3-86).
///
/// 1) 캐리의 해당 계층 공유 16채널을 `s_a` 에 주입하고 사적 48채널은 보존한다.
/// 2) 하류 청크의 정확한 WY 연산자 `T(S)=S·P+ΔS` 를 계산한다.
/// 3) 공유 채널에만 `T` 를 적용하고 사적 채널은 상류 상태를 유지한다.
#[allow(clippy::too_many_arguments)]
pub fn compose_wy_baton_layer_q8(
    s_a: &[Vec<f64>],
    carry: &MetaTeamBatonCarry,
    layer_idx: usize,
    keys_b: &[Vec<f64>],
    values_b: &[Vec<f64>],
    alphas_b: &[f64],
    betas_b: &[f64],
    shared_channels: usize,
) -> Vec<Vec<f64>> {
    let mut base = s_a.to_vec();
    if base.is_empty() {
        return base;
    }
    let shared_state = unpack_baton_shared_layer(carry, layer_idx, base.len());
    for i in 0..base.len() {
        let cols = base[i].len().min(shared_channels).min(16);
        for j in 0..cols {
            base[i][j] = shared_state[i][j];
        }
    }
    if keys_b.is_empty() {
        return base;
    }
    let (p, delta_s) = wy_chunk_operator(keys_b, values_b, alphas_b, betas_b);
    let transformed = apply_affine(&base, &p, &delta_s);
    let mut out = base;
    let shared_cols = shared_channels.min(MetaTeamBatonCarry::SHARED_CHANNELS);
    for i in 0..out.len() {
        let cols = out[i].len().min(shared_cols);
        for j in 0..cols {
            out[i][j] = transformed[i][j];
        }
    }
    out
}

/// HandoffBaton 캐리만 적용하는 하위 호환 진입점 (Layer 0).
pub fn apply_baton_carry(
    s_a: &[Vec<f64>],
    carry: &MetaTeamBatonCarry,
) -> Vec<Vec<f64>> {
    let mut out = s_a.to_vec();
    if out.is_empty() {
        return out;
    }
    let shared = unpack_baton_shared_layer(carry, 0, out.len());
    for i in 0..out.len() {
        let cols = out[i].len().min(16);
        for j in 0..cols {
            out[i][j] = shared[i][j];
        }
    }
    out
}

/// 역할·특성 계층화 von Mises-Fisher 다중 프로토타입 뱅크 (CN3-86).
///
/// 256차원 단위 초구 위의 K 슬롯 혼합. 슬롯 1은 보호 접근성(Quota D) 전용으로 고정 예약된다.
/// 새 관측은 최대 코사인 슬롯이 `merge_cos`(0.86) 이상이면 구면 EMA 병합, 미만이면 빈 슬롯
/// 할당 또는 저가중치 미확정 슬롯 교체. [`StratifiedVmfRoleBank::evaluate`] 는 호환 슬롯에 대한
/// 최대 코사인을 내며 L0BridgeGate 임계치 0.80 에서 진양성 통과/하드 네거티브 기각을 판정한다.
#[derive(Debug, Clone)]
pub struct StratifiedVmfRoleBank<const K: usize> {
    /// 슬롯 방향 벡터(단위).
    pub mu: Vec<[f64; 256]>,
    /// 집중도 κ (Banerjee 근사).
    pub kappa: Vec<f64>,
    /// 혼합 비중.
    pub pi: Vec<f64>,
    /// 특성 비트마스크.
    pub trait_mask: Vec<u16>,
    /// 지수 감쇠 가중치.
    pub weight: Vec<f64>,
    /// 보호 접근성 슬롯 인덱스(기본 1).
    pub protected_slot: usize,
}

/// 보호 접근성 특성 비트 (Quota D, 기존 `portfolio.rs` 와 동일한 0x0003).
pub const TRAIT_PROTECTED_ACCESSIBLE: u16 = PROTECTED_ACCESSIBLE_TRAITS;
/// 와이어 슬롯당 바이트: 256 i8 + 48 B 메타데이터.
pub const VMF_SLOT_WIRE_BYTES: usize = 304;
/// 와이어 헤더 바이트.
pub const VMF_HEADER_BYTES: usize = 32;

impl<const K: usize> StratifiedVmfRoleBank<K> {
    pub fn new() -> Self {
        Self {
            mu: vec![[0.0; 256]; K],
            kappa: vec![0.0; K],
            pi: vec![0.0; K],
            trait_mask: vec![0; K],
            weight: vec![0.0; K],
            protected_slot: 1.min(K.saturating_sub(1)),
        }
    }

    /// 와이어 레이아웃 크기: K=3 → 944 B, K=4 → 1,248 B.
    pub const fn wire_bytes() -> usize {
        VMF_HEADER_BYTES + K * VMF_SLOT_WIRE_BYTES
    }

    fn max_cos_slot(&self, x: &[f64; 256], traits: u16) -> (usize, f64) {
        let mut best = 0;
        let mut best_cos = f64::NEG_INFINITY;
        for s in 0..K {
            // 보호 슬롯은 Quota D(0x0003) 관측만, 비보호 슬롯은 비보호 관측만 수용.
            let is_protected_obs = is_quota_d_protected(traits);
            let is_protected_slot = s == self.protected_slot;
            if is_protected_obs != is_protected_slot {
                continue;
            }
            if self.weight[s] <= 0.0 {
                continue;
            }
            let c = cosine(&self.mu[s], x);
            if c > best_cos {
                best_cos = c;
                best = s;
            }
        }
        (best, best_cos)
    }

    /// 관측 흡수. `merge_cos` 이상이면 구면 EMA 병합, 아니면 빈/저가중치 슬롯 할당.
    pub fn observe(&mut self, x: &[f64; 256], traits: u16, merge_cos: f64) {
        let xu = unit_vec(x);
        let mut x_arr = [0.0; 256];
        x_arr.copy_from_slice(&xu);
        // 감쇠.
        for s in 0..K {
            self.weight[s] *= 0.98;
        }
        let (slot, c) = self.max_cos_slot(&x_arr, traits);
        let target = if c >= merge_cos && self.weight[slot] > 0.0 {
            slot
        } else {
            // 빈 슬롯 우선, 없으면 최저 가중치 미확정 슬롯.
            let prot_obs = is_quota_d_protected(traits);
            let empty = (0..K).find(|&s| {
                (s == self.protected_slot) == prot_obs && self.weight[s] <= 0.0
            });
            match empty {
                Some(s) => s,
                None => (0..K)
                    .filter(|&s| (s == self.protected_slot) == prot_obs)
                    .min_by(|&a, &b| self.weight[a].total_cmp(&self.weight[b]))
                    .unwrap_or(slot),
            }
        };
        // 구면 EMA 병합 (α=0.35).
        let alpha = 0.35;
        let mut merged = [0.0; 256];
        for i in 0..256 {
            merged[i] = (1.0 - alpha) * self.mu[target][i] + alpha * x_arr[i];
        }
        let mu = unit_vec(&merged);
        self.mu[target].copy_from_slice(&mu);
        self.trait_mask[target] |= traits;
        self.weight[target] += 1.0;
        // Banerjee κ 근사: R̄ 를 가중치로 근사 (집중도 대리).
        let r_bar = (self.weight[target] / (self.weight[target] + 1.0)).min(0.999);
        let d = 256.0;
        self.kappa[target] = r_bar * (d - r_bar * r_bar) / (1.0 - r_bar * r_bar);
        let total: f64 = self.weight.iter().sum();
        for s in 0..K {
            self.pi[s] = if total > 0.0 { self.weight[s] / total } else { 0.0 };
        }
    }

    /// 호환 슬롯 최대 코사인 (L0BridgeGate 평가).
    pub fn evaluate(&self, x: &[f64; 256], traits: u16) -> f64 {
        let (_, c) = self.max_cos_slot(x, traits);
        if c.is_finite() {
            c
        } else {
            0.0
        }
    }

    /// 런타임 f64 뱅크를 944 B 와이어 디스크립터로 직렬화한다 (CN3-86).
    pub fn export_wire_descriptor(
        &self,
        cp_hash20: [u8; 20],
        epoch_scope_tag: [u8; 8],
        cohort_commits: u16,
    ) -> StratifiedTeamDescriptor {
        let mut desc = StratifiedTeamDescriptor::empty(cp_hash20, epoch_scope_tag);
        for s in 0..3.min(K) {
            if self.weight[s] <= 0.0 {
                continue;
            }
            desc.active_mask |= 1u8 << s;
            let mut blocks = [ZeroFp16Q8Block::default(); 8];
            for (b, block) in blocks.iter_mut().enumerate() {
                let mut seg = [0.0f32; 32];
                for i in 0..32 {
                    seg[i] = self.mu[s][b * 32 + i] as f32;
                }
                *block = ZeroFp16Q8Block::quantize(&seg);
            }
            desc.slots[s] = StratifiedVmfSlotWire {
                mu_q8: blocks,
                kappa: self.kappa[s] as f32,
                weight: self.weight[s] as f32,
                hits: self.weight[s].round().max(0.0) as u32,
                trait_mask: self.trait_mask[s],
                role_id: s as u8,
                active: 1,
            };
        }
        let _ = cohort_commits; // 헤더 확장 시 사용; 현재 레이아웃은 32 B 고정
        desc
    }
}

impl<const K: usize> Default for StratifiedVmfRoleBank<K> {
    fn default() -> Self {
        Self::new()
    }
}

/// 4역할 직교 Rank-8 Q8_0 어댑터 샤드 (8,704 B × 4 = 34,816 B = 34.00 KiB, CN3-06).
#[derive(Debug, Clone)]
#[repr(C)]
pub struct RoleRank8Q8Shard {
    pub scales_f32: [f32; 128],
    pub weights_i8: [i8; 8192],
}

impl Default for RoleRank8Q8Shard {
    fn default() -> Self {
        Self {
            scales_f32: [0.0; 128],
            weights_i8: [0; 8192],
        }
    }
}

#[derive(Debug, Clone, Default)]
#[repr(C)]
pub struct OrthogonalRoleAdapterBank34K {
    pub roles: [RoleRank8Q8Shard; 4],
}

const _: () = assert!(size_of::<RoleRank8Q8Shard>() == 8704);
const _: () = assert!(size_of::<OrthogonalRoleAdapterBank34K>() == 34816);

impl OrthogonalRoleAdapterBank34K {
    pub const RESIDENT_BYTES: usize = 34816;

    pub fn apply_role_delta(
        &self,
        role_id: usize,
        backbone_x384: &[f32; 384],
        h_out384: &mut [f32; 384],
        z_bridge256: &mut [f32; 256],
    ) {
        let shard = &self.roles[role_id.min(3)];
        let mut latent = [0.0f32; 8];
        for r in 0..8 {
            let mut acc = 0.0f32;
            for blk in 0..6 {
                let b_idx = r * 6 + blk;
                let sc = shard.scales_f32[b_idx];
                let w_base = b_idx * 64;
                let x_base = blk * 64;
                let mut sub_acc = 0.0f32;
                for k in 0..64 {
                    sub_acc += shard.weights_i8[w_base + k] as f32 * backbone_x384[x_base + k];
                }
                acc += sc * sub_acc;
            }
            latent[r] = acc;
        }
        for blk in 0..48 {
            let sc = shard.scales_f32[48 + blk];
            let w_base = 3072 + blk * 64;
            let row0 = blk * 8;
            for rr in 0..8 {
                let mut sub_acc = 0.0f32;
                let r_off = w_base + rr * 8;
                for c in 0..8 {
                    sub_acc += shard.weights_i8[r_off + c] as f32 * latent[c];
                }
                h_out384[row0 + rr] += sc * sub_acc;
            }
        }
        for blk in 0..32 {
            let sc = shard.scales_f32[96 + blk];
            let w_base = 6144 + blk * 64;
            let row0 = blk * 8;
            for rr in 0..8 {
                let mut sub_acc = 0.0f32;
                let r_off = w_base + rr * 8;
                for c in 0..8 {
                    sub_acc += shard.weights_i8[r_off + c] as f32 * latent[c];
                }
                z_bridge256[row0 + rr] += sc * sub_acc;
            }
        }
    }
}

/// 거듭제곱법으로 대칭 행렬의 최대 특이값(스펙트럼 노름)을 추정한다.
fn spectral_norm_symmetric(a: &[Vec<f64>], iters: usize) -> f64 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    let mut v = vec![1.0 / (n as f64).sqrt(); n];
    let mut lambda = 0.0;
    for _ in 0..iters {
        let mut w = vec![0.0; n];
        for i in 0..n {
            w[i] = a[i].iter().zip(&v).map(|(x, y)| x * y).sum();
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-15 {
            return 0.0;
        }
        v = w.iter().map(|x| x / norm).collect();
        lambda = norm;
    }
    lambda
}

/// 쌍선형 Koopman 합동 스펙트럼 가드 (CN3-06).
///
/// 자율 행렬 `A` 와 제어 텐서 `B_k`(각 state×state)에 대해 동시 제어 버스트
/// `‖u‖_∞ ≤ u_max` 시 유효 전이 `A + Σ u_k B_k` 의 최대 특이값이 `bound`(0.999) 을
/// 넘지 않도록 제어 텐서를 균등 스케일링한다. 반환은 스케일 인자(≤1).
///
/// 보수적 상한 `σ_max(A) + u_max Σ σ_max(B_k) ≤ bound` 을 사용한다.
pub fn koopman_spectral_guard(
    a: &[Vec<f64>],
    b: &[Vec<Vec<f64>>],
    u_max: f64,
    bound: f64,
) -> f64 {
    let sigma_a = spectral_norm_symmetric(a, 200);
    let sigma_b_sum: f64 = b.iter().map(|bk| spectral_norm_symmetric(bk, 100)).sum();
    let budget = (bound - sigma_a).max(0.0);
    let denom = u_max * sigma_b_sum;
    if denom <= 1e-15 {
        return 1.0;
    }
    (budget / denom).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(seed: &mut u64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 40) as f64 / (1u64 << 24) as f64) - 0.5
            })
            .collect()
    }

    /// CN3-05: 대칭 비확장 GDN 은 200스텝 무쓰기에서 발산하지 않고 단조 수축.
    #[test]
    fn symmetric_gdn_contracts_over_no_write_horizon() {
        let d = 16;
        let mut state = vec![vec![0.0; d]; d];
        // 초기 상태 주입.
        let mut seed = 7;
        for i in 0..d {
            state[i] = lcg_vec(&mut seed, d);
        }
        let initial = frobenius(&state);
        let k = unit_vec(&lcg_vec(&mut seed, d));
        let alpha = 0.977;
        let mut prev = initial;
        for _ in 0..200 {
            // 무쓰기: v=0, beta=0 → S ← α S.
            gdn_symmetric_step(&mut state, &k, &vec![0.0; d], alpha, 0.0);
            let n = frobenius(&state);
            assert!(n <= prev + 1e-9, "단조 수축");
            prev = n;
        }
        let final_norm = frobenius(&state);
        assert!(final_norm < initial, "수축 {final_norm} < {initial}");
        assert!(final_norm < 1.0, "발산 없음 (비대칭 1.36e14 대조)");
    }

    /// CN3-86: 어파인 WY 연산자가 참조 순차 스캔과 배정밀도 일치.
    #[test]
    fn wy_operator_matches_reference_scan() {
        let (d_k, d_v, c) = (8, 8, 4);
        let mut seed = 11;
        let s0: Vec<Vec<f64>> = (0..d_v).map(|_| lcg_vec(&mut seed, d_k)).collect();
        let keys: Vec<Vec<f64>> = (0..c).map(|_| unit_vec(&lcg_vec(&mut seed, d_k))).collect();
        let values: Vec<Vec<f64>> = (0..c).map(|_| lcg_vec(&mut seed, d_v)).collect();
        let alphas = vec![0.95; c];
        let betas = vec![0.6; c];

        let reference = gdn_reference_scan(&s0, &keys, &values, &alphas, &betas);
        let (p, ds) = wy_chunk_operator(&keys, &values, &alphas, &betas);
        let wy = apply_affine(&s0, &p, &ds);
        let mut max_err = 0.0f64;
        for i in 0..d_v {
            for j in 0..d_k {
                max_err = max_err.max((reference[i][j] - wy[i][j]).abs());
            }
        }
        assert!(max_err < 1e-10, "WY ↔ 참조 스캔 최대 오차 {max_err}");
    }

    /// CN3-86: 2청크 WY 합성 T_B(T_A(S0)) 이 전체 순차 스캔과 일치.
    #[test]
    fn two_chunk_wy_composition_matches_full_scan() {
        let (d_k, d_v) = (8, 8);
        let mut seed = 23;
        let s0: Vec<Vec<f64>> = (0..d_v).map(|_| lcg_vec(&mut seed, d_k)).collect();
        let keys: Vec<Vec<f64>> = (0..6).map(|_| unit_vec(&lcg_vec(&mut seed, d_k))).collect();
        let values: Vec<Vec<f64>> = (0..6).map(|_| lcg_vec(&mut seed, d_v)).collect();
        let alphas = vec![0.96; 6];
        let betas = vec![0.5; 6];

        let full = gdn_reference_scan(&s0, &keys, &values, &alphas, &betas);
        let (pa, dsa) = wy_chunk_operator(&keys[..3], &values[..3], &alphas[..3], &betas[..3]);
        let mid = apply_affine(&s0, &pa, &dsa);
        let (pb, dsb) = wy_chunk_operator(&keys[3..], &values[3..], &alphas[3..], &betas[3..]);
        let composed = apply_affine(&mid, &pb, &dsb);
        let mut max_err = 0.0f64;
        for i in 0..d_v {
            for j in 0..d_k {
                max_err = max_err.max((full[i][j] - composed[i][j]).abs());
            }
        }
        assert!(max_err < 1e-10, "2청크 합성 오차 {max_err}");
    }

    /// CN3-86: 공유 16채널 배턴 Q8_0 왕복 코사인 ≥ 0.999, 사적 채널 격리.
    #[test]
    fn baton_q8_parity_and_private_channel_isolation() {
        let (d_k, d_v) = (64, 64);
        let mut seed = 31;
        let s_a: Vec<Vec<f64>> = (0..d_v).map(|_| lcg_vec(&mut seed, d_k)).collect();
        let keys: Vec<Vec<f64>> = (0..4).map(|_| unit_vec(&lcg_vec(&mut seed, d_k))).collect();
        let values: Vec<Vec<f64>> = (0..4).map(|_| lcg_vec(&mut seed, d_v)).collect();
        let alphas = vec![0.97; 4];
        let betas = vec![0.4; 4];

        let cos = baton_q8_cosine(&s_a, 16);
        assert!(cos >= 0.999, "Q8_0 배턴 코사인 {cos}");

        let composed = compose_wy_baton(&s_a, &keys, &values, &alphas, &betas, 16);
        // 사적 채널(16..64)은 상류 상태 그대로 보존.
        for i in 0..d_v {
            for j in 16..d_k {
                assert!((composed[i][j] - s_a[i][j]).abs() < 1e-12, "사적 채널 격리");
            }
        }
    }

    /// D-02: 계층별 캐리 주입 + 하류 WY 전이가 참조 스캔과 일치하고 사적 채널은 보존.
    #[test]
    fn d02_two_layer_wy_baton_matches_reference_and_isolates_private() {
        use premium_discount_schema::team_wire::MetaTeamBatonCarry;
        let (d_v, d_k) = (64, 64);
        let mut seed = 77;
        let s_a: Vec<Vec<f64>> = (0..d_v).map(|_| lcg_vec(&mut seed, d_k)).collect();
        let keys: Vec<Vec<f64>> = (0..3).map(|_| unit_vec(&lcg_vec(&mut seed, d_k))).collect();
        let values: Vec<Vec<f64>> = (0..3).map(|_| lcg_vec(&mut seed, d_v)).collect();
        let alphas = vec![0.95; 3];
        let betas = vec![0.5; 3];

        let mut blocks = [ZeroFp16Q8Block { scale: 0.0, qs: [0; 32] }; 64];
        for (layer, base_value) in [(0usize, 0.1f32), (1, -0.2f32)] {
            for b in 0..32 {
                let arr = [base_value + (b as f32) * 0.001; 32];
                blocks[layer * 32 + b] = ZeroFp16Q8Block::quantize(&arr);
            }
        }
        let carry = MetaTeamBatonCarry {
            source_cp_hash20: [0; 20],
            target_cp_hash20: [0; 20],
            epoch_scope_tag: [0; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: 16,
            flags: 0,
            reserved: [0; 8],
            blocks,
        };

        for layer in 0..2 {
            let shared = unpack_baton_shared_layer(&carry, layer, d_v);
            let mut base = s_a.clone();
            for i in 0..d_v {
                for j in 0..16 {
                    base[i][j] = shared[i][j];
                }
            }
            let expected_full = gdn_reference_scan(&base, &keys, &values, &alphas, &betas);
            let got = compose_wy_baton_layer_q8(&s_a, &carry, layer, &keys, &values, &alphas, &betas, 16);
            for i in 0..d_v {
                for j in 0..d_k {
                    let want = if j < 16 { expected_full[i][j] } else { s_a[i][j] };
                    assert!((got[i][j] - want).abs() < 1e-10, "layer={layer} i={i} j={j}");
                }
            }
        }
    }

    /// D-02: HandoffBaton 디스패치가 공유 16채널만 병합하고 사적 48채널은 격리 보존.
    #[test]
    fn handoff_baton_dispatch_merges_shared_isolates_private() {
        use premium_discount_schema::team_wire::{MetaTeamBatonCarry, ZeroFp16Q8Block};
        let (d_v, d_k) = (64, 64);
        let mut seed = 51;
        let s_a: Vec<Vec<f64>> = (0..d_v).map(|_| lcg_vec(&mut seed, d_k)).collect();
        // 목표 공유 상태(64×16)를 Q8_0 32블록으로 인코딩한 캐리.
        let target: Vec<f64> = (0..d_v * 16).map(|i| (i as f64 * 0.13).cos() * 0.4).collect();
        let mut blocks = [ZeroFp16Q8Block { scale: 0.0, qs: [0; 32] }; 64];
        for (b, chunk) in blocks.iter_mut().zip(target.chunks(32)) {
            let mut arr = [0.0f32; 32];
            for (a, v) in arr.iter_mut().zip(chunk) {
                *a = *v as f32;
            }
            *b = ZeroFp16Q8Block::quantize(&arr);
        }
        let carry = MetaTeamBatonCarry {
            source_cp_hash20: [0; 20],
            target_cp_hash20: [0; 20],
            epoch_scope_tag: [0; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: 16,
            flags: 0,
            reserved: [0; 8],
            blocks,
        };
        let out = apply_baton_carry(&s_a, &carry);
        for i in 0..d_v {
            // 사적 채널(16..64)은 상류 상태 그대로.
            for j in 16..d_k {
                assert!((out[i][j] - s_a[i][j]).abs() < 1e-12, "사적 채널 격리");
            }
            // 공유 채널은 캐리 디코딩 값과 양자화 오차 내 일치.
            for j in 0..16 {
                let want = target[i * 16 + j];
                assert!((out[i][j] - want).abs() < 0.01, "공유 채널 병합 {} vs {}", out[i][j], want);
            }
        }
    }

    /// CN3-86: 계층화 vMF(K=3) 와이어 944 B, 직교 역할 진양성 통과·하드 네거티브 기각.
    #[test]
    fn stratified_vmf_gate_passes_roles_rejects_hard_negative() {
        assert_eq!(StratifiedVmfRoleBank::<3>::wire_bytes(), 944);
        assert_eq!(StratifiedVmfRoleBank::<4>::wire_bytes(), 1248);
        let mut bank = StratifiedVmfRoleBank::<3>::new();
        // 공유 업무 코어 u0 + 직교 역할 축 u1.
        let mut u0 = [0.0; 256];
        let mut u1 = [0.0; 256];
        u0[0] = 1.0;
        u1[1] = 1.0;
        let role_a: Vec<f64> = (0..256).map(|i| 0.62 * u0[i] + 0.785 * u1[i]).collect();
        let role_b: Vec<f64> = (0..256).map(|i| 0.62 * u0[i] - 0.785 * u1[i]).collect();
        let mut a = [0.0; 256];
        let mut b = [0.0; 256];
        a.copy_from_slice(&unit_vec(&role_a));
        b.copy_from_slice(&unit_vec(&role_b));
        // 비보호 역할 관측(슬롯 0, 2).
        for _ in 0..3 {
            bank.observe(&a, 0, 0.86);
            bank.observe(&b, 0, 0.86);
        }
        let gate = 0.80;
        assert!(bank.evaluate(&a, 0) >= gate, "Role A 진양성 통과");
        assert!(bank.evaluate(&b, 0) >= gate, "Role B 진양성 통과");
        // 하드 네거티브: 공유 배경 u0 와 강하게 정렬된 엉뚱한 버튼.
        let mut hard = [0.0; 256];
        hard[0] = 1.0;
        assert!(bank.evaluate(&hard, 0) < gate, "동일 화면 하드 네거티브 기각");
    }

    /// Quota D 는 0x0003 두 비트가 모두 있어야 보호 슬롯을 사용한다.
    #[test]
    fn quota_d_v3_bank_requires_both_bits_and_exports_944b() {
        let mut bank = StratifiedVmfRoleBank::<3>::new();
        let mut z = [0.0f64; 256];
        z[0] = 1.0;
        bank.observe(&z, PROTECTED_ACCESSIBLE_TRAITS, 0.86);
        assert_eq!(bank.max_cos_slot(&z, PROTECTED_ACCESSIBLE_TRAITS).0, 1);
        assert_eq!(bank.evaluate(&z, PROTECTED_ACCESSIBLE_TRAITS) > 0.99, true);
        assert_eq!(bank.evaluate(&z, 0x0001), 0.0);
        let desc = bank.export_wire_descriptor([1; 20], [2; 8], 5);
        assert_eq!(core::mem::size_of_val(&desc), 944);
        assert_eq!(desc.active_mask & 0b010, 0b010);
    }

    /// CN3-06: Koopman 스펙트럼 가드가 동시 제어 버스트를 0.999 이내로 묶는다.
    #[test]
    fn koopman_guard_bounds_burst_spectral_radius() {
        let n = 8;
        // 자율 행렬 A: 대각 0.9 (σ_max=0.9).
        let mut a = vec![vec![0.0; n]; n];
        for i in 0..n {
            a[i][i] = 0.9;
        }
        // 제어 텐서 B_k: 큰 게인(0.5) 8채널.
        let b: Vec<Vec<Vec<f64>>> = (0..8)
            .map(|_| {
                let mut bk = vec![vec![0.0; n]; n];
                for i in 0..n {
                    bk[i][i] = 0.5;
                }
                bk
            })
            .collect();
        let u_max = 1.0;
        let bound = 0.999;
        let scale = koopman_spectral_guard(&a, &b, u_max, bound);
        assert!(scale < 1.0, "버스트 시 제어 텐서 스케일링 필요");
        // 스케일 후 보수적 상한 검증.
        let sigma_a = spectral_norm_symmetric(&a, 200);
        let sigma_b_sum: f64 = b.iter().map(|bk| spectral_norm_symmetric(bk, 100) * scale).sum();
        let effective = sigma_a + u_max * sigma_b_sum;
        assert!(effective <= bound + 1e-6, "유효 최대 특이값 {effective} <= 0.999");
    }
}
