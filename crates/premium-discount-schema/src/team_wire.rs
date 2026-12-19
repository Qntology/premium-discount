//! Team-Distill v3 제로-FP16 Q8_0 고정 바이트 와이어 ABI (CN3-01, CN3-86, CN3-88, D-02 수리).
//!
//! Tier 2 추론 엔진(McthHead, q8_cache, meta_runtime)의 저지연·저메모리 계약에 맞춰
//! 동적 힙 할당 없이 고정 크기 `#[repr(C)]` 패킷을 제공한다. 모든 크기는 컴파일 타임에
//! 단언되며 FP16 을 전혀 쓰지 않는다(f32 스케일 4 B + 32개 i8 = 36 B 블록).
//!
//! 정렬 패딩을 피하기 위해 이해상충 비트맵은 `u64` 대신 `[u8; 8]` 로 둔다(접근자 제공).
//! 이렇게 해야 `SkellamSecAggPacket124` 가 정확히 124 B 가 된다(`u64` 는 8 B 정렬을
//! 강제해 128 B 로 패딩된다).

use core::mem::size_of;
use core::ptr::write_volatile;
use core::sync::atomic::{compiler_fence, Ordering};

use serde::{Deserialize, Serialize};

/// `portfolio.rs` 의 Quota D 규약과 동일한 정준 보호 접근성 비트마스크.
pub const TRAIT_NO_FINE_GESTURE: u16 = 0x0001;
pub const TRAIT_TREE_ACCESSIBLE: u16 = 0x0002;
pub const TRAIT_ONE_HAND_SAFE: u16 = 0x0004;
pub const TRAIT_TACTILE_PROBED: u16 = 0x0008;
pub const PROTECTED_ACCESSIBLE_TRAITS: u16 = TRAIT_NO_FINE_GESTURE | TRAIT_TREE_ACCESSIBLE;
pub const TEAM_MEDOID_MIN_COHORT: u16 = 5;
pub const ORG_EXPORT_MIN_ACTIVE_COHORT: u16 = 3;

/// Quota D 는 두 보호 비트가 모두 있어야 한다(단일 비트 오분류 방지).
#[inline]
pub const fn is_quota_d_protected(trait_mask: u16) -> bool {
    (trait_mask & PROTECTED_ACCESSIBLE_TRAITS) == PROTECTED_ACCESSIBLE_TRAITS
}

/// 고정 레이아웃 숫자 구조체 전체를 휘발성 쓰기로 소거한다.
///
/// # Safety
/// `T` 는 모든 바이트가 0일 때 유효한 `#[repr(C)]` 숫자 구조체여야 한다.
#[inline]
pub unsafe fn volatile_zeroize_struct<T>(target: &mut T) {
    let ptr = (target as *mut T).cast::<u8>();
    for idx in 0..size_of::<T>() {
        // SAFETY: 호출자가 유효한 배타 참조를 제공했고 0..=size_of::<T>() 범위만 쓴다.
        unsafe { write_volatile(ptr.add(idx), 0u8) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// 슬라이스 전체 바이트를 휘발성 쓰기로 소거한다.
#[inline]
pub fn volatile_zeroize_slice<T: Copy>(buf: &mut [T]) {
    let ptr = buf.as_mut_ptr().cast::<u8>();
    let byte_len = core::mem::size_of_val(buf);
    for idx in 0..byte_len {
        // SAFETY: 숫자 슬라이스의 모든 비트 패턴 0은 유효하며 범위 내 쓰기다.
        unsafe { write_volatile(ptr.add(idx), 0u8) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// 제로-FP16 Q8_0 기본 블록: f32 스케일(4 B) + 32개 i8 가중치(32 B) = 정확히 36 Bytes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct ZeroFp16Q8Block {
    pub scale: f32,
    pub qs: [i8; 32],
}

impl Default for ZeroFp16Q8Block {
    fn default() -> Self {
        Self { scale: 0.0, qs: [0; 32] }
    }
}

impl ZeroFp16Q8Block {
    pub const BYTE_LEN: usize = 36;

    pub fn quantize(src: &[f32; 32]) -> Self {
        let mut amax = 0.0f32;
        for &v in src.iter() {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let mut qs = [0i8; 32];
        if scale > 0.0 {
            let inv = 1.0 / scale;
            for i in 0..32 {
                qs[i] = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
        Self { scale, qs }
    }

    pub fn dequantize(&self, dst: &mut [f32; 32]) {
        for i in 0..32 {
            dst[i] = self.scale * (self.qs[i] as f32);
        }
    }

    /// 프라이버시 인터럽트 시 휘발성 영점 소거 (최적화 제거 방지).
    #[inline]
    pub fn volatile_zeroize(&mut self) {
        // SAFETY: f32/i8 배열은 모든 비트 0이 유효하다.
        unsafe { volatile_zeroize_struct(self) };
    }
}

const _: () = assert!(size_of::<ZeroFp16Q8Block>() == ZeroFp16Q8Block::BYTE_LEN);
const _: () = assert!(ZeroFp16Q8Block::BYTE_LEN == 36);

/// 32차원 앵커-잔차 단일 블록 Q8_0 Skellam SecAgg 패킷 = 정확히 124 Bytes (CN3-88).
/// 레이아웃: 20 + 20 + 8 + 4 + 2 + 2 + 4 (헤더 60 B) + [u16; 32] (모듈러 페이로드 64 B) = 124 B.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct SkellamSecAggPacket124 {
    pub org_scope_hash20: [u8; 20],
    pub anchor_cp_hash20: [u8; 20],
    /// 이해상충 비트맵(리틀엔디언 u64). 정렬 패딩 회피용 [u8; 8].
    pub conflict_bitmap: [u8; 8],
    pub residual_clip_scale: f32,
    pub cohort_k: u16,
    pub flags: u16,
    pub epoch_id: u32,
    pub masked_mod65536: [u16; 32],
}

impl SkellamSecAggPacket124 {
    pub const WIRE_BYTES: usize = 60 + 32 * 2;
    pub const MAGIC: u32 = 0x534B_4C33;

    pub fn conflict_bitmap_u64(&self) -> u64 {
        u64::from_le_bytes(self.conflict_bitmap)
    }

    #[inline]
    pub fn volatile_zeroize(&mut self) {
        // SAFETY: 정수/배열 필드로만 구성된 repr(C) 패킷이다.
        unsafe { volatile_zeroize_struct(self) };
    }
}

const _: () = assert!(size_of::<SkellamSecAggPacket124>() == SkellamSecAggPacket124::WIRE_BYTES);
const _: () = assert!(SkellamSecAggPacket124::WIRE_BYTES == 124);

/// 팀→조직 연합 내보내기 정책 토큰 (CN3-88).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamScopeToken {
    pub org_id: String,
    pub team_id: String,
    pub declared_n: u16,
    pub active_cohort_n: u16,
    pub conflict_bitmap: u64,
    pub redline: bool,
}

impl TeamScopeToken {
    pub fn can_export_or_merge_with(&self, other: &Self) -> bool {
        if self.redline || other.redline {
            return false;
        }
        if self.org_id.is_empty() || self.org_id != other.org_id {
            return false;
        }
        if self.active_cohort_n < ORG_EXPORT_MIN_ACTIVE_COHORT
            || other.active_cohort_n < ORG_EXPORT_MIN_ACTIVE_COHORT
        {
            return false;
        }
        self.team_id == other.team_id || (self.conflict_bitmap & other.conflict_bitmap) == 0
    }
}

/// 256차원 단위 초구 vMF 프로토타입 단일 슬롯 = 8 × 36 B (288 B) + 16 B 메타 = 정확히 304 Bytes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct StratifiedVmfSlotWire {
    pub mu_q8: [ZeroFp16Q8Block; 8],
    pub kappa: f32,
    pub weight: f32,
    pub hits: u32,
    pub trait_mask: u16,
    pub role_id: u8,
    pub active: u8,
}

impl Default for StratifiedVmfSlotWire {
    fn default() -> Self {
        Self {
            mu_q8: [ZeroFp16Q8Block::default(); 8],
            kappa: 0.0,
            weight: 0.0,
            hits: 0,
            trait_mask: 0,
            role_id: 0,
            active: 0,
        }
    }
}

impl StratifiedVmfSlotWire {
    /// Q8_0 블록을 복원하고 단위 벡터로 정규화한다.
    pub fn unpack_unit_f32(&self) -> [f32; 256] {
        let mut out = [0.0f32; 256];
        let mut norm_sq = 0.0f32;
        for (b, block) in self.mu_q8.iter().enumerate() {
            let mut seg = [0.0f32; 32];
            block.dequantize(&mut seg);
            for i in 0..32 {
                let v = seg[i];
                out[b * 32 + i] = v;
                norm_sq += v * v;
            }
        }
        if norm_sq > 1e-12 {
            let inv = norm_sq.sqrt().recip();
            for v in &mut out {
                *v *= inv;
            }
        }
        out
    }
}

const _: () = assert!(size_of::<StratifiedVmfSlotWire>() == 304);

/// 계층화 vMF 팀 체크포인트 디스크립터 (K=3, Slot 1 Quota D 전용 고정) = 정확히 944 Bytes (CN3-86).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct StratifiedTeamDescriptor {
    pub cp_hash20: [u8; 20],
    pub epoch_scope_tag: [u8; 8],
    pub active_mask: u8,
    pub quota_d_pinned_slot: u8,
    pub reserved: u16,
    pub slots: [StratifiedVmfSlotWire; 3],
}

impl StratifiedTeamDescriptor {
    pub const WIRE_BYTES: usize = 32 + 3 * 304;
    pub const QUOTA_D_SLOT_IDX: usize = 1;

    pub fn empty(cp_hash20: [u8; 20], epoch_scope_tag: [u8; 8]) -> Self {
        Self {
            cp_hash20,
            epoch_scope_tag,
            active_mask: 0,
            quota_d_pinned_slot: Self::QUOTA_D_SLOT_IDX as u8,
            reserved: 0,
            slots: [StratifiedVmfSlotWire::default(); 3],
        }
    }

    /// 호출자 특성과 호환되는 활성 슬롯 중 최고 코사인을 낸다.
    /// 보호 슬롯은 `0x0003` 두 비트를 모두 가진 Quota D 호출자만 접근할 수 있다.
    pub fn evaluate_stratified_gate(
        &self,
        z256_obs: &[f32; 256],
        caller_trait_mask: u16,
        gate_cos_floor: f32,
    ) -> Option<(usize, f32)> {
        let norm_sq: f32 = z256_obs.iter().map(|v| v * v).sum();
        if norm_sq <= 1e-12 {
            return None;
        }
        let inv = norm_sq.sqrt().recip();
        let caller_protected = is_quota_d_protected(caller_trait_mask);
        let mut best: Option<(usize, f32)> = None;
        for idx in 0..3 {
            if (self.active_mask & (1u8 << idx)) == 0 {
                continue;
            }
            let slot = &self.slots[idx];
            if slot.active == 0 || (slot.hits == 0 && slot.weight <= 0.0) {
                continue;
            }
            let protected_slot = idx == self.quota_d_pinned_slot as usize;
            if (protected_slot || is_quota_d_protected(slot.trait_mask)) && !caller_protected {
                continue;
            }
            let mu = slot.unpack_unit_f32();
            let mut dot = 0.0f32;
            for d in 0..256 {
                dot += z256_obs[d] * inv * mu[d];
            }
            if dot >= gate_cos_floor && best.as_ref().is_none_or(|(_, c)| dot > *c) {
                best = Some((idx, dot));
            }
        }
        best
    }

    #[inline]
    pub fn volatile_zeroize(&mut self) {
        // SAFETY: 숫자 필드로만 구성된 repr(C) 구조체다.
        unsafe { volatile_zeroize_struct(self) };
    }
}

const _: () = assert!(size_of::<StratifiedTeamDescriptor>() == StratifiedTeamDescriptor::WIRE_BYTES);
const _: () = assert!(StratifiedTeamDescriptor::WIRE_BYTES == 944);

/// 역할 간 WY-배턴 캐리 패킷 = 64 B 헤더 + 2계층 × 32블록 × 36 B = 정확히 2,368 Bytes (CN3-86).
/// 16개 공유 채널 Q8_0 상태를 실어 나르며 48개 사적 역할 채널은 격리된다.
/// 바이너리 와이어 패킷이므로 JSON serde 대신 바이트 복사로 직렬화한다(64-블록 배열).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct MetaTeamBatonCarry {
    pub source_cp_hash20: [u8; 20],
    pub target_cp_hash20: [u8; 20],
    pub epoch_scope_tag: [u8; 8],
    pub role_id: u8,
    pub layer_count: u8,
    pub shared_channels: u16,
    pub flags: u32,
    pub reserved: [u8; 8],
    /// 2계층 × 32블록 = 64 블록.
    pub blocks: [ZeroFp16Q8Block; 64],
}

impl MetaTeamBatonCarry {
    pub const WIRE_BYTES: usize = 64 + 64 * 36;
    pub const SHARED_CHANNELS: usize = 16;
    pub const BLOCKS_PER_LAYER: usize = 32;

    /// `layer_idx` 0/1 의 32블록을 반환한다.
    pub fn layer_blocks(&self, layer_idx: usize) -> &[ZeroFp16Q8Block; 32] {
        assert!(layer_idx < 2, "MCTH-X has two Gated-Delta layers");
        let start = layer_idx * Self::BLOCKS_PER_LAYER;
        (&self.blocks[start..start + Self::BLOCKS_PER_LAYER])
            .try_into()
            .expect("32 Q8_0 blocks per layer")
    }

    /// 64×64 상태의 공유 16채널을 해당 계층 32블록에 패킹한다.
    pub fn pack_layer_shared16(&mut self, layer_idx: usize, state: &[[f32; 64]; 64]) {
        assert!(layer_idx < 2, "MCTH-X has two Gated-Delta layers");
        let base = layer_idx * Self::BLOCKS_PER_LAYER;
        let mut flat = [0.0f32; 64 * Self::SHARED_CHANNELS];
        for r in 0..64 {
            for c in 0..Self::SHARED_CHANNELS {
                flat[r * Self::SHARED_CHANNELS + c] = state[r][c];
            }
        }
        for b in 0..Self::BLOCKS_PER_LAYER {
            let mut seg = [0.0f32; 32];
            seg.copy_from_slice(&flat[b * 32..(b + 1) * 32]);
            self.blocks[base + b] = ZeroFp16Q8Block::quantize(&seg);
        }
    }

    /// 프라이버시 인터럽트(DualPlane) 시 헤더 포함 2,368 B 전체를 소거한다.
    pub fn volatile_zeroize(&mut self) {
        // SAFETY: 숫자 필드로만 구성된 repr(C) 구조체다.
        unsafe { volatile_zeroize_struct(self) };
    }
}

const _: () = assert!(size_of::<MetaTeamBatonCarry>() == MetaTeamBatonCarry::WIRE_BYTES);
const _: () = assert!(MetaTeamBatonCarry::WIRE_BYTES == 2368);

#[cfg(test)]
mod tests {
    use super::*;

    /// D-02: 고정 바이트 ABI 컴파일 타임 크기 정합성.
    #[test]
    fn wire_packet_byte_sizes_are_exact() {
        assert_eq!(size_of::<ZeroFp16Q8Block>(), 36);
        assert_eq!(size_of::<SkellamSecAggPacket124>(), 124);
        assert_eq!(size_of::<StratifiedVmfSlotWire>(), 304);
        assert_eq!(size_of::<StratifiedTeamDescriptor>(), 944);
        assert_eq!(size_of::<MetaTeamBatonCarry>(), 2368);
        assert_eq!(StratifiedTeamDescriptor::QUOTA_D_SLOT_IDX, 1);
        assert_eq!(MetaTeamBatonCarry::SHARED_CHANNELS, 16);
    }

    /// D-02: Q8_0 블록 양자화 왕복 오차 한계.
    #[test]
    fn q8_block_round_trip_within_quantization_error() {
        let mut src = [0.0f32; 32];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 0.5;
        }
        let block = ZeroFp16Q8Block::quantize(&src);
        let mut out = [0.0f32; 32];
        block.dequantize(&mut out);
        let max_err = src.iter().zip(&out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        // 최대 양자화 오차는 scale/2 = amax/254.
        assert!(max_err <= block.scale / 2.0 + 1e-6, "max_err={max_err}");
    }

    /// D-02: 프라이버시 인터럽트 시 배턴 캐리 휘발성 영점 소거.
    #[test]
    fn baton_carry_volatile_zeroize_clears_state() {
        let mut carry = MetaTeamBatonCarry {
            source_cp_hash20: [0xAB; 20],
            target_cp_hash20: [0xCD; 20],
            epoch_scope_tag: [0; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: 16,
            flags: 0,
            reserved: [0; 8],
            blocks: [ZeroFp16Q8Block { scale: 0.5, qs: [7; 32] }; 64],
        };
        carry.volatile_zeroize();
        assert!(carry.blocks.iter().all(|b| b.scale == 0.0 && b.qs.iter().all(|&q| q == 0)));
        assert!(carry.source_cp_hash20.iter().all(|&b| b == 0));
        assert!(carry.target_cp_hash20.iter().all(|&b| b == 0));
    }

    /// D-02: 빈 디스크립터는 Slot 1 을 Quota D 전용으로 고정 예약.
    #[test]
    fn descriptor_reserves_quota_d_slot() {
        let d = StratifiedTeamDescriptor::empty([1; 20], [2; 8]);
        assert_eq!(d.quota_d_pinned_slot, 1);
        assert_eq!(d.active_mask, 0);
        assert_eq!(size_of_val(&d), 944);
    }

    #[test]
    fn quota_d_requires_both_canonical_bits() {
        assert!(!is_quota_d_protected(TRAIT_NO_FINE_GESTURE));
        assert!(!is_quota_d_protected(TRAIT_TREE_ACCESSIBLE));
        assert!(is_quota_d_protected(PROTECTED_ACCESSIBLE_TRAITS));
        assert!(is_quota_d_protected(PROTECTED_ACCESSIBLE_TRAITS | TRAIT_ONE_HAND_SAFE));
    }

    #[test]
    fn baton_carry_zeroize_wipes_header_and_all_blocks() {
        let mut carry = MetaTeamBatonCarry {
            source_cp_hash20: [0xAB; 20],
            target_cp_hash20: [0xCD; 20],
            epoch_scope_tag: [0xEF; 8],
            role_id: 1,
            layer_count: 2,
            shared_channels: 16,
            flags: 0x7F,
            reserved: [0x5A; 8],
            blocks: [ZeroFp16Q8Block { scale: 0.5, qs: [7; 32] }; 64],
        };
        carry.volatile_zeroize();
        let bytes = unsafe {
            core::slice::from_raw_parts(
                (&carry as *const MetaTeamBatonCarry).cast::<u8>(),
                MetaTeamBatonCarry::WIRE_BYTES,
            )
        };
        assert_eq!(bytes.len(), 2368);
        assert!(bytes.iter().all(|&b| b == 0));
    }
}
