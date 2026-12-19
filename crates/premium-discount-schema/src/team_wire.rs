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

/// 제로-FP16 Q8_0 기본 블록: f32 스케일(4 B) + 32개 i8 가중치(32 B) = 정확히 36 Bytes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[repr(C)]
pub struct ZeroFp16Q8Block {
    pub scale: f32,
    pub qs: [i8; 32],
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
        unsafe {
            write_volatile(&mut self.scale, 0.0f32);
            for q in self.qs.iter_mut() {
                write_volatile(q, 0i8);
            }
        }
        compiler_fence(Ordering::SeqCst);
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

    pub fn conflict_bitmap_u64(&self) -> u64 {
        u64::from_le_bytes(self.conflict_bitmap)
    }
}

const _: () = assert!(size_of::<SkellamSecAggPacket124>() == SkellamSecAggPacket124::WIRE_BYTES);
const _: () = assert!(SkellamSecAggPacket124::WIRE_BYTES == 124);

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
        let zero_slot = StratifiedVmfSlotWire {
            mu_q8: [ZeroFp16Q8Block { scale: 0.0, qs: [0; 32] }; 8],
            kappa: 0.0,
            weight: 0.0,
            hits: 0,
            trait_mask: 0,
            role_id: 0,
            active: 0,
        };
        Self {
            cp_hash20,
            epoch_scope_tag,
            active_mask: 0,
            quota_d_pinned_slot: Self::QUOTA_D_SLOT_IDX as u8,
            reserved: 0,
            slots: [zero_slot; 3],
        }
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

    /// 프라이버시 인터럽트(DualPlane) 시 배턴 버퍼 즉시 영점 소거.
    pub fn volatile_zeroize(&mut self) {
        for b in self.blocks.iter_mut() {
            b.volatile_zeroize();
        }
        unsafe {
            for p in self.source_cp_hash20.iter_mut() {
                write_volatile(p, 0);
            }
            for p in self.target_cp_hash20.iter_mut() {
                write_volatile(p, 0);
            }
        }
        compiler_fence(Ordering::SeqCst);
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
}
