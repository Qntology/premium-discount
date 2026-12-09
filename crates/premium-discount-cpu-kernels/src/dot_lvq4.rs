//! Overflow-free 4-bit Locally-adaptive Vector Quantization (LVQ-4) SIMD inner-product kernels.
//!
//! Layout per centered vector of dimension `D`:
//! - `packed_u4`: `ceil(D / 2)` bytes, little-endian nibble order (`lo = byte & 0x0F`, `hi = byte >> 4`),
//!   representing unsigned 4-bit codes `u in 0..=15`.
//! - Trailing 4 bytes (in `dot_lvq4_packed_simd`): `[min_f16: 2 bytes LE, delta_f16: 2 bytes LE]`.
//!
//! Because `u_d in 0..=15` and symmetric query quants `q_d in -127..=127`, accumulating 256 elements
//! across 16 `i16` lanes has worst-case magnitude `16 * 15 * 127 = 30,480 <= i16::MAX (32,767)`,
//! guaranteeing overflow-free `i16` accumulation on AVX2, NEON, wasm32 simd128, and scalar paths.

use half::f16;

use crate::is_force_scalar;

/// Exact scalar `u4 x i8` inner product, chunked every 256 dimensions into 16 `i16` lanes to match
/// SIMD `i16` accumulation ranges with zero overflow for arbitrary dimensions.
pub fn dot_u4_i8_scalar(packed_u4: &[u8], q_i8: &[i8]) -> i32 {
    let dim = q_i8.len().min(packed_u4.len() * 2);
    let mut total: i32 = 0;
    let mut offset = 0usize;
    while offset < dim {
        let block_end = (offset + 256).min(dim);
        let mut lanes = [0i16; 16];
        let mut idx = offset;
        let mut byte_idx = offset / 2;
        while idx + 1 < block_end {
            let b = packed_u4[byte_idx];
            let lo = (b & 0x0F) as i16;
            let hi = (b >> 4) as i16;
            let lane0 = (idx - offset) & 15;
            let lane1 = (idx + 1 - offset) & 15;
            lanes[lane0] += lo * (q_i8[idx] as i16);
            lanes[lane1] += hi * (q_i8[idx + 1] as i16);
            idx += 2;
            byte_idx += 1;
        }
        if idx < block_end {
            let b = packed_u4[byte_idx];
            let lo = (b & 0x0F) as i16;
            let lane0 = (idx - offset) & 15;
            lanes[lane0] += lo * (q_i8[idx] as i16);
        }
        for &v in &lanes {
            total += v as i32;
        }
        offset = block_end;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_u4_i8_avx2(packed_u4: &[u8], q_i8: &[i8]) -> i32 {
    use std::arch::x86_64::*;

    let dim = q_i8.len().min(packed_u4.len() * 2);
    let p_ptr = packed_u4.as_ptr();
    let q_ptr = q_i8.as_ptr();

    let mask0f = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc32 = _mm256_setzero_si256();
    let mut i = 0usize;

    while i + 32 <= dim {
        let mut acc16 = _mm256_setzero_si256();
        let mut iters = 0usize;
        // Up to 8 iterations of 32 dims = 256 dims -> max |lane| = 8 * 2 * 15 * 127 = 30,480 <= 32,767.
        while i + 32 <= dim && iters < 8 {
            let bytes = _mm_loadu_si128(p_ptr.add(i / 2) as *const __m128i);
            let lo_nibs = _mm_and_si128(bytes, mask0f);
            let hi_nibs = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask0f);
            let u_lo128 = _mm_unpacklo_epi8(lo_nibs, hi_nibs);
            let u_hi128 = _mm_unpackhi_epi8(lo_nibs, hi_nibs);
            let u_vec = _mm256_set_m128i(u_hi128, u_lo128);
            let q_vec = _mm256_loadu_si256(q_ptr.add(i) as *const __m256i);
            let prod16 = _mm256_maddubs_epi16(u_vec, q_vec);
            acc16 = _mm256_add_epi16(acc16, prod16);
            i += 32;
            iters += 1;
        }
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(acc16, ones16));
    }

    let lo128 = _mm256_castsi256_si128(acc32);
    let hi128 = _mm256_extracti128_si256(acc32, 1);
    let sum4 = _mm_add_epi32(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(sum4, sum4);
    let sum2 = _mm_add_epi32(sum4, hi64);
    let hi32 = _mm_shuffle_epi32(sum2, 0x01);
    let mut total = _mm_cvtsi128_si32(_mm_add_epi32(sum2, hi32));

    // Tail (< 32 elements)
    while i + 1 < dim {
        let b = *p_ptr.add(i / 2);
        let lo = (b & 0x0F) as i32;
        let hi = (b >> 4) as i32;
        total += lo * (*q_ptr.add(i) as i32) + hi * (*q_ptr.add(i + 1) as i32);
        i += 2;
    }
    if i < dim {
        let b = *p_ptr.add(i / 2);
        total += ((b & 0x0F) as i32) * (*q_ptr.add(i) as i32);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_u4_i8_neon(packed_u4: &[u8], q_i8: &[i8]) -> i32 {
    use std::arch::aarch64::*;

    let dim = q_i8.len().min(packed_u4.len() * 2);
    let p_ptr = packed_u4.as_ptr();
    let q_ptr = q_i8.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let mut acc32 = vdupq_n_s32(0);
    let mut i = 0usize;

    while i + 32 <= dim {
        let mut acc16_a = vdupq_n_s16(0);
        let mut acc16_b = vdupq_n_s16(0);
        let mut iters = 0usize;
        // 8 iterations => max |i16 lane| = 16 * 15 * 127 = 30,480 <= i16::MAX
        while i + 32 <= dim && iters < 8 {
            let bytes = vld1q_u8(p_ptr.add(i / 2));
            let lo = vandq_u8(bytes, mask0f);
            let hi = vshrq_n_u8(bytes, 4);
            let u0 = vreinterpretq_s8_u8(vzip1q_u8(lo, hi));
            let u1 = vreinterpretq_s8_u8(vzip2q_u8(lo, hi));
            let q0 = vld1q_s8(q_ptr.add(i));
            let q1 = vld1q_s8(q_ptr.add(i + 16));

            acc16_a = vmlal_s8(acc16_a, vget_low_s8(u0), vget_low_s8(q0));
            acc16_b = vmlal_high_s8(acc16_b, u0, q0);
            acc16_a = vmlal_s8(acc16_a, vget_low_s8(u1), vget_low_s8(q1));
            acc16_b = vmlal_high_s8(acc16_b, u1, q1);

            i += 32;
            iters += 1;
        }
        acc32 = vpadalq_s16(acc32, acc16_a);
        acc32 = vpadalq_s16(acc32, acc16_b);
    }

    let mut total = vaddvq_s32(acc32);
    while i + 1 < dim {
        let b = *p_ptr.add(i / 2);
        total += ((b & 0x0F) as i32) * (*q_ptr.add(i) as i32)
            + ((b >> 4) as i32) * (*q_ptr.add(i + 1) as i32);
        i += 2;
    }
    if i < dim {
        let b = *p_ptr.add(i / 2);
        total += ((b & 0x0F) as i32) * (*q_ptr.add(i) as i32);
    }
    total
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn dot_u4_i8_wasm(packed_u4: &[u8], q_i8: &[i8]) -> i32 {
    use std::arch::wasm32::*;

    let dim = q_i8.len().min(packed_u4.len() * 2);
    let mask0f = u8x16_splat(0x0F);
    let mut acc32 = i32x4_splat(0);
    let mut i = 0usize;

    unsafe {
        while i + 32 <= dim {
            let mut acc16 = i16x8_splat(0);
            let mut iters = 0usize;
            while i + 32 <= dim && iters < 4 {
                let bytes = v128_load(packed_u4.as_ptr().add(i / 2) as *const v128);
                let lo = v128_and(bytes, mask0f);
                let hi = u8x16_shr(bytes, 4);
                let u0 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
                let u1 = i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(lo, hi);
                let q0 = v128_load(q_i8.as_ptr().add(i) as *const v128);
                let q1 = v128_load(q_i8.as_ptr().add(i + 16) as *const v128);
                acc16 = i16x8_add(acc16, i16x8_extmul_low_i8x16(u0, q0));
                acc16 = i16x8_add(acc16, i16x8_extmul_high_i8x16(u0, q0));
                acc16 = i16x8_add(acc16, i16x8_extmul_low_i8x16(u1, q1));
                acc16 = i16x8_add(acc16, i16x8_extmul_high_i8x16(u1, q1));
                i += 32;
                iters += 1;
            }
            acc32 = i32x4_add(acc32, i32x4_extadd_pairwise_i16x8(acc16));
        }
    }

    let mut total = i32x4_extract_lane::<0>(acc32)
        + i32x4_extract_lane::<1>(acc32)
        + i32x4_extract_lane::<2>(acc32)
        + i32x4_extract_lane::<3>(acc32);

    while i + 1 < dim {
        let b = packed_u4[i / 2];
        total += ((b & 0x0F) as i32) * (q_i8[i] as i32) + ((b >> 4) as i32) * (q_i8[i + 1] as i32);
        i += 2;
    }
    if i < dim {
        total += ((packed_u4[i / 2] & 0x0F) as i32) * (q_i8[i] as i32);
    }
    total
}

/// Portable overflow-free `u4 x i8` SIMD inner product.
#[inline]
pub fn dot_u4_i8_simd(packed_u4: &[u8], q_i8: &[i8]) -> i32 {
    if !is_force_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                return unsafe { dot_u4_i8_avx2(packed_u4, q_i8) };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { dot_u4_i8_neon(packed_u4, q_i8) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return dot_u4_i8_wasm(packed_u4, q_i8);
        }
    }
    dot_u4_i8_scalar(packed_u4, q_i8)
}

/// Evaluates centered LVQ-4 inner product `<mu + l + delta * u, q>` from packed row `[packed_u4, min_f16, delta_f16]`.
#[inline]
pub fn dot_lvq4_packed_simd(
    lvq_row: &[u8],
    q_i8: &[i8],
    s_q: f32,
    q_sum: f32,
    q_mean_dot: f32,
) -> f32 {
    if lvq_row.len() < 4 || q_i8.is_empty() {
        return 0.0;
    }
    let expected_packed = (q_i8.len() + 1) / 2;
    if lvq_row.len() < expected_packed + 4 {
        return 0.0;
    }
    let packed = &lvq_row[..expected_packed];
    let tail = &lvq_row[expected_packed..expected_packed + 4];
    let min_val = f16::from_le_bytes([tail[0], tail[1]]).to_f32();
    let delta = f16::from_le_bytes([tail[2], tail[3]]).to_f32();
    let int_dot = dot_u4_i8_simd(packed, q_i8) as f32;
    q_mean_dot + min_val * q_sum + (delta * s_q) * int_dot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::set_force_scalar;

    #[test]
    fn dot_u4_i8_simd_matches_scalar_and_resists_worst_case_overflow() {
        // Test exact worst-case 256-dim saturation: u4 = 15 everywhere, q_i8 = +127 or -127
        let packed_max = vec![0xFFu8; 128];
        let q_pos = vec![127i8; 256];
        let q_neg = vec![-127i8; 256];

        let want_pos = 256 * 15 * 127;
        let want_neg = -256 * 15 * 127;

        assert_eq!(dot_u4_i8_scalar(&packed_max, &q_pos), want_pos);
        assert_eq!(dot_u4_i8_scalar(&packed_max, &q_neg), want_neg);
        assert_eq!(dot_u4_i8_simd(&packed_u4_clone(&packed_max), &q_pos), want_pos);
        assert_eq!(dot_u4_i8_simd(&packed_u4_clone(&packed_max), &q_neg), want_neg);

        // Test various dims including odd lengths & multi-block (> 256)
        for dim in [1usize, 7, 31, 32, 33, 64, 127, 255, 256, 300, 768] {
            let n_bytes = (dim + 1) / 2;
            let packed: Vec<u8> = (0..n_bytes)
                .map(|i| (((i * 7 + 3) & 0x0F) | (((i * 11 + 5) & 0x0F) << 4)) as u8)
                .collect();
            let q: Vec<i8> = (0..dim)
                .map(|i| (((i * 37) % 255) as i32 - 127) as i8)
                .collect();
            let simd_val = dot_u4_i8_simd(&packed, &q);
            set_force_scalar(true);
            let scalar_val = dot_u4_i8_simd(&packed, &q);
            set_force_scalar(false);
            let ref_val: i32 = (0..dim)
                .map(|idx| {
                    let b = packed[idx / 2];
                    let u = if idx & 1 == 0 { b & 0x0F } else { b >> 4 };
                    (u as i32) * (q[idx] as i32)
                })
                .sum();
            assert_eq!(simd_val, ref_val, "dim={dim}");
            assert_eq!(scalar_val, ref_val, "scalar dim={dim}");
        }
    }

    fn packed_u4_clone(v: &[u8]) -> Vec<u8> {
        v.to_vec()
    }

    #[test]
    fn dot_lvq4_packed_simd_matches_decoded_reference() {
        let dim = 256usize;
        let min_val = f16::from_f32(-0.18);
        let delta = f16::from_f32(0.025);
        let codes: Vec<u8> = (0..dim).map(|i| ((i * 5 + 1) & 0x0F) as u8).collect();
        let mut row = Vec::with_capacity(dim / 2 + 4);
        for p in 0..(dim / 2) {
            row.push(codes[2 * p] | (codes[2 * p + 1] << 4));
        }
        row.extend_from_slice(&min_val.to_bits().to_le_bytes());
        row.extend_from_slice(&delta.to_bits().to_le_bytes());

        let q_i8: Vec<i8> = (0..dim).map(|i| (((i * 29) % 255) as i32 - 127) as i8).collect();
        let s_q = 0.015f32;
        let q_sum: f32 = q_i8.iter().map(|&x| (x as f32) * s_q).sum();
        let q_mean_dot = 0.1234f32;

        let got = dot_lvq4_packed_simd(&row, &q_i8, s_q, q_sum, q_mean_dot);
        let mut want = q_mean_dot;
        for d in 0..dim {
            let e_d = min_val.to_f32() + delta.to_f32() * (codes[d] as f32);
            let q_d = (q_i8[d] as f32) * s_q;
            want += e_d * q_d;
        }
        assert!((got - want).abs() < 1e-4, "got={got} want={want}");
    }
}
