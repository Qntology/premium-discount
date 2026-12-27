//! Cache-blocked `NR = 32` k-major packed weight GEMM preserving full F32 activations:
//! - [`PackedQ8W`]: Q8_0 quantized weights (`32`-elem block + `f16` scale) widened in-register to F32.
//! - [`PackedBF16W`]: `bf16` weights widened in-register to F32.
//!
//! Designed for single-pass window batching (`[M, K] -> [M, N_valid]`) over multi-term query/NMS windows
//! without quantizing activations into FP8/int8 (preventing activation dynamic-range clipping).

use half::{bf16, f16};
use rayon::prelude::*;

use crate::{is_force_scalar, mr, Blocking, MR_MAX, NR};

const Q8_BLK: usize = 32;

struct SendPtr(*mut f32);
unsafe impl Sync for SendPtr {}
unsafe impl Send for SendPtr {}

type Tile = [[f32; NR]; MR_MAX];

/// `R` rows of `a` (stride `k`) against one Q8 panel: a sum per block of 32, then the block's scale.
#[inline(always)]
fn q8_rows<const R: usize>(a: &[f32], k: usize, quants: &[i8], scales: &[u16], out: &mut Tile) {
    let mut acc = [[0.0f32; NR]; R];
    for (block, scale) in scales.chunks_exact(NR).enumerate() {
        let k0 = block * Q8_BLK;
        let mut d = [0.0f32; NR];
        for j in 0..NR {
            d[j] = f16::from_bits(scale[j]).to_f32();
        }
        let mut sub = [[0.0f32; NR]; R];
        for kk in k0..(k0 + Q8_BLK).min(k) {
            let qk: &[i8; NR] = quants[kk * NR..kk * NR + NR].try_into().unwrap();
            for r in 0..R {
                let av = a[r * k + kk];
                for j in 0..NR {
                    sub[r][j] = av.mul_add(qk[j] as f32, sub[r][j]);
                }
            }
        }
        for r in 0..R {
            for j in 0..NR {
                acc[r][j] = d[j].mul_add(sub[r][j], acc[r][j]);
            }
        }
    }
    out[..R].copy_from_slice(&acc);
}

/// `R` rows of `a` (stride `k`) against one BF16 panel.
#[inline(always)]
fn bf16_rows<const R: usize>(a: &[f32], k: usize, panel: &[u16], _: &[u16], out: &mut Tile) {
    let mut acc = [[0.0f32; NR]; R];
    for kk in 0..k {
        let wk: &[u16; NR] = panel[kk * NR..kk * NR + NR].try_into().unwrap();
        for r in 0..R {
            let av = a[r * k + kk];
            for j in 0..NR {
                acc[r][j] = av.mul_add(f32::from_bits((wk[j] as u32) << 16), acc[r][j]);
            }
        }
    }
    out[..R].copy_from_slice(&acc);
}

/// One panel for `rows` rows, compiled once for every instruction set. Without its `target_feature` a `mul_add` is a call of the C library, and the
/// smaller weights were 12 times slower than the published ones. The value is the same either way: one fused chain per element.
macro_rules! panel_for_every_isa {
    ($run:ident, $any:ident, $fma:ident, $avx512:ident, $rows:ident, $weight:ty) => {
        #[inline(always)]
        fn $any(a: &[f32], k: usize, rows: usize, w: &[$weight], scales: &[u16], out: &mut Tile) {
            match rows {
                1 => $rows::<1>(a, k, w, scales, out),
                2 => $rows::<2>(a, k, w, scales, out),
                3 => $rows::<3>(a, k, w, scales, out),
                4 => $rows::<4>(a, k, w, scales, out),
                5 => $rows::<5>(a, k, w, scales, out),
                _ => $rows::<6>(a, k, w, scales, out),
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fma(a: &[f32], k: usize, rows: usize, w: &[$weight], scales: &[u16], out: &mut Tile) {
            $any(a, k, rows, w, scales, out)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,fma")]
        unsafe fn $avx512(a: &[f32], k: usize, rows: usize, w: &[$weight], scales: &[u16], out: &mut Tile) {
            $any(a, k, rows, w, scales, out)
        }

        #[inline]
        fn $run(a: &[f32], k: usize, rows: usize, w: &[$weight], scales: &[u16], out: &mut Tile) {
            #[cfg(target_arch = "x86_64")]
            if !is_force_scalar() {
                if std::is_x86_feature_detected!("avx512f") {
                    return unsafe { $avx512(a, k, rows, w, scales, out) };
                }
                if std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("avx2") {
                    return unsafe { $fma(a, k, rows, w, scales, out) };
                }
            }
            $any(a, k, rows, w, scales, out)
        }
    };
}

panel_for_every_isa!(q8_panel, q8_any, q8_fma, q8_avx512, q8_rows, i8);
panel_for_every_isa!(bf16_panel, bf16_any, bf16_fma, bf16_avx512, bf16_rows, u16);

/// `NR = 32` k-major packed `Q8_0`-style weight matrix `[N_valid, K]` (F32 activations, F32 FMA accumulation).
/// Each group of `Q8_BLK = 32` along `K` stores `NR` `i8` quants per `k` step and a `[NR]` vector of `f16` scales.
pub struct PackedQ8W {
    pub n: usize,
    pub n_valid: usize,
    pub k: usize,
    pub k_blocks: usize,
    /// `k_major` panels: `[n_panels][k][NR]` `i8`.
    pub quants: Vec<i8>,
    /// Block scales: `[n_panels][k_blocks][NR]` `f16` bits.
    pub scales: Vec<u16>,
}

impl PackedQ8W {
    /// Pack `[n_valid, k]` row-major F32 weights into `NR = 32` k-major Q8_0 panels.
    pub fn pack_from_f32(w: &[f32], n_valid: usize, k: usize) -> Self {
        assert_eq!(w.len(), n_valid * k);
        let n_panels = n_valid.div_ceil(NR);
        let n = n_panels * NR;
        let k_blocks = k.div_ceil(Q8_BLK);
        let mut quants = vec![0i8; n * k];
        let mut scales = vec![0u16; n_panels * k_blocks * NR];

        for p in 0..n_panels {
            let col0 = p * NR;
            let cols = NR.min(n_valid - col0);
            let q_base = p * k * NR;
            let s_base = p * k_blocks * NR;
            for kb in 0..k_blocks {
                let k0 = kb * Q8_BLK;
                let k1 = (k0 + Q8_BLK).min(k);
                let s_off = s_base + kb * NR;
                for j in 0..cols {
                    let row = &w[(col0 + j) * k..];
                    let mut amax = 0.0f32;
                    for &v in &row[k0..k1] {
                        amax = amax.max(v.abs());
                    }
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let d_f16 = f16::from_f32(d);
                    let d_eff = d_f16.to_f32();
                    scales[s_off + j] = d_f16.to_bits();
                    let inv = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
                    for kk in k0..k1 {
                        let q = (row[kk] * inv).round().clamp(-127.0, 127.0) as i8;
                        quants[q_base + kk * NR + j] = q;
                    }
                }
            }
        }

        Self {
            n,
            n_valid,
            k,
            k_blocks,
            quants,
            scales,
        }
    }

    #[inline]
    fn panel_quants(&self, p: usize) -> &[i8] {
        &self.quants[p * self.k * NR..(p + 1) * self.k * NR]
    }

    #[inline]
    fn panel_scales(&self, p: usize) -> &[u16] {
        &self.scales[p * self.k_blocks * NR..(p + 1) * self.k_blocks * NR]
    }

    /// Approximate RAM footprint in bytes (`i8` quants + `f16` scales).
    pub fn ram_bytes(&self) -> usize {
        self.quants.len() + self.scales.len() * std::mem::size_of::<u16>()
    }

    /// Execute `out[M, N_valid] = a[M, K] * W^T` preserving full F32 activations and F32 FMA accumulation.
    pub fn gemm(&self, a: &[f32], m: usize, out: &mut [f32], blk: Blocking, threads: usize) {
        assert_eq!(a.len(), m * self.k);
        assert_eq!(out.len(), m * self.n_valid);
        if m == 0 || self.n_valid == 0 || self.k == 0 {
            return;
        }
        let n_panels = self.n / NR;
        let per_task = (blk.nc / NR).max(1);
        let tasks: Vec<(usize, usize)> = (0..n_panels)
            .step_by(per_task)
            .map(|p| (p, (p + per_task).min(n_panels)))
            .collect();
        let out_ptr = SendPtr(out.as_mut_ptr());
        let mr = mr();
        let k = self.k;
        let n_valid = self.n_valid;

        let body = |&(p0, p1): &(usize, usize)| {
            let out_ptr = &out_ptr;
            let mut m0 = 0;
            while m0 < m {
                let m1 = (m0 + blk.mc.max(mr)).min(m);
                let mut r0 = m0;
                while r0 < m1 {
                    let rows = mr.min(m1 - r0);
                    let a_blk = &a[r0 * k..];
                    for p in p0..p1 {
                        let pq = self.panel_quants(p);
                        let ps = self.panel_scales(p);
                        let mut acc = [[0.0f32; NR]; MR_MAX];
                        q8_panel(a_blk, k, rows, pq, ps, &mut acc);
                        let col0 = p * NR;
                        let valid = NR.min(n_valid.saturating_sub(col0));
                        for r in 0..rows {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_ptr.0.add((r0 + r) * n_valid + col0),
                                    valid,
                                )
                            };
                            dst.copy_from_slice(&acc[r][..valid]);
                        }
                    }
                    r0 += rows;
                }
                m0 = m1;
            }
        };

        if threads <= 1 || tasks.len() == 1 {
            tasks.iter().for_each(body);
        } else {
            tasks.par_iter().for_each(body);
        }
    }
}

/// `NR = 32` k-major packed `BF16` weight matrix `[N_valid, K]` (F32 activations, F32 FMA accumulation).
pub struct PackedBF16W {
    pub n: usize,
    pub n_valid: usize,
    pub k: usize,
    /// `k_major` panels: `[n_panels][k][NR]` stored as raw IEEE `bf16` `u16` bits.
    pub panels: Vec<u16>,
}

impl PackedBF16W {
    /// Pack `[n_valid, k]` row-major F32 weights into `NR = 32` k-major `bf16` panels.
    pub fn pack_from_f32(w: &[f32], n_valid: usize, k: usize) -> Self {
        assert_eq!(w.len(), n_valid * k);
        let n_panels = n_valid.div_ceil(NR);
        let n = n_panels * NR;
        let mut panels = vec![0u16; n * k];
        for p in 0..n_panels {
            let base = p * k * NR;
            let col0 = p * NR;
            let cols = NR.min(n_valid - col0);
            for kk in 0..k {
                let dst = &mut panels[base + kk * NR..base + kk * NR + cols];
                for j in 0..cols {
                    dst[j] = bf16::from_f32(w[(col0 + j) * k + kk]).to_bits();
                }
            }
        }
        Self {
            n,
            n_valid,
            k,
            panels,
        }
    }

    /// Pack `[n_valid, k]` row-major raw `bf16` bit weights into `NR = 32` k-major panels.
    pub fn pack_from_bf16_bits(w_bits: &[u16], n_valid: usize, k: usize) -> Self {
        assert_eq!(w_bits.len(), n_valid * k);
        let n_panels = n_valid.div_ceil(NR);
        let n = n_panels * NR;
        let mut panels = vec![0u16; n * k];
        for p in 0..n_panels {
            let base = p * k * NR;
            let col0 = p * NR;
            let cols = NR.min(n_valid - col0);
            for kk in 0..k {
                let dst = &mut panels[base + kk * NR..base + kk * NR + cols];
                for j in 0..cols {
                    dst[j] = w_bits[(col0 + j) * k + kk];
                }
            }
        }
        Self {
            n,
            n_valid,
            k,
            panels,
        }
    }

    #[inline]
    fn panel(&self, p: usize) -> &[u16] {
        &self.panels[p * self.k * NR..(p + 1) * self.k * NR]
    }

    /// RAM footprint in bytes (`2 * n * k`).
    pub fn ram_bytes(&self) -> usize {
        self.panels.len() * std::mem::size_of::<u16>()
    }

    /// Execute `out[M, N_valid] = a[M, K] * W^T` widening `bf16 -> f32` inside the register tile.
    pub fn gemm(&self, a: &[f32], m: usize, out: &mut [f32], blk: Blocking, threads: usize) {
        assert_eq!(a.len(), m * self.k);
        assert_eq!(out.len(), m * self.n_valid);
        if m == 0 || self.n_valid == 0 || self.k == 0 {
            return;
        }
        let n_panels = self.n / NR;
        let per_task = (blk.nc / NR).max(1);
        let tasks: Vec<(usize, usize)> = (0..n_panels)
            .step_by(per_task)
            .map(|p| (p, (p + per_task).min(n_panels)))
            .collect();
        let out_ptr = SendPtr(out.as_mut_ptr());
        let mr = mr();
        let k = self.k;
        let n_valid = self.n_valid;

        let body = |&(p0, p1): &(usize, usize)| {
            let out_ptr = &out_ptr;
            let mut m0 = 0;
            while m0 < m {
                let m1 = (m0 + blk.mc.max(mr)).min(m);
                let mut r0 = m0;
                while r0 < m1 {
                    let rows = mr.min(m1 - r0);
                    let a_blk = &a[r0 * k..];
                    for p in p0..p1 {
                        let pw = self.panel(p);
                        let mut acc = [[0.0f32; NR]; MR_MAX];
                        bf16_panel(a_blk, k, rows, pw, &[], &mut acc);
                        let col0 = p * NR;
                        let valid = NR.min(n_valid.saturating_sub(col0));
                        for r in 0..rows {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_ptr.0.add((r0 + r) * n_valid + col0),
                                    valid,
                                )
                            };
                            dst.copy_from_slice(&acc[r][..valid]);
                        }
                    }
                    r0 += rows;
                }
                m0 = m1;
            }
        };

        if threads <= 1 || tasks.len() == 1 {
            tasks.iter().for_each(body);
        } else {
            tasks.par_iter().for_each(body);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(n: usize, salt: u32) -> Vec<f32> {
        let mut x = 0x9E37_79B9u32 ^ salt.wrapping_mul(2_654_435_761);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                ((x >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    }

    fn ref_matmul(a: &[f32], m: usize, w: &[f32], n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc = a[r * k + kk].mul_add(w[c * k + kk], acc);
                }
                out[r * n + c] = acc;
            }
        }
        out
    }

    fn rel_err(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            num += d * d;
            den += (y as f64) * (y as f64);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    #[test]
    fn packed_q8w_gemm_accuracy_row_and_thread_invariance() {
        let (m, n_valid, k) = (7usize, 91usize, 160usize);
        let a = det(m * k, 11);
        let w = det(n_valid * k, 22);
        let qw = PackedQ8W::pack_from_f32(&w, n_valid, k);
        assert_eq!(qw.n, 96);

        let exact = ref_matmul(&a, m, &w, n_valid, k);
        let mut out1 = vec![0.0f32; m * n_valid];
        let mut out4 = vec![0.0f32; m * n_valid];
        qw.gemm(&a, m, &mut out1, Blocking::default(), 1);
        qw.gemm(&a, m, &mut out4, Blocking::default(), 4);

        let err = rel_err(&out1, &exact);
        assert!(err < 1.5e-2, "PackedQ8W rel_err too high: {err}");
        for (x, y) in out1.iter().zip(out4.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "thread count invariance");
        }

        let mut out_m1 = vec![0.0f32; n_valid];
        qw.gemm(&a[..k], 1, &mut out_m1, Blocking::default(), 1);
        for (x, y) in out_m1.iter().zip(&out1[..n_valid]) {
            assert_eq!(x.to_bits(), y.to_bits(), "single-row vs batch row 0");
        }
    }

    /// Both panels, on whatever this processor has, give the bits of the plain loop. Row counts 1 to 7 reach every width of the tile, 91 columns and
    /// 170 weights a partial panel and a partial block.
    #[test]
    fn fast_instructions_change_no_bit() {
        let (n_valid, k) = (91usize, 170usize);
        let (a, w) = (det(7 * k, 5), det(n_valid * k, 6));
        let (q8, b16) = (PackedQ8W::pack_from_f32(&w, n_valid, k), PackedBF16W::pack_from_f32(&w, n_valid, k));
        for rows in 1..=6 {
            let mut plain = [[0.0f32; NR]; MR_MAX];
            let mut fast = plain;
            q8_any(&a, k, rows, q8.panel_quants(2), q8.panel_scales(2), &mut plain);
            q8_panel(&a, k, rows, q8.panel_quants(2), q8.panel_scales(2), &mut fast);
            assert_eq!(plain.map(|r| r.map(f32::to_bits)), fast.map(|r| r.map(f32::to_bits)), "q8, {rows} rows");
            bf16_any(&a, k, rows, b16.panel(2), &[], &mut plain);
            bf16_panel(&a, k, rows, b16.panel(2), &[], &mut fast);
            assert_eq!(plain.map(|r| r.map(f32::to_bits)), fast.map(|r| r.map(f32::to_bits)), "bf16, {rows} rows");
        }
    }

    #[test]
    fn packed_bf16w_gemm_exact_parity_across_blockings_and_threads() {
        let (m, n_valid, k) = (9usize, 77usize, 128usize);
        let a = det(m * k, 33);
        let w = det(n_valid * k, 44);
        let w_bf16_round: Vec<f32> = w.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        let exact: Vec<u32> = ref_matmul(&a, m, &w_bf16_round, n_valid, k)
            .iter()
            .map(|x| x.to_bits())
            .collect();

        let bw = PackedBF16W::pack_from_f32(&w, n_valid, k);
        let bits: Vec<u16> = w.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let bw2 = PackedBF16W::pack_from_bf16_bits(&bits, n_valid, k);
        assert_eq!(bw.panels, bw2.panels);

        for blk in [
            Blocking::default(),
            Blocking { mc: 1, kc: 1, nc: NR },
            Blocking { mc: 5, kc: 31, nc: 2 * NR },
        ] {
            for threads in [1usize, 4] {
                let mut out = vec![0.0f32; m * n_valid];
                bw.gemm(&a, m, &mut out, blk, threads);
                let got: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, exact, "blk={blk:?} threads={threads}");
            }
        }
    }
}
