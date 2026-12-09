//! Locally-adaptive 4-bit Vector Quantization (`LVQ-4`) encoder/decoder, symmetric 8-bit query
//! quantizer, and deterministic 34.0 KiB (128 x 256d `Q8_0`) hot-reload probe sketch.

use std::sync::OnceLock;

use half::f16;
use premium_discount_cpu_kernels::dot_lvq4::dot_lvq4_packed_simd;

use crate::gguf::GgmlType;
use crate::kernels::dequant_row;
use crate::kquant::{encode, Format};
use crate::mrl_funnel::QbProbeStats;

pub const LVQ4_DIM: usize = 256;
pub const LVQ4_PREFIX_DIM: usize = 64;
pub const LVQ4_FULL_BYTES: usize = LVQ4_DIM / 2 + 4; // 132 bytes
pub const LVQ4_PREFIX_BYTES: usize = LVQ4_PREFIX_DIM / 2 + 4; // 36 bytes

pub const PROBE_SEED: u64 = 20260501;
pub const PROBE_SKETCH_COUNT: usize = 128;
pub const PROBE_OFFLINE_COUNT: usize = 512;
/// 128 probes * 8 Q8_0 blocks/probe * 34 bytes/block = 34,816 bytes (34.0 KiB).
pub const PROBE_SKETCH_Q8_BYTES: usize = PROBE_SKETCH_COUNT * (LVQ4_DIM / 32) * 34;

/// Encodes `v - mean` into packed LVQ-4 bytes: `[ceil(D/2) packed u4 bytes, min_f16 (2B LE), delta_f16 (2B LE)]`.
pub fn encode_lvq4_centered(v: &[f32], mean: &[f32]) -> Vec<u8> {
    let dim = v.len().min(mean.len());
    let packed_bytes = (dim + 1) / 2;
    let mut out = Vec::with_capacity(packed_bytes + 4);
    if dim == 0 {
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        return out;
    }

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for d in 0..dim {
        let c = v[d] - mean[d];
        if c.is_finite() {
            min_v = min_v.min(c);
            max_v = max_v.max(c);
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        min_v = 0.0;
        max_v = 0.0;
    }

    let min_f16 = f16::from_f32(min_v);
    let min_q = min_f16.to_f32();
    let span = (max_v - min_q).max(0.0);
    let delta_f16 = f16::from_f32(if span <= 1e-12 { 0.0 } else { span / 15.0 });
    let delta_q = delta_f16.to_f32();

    let mut codes = vec![0u8; dim];
    if delta_q > 1e-12 {
        for d in 0..dim {
            let c = v[d] - mean[d];
            let q = if c.is_finite() {
                ((c - min_q) / delta_q).round_ties_even().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            codes[d] = q;
        }
    }

    for i in 0..packed_bytes {
        let lo = codes[2 * i] & 0x0F;
        let hi = if 2 * i + 1 < dim { codes[2 * i + 1] & 0x0F } else { 0 };
        out.push(lo | (hi << 4));
    }
    out.extend_from_slice(&min_f16.to_bits().to_le_bytes());
    out.extend_from_slice(&delta_f16.to_bits().to_le_bytes());
    out
}

/// Decodes a packed LVQ-4 row back into `f32` (`mean + min + delta * u`).
pub fn decode_lvq4_centered(row: &[u8], mean: &[f32]) -> Vec<f32> {
    let dim = mean.len();
    let packed_bytes = (dim + 1) / 2;
    if dim == 0 || row.len() < packed_bytes + 4 {
        return vec![0.0; dim];
    }
    let tail = &row[packed_bytes..packed_bytes + 4];
    let min_q = f16::from_le_bytes([tail[0], tail[1]]).to_f32();
    let delta_q = f16::from_le_bytes([tail[2], tail[3]]).to_f32();
    let mut out = vec![0.0f32; dim];
    for d in 0..dim {
        let b = row[d / 2];
        let u = if d & 1 == 0 { b & 0x0F } else { b >> 4 };
        out[d] = mean[d] + min_q + delta_q * (u as f32);
    }
    out
}

/// Symmetrically quantized `i8` query vector with precomputed mean-dot and sum scalars.
#[derive(Debug, Clone)]
pub struct QuantizedQuery {
    pub q_i8: Vec<i8>,
    pub scale: f32,
    pub q_sum: f32,
    pub q_mean_dot: f32,
}

impl QuantizedQuery {
    pub fn from_f32(q: &[f32], mean: &[f32]) -> Self {
        let dim = q.len().min(mean.len());
        let mut amax = 0.0f32;
        let mut q_sum = 0.0f64;
        let mut q_mean_dot = 0.0f64;
        for d in 0..dim {
            let qv = q[d];
            if qv.is_finite() {
                amax = amax.max(qv.abs());
                q_sum += qv as f64;
                q_mean_dot += (qv as f64) * (mean[d] as f64);
            }
        }
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let mut q_i8 = vec![0i8; dim];
        if scale > 0.0 {
            for d in 0..dim {
                let qv = q[d];
                if qv.is_finite() {
                    q_i8[d] = (qv / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        Self {
            q_i8,
            scale,
            q_sum: q_sum as f32,
            q_mean_dot: q_mean_dot as f32,
        }
    }
}

/// Evaluates centered LVQ-4 inner product using overflow-free integer SIMD.
#[inline]
pub fn dot_lvq4(row: &[u8], query: &QuantizedQuery) -> f32 {
    dot_lvq4_packed_simd(row, &query.q_i8, query.scale, query.q_sum, query.q_mean_dot)
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn uniform_open01(state: &mut u64) -> f64 {
    let bits = splitmix64(state) >> 11;
    ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
}

/// Generates `count` deterministic L2-unit isotropic probe vectors of dimension `dim`.
pub fn generate_isotropic_probes(count: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    if count == 0 || dim == 0 {
        return Vec::new();
    }
    let mut state = seed ^ ((dim as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    let mut probes = Vec::with_capacity(count);
    for _ in 0..count {
        let mut v = vec![0.0f32; dim];
        let mut d = 0usize;
        let mut norm_sq = 0.0f64;
        while d < dim {
            let u1 = uniform_open01(&mut state);
            let u2 = uniform_open01(&mut state);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            let z0 = r * theta.cos();
            let z1 = r * theta.sin();
            v[d] = z0 as f32;
            norm_sq += z0 * z0;
            if d + 1 < dim {
                v[d + 1] = z1 as f32;
                norm_sq += z1 * z1;
            }
            d += 2;
        }
        let inv = if norm_sq > 1e-24 { 1.0 / norm_sq.sqrt() } else { 1.0 };
        for x in &mut v {
            *x = ((*x as f64) * inv) as f32;
        }
        probes.push(v);
    }
    probes
}

/// Compact 34.0 KiB (128 x 256d `Q8_0`) deterministic probe bank for hot-reloading `bias.override.json`.
#[derive(Debug, Clone)]
pub struct ProbeSketch128Q8 {
    pub bytes: Vec<u8>,
}

static GLOBAL_PROBE_SKETCH: OnceLock<ProbeSketch128Q8> = OnceLock::new();

impl ProbeSketch128Q8 {
    /// Returns the shared 34.0 KiB 128-probe `Q8_0` sketch built from [`PROBE_SEED`].
    pub fn global() -> &'static Self {
        GLOBAL_PROBE_SKETCH.get_or_init(|| {
            let probes = generate_isotropic_probes(PROBE_SKETCH_COUNT, LVQ4_DIM, PROBE_SEED);
            let mut flat = Vec::with_capacity(PROBE_SKETCH_COUNT * LVQ4_DIM);
            for p in &probes {
                flat.extend_from_slice(p);
            }
            let bytes = encode(&flat, LVQ4_DIM, Format::Q8_0, None)
                .expect("256d Q8_0 probe sketch encoding must succeed");
            debug_assert_eq!(bytes.len(), PROBE_SKETCH_Q8_BYTES);
            Self { bytes }
        })
    }

    /// Decodes all 128 probe vectors (`256` dimensions each).
    pub fn decode_256(&self) -> Vec<Vec<f32>> {
        let row_bytes = (LVQ4_DIM / 32) * 34;
        let mut out = Vec::with_capacity(PROBE_SKETCH_COUNT);
        for row in self.bytes.chunks_exact(row_bytes) {
            let mut buf = vec![0.0f32; LVQ4_DIM];
            dequant_row(GgmlType::Q8_0, row, &mut buf);
            out.push(buf);
        }
        out
    }

    /// Fits `QbProbeStats` for one domain (`bias_vecs`, `bias_weights`, `prej_vecs`) using this 34 KiB sketch.
    pub fn fit_qb_probe_stats(
        &self,
        bias_vecs: &[Vec<f32>],
        bias_weights: &[f32],
        prej_vecs: &[Vec<f32>],
    ) -> QbProbeStats {
        let probes = self.decode_256();
        fit_qb_probe_stats_with_probes(&probes, bias_vecs, bias_weights, prej_vecs)
    }
}

/// Computes offline QB-Affine mean & population SD for a single domain's Max-Pool bias & prejudice banks.
pub fn fit_qb_probe_stats_with_probes(
    probes: &[Vec<f32>],
    bias_vecs: &[Vec<f32>],
    bias_weights: &[f32],
    prej_vecs: &[Vec<f32>],
) -> QbProbeStats {
    const MIN_SD: f64 = 1e-4;
    if probes.is_empty() {
        return QbProbeStats {
            mu_bias: 0.0,
            sd_bias: 1.0,
            mu_prej: 0.0,
            sd_prej: 1.0,
        };
    }

    let (mu_bias, sd_bias) = if bias_vecs.is_empty() {
        (0.0f32, 1.0f32)
    } else {
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        for q in probes {
            let mut m = f32::NEG_INFINITY;
            for (idx, b) in bias_vecs.iter().enumerate() {
                let w = bias_weights.get(idx).copied().unwrap_or(1.0);
                let dot = dot_unit_f32(q, b) * w;
                if dot > m {
                    m = dot;
                }
            }
            let v = if m.is_finite() { m as f64 } else { 0.0 };
            sum += v;
            sq += v * v;
        }
        let n = probes.len() as f64;
        let mu = sum / n;
        let var = (sq / n - mu * mu).max(0.0);
        (mu as f32, var.sqrt().max(MIN_SD) as f32)
    };

    let (mu_prej, sd_prej) = if prej_vecs.is_empty() {
        (0.0f32, 1.0f32)
    } else {
        let mut sum = 0.0f64;
        let mut sq = 0.0f64;
        for q in probes {
            let mut m = f32::NEG_INFINITY;
            for p in prej_vecs {
                let dot = dot_unit_f32(q, p);
                if dot > m {
                    m = dot;
                }
            }
            let v = if m.is_finite() { m as f64 } else { 0.0 };
            sum += v;
            sq += v * v;
        }
        let n = probes.len() as f64;
        let mu = sum / n;
        let var = (sq / n - mu * mu).max(0.0);
        (mu as f32, var.sqrt().max(MIN_SD) as f32)
    };

    QbProbeStats {
        mu_bias,
        sd_bias,
        mu_prej,
        sd_prej,
    }
}

#[inline]
fn dot_unit_f32(a: &[f32], b: &[f32]) -> f32 {
    let d = a.len().min(b.len());
    let mut s = 0.0f64;
    for i in 0..d {
        s += (a[i] as f64) * (b[i] as f64);
    }
    s as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_sketch_size_is_exact_34_kib_and_close_to_512_reference() {
        let sketch = ProbeSketch128Q8::global();
        assert_eq!(sketch.bytes.len(), 34_816);

        let probes_512 = generate_isotropic_probes(PROBE_OFFLINE_COUNT, LVQ4_DIM, PROBE_SEED);
        let bias_base = generate_isotropic_probes(16, LVQ4_DIM, 777);
        let weights = vec![1.0f32; 16];
        let prej_base = generate_isotropic_probes(8, LVQ4_DIM, 888);

        let ref_stats = fit_qb_probe_stats_with_probes(&probes_512, &bias_base, &weights, &prej_base);
        let sketch_stats = sketch.fit_qb_probe_stats(&bias_base, &weights, &prej_base);

        // Isotropic probes of dim=256 give standard error ~ 1/sqrt(128*256) ~ 0.0055 on mean/sd.
        assert!((ref_stats.mu_bias - sketch_stats.mu_bias).abs() < 0.02);
        assert!((ref_stats.sd_bias - sketch_stats.sd_bias).abs() < 0.02);
    }

    #[test]
    fn lvq4_roundtrip_and_dot_match_centered_inner_product() {
        let probes = generate_isotropic_probes(32, LVQ4_DIM, 12345);
        let mut mean = vec![0.0f32; LVQ4_DIM];
        for p in &probes {
            for (d, &v) in p.iter().enumerate() {
                mean[d] += v / (probes.len() as f32);
            }
        }
        let encoded = encode_lvq4_centered(&probes[0], &mean);
        assert_eq!(encoded.len(), LVQ4_FULL_BYTES);
        let decoded = decode_lvq4_centered(&encoded, &mean);
        let q = QuantizedQuery::from_f32(&probes[1], &mean);
        let approx = dot_lvq4(&encoded, &q);
        let exact_dec: f32 = decoded.iter().zip(probes[1].iter()).map(|(a, b)| a * b).sum();
        assert!((approx - exact_dec).abs() < 5e-3, "approx={approx} exact_dec={exact_dec}");
    }
}
