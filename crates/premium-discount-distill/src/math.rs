//! Mathematical guards for self-distillation and runtime inference:
//! - Masked Partial Depthwise 3x3 Convolution (`DWConv3x3_mask`) preventing closed-cell leakage
//!   and checkerboard amplitude decay (`5/9` attenuation).
//! - Euclidean norm watchdogs (`NormWatchdog`) for distillation heads.
//! - Gumbel expected max & unit-normalized `net / net_sd` matrix scaling + sibling margin relaxation.

use anyhow::{bail, Result};

/// Mask-normalized 3x3 depthwise convolution over a spatial grid `[gh, gw, c]`.
///
/// `mask[p]` is `1` for open cells and `0` for closed/unvisited cells.
/// `weight` layout is `[9, c]` (`(dy + 1) * 3 + (dx + 1)` kernel index, channel `k`), `bias` is `[c]`.
/// For open cell `p`:
/// `out[p, k] = (9.0 / n_p) * sum_{q in N_3(p)} M_q * (weight[q - p, k] * x[q, k]) + bias[k]`
/// where `n_p = sum_{q in N_3(p)} M_q >= 1`. Closed cells write `0.0`.
pub fn masked_partial_dwconv3x3(
    x: &[f32],
    mask: &[u8],
    gh: usize,
    gw: usize,
    c: usize,
    weight: &[f32],
    bias: &[f32],
) -> Result<Vec<f32>> {
    let cells = gh * gw;
    if x.len() != cells * c {
        bail!("x length {} != {}*{}*{}", x.len(), gh, gw, c);
    }
    if mask.len() != cells {
        bail!("mask length {} != {}", mask.len(), cells);
    }
    if weight.len() != 9 * c {
        bail!("weight length {} != 9*{}", weight.len(), c);
    }
    if bias.len() != c {
        bail!("bias length {} != {}", bias.len(), c);
    }

    let mut out = vec![0.0f32; cells * c];
    for r in 0..gh {
        for col in 0..gw {
            let p = r * gw + col;
            if mask[p] == 0 {
                continue;
            }
            let mut n_p = 0usize;
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    let nr = r as isize + dr;
                    let nc = col as isize + dc;
                    if nr >= 0 && nr < gh as isize && nc >= 0 && nc < gw as isize {
                        let q = (nr as usize) * gw + (nc as usize);
                        if mask[q] != 0 {
                            n_p += 1;
                        }
                    }
                }
            }
            let scale = 9.0f32 / (n_p.max(1) as f32);
            let dst = &mut out[p * c..(p + 1) * c];
            for dr in -1isize..=1 {
                for dc in -1isize..=1 {
                    let nr = r as isize + dr;
                    let nc = col as isize + dc;
                    if nr >= 0 && nr < gh as isize && nc >= 0 && nc < gw as isize {
                        let q = (nr as usize) * gw + (nc as usize);
                        if mask[q] != 0 {
                            let kidx = ((dr + 1) * 3 + (dc + 1)) as usize;
                            let w_row = &weight[kidx * c..(kidx + 1) * c];
                            let x_row = &x[q * c..(q + 1) * c];
                            for ch in 0..c {
                                dst[ch] = w_row[ch].mul_add(x_row[ch], dst[ch]);
                            }
                        }
                    }
                }
            }
            for ch in 0..c {
                dst[ch] = dst[ch] * scale + bias[ch];
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WatchdogVerdict {
    Valid(f32),
    FallbackToRule(f32),
}

/// Euclidean L2 norm watchdog guarding lightweight distillation head outputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormWatchdog {
    pub min_norm: f32,
    pub max_norm: f32,
}

impl Default for NormWatchdog {
    fn default() -> Self {
        Self {
            min_norm: 1e-3,
            max_norm: 100.0,
        }
    }
}

impl NormWatchdog {
    pub fn check(&self, vec: &[f32]) -> WatchdogVerdict {
        if vec.is_empty() || vec.iter().any(|v| !v.is_finite()) {
            return WatchdogVerdict::FallbackToRule(f32::NAN);
        }
        let norm = vec
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt() as f32;
        if !norm.is_finite() || norm < self.min_norm || norm > self.max_norm {
            WatchdogVerdict::FallbackToRule(norm)
        } else {
            WatchdogVerdict::Valid(norm)
        }
    }
}

pub use premium_discount_sds::{bank_internal_cohesion, gumbel_expected_max_keff};

/// Gumbel expected maximum over `n` independent standard-normal draws (`sqrt(2 ln n)` with Euler correction).
pub fn gumbel_expected_max(n: usize) -> f32 {
    if n <= 1 {
        return 0.0;
    }
    let nf = n as f64;
    let a = (2.0 * nf.ln()).sqrt();
    let b = a - ((nf.ln() + (4.0 * std::f64::consts::PI).ln()) / (2.0 * a));
    const EULER_MASCHERONI: f64 = 0.5772156649015329;
    (b + EULER_MASCHERONI / a).max(0.0) as f32
}

/// Divides the entire `net` matrix `[rows, cols]` by its global standard deviation `sigma_net`.
/// Returns `(normalized_matrix, sigma_net)`.
pub fn unit_normalize_net_matrix(net: &[f32], rows: usize, cols: usize) -> (Vec<f32>, f32) {
    assert_eq!(net.len(), rows * cols);
    if net.is_empty() {
        return (Vec::new(), 1.0);
    }
    let n = net.len() as f64;
    let mean = net.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = net
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let sigma = var.sqrt().max(1e-6) as f32;
    let out = net.iter().map(|&v| v / sigma).collect();
    (out, sigma)
}

/// Sibling-field margin relaxation matching runtime RELATIVE PREJUDICE GATE:
/// `delta_sib(c) = delta_cf * max(0.25, 1.0 - bank_cohesion)`.
pub fn sibling_relaxed_margin(delta_cf: f32, bank_cohesion: f32) -> f32 {
    let factor = (1.0 - bank_cohesion).clamp(0.25, 1.0);
    delta_cf * factor
}
