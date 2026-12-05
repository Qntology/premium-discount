//! Lightweight self-distilled head architectures and `#[cfg(feature = "candle")]` inference:
//! - `GemmaDensePatchHead` (`5,913,600` params at 768d, `mlp_hidden = 2304`): fixes 3x3 average pooling blur &
//!   checkerboard attenuation via `Masked Partial DWConv3x3` + Option B manifold isolation + `NormWatchdog`.
//! - `PdEvalNavHead` (`4,328,960` params at 768d, `hidden_dim = 2816`): residual polarity/condition calibration.
//! - `ReflexGmoHead` (`197,376` base MLP params at `128->512->256` + `KPM2`): 256d MRL perceptual base + scoped Koopman bilinear step.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DensePatchHeadConfig {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_heads: usize,
    pub mlp_hidden: usize,
}

impl Default for DensePatchHeadConfig {
    fn default() -> Self {
        Self {
            in_dim: 768,
            out_dim: 768,
            num_heads: 4,
            mlp_hidden: 2304,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DensePatchHeadOutput {
    pub patch_embeds: Vec<f32>,
    pub probe_weights: Vec<f32>,
    pub pooled_768: Vec<f32>,
    pub watchdog_triggered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalNavHeadConfig {
    pub dim: usize,
    pub hidden_dim: usize,
}

impl Default for EvalNavHeadConfig {
    fn default() -> Self {
        Self {
            dim: 768,
            hidden_dim: 2816,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReflexGmoHeadConfig {
    pub stem_dim: usize,
    pub mrl_dim: usize,
    pub hidden_dim: usize,
}

impl Default for ReflexGmoHeadConfig {
    fn default() -> Self {
        Self {
            stem_dim: 128,
            mrl_dim: 256,
            hidden_dim: 512,
        }
    }
}

#[cfg(feature = "candle")]
pub mod candle_runtime {
    use std::path::Path;

    use anyhow::{bail, Result};
    use candle_core::{DType, Device, Module, Tensor, D};
    use candle_nn::{linear, linear_no_bias, ops, Linear, VarBuilder};

    use super::{DensePatchHeadConfig, DensePatchHeadOutput, EvalNavHeadConfig, ReflexGmoHeadConfig};
    use crate::math::{masked_partial_dwconv3x3, NormWatchdog, WatchdogVerdict};
    use crate::mrl::{unit_64, unit_64_inplace, MRL_MIN_DIM};
    use crate::shards::KoopmanDynamics;

    const RMS_EPS: f64 = 1e-6;

    fn reject_f16_dtype(dt: DType, ctx: &str) -> Result<()> {
        if dt == DType::F16 {
            bail!("{ctx}: DType::F16 is forbidden (BF16/F32 only)");
        }
        Ok(())
    }

    fn linear_f32_checked(in_d: usize, out_d: usize, vb: VarBuilder<'_>) -> Result<Linear> {
        reject_f16_dtype(vb.dtype(), "head linear")?;
        let lin = linear(in_d, out_d, vb)?;
        reject_f16_dtype(lin.weight().dtype(), "head linear weight")?;
        let w = if lin.weight().dtype() == DType::F32 {
            lin.weight().clone()
        } else {
            lin.weight().to_dtype(DType::F32)?
        };
        let b = match lin.bias() {
            Some(bt) => {
                reject_f16_dtype(bt.dtype(), "head linear bias")?;
                Some(if bt.dtype() == DType::F32 {
                    bt.clone()
                } else {
                    bt.to_dtype(DType::F32)?
                })
            }
            None => None,
        };
        Ok(Linear::new(w, b))
    }

    fn linear_no_bias_f32_checked(in_d: usize, out_d: usize, vb: VarBuilder<'_>) -> Result<Linear> {
        reject_f16_dtype(vb.dtype(), "head linear_no_bias")?;
        let lin = linear_no_bias(in_d, out_d, vb)?;
        reject_f16_dtype(lin.weight().dtype(), "head linear_no_bias weight")?;
        let w = if lin.weight().dtype() == DType::F32 {
            lin.weight().clone()
        } else {
            lin.weight().to_dtype(DType::F32)?
        };
        Ok(Linear::new(w, None))
    }

    fn load_optional_watchdog(vb: &VarBuilder) -> Result<NormWatchdog> {
        if !vb.contains_tensor("watchdog_bounds") {
            return Ok(NormWatchdog::default());
        }
        let t = vb.get(2, "watchdog_bounds")?;
        reject_f16_dtype(t.dtype(), "watchdog_bounds")?;
        let vals = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        if vals.len() != 2 || !vals[0].is_finite() || !vals[1].is_finite() || vals[0] <= 0.0 || vals[0] > vals[1] {
            bail!("invalid watchdog_bounds tensor: {:?}", vals);
        }
        Ok(NormWatchdog {
            min_norm: vals[0],
            max_norm: vals[1],
        })
    }

    fn rms_norm_f32(x: &Tensor, weight: Option<&Tensor>) -> Result<Tensor> {
        let x_f32 = if x.dtype() == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let inv = x_f32
            .sqr()?
            .mean_keepdim(D::Minus1)?
            .affine(1.0, RMS_EPS)?
            .powf(-0.5)?;
        let y = x_f32.broadcast_mul(&inv)?;
        match weight {
            Some(w) => Ok(y.broadcast_mul(w)?),
            None => Ok(y),
        }
    }

    fn det_tensor(rows: usize, cols: usize, seed: u64, scale: f32, device: &Device) -> Result<Tensor> {
        let mut s = seed.max(1);
        let data: Vec<f32> = (0..rows * cols)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f32) / ((1u64 << 53) as f32);
                (u - 0.5) * 2.0 * scale
            })
            .collect();
        Ok(Tensor::from_vec(data, (rows, cols), device)?)
    }

    /// Dense patch head combining `tap_norm`, `Masked Partial DWConv3x3`, Option B global MAP pooling,
    /// unidirectional context residual `ctx_proj(stop_grad(g_raw))`, and Euclidean `NormWatchdog`.
    pub struct GemmaDensePatchHead {
        cfg: DensePatchHeadConfig,
        tap_norm_w: Tensor,
        dw_weight: Vec<f32>,
        dw_bias: Vec<f32>,
        local_gate: Tensor,
        v_proj: Linear,
        q_probe: Tensor,
        k_proj: Linear,
        out_proj: Linear,
        ctx_proj: Linear,
        mlp_fc1: Linear,
        mlp_fc2: Linear,
        watchdog: NormWatchdog,
    }

    impl GemmaDensePatchHead {
        pub fn from_vb(vb: &VarBuilder, cfg: DensePatchHeadConfig) -> Result<Self> {
            reject_f16_dtype(vb.dtype(), "GemmaDensePatchHead")?;
            if cfg.num_heads == 0 || cfg.in_dim % cfg.num_heads != 0 {
                bail!(
                    "GemmaDensePatchHead invalid heads: in_dim={} not divisible by num_heads={}",
                    cfg.in_dim,
                    cfg.num_heads
                );
            }
            let d = cfg.in_dim;
            let o = cfg.out_dim;
            let tap_norm_raw = vb.pp("tap_norm").get(d, "weight")?;
            reject_f16_dtype(tap_norm_raw.dtype(), "tap_norm.weight")?;
            let tap_norm_w = tap_norm_raw.to_dtype(DType::F32)?;
            let dw_w_raw = vb.pp("dw_conv").get((9, d), "weight")?;
            reject_f16_dtype(dw_w_raw.dtype(), "dw_conv.weight")?;
            let dw_weight = dw_w_raw
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let dw_b_raw = vb.pp("dw_conv").get(d, "bias")?;
            reject_f16_dtype(dw_b_raw.dtype(), "dw_conv.bias")?;
            let dw_bias = dw_b_raw
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let lg_raw = vb.get(d, "local_gate")?;
            reject_f16_dtype(lg_raw.dtype(), "local_gate")?;
            let local_gate = lg_raw.to_dtype(DType::F32)?;
            let v_proj = linear_f32_checked(d, d, vb.pp("map").pp("v_proj"))?;
            let q_probe_raw = vb.pp("map").get((cfg.num_heads, d / cfg.num_heads), "q_probe")?;
            reject_f16_dtype(q_probe_raw.dtype(), "map.q_probe")?;
            let q_probe = q_probe_raw.to_dtype(DType::F32)?;
            let k_proj = linear_f32_checked(d, d, vb.pp("map").pp("k_proj"))?;
            let out_proj = linear_f32_checked(d, o, vb.pp("map").pp("out_proj"))?;
            let ctx_proj = linear_no_bias_f32_checked(o, o, vb.pp("ctx_proj"))?;
            let mlp_fc1 = linear_f32_checked(o, cfg.mlp_hidden, vb.pp("mlp").pp("fc1"))?;
            let mlp_fc2 = linear_f32_checked(cfg.mlp_hidden, o, vb.pp("mlp").pp("fc2"))?;
            let watchdog = load_optional_watchdog(vb)?;
            Ok(Self {
                cfg,
                tap_norm_w,
                dw_weight,
                dw_bias,
                local_gate,
                v_proj,
                q_probe,
                k_proj,
                out_proj,
                ctx_proj,
                mlp_fc1,
                mlp_fc2,
                watchdog,
            })
        }

        pub fn from_safetensors(path: &Path, cfg: DensePatchHeadConfig, device: &Device) -> Result<Self> {
            let st = candle_core::safetensors::load(path, device)?;
            for (name, t) in &st {
                reject_f16_dtype(t.dtype(), &format!("safetensors tensor {name}"))?;
            }
            let vb = VarBuilder::from_tensors(st, DType::F32, device);
            Self::from_vb(&vb, cfg)
        }

        /// Builds a deterministic zero-checkpoint synthetic head for Tier 0/1 unit tests.
        pub fn synthetic_for_tests(cfg: DensePatchHeadConfig, seed: u64, device: &Device) -> Result<Self> {
            if cfg.num_heads == 0 || cfg.in_dim % cfg.num_heads != 0 {
                bail!(
                    "GemmaDensePatchHead invalid heads: in_dim={} not divisible by num_heads={}",
                    cfg.in_dim,
                    cfg.num_heads
                );
            }
            let d = cfg.in_dim;
            let o = cfg.out_dim;
            let hd = d / cfg.num_heads;
            let tap_norm_w = Tensor::ones((d,), DType::F32, device)?;
            let mut dw_weight = vec![0.0f32; 9 * d];
            // Center tap = 0.2 so masked partial conv preserves scale cleanly
            for ch in 0..d {
                dw_weight[4 * d + ch] = 0.2;
            }
            let dw_bias = vec![0.0f32; d];
            let local_gate = Tensor::zeros((d,), DType::F32, device)?; // sigmoid(0) = 0.5
            let lin = |r: usize, c: usize, s: u64| -> Result<Linear> {
                Ok(Linear::new(
                    det_tensor(r, c, s, 0.05, device)?,
                    Some(Tensor::zeros((r,), DType::F32, device)?),
                ))
            };
            Ok(Self {
                cfg,
                tap_norm_w,
                dw_weight,
                dw_bias,
                local_gate,
                v_proj: lin(d, d, seed + 1)?,
                q_probe: det_tensor(cfg.num_heads, hd, seed + 2, 0.2, device)?,
                k_proj: lin(d, d, seed + 3)?,
                out_proj: lin(o, d, seed + 4)?,
                ctx_proj: Linear::new(det_tensor(o, o, seed + 5, 0.05, device)?, None),
                mlp_fc1: lin(cfg.mlp_hidden, o, seed + 6)?,
                mlp_fc2: lin(o, cfg.mlp_hidden, seed + 7)?,
                watchdog: NormWatchdog::default(),
            })
        }

        pub fn config(&self) -> DensePatchHeadConfig {
            self.cfg
        }

        /// Evaluates dense patch grid `[gh * gw, in_dim]` with optional sparse `open_cells` subset.
        /// Uses F32 accumulation throughout and `unit_64` L2 finalization.
        pub fn forward_masked(
            &self,
            h_tap: &Tensor,
            grid: (usize, usize),
            open_cells: &[usize],
        ) -> Result<DensePatchHeadOutput> {
            let (gh, gw) = grid;
            let cells = gh * gw;
            let (n, d) = h_tap.dims2()?;
            if d != self.cfg.in_dim {
                bail!("GemmaDensePatchHead expected dim {}, got {d}", self.cfg.in_dim);
            }
            if n != cells {
                bail!("GemmaDensePatchHead expected {cells} grid tokens ({gh}x{gw}), got {n}");
            }

            let h_norm = rms_norm_f32(h_tap, Some(&self.tap_norm_w))?;
            let h_norm_cpu = h_norm.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let mut mask = vec![0u8; cells];
            if open_cells.is_empty() {
                mask.fill(1);
            } else {
                for &c in open_cells {
                    if c >= cells {
                        bail!("open cell {c} out of range for {gh}x{gw}");
                    }
                    mask[c] = 1;
                }
            }
            let dw_cpu = masked_partial_dwconv3x3(
                &h_norm_cpu,
                &mask,
                gh,
                gw,
                d,
                &self.dw_weight,
                &self.dw_bias,
            )?;
            let dw_tensor = Tensor::from_vec(dw_cpu, (cells, d), h_tap.device())?;
            let gate = ops::sigmoid(&self.local_gate)?;
            let x_local = (h_norm + dw_tensor.broadcast_mul(&gate)?)?;

            // Gather open tokens in order if sparse, else all cells
            let open_indices: Vec<usize> = if open_cells.is_empty() {
                (0..cells).collect()
            } else {
                open_cells.to_vec()
            };
            let idx_u32: Vec<u32> = open_indices.iter().map(|&c| c as u32).collect();
            let idx_t = Tensor::from_vec(idx_u32, open_indices.len(), h_tap.device())?;
            let x_open = x_local.index_select(&idx_t, 0)?;

            let m = open_indices.len();
            let nh = self.cfg.num_heads;
            let hd = d / nh;
            let v = self.v_proj.forward(&x_open)?; // [m, d]
            let k = self.k_proj.forward(&x_open)?.reshape((m, nh, hd))?;
            let k_t = k.transpose(0, 1)?; // [nh, m, hd]
            let v_h = v.reshape((m, nh, hd))?.transpose(0, 1)?; // [nh, m, hd]
            let q_exp = self.q_probe.unsqueeze(1)?; // [nh, 1, hd]
            let scores = q_exp
                .matmul(&k_t.transpose(1, 2)?)?
                .affine(1.0 / (hd as f64).sqrt(), 0.0)?; // [nh, 1, m]
            let attn = ops::softmax_last_dim(&scores)?; // [nh, 1, m]
            let u_pool_h = attn.matmul(&v_h)?; // [nh, 1, hd]
            let u_pool = u_pool_h.transpose(0, 1)?.reshape((1, d))?;
            let g_raw_t = self.out_proj.forward(&u_pool)?; // [1, out_dim]
            let g_raw_vec = g_raw_t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;

            // Patch path + unidirectional global context residual
            let v_patch = self.out_proj.forward(&v)?;
            let ctx = self.ctx_proj.forward(&g_raw_t)?; // [1, out_dim]
            let patch_in = v_patch.broadcast_add(&ctx)?;
            let mlp_h = self.mlp_fc1.forward(&patch_in)?.gelu()?;
            let patch_raw = (patch_in + self.mlp_fc2.forward(&mlp_h)?)?;
            let mut patch_vec = patch_raw.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;

            let probe_mat = attn.squeeze(1)?.mean(0)?.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
            let pooled_wd = self.watchdog.check(&g_raw_vec);
            let mut watchdog_triggered = matches!(pooled_wd, WatchdogVerdict::FallbackToRule(_));
            let pooled_768 = unit_64(&g_raw_vec);

            let out_dim = self.cfg.out_dim;
            for chunk in patch_vec.chunks_exact_mut(out_dim) {
                if matches!(self.watchdog.check(chunk), WatchdogVerdict::FallbackToRule(_)) {
                    watchdog_triggered = true;
                }
                unit_64_inplace(chunk);
            }

            Ok(DensePatchHeadOutput {
                patch_embeds: patch_vec,
                probe_weights: probe_mat,
                pooled_768,
                watchdog_triggered,
            })
        }
    }

    /// Residual polarity/condition evaluation calibration head (`pd_eval_nav_head`).
    pub struct PdEvalNavHead {
        cfg: EvalNavHeadConfig,
        fc1: Linear,
        fc2: Linear,
        watchdog: NormWatchdog,
    }

    impl PdEvalNavHead {
        pub fn from_vb(vb: &VarBuilder, cfg: EvalNavHeadConfig) -> Result<Self> {
            reject_f16_dtype(vb.dtype(), "PdEvalNavHead")?;
            Ok(Self {
                cfg,
                fc1: linear_f32_checked(cfg.dim, cfg.hidden_dim, vb.pp("fc1"))?,
                fc2: linear_f32_checked(cfg.hidden_dim, cfg.dim, vb.pp("fc2"))?,
                watchdog: load_optional_watchdog(vb)?,
            })
        }

        pub fn from_safetensors(path: &Path, cfg: EvalNavHeadConfig, device: &Device) -> Result<Self> {
            let st = candle_core::safetensors::load(path, device)?;
            for (name, t) in &st {
                reject_f16_dtype(t.dtype(), &format!("safetensors tensor {name}"))?;
            }
            let vb = VarBuilder::from_tensors(st, DType::F32, device);
            Self::from_vb(&vb, cfg)
        }

        pub fn synthetic_for_tests(cfg: EvalNavHeadConfig, seed: u64, device: &Device) -> Result<Self> {
            let fc1 = Linear::new(
                det_tensor(cfg.hidden_dim, cfg.dim, seed, 0.03, device)?,
                Some(Tensor::zeros((cfg.hidden_dim,), DType::F32, device)?),
            );
            let fc2 = Linear::new(
                det_tensor(cfg.dim, cfg.hidden_dim, seed + 1, 0.03, device)?,
                Some(Tensor::zeros((cfg.dim,), DType::F32, device)?),
            );
            Ok(Self {
                cfg,
                fc1,
                fc2,
                watchdog: NormWatchdog::default(),
            })
        }

        pub fn forward_batch(&self, embed_768: &Tensor) -> Result<Vec<(Vec<f32>, bool)>> {
            reject_f16_dtype(embed_768.dtype(), "PdEvalNavHead::forward_batch")?;
            let x = if embed_768.rank() == 1 {
                embed_768.unsqueeze(0)?
            } else {
                embed_768.clone()
            };
            let x = if x.dtype() == DType::F32 {
                x
            } else {
                x.to_dtype(DType::F32)?
            };
            let (batch, dim) = x.dims2()?;
            if dim != self.cfg.dim {
                bail!("PdEvalNavHead expected dim {}, got {dim}", self.cfg.dim);
            }
            let h = self.fc1.forward(&x)?.gelu()?;
            let out = (x + self.fc2.forward(&h)?)?;
            let flat = out.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let mut res = Vec::with_capacity(batch);
            for row in flat.chunks_exact(dim) {
                let triggered = matches!(self.watchdog.check(row), WatchdogVerdict::FallbackToRule(_));
                res.push((unit_64(row), triggered));
            }
            Ok(res)
        }

        pub fn forward(&self, embed_768: &Tensor) -> Result<(Vec<f32>, bool)> {
            let mut rows = self.forward_batch(embed_768)?;
            if rows.len() != 1 {
                bail!("PdEvalNavHead::forward expects single item (batch=1), got {} — use forward_batch", rows.len());
            }
            Ok(rows.remove(0))
        }
    }

    /// 256d MRL perceptual base + Koopman bilinear transition reflex head (`reflex_gmo_head`).
    pub struct ReflexGmoHead {
        cfg: ReflexGmoHeadConfig,
        fc1: Linear,
        fc2: Linear,
        watchdog: NormWatchdog,
    }

    impl ReflexGmoHead {
        pub fn from_vb(vb: &VarBuilder, cfg: ReflexGmoHeadConfig) -> Result<Self> {
            reject_f16_dtype(vb.dtype(), "ReflexGmoHead")?;
            if cfg.mrl_dim < MRL_MIN_DIM {
                bail!(
                    "ReflexGmoHead requires mrl_dim >= {MRL_MIN_DIM}, got {}",
                    cfg.mrl_dim
                );
            }
            Ok(Self {
                cfg,
                fc1: linear_f32_checked(cfg.stem_dim, cfg.hidden_dim, vb.pp("fc1"))?,
                fc2: linear_f32_checked(cfg.hidden_dim, cfg.mrl_dim, vb.pp("fc2"))?,
                watchdog: load_optional_watchdog(vb)?,
            })
        }

        pub fn from_safetensors(path: &Path, cfg: ReflexGmoHeadConfig, device: &Device) -> Result<Self> {
            let st = candle_core::safetensors::load(path, device)?;
            for (name, t) in &st {
                reject_f16_dtype(t.dtype(), &format!("safetensors tensor {name}"))?;
            }
            let vb = VarBuilder::from_tensors(st, DType::F32, device);
            Self::from_vb(&vb, cfg)
        }

        pub fn synthetic_for_tests(cfg: ReflexGmoHeadConfig, seed: u64, device: &Device) -> Result<Self> {
            if cfg.mrl_dim < MRL_MIN_DIM {
                bail!(
                    "ReflexGmoHead requires mrl_dim >= {MRL_MIN_DIM}, got {}",
                    cfg.mrl_dim
                );
            }
            Ok(Self {
                cfg,
                fc1: Linear::new(
                    det_tensor(cfg.hidden_dim, cfg.stem_dim, seed, 0.05, device)?,
                    Some(Tensor::zeros((cfg.hidden_dim,), DType::F32, device)?),
                ),
                fc2: Linear::new(
                    det_tensor(cfg.mrl_dim, cfg.hidden_dim, seed + 1, 0.05, device)?,
                    Some(Tensor::zeros((cfg.mrl_dim,), DType::F32, device)?),
                ),
                watchdog: NormWatchdog::default(),
            })
        }

        pub fn forward_step(
            &self,
            stem_feat: &[f32],
            u_t: &[f32],
            koopman: &KoopmanDynamics,
            expected_scope: &str,
            device: &Device,
        ) -> Result<(Vec<f32>, Vec<f32>, bool)> {
            if stem_feat.len() != self.cfg.stem_dim {
                bail!(
                    "ReflexGmoHead expected stem_dim {}, got {}",
                    self.cfg.stem_dim,
                    stem_feat.len()
                );
            }
            let x = Tensor::from_vec(stem_feat.to_vec(), (1, self.cfg.stem_dim), device)?;
            let h = self.fc1.forward(&x)?.gelu()?;
            let z_t_raw = self
                .fc2
                .forward(&h)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let wd_z = self.watchdog.check(&z_t_raw);
            let z_t = unit_64(&z_t_raw);
            let z_next_raw = koopman.step(expected_scope, &z_t, u_t)?;
            let wd_next = self.watchdog.check(&z_next_raw);
            let triggered = matches!(wd_z, WatchdogVerdict::FallbackToRule(_))
                || matches!(wd_next, WatchdogVerdict::FallbackToRule(_));
            Ok((z_t, unit_64(&z_next_raw), triggered))
        }
    }
}

#[cfg(feature = "candle")]
pub use candle_runtime::{GemmaDensePatchHead, PdEvalNavHead, ReflexGmoHead};
