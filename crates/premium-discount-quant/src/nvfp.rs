//! Planar NVFP4 / NVFP8 preflight alignment, hardware-tier dispatch, CostBook GPU VRAM floor
//! estimation (`estimate_gen_vram_floor_mb`), and optional `candle` runtime wrapper.
//!
//! Zero-`candle` layout/preflight/CostBook helpers are always compiled;
//! `#[cfg(feature = "candle")]` adds [`NvfpLinear`] backed by `candle_core::quantized::nvfp::NvfpWeight`.

use std::path::Path;

use anyhow::Result;

use crate::bonsai::BonsaiSidecarFile;
use crate::gguf::{GgmlType, GgufFile};

/// Quantized linear weight format class for preflight & hardware selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormatKind {
    Q4K,
    Q5K,
    Q6K,
    Q8_0,
    BonsaiQ2G128,
    PlanarNvfp4,
    PlanarNvfp8,
    Bf16,
    F32,
}

impl QuantFormatKind {
    /// Required input-axis (`cols = K`) block alignment modulus.
    pub fn alignment_modulus(self) -> usize {
        match self {
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
            Self::BonsaiQ2G128 => 128,
            Self::Q8_0 => 32,
            Self::PlanarNvfp4 => 16,
            Self::PlanarNvfp8 => 8,
            Self::Bf16 | Self::F32 => 1,
        }
    }

    /// Effective bits per weight element (excluding low-rank rescue / highway adapters).
    pub fn effective_bits_per_elem(self) -> f32 {
        match self {
            Self::F32 => 32.0,
            Self::Bf16 => 16.0,
            Self::Q8_0 => 8.5,
            Self::PlanarNvfp8 => 8.0,
            Self::Q6K => 6.5625,
            Self::Q5K => 5.5,
            Self::Q4K | Self::PlanarNvfp4 => 4.5,
            Self::BonsaiQ2G128 => 2.125,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignmentMismatch {
    pub cols: usize,
    pub format: QuantFormatKind,
    pub required_modulus: usize,
    pub remainder: usize,
}

impl std::fmt::Display for AlignmentMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "cols={} not divisible by {} for {:?} (remainder={})",
            self.cols, self.required_modulus, self.format, self.remainder
        )
    }
}

impl std::error::Error for AlignmentMismatch {}

/// Preflight gate verifying `cols % format.alignment_modulus() == 0`.
pub fn check_input_alignment(cols: usize, fmt: QuantFormatKind) -> std::result::Result<(), AlignmentMismatch> {
    let m = fmt.alignment_modulus();
    let rem = if m > 1 { cols % m } else { 0 };
    if rem != 0 {
        return Err(AlignmentMismatch {
            cols,
            format: fmt,
            required_modulus: m,
            remainder: rem,
        });
    }
    Ok(())
}

/// Hardware execution tier for native FP4/FP8 vs fallback selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HardwareTier {
    BlackwellTensorCore,
    PreBlackwellCuda,
    Rocm,
    Vulkan,
    Metal,
    Cpu,
}

/// Selects middle-layer quantization format given hardware tier, input width `cols`, Bonsai preference,
/// and whether dynamic activation amplitudes exceed FP16/FP8 E4M3 bounds (`dynamic_act_exceeds_fp16`).
///
/// Enforces:
/// - Never selects FP4 on pre-Blackwell / non-native hardware (falls back to Bonsai or PlanarNvfp8 / Q6K).
/// - When `dynamic_act_exceeds_fp16` is true, avoids dynamic W8A8/FP8 activations and selects BF16/PlanarNvfp8 weight-only or Q8_0/Q6K with F32 accumulation.
/// - Checks exact `cols % modulus == 0` alignment, falling back safely if non-aligned.
pub fn select_middle_layer_format(
    tier: HardwareTier,
    cols: usize,
    prefer_bonsai: bool,
    dynamic_act_exceeds_fp16: bool,
) -> QuantFormatKind {
    if prefer_bonsai && check_input_alignment(cols, QuantFormatKind::BonsaiQ2G128).is_ok() {
        return QuantFormatKind::BonsaiQ2G128;
    }
    if tier == HardwareTier::BlackwellTensorCore
        && !dynamic_act_exceeds_fp16
        && check_input_alignment(cols, QuantFormatKind::PlanarNvfp4).is_ok()
    {
        return QuantFormatKind::PlanarNvfp4;
    }
    if matches!(
        tier,
        HardwareTier::BlackwellTensorCore | HardwareTier::PreBlackwellCuda | HardwareTier::Rocm
    ) && check_input_alignment(cols, QuantFormatKind::PlanarNvfp8).is_ok()
    {
        return QuantFormatKind::PlanarNvfp8;
    }
    if check_input_alignment(cols, QuantFormatKind::Q6K).is_ok() {
        return QuantFormatKind::Q6K;
    }
    if check_input_alignment(cols, QuantFormatKind::Q8_0).is_ok() {
        return QuantFormatKind::Q8_0;
    }
    QuantFormatKind::Bf16
}

/// Byte offsets of a 256-byte-aligned planar NVFP4 / NVFP8 buffer (`[qdata | bscale | rscale]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvfpPlanarMeta {
    pub is_nvfp4: bool,
    pub rows: usize,
    pub cols: usize,
    pub qdata_bytes: usize,
    pub bscale_off: usize,
    pub bscale_bytes: usize,
    pub rscale_off: usize,
    pub total_bytes: usize,
}

impl NvfpPlanarMeta {
    #[inline]
    pub const fn align256(x: usize) -> usize {
        x.div_ceil(256) * 256
    }

    pub fn nvfp4(rows: usize, cols: usize) -> Result<Self> {
        check_input_alignment(cols, QuantFormatKind::PlanarNvfp4)?;
        let qdata_bytes = rows * (cols / 2);
        let bscale_off = Self::align256(qdata_bytes);
        let bscale_bytes = rows * (cols / 16);
        let rscale_off = Self::align256(bscale_off + bscale_bytes);
        Ok(Self {
            is_nvfp4: true,
            rows,
            cols,
            qdata_bytes,
            bscale_off,
            bscale_bytes,
            rscale_off,
            total_bytes: rscale_off + rows * 4,
        })
    }

    pub fn nvfp8(rows: usize, cols: usize) -> Result<Self> {
        check_input_alignment(cols, QuantFormatKind::PlanarNvfp8)?;
        let qdata_bytes = rows * cols;
        let bscale_off = Self::align256(qdata_bytes);
        let rscale_off = bscale_off;
        Ok(Self {
            is_nvfp4: false,
            rows,
            cols,
            qdata_bytes,
            bscale_off,
            bscale_bytes: 0,
            rscale_off,
            total_bytes: rscale_off + rows * 4,
        })
    }
}

/// Header-derived GPU resident VRAM floor estimate combining base GGUF (excluding host-mmap token table)
/// plus post-load GPU-packed sidecar bytes (`Q2_0_G128` + dense rescue/highways).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramFloorEstimate {
    pub gguf_resident_bytes: u64,
    pub kept_head_bytes: u64,
    pub sidecar_gpu_bytes: u64,
    pub total_bytes: u64,
    pub floor_mb: u64,
    pub gguf_fingerprint: String,
    pub sidecar_fingerprint: Option<String>,
}

/// Estimates actual GPU-resident floor bytes from GGUF & sidecar headers alone (zero full-tensor load).
///
/// - When `tied_embed_host_mmap` is true, `token_embd.weight` / `embed_tokens.weight` is excluded from
///   `gguf_resident_bytes` and replaced by `kept_vocab_rows` Q8_0 bytes in `kept_head_bytes`.
/// - When `sidecar_path` is provided, its tensors are summed as post-load GPU packed bytes
///   (`Q2_0_G128` blocks + dense rescue_a/b + highways) rather than raw BF16 disk size.
pub fn estimate_gen_vram_floor_mb(
    gguf_path: &Path,
    sidecar_path: Option<&Path>,
    kept_vocab_rows: Option<usize>,
    tied_embed_host_mmap: bool,
    dense_elem_bytes: usize,
) -> Result<VramFloorEstimate> {
    let gguf = GgufFile::open(gguf_path)?;
    let mut gguf_resident_bytes = 0u64;
    let mut embed_cols = None;

    for (name, tensor) in &gguf.tensors {
        let is_embed = name == "token_embd.weight"
            || name == "model.embed_tokens.weight"
            || name == "language_model.embed_tokens.weight";
        if is_embed && tied_embed_host_mmap {
            let (_, cols) = tensor.rows_cols();
            embed_cols = Some(cols);
            continue;
        }
        gguf_resident_bytes = gguf_resident_bytes.saturating_add(tensor.nbytes() as u64);
    }

    let kept_head_bytes = match (kept_vocab_rows, embed_cols) {
        (Some(rows), Some(cols)) if cols > 0 => (rows * GgmlType::Q8_0.row_bytes(cols)) as u64,
        _ => 0,
    };

    let (sidecar_gpu_bytes, sidecar_fingerprint) = match sidecar_path {
        Some(sp) => {
            let sc = BonsaiSidecarFile::open(sp)?;
            (
                sc.estimate_gpu_packed_bytes(dense_elem_bytes),
                Some(sc.fingerprint_sha256()),
            )
        }
        None => (0, None),
    };

    let total_bytes = gguf_resident_bytes
        .saturating_add(kept_head_bytes)
        .saturating_add(sidecar_gpu_bytes);
    let floor_mb = total_bytes.div_ceil(1 << 20);

    Ok(VramFloorEstimate {
        gguf_resident_bytes,
        kept_head_bytes,
        sidecar_gpu_bytes,
        total_bytes,
        floor_mb,
        gguf_fingerprint: gguf.header_fingerprint_sha256(),
        sidecar_fingerprint,
    })
}

#[cfg(feature = "candle")]
pub mod candle_runtime {
    use anyhow::Result;
    use candle_core::quantized::nvfp::{NvfpFormat, NvfpWeight};
    use candle_core::{DType, Tensor};

    /// Runtime planar NVFP4/NVFP8 linear projection preserving F32 accumulation.
    #[derive(Debug, Clone)]
    pub struct NvfpLinear {
        weight: NvfpWeight,
    }

    impl NvfpLinear {
        pub fn from_f32_weight(w: &Tensor, format: NvfpFormat) -> Result<Self> {
            let weight = NvfpWeight::quantize(w, format)?;
            Ok(Self { weight })
        }

        pub fn wrap(weight: NvfpWeight) -> Self {
            Self { weight }
        }

        pub fn inner(&self) -> &NvfpWeight {
            &self.weight
        }

        pub fn storage_bytes(&self) -> usize {
            self.weight.storage_size_in_bytes()
        }

        /// Executes weight-only forward pass accumulating in F32 (never quantizing activations).
        pub fn forward_f32_accum(&self, x: &Tensor) -> Result<Tensor> {
            let orig_dt = x.dtype();
            let x_f32 = if orig_dt == DType::F32 {
                x.clone()
            } else {
                x.to_dtype(DType::F32)?
            };
            let y_f32 = self.weight.forward(&x_f32)?;
            if orig_dt == DType::F32 {
                Ok(y_f32)
            } else {
                Ok(y_f32.to_dtype(orig_dt)?)
            }
        }
    }
}

#[cfg(feature = "candle")]
pub use candle_runtime::NvfpLinear;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bonsai::{encode_matrix_stage0, write_safetensors_raw, RawStEntry};
    use crate::gguf::{GgufWriter, Kv, TensorDecl};
    use premium_discount_cpu_kernels::bonsai::{BLOCK_BYTES, BLOCK_ELEMS};

    #[test]
    fn alignment_preflight_checks_all_documented_widths() {
        for &w in &[1024usize, 2048, 2560, 3072, 4096] {
            for fmt in [
                QuantFormatKind::Q4K,
                QuantFormatKind::BonsaiQ2G128,
                QuantFormatKind::Q8_0,
                QuantFormatKind::PlanarNvfp4,
                QuantFormatKind::PlanarNvfp8,
            ] {
                assert!(check_input_alignment(w, fmt).is_ok(), "width {w} failed {fmt:?}");
            }
        }

        // Width 3420 fails 256/128/32/16 (3420 % 16 == 12)
        for fmt in [
            QuantFormatKind::Q4K,
            QuantFormatKind::BonsaiQ2G128,
            QuantFormatKind::Q8_0,
            QuantFormatKind::PlanarNvfp4,
        ] {
            assert!(check_input_alignment(3420, fmt).is_err());
        }
        assert!(check_input_alignment(3420, QuantFormatKind::Bf16).is_ok());

        // Width 4304 passes PlanarNvfp4 (4304 % 16 == 0) & PlanarNvfp8, fails 256/128/32
        assert!(check_input_alignment(4304, QuantFormatKind::PlanarNvfp4).is_ok());
        assert!(check_input_alignment(4304, QuantFormatKind::PlanarNvfp8).is_ok());
        assert!(check_input_alignment(4304, QuantFormatKind::Q4K).is_err());
        assert!(check_input_alignment(4304, QuantFormatKind::BonsaiQ2G128).is_err());
        assert!(check_input_alignment(4304, QuantFormatKind::Q8_0).is_err());
    }

    #[test]
    fn hardware_dispatch_guards_blackwell_and_fp16_overflow() {
        assert_eq!(
            select_middle_layer_format(HardwareTier::BlackwellTensorCore, 2048, false, false),
            QuantFormatKind::PlanarNvfp4
        );
        assert_eq!(
            select_middle_layer_format(HardwareTier::PreBlackwellCuda, 2048, true, false),
            QuantFormatKind::BonsaiQ2G128
        );
        assert_eq!(
            select_middle_layer_format(HardwareTier::PreBlackwellCuda, 2048, false, false),
            QuantFormatKind::PlanarNvfp8
        );
        assert_eq!(
            select_middle_layer_format(HardwareTier::BlackwellTensorCore, 2048, false, true),
            QuantFormatKind::PlanarNvfp8
        );
        assert_eq!(
            select_middle_layer_format(HardwareTier::Vulkan, 3420, true, false),
            QuantFormatKind::Bf16
        );
    }

    #[test]
    fn costbook_vram_floor_excludes_host_mmap_embed_and_packs_sidecar() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("pd-vram-floor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        let gguf_path = dir.join("base.gguf");
        let cols = 256usize;
        let vocab_rows = 128usize;
        let dense_rows = 64usize;
        let decls = vec![
            TensorDecl {
                name: "token_embd.weight".into(),
                ty: GgmlType::Q8_0,
                shape: vec![vocab_rows, cols],
            },
            TensorDecl {
                name: "blk.0.attn_q.weight".into(),
                ty: GgmlType::Q4K,
                shape: vec![dense_rows, cols],
            },
        ];
        let mut w = GgufWriter::create(&gguf_path, &[("general.name".into(), Kv::Str("test".into()))], decls)?;
        w.write(&vec![0u8; vocab_rows * GgmlType::Q8_0.row_bytes(cols)])?;
        w.write(&vec![0u8; dense_rows * GgmlType::Q4K.row_bytes(cols)])?;
        w.finish()?;

        let sc_path = dir.join("test-sidecar-bf16.safetensors");
        let w_mat = vec![0.05f32; 64 * cols];
        let enc = encode_matrix_stage0(&w_mat, 64, cols, "blk.4.ffn_gate.weight", None, 4)?;
        let nb = cols / BLOCK_ELEMS;
        write_safetensors_raw(
            &sc_path,
            &[
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.blocks",
                    dtype: "U8",
                    shape: vec![64, nb * BLOCK_BYTES],
                    bytes: &enc.blocks,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.sign",
                    dtype: "U8",
                    shape: vec![cols / 8],
                    bytes: &enc.sign,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.rescue_a",
                    dtype: "BF16",
                    shape: vec![4, cols],
                    bytes: &enc.rescue_a_bf16,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.rescue_b",
                    dtype: "BF16",
                    shape: vec![64, 4],
                    bytes: &enc.rescue_b_bf16,
                },
            ],
        )?;

        let est = estimate_gen_vram_floor_mb(&gguf_path, Some(&sc_path), Some(32), true, 2)?;
        assert_eq!(est.gguf_resident_bytes, (dense_rows * GgmlType::Q4K.row_bytes(cols)) as u64);
        assert_eq!(est.kept_head_bytes, (32 * GgmlType::Q8_0.row_bytes(cols)) as u64);
        assert!(est.sidecar_gpu_bytes > 0);
        assert!(est.sidecar_fingerprint.is_some());
        assert_eq!(est.total_bytes, est.gguf_resident_bytes + est.kept_head_bytes + est.sidecar_gpu_bytes);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn candle_nvfp_linear_forward_matches_f32() -> Result<()> {
        use candle_core::quantized::nvfp::NvfpFormat;
        use candle_core::{Device, Tensor};
        let (rows, cols, m) = (32usize, 64usize, 4usize);
        let w_vec: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let x_vec: Vec<f32> = (0..m * cols).map(|i| ((i as f32) * 0.19).cos() * 0.8).collect();
        let w = Tensor::from_vec(w_vec, (rows, cols), &Device::Cpu)?;
        let x = Tensor::from_vec(x_vec, (m, cols), &Device::Cpu)?;
        let exact = x.matmul(&w.t()?)?;

        let fp8 = NvfpLinear::from_f32_weight(&w, NvfpFormat::Nvfp8)?;
        let y8 = fp8.forward_f32_accum(&x)?;
        let err8 = (&y8 - &exact)?.abs()?.max(1)?.max(0)?.to_scalar::<f32>()?;
        assert!(err8 < 0.25, "nvfp8 max err={err8}");

        let fp4 = NvfpLinear::from_f32_weight(&w, NvfpFormat::Nvfp4)?;
        let y4 = fp4.forward_f32_accum(&x)?;
        let err4 = (&y4 - &exact)?.abs()?.max(1)?.max(0)?.to_scalar::<f32>()?;
        assert!(err4 < 0.8, "nvfp4 max err={err4}");
        Ok(())
    }
}
