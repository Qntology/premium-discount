//! Domain-neutral 1-Pass BF16-only WLS Pyramid quantization guards & preflight rules.
//!
//! Enforces:
//! - Single-pass quantization strictly from unquantized float sources (`BF16`/`F16`/`F32`), rejecting
//!   double-quantization (`Q8_0 -> Q4_K`).
//! - `tie_word_embeddings = true` models must NOT physically delete rows from the GGUF embedding table;
//!   they must use host mmap + runtime `TrimmedHead` row views.
//! - Input-axis (`cols = K`) block alignment preflight checks.

use anyhow::{bail, Result};

use crate::gguf::GgmlType;
use crate::safetensors::Dtype;

/// Action decided by a caller-supplied pyramid allocation plan for each weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PyramidTensorAction {
    KeepOriginal,
    Quantize(GgmlType),
    OmitToSidecar,
}

/// Validates that a tensor comes directly from an unquantized floating-point source (`BF16`, `F16`, `F32`)
/// rather than an already-quantized file (blocking error accumulation from double quantization).
pub fn validate_single_pass_source(dtype: Dtype) -> Result<()> {
    match dtype {
        Dtype::BF16 | Dtype::F16 | Dtype::F32 => Ok(()),
    }
}

/// Validates that models with `tie_word_embeddings = true` never physically delete rows from the
/// shared embedding table on disk, requiring host mmap + runtime `TrimmedHead` row view instead.
pub fn validate_tied_vocab_trim(tie_word_embeddings: bool, physical_row_delete: bool) -> Result<()> {
    if tie_word_embeddings && physical_row_delete {
        bail!(
            "cannot physically delete rows when tie_word_embeddings = true; use host mmap + runtime TrimmedHead view"
        );
    }
    Ok(())
}

/// Preflight gate verifying `cols.is_multiple_of(target.block_size())` before block quantization.
pub fn preflight_tensor_quant(name: &str, cols: usize, target: GgmlType) -> Result<GgmlType> {
    let bs = target.block_size();
    if bs > 1 && !cols.is_multiple_of(bs) {
        bail!(
            "{name}: input width cols={cols} is not a multiple of block_size={bs} for {target:?}"
        );
    }
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pass_and_tied_guards_work() {
        assert!(validate_single_pass_source(Dtype::BF16).is_ok());
        assert!(validate_single_pass_source(Dtype::F16).is_ok());
        assert!(validate_single_pass_source(Dtype::F32).is_ok());

        assert!(validate_tied_vocab_trim(true, true).is_err());
        assert!(validate_tied_vocab_trim(true, false).is_ok());
        assert!(validate_tied_vocab_trim(false, true).is_ok());
    }

    #[test]
    fn preflight_gate_catches_non_aligned_cols() {
        assert_eq!(preflight_tensor_quant("ok_256", 2048, GgmlType::Q4K).unwrap(), GgmlType::Q4K);
        assert!(preflight_tensor_quant("bad_3420_q4k", 3420, GgmlType::Q4K).is_err());
        assert!(preflight_tensor_quant("bad_3420_q8", 3420, GgmlType::Q8_0).is_err());
        assert_eq!(
            preflight_tensor_quant("ok_3420_bf16", 3420, GgmlType::BF16).unwrap(),
            GgmlType::BF16
        );
        assert!(preflight_tensor_quant("bad_4304_q4k", 4304, GgmlType::Q4K).is_err());
    }
}
