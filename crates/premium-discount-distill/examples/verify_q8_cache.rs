//! Cross-language Q8_0 cache reader and numerical dequantization parity check.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use premium_discount_distill::q8_cache::read_q8_cache;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += x as f64 * y as f64;
        na += (x as f64).powi(2);
        nb += (y as f64).powi(2);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn check_file(cache_path: &std::path::Path, f32_path: &std::path::Path) -> Result<usize> {
    let tensors = read_q8_cache(cache_path)?;
    let reference = candle_core::safetensors::load(f32_path, &Device::Cpu)?;
    if tensors.len() != reference.len() {
        bail!(
            "{}: tensor count {} != reference {}",
            cache_path.display(),
            tensors.len(),
            reference.len()
        );
    }
    for tensor in &tensors {
        let expected = reference
            .get(&tensor.name)
            .with_context(|| format!("missing F32 tensor {}", tensor.name))?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let restored = tensor.dequantize();
        if restored.len() != expected.len() {
            bail!(
                "{}: len {} != {}",
                tensor.name,
                restored.len(),
                expected.len()
            );
        }
        let expected_zero = expected.iter().all(|&x| x == 0.0);
        let restored_zero = restored.iter().all(|&x| x == 0.0);
        if expected_zero && restored_zero {
            continue;
        }
        if expected_zero != restored_zero {
            bail!("{}: one side is an all-zero tensor", tensor.name);
        }
        let cos = cosine(&restored, &expected);
        if cos < 0.9999 {
            bail!("{}: Q8 cosine {cos} < 0.9999", tensor.name);
        }
    }
    Ok(tensors.len())
}

fn main() -> Result<()> {
    let mut dir = PathBuf::from(".");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--dir" {
            i += 1;
            dir = PathBuf::from(args.get(i).context("missing --dir")?);
        }
        i += 1;
    }
    let mcdh = check_file(
        &dir.join("meta_checkpoint_distill_head.q8_0.bin"),
        &dir.join("meta_checkpoint_distill_head.safetensors"),
    )?;
    let mcth = check_file(
        &dir.join("meta_course_trajectory_head.q8_0.bin"),
        &dir.join("meta_course_trajectory_head.safetensors"),
    )?;
    println!("[VERIFY_Q8_CACHE] PASS mcdh={mcdh} mcth={mcth} cosine>=0.9999");
    Ok(())
}
