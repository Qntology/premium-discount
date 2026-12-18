//! Verifies Python↔Rust parity for MCDH-X/MCTH-X safetensors and parity JSON.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use premium_discount_distill::mcdh::{McdhHead, McdhInput, McdhOutput};
use premium_discount_distill::mcth::{McthHead, McthInput, McthOutput};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Parity {
    mcdh_input: McdhInput,
    mcdh_output: McdhOutput,
    mcth_input: McthInput,
    mcth_output: McthOutput,
}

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

fn check(name: &str, actual: &[f32], expected: &[f32], min_cos: f64) -> Result<f64> {
    if actual.len() != expected.len() {
        bail!("{name}: length {} != {}", actual.len(), expected.len());
    }
    let cos = cosine(actual, expected);
    if cos < min_cos {
        bail!("{name}: cosine {cos} < {min_cos}");
    }
    Ok(cos)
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
    let parity: Parity =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta_parity.json"))?)?;
    assert_manifest(&dir)?;
    let mcdh = McdhHead::from_safetensors(&dir.join("meta_checkpoint_distill_head.safetensors"))?;
    let mcth = McthHead::from_safetensors(&dir.join("meta_course_trajectory_head.safetensors"))?;
    let mcdh_out = mcdh.forward(&parity.mcdh_input);
    let mcth_out = mcth.forward(&parity.mcth_input);
    let c64 = check("mcdh.z64", &mcdh_out.z64, &parity.mcdh_output.z64, 0.99999)?;
    let c256 = check(
        "mcdh.z256",
        &mcdh_out.z256,
        &parity.mcdh_output.z256,
        0.99999,
    )?;
    let c768 = check(
        "mcdh.z768",
        &mcdh_out.z768,
        &parity.mcdh_output.z768,
        0.99999,
    )?;
    let course = check(
        "mcth.course",
        &mcth_out.course_summary,
        &parity.mcth_output.course_summary,
        0.99999,
    )?;
    let jepa = check(
        "mcth.jepa",
        &mcth_out.jepa_bridge,
        &parity.mcth_output.jepa_bridge,
        0.99999,
    )?;
    let aux = check("mcth.aux", &mcth_out.aux, &parity.mcth_output.aux, 0.99999)?;
    println!(
        "[VERIFY_META_HEADS] PASS mcdh=({c64:.8},{c256:.8},{c768:.8}) mcth=({course:.8},{jepa:.8},{aux:.8})"
    );
    Ok(())
}

fn assert_manifest(dir: &Path) -> Result<()> {
    let text = std::fs::read_to_string(dir.join("meta_heads_manifest.json"))?;
    let value: serde_json::Value = serde_json::from_str(&text)?;
    if value["mcdh_params"].as_u64() != Some(5_916_672)
        || value["mcth_params"].as_u64() != Some(2_777_088)
    {
        bail!("manifest parameter count mismatch");
    }
    Ok(())
}
