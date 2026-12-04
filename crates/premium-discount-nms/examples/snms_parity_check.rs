//! Cross-language Python -> Rust binary parity check for `stanza_static_nms_v2.safetensors`.

use anyhow::{bail, Context, Result};
use premium_discount_nms::utterance::StaticNmsRuntime;
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct RefPayload {
    sub_ids: Vec<u32>,
    word_ptr: Vec<u32>,
    upos_logits: Vec<f32>,
    arc_scores: Vec<f32>,
    word_vecs_256: Vec<f32>,
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        bail!("length mismatch: rust {} != ref {}", a.len(), b.len());
    }
    Ok(a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max))
}

fn main() -> Result<()> {
    let mut artifact: Option<PathBuf> = None;
    let mut ref_json: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--artifact" => artifact = Some(PathBuf::from(args.next().context("--artifact requires a value")?)),
            "--ref-json" => ref_json = Some(PathBuf::from(args.next().context("--ref-json requires a value")?)),
            other => bail!("unknown flag {other}"),
        }
    }
    let artifact = artifact.context("missing --artifact")?;
    let ref_json = ref_json.context("missing --ref-json")?;

    let st_bytes = std::fs::read(&artifact)?;
    let rt = StaticNmsRuntime::from_safetensors_bytes(&st_bytes)?;
    let ref_data: RefPayload = serde_json::from_slice(&std::fs::read(&ref_json)?)?;

    let out = rt.forward_tokens(&ref_data.sub_ids, &ref_data.word_ptr, None, None)?;
    let upos_diff = max_abs_diff(&out.upos_logits, &ref_data.upos_logits)?;
    let arc_diff = max_abs_diff(&out.arc_scores, &ref_data.arc_scores)?;
    let flat_vecs: Vec<f32> = out.word_vecs_256.iter().flat_map(|v| v.iter().copied()).collect();
    let vec_diff = max_abs_diff(&flat_vecs, &ref_data.word_vecs_256)?;

    println!("snms_parity_check max_diff: upos={upos_diff:.3e} arc={arc_diff:.3e} vec256={vec_diff:.3e}");
    let tol = 1e-4f32;
    if upos_diff >= tol || arc_diff >= tol || vec_diff >= tol {
        bail!("parity tolerance exceeded (> {tol})");
    }
    Ok(())
}
