//! Offline verifier checking exact Rust <-> Python parity on real distilled
//! `gemma_dense_patch_head.safetensors`, `pd_eval_nav_head.safetensors`,
//! `reflex_gmo_head.safetensors`, and `koopman_dyn.kpm2` artifacts.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use premium_discount_distill::heads::{
    DensePatchHeadConfig, EvalNavHeadConfig, GemmaDensePatchHead, PdEvalNavHead, ReflexGmoHead,
    ReflexGmoHeadConfig,
};
use premium_discount_distill::shards::read_kpm2;
use serde::Deserialize;

#[derive(Deserialize)]
struct DenseRef {
    grid: [usize; 2],
    h_tap: Vec<Vec<f32>>,
    pooled_768: Vec<f32>,
    patch_embeds: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct NavRef {
    input: Vec<f32>,
    output: Vec<f32>,
}

#[derive(Deserialize)]
struct ReflexRef {
    scope_id: String,
    stem: Vec<f32>,
    u_t: Vec<f32>,
    z_t: Vec<f32>,
    z_next: Vec<f32>,
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = PathBuf::from(".");
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--dir" {
            i += 1;
            dir = PathBuf::from(args.get(i).context("missing --dir")?);
        }
        i += 1;
    }

    let dev = Device::Cpu;

    // 1. Verify GemmaDensePatchHead
    let dense_path = dir.join("gemma_dense_patch_head.safetensors");
    let dense_ref_path = dir.join("dense_ref.json");
    let dense = GemmaDensePatchHead::from_safetensors(&dense_path, DensePatchHeadConfig::default(), &dev)?;
    let dref: DenseRef = serde_json::from_str(&std::fs::read_to_string(&dense_ref_path)?)?;
    let n_patches = dref.grid[0] * dref.grid[1];
    let flat_tap: Vec<f32> = dref.h_tap.into_iter().flatten().collect();
    let tap_t = Tensor::from_vec(flat_tap, (n_patches, 768), &dev)?.to_dtype(DType::F32)?;
    let dout = dense.forward_masked(&tap_t, (dref.grid[0], dref.grid[1]), &[])?;
    if dout.watchdog_triggered {
        bail!("GemmaDensePatchHead watchdog_triggered unexpectedly on validation sample");
    }
    let cos_pool = cosine(&dout.pooled_768, &dref.pooled_768);
    let err_pool = max_abs(&dout.pooled_768, &dref.pooled_768);
    let want_patches: Vec<f32> = dref.patch_embeds.into_iter().flatten().collect();
    let cos_patches = cosine(&dout.patch_embeds, &want_patches);
    let err_patches = max_abs(&dout.patch_embeds, &want_patches);
    if cos_pool < 0.999999 || err_pool > 1e-5 || cos_patches < 0.999999 || err_patches > 1e-5 {
        bail!(
            "GemmaDensePatchHead parity failed: cos_pool={cos_pool}, err_pool={err_pool}, cos_patches={cos_patches}, err_patches={err_patches}"
        );
    }

    // 2. Verify PdEvalNavHead
    let nav_path = dir.join("pd_eval_nav_head.safetensors");
    let nav_ref_path = dir.join("nav_ref.json");
    let nav = PdEvalNavHead::from_safetensors(&nav_path, EvalNavHeadConfig::default(), &dev)?;
    let nref: NavRef = serde_json::from_str(&std::fs::read_to_string(&nav_ref_path)?)?;
    let (nav_out, nav_trig) = nav.forward(&Tensor::from_vec(nref.input, (1, 768), &dev)?)?;
    if nav_trig {
        bail!("PdEvalNavHead watchdog_triggered unexpectedly");
    }
    let cos_nav = cosine(&nav_out, &nref.output);
    let err_nav = max_abs(&nav_out, &nref.output);
    if cos_nav < 0.999999 || err_nav > 1e-5 {
        bail!("PdEvalNavHead parity failed: cos_nav={cos_nav}, err_nav={err_nav}");
    }

    // 3. Verify ReflexGmoHead + KPM2
    let gmo_path = dir.join("reflex_gmo_head.safetensors");
    let kpm_path = dir.join("koopman_dyn.kpm2");
    let gmo_ref_path = dir.join("reflex_ref.json");
    let gmo = ReflexGmoHead::from_safetensors(&gmo_path, ReflexGmoHeadConfig::default(), &dev)?;
    let kpm = read_kpm2(&kpm_path)?;
    let rref: ReflexRef = serde_json::from_str(&std::fs::read_to_string(&gmo_ref_path)?)?;
    let (zt, zn, gmo_trig) = gmo.forward_step(&rref.stem, &rref.u_t, &kpm, &rref.scope_id, &dev)?;
    if gmo_trig {
        bail!("ReflexGmoHead + KPM2 watchdog_triggered unexpectedly");
    }
    let cos_zt = cosine(&zt, &rref.z_t);
    let err_zt = max_abs(&zt, &rref.z_t);
    let cos_zn = cosine(&zn, &rref.z_next);
    let err_zn = max_abs(&zn, &rref.z_next);
    if cos_zt < 0.999999 || err_zt > 1e-5 || cos_zn < 0.999999 || err_zn > 1e-5 {
        bail!("ReflexGmoHead+KPM2 parity failed: cos_zt={cos_zt}, err_zt={err_zt}, cos_zn={cos_zn}, err_zn={err_zn}");
    }

    println!(
        "[VERIFY_HEADS] PASS: dense(cos_pool={cos_pool:.7}, err_pool={err_pool:.2e}, cos_patch={cos_patches:.7}, err_patch={err_patches:.2e}) nav(cos={cos_nav:.7}, err={err_nav:.2e}) reflex_kpm2(cos_z={cos_zt:.7}, cos_zn={cos_zn:.7}, err_zn={err_zn:.2e})"
    );
    Ok(())
}
