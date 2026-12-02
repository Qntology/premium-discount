//! Offline `gemma2_dump` CLI extracting `GDG2` (unit-RMS Q8_0 hidden tap shards),
//! `GDR1` (region counterfactual targets), and `GDT1` (canonical role-isolated phrase bank).
//!
//! Includes `--deterministic-smoke <out-dir>` for end-to-end Rust -> Python (`tools/distill/shard_io.py`)
//! binary parity verification without a local checkpoint.

use std::path::PathBuf;

use anyhow::{bail, Result};
use half::bf16;
use lv_core::gemma_embed::{GemmaEmbedder, GemmaPart, Role};
use lv_core::gemma_vision::{preprocess_dense, RgbImage};
use premium_discount_distill::mrl::unit_64;
use premium_discount_distill::role::{format_query, gm2p_cache_key_u64, EmbedRoleId};
use premium_discount_distill::shards::{
    encode_unit_rms_q8_0, write_gdg2, write_gdr1, write_gdt1, Gdg2Record, Gdr1Crop, Gdr1Record,
    Gdt1Bank, Gdt1Entry, LegibilityVerdict, NegKind, TAP_Q8_BYTES,
};

const DEFAULT_DIAG_SEED: u64 = 20260501;

fn run_deterministic_smoke(out_dir: &PathBuf) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let det = GemmaEmbedder::deterministic_for_tests(DEFAULT_DIAG_SEED);
    let img = RgbImage::new(64, 48, vec![64u8; 64 * 48 * 3])?;
    let prep = preprocess_dense(&img, 12)?;
    let (ph, pw) = prep.grid;
    let n = ph * pw;

    let mut raw_rms_f32 = Vec::with_capacity(n);
    let mut u_tap_q8_0 = Vec::with_capacity(n * TAP_Q8_BYTES);
    let mut legibility_verdict = Vec::with_capacity(n);
    for i in 0..n {
        let h_tap: Vec<f32> = (0..768)
            .map(|j| (((i * 31 + j) as f32) * 0.05).sin() * 20.0)
            .collect();
        let (rms, q8) = encode_unit_rms_q8_0(&h_tap)?;
        raw_rms_f32.push(rms);
        u_tap_q8_0.extend_from_slice(&q8);
        legibility_verdict.push(LegibilityVerdict::Legible as u8);
    }

    let y_global = det.embed_parts(&[GemmaPart::Image(&img)])?;
    let gdg2 = Gdg2Record::from_f32_target(
        0xDEAD_BEEF_0000_0001,
        0xCAFE_BABE_0000_0002,
        0,
        img.width as u32,
        img.height as u32,
        ph as u16,
        pw as u16,
        raw_rms_f32,
        u_tap_q8_0,
        legibility_verdict,
        &y_global,
    )?;
    write_gdg2(&out_dir.join("grid_shard_0000.gdg2"), &gdg2)?;

    let y_crop_bf16: Vec<u16> = unit_64(&y_global)
        .into_iter()
        .map(|v| bf16::from_f32(v).to_bits())
        .collect();
    let gdr1 = Gdr1Record {
        doc_id_hash: 0xDEAD_BEEF_0000_0001,
        crops: vec![Gdr1Crop {
            bbox_px: [0, 0, 32, 32],
            role_kind: 1,
            y_crop_768_bf16: y_crop_bf16,
            pos_phrase_id: 0,
            hard_neg_phrase_ids: [1, 2, 3, 4],
            neg_kinds: [
                NegKind::LabelEcho as u8,
                NegKind::ValueCF as u8,
                NegKind::SiblingField as u8,
                NegKind::Chrome as u8,
            ],
        }],
    };
    write_gdr1(&out_dir.join("region_crops_0000.gdr1"), &gdr1)?;

    let q_text = format_query("smoke anchor");
    let vec_q = det.embed_text(&q_text)?;
    let gdt1 = Gdt1Bank {
        dim: 768,
        entries: vec![Gdt1Entry {
            role_id: Role::Query.embed_role_id() as u8,
            mode_group: 2,
            bank_cohesion_f32: 0.85,
            key_hash: gm2p_cache_key_u64("gemma2-distill-768-v1", "det", EmbedRoleId::Query, "smoke anchor"),
            vec_f32: vec_q,
        }],
    };
    write_gdt1(&out_dir.join("phrase_bank.gdt1"), &gdt1)?;
    println!("gemma2_dump deterministic smoke wrote GDG2/GDR1/GDT1 to {}", out_dir.display());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 3 && args[1] == "--deterministic-smoke" {
        return run_deterministic_smoke(&PathBuf::from(&args[2]));
    }
    if args.len() == 2 && (args[1] == "--help" || args[1] == "-h") {
        println!("Usage: gemma2_dump --deterministic-smoke <out-dir>");
        return Ok(());
    }
    bail!("Usage: gemma2_dump --deterministic-smoke <out-dir>");
}
