//! Offline `gemma2_dump` CLI extracting `GDG2` (unit-RMS Q8_0 hidden tap shards),
//! `GDR1` (region counterfactual targets), and `GDT1` (canonical role-isolated phrase bank).
//!
//! Modes:
//! - `--deterministic-smoke <out-dir>`: end-to-end zero-checkpoint Rust -> Python binary parity fixture.
//! - `--model-dir <dir> --manifest <docs.jsonl> --out-dir <dir> [--phrases <phrases.jsonl>]`:
//!   VRAM-safe two-phase real-model extraction:
//!   - Phase A loads student QAD `VisionTower` (`vision_tiered` / `q8` / `off`), taps pre-pool `h_tap [N, 768]`,
//!     drops the student tower and purges GPU pool (`PurgeScope::Phase`).
//!   - Phase B loads teacher `GemmaEmbedder` (`StrictThreeWay`, `Kernel::for_device`), extracts global & crop
//!     768d unit targets + batched canonical role-isolated `GDT1` phrase bank, then yields via `release_all_slots_for_hold_gate`.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use half::bf16;
use lv_core::device::{device_from_env_or_cpu, trim_gpu_pool_scoped, PurgeScope};
use lv_core::gemma_embed::{
    weights_file, with_prompt_titled, EmbedMode, GemmaEmbedder, GemmaLoadOptions, GemmaPart, Role,
    SwitchingPolicy,
};
use lv_core::gemma_vision::{preprocess_dense, RgbImage, VisionTower, PATCH_SIZE};
use lv_core::quant::{Kernel, QuantRecipe, QuantSetting, TowerQuant, TowerQuantPlan};
use premium_discount_distill::mrl::unit_64;
use premium_discount_distill::role::{format_query, gm2p_cache_key_u64, EmbedRoleId};
use premium_discount_distill::shards::{
    encode_unit_rms_q8_0, write_gdg2, write_gdr1, write_gdt1, Gdg2Record, Gdr1Crop, Gdr1Record,
    Gdt1Bank, Gdt1Entry, LegibilityVerdict, NegKind, TAP_DIM, TAP_Q8_BYTES,
};
use serde::Deserialize;

const PATCH_DIM: usize = PATCH_SIZE * PATCH_SIZE * 3;
const DEFAULT_DIAG_SEED: u64 = 20260501;
const HOLDOUT_SEED: u64 = 20261126;
const BLANK_PATCH_VAR_THRESHOLD: f32 = 1e-4;

#[derive(Debug, Clone, Deserialize)]
struct ManifestCrop {
    bbox_px: [u32; 4],
    role_kind: u8,
    pos_phrase_id: u32,
    hard_neg_phrase_ids: [u32; 4],
    neg_kinds: [u8; 4],
}

#[derive(Debug, Clone, Deserialize)]
struct ManifestDoc {
    doc_id: String,
    image_path: String,
    #[serde(default)]
    domain_tag: u8,
    #[serde(default)]
    crops: Vec<ManifestCrop>,
}

#[derive(Debug, Clone, Deserialize)]
struct ManifestPhrase {
    role: String,
    #[serde(default)]
    title: Option<String>,
    text: String,
    #[serde(default)]
    mode_group: u8,
    #[serde(default = "default_cohesion")]
    bank_cohesion_f32: f32,
}

fn default_cohesion() -> f32 {
    0.85
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExtractCliArgs {
    model_dir: PathBuf,
    manifest: PathBuf,
    out_dir: PathBuf,
    phrases: Option<PathBuf>,
    max_patches: usize,
    student_vision: String,
    teacher_quant: String,
    batch_size: usize,
    seed: u64,
    release_seal: bool,
}

enum CliAction {
    Help,
    Smoke(PathBuf),
    Extract(ExtractCliArgs),
}

struct PhaseATap {
    doc_id_hash: u64,
    domain_tag: u8,
    orig_w: u32,
    orig_h: u32,
    grid: (usize, usize),
    raw_rms_f32: Vec<f32>,
    u_tap_q8_0: Vec<u8>,
    legibility_verdict: Vec<u8>,
    image_abs: PathBuf,
    crops: Vec<ManifestCrop>,
}

fn verify_seed_allowed(seed: u64, release_seal: bool) -> Result<()> {
    if seed == HOLDOUT_SEED && !release_seal {
        bail!(
            "Rule 7 guard: seed {HOLDOUT_SEED} is sealed holdout; pass --release-seal only for final one-shot verification"
        );
    }
    Ok(())
}

fn parse_cli(args: &[String]) -> Result<CliAction> {
    if args.len() <= 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        return Ok(CliAction::Help);
    }
    if args.len() >= 3 && args[1] == "--deterministic-smoke" {
        return Ok(CliAction::Smoke(PathBuf::from(&args[2])));
    }

    let mut model_dir: Option<PathBuf> = None;
    let mut manifest: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut phrases: Option<PathBuf> = None;
    let mut max_patches: usize = 1024;
    let mut student_vision = "tiered".to_string();
    let mut teacher_quant = "off".to_string();
    let mut batch_size: usize = 16;
    let mut seed: u64 = DEFAULT_DIAG_SEED;
    let mut release_seal = false;

    let mut i = 1usize;
    while i < args.len() {
        let next_val = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("missing value after {flag}"))
        };
        match args[i].as_str() {
            "--model-dir" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model-dir")?)),
            "--manifest" => manifest = Some(PathBuf::from(next_val(&mut i, "--manifest")?)),
            "--out-dir" => out_dir = Some(PathBuf::from(next_val(&mut i, "--out-dir")?)),
            "--phrases" => phrases = Some(PathBuf::from(next_val(&mut i, "--phrases")?)),
            "--max-patches" => {
                max_patches = next_val(&mut i, "--max-patches")?.parse().context("invalid --max-patches")?;
            }
            "--student-vision" => student_vision = next_val(&mut i, "--student-vision")?,
            "--teacher-quant" => teacher_quant = next_val(&mut i, "--teacher-quant")?,
            "--batch-size" => {
                batch_size = next_val(&mut i, "--batch-size")?.parse().context("invalid --batch-size")?;
            }
            "--seed" => {
                seed = next_val(&mut i, "--seed")?.parse().context("invalid --seed")?;
            }
            "--release-seal" => release_seal = true,
            other => bail!("unknown flag '{other}'"),
        }
        i += 1;
    }

    verify_seed_allowed(seed, release_seal)?;
    Ok(CliAction::Extract(ExtractCliArgs {
        model_dir: model_dir.ok_or_else(|| anyhow::anyhow!("missing --model-dir"))?,
        manifest: manifest.ok_or_else(|| anyhow::anyhow!("missing --manifest"))?,
        out_dir: out_dir.ok_or_else(|| anyhow::anyhow!("missing --out-dir"))?,
        phrases,
        max_patches: max_patches.max(1),
        student_vision,
        teacher_quant,
        batch_size: batch_size.max(1),
        seed,
        release_seal,
    }))
}

fn parse_student_vision_plan(spec: &str) -> Result<TowerQuantPlan> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "tiered" | "pyramid" => Ok(TowerQuantPlan::vision_tiered()),
        "q8" | "q8_0" => Ok(TowerQuantPlan::vision_q8_0()),
        "off" | "f32" | "none" => Ok(TowerQuantPlan::off()),
        other => bail!("unsupported --student-vision '{other}' (expected tiered|q8|off)"),
    }
}

fn parse_teacher_quant_recipe(spec: &str) -> Result<QuantRecipe> {
    let setting = QuantSetting::parse(spec).map_err(anyhow::Error::msg)?;
    Ok(setting.recipe("desktop"))
}

fn read_jsonl<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut rows = Vec::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let item: T = serde_json::from_str(trimmed)
            .with_context(|| format!("parse {} line {}", path.display(), idx + 1))?;
        rows.push(item);
    }
    Ok(rows)
}

fn resolve_image_path(base_dir: &Path, raw: &str) -> PathBuf {
    let p = PathBuf::from(raw);
    if p.is_absolute() {
        p
    } else {
        base_dir.join(p)
    }
}

fn load_rgb_image_and_dyn(path: &Path) -> Result<(RgbImage, image::RgbImage)> {
    let dyn_img = image::open(path).with_context(|| format!("decode image {}", path.display()))?;
    let rgb_buf = dyn_img.to_rgb8();
    let w = rgb_buf.width() as usize;
    let h = rgb_buf.height() as usize;
    let lv_img = RgbImage::new(w, h, rgb_buf.as_raw().clone())?;
    Ok((lv_img, rgb_buf))
}

fn crop_rgb_image(rgb: &image::RgbImage, bbox: [u32; 4]) -> Result<RgbImage> {
    let img_w = rgb.width().max(1);
    let img_h = rgb.height().max(1);
    let x = bbox[0].min(img_w - 1);
    let y = bbox[1].min(img_h - 1);
    let w = bbox[2].max(1).min(img_w - x);
    let h = bbox[3].max(1).min(img_h - y);
    let cropped = image::imageops::crop_imm(rgb, x, y, w, h).to_image();
    RgbImage::new(w as usize, h as usize, cropped.into_raw()).map_err(Into::into)
}

fn patch_legibility_verdict(patch_pixels: &[f32]) -> u8 {
    let n = patch_pixels.len().max(1) as f32;
    let mean = patch_pixels.iter().sum::<f32>() / n;
    let var = patch_pixels.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    if var < BLANK_PATCH_VAR_THRESHOLD {
        LegibilityVerdict::Blank as u8
    } else {
        LegibilityVerdict::Legible as u8
    }
}

fn parse_phrase_role(role: &str) -> Result<Option<Role>> {
    match role.trim().to_ascii_lowercase().as_str() {
        "query" | "1" => Ok(Some(Role::Query)),
        "document" | "doc" | "2" => Ok(Some(Role::Document)),
        "similarity" | "sim" | "3" => Ok(Some(Role::Similarity)),
        "factcheck" | "fact_check" | "fact-check" | "4" => Ok(Some(Role::FactCheck)),
        "media" | "media_unprefixed" | "0" => Ok(None),
        other => bail!("unsupported phrase role '{other}'"),
    }
}

fn extract_phase_a_student(
    docs: &[ManifestDoc],
    base_dir: &Path,
    max_patches: usize,
    student_vision: &VisionTower,
) -> Result<Vec<PhaseATap>> {
    let mut taps = Vec::with_capacity(docs.len());
    for doc in docs {
        let img_abs = resolve_image_path(base_dir, &doc.image_path);
        let (lv_img, _) = load_rgb_image_and_dyn(&img_abs)?;
        let prep = preprocess_dense(&lv_img, max_patches)?;
        let (ph, pw) = prep.grid;
        let n = ph * pw;
        let tap = student_vision.forward_dense_tap(&prep, false, None)?;
        let h_flat = tap
            .h_tap
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut raw_rms_f32 = Vec::with_capacity(n);
        let mut u_tap_q8_0 = Vec::with_capacity(n * TAP_Q8_BYTES);
        let mut legibility_verdict = Vec::with_capacity(n);
        for i in 0..n {
            let patch_feat = &h_flat[i * TAP_DIM..(i + 1) * TAP_DIM];
            let (rms, q8) = encode_unit_rms_q8_0(patch_feat)?;
            raw_rms_f32.push(rms);
            u_tap_q8_0.extend_from_slice(&q8);
            let px = &prep.pixels[i * PATCH_DIM..(i + 1) * PATCH_DIM];
            legibility_verdict.push(patch_legibility_verdict(px));
        }

        taps.push(PhaseATap {
            doc_id_hash: gm2p_cache_key_u64("gdg2-doc", "v2", EmbedRoleId::Document, &doc.doc_id),
            domain_tag: doc.domain_tag,
            orig_w: lv_img.width as u32,
            orig_h: lv_img.height as u32,
            grid: prep.grid,
            raw_rms_f32,
            u_tap_q8_0,
            legibility_verdict,
            image_abs: img_abs,
            crops: doc.crops.clone(),
        });
    }
    Ok(taps)
}

fn extract_phase_b_teacher(
    out_dir: &Path,
    vision_plan_hash: u64,
    batch_size: usize,
    quant_plan_tag: &str,
    phase_a: Vec<PhaseATap>,
    phrases: &[ManifestPhrase],
    teacher: &GemmaEmbedder,
) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;

    for (idx, item) in phase_a.into_iter().enumerate() {
        let (lv_img, dyn_rgb) = load_rgb_image_and_dyn(&item.image_abs)?;
        let y_global = teacher.embed_parts(&[GemmaPart::Image(&lv_img)])?;
        let gdg2 = Gdg2Record::from_f32_target(
            item.doc_id_hash,
            vision_plan_hash,
            item.domain_tag,
            item.orig_w,
            item.orig_h,
            item.grid.0 as u16,
            item.grid.1 as u16,
            item.raw_rms_f32,
            item.u_tap_q8_0,
            item.legibility_verdict,
            &y_global,
        )?;
        write_gdg2(&out_dir.join(format!("grid_shard_{idx:04}.gdg2")), &gdg2)?;

        if !item.crops.is_empty() {
            let mut crop_recs = Vec::with_capacity(item.crops.len());
            for c in &item.crops {
                let crop_img = crop_rgb_image(&dyn_rgb, c.bbox_px)?;
                let y_crop = teacher.embed_parts(&[GemmaPart::Image(&crop_img)])?;
                let y_crop_bf16: Vec<u16> = unit_64(&y_crop)
                    .into_iter()
                    .map(|v| bf16::from_f32(v).to_bits())
                    .collect();
                crop_recs.push(Gdr1Crop {
                    bbox_px: c.bbox_px,
                    role_kind: c.role_kind,
                    y_crop_768_bf16: y_crop_bf16,
                    pos_phrase_id: c.pos_phrase_id,
                    hard_neg_phrase_ids: c.hard_neg_phrase_ids,
                    neg_kinds: c.neg_kinds,
                });
            }
            let gdr1 = Gdr1Record {
                doc_id_hash: item.doc_id_hash,
                crops: crop_recs,
            };
            write_gdr1(&out_dir.join(format!("region_crops_{idx:04}.gdr1")), &gdr1)?;
        }
    }

    if !phrases.is_empty() {
        let mut formatted = Vec::with_capacity(phrases.len());
        let mut role_ids = Vec::with_capacity(phrases.len());
        for p in phrases {
            let role_opt = parse_phrase_role(&p.role)?;
            let (rid, prompt_text) = match role_opt {
                Some(r) => (r.embed_role_id(), with_prompt_titled(r, p.title.as_deref(), &p.text)),
                None => (EmbedRoleId::MediaUnprefixed, p.text.trim().to_string()),
            };
            role_ids.push(rid);
            formatted.push(prompt_text);
        }

        let mut entries = Vec::with_capacity(phrases.len());
        for (chunk_idx, chunk) in phrases.chunks(batch_size).enumerate() {
            let start = chunk_idx * batch_size;
            let batch_parts: Vec<[GemmaPart<'_>; 1]> = (0..chunk.len())
                .map(|j| [GemmaPart::Text(formatted[start + j].as_str())])
                .collect();
            let refs: Vec<&[GemmaPart<'_>]> = batch_parts.iter().map(|a| a.as_slice()).collect();
            let vecs = teacher.embed_batch_parts(&refs, EmbedMode::CanonicalFull, None)?;
            for (j, (phrase, vec_f32)) in chunk.iter().zip(vecs.into_iter()).enumerate() {
                let rid = role_ids[start + j];
                entries.push(Gdt1Entry {
                    role_id: rid as u8,
                    mode_group: phrase.mode_group,
                    bank_cohesion_f32: phrase.bank_cohesion_f32,
                    key_hash: gm2p_cache_key_u64(
                        teacher.space_tag(),
                        quant_plan_tag,
                        rid,
                        &phrase.text,
                    ),
                    vec_f32,
                });
            }
        }

        let bank = Gdt1Bank {
            dim: TAP_DIM as u16,
            entries,
        };
        write_gdt1(&out_dir.join("phrase_bank.gdt1"), &bank)?;
    }

    teacher.release_all_slots_for_hold_gate();
    Ok(())
}

fn run_real_extraction(cfg: &ExtractCliArgs) -> Result<()> {
    verify_seed_allowed(cfg.seed, cfg.release_seal)?;
    let base_dir = cfg.manifest.parent().unwrap_or_else(|| Path::new("."));
    let docs: Vec<ManifestDoc> = read_jsonl(&cfg.manifest)?;
    if docs.is_empty() {
        bail!("manifest {} contains 0 documents", cfg.manifest.display());
    }
    let phrases: Vec<ManifestPhrase> = match &cfg.phrases {
        Some(p) => read_jsonl(p)?,
        None => Vec::new(),
    };

    let device = device_from_env_or_cpu();
    let weights = weights_file(&cfg.model_dir)
        .ok_or_else(|| anyhow::anyhow!("missing embeddinggemma weights in {}", cfg.model_dir.display()))?;
    let student_plan = parse_student_vision_plan(&cfg.student_vision)?;
    let student_plan_key = student_plan
        .recipe_key("vision")
        .unwrap_or_else(|| "vision_f32".to_string());
    let vision_plan_hash = gm2p_cache_key_u64(
        "gdg2-plan",
        &student_plan_key,
        EmbedRoleId::MediaUnprefixed,
        &cfg.model_dir.to_string_lossy(),
    );

    // Phase A: Student QAD VisionTower (drop & purge before loading teacher)
    let phase_a = {
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &device)? };
        let quant = TowerQuant::from_plan(&student_plan, Kernel::Dequant, None);
        let student_vision = VisionTower::load_with(&vb, &device, quant)?;
        let taps = extract_phase_a_student(&docs, base_dir, cfg.max_patches, &student_vision)?;
        drop(student_vision);
        taps
    };
    trim_gpu_pool_scoped(&device, PurgeScope::Phase);

    // Phase B: Teacher GemmaEmbedder (`StrictThreeWay`, F32 vision tower)
    let teacher_recipe = parse_teacher_quant_recipe(&cfg.teacher_quant)?;
    let quant_tag = teacher_recipe
        .key("text")
        .unwrap_or_else(|| "teacher_f32".to_string());
    let opts = GemmaLoadOptions {
        quant: teacher_recipe,
        kernel: Kernel::for_device(&device),
        vision_quant: Some(TowerQuantPlan::off()),
        switching: SwitchingPolicy::StrictThreeWay,
        ..Default::default()
    };
    let teacher = GemmaEmbedder::load_with_on(&cfg.model_dir, opts, device.clone())?;
    extract_phase_b_teacher(
        &cfg.out_dir,
        vision_plan_hash,
        cfg.batch_size,
        &quant_tag,
        phase_a,
        &phrases,
        &teacher,
    )?;
    trim_gpu_pool_scoped(&device, PurgeScope::TaskEnd);
    println!(
        "gemma2_dump extracted {} docs and {} phrases to {}",
        docs.len(),
        phrases.len(),
        cfg.out_dir.display()
    );
    Ok(())
}

fn run_deterministic_smoke(out_dir: &Path) -> Result<()> {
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

fn print_usage() {
    println!(
        "Usage:\n  gemma2_dump --deterministic-smoke <out-dir>\n  gemma2_dump --model-dir <dir> --manifest <docs.jsonl> --out-dir <dir> [--phrases <phrases.jsonl>] [--max-patches 1024] [--student-vision tiered|q8|off] [--teacher-quant off|q8|tiered] [--batch-size 16] [--seed 20260501] [--release-seal]"
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match parse_cli(&args)? {
        CliAction::Help => {
            print_usage();
            Ok(())
        }
        CliAction::Smoke(out_dir) => run_deterministic_smoke(&out_dir),
        CliAction::Extract(cfg) => run_real_extraction(&cfg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_distill::shards::{read_gdg2, read_gdr1, read_gdt1};

    #[test]
    fn rule7_guard_and_cli_parsing_work() {
        assert!(verify_seed_allowed(DEFAULT_DIAG_SEED, false).is_ok());
        assert!(verify_seed_allowed(HOLDOUT_SEED, false).is_err());
        assert!(verify_seed_allowed(HOLDOUT_SEED, true).is_ok());

        let args: Vec<String> = vec![
            "gemma2_dump",
            "--model-dir",
            "/tmp/model",
            "--manifest",
            "/tmp/docs.jsonl",
            "--out-dir",
            "/tmp/out",
            "--phrases",
            "/tmp/phrases.jsonl",
            "--max-patches",
            "576",
            "--student-vision",
            "q8",
            "--teacher-quant",
            "tiered",
            "--batch-size",
            "8",
            "--seed",
            "20260501",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        match parse_cli(&args).unwrap() {
            CliAction::Extract(cfg) => {
                assert_eq!(cfg.max_patches, 576);
                assert_eq!(cfg.student_vision, "q8");
                assert_eq!(cfg.teacher_quant, "tiered");
                assert_eq!(cfg.batch_size, 8);
                assert_eq!(cfg.seed, DEFAULT_DIAG_SEED);
                assert!(!cfg.release_seal);
            }
            _ => panic!("expected Extract"),
        }

        let holdout_args: Vec<String> = vec![
            "gemma2_dump",
            "--model-dir",
            "/tmp/m",
            "--manifest",
            "/tmp/d.jsonl",
            "--out-dir",
            "/tmp/o",
            "--seed",
            "20261126",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(parse_cli(&holdout_args).is_err());
    }

    #[test]
    fn manifest_extraction_roundtrips_real_png_crops_and_phrases() {
        let root = std::env::temp_dir().join(format!("pd-gemma2-dump-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let out_dir = root.join("shards");
        std::fs::create_dir_all(&root).unwrap();

        // Build a synthetic 64x48 PNG: left half flat (blank), right half striped (legible)
        let mut png = image::RgbImage::new(64, 48);
        for y in 0..48 {
            for x in 0..64 {
                let p = if x < 32 {
                    [200u8, 200u8, 200u8]
                } else if (x + y) % 2 == 0 {
                    [20u8, 240u8, 40u8]
                } else {
                    [220u8, 10u8, 200u8]
                };
                png.put_pixel(x, y, image::Rgb(p));
            }
        }
        let img_path = root.join("doc0.png");
        png.save(&img_path).unwrap();

        let manifest_path = root.join("docs.jsonl");
        let manifest_line = serde_json::json!({
            "doc_id": "DOC-001",
            "image_path": "doc0.png",
            "domain_tag": 3,
            "crops": [{
                "bbox_px": [32, 0, 32, 48],
                "role_kind": 1,
                "pos_phrase_id": 0,
                "hard_neg_phrase_ids": [1, 2, 0, 1],
                "neg_kinds": [0, 1, 2, 3]
            }]
        });
        std::fs::write(&manifest_path, format!("{manifest_line}\n")).unwrap();

        let phrases_path = root.join("phrases.jsonl");
        let phrases_lines = [
            serde_json::json!({"role": "query", "text": "HS-8471.30 노트북", "mode_group": 2}),
            serde_json::json!({"role": "document", "title": "송장", "text": "단가 USD 1,200", "mode_group": 1, "bank_cohesion_f32": 0.91}),
            serde_json::json!({"role": "similarity", "text": "laptop unit price", "mode_group": 0}),
        ];
        std::fs::write(
            &phrases_path,
            phrases_lines.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("\n") + "\n",
        )
        .unwrap();

        let docs: Vec<ManifestDoc> = read_jsonl(&manifest_path).unwrap();
        let phrases: Vec<ManifestPhrase> = read_jsonl(&phrases_path).unwrap();
        let student_vision = VisionTower::synthetic_for_tests(1, &Device::Cpu).unwrap();
        let teacher = GemmaEmbedder::deterministic_for_tests(DEFAULT_DIAG_SEED);

        let phase_a = extract_phase_a_student(&docs, &root, 12, &student_vision).unwrap();
        assert_eq!(phase_a.len(), 1);
        assert!(phase_a[0].legibility_verdict.contains(&(LegibilityVerdict::Blank as u8)));
        assert!(phase_a[0].legibility_verdict.contains(&(LegibilityVerdict::Legible as u8)));

        extract_phase_b_teacher(&out_dir, 0xABCD, 2, "det", phase_a, &phrases, &teacher).unwrap();

        let gdg2 = read_gdg2(&out_dir.join("grid_shard_0000.gdg2")).unwrap();
        assert_eq!(gdg2.domain_tag, 3);
        assert_eq!(gdg2.grid_h * gdg2.grid_w, 12);

        let gdr1 = read_gdr1(&out_dir.join("region_crops_0000.gdr1")).unwrap();
        assert_eq!(gdr1.crops.len(), 1);
        assert_eq!(gdr1.crops[0].bbox_px, [32, 0, 32, 48]);

        let gdt1 = read_gdt1(&out_dir.join("phrase_bank.gdt1")).unwrap();
        assert_eq!(gdt1.dim, 768);
        assert_eq!(gdt1.entries.len(), 3);
        assert_eq!(gdt1.entries[0].role_id, EmbedRoleId::Query as u8);
        assert_eq!(gdt1.entries[1].role_id, EmbedRoleId::Document as u8);
        assert_eq!(gdt1.entries[2].role_id, EmbedRoleId::Similarity as u8);
        assert_ne!(gdt1.entries[0].key_hash, gdt1.entries[2].key_hash);

        let _ = std::fs::remove_dir_all(&root);
    }
}
