//! Binary shard codecs (Little-Endian, 32-byte section aligned) shared bit-identically with
//! offline Python distillation trainers (`tools/distill/shard_io.py`):
//! - `GDG2`: Unit-RMS Q8_0 hidden tap shards (`raw_rms_f32` + 24xQ8_0 = 820 B/patch, zero f16 overflow).
//! - `GDR1`: Region crop counterfactual targets (`neg_kinds` 4-byte discriminant).
//! - `GDT1`: Phrase bank (`role_id`, `mode_group`, `bank_cohesion_f32`, `key_hash`, `unit_64` vec).
//! - `KPM2`: Koopman bilinear state transition operator (`z_{t+1} = A z_t + B u_t + sum_m u_{t,m} G^{(m)} z_t`).

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::{bf16, f16};

use crate::mrl::{unit_64, FULL_DIM};

pub const SHARD_VERSION: u32 = 2;
pub const SECTION_ALIGN: usize = 32;
pub const TAP_DIM: usize = 768;
pub const TAP_Q8_BLOCKS: usize = 24; // 768 / 32
pub const TAP_Q8_BYTES: usize = 816; // 24 * 34
pub const TAP_PATCH_BYTES: usize = 820; // 4 (f32) + 816 (Q8_0)

#[inline]
fn pad32(n: usize) -> usize {
    (SECTION_ALIGN - (n % SECTION_ALIGN)) % SECTION_ALIGN
}

fn write_aligned(w: &mut impl Write, data: &[u8]) -> Result<()> {
    w.write_all(data)?;
    let p = pad32(data.len());
    if p > 0 {
        w.write_all(&vec![0u8; p])?;
    }
    Ok(())
}

fn read_aligned(r: &mut impl Read, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    let p = pad32(len);
    if p > 0 {
        let mut skip = [0u8; SECTION_ALIGN];
        r.read_exact(&mut skip[..p])?;
    }
    Ok(buf)
}

fn atomic_write_file(path: &Path, write_fn: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("shard.tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp)?);
        write_fn(&mut w)?;
        w.flush()?;
    }
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Encodes one `h_tap [768]` vector into unit-RMS `Q8_0`:
/// `r = sqrt(mean(h^2) + 1e-12)` in F64, `u = h / r` (`|u_d| <= sqrt(768)`), 24x34-byte Q8_0 blocks.
pub fn encode_unit_rms_q8_0(h_tap: &[f32]) -> Result<(f32, [u8; TAP_Q8_BYTES])> {
    if h_tap.len() != TAP_DIM {
        bail!("encode_unit_rms_q8_0 requires {TAP_DIM} floats, got {}", h_tap.len());
    }
    let sum_sq: f64 = h_tap.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let r = ((sum_sq / (TAP_DIM as f64)) + 1e-12).sqrt();
    let raw_rms = r as f32;
    let inv_r = 1.0 / (raw_rms as f64).max(1e-12);

    let mut q8 = [0u8; TAP_Q8_BYTES];
    for b in 0..TAP_Q8_BLOCKS {
        let mut u_blk = [0.0f32; 32];
        let mut amax = 0.0f32;
        for j in 0..32 {
            let u = ((h_tap[b * 32 + j] as f64) * inv_r) as f32;
            u_blk[j] = u;
            amax = amax.max(u.abs());
        }
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let d_f16 = f16::from_f32(d);
        let d_eff = d_f16.to_f32();
        let blk_out = &mut q8[b * 34..(b + 1) * 34];
        blk_out[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        for j in 0..32 {
            let q = (u_blk[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
            blk_out[2 + j] = q as u8;
        }
    }
    Ok((raw_rms, q8))
}

/// Decodes `(raw_rms_f32, u_tap_q8_0)` back into `[768]` F32 hidden tap features.
pub fn decode_unit_rms_q8_0(raw_rms: f32, u_q8: &[u8; TAP_Q8_BYTES]) -> [f32; TAP_DIM] {
    let mut out = [0.0f32; TAP_DIM];
    for b in 0..TAP_Q8_BLOCKS {
        let blk = &u_q8[b * 34..(b + 1) * 34];
        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let scale = raw_rms * d;
        for j in 0..32 {
            out[b * 32 + j] = (blk[2 + j] as i8 as f32) * scale;
        }
    }
    out
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegibilityVerdict {
    Legible = 0,
    Illegible = 1,
    Blank = 2,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gdg2Record {
    pub doc_id_hash: u64,
    pub vision_plan_hash: u64,
    pub domain_tag: u8,
    pub tap_dtype: u8,
    pub orig_w: u32,
    pub orig_h: u32,
    pub grid_h: u16,
    pub grid_w: u16,
    pub raw_rms_f32: Vec<f32>,
    pub u_tap_q8_0: Vec<u8>,
    pub legibility_verdict: Vec<u8>,
    pub y_global_768_bf16: Vec<u16>,
}

impl Gdg2Record {
    pub fn validate(&self) -> Result<usize> {
        let n = (self.grid_h as usize) * (self.grid_w as usize);
        if self.raw_rms_f32.len() != n {
            bail!("raw_rms_f32 len {} != {n}", self.raw_rms_f32.len());
        }
        if self.u_tap_q8_0.len() != n * TAP_Q8_BYTES {
            bail!("u_tap_q8_0 len {} != {}", self.u_tap_q8_0.len(), n * TAP_Q8_BYTES);
        }
        if self.legibility_verdict.len() != n {
            bail!("legibility_verdict len {} != {n}", self.legibility_verdict.len());
        }
        if self.y_global_768_bf16.len() != FULL_DIM {
            bail!("y_global_768_bf16 len {} != {FULL_DIM}", self.y_global_768_bf16.len());
        }
        Ok(n)
    }

    pub fn from_f32_target(
        doc_id_hash: u64,
        vision_plan_hash: u64,
        domain_tag: u8,
        orig_w: u32,
        orig_h: u32,
        grid_h: u16,
        grid_w: u16,
        raw_rms_f32: Vec<f32>,
        u_tap_q8_0: Vec<u8>,
        legibility_verdict: Vec<u8>,
        y_global_768: &[f32],
    ) -> Result<Self> {
        if y_global_768.len() != FULL_DIM {
            bail!("y_global_768 len {} != {FULL_DIM}", y_global_768.len());
        }
        let unit = unit_64(y_global_768);
        let y_global_768_bf16 = unit.into_iter().map(|v| bf16::from_f32(v).to_bits()).collect();
        let rec = Self {
            doc_id_hash,
            vision_plan_hash,
            domain_tag,
            tap_dtype: 0,
            orig_w,
            orig_h,
            grid_h,
            grid_w,
            raw_rms_f32,
            u_tap_q8_0,
            legibility_verdict,
            y_global_768_bf16,
        };
        rec.validate()?;
        Ok(rec)
    }
}

pub fn write_gdg2(path: &Path, rec: &Gdg2Record) -> Result<()> {
    let n = rec.validate()?;
    atomic_write_file(path, |w| {
        let mut hdr = Vec::with_capacity(48);
        hdr.extend_from_slice(b"GDG2");
        hdr.extend_from_slice(&SHARD_VERSION.to_le_bytes());
        hdr.extend_from_slice(&rec.doc_id_hash.to_le_bytes());
        hdr.extend_from_slice(&rec.vision_plan_hash.to_le_bytes());
        hdr.push(rec.domain_tag);
        hdr.push(rec.tap_dtype);
        hdr.extend_from_slice(&rec.grid_h.to_le_bytes());
        hdr.extend_from_slice(&rec.grid_w.to_le_bytes());
        hdr.extend_from_slice(&rec.orig_w.to_le_bytes());
        hdr.extend_from_slice(&rec.orig_h.to_le_bytes());
        hdr.extend_from_slice(&(n as u32).to_le_bytes());
        // Pad header to 64 bytes (2x 32B alignment)
        hdr.resize(64, 0);
        w.write_all(&hdr)?;

        let mut rms_bytes = Vec::with_capacity(n * 4);
        for &v in &rec.raw_rms_f32 {
            rms_bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_aligned(w, &rms_bytes)?;
        write_aligned(w, &rec.u_tap_q8_0)?;
        write_aligned(w, &rec.legibility_verdict)?;

        let mut y_bytes = Vec::with_capacity(FULL_DIM * 2);
        for &bits in &rec.y_global_768_bf16 {
            y_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        write_aligned(w, &y_bytes)?;
        Ok(())
    })
}

pub fn read_gdg2(path: &Path) -> Result<Gdg2Record> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hdr = [0u8; 64];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"GDG2" {
        bail!("invalid GDG2 magic");
    }
    let ver = u32::from_le_bytes(hdr[4..8].try_into()?);
    if ver != SHARD_VERSION {
        bail!("unsupported GDG2 version {ver}");
    }
    let doc_id_hash = u64::from_le_bytes(hdr[8..16].try_into()?);
    let vision_plan_hash = u64::from_le_bytes(hdr[16..24].try_into()?);
    let domain_tag = hdr[24];
    let tap_dtype = hdr[25];
    let grid_h = u16::from_le_bytes(hdr[26..28].try_into()?);
    let grid_w = u16::from_le_bytes(hdr[28..30].try_into()?);
    let orig_w = u32::from_le_bytes(hdr[30..34].try_into()?);
    let orig_h = u32::from_le_bytes(hdr[34..38].try_into()?);
    let n = u32::from_le_bytes(hdr[38..42].try_into()?) as usize;

    let rms_bytes = read_aligned(&mut f, n * 4)?;
    let raw_rms_f32 = rms_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let u_tap_q8_0 = read_aligned(&mut f, n * TAP_Q8_BYTES)?;
    let legibility_verdict = read_aligned(&mut f, n)?;
    let y_bytes = read_aligned(&mut f, FULL_DIM * 2)?;
    let y_global_768_bf16 = y_bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();

    let rec = Gdg2Record {
        doc_id_hash,
        vision_plan_hash,
        domain_tag,
        tap_dtype,
        orig_w,
        orig_h,
        grid_h,
        grid_w,
        raw_rms_f32,
        u_tap_q8_0,
        legibility_verdict,
        y_global_768_bf16,
    };
    rec.validate()?;
    Ok(rec)
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NegKind {
    LabelEcho = 0,
    ValueCF = 1,
    SiblingField = 2,
    Chrome = 3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gdr1Crop {
    pub bbox_px: [u32; 4],
    pub role_kind: u8,
    pub y_crop_768_bf16: Vec<u16>,
    pub pos_phrase_id: u32,
    pub hard_neg_phrase_ids: [u32; 4],
    pub neg_kinds: [u8; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gdr1Record {
    pub doc_id_hash: u64,
    pub crops: Vec<Gdr1Crop>,
}

pub fn write_gdr1(path: &Path, rec: &Gdr1Record) -> Result<()> {
    for c in &rec.crops {
        if c.y_crop_768_bf16.len() != FULL_DIM {
            bail!("GDR1 crop embedding len {} != {FULL_DIM}", c.y_crop_768_bf16.len());
        }
    }
    atomic_write_file(path, |w| {
        let mut hdr = [0u8; 32];
        hdr[0..4].copy_from_slice(b"GDR1");
        hdr[4..8].copy_from_slice(&SHARD_VERSION.to_le_bytes());
        hdr[8..16].copy_from_slice(&rec.doc_id_hash.to_le_bytes());
        hdr[16..18].copy_from_slice(&(rec.crops.len() as u16).to_le_bytes());
        w.write_all(&hdr)?;

        let crop_bytes_len = 16 + 1 + 3 + FULL_DIM * 2 + 4 + 16 + 4; // 1580 B
        let mut body = Vec::with_capacity(rec.crops.len() * crop_bytes_len);
        for c in &rec.crops {
            for &b in &c.bbox_px {
                body.extend_from_slice(&b.to_le_bytes());
            }
            body.push(c.role_kind);
            body.extend_from_slice(&[0u8; 3]); // align
            for &bits in &c.y_crop_768_bf16 {
                body.extend_from_slice(&bits.to_le_bytes());
            }
            body.extend_from_slice(&c.pos_phrase_id.to_le_bytes());
            for &nid in &c.hard_neg_phrase_ids {
                body.extend_from_slice(&nid.to_le_bytes());
            }
            body.extend_from_slice(&c.neg_kinds);
        }
        write_aligned(w, &body)?;
        Ok(())
    })
}

pub fn read_gdr1(path: &Path) -> Result<Gdr1Record> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"GDR1" {
        bail!("invalid GDR1 magic");
    }
    let ver = u32::from_le_bytes(hdr[4..8].try_into()?);
    if ver != SHARD_VERSION {
        bail!("unsupported GDR1 version {ver}");
    }
    let doc_id_hash = u64::from_le_bytes(hdr[8..16].try_into()?);
    let count = u16::from_le_bytes(hdr[16..18].try_into()?) as usize;
    let per_crop = 16 + 1 + 3 + FULL_DIM * 2 + 4 + 16 + 4;
    let body = read_aligned(&mut f, count * per_crop)?;
    let mut crops = Vec::with_capacity(count);
    for chunk in body.chunks_exact(per_crop) {
        let mut off = 0;
        let bbox_px = [
            u32::from_le_bytes(chunk[off..off + 4].try_into()?),
            u32::from_le_bytes(chunk[off + 4..off + 8].try_into()?),
            u32::from_le_bytes(chunk[off + 8..off + 12].try_into()?),
            u32::from_le_bytes(chunk[off + 12..off + 16].try_into()?),
        ];
        off += 16;
        let role_kind = chunk[off];
        off += 4;
        let mut y_crop_768_bf16 = Vec::with_capacity(FULL_DIM);
        for b in chunk[off..off + FULL_DIM * 2].chunks_exact(2) {
            y_crop_768_bf16.push(u16::from_le_bytes([b[0], b[1]]));
        }
        off += FULL_DIM * 2;
        let pos_phrase_id = u32::from_le_bytes(chunk[off..off + 4].try_into()?);
        off += 4;
        let hard_neg_phrase_ids = [
            u32::from_le_bytes(chunk[off..off + 4].try_into()?),
            u32::from_le_bytes(chunk[off + 4..off + 8].try_into()?),
            u32::from_le_bytes(chunk[off + 8..off + 12].try_into()?),
            u32::from_le_bytes(chunk[off + 12..off + 16].try_into()?),
        ];
        off += 16;
        let neg_kinds = [chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]];
        crops.push(Gdr1Crop {
            bbox_px,
            role_kind,
            y_crop_768_bf16,
            pos_phrase_id,
            hard_neg_phrase_ids,
            neg_kinds,
        });
    }
    Ok(Gdr1Record { doc_id_hash, crops })
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gdt1Entry {
    pub role_id: u8,
    pub mode_group: u8,
    pub bank_cohesion_f32: f32,
    pub key_hash: u64,
    pub vec_f32: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gdt1Bank {
    pub dim: u16,
    pub entries: Vec<Gdt1Entry>,
}

pub fn write_gdt1(path: &Path, bank: &Gdt1Bank) -> Result<()> {
    let dim = bank.dim as usize;
    for e in &bank.entries {
        if e.vec_f32.len() != dim {
            bail!("GDT1 entry vec len {} != dim {dim}", e.vec_f32.len());
        }
    }
    atomic_write_file(path, |w| {
        let mut hdr = [0u8; 32];
        hdr[0..4].copy_from_slice(b"GDT1");
        hdr[4..8].copy_from_slice(&SHARD_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&(bank.entries.len() as u32).to_le_bytes());
        hdr[12..14].copy_from_slice(&bank.dim.to_le_bytes());
        w.write_all(&hdr)?;

        let per_entry = 1 + 1 + 2 + 4 + 8 + dim * 4;
        let mut body = Vec::with_capacity(bank.entries.len() * per_entry);
        for e in &bank.entries {
            body.push(e.role_id);
            body.push(e.mode_group);
            body.extend_from_slice(&[0u8; 2]);
            body.extend_from_slice(&e.bank_cohesion_f32.to_le_bytes());
            body.extend_from_slice(&e.key_hash.to_le_bytes());
            let norm_v = unit_64(&e.vec_f32);
            for v in norm_v {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        write_aligned(w, &body)?;
        Ok(())
    })
}

pub fn read_gdt1(path: &Path) -> Result<Gdt1Bank> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"GDT1" {
        bail!("invalid GDT1 magic");
    }
    let ver = u32::from_le_bytes(hdr[4..8].try_into()?);
    if ver != SHARD_VERSION {
        bail!("unsupported GDT1 version {ver}");
    }
    let count = u32::from_le_bytes(hdr[8..12].try_into()?) as usize;
    let dim = u16::from_le_bytes(hdr[12..14].try_into()?);
    let per_entry = 16 + (dim as usize) * 4;
    let body = read_aligned(&mut f, count * per_entry)?;
    let mut entries = Vec::with_capacity(count);
    for chunk in body.chunks_exact(per_entry) {
        let role_id = chunk[0];
        let mode_group = chunk[1];
        let bank_cohesion_f32 = f32::from_le_bytes(chunk[4..8].try_into()?);
        let key_hash = u64::from_le_bytes(chunk[8..16].try_into()?);
        let vec_f32 = chunk[16..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        entries.push(Gdt1Entry {
            role_id,
            mode_group,
            bank_cohesion_f32,
            key_hash,
            vec_f32,
        });
    }
    Ok(Gdt1Bank { dim, entries })
}

/// Bilinear Koopman dynamics operator (`KPM2`):
/// `z_{t+1} = A z_t + B u_t + sum_{m=1..d_u} u_{t,m} G^{(m)} z_t`.
/// Strict scope isolation via `scope_id` (`check_scope`) enforces `no_cross_recipe_or_mode_mix`.
#[derive(Debug, Clone, PartialEq)]
pub struct KoopmanDynamics {
    pub scope_id: String,
    pub state_dim: usize,
    pub control_dim: usize,
    /// `0` => full `[d_u, d_z, d_z]` bilinear `g_full`; `> 0` => factored `U_m [d_z, rank]` & `V_m [d_z, rank]`.
    pub rank: usize,
    /// `[state_dim, state_dim]` row-major `A`.
    pub a: Vec<f32>,
    /// `[state_dim, control_dim]` row-major `B`.
    pub b: Vec<f32>,
    /// Full bilinear `[control_dim * state_dim * state_dim]` (empty if `rank > 0`).
    pub g_full: Vec<f32>,
    /// Low-rank `[control_dim * 2 * state_dim * rank]` (`U_m`, `V_m` pairs; empty if `rank == 0`).
    pub g_lowrank: Vec<f32>,
}

impl KoopmanDynamics {
    pub fn validate(&self) -> Result<()> {
        if self.scope_id.is_empty() {
            bail!("KPM2 scope_id must not be empty");
        }
        if self.a.len() != self.state_dim * self.state_dim {
            bail!("KPM2 A matrix size mismatch");
        }
        if self.b.len() != self.state_dim * self.control_dim {
            bail!("KPM2 B matrix size mismatch");
        }
        if self.rank == 0 {
            if self.g_full.len() != self.control_dim * self.state_dim * self.state_dim {
                bail!("KPM2 g_full size mismatch");
            }
        } else {
            let need = self.control_dim * 2 * self.state_dim * self.rank;
            if self.g_lowrank.len() != need {
                bail!("KPM2 g_lowrank size mismatch");
            }
        }
        Ok(())
    }

    pub fn check_scope(&self, expected_scope: &str) -> Result<()> {
        if self.scope_id != expected_scope {
            bail!(
                "no_cross_recipe_or_mode_mix violation: operator scope '{}' != expected '{}'",
                self.scope_id,
                expected_scope
            );
        }
        Ok(())
    }

    /// Computes one bilinear transition step `z_{t+1}` after checking `expected_scope`.
    pub fn step(&self, expected_scope: &str, z_t: &[f32], u_t: &[f32]) -> Result<Vec<f32>> {
        self.check_scope(expected_scope)?;
        let dz = self.state_dim;
        let du = self.control_dim;
        if z_t.len() != dz || u_t.len() != du {
            bail!("KPM2 step dims z={} (want {dz}), u={} (want {du})", z_t.len(), u_t.len());
        }
        let mut next = vec![0.0f32; dz];
        for i in 0..dz {
            let mut acc = 0.0f32;
            let a_row = &self.a[i * dz..(i + 1) * dz];
            for j in 0..dz {
                acc = a_row[j].mul_add(z_t[j], acc);
            }
            let b_row = &self.b[i * du..(i + 1) * du];
            for m in 0..du {
                acc = b_row[m].mul_add(u_t[m], acc);
            }
            next[i] = acc;
        }
        if self.rank == 0 {
            let mat_elems = dz * dz;
            for (m, &um) in u_t.iter().enumerate() {
                if um == 0.0 {
                    continue;
                }
                let gm = &self.g_full[m * mat_elems..(m + 1) * mat_elems];
                for i in 0..dz {
                    let row = &gm[i * dz..(i + 1) * dz];
                    let mut dot = 0.0f32;
                    for j in 0..dz {
                        dot = row[j].mul_add(z_t[j], dot);
                    }
                    next[i] = um.mul_add(dot, next[i]);
                }
            }
        } else {
            let r = self.rank;
            let pair_elems = 2 * dz * r;
            let mut tmp = vec![0.0f32; r];
            for (m, &um) in u_t.iter().enumerate() {
                if um == 0.0 {
                    continue;
                }
                let base = m * pair_elems;
                let u_mat = &self.g_lowrank[base..base + dz * r];
                let v_mat = &self.g_lowrank[base + dz * r..base + pair_elems];
                // tmp = V_m^T z_t ([r])
                tmp.fill(0.0);
                for j in 0..dz {
                    let zj = z_t[j];
                    for ri in 0..r {
                        tmp[ri] = v_mat[j * r + ri].mul_add(zj, tmp[ri]);
                    }
                }
                // next += u_t[m] * (U_m * tmp)
                for i in 0..dz {
                    let mut dot = 0.0f32;
                    for ri in 0..r {
                        dot = u_mat[i * r + ri].mul_add(tmp[ri], dot);
                    }
                    next[i] = um.mul_add(dot, next[i]);
                }
            }
        }
        Ok(next)
    }
}

pub fn write_kpm2(path: &Path, op: &KoopmanDynamics) -> Result<()> {
    op.validate()?;
    atomic_write_file(path, |w| {
        let mut hdr = [0u8; 32];
        hdr[0..4].copy_from_slice(b"KPM2");
        hdr[4..8].copy_from_slice(&SHARD_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&(op.state_dim as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(op.control_dim as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(op.rank as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(op.scope_id.len() as u32).to_le_bytes());
        w.write_all(&hdr)?;

        write_aligned(w, op.scope_id.as_bytes())?;
        let write_floats = |w: &mut BufWriter<File>, vals: &[f32]| -> Result<()> {
            let mut buf = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            write_aligned(w, &buf)
        };
        write_floats(w, &op.a)?;
        write_floats(w, &op.b)?;
        if op.rank == 0 {
            write_floats(w, &op.g_full)?;
        } else {
            write_floats(w, &op.g_lowrank)?;
        }
        Ok(())
    })
}

pub fn read_kpm2(path: &Path) -> Result<KoopmanDynamics> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hdr = [0u8; 32];
    f.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"KPM2" {
        bail!("invalid KPM2 magic");
    }
    let ver = u32::from_le_bytes(hdr[4..8].try_into()?);
    if ver != SHARD_VERSION {
        bail!("unsupported KPM2 version {ver}");
    }
    let state_dim = u32::from_le_bytes(hdr[8..12].try_into()?) as usize;
    let control_dim = u32::from_le_bytes(hdr[12..16].try_into()?) as usize;
    let rank = u32::from_le_bytes(hdr[16..20].try_into()?) as usize;
    let scope_len = u32::from_le_bytes(hdr[20..24].try_into()?) as usize;

    let scope_bytes = read_aligned(&mut f, scope_len)?;
    let scope_id = String::from_utf8(scope_bytes).context("invalid UTF-8 scope_id in KPM2")?;
    let read_floats = |f: &mut File, count: usize| -> Result<Vec<f32>> {
        let bytes = read_aligned(f, count * 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    };
    let a = read_floats(&mut f, state_dim * state_dim)?;
    let b = read_floats(&mut f, state_dim * control_dim)?;
    let (g_full, g_lowrank) = if rank == 0 {
        (read_floats(&mut f, control_dim * state_dim * state_dim)?, Vec::new())
    } else {
        (Vec::new(), read_floats(&mut f, control_dim * 2 * state_dim * rank)?)
    };
    let op = KoopmanDynamics {
        scope_id,
        state_dim,
        control_dim,
        rank,
        a,
        b,
        g_full,
        g_lowrank,
    };
    op.validate()?;
    Ok(op)
}
