//! Ternary Bonsai (`Q2_0_G128` symmetric `{-1, 0, +1}` + lossless `FP16` scale + signed Block-128 Hadamard)
//! and `BF16` Sidecar Restoration (`*-sidecar-bf16.safetensors`).
//!
//! Zero-`candle` formats, mmap parser, Stage-0 encoder, and byte accounting are always available;
//! `#[cfg(feature = "candle")]` adds `BonsaiLinear`, `RescueLinear`, and `HighwayWeight`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use premium_discount_cpu_kernels::bonsai::{
    encode_q2_0_g128_row_exact, fwht_128_signed, BLOCK_BYTES, BLOCK_ELEMS,
};

/// Which residency group owns a tensor name (base tensor or sidecar highway tensor).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SidecarGroup {
    Embedding,
    Blocks { start: u32, end: u32 },
    Output,
    Vision,
    Audio,
    Head,
    Text,
}

impl SidecarGroup {
    pub fn blocks(start: u32, end: u32) -> Self {
        Self::Blocks { start, end }
    }
}

pub fn belongs_to_group(name: &str, group: SidecarGroup) -> bool {
    match group {
        SidecarGroup::Blocks { start, end } => {
            if let Some(rest) = name.strip_prefix("blk.") {
                if let Some((idx_str, _)) = rest.split_once('.') {
                    if let Ok(idx) = idx_str.parse::<u32>() {
                        return (start..end).contains(&idx);
                    }
                }
            }
            false
        }
        SidecarGroup::Vision => name.starts_with("model.visual.") || name.starts_with("vision_model."),
        SidecarGroup::Output => name == "output.weight" || name == "output_norm.weight",
        SidecarGroup::Embedding => name == "token_embd.weight" || name == "language_model.embed_tokens.weight",
        SidecarGroup::Audio => name.starts_with("audio_tower.") || name.starts_with("embed_audio."),
        SidecarGroup::Head => false,
        SidecarGroup::Text => name.starts_with("text_model.") || name.starts_with("language_model."),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarDtype {
    U8,
    BF16,
    F16,
    F32,
}

impl SidecarDtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "U8" => Some(Self::U8),
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    pub fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SidecarEntry {
    pub dtype: SidecarDtype,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

/// Mmap'd `*-sidecar-bf16.safetensors` containing `Q2_0_G128` Bonsai weights + `BF16` rescue & highways.
pub struct BonsaiSidecarFile {
    path: PathBuf,
    map: Mmap,
    header_len: usize,
    entries: HashMap<String, SidecarEntry>,
    bonsai_dims: HashMap<String, [usize; 2]>,
    bonsai_bases: Vec<String>,
    highway_names: Vec<String>,
}

impl std::fmt::Debug for BonsaiSidecarFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BonsaiSidecarFile")
            .field("path", &self.path)
            .field("bonsai_weights", &self.bonsai_bases.len())
            .field("highways", &self.highway_names.len())
            .finish()
    }
}

impl BonsaiSidecarFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open Bonsai sidecar: {}", path.display()))?;
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap Bonsai sidecar: {}", path.display()))?;
        if map.len() < 8 {
            bail!("{}: safetensors file too short", path.display());
        }
        let header_len = u64::from_le_bytes(map[..8].try_into()?) as usize;
        let start = 8usize
            .checked_add(header_len)
            .filter(|&s| s <= map.len())
            .ok_or_else(|| anyhow!("{}: invalid safetensors header length", path.display()))?;
        let head: serde_json::Value = serde_json::from_slice(&map[8..start])?;
        let obj = head
            .as_object()
            .ok_or_else(|| anyhow!("{}: safetensors header is not a JSON object", path.display()))?;

        let mut entries = HashMap::new();
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dt_str = v["dtype"].as_str().unwrap_or("?");
            let dtype = SidecarDtype::parse(dt_str)
                .ok_or_else(|| anyhow!("{}: unsupported sidecar dtype {dt_str} ({name})", path.display()))?;
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| anyhow!("{name}: missing shape"))?
                .iter()
                .map(|d| d.as_u64().map(|x| x as usize))
                .collect::<Option<_>>()
                .ok_or_else(|| anyhow!("{name}: non-integer shape"))?;
            let off = v["data_offsets"]
                .as_array()
                .ok_or_else(|| anyhow!("{name}: missing data_offsets"))?;
            let b = off.first().and_then(|x| x.as_u64()).ok_or_else(|| anyhow!("{name}: missing begin"))? as usize;
            let e = off.get(1).and_then(|x| x.as_u64()).ok_or_else(|| anyhow!("{name}: missing end"))? as usize;
            let elems: usize = shape.iter().product();
            let begin = start + b;
            let end = start + e;
            if b > e || end > map.len() || e - b != elems * dtype.size() {
                bail!("{name}: invalid sidecar data bounds");
            }
            entries.insert(name.clone(), SidecarEntry { dtype, shape, begin, end });
        }

        let mut bonsai_bases = Vec::new();
        let mut bonsai_dims = HashMap::new();
        let mut highway_names = Vec::new();

        for name in entries.keys() {
            if let Some(base) = name.strip_suffix(".bonsai.blocks") {
                let eb = &entries[name];
                if eb.dtype != SidecarDtype::U8 || eb.shape.len() != 2 || !eb.shape[1].is_multiple_of(BLOCK_BYTES) {
                    bail!("{name}: invalid blocks dtype/shape ({:?}, {:?})", eb.dtype, eb.shape);
                }
                let n = eb.shape[0];
                let k = (eb.shape[1] / BLOCK_BYTES) * BLOCK_ELEMS;
                let sign_key = format!("{base}.bonsai.sign");
                let es = entries
                    .get(&sign_key)
                    .ok_or_else(|| anyhow!("missing {sign_key} in sidecar"))?;
                if es.dtype != SidecarDtype::U8 || es.shape != [k / 8] {
                    bail!("{sign_key}: shape {:?} != [{}]", es.shape, k / 8);
                }
                let ra_key = format!("{base}.bonsai.rescue_a");
                let rb_key = format!("{base}.bonsai.rescue_b");
                match (entries.get(&ra_key), entries.get(&rb_key)) {
                    (Some(ra), Some(rb)) => {
                        if ra.shape.len() != 2
                            || rb.shape.len() != 2
                            || ra.shape[0] != rb.shape[1]
                            || ra.shape[1] != k
                            || rb.shape[0] != n
                        {
                            bail!("{base}: rescue shape mismatch A={:?}, B={:?}, [N,K]=[{n},{k}]", ra.shape, rb.shape);
                        }
                    }
                    (None, None) => {}
                    _ => bail!("{base}: rescue_a and rescue_b must be paired"),
                }
                bonsai_bases.push(base.to_string());
                bonsai_dims.insert(base.to_string(), [n, k]);
            } else if name.ends_with(".bonsai_highway.down") || name.ends_with(".bonsai_highway.up") {
                let eh = &entries[name];
                if eh.shape.len() != 2 {
                    bail!("{name}: highway tensor must be 2D ({:?})", eh.shape);
                }
                highway_names.push(name.clone());
            }
        }
        bonsai_bases.sort();
        highway_names.sort();

        Ok(Self {
            path: path.to_path_buf(),
            map,
            header_len,
            entries,
            bonsai_dims,
            bonsai_bases,
            highway_names,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn has_bonsai(&self, name: &str) -> bool {
        self.bonsai_dims.contains_key(name)
    }

    pub fn logical_dims(&self, name: &str) -> Option<[usize; 2]> {
        self.bonsai_dims.get(name).copied()
    }

    pub fn bonsai_bases(&self) -> &[String] {
        &self.bonsai_bases
    }

    pub fn highway_names(&self) -> &[String] {
        &self.highway_names
    }

    pub fn raw_entry(&self, name: &str) -> Option<(&SidecarEntry, &[u8])> {
        self.entries
            .get(name)
            .map(|e| (e, &self.map[e.begin..e.end]))
    }

    pub fn bonsai_bases_in(&self, group: SidecarGroup) -> Vec<String> {
        self.bonsai_bases
            .iter()
            .filter(|n| belongs_to_group(n, group))
            .cloned()
            .collect()
    }

    pub fn highway_names_in(&self, group: SidecarGroup) -> Vec<String> {
        self.highway_names
            .iter()
            .filter(|n| belongs_to_group(n, group))
            .cloned()
            .collect()
    }

    /// SHA-256 fingerprint over file length + safetensors header JSON.
    pub fn fingerprint_sha256(&self) -> String {
        let mut h = Sha256::new();
        h.update((self.map.len() as u64).to_le_bytes());
        h.update(&self.map[..8 + self.header_len]);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Effective GPU-packed bytes (Q2_0_G128 blocks + sign + dense rescue_a/b + dense highways)
    /// when loaded onto device with `dense_elem_bytes` (e.g. 2 for BF16/F16, 4 for F32).
    pub fn estimate_gpu_packed_bytes(&self, dense_elem_bytes: usize) -> u64 {
        let mut total = 0u64;
        for base in &self.bonsai_bases {
            let blk = &self.entries[&format!("{base}.bonsai.blocks")];
            let sgn = &self.entries[&format!("{base}.bonsai.sign")];
            total += (blk.end - blk.begin) as u64 + (sgn.end - sgn.begin) as u64;
            for suffix in ["rescue_a", "rescue_b"] {
                if let Some(e) = self.entries.get(&format!("{base}.bonsai.{suffix}")) {
                    let elems: usize = e.shape.iter().product();
                    total += (elems * dense_elem_bytes) as u64;
                }
            }
        }
        for hname in &self.highway_names {
            let e = &self.entries[hname];
            let elems: usize = e.shape.iter().product();
            total += (elems * dense_elem_bytes) as u64;
        }
        total
    }
}

/// Raw entry for [`write_safetensors_raw`].
pub struct RawStEntry<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

/// Write raw safetensors atomically (supporting `U8`, `BF16`, `F16`, `F32`).
pub fn write_safetensors_raw(path: &Path, entries: &[RawStEntry<'_>]) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut ordered: Vec<&RawStEntry<'_>> = entries.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(b.name));

    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for e in &ordered {
        let next = offset + e.bytes.len();
        header.insert(
            e.name.to_string(),
            serde_json::json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, next],
            }),
        );
        offset = next;
    }
    let hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let pad = (8 - (hbytes.len() % 8)) % 8;

    let tmp = path.with_extension("safetensors.tmp");
    {
        let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp)?);
        w.write_all(&((hbytes.len() + pad) as u64).to_le_bytes())?;
        w.write_all(&hbytes)?;
        if pad > 0 {
            w.write_all(&vec![b' '; pad])?;
        }
        for e in ordered {
            w.write_all(e.bytes)?;
        }
        w.flush()?;
    }
    if path.exists() {
        let bak = path.with_extension("safetensors.bak");
        let _ = fs::remove_file(&bak);
        fs::rename(path, &bak)?;
        if let Err(err) = fs::rename(&tmp, path) {
            let _ = fs::rename(&bak, path);
            return Err(err.into());
        }
        let _ = fs::remove_file(&bak);
    } else {
        fs::rename(&tmp, path)?;
    }
    Ok(fs::metadata(path)?.len())
}

/// Pure-Rust Stage-0 Bonsai encoder output for one matrix `[N, K]`.
pub struct EncodedBonsai {
    pub n: usize,
    pub k: usize,
    pub rank: usize,
    pub blocks: Vec<u8>,
    pub sign: Vec<u8>,
    pub rescue_a_bf16: Vec<u8>,
    pub rescue_b_bf16: Vec<u8>,
}

/// Deterministic seeded Rademacher sign bits `s in {-1, +1}^K` stored LSB-first in `[K / 8]`.
pub fn deterministic_sign_bits(name: &str, k: usize) -> Vec<u8> {
    let mut out = vec![0u8; k / 8];
    let mut chunk_idx = 0u64;
    let mut pos = 0usize;
    while pos < out.len() {
        let mut h = Sha256::new();
        h.update(b"bonsai-hadamard-sign-v1:");
        h.update(name.as_bytes());
        h.update(chunk_idx.to_le_bytes());
        let dig = h.finalize();
        let take = (out.len() - pos).min(32);
        out[pos..pos + take].copy_from_slice(&dig[..take]);
        pos += take;
        chunk_idx += 1;
    }
    out
}

/// Pure-Rust Stage-0 Bonsai encoding: optional importance-weighted rank-`r` residual extraction ->
/// signed Block-128 Hadamard rotation -> exact L2-optimal `Q2_0_G128` encoding.
pub fn encode_matrix_stage0(
    w: &[f32],
    n: usize,
    k: usize,
    name: &str,
    imatrix: Option<&[f32]>,
    rank: usize,
) -> Result<EncodedBonsai> {
    if !k.is_multiple_of(BLOCK_ELEMS) {
        bail!("{name}: K={k} must be a multiple of 128 for Bonsai quantization");
    }
    if w.len() != n * k {
        bail!("{name}: elements {} != {n}x{k}", w.len());
    }
    let sign = deterministic_sign_bits(name, k);

    let (w_res, a_mat, b_mat) = if rank > 0 {
        let col_scale: Vec<f32> = match imatrix {
            Some(im) if im.len() == k => im.iter().map(|v| (v.max(0.0) + 1e-8).sqrt()).collect(),
            _ => vec![1.0f32; k],
        };
        let (a_mat, b_mat) = low_rank_weighted_approx(w, n, k, &col_scale, rank);
        let mut res = w.to_vec();
        res.par_chunks_exact_mut(k).enumerate().for_each(|(i, row)| {
            for r_idx in 0..rank {
                let bval = b_mat[i * rank + r_idx];
                let arow = &a_mat[r_idx * k..(r_idx + 1) * k];
                for j in 0..k {
                    row[j] -= bval * arow[j];
                }
            }
        });
        (res, a_mat, b_mat)
    } else {
        (w.to_vec(), Vec::new(), Vec::new())
    };

    let mut w_rot = vec![0.0f32; n * k];
    fwht_128_signed(&w_res, &sign, n, k, &mut w_rot);

    let row_bytes = (k / BLOCK_ELEMS) * BLOCK_BYTES;
    let mut blocks = vec![0u8; n * row_bytes];
    blocks
        .par_chunks_exact_mut(row_bytes)
        .zip(w_rot.par_chunks_exact(k))
        .for_each(|(dst, src)| {
            encode_q2_0_g128_row_exact(src, k, dst);
        });

    let to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        out
    };

    Ok(EncodedBonsai {
        n,
        k,
        rank,
        blocks,
        sign,
        rescue_a_bf16: to_bf16_bytes(&a_mat),
        rescue_b_bf16: to_bf16_bytes(&b_mat),
    })
}

fn low_rank_weighted_approx(
    w: &[f32],
    n: usize,
    k: usize,
    col_scale: &[f32],
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut w_scaled = w.to_vec();
    w_scaled.par_chunks_exact_mut(k).for_each(|row| {
        for (wj, &s) in row.iter_mut().zip(col_scale.iter()) {
            *wj *= s;
        }
    });

    let mut a_all = vec![0.0f32; rank * k];
    let mut b_all = vec![0.0f32; n * rank];
    let mut v = vec![0.0f32; k];
    let mut u = vec![0.0f32; n];

    for c in 0..rank {
        for (j, vj) in v.iter_mut().enumerate() {
            *vj = (((j * 31 + c * 17) % 11) as f32 - 5.0) * 0.1;
        }
        let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        v.iter_mut().for_each(|x| *x /= vn);

        for _ in 0..12 {
            u.par_iter_mut().enumerate().for_each(|(i, ui)| {
                let row = &w_scaled[i * k..(i + 1) * k];
                *ui = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
            });
            let un: f32 = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            u.iter_mut().for_each(|x| *x /= un);

            let partial: Vec<Vec<f32>> = w_scaled
                .par_chunks(k * 64)
                .enumerate()
                .map(|(chunk_i, rows)| {
                    let row0 = chunk_i * 64;
                    let mut acc = vec![0.0f32; k];
                    for (local_i, r) in rows.chunks_exact(k).enumerate() {
                        let weight = u[row0 + local_i];
                        for (aj, &rj) in acc.iter_mut().zip(r.iter()) {
                            *aj += weight * rj;
                        }
                    }
                    acc
                })
                .collect();
            v.fill(0.0);
            for p in partial {
                for (vj, pj) in v.iter_mut().zip(p.iter()) {
                    *vj += *pj;
                }
            }
            let vn: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            v.iter_mut().for_each(|x| *x /= vn);
        }

        u.par_iter_mut().enumerate().for_each(|(i, ui)| {
            let row = &w_scaled[i * k..(i + 1) * k];
            *ui = row.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
        });
        w_scaled.par_chunks_exact_mut(k).enumerate().for_each(|(i, row)| {
            let ui = u[i];
            for j in 0..k {
                row[j] -= ui * v[j];
            }
        });
        let a_dst = &mut a_all[c * k..(c + 1) * k];
        for j in 0..k {
            a_dst[j] = v[j] / col_scale[j].max(1e-8);
        }
        for i in 0..n {
            b_all[i * rank + c] = u[i];
        }
    }
    (a_all, b_all)
}

pub fn decode_entry_to_f32_vec(entry: &SidecarEntry, slice: &[u8]) -> Vec<f32> {
    match entry.dtype {
        SidecarDtype::U8 => slice.iter().map(|&b| b as f32).collect(),
        SidecarDtype::BF16 => slice
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        SidecarDtype::F16 => slice
            .chunks_exact(2)
            .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        SidecarDtype::F32 => slice
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
    }
}

#[cfg(feature = "candle")]
pub mod candle_runtime {
    use std::sync::Arc;

    use anyhow::{anyhow, bail, Result};
    use candle_core::{DType, Device, Tensor};
    use half::{bf16, f16};

    use super::{BonsaiSidecarFile, SidecarDtype, SidecarEntry};
    use premium_discount_cpu_kernels::bonsai::{fwht_128_signed, q2_0_g128_matmul};

    fn dense_dtype(device: &Device) -> DType {
        if device.is_cpu() {
            DType::F32
        } else {
            DType::BF16
        }
    }

    fn load_tensor_entry(
        entry: &SidecarEntry,
        slice: &[u8],
        target_dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let t = match entry.dtype {
            SidecarDtype::U8 => Tensor::from_slice(slice, entry.shape.clone(), device)?,
            SidecarDtype::BF16 => {
                let v: Vec<bf16> = slice
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                Tensor::from_vec(v, entry.shape.clone(), &Device::Cpu)?
            }
            SidecarDtype::F16 => {
                let v: Vec<f16> = slice
                    .chunks_exact(2)
                    .map(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])))
                    .collect();
                Tensor::from_vec(v, entry.shape.clone(), &Device::Cpu)?
            }
            SidecarDtype::F32 => {
                let v: Vec<f32> = slice
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                Tensor::from_vec(v, entry.shape.clone(), &Device::Cpu)?
            }
        };
        if entry.dtype == SidecarDtype::U8 {
            return Ok(t);
        }
        let t = if t.dtype() != target_dtype {
            t.to_dtype(target_dtype)?
        } else {
            t
        };
        Ok(if t.device().same_device(device) {
            t
        } else {
            t.to_device(device)?
        })
    }

    fn dense_linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let x_cast = if x.dtype() == w.dtype() {
            x.clone()
        } else {
            x.to_dtype(w.dtype())?
        };
        Ok(x_cast.matmul(&w.t()?)?)
    }

    /// Low-rank BF16 rescue branch `B(A x)` pre-rotation.
    #[derive(Debug, Clone)]
    pub struct RescueLinear {
        pub a: Tensor,
        pub b: Tensor,
    }

    impl RescueLinear {
        pub fn forward(&self, flat_in: &Tensor) -> Result<Tensor> {
            let z = dense_linear(flat_in, &self.a)?;
            let out = dense_linear(&z, &self.b)?;
            if out.dtype() == DType::F32 {
                Ok(out)
            } else {
                Ok(out.to_dtype(DType::F32)?)
            }
        }
    }

    /// Boundary residual highway adapter `x + up(down(x))`.
    #[derive(Debug, Clone)]
    pub struct HighwayWeight {
        pub down: Tensor,
        pub up: Tensor,
    }

    impl HighwayWeight {
        pub fn load_from_sidecar(sidecar: &BonsaiSidecarFile, prefix: &str, device: &Device) -> Result<Self> {
            let dt = dense_dtype(device);
            let (ed, sd) = sidecar
                .raw_entry(&format!("{prefix}.down"))
                .ok_or_else(|| anyhow!("{prefix}.down missing in sidecar"))?;
            let (eu, su) = sidecar
                .raw_entry(&format!("{prefix}.up"))
                .ok_or_else(|| anyhow!("{prefix}.up missing in sidecar"))?;
            Ok(Self {
                down: load_tensor_entry(ed, sd, dt, device)?,
                up: load_tensor_entry(eu, su, dt, device)?,
            })
        }

        pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
            let orig_dims = x.dims().to_vec();
            let k = *orig_dims.last().ok_or_else(|| anyhow!("HighwayWeight: rank-0 input"))?;
            let flat = x.reshape(((), k))?;
            let z = dense_linear(&flat, &self.down)?;
            let delta = dense_linear(&z, &self.up)?;
            let delta_cast = if delta.dtype() == x.dtype() {
                delta
            } else {
                delta.to_dtype(x.dtype())?
            };
            Ok((x + delta_cast.reshape(orig_dims)?)?)
        }
    }

    /// Runtime Ternary Bonsai linear weight combining `Q2_0_G128` + optional `RescueLinear`.
    #[derive(Debug, Clone)]
    pub struct BonsaiLinear {
        n: usize,
        k: usize,
        blocks: Arc<Vec<u8>>,
        sign: Arc<Vec<u8>>,
        rescue: Option<RescueLinear>,
    }

    impl BonsaiLinear {
        pub fn dims(&self) -> (usize, usize) {
            (self.n, self.k)
        }

        pub fn from_host(
            n: usize,
            k: usize,
            blocks: Vec<u8>,
            sign: Vec<u8>,
            rescue: Option<RescueLinear>,
        ) -> Self {
            Self {
                n,
                k,
                blocks: Arc::new(blocks),
                sign: Arc::new(sign),
                rescue,
            }
        }

        pub fn load_from_sidecar(sidecar: &BonsaiSidecarFile, base: &str, device: &Device) -> Result<Self> {
            let [n, k] = sidecar
                .logical_dims(base)
                .ok_or_else(|| anyhow!("{base}: not found in Bonsai sidecar"))?;
            let (_, blocks_slice) = sidecar
                .raw_entry(&format!("{base}.bonsai.blocks"))
                .ok_or_else(|| anyhow!("{base}.bonsai.blocks missing"))?;
            let (_, sign_slice) = sidecar
                .raw_entry(&format!("{base}.bonsai.sign"))
                .ok_or_else(|| anyhow!("{base}.bonsai.sign missing"))?;
            let dt = dense_dtype(device);
            let rescue = match (
                sidecar.raw_entry(&format!("{base}.bonsai.rescue_a")),
                sidecar.raw_entry(&format!("{base}.bonsai.rescue_b")),
            ) {
                (Some((ea, sa)), Some((eb, sb))) => Some(RescueLinear {
                    a: load_tensor_entry(ea, sa, dt, device)?,
                    b: load_tensor_entry(eb, sb, dt, device)?,
                }),
                (None, None) => None,
                _ => bail!("{base}: mismatched rescue tensors"),
            };
            Ok(Self {
                n,
                k,
                blocks: Arc::new(blocks_slice.to_vec()),
                sign: Arc::new(sign_slice.to_vec()),
                rescue,
            })
        }

        pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
            let mut dims = x.dims().to_vec();
            let last = dims
                .last_mut()
                .ok_or_else(|| anyhow!("BonsaiLinear: scalar input unsupported"))?;
            if *last != self.k {
                bail!("BonsaiLinear input col {} != weight K {}", *last, self.k);
            }
            *last = self.n;
            let orig_dt = x.dtype();
            let flat_in = x.reshape(((), self.k))?;
            let m = flat_in.dim(0)?;
            if m == 0 {
                return Ok(Tensor::zeros(dims, orig_dt, x.device())?);
            }
            let x_cpu = flat_in
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut x_rot = vec![0.0f32; m * self.k];
            fwht_128_signed(&x_cpu, &self.sign, m, self.k, &mut x_rot);
            let mut out = vec![0.0f32; m * self.n];
            q2_0_g128_matmul(&x_rot, &self.blocks, m, self.n, self.k, &mut out);
            let mut y = Tensor::from_vec(out, (m, self.n), x.device())?;
            if let Some(rescue) = &self.rescue {
                y = (y + rescue.forward(&flat_in)?)?;
            }
            let y = if orig_dt != DType::F32 {
                y.to_dtype(orig_dt)?
            } else {
                y
            };
            Ok(y.reshape(dims)?)
        }
    }
}

#[cfg(feature = "candle")]
pub use candle_runtime::{BonsaiLinear, HighwayWeight, RescueLinear};

#[cfg(test)]
mod tests {
    use super::*;

    fn det_normal(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = ((s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f32) / ((1u64 << 53) as f32);
                (u - 0.5) * 2.0
            })
            .collect()
    }

    #[test]
    fn stage0_and_sidecar_mmap_roundtrip() -> Result<()> {
        let (n, k, r) = (64usize, 256usize, 8usize);
        let mut w = det_normal(n * k, 701);
        for i in 0..n {
            w[i * k] += (i as f32 - 32.0) * 0.5;
            w[i * k + 17] -= (i as f32 * 0.3).sin() * 6.0;
        }
        let enc = encode_matrix_stage0(&w, n, k, "blk.4.ffn_gate.weight", None, r)?;
        let dir = std::env::temp_dir().join(format!("pd-bonsai-sc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("test-sidecar-bf16.safetensors");
        let nb = k / BLOCK_ELEMS;
        let hw_d = vec![0u8; 32 * k * 2];
        let hw_u = vec![0u8; k * 32 * 2];

        write_safetensors_raw(
            &path,
            &[
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.blocks",
                    dtype: "U8",
                    shape: vec![n, nb * BLOCK_BYTES],
                    bytes: &enc.blocks,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.sign",
                    dtype: "U8",
                    shape: vec![k / 8],
                    bytes: &enc.sign,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.rescue_a",
                    dtype: "BF16",
                    shape: vec![r, k],
                    bytes: &enc.rescue_a_bf16,
                },
                RawStEntry {
                    name: "blk.4.ffn_gate.weight.bonsai.rescue_b",
                    dtype: "BF16",
                    shape: vec![n, r],
                    bytes: &enc.rescue_b_bf16,
                },
                RawStEntry {
                    name: "blk.3.bonsai_highway.down",
                    dtype: "BF16",
                    shape: vec![32, k],
                    bytes: &hw_d,
                },
                RawStEntry {
                    name: "blk.3.bonsai_highway.up",
                    dtype: "BF16",
                    shape: vec![k, 32],
                    bytes: &hw_u,
                },
            ],
        )?;

        let sc = BonsaiSidecarFile::open(&path)?;
        assert!(sc.has_bonsai("blk.4.ffn_gate.weight"));
        assert_eq!(sc.logical_dims("blk.4.ffn_gate.weight"), Some([n, k]));
        assert_eq!(sc.bonsai_bases_in(SidecarGroup::blocks(4, 5)), vec!["blk.4.ffn_gate.weight"]);
        assert_eq!(
            sc.highway_names_in(SidecarGroup::blocks(0, 4)),
            vec!["blk.3.bonsai_highway.down", "blk.3.bonsai_highway.up"]
        );
        assert!(sc.estimate_gpu_packed_bytes(2) > 0);
        assert_eq!(sc.fingerprint_sha256().len(), 64);

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(feature = "candle")]
    #[test]
    fn candle_bonsai_rescue_and_highway_forward() -> Result<()> {
        use candle_core::{Device, Tensor};
        let (n, k, r) = (64usize, 256usize, 4usize);
        let u = det_normal(n * r, 801);
        let v = det_normal(r * k, 802);
        let mut ws = det_normal(n * k, 803);
        for val in &mut ws {
            *val *= 0.15;
        }
        for i in 0..n {
            for j in 0..k {
                for ri in 0..r {
                    ws[i * k + j] += u[i * r + ri] * v[ri * k + j];
                }
            }
        }
        let enc_no = encode_matrix_stage0(&ws, n, k, "blk.5.ffn_down.weight", None, 0)?;
        let enc_yes = encode_matrix_stage0(&ws, n, k, "blk.5.ffn_down.weight", None, r)?;
        let ra: Vec<f32> = enc_yes
            .rescue_a_bf16
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect();
        let rb: Vec<f32> = enc_yes
            .rescue_b_bf16
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect();
        let bw_no = BonsaiLinear::from_host(n, k, enc_no.blocks, enc_no.sign, None);
        let bw_yes = BonsaiLinear::from_host(
            n,
            k,
            enc_yes.blocks,
            enc_yes.sign,
            Some(RescueLinear {
                a: Tensor::from_vec(ra, (r, k), &Device::Cpu)?,
                b: Tensor::from_vec(rb, (n, r), &Device::Cpu)?,
            }),
        );
        let x = Tensor::from_vec(det_normal(5 * k, 702), (5, k), &Device::Cpu)?;
        let exact = x.matmul(&Tensor::from_vec(ws, (n, k), &Device::Cpu)?.t()?)?;
        let rel = |y: &Tensor| -> f32 {
            let num = (y - &exact).unwrap().sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap().sqrt();
            let den = exact.sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap().sqrt().max(1e-12);
            num / den
        };
        let e_no = rel(&bw_no.forward(&x)?);
        let e_yes = rel(&bw_yes.forward(&x)?);
        assert!(e_yes < 0.15 && e_yes < e_no * 0.6, "e_yes={e_yes:.4}, e_no={e_no:.4}");

        let hw = HighwayWeight {
            down: Tensor::zeros((16, k), candle_core::DType::F32, &Device::Cpu)?,
            up: Tensor::zeros((k, 16), candle_core::DType::F32, &Device::Cpu)?,
        };
        let y_hw = hw.forward(&x)?;
        let diff = (&y_hw - &x)?.abs()?.max(1)?.max(0)?.to_scalar::<f32>()?;
        assert!(diff < 1e-6);
        Ok(())
    }
}
