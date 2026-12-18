//! Minimal Q8_0 cache for exported meta heads (32-element blocks, f16 scale).

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use half::f16;

#[derive(Debug, Clone, PartialEq)]
pub struct Q8Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub scales: Vec<u16>,
    pub data: Vec<i8>,
}

impl Q8Tensor {
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.scales.len() * 32);
        for (block, &scale_bits) in self.scales.iter().enumerate() {
            let scale = f16::from_bits(scale_bits).to_f32();
            for j in 0..32 {
                out.push(self.data[block * 32 + j] as f32 * scale);
            }
        }
        let len: usize = self.shape.iter().product();
        out.truncate(len);
        out
    }
}

fn write_u8(w: &mut impl Write, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}
fn write_u16(w: &mut impl Write, v: u16) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_u32(w: &mut impl Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn write_u64(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn read_u8(r: &mut impl Read) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16(r: &mut impl Read) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

pub fn quantize_tensor(name: &str, shape: &[usize], values: &[f32]) -> Q8Tensor {
    let blocks = values.len().div_ceil(32);
    let mut scales = Vec::with_capacity(blocks);
    let mut data = vec![0i8; blocks * 32];
    for block in 0..blocks {
        let chunk = &values[block * 32..(block * 32 + 32).min(values.len())];
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = f16::from_f32(if amax > 0.0 { amax / 127.0 } else { 0.0 });
        let scale_f = scale.to_f32();
        scales.push(scale.to_bits());
        for j in 0..32 {
            let v = chunk.get(j).copied().unwrap_or(0.0);
            data[block * 32 + j] = if scale_f > 0.0 {
                (v / scale_f).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
        }
    }
    Q8Tensor {
        name: name.to_string(),
        shape: shape.to_vec(),
        scales,
        data,
    }
}

pub fn write_q8_cache(path: &Path, tensors: &[Q8Tensor]) -> Result<()> {
    let mut w = File::create(path).with_context(|| format!("create {}", path.display()))?;
    w.write_all(b"Q8M1")?;
    write_u32(&mut w, 1)?;
    write_u32(&mut w, tensors.len() as u32)?;
    for t in tensors {
        let name = t.name.as_bytes();
        write_u16(&mut w, name.len() as u16)?;
        w.write_all(name)?;
        write_u8(&mut w, t.shape.len() as u8)?;
        for &d in &t.shape {
            write_u32(&mut w, d as u32)?;
        }
        write_u64(&mut w, t.scales.len() as u64)?;
        for &s in &t.scales {
            write_u16(&mut w, s)?;
        }
        for &q in &t.data {
            w.write_all(&[q as u8])?;
        }
    }
    Ok(())
}

pub fn read_q8_cache(path: &Path) -> Result<Vec<Q8Tensor>> {
    let mut r = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"Q8M1" {
        bail!("invalid Q8 cache magic");
    }
    if read_u32(&mut r)? != 1 {
        bail!("unsupported Q8 cache version");
    }
    let count = read_u32(&mut r)? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = read_u16(&mut r)? as usize;
        let mut name = vec![0u8; name_len];
        r.read_exact(&mut name)?;
        let ndim = read_u8(&mut r)? as usize;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(read_u32(&mut r)? as usize);
        }
        let blocks = read_u64(&mut r)? as usize;
        let elements = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        if elements.is_none_or(|n| blocks.saturating_mul(32) < n) {
            bail!("Q8 tensor shape exceeds stored block data");
        }
        let mut scales = Vec::with_capacity(blocks);
        for _ in 0..blocks {
            scales.push(read_u16(&mut r)?);
        }
        let mut data = vec![0i8; blocks * 32];
        for q in &mut data {
            *q = read_u8(&mut r)? as i8;
        }
        out.push(Q8Tensor {
            name: String::from_utf8(name)?,
            shape,
            scales,
            data,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_cache_round_trip_preserves_shape_and_direction() -> Result<()> {
        let values: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.01).sin()).collect();
        let tensor = quantize_tensor("x", &[10, 100], &values);
        let dir = std::env::temp_dir().join(format!("pd-q8-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("x.q8");
        write_q8_cache(&path, &[tensor.clone()])?;
        let back = read_q8_cache(&path)?;
        assert_eq!(back, vec![tensor]);
        let restored = back[0].dequantize();
        assert_eq!(restored.len(), values.len());
        let dot: f64 = values
            .iter()
            .zip(&restored)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        let na: f64 = values.iter().map(|&a| (a as f64).powi(2)).sum();
        let nb: f64 = restored.iter().map(|&b| (b as f64).powi(2)).sum();
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.9999, "q8 cosine {cos}");
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
