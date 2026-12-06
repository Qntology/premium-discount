//! SoA Q8 MRL-256 / 384D dense retrieval bank with:
//! - Stage-1 contiguous Int8/Q8 prefix scan (`11x` bandwidth reduction over AoS F32 768D),
//! - Optional gallery-cached CSLS hubness suppression (`2 cos(q, d) - r_T(d)`),
//! - Adaptive Exact Fallback (`AEF`) when eligible doc count `< 1024`,
//! - Stage-2 exact full-dimension reranking over oversampled `M >= max(128, 4 * top_k)` candidates.

use anyhow::{bail, Result};
use premium_discount_sds::csls::{compute_gallery_rt, csls_score};

use crate::mrl::{truncate_mrl_checked, unit_64, EmbedModelFamily, FIXED_384_DIM, MRL_MIN_DIM};

pub const AEF_EXACT_SCAN_THRESHOLD: usize = 1024;
pub const DEFAULT_MRL_OVERSAMPLE: usize = 128;

#[derive(Debug, Clone)]
pub struct Mrl256Bank {
    pub family: EmbedModelFamily,
    pub scan_dim: usize,
    pub full_dim: usize,
    pub q8_data: Vec<i8>,
    pub scales: Vec<f32>,
    pub csls_rt: Vec<f32>,
    pub full_vecs: Vec<f32>,
    pub n_docs: usize,
}

impl Mrl256Bank {
    pub fn new(family: EmbedModelFamily, full_dim: usize) -> Result<Self> {
        let scan_dim = match family {
            EmbedModelFamily::MrlNative768 => {
                if full_dim < MRL_MIN_DIM {
                    bail!("MrlNative768 requires full_dim >= {MRL_MIN_DIM}, got {full_dim}");
                }
                MRL_MIN_DIM
            }
            EmbedModelFamily::Fixed384NonMrl => {
                if full_dim != FIXED_384_DIM {
                    bail!("Fixed384NonMrl requires full_dim == {FIXED_384_DIM}, got {full_dim}");
                }
                FIXED_384_DIM
            }
        };
        Ok(Self {
            family,
            scan_dim,
            full_dim,
            q8_data: Vec::new(),
            scales: Vec::new(),
            csls_rt: Vec::new(),
            full_vecs: Vec::new(),
            n_docs: 0,
        })
    }

    pub fn clear(&mut self) {
        self.q8_data.clear();
        self.scales.clear();
        self.csls_rt.clear();
        self.full_vecs.clear();
        self.n_docs = 0;
    }

    pub fn len(&self) -> usize {
        self.n_docs
    }

    pub fn is_empty(&self) -> bool {
        self.n_docs == 0
    }

    pub fn push_vector(&mut self, full_vec: &[f32]) -> Result<usize> {
        if full_vec.len() != self.full_dim {
            bail!(
                "push_vector expected len {}, got {}",
                self.full_dim,
                full_vec.len()
            );
        }
        let unit_full = unit_64(full_vec);
        let prefix = truncate_mrl_checked(&unit_full, self.scan_dim, self.family)?;
        let amax = prefix
            .iter()
            .fold(0.0f32, |m, &x| m.max(x.abs()));
        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        self.q8_data.reserve(self.scan_dim);
        for &v in &prefix {
            self.q8_data.push((v * inv).round().clamp(-127.0, 127.0) as i8);
        }
        self.scales.push(scale);
        self.csls_rt.push(0.0);
        self.full_vecs.extend_from_slice(&unit_full);
        let idx = self.n_docs;
        self.n_docs += 1;
        Ok(idx)
    }

    /// Recomputes gallery `r_T(d)` mean top-`k_neighbors` cosine cache across all stored vectors.
    pub fn build_csls_cache(&mut self, k_neighbors: usize) {
        if self.n_docs <= 1 || k_neighbors == 0 {
            self.csls_rt.fill(0.0);
            return;
        }
        let refs: Vec<&[f32]> = (0..self.n_docs)
            .map(|i| &self.full_vecs[i * self.full_dim..(i + 1) * self.full_dim])
            .collect();
        self.csls_rt = compute_gallery_rt(&refs, k_neighbors);
    }

    #[inline]
    fn dot_unit_full(&self, doc_idx: usize, q_unit: &[f32]) -> f32 {
        let d_slice = &self.full_vecs[doc_idx * self.full_dim..(doc_idx + 1) * self.full_dim];
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let chunks = self.full_dim / 4;
        for c in 0..chunks {
            let i = c * 4;
            s0 += (d_slice[i] as f64) * (q_unit[i] as f64);
            s1 += (d_slice[i + 1] as f64) * (q_unit[i + 1] as f64);
            s2 += (d_slice[i + 2] as f64) * (q_unit[i + 2] as f64);
            s3 += (d_slice[i + 3] as f64) * (q_unit[i + 3] as f64);
        }
        let mut tail = 0.0f64;
        for i in (chunks * 4)..self.full_dim {
            tail += (d_slice[i] as f64) * (q_unit[i] as f64);
        }
        (s0 + s1 + s2 + s3 + tail) as f32
    }

    #[inline]
    fn dot_q8_prefix(&self, doc_idx: usize, q_q8: &[i8], q_scale: f32) -> f32 {
        let d_slice = &self.q8_data[doc_idx * self.scan_dim..(doc_idx + 1) * self.scan_dim];
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        let chunks = self.scan_dim / 4;
        for c in 0..chunks {
            let i = c * 4;
            s0 += (d_slice[i] as i32) * (q_q8[i] as i32);
            s1 += (d_slice[i + 1] as i32) * (q_q8[i + 1] as i32);
            s2 += (d_slice[i + 2] as i32) * (q_q8[i + 2] as i32);
            s3 += (d_slice[i + 3] as i32) * (q_q8[i + 3] as i32);
        }
        let mut tail = 0i32;
        for i in (chunks * 4)..self.scan_dim {
            tail += (d_slice[i] as i32) * (q_q8[i] as i32);
        }
        ((s0 + s1 + s2 + s3 + tail) as f32) * self.scales[doc_idx] * q_scale
    }

    #[inline]
    fn mask_allows(allow_mask: Option<&[u64]>, idx: usize) -> bool {
        match allow_mask {
            None => true,
            Some(mask) => mask
                .get(idx >> 6)
                .is_some_and(|w| ((w >> (idx & 63)) & 1) != 0),
        }
    }

    fn count_eligible(&self, allow_mask: Option<&[u64]>) -> usize {
        match allow_mask {
            None => self.n_docs,
            Some(mask) => {
                let full_words = self.n_docs >> 6;
                let mut cnt = 0usize;
                for &w in mask.iter().take(full_words) {
                    cnt += w.count_ones() as usize;
                }
                let rem = self.n_docs & 63;
                if rem > 0 {
                    if let Some(&w) = mask.get(full_words) {
                        let tail_mask = (1u64 << rem) - 1;
                        cnt += (w & tail_mask).count_ones() as usize;
                    }
                }
                cnt
            }
        }
    }

    /// Searches top-`top_k` `(doc_idx, score)` pairs respecting 64-doc `allow_mask`.
    /// Uses AEF exact full-vector scan when eligible docs `< 1024`, otherwise 2-stage Q8 MRL
    /// Stage-1 oversample (`M = max(oversample_m, 128, 4 * top_k)`) + exact Stage-2 rerank.
    pub fn search_top_k(
        &self,
        query_full: &[f32],
        top_k: usize,
        oversample_m: usize,
        use_csls: bool,
        allow_mask: Option<&[u64]>,
    ) -> Result<Vec<(usize, f32)>> {
        if query_full.len() != self.full_dim {
            bail!(
                "query expected len {}, got {}",
                self.full_dim,
                query_full.len()
            );
        }
        if top_k == 0 || self.n_docs == 0 {
            return Ok(Vec::new());
        }
        let q_unit = unit_64(query_full);
        let eligible = self.count_eligible(allow_mask);
        if eligible == 0 {
            return Ok(Vec::new());
        }

        // Adaptive Exact Fallback (AEF) for low-selectivity / small active sets (< 1024).
        if eligible < AEF_EXACT_SCAN_THRESHOLD {
            let mut scored = Vec::with_capacity(eligible);
            for i in 0..self.n_docs {
                if !Self::mask_allows(allow_mask, i) {
                    continue;
                }
                let cos = self.dot_unit_full(i, &q_unit);
                let sc = if use_csls {
                    csls_score(cos, self.csls_rt[i])
                } else {
                    cos
                };
                scored.push((i, sc));
            }
            let take = top_k.min(scored.len());
            if take < scored.len() {
                scored.select_nth_unstable_by(take - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                scored.truncate(take);
            }
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            return Ok(scored);
        }

        // Stage 1: Q8 MRL prefix scan with 64-doc mask word skipping.
        let q_prefix = truncate_mrl_checked(&q_unit, self.scan_dim, self.family)?;
        let q_amax = q_prefix.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let q_scale = if q_amax > 1e-12 { q_amax / 127.0 } else { 0.0 };
        let q_inv = if q_scale > 0.0 { 1.0 / q_scale } else { 0.0 };
        let q_q8: Vec<i8> = q_prefix
            .iter()
            .map(|&v| (v * q_inv).round().clamp(-127.0, 127.0) as i8)
            .collect();

        let mut coarse: Vec<(usize, f32)> = Vec::with_capacity(eligible);
        let words = (self.n_docs + 63) >> 6;
        for w in 0..words {
            if let Some(mask) = allow_mask {
                let word = mask.get(w).copied().unwrap_or(0);
                if word == 0 {
                    continue;
                }
                let base = w << 6;
                let end = (base + 64).min(self.n_docs);
                for i in base..end {
                    if ((word >> (i & 63)) & 1) == 0 {
                        continue;
                    }
                    let cos = self.dot_q8_prefix(i, &q_q8, q_scale);
                    let sc = if use_csls {
                        csls_score(cos, self.csls_rt[i])
                    } else {
                        cos
                    };
                    coarse.push((i, sc));
                }
            } else {
                let base = w << 6;
                let end = (base + 64).min(self.n_docs);
                for i in base..end {
                    let cos = self.dot_q8_prefix(i, &q_q8, q_scale);
                    let sc = if use_csls {
                        csls_score(cos, self.csls_rt[i])
                    } else {
                        cos
                    };
                    coarse.push((i, sc));
                }
            }
        }

        let m_cap = oversample_m
            .max(DEFAULT_MRL_OVERSAMPLE)
            .max(top_k.saturating_mul(4))
            .min(coarse.len());
        if m_cap < coarse.len() {
            coarse.select_nth_unstable_by(m_cap - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            coarse.truncate(m_cap);
        }

        // Stage 2: Exact full-dimension rerank.
        let mut fine: Vec<(usize, f32)> = coarse
            .into_iter()
            .map(|(i, _)| {
                let cos = self.dot_unit_full(i, &q_unit);
                let sc = if use_csls {
                    csls_score(cos, self.csls_rt[i])
                } else {
                    cos
                };
                (i, sc)
            })
            .collect();
        let take = top_k.min(fine.len());
        if take < fine.len() {
            fine.select_nth_unstable_by(take - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            fine.truncate(take);
        }
        fine.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(fine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrl256_bank_preserves_768d_top10_and_blocks_non_mrl_384_truncation() -> Result<()> {
        let mut bank384 = Mrl256Bank::new(EmbedModelFamily::Fixed384NonMrl, 384)?;
        assert_eq!(bank384.scan_dim, 384);
        assert!(truncate_mrl_checked(&vec![1.0; 384], 256, EmbedModelFamily::Fixed384NonMrl).is_err());
        assert!(truncate_mrl_checked(&vec![1.0; 384], 384, EmbedModelFamily::Fixed384NonMrl).is_ok());

        // Populate 1400 vectors (> AEF_EXACT_SCAN_THRESHOLD) so 2-stage Q8 MRL funnel triggers.
        let mut bank = Mrl256Bank::new(EmbedModelFamily::MrlNative768, 768)?;
        let mut rng: u64 = 0xDEAD_BEEF_1234_5678;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / 16777216.0) - 0.5
        };
        let mut raw_vecs = Vec::with_capacity(1400);
        for d in 0..1400 {
            let mut v: Vec<f32> = (0..768).map(|_| next_f() * 0.05).collect();
            // Concentrates semantic direction in leading MRL dimensions for realistic MRL retention.
            let angle = (d as f32) * 0.017;
            for k in 0..32 {
                v[k] += (angle + (k as f32) * 0.2).cos();
            }
            let u = unit_64(&v);
            bank.push_vector(&u)?;
            raw_vecs.push(u);
        }
        let q = raw_vecs[42].clone();
        let top10_mrl = bank.search_top_k(&q, 10, 128, false, None)?;
        let mut exact: Vec<(usize, f32)> = raw_vecs
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let s: f64 = v.iter().zip(&q).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
                (i, s as f32)
            })
            .collect();
        exact.sort_by(|a, b| b.1.total_cmp(&a.1));
        exact.truncate(10);

        let exact_ids: Vec<usize> = exact.iter().map(|x| x.0).collect();
        let mrl_ids: Vec<usize> = top10_mrl.iter().map(|x| x.0).collect();
        let hits = mrl_ids.iter().filter(|id| exact_ids.contains(id)).count();
        assert_eq!(mrl_ids[0], 42);
        assert!(hits == 10, "expected 100% top-10 preservation, got {hits}/10");

        // Mask filtering zeroes out doc 42 -> must never leak doc 42.
        let mut mask = vec![u64::MAX; (1400 + 63) / 64];
        mask[42 >> 6] &= !(1u64 << (42 & 63));
        let filtered = bank.search_top_k(&q, 10, 128, false, Some(&mask))?;
        assert!(!filtered.iter().any(|&(id, _)| id == 42));
        bank384.push_vector(&vec![0.5; 384])?;
        assert_eq!(bank384.len(), 1);
        Ok(())
    }
}
