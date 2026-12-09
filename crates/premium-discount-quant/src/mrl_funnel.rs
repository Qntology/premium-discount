//! Conservative 2-stage MRL (`64d` prefix -> `256d LVQ-4` -> `256d Q8_0`) phrase bank,
//! `PrefixCsBound` Cauchy-Schwarz pruning metadata for `768d`/`256d` greedy DAG NMS, and
//! offline QB-Affine calibration (`QbProbeStats`).

use std::collections::HashSet;

use anyhow::{bail, Result};
use premium_discount_cpu_kernels::integral_gram::{IntegralGram2D, SpanSpec};
use premium_discount_cpu_kernels::q8::dot_q8_0_f32_simd;
use serde::{Deserialize, Serialize};

use crate::gguf::GgmlType;
use crate::kernels::dequant_row;
use crate::kquant::{encode, Format};
use crate::lvq4::{
    dot_lvq4, encode_lvq4_centered, fit_qb_probe_stats_with_probes, generate_isotropic_probes,
    ProbeSketch128Q8, QuantizedQuery, LVQ4_DIM, LVQ4_FULL_BYTES, LVQ4_PREFIX_BYTES, LVQ4_PREFIX_DIM,
    PROBE_OFFLINE_COUNT, PROBE_SEED,
};

/// Offline query-bank probe calibration statistics (`mu`, `sd`) for one domain's `bias` & `prejudice`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QbProbeStats {
    pub mu_bias: f32,
    pub sd_bias: f32,
    pub mu_prej: f32,
    pub sd_prej: f32,
}

impl Default for QbProbeStats {
    fn default() -> Self {
        Self {
            mu_bias: 0.0,
            sd_bias: 1.0,
            mu_prej: 0.0,
            sd_prej: 1.0,
        }
    }
}

/// Backing storage for exact `256d Q8_0` verification blocks (owned slice or host `memmap2` map).
#[derive(Debug, Clone)]
pub enum VerifyBacking {
    Owned(Vec<u8>),
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(std::sync::Arc<memmap2::Mmap>),
}

impl VerifyBacking {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Mmap(m) => m.as_ref(),
        }
    }
}

/// 64-dim `Q8` quantized prefix with provable Cauchy-Schwarz reconstruction error bound
/// and tail residual norm `||v[prefix_dim..]||_2`.
///
/// Used by lazy sparse-DAG cosine NMS to prune impossible edges with 0 false negatives
/// (100% bit-exact parity with full-dim sequential greedy NMS).
#[derive(Debug, Clone)]
pub struct PrefixCsBound {
    pub prefix_q8: Vec<i8>,
    pub scale: f32,
    pub prefix_norm: f32,
    pub hat_norm: f32,
    pub recon_err: f32,
    pub tail_norm: f32,
}

impl PrefixCsBound {
    /// Constructs a provable prefix Cauchy-Schwarz bound from an arbitrary vector `v`.
    /// Callers comparing cosines should pass L2-normalized unit vectors (or call `from_vec`).
    pub fn from_unit_vec(v: &[f32], prefix_dim: usize) -> Self {
        let p = prefix_dim.min(v.len());
        let mut amax = 0.0f32;
        let mut pre_sq = 0.0f64;
        for &x in &v[..p] {
            if x.is_finite() {
                amax = amax.max(x.abs());
                pre_sq += (x as f64) * (x as f64);
            }
        }
        let mut tail_sq = 0.0f64;
        for &x in &v[p..] {
            if x.is_finite() {
                tail_sq += (x as f64) * (x as f64);
            }
        }

        let scale = if amax > 1e-12 { amax / 127.0 } else { 0.0 };
        let mut prefix_q8 = vec![0i8; p];
        let mut hat_sq = 0.0f64;
        let mut err_sq = 0.0f64;
        for (i, &x) in v[..p].iter().enumerate() {
            let xf = if x.is_finite() { x } else { 0.0 };
            let q = if scale > 0.0 {
                (xf / scale).round_ties_even().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            prefix_q8[i] = q;
            let hat = (q as f64) * (scale as f64);
            hat_sq += hat * hat;
            let diff = (xf as f64) - hat;
            err_sq += diff * diff;
        }

        Self {
            prefix_q8,
            scale,
            prefix_norm: pre_sq.sqrt() as f32,
            hat_norm: hat_sq.sqrt() as f32,
            recon_err: err_sq.sqrt() as f32,
            tail_norm: tail_sq.sqrt() as f32,
        }
    }

    /// Provable upper bound on exact cosine `<a, b>` given `PrefixCsBound`s of unit vectors `a, b`.
    #[inline]
    pub fn cauchy_schwarz_upper_bound(a: &Self, b: &Self) -> f32 {
        let p = a.prefix_q8.len().min(b.prefix_q8.len());
        let mut idot: i32 = 0;
        for i in 0..p {
            idot += (a.prefix_q8[i] as i32) * (b.prefix_q8[i] as i32);
        }
        let dot_hat = (idot as f64) * (a.scale as f64) * (b.scale as f64);
        let err_ab = (a.recon_err as f64) * (b.prefix_norm as f64)
            + (a.hat_norm as f64) * (b.recon_err as f64);
        let err_ba = (b.recon_err as f64) * (a.prefix_norm as f64)
            + (b.hat_norm as f64) * (a.recon_err as f64);
        let prefix_err = err_ab.min(err_ba);
        let tail_bound = (a.tail_norm as f64) * (b.tail_norm as f64);
        (dot_hat + prefix_err + tail_bound + 1e-5).clamp(-1.0, 1.0) as f32
    }
}

/// Input specification for one domain's `bias` (with phrase weights) and `prejudice` vectors.
#[derive(Debug, Clone)]
pub struct DomainPhraseSpec {
    pub bias: Vec<(Vec<f32>, f32)>,
    pub prejudice: Vec<Vec<f32>>,
}

/// Conservative 2-stage MRL (`64d LVQ-4` -> `256d LVQ-4`) + exact `256d Q8_0` verification bank
/// with offline QB-Affine domain statistics.
#[derive(Debug, Clone)]
pub struct ConservativeMrlLvqBank {
    pub num_phrases: usize,
    pub num_domains: usize,
    pub mean_256: [f32; LVQ4_DIM],
    pub prefix64_lvq4: Vec<u8>,
    pub full256_lvq4: Vec<u8>,
    pub exact256_q8_0: VerifyBacking,
    pub phrase_domain: Vec<u32>,
    pub phrase_is_prejudice: Vec<bool>,
    pub phrase_weight: Vec<f32>,
    pub domain_has_prejudice: Vec<bool>,
    pub domain_prej_indices: Vec<Vec<usize>>,
    pub domain_qb_stats: Vec<QbProbeStats>,
    pub qb_mu0: f32,
    pub qb_sigma_bias: f32,
    pub qb_sigma_prej: f32,
}

fn pad_and_unit_256(v: &[f32]) -> [f32; LVQ4_DIM] {
    let mut out = [0.0f32; LVQ4_DIM];
    let n = v.len().min(LVQ4_DIM);
    let mut sq = 0.0f64;
    for i in 0..n {
        let x = v[i];
        if x.is_finite() {
            out[i] = x;
            sq += (x as f64) * (x as f64);
        }
    }
    let norm = sq.sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in &mut out {
            *x = ((*x as f64) * inv) as f32;
        }
    }
    out
}

impl ConservativeMrlLvqBank {
    /// Builds bank with full `512`-probe offline QB-Affine calibration.
    pub fn from_domain_phrases(domains: &[DomainPhraseSpec]) -> Result<Self> {
        let probes = generate_isotropic_probes(PROBE_OFFLINE_COUNT, LVQ4_DIM, PROBE_SEED);
        Self::build_with_probes(domains, &probes)
    }

    /// Builds bank using the embedded 34.0 KiB `ProbeSketch128Q8` for sub-millisecond `bias.override.json` hot reloads.
    pub fn from_domain_phrases_hot_reload(domains: &[DomainPhraseSpec]) -> Result<Self> {
        let probes = ProbeSketch128Q8::global().decode_256();
        Self::build_with_probes(domains, &probes)
    }

    fn build_with_probes(domains: &[DomainPhraseSpec], probes: &[Vec<f32>]) -> Result<Self> {
        if domains.is_empty() {
            bail!("ConservativeMrlLvqBank requires at least one domain");
        }
        let num_domains = domains.len();
        let mut flat_unit: Vec<[f32; LVQ4_DIM]> = Vec::new();
        let mut phrase_domain: Vec<u32> = Vec::new();
        let mut phrase_is_prejudice: Vec<bool> = Vec::new();
        let mut phrase_weight: Vec<f32> = Vec::new();
        let mut domain_has_prejudice = vec![false; num_domains];
        let mut domain_prej_indices = vec![Vec::new(); num_domains];
        let mut domain_qb_stats = Vec::with_capacity(num_domains);

        for (dom_idx, spec) in domains.iter().enumerate() {
            let mut b_vecs = Vec::with_capacity(spec.bias.len());
            let mut b_weights = Vec::with_capacity(spec.bias.len());
            for (vec, w) in &spec.bias {
                let u = pad_and_unit_256(vec);
                b_vecs.push(u.to_vec());
                b_weights.push(*w);
                flat_unit.push(u);
                phrase_domain.push(dom_idx as u32);
                phrase_is_prejudice.push(false);
                phrase_weight.push(*w);
            }

            let mut p_vecs = Vec::with_capacity(spec.prejudice.len());
            for vec in &spec.prejudice {
                let u = pad_and_unit_256(vec);
                let idx = flat_unit.len();
                p_vecs.push(u.to_vec());
                flat_unit.push(u);
                phrase_domain.push(dom_idx as u32);
                phrase_is_prejudice.push(true);
                phrase_weight.push(1.0);
                domain_has_prejudice[dom_idx] = true;
                domain_prej_indices[dom_idx].push(idx);
            }

            domain_qb_stats.push(fit_qb_probe_stats_with_probes(
                probes,
                &b_vecs,
                &b_weights,
                &p_vecs,
            ));
        }

        let num_phrases = flat_unit.len();
        let mut mean_acc = [0.0f64; LVQ4_DIM];
        if num_phrases > 0 {
            for u in &flat_unit {
                for d in 0..LVQ4_DIM {
                    mean_acc[d] += u[d] as f64;
                }
            }
            let inv_p = 1.0 / (num_phrases as f64);
            for d in 0..LVQ4_DIM {
                mean_acc[d] *= inv_p;
            }
        }
        let mut mean_256 = [0.0f32; LVQ4_DIM];
        for d in 0..LVQ4_DIM {
            mean_256[d] = mean_acc[d] as f32;
        }

        let mut prefix64_lvq4 = Vec::with_capacity(num_phrases * LVQ4_PREFIX_BYTES);
        let mut full256_lvq4 = Vec::with_capacity(num_phrases * LVQ4_FULL_BYTES);
        let mut q8_flat = Vec::with_capacity(num_phrases * LVQ4_DIM);
        for u in &flat_unit {
            prefix64_lvq4.extend_from_slice(&encode_lvq4_centered(
                &u[..LVQ4_PREFIX_DIM],
                &mean_256[..LVQ4_PREFIX_DIM],
            ));
            full256_lvq4.extend_from_slice(&encode_lvq4_centered(u, &mean_256));
            q8_flat.extend_from_slice(u);
        }

        let q8_bytes = if num_phrases > 0 {
            encode(&q8_flat, LVQ4_DIM, Format::Q8_0, None)
                .map_err(|e| anyhow::anyhow!("Q8_0 encoding failed: {e}"))?
        } else {
            Vec::new()
        };

        let mut bias_mu_sum = 0.0f64;
        let mut bias_sd_sum = 0.0f64;
        let mut bias_doms = 0usize;
        let mut prej_sd_sum = 0.0f64;
        let mut prej_doms = 0usize;
        for (dom_idx, st) in domain_qb_stats.iter().enumerate() {
            if !domains[dom_idx].bias.is_empty() {
                bias_mu_sum += st.mu_bias as f64;
                bias_sd_sum += st.sd_bias as f64;
                bias_doms += 1;
            }
            if domain_has_prejudice[dom_idx] {
                prej_sd_sum += st.sd_prej as f64;
                prej_doms += 1;
            }
        }
        let qb_mu0 = if bias_doms > 0 {
            (bias_mu_sum / (bias_doms as f64)) as f32
        } else {
            0.0
        };
        let qb_sigma_bias = if bias_doms > 0 {
            (bias_sd_sum / (bias_doms as f64)) as f32
        } else {
            1.0
        };
        let qb_sigma_prej = if prej_doms > 0 {
            (prej_sd_sum / (prej_doms as f64)) as f32
        } else {
            1.0
        };

        Ok(Self {
            num_phrases,
            num_domains,
            mean_256,
            prefix64_lvq4,
            full256_lvq4,
            exact256_q8_0: VerifyBacking::Owned(q8_bytes),
            phrase_domain,
            phrase_is_prejudice,
            phrase_weight,
            domain_has_prejudice,
            domain_prej_indices,
            domain_qb_stats,
            qb_mu0,
            qb_sigma_bias,
            qb_sigma_prej,
        })
    }

    /// Evaluates QB-Affine domain score from raw weighted bias max and prejudice max.
    #[inline]
    pub fn qb_affine_score(
        &self,
        domain_id: usize,
        raw_bias: f32,
        raw_prej: f32,
        span_len: usize,
    ) -> f32 {
        let Some(st) = self.domain_qb_stats.get(domain_id) else {
            return 0.0;
        };
        const EPS_SD: f32 = 1e-4;
        let b_hat = self.qb_mu0
            + self.qb_sigma_bias * ((raw_bias - st.mu_bias) / st.sd_bias.max(EPS_SD));
        let r_hat = if self.domain_has_prejudice.get(domain_id).copied().unwrap_or(false) {
            self.qb_mu0 + self.qb_sigma_prej * ((raw_prej - st.mu_prej) / st.sd_prej.max(EPS_SD))
        } else {
            0.0
        };
        let w_len = if span_len <= 2 { 0.3 } else { 0.7 };
        (b_hat - w_len * r_hat.max(0.0)).max(0.0)
    }

    /// Conservative 3-stage MRL + LVQ-4 + Q8_0 funnel query scorer.
    ///
    /// Returns surviving `(domain_id, qb_affine_score, raw_bias_q8, raw_prej_q8)` sorted descending by
    /// `qb_affine_score` (and by `domain_id` ascending on ties).
    ///
    /// - Stage 1: Scans `64d` prefix LVQ-4 over bias phrases and keeps up to `stage1_top` (default 128),
    ///   guaranteeing representation for top distinct domains even under high synonym duplication.
    /// - Stage 2: Re-scores shortlisted bias phrases in `256d LVQ-4` and keeps top `stage2_top` (default 24).
    /// - Stage 3: Exact `256d Q8_0` verification via `dot_q8_0_f32_simd` on Stage-2 bias phrases plus
    ///   each surviving domain's top prejudice candidates.
    pub fn score_query_funnel(
        &self,
        query_256: &[f32],
        stage1_top: usize,
        stage2_top: usize,
        span_len: usize,
    ) -> Vec<(u32, f32, f32, f32)> {
        if self.num_phrases == 0 || self.num_domains == 0 || query_256.is_empty() {
            return Vec::new();
        }
        let q_unit = pad_and_unit_256(query_256);
        let q64 = QuantizedQuery::from_f32(
            &q_unit[..LVQ4_PREFIX_DIM],
            &self.mean_256[..LVQ4_PREFIX_DIM],
        );
        let q256 = QuantizedQuery::from_f32(&q_unit, &self.mean_256);

        let k1 = stage1_top.max(1);
        let k2 = stage2_top.max(1);

        // Stage 1: 64d LVQ-4 prefix scan across bias phrases
        let mut stage1_scores: Vec<(usize, f32)> = Vec::with_capacity(self.num_phrases);
        let mut dom_best_s1: Vec<Option<(usize, f32)>> = vec![None; self.num_domains];
        for p_idx in 0..self.num_phrases {
            if self.phrase_is_prejudice[p_idx] {
                continue;
            }
            let row = &self.prefix64_lvq4[p_idx * LVQ4_PREFIX_BYTES..(p_idx + 1) * LVQ4_PREFIX_BYTES];
            let s64 = dot_lvq4(row, &q64) * self.phrase_weight[p_idx];
            let dom = self.phrase_domain[p_idx] as usize;
            if dom < self.num_domains {
                if dom_best_s1[dom].map_or(true, |(_, bs)| s64 > bs) {
                    dom_best_s1[dom] = Some((p_idx, s64));
                }
            }
            stage1_scores.push((p_idx, s64));
        }
        if stage1_scores.is_empty() {
            return Vec::new();
        }

        // Preserve top domain representatives first so correlated giant banks do not crowd out siblings,
        // then fill remaining Stage-1 budget by raw 64d rank.
        let mut dom_reps: Vec<(usize, f32)> = dom_best_s1.into_iter().flatten().collect();
        dom_reps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        stage1_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut s1_selected: Vec<usize> = Vec::with_capacity(k1.min(stage1_scores.len()));
        let mut seen_idx: HashSet<usize> = HashSet::with_capacity(k1 * 2);

        let dom_rep_cap = (k1 / 2).max(1).min(dom_reps.len());
        for &(p_idx, _) in &dom_reps[..dom_rep_cap] {
            if seen_idx.insert(p_idx) {
                s1_selected.push(p_idx);
            }
        }
        for &(p_idx, _) in &stage1_scores {
            if s1_selected.len() >= k1 {
                break;
            }
            if seen_idx.insert(p_idx) {
                s1_selected.push(p_idx);
            }
        }

        // Stage 2: 256d LVQ-4 scan over Stage-1 survivors
        let mut stage2_scores: Vec<(usize, f32)> = Vec::with_capacity(s1_selected.len());
        let mut dom_best_s2: Vec<Option<(usize, f32)>> = vec![None; self.num_domains];
        for &p_idx in &s1_selected {
            let row = &self.full256_lvq4[p_idx * LVQ4_FULL_BYTES..(p_idx + 1) * LVQ4_FULL_BYTES];
            let s256 = dot_lvq4(row, &q256) * self.phrase_weight[p_idx];
            let dom = self.phrase_domain[p_idx] as usize;
            if dom < self.num_domains && dom_best_s2[dom].map_or(true, |(_, bs)| s256 > bs) {
                dom_best_s2[dom] = Some((p_idx, s256));
            }
            stage2_scores.push((p_idx, s256));
        }

        let mut dom_reps2: Vec<(usize, f32)> = dom_best_s2.into_iter().flatten().collect();
        dom_reps2.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        stage2_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut s2_selected: Vec<usize> = Vec::with_capacity(k2.min(stage2_scores.len()));
        seen_idx.clear();
        let dom_rep2_cap = (k2 / 3).max(1).min(dom_reps2.len());
        for &(p_idx, _) in &dom_reps2[..dom_rep2_cap] {
            if seen_idx.insert(p_idx) {
                s2_selected.push(p_idx);
            }
        }
        for &(p_idx, _) in &stage2_scores {
            if s2_selected.len() >= k2 {
                break;
            }
            if seen_idx.insert(p_idx) {
                s2_selected.push(p_idx);
            }
        }

        // Stage 3: Exact 256d Q8_0 verification for surviving bias phrases and surviving domains' top prejudice
        const Q8_ROW_BYTES: usize = (LVQ4_DIM / 32) * 34; // 272 bytes
        let q8_slice = self.exact256_q8_0.as_slice();
        let mut dom_raw_bias: Vec<f32> = vec![f32::NEG_INFINITY; self.num_domains];
        let mut surviving_domains: Vec<usize> = Vec::new();
        let mut dom_seen = vec![false; self.num_domains];

        for &p_idx in &s2_selected {
            let row = &q8_slice[p_idx * Q8_ROW_BYTES..(p_idx + 1) * Q8_ROW_BYTES];
            let exact_cos = dot_q8_0_f32_simd(row, &q_unit) * self.phrase_weight[p_idx];
            let dom = self.phrase_domain[p_idx] as usize;
            if exact_cos > dom_raw_bias[dom] {
                dom_raw_bias[dom] = exact_cos;
            }
            if !dom_seen[dom] {
                dom_seen[dom] = true;
                surviving_domains.push(dom);
            }
        }

        let mut out = Vec::with_capacity(surviving_domains.len());
        for dom in surviving_domains {
            let raw_bias = dom_raw_bias[dom];
            let mut raw_prej = 0.0f32;
            if self.domain_has_prejudice[dom] {
                let prej_idxs = &self.domain_prej_indices[dom];
                // Pick top-2 prejudice candidates via 256d LVQ-4, then verify in Q8_0.
                let mut best_p = (usize::MAX, f32::NEG_INFINITY);
                let mut second_p = (usize::MAX, f32::NEG_INFINITY);
                for &p_idx in prej_idxs {
                    let row =
                        &self.full256_lvq4[p_idx * LVQ4_FULL_BYTES..(p_idx + 1) * LVQ4_FULL_BYTES];
                    let s256 = dot_lvq4(row, &q256);
                    if s256 > best_p.1 {
                        second_p = best_p;
                        best_p = (p_idx, s256);
                    } else if s256 > second_p.1 {
                        second_p = (p_idx, s256);
                    }
                }
                let mut max_p = f32::NEG_INFINITY;
                for cand in [best_p.0, second_p.0] {
                    if cand != usize::MAX {
                        let row = &q8_slice[cand * Q8_ROW_BYTES..(cand + 1) * Q8_ROW_BYTES];
                        let exact_cos = dot_q8_0_f32_simd(row, &q_unit);
                        if exact_cos > max_p {
                            max_p = exact_cos;
                        }
                    }
                }
                raw_prej = if max_p.is_finite() { max_p } else { 0.0 };
            }
            let qb_score = self.qb_affine_score(dom, raw_bias, raw_prej, span_len);
            out.push((dom as u32, qb_score, raw_bias, raw_prej));
        }

        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Evaluates an entire utterance's spans in a single factored Integral-Gram + MRL-LVQ-4 funnel:
    /// quantizes and scans only the `L` token vectors once, using 1D prefix sums to score all `S`
    /// spans in `O(1)` per phrase across Stage 1 (`64d LVQ-4`), Stage 2 (`256d LVQ-4`), and
    /// Stage 3 (`256d Q8_0` verification).
    pub fn score_spans_integral_funnel(
        &self,
        tokens_sif: &[f32],
        n_words: usize,
        gram: &IntegralGram2D,
        spans: &[SpanSpec],
        stage1_top: usize,
        stage2_top: usize,
    ) -> Vec<Vec<(u32, f32, f32, f32)>> {
        if self.num_phrases == 0 || self.num_domains == 0 || n_words == 0 || spans.is_empty() {
            return vec![Vec::new(); spans.len()];
        }
        let k1 = stage1_top.max(1);
        let k2 = stage2_top.max(1);

        let inv_norms: Vec<f32> = spans.iter().map(|sp| gram.spec_inv_norm(sp)).collect();
        let mut q64_toks = Vec::with_capacity(n_words);
        let mut q256_toks = Vec::with_capacity(n_words);
        for t in 0..n_words {
            let row = &tokens_sif[t * LVQ4_DIM..(t + 1) * LVQ4_DIM];
            q64_toks.push(QuantizedQuery::from_f32(
                &row[..LVQ4_PREFIX_DIM],
                &self.mean_256[..LVQ4_PREFIX_DIM],
            ));
            q256_toks.push(QuantizedQuery::from_f32(row, &self.mean_256));
        }

        let span_dot = |m_tok: &[f32], i1_tok: &[f32], p_idx: usize, sp: &SpanSpec| -> f32 {
            match sp {
                SpanSpec::Contiguous { start, end } => {
                    if *start >= *end || *end > n_words {
                        0.0
                    } else {
                        i1_tok[*end] - i1_tok[*start]
                    }
                }
                SpanSpec::DiscontinuousPair { a, b } => {
                    if *a >= n_words || *b >= n_words {
                        0.0
                    } else if *a == *b {
                        m_tok[*a]
                    } else {
                        m_tok[*a] + m_tok[*b]
                    }
                }
                SpanSpec::ContiguousPlusHead { start, end, head } => {
                    let base = if *start < *end && *end <= n_words {
                        i1_tok[*end] - i1_tok[*start]
                    } else {
                        0.0
                    };
                    if *head < n_words && !(*start <= *head && *head < *end) {
                        base + m_tok[*head]
                    } else {
                        base
                    }
                }
                SpanSpec::Indices(idxs) => {
                    let _ = p_idx;
                    let mut s = 0.0f32;
                    for &t in idxs {
                        if t < n_words {
                            s += m_tok[t];
                        }
                    }
                    s
                }
            }
        };

        let bias_idxs: Vec<usize> = (0..self.num_phrases)
            .filter(|&p| !self.phrase_is_prejudice[p])
            .collect();
        if bias_idxs.is_empty() {
            return vec![Vec::new(); spans.len()];
        }

        // Stage 1: L x P_bias 64d LVQ-4 token inner products + prefix sums
        let p_b = bias_idxs.len();
        let mut m64 = vec![0.0f32; p_b * n_words];
        let mut i1_64 = vec![0.0f32; p_b * (n_words + 1)];
        for (bi, &p_idx) in bias_idxs.iter().enumerate() {
            let row = &self.prefix64_lvq4[p_idx * LVQ4_PREFIX_BYTES..(p_idx + 1) * LVQ4_PREFIX_BYTES];
            let w = self.phrase_weight[p_idx];
            let m_sl = &mut m64[bi * n_words..(bi + 1) * n_words];
            let i1_sl = &mut i1_64[bi * (n_words + 1)..(bi + 1) * (n_words + 1)];
            let mut acc = 0.0f64;
            for t in 0..n_words {
                let d = dot_lvq4(row, &q64_toks[t]) * w;
                m_sl[t] = d;
                acc += d as f64;
                i1_sl[t + 1] = acc as f32;
            }
        }

        let mut s1_lists: Vec<Vec<usize>> = vec![Vec::new(); spans.len()];
        let mut need_256 = vec![false; self.num_phrases];
        let mut dom_best: Vec<Option<(usize, f32)>> = vec![None; self.num_domains];
        let mut scored_buf: Vec<(usize, f32)> = Vec::with_capacity(p_b);
        let mut seen_idx: HashSet<usize> = HashSet::with_capacity(k1 * 2);

        for (s_idx, sp) in spans.iter().enumerate() {
            let inv = inv_norms[s_idx];
            if inv == 0.0 {
                continue;
            }
            dom_best.fill(None);
            scored_buf.clear();
            for (bi, &p_idx) in bias_idxs.iter().enumerate() {
                let sc = span_dot(
                    &m64[bi * n_words..(bi + 1) * n_words],
                    &i1_64[bi * (n_words + 1)..(bi + 1) * (n_words + 1)],
                    p_idx,
                    sp,
                ) * inv;
                let dom = self.phrase_domain[p_idx] as usize;
                if dom < self.num_domains && dom_best[dom].map_or(true, |(_, bs)| sc > bs) {
                    dom_best[dom] = Some((p_idx, sc));
                }
                scored_buf.push((p_idx, sc));
            }
            let mut dom_reps: Vec<(usize, f32)> = dom_best.iter().filter_map(|&x| x).collect();
            dom_reps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored_buf.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            seen_idx.clear();
            let sel = &mut s1_lists[s_idx];
            for &(p_idx, _) in &dom_reps[..(k1 / 2).max(1).min(dom_reps.len())] {
                if seen_idx.insert(p_idx) {
                    sel.push(p_idx);
                    need_256[p_idx] = true;
                }
            }
            for &(p_idx, _) in &scored_buf {
                if sel.len() >= k1 {
                    break;
                }
                if seen_idx.insert(p_idx) {
                    sel.push(p_idx);
                    need_256[p_idx] = true;
                }
            }
        }

        // Stage 2: 256d LVQ-4 token dots ONLY for union of Stage-1 shortlisted bias phrases
        let mut m256_map: Vec<Option<Vec<f32>>> = vec![None; self.num_phrases];
        let mut i1_256_map: Vec<Option<Vec<f32>>> = vec![None; self.num_phrases];
        for p_idx in 0..self.num_phrases {
            if !need_256[p_idx] {
                continue;
            }
            let row = &self.full256_lvq4[p_idx * LVQ4_FULL_BYTES..(p_idx + 1) * LVQ4_FULL_BYTES];
            let w = self.phrase_weight[p_idx];
            let mut m_v = vec![0.0f32; n_words];
            let mut i1_v = vec![0.0f32; n_words + 1];
            let mut acc = 0.0f64;
            for t in 0..n_words {
                let d = dot_lvq4(row, &q256_toks[t]) * w;
                m_v[t] = d;
                acc += d as f64;
                i1_v[t + 1] = acc as f32;
            }
            m256_map[p_idx] = Some(m_v);
            i1_256_map[p_idx] = Some(i1_v);
        }

        let mut s2_lists: Vec<Vec<usize>> = vec![Vec::new(); spans.len()];
        let mut need_q8 = vec![false; self.num_phrases];
        let mut surviving_dom_prej = vec![false; self.num_domains];

        for (s_idx, sp) in spans.iter().enumerate() {
            let inv = inv_norms[s_idx];
            if inv == 0.0 || s1_lists[s_idx].is_empty() {
                continue;
            }
            dom_best.fill(None);
            scored_buf.clear();
            for &p_idx in &s1_lists[s_idx] {
                let m_sl = m256_map[p_idx].as_ref().unwrap();
                let i1_sl = i1_256_map[p_idx].as_ref().unwrap();
                let sc = span_dot(m_sl, i1_sl, p_idx, sp) * inv;
                let dom = self.phrase_domain[p_idx] as usize;
                if dom < self.num_domains && dom_best[dom].map_or(true, |(_, bs)| sc > bs) {
                    dom_best[dom] = Some((p_idx, sc));
                }
                scored_buf.push((p_idx, sc));
            }
            let mut dom_reps: Vec<(usize, f32)> = dom_best.iter().filter_map(|&x| x).collect();
            dom_reps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored_buf.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            seen_idx.clear();
            let sel = &mut s2_lists[s_idx];
            for &(p_idx, _) in &dom_reps[..(k2 / 3).max(1).min(dom_reps.len())] {
                if seen_idx.insert(p_idx) {
                    sel.push(p_idx);
                    need_q8[p_idx] = true;
                    let dom = self.phrase_domain[p_idx] as usize;
                    if self.domain_has_prejudice[dom] {
                        surviving_dom_prej[dom] = true;
                    }
                }
            }
            for &(p_idx, _) in &scored_buf {
                if sel.len() >= k2 {
                    break;
                }
                if seen_idx.insert(p_idx) {
                    sel.push(p_idx);
                    need_q8[p_idx] = true;
                    let dom = self.phrase_domain[p_idx] as usize;
                    if self.domain_has_prejudice[dom] {
                        surviving_dom_prej[dom] = true;
                    }
                }
            }
        }

        // Compute 256d LVQ-4 token dots for surviving domains' prejudice phrases & select top-2 per span
        for dom in 0..self.num_domains {
            if !surviving_dom_prej[dom] {
                continue;
            }
            for &p_idx in &self.domain_prej_indices[dom] {
                if m256_map[p_idx].is_some() {
                    continue;
                }
                let row = &self.full256_lvq4[p_idx * LVQ4_FULL_BYTES..(p_idx + 1) * LVQ4_FULL_BYTES];
                let mut m_v = vec![0.0f32; n_words];
                let mut i1_v = vec![0.0f32; n_words + 1];
                let mut acc = 0.0f64;
                for t in 0..n_words {
                    let d = dot_lvq4(row, &q256_toks[t]);
                    m_v[t] = d;
                    acc += d as f64;
                    i1_v[t + 1] = acc as f32;
                }
                m256_map[p_idx] = Some(m_v);
                i1_256_map[p_idx] = Some(i1_v);
            }
        }

        let mut span_prej_cands: Vec<Vec<(usize, Vec<usize>)>> = vec![Vec::new(); spans.len()];
        for (s_idx, sp) in spans.iter().enumerate() {
            let inv = inv_norms[s_idx];
            if inv == 0.0 || s2_lists[s_idx].is_empty() {
                continue;
            }
            let mut dom_done = vec![false; self.num_domains];
            for &b_idx in &s2_lists[s_idx] {
                let dom = self.phrase_domain[b_idx] as usize;
                if dom_done[dom] || !self.domain_has_prejudice[dom] {
                    continue;
                }
                dom_done[dom] = true;
                let mut best_p = (usize::MAX, f32::NEG_INFINITY);
                let mut second_p = (usize::MAX, f32::NEG_INFINITY);
                for &p_idx in &self.domain_prej_indices[dom] {
                    let m_sl = m256_map[p_idx].as_ref().unwrap();
                    let i1_sl = i1_256_map[p_idx].as_ref().unwrap();
                    let sc = span_dot(m_sl, i1_sl, p_idx, sp) * inv;
                    if sc > best_p.1 {
                        second_p = best_p;
                        best_p = (p_idx, sc);
                    } else if sc > second_p.1 {
                        second_p = (p_idx, sc);
                    }
                }
                let mut top2 = Vec::with_capacity(2);
                for cand in [best_p.0, second_p.0] {
                    if cand != usize::MAX {
                        need_q8[cand] = true;
                        top2.push(cand);
                    }
                }
                span_prej_cands[s_idx].push((dom, top2));
            }
        }

        // Stage 3: Exact 256d Q8_0 token dots ONLY for needed surviving phrases
        const Q8_ROW_BYTES: usize = (LVQ4_DIM / 32) * 34;
        let q8_slice = self.exact256_q8_0.as_slice();
        let mut mq8_map: Vec<Option<Vec<f32>>> = vec![None; self.num_phrases];
        let mut i1_q8_map: Vec<Option<Vec<f32>>> = vec![None; self.num_phrases];
        for p_idx in 0..self.num_phrases {
            if !need_q8[p_idx] {
                continue;
            }
            let row = &q8_slice[p_idx * Q8_ROW_BYTES..(p_idx + 1) * Q8_ROW_BYTES];
            let w = self.phrase_weight[p_idx];
            let mut m_v = vec![0.0f32; n_words];
            let mut i1_v = vec![0.0f32; n_words + 1];
            let mut acc = 0.0f64;
            for t in 0..n_words {
                let tok = &tokens_sif[t * LVQ4_DIM..(t + 1) * LVQ4_DIM];
                let d = dot_q8_0_f32_simd(row, tok) * w;
                m_v[t] = d;
                acc += d as f64;
                i1_v[t + 1] = acc as f32;
            }
            mq8_map[p_idx] = Some(m_v);
            i1_q8_map[p_idx] = Some(i1_v);
        }

        let span_word_count = |sp: &SpanSpec| -> usize {
            match sp {
                SpanSpec::Contiguous { start, end } => end.saturating_sub(*start),
                SpanSpec::DiscontinuousPair { .. } => 2,
                SpanSpec::ContiguousPlusHead { start, end, .. } => end.saturating_sub(*start) + 1,
                SpanSpec::Indices(idxs) => idxs.len(),
            }
        };

        let mut results = vec![Vec::new(); spans.len()];
        let mut dom_raw_bias = vec![f32::NEG_INFINITY; self.num_domains];
        let mut dom_raw_prej = vec![0.0f32; self.num_domains];
        let mut dom_seen = vec![false; self.num_domains];

        for (s_idx, sp) in spans.iter().enumerate() {
            let inv = inv_norms[s_idx];
            if inv == 0.0 || s2_lists[s_idx].is_empty() {
                continue;
            }
            let span_len = span_word_count(sp).max(1);
            let mut surv_doms = Vec::new();
            for &p_idx in &s2_lists[s_idx] {
                let dom = self.phrase_domain[p_idx] as usize;
                let m_sl = mq8_map[p_idx].as_ref().unwrap();
                let i1_sl = i1_q8_map[p_idx].as_ref().unwrap();
                let sc = span_dot(m_sl, i1_sl, p_idx, sp) * inv;
                if !dom_seen[dom] {
                    dom_seen[dom] = true;
                    dom_raw_bias[dom] = sc;
                    dom_raw_prej[dom] = 0.0;
                    surv_doms.push(dom);
                } else if sc > dom_raw_bias[dom] {
                    dom_raw_bias[dom] = sc;
                }
            }
            for &(dom, ref cands) in &span_prej_cands[s_idx] {
                let mut mp = f32::NEG_INFINITY;
                for &p_idx in cands {
                    let m_sl = mq8_map[p_idx].as_ref().unwrap();
                    let i1_sl = i1_q8_map[p_idx].as_ref().unwrap();
                    let sc = span_dot(m_sl, i1_sl, p_idx, sp) * inv;
                    if sc > mp {
                        mp = sc;
                    }
                }
                if mp.is_finite() {
                    dom_raw_prej[dom] = mp;
                }
            }

            let mut out = Vec::with_capacity(surv_doms.len());
            for dom in surv_doms {
                let rb = dom_raw_bias[dom];
                let rp = dom_raw_prej[dom];
                let qb = self.qb_affine_score(dom, rb, rp, span_len);
                out.push((dom as u32, qb, rb, rp));
                dom_seen[dom] = false;
                dom_raw_bias[dom] = f32::NEG_INFINITY;
                dom_raw_prej[dom] = 0.0;
            }
            out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            results[s_idx] = out;
        }

        results
    }

    /// Evaluates discriminative (non-shared) bias max-pool scores between two sibling domains
    /// (`dom_a`, `dom_b`) using exact `256d Q8_0` blocks.
    ///
    /// Callers MUST guard invocation with `field_name_contains(dom_a, dom_b)`.
    pub fn discriminative_sibling_q8_verdict(
        &self,
        query_256: &[f32],
        dom_a: usize,
        dom_b: usize,
    ) -> Option<(f32, f32)> {
        if dom_a >= self.num_domains || dom_b >= self.num_domains || dom_a == dom_b {
            return None;
        }
        const Q8_ROW_BYTES: usize = (LVQ4_DIM / 32) * 34;
        let q_unit = pad_and_unit_256(query_256);
        let q8_slice = self.exact256_q8_0.as_slice();

        let extract_bias = |dom: usize| -> Vec<Vec<f32>> {
            let mut out = Vec::new();
            for p_idx in 0..self.num_phrases {
                if !self.phrase_is_prejudice[p_idx] && (self.phrase_domain[p_idx] as usize) == dom {
                    let row = &q8_slice[p_idx * Q8_ROW_BYTES..(p_idx + 1) * Q8_ROW_BYTES];
                    let mut buf = vec![0.0f32; LVQ4_DIM];
                    dequant_row(GgmlType::Q8_0, row, &mut buf);
                    out.push(pad_and_unit_256(&buf).to_vec());
                }
            }
            out
        };

        let bank_a = extract_bias(dom_a);
        let bank_b = extract_bias(dom_b);
        if bank_a.is_empty() || bank_b.is_empty() {
            return None;
        }

        let cos = |u: &[f32], v: &[f32]| -> f32 {
            u.iter().zip(v.iter()).map(|(&x, &y)| x * y).sum::<f32>()
        };
        let cohesion = |bank: &[Vec<f32>]| -> f32 {
            if bank.len() < 2 {
                return 0.85;
            }
            let (mut sum, mut cnt) = (0.0f64, 0usize);
            for i in 0..bank.len() {
                for j in (i + 1)..bank.len() {
                    sum += cos(&bank[i], &bank[j]) as f64;
                    cnt += 1;
                }
            }
            if cnt == 0 { 0.85 } else { (sum / (cnt as f64)) as f32 }
        };

        let coh_a = cohesion(&bank_a);
        let coh_b = cohesion(&bank_b);
        let disc_a: Vec<&Vec<f32>> = bank_a
            .iter()
            .filter(|va| bank_b.iter().map(|vb| cos(va, vb)).fold(f32::NEG_INFINITY, f32::max) < coh_a)
            .collect();
        let disc_b: Vec<&Vec<f32>> = bank_b
            .iter()
            .filter(|vb| bank_a.iter().map(|va| cos(va, vb)).fold(f32::NEG_INFINITY, f32::max) < coh_b)
            .collect();
        if disc_a.is_empty()
            || disc_b.is_empty()
            || (disc_a.len() == bank_a.len() && disc_b.len() == bank_b.len())
        {
            return None;
        }
        let sa = disc_a
            .iter()
            .map(|v| cos(&q_unit, v))
            .fold(f32::NEG_INFINITY, f32::max);
        let sb = disc_b
            .iter()
            .map(|v| cos(&q_unit, v))
            .fold(f32::NEG_INFINITY, f32::max);
        Some((sa, sb))
    }

    /// Exact full-scan 256d `Q8_0` baseline (for accuracy parity testing and fallback).
    pub fn score_query_exact_q8(&self, query_256: &[f32], span_len: usize) -> Vec<(u32, f32, f32, f32)> {
        if self.num_phrases == 0 || self.num_domains == 0 || query_256.is_empty() {
            return Vec::new();
        }
        const Q8_ROW_BYTES: usize = (LVQ4_DIM / 32) * 34;
        let q_unit = pad_and_unit_256(query_256);
        let q8_slice = self.exact256_q8_0.as_slice();
        let mut raw_bias = vec![f32::NEG_INFINITY; self.num_domains];
        let mut raw_prej = vec![f32::NEG_INFINITY; self.num_domains];
        let mut has_bias = vec![false; self.num_domains];

        for p_idx in 0..self.num_phrases {
            let row = &q8_slice[p_idx * Q8_ROW_BYTES..(p_idx + 1) * Q8_ROW_BYTES];
            let s = dot_q8_0_f32_simd(row, &q_unit) * self.phrase_weight[p_idx];
            let dom = self.phrase_domain[p_idx] as usize;
            if self.phrase_is_prejudice[p_idx] {
                if s > raw_prej[dom] {
                    raw_prej[dom] = s;
                }
            } else {
                has_bias[dom] = true;
                if s > raw_bias[dom] {
                    raw_bias[dom] = s;
                }
            }
        }

        let mut out = Vec::with_capacity(self.num_domains);
        for dom in 0..self.num_domains {
            if !has_bias[dom] {
                continue;
            }
            let rb = raw_bias[dom];
            let rp = if self.domain_has_prejudice[dom] && raw_prej[dom].is_finite() {
                raw_prej[dom]
            } else {
                0.0
            };
            let qb = self.qb_affine_score(dom, rb, rp, span_len);
            out.push((dom as u32, qb, rb, rp));
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lvq4::generate_isotropic_probes;

    fn normalize(v: &mut [f32]) {
        let n = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if n > 1e-12 {
            for x in v.iter_mut() {
                *x = ((*x as f64) / n) as f32;
            }
        }
    }

    #[test]
    fn prefix_cs_bound_has_zero_false_negatives_over_1000_pairs() {
        let vecs = generate_isotropic_probes(64, 768, 2026);
        let bounds: Vec<PrefixCsBound> = vecs
            .iter()
            .map(|v| PrefixCsBound::from_unit_vec(v, 64))
            .collect();

        // Include highly correlated pairs too
        let mut pairs_checked = 0usize;
        for i in 0..vecs.len() {
            for j in (i + 1)..vecs.len() {
                if pairs_checked >= 1000 {
                    break;
                }
                let exact: f64 = vecs[i]
                    .iter()
                    .zip(vecs[j].iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let ub = PrefixCsBound::cauchy_schwarz_upper_bound(&bounds[i], &bounds[j]);
                assert!(
                    (ub as f64) >= exact - 1e-6,
                    "CS bound violation at ({i}, {j}): ub={ub} < exact={exact}"
                );
                pairs_checked += 1;
            }
        }
        assert_eq!(pairs_checked, 1000);
    }

    #[test]
    fn conservative_mrl_funnel_matches_q8_on_correlated_sibling_domains() {
        // Construct 40 domains with correlated 0.94 sibling cluster pairs (simulating reference_awb vs reference_master_awb)
        let anchors = generate_isotropic_probes(40, LVQ4_DIM, 31415);
        let noise_pool = generate_isotropic_probes(40 * 24, LVQ4_DIM, 27182);
        let mut domains = Vec::with_capacity(40);
        let mut noise_cursor = 0usize;

        for d in 0..40 {
            let base = if d % 2 == 1 {
                // High correlation (0.94) sibling domain of d-1
                let mut sib = vec![0.0f32; LVQ4_DIM];
                for k in 0..LVQ4_DIM {
                    sib[k] = 0.94 * anchors[d - 1][k] + 0.341 * anchors[d][k];
                }
                normalize(&mut sib);
                sib
            } else {
                anchors[d].clone()
            };

            let mut bias = Vec::with_capacity(20);
            for _ in 0..20 {
                let mut v = vec![0.0f32; LVQ4_DIM];
                let n = &noise_pool[noise_cursor];
                noise_cursor += 1;
                for k in 0..LVQ4_DIM {
                    v[k] = 0.94 * base[k] + 0.34 * n[k];
                }
                normalize(&mut v);
                bias.push((v, 1.0));
            }
            let mut prejudice = Vec::with_capacity(4);
            for _ in 0..4 {
                prejudice.push(noise_pool[noise_cursor % noise_pool.len()].clone());
                noise_cursor += 1;
            }
            domains.push(DomainPhraseSpec { bias, prejudice });
        }

        let bank = ConservativeMrlLvqBank::from_domain_phrases(&domains).unwrap();
        let queries = generate_isotropic_probes(200, LVQ4_DIM, 9999);
        let mut exact_matches = 0usize;
        for (qi, q_base) in queries.iter().enumerate() {
            // Query near a domain center
            let target = &anchors[qi % 40];
            let mut q = vec![0.0f32; LVQ4_DIM];
            for k in 0..LVQ4_DIM {
                q[k] = 0.85 * target[k] + 0.15 * q_base[k];
            }
            normalize(&mut q);

            let funnel = bank.score_query_funnel(&q, 128, 24, 3);
            let exact = bank.score_query_exact_q8(&q, 3);
            if funnel[0].0 == exact[0].0 {
                exact_matches += 1;
            }
        }
        assert_eq!(exact_matches, 200, "Funnel top-1 must match 256d Q8_0 100.00%");

        // Hot-reload variant check
        let hot = ConservativeMrlLvqBank::from_domain_phrases_hot_reload(&domains).unwrap();
        assert_eq!(hot.num_domains, 40);
    }
}
