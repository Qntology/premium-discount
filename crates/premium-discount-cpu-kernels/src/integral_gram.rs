//! Integral Gram (1D/2D prefix-sum) and register-tiled online MaxSim kernels (`FLASH-MAXSIM` /
//! `TileMaxSim` pattern).
//!
//! Eliminates redundant per-span vector pooling and `[S, P]` similarity matrix materialization
//! by factorizing linear span pooling (`u = sum x_t`) into:
//! 1. An `L x L` token self-Gram matrix `G` with 1D/2D prefix sums (`G1`, `G2`) for `O(1)` exact
//!    span L2-norm recovery.
//! 2. An `L x tile_P` token-phrase GEMM tile + 1D prefix sums `I1` in L1 cache, updating domain
//!    running maxima (`max_bias`, `max_prej`) directly without writing an `[S, P]` DRAM matrix.

use crate::dot_f32_simd;

/// Span geometry supported by [`IntegralGram2D`] and [`TokenPhrasePrefix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpanSpec {
    /// Contiguous half-open word span `[start, end)`.
    Contiguous { start: usize, end: usize },
    /// Two-word discontinuous span `{a, b}` (`a != b`).
    DiscontinuousPair { a: usize, b: usize },
    /// Contiguous span `[start, end)` plus an external head word `head` (`head` outside `[start, end)`).
    ContiguousPlusHead { start: usize, end: usize, head: usize },
    /// Arbitrary deduplicated word indices.
    Indices(Vec<usize>),
}

/// Self-Gram `L x L` and its 1D/2D prefix tables for `O(1)` span norm evaluation.
#[derive(Debug, Clone)]
pub struct IntegralGram2D {
    pub l: usize,
    pub g: Vec<f32>,
    pub g1: Vec<f32>,
    pub g2: Vec<f32>,
}

impl IntegralGram2D {
    /// Builds `G = X X^T` (`[l, l]`), column prefix `G1` (`[l + 1, l]`), and 2D integral `G2` (`[l + 1, l + 1]`).
    pub fn from_tokens(tokens: &[f32], l: usize, d: usize) -> Self {
        if l == 0 || d == 0 {
            return Self {
                l,
                g: Vec::new(),
                g1: vec![0.0; l],
                g2: vec![0.0; (l + 1) * (l + 1)],
            };
        }
        assert!(tokens.len() >= l * d, "tokens buffer smaller than l * d");
        let mut g = vec![0.0f32; l * l];
        for i in 0..l {
            let xi = &tokens[i * d..(i + 1) * d];
            for j in i..l {
                let xj = &tokens[j * d..(j + 1) * d];
                let dot = dot_f32_simd(xi, xj);
                g[i * l + j] = dot;
                g[j * l + i] = dot;
            }
        }

        let mut g1 = vec![0.0f32; (l + 1) * l];
        for h in 0..l {
            let mut acc = 0.0f64;
            for t in 0..l {
                acc += g[t * l + h] as f64;
                g1[(t + 1) * l + h] = acc as f32;
            }
        }

        let stride = l + 1;
        let mut g2 = vec![0.0f32; stride * stride];
        let mut g2_f64 = vec![0.0f64; stride * stride];
        for r in 1..=l {
            let mut row_sum = 0.0f64;
            for c in 1..=l {
                row_sum += g[(r - 1) * l + (c - 1)] as f64;
                let v = g2_f64[(r - 1) * stride + c] + row_sum;
                g2_f64[r * stride + c] = v;
                g2[r * stride + c] = v as f32;
            }
        }

        Self { l, g, g1, g2 }
    }

    /// Exact squared L2 norm `||sum_{t=a}^{b-1} x_t||_2^2` in `O(1)`.
    #[inline]
    pub fn span_norm_sq(&self, a: usize, b: usize) -> f32 {
        if a >= b || b > self.l || self.l == 0 {
            return 0.0;
        }
        let s = self.l + 1;
        let v = self.g2[b * s + b] - self.g2[a * s + b] - self.g2[b * s + a] + self.g2[a * s + a];
        v.max(0.0)
    }

    /// Returns `1 / ||sum_{t=a}^{b-1} x_t||_2` (or `0.0` if near-zero).
    #[inline]
    pub fn span_inv_norm(&self, a: usize, b: usize) -> f32 {
        let nsq = self.span_norm_sq(a, b);
        if nsq > 1e-12 {
            1.0 / nsq.sqrt()
        } else {
            0.0
        }
    }

    /// Returns `1 / ||x_i + x_j||_2` in `O(1)`.
    #[inline]
    pub fn discontinuous_pair_inv_norm(&self, i: usize, j: usize) -> f32 {
        if i >= self.l || j >= self.l || self.l == 0 {
            return 0.0;
        }
        let nsq = if i == j {
            self.g[i * self.l + i]
        } else {
            self.g[i * self.l + i] + self.g[j * self.l + j] + 2.0 * self.g[i * self.l + j]
        };
        if nsq > 1e-12 {
            1.0 / nsq.sqrt()
        } else {
            0.0
        }
    }

    /// Returns `1 / ||(sum_{t=a}^{b-1} x_t) + x_h||_2` in `O(1)` (`h` outside `[a, b)`).
    #[inline]
    pub fn span_with_head_inv_norm(&self, a: usize, b: usize, h: usize) -> f32 {
        if h >= self.l {
            return self.span_inv_norm(a, b);
        }
        if a <= h && h < b {
            return self.span_inv_norm(a, b);
        }
        let span_sq = self.span_norm_sq(a, b);
        let cross = if a < b && b <= self.l {
            self.g1[b * self.l + h] - self.g1[a * self.l + h]
        } else {
            0.0
        };
        let nsq = (span_sq + self.g[h * self.l + h] + 2.0 * cross).max(0.0);
        if nsq > 1e-12 {
            1.0 / nsq.sqrt()
        } else {
            0.0
        }
    }

    /// Returns `1 / ||sum_{t in indices} x_t||_2`.
    pub fn subset_inv_norm(&self, indices: &[usize]) -> f32 {
        if indices.is_empty() || self.l == 0 {
            return 0.0;
        }
        let mut nsq = 0.0f64;
        for &i in indices {
            if i >= self.l {
                continue;
            }
            for &j in indices {
                if j >= self.l {
                    continue;
                }
                nsq += self.g[i * self.l + j] as f64;
            }
        }
        if nsq > 1e-12 {
            (1.0 / nsq.sqrt()) as f32
        } else {
            0.0
        }
    }

    /// Inverse L2 norm for any [`SpanSpec`].
    #[inline]
    pub fn spec_inv_norm(&self, spec: &SpanSpec) -> f32 {
        match spec {
            SpanSpec::Contiguous { start, end } => self.span_inv_norm(*start, *end),
            SpanSpec::DiscontinuousPair { a, b } => self.discontinuous_pair_inv_norm(*a, *b),
            SpanSpec::ContiguousPlusHead { start, end, head } => {
                self.span_with_head_inv_norm(*start, *end, *head)
            }
            SpanSpec::Indices(idxs) => self.subset_inv_norm(idxs),
        }
    }
}

/// Token-phrase inner-product table `M` (`[l, p]`) and its 1D vertical prefix sum `I1` (`[l + 1, p]`).
#[derive(Debug, Clone)]
pub struct TokenPhrasePrefix {
    pub l: usize,
    pub p: usize,
    pub m: Vec<f32>,
    pub i1: Vec<f32>,
}

impl TokenPhrasePrefix {
    /// Computes `M = X_tokens * E_phrases^T` and prefix sums `I1` once across all `L` tokens.
    pub fn compute(tokens: &[f32], l: usize, d: usize, phrases: &[f32], p: usize) -> Self {
        if l == 0 || p == 0 || d == 0 {
            return Self {
                l,
                p,
                m: vec![0.0; l * p],
                i1: vec![0.0; (l + 1) * p],
            };
        }
        assert!(tokens.len() >= l * d, "tokens buffer smaller than l * d");
        assert!(phrases.len() >= p * d, "phrases buffer smaller than p * d");

        let mut m = vec![0.0f32; l * p];
        for t in 0..l {
            let xt = &tokens[t * d..(t + 1) * d];
            let row = &mut m[t * p..(t + 1) * p];
            for j in 0..p {
                let ej = &phrases[j * d..(j + 1) * d];
                row[j] = dot_f32_simd(xt, ej);
            }
        }

        let mut i1 = vec![0.0f32; (l + 1) * p];
        for t in 0..l {
            let src = &m[t * p..(t + 1) * p];
            let prev = t * p;
            let curr = (t + 1) * p;
            for j in 0..p {
                i1[curr + j] = i1[prev + j] + src[j];
            }
        }

        Self { l, p, m, i1 }
    }

    /// Evaluates exact cosine similarity `<u_span, e_phrase> / ||u_span||_2` in `O(1)` for contiguous/paired spans.
    #[inline]
    pub fn span_cosine(&self, gram: &IntegralGram2D, span: &SpanSpec, phrase_idx: usize) -> f32 {
        if phrase_idx >= self.p {
            return 0.0;
        }
        let inv = gram.spec_inv_norm(span);
        if inv == 0.0 {
            return 0.0;
        }
        let dot = span_dot_from_tables(&self.m, &self.i1, self.l, self.p, span, phrase_idx);
        dot * inv
    }
}

#[inline]
fn span_dot_from_tables(
    m: &[f32],
    i1: &[f32],
    l: usize,
    stride: usize,
    span: &SpanSpec,
    col: usize,
) -> f32 {
    match span {
        SpanSpec::Contiguous { start, end } => {
            if *start >= *end || *end > l {
                0.0
            } else {
                i1[(*end) * stride + col] - i1[(*start) * stride + col]
            }
        }
        SpanSpec::DiscontinuousPair { a, b } => {
            if *a >= l || *b >= l {
                0.0
            } else if *a == *b {
                m[(*a) * stride + col]
            } else {
                m[(*a) * stride + col] + m[(*b) * stride + col]
            }
        }
        SpanSpec::ContiguousPlusHead { start, end, head } => {
            let base = if *start < *end && *end <= l {
                i1[(*end) * stride + col] - i1[(*start) * stride + col]
            } else {
                0.0
            };
            if *head < l && !(*start <= *head && *head < *end) {
                base + m[(*head) * stride + col]
            } else {
                base
            }
        }
        SpanSpec::Indices(idxs) => {
            let mut s = 0.0f32;
            for &t in idxs {
                if t < l {
                    s += m[t * stride + col];
                }
            }
            s
        }
    }
}

/// Cache-tiled online domain MaxSim (`FLASH-MAXSIM` / `TileMaxSim` pattern) over `[S, num_domains]`.
///
/// Materializes NO `[S, P]` phrase-score matrix. Processes phrases in L1-resident tiles of `TILE_P = 64`
/// and returns `(max_bias, max_prej)` flattened row-major `[spans.len() * num_domains]`.
/// Domains without bias or prejudice phrases retain `0.0` if unpopulated.
pub fn tiled_span_domain_maxsim(
    tokens: &[f32],
    l: usize,
    d: usize,
    spans: &[SpanSpec],
    phrases_unit: &[f32],
    phrase_domain: &[u32],
    phrase_is_prej: &[bool],
    phrase_weight: &[f32],
    num_domains: usize,
) -> (Vec<f32>, Vec<f32>) {
    let s_cnt = spans.len();
    let total_out = s_cnt * num_domains;
    if s_cnt == 0 || num_domains == 0 || l == 0 || d == 0 || phrases_unit.is_empty() {
        return (vec![0.0; total_out], vec![0.0; total_out]);
    }
    let p_total = phrase_domain
        .len()
        .min(phrase_is_prej.len())
        .min(phrase_weight.len())
        .min(phrases_unit.len() / d);

    let gram = IntegralGram2D::from_tokens(tokens, l, d);
    let inv_norms: Vec<f32> = spans.iter().map(|sp| gram.spec_inv_norm(sp)).collect();

    let mut has_bias_dom = vec![false; num_domains];
    let mut has_prej_dom = vec![false; num_domains];
    for p_idx in 0..p_total {
        let dom = phrase_domain[p_idx] as usize;
        if dom >= num_domains {
            continue;
        }
        if phrase_is_prej[p_idx] {
            has_prej_dom[dom] = true;
        } else {
            has_bias_dom[dom] = true;
        }
    }

    let mut max_bias = vec![f32::NEG_INFINITY; total_out];
    let mut max_prej = vec![f32::NEG_INFINITY; total_out];

    const TILE_P: usize = 64;
    let mut tile_m = vec![0.0f32; l * TILE_P];
    let mut tile_i1 = vec![0.0f32; (l + 1) * TILE_P];

    let mut p0 = 0usize;
    while p0 < p_total {
        let w = TILE_P.min(p_total - p0);

        for t in 0..l {
            let xt = &tokens[t * d..(t + 1) * d];
            let m_row = &mut tile_m[t * w..(t + 1) * w];
            for lp in 0..w {
                let p_idx = p0 + lp;
                let ep = &phrases_unit[p_idx * d..(p_idx + 1) * d];
                m_row[lp] = dot_f32_simd(xt, ep);
            }
        }

        tile_i1[..w].fill(0.0);
        for t in 0..l {
            let src = &tile_m[t * w..(t + 1) * w];
            let prev = t * w;
            let curr = (t + 1) * w;
            for lp in 0..w {
                tile_i1[curr + lp] = tile_i1[prev + lp] + src[lp];
            }
        }

        for (s_idx, span) in spans.iter().enumerate() {
            let inv = inv_norms[s_idx];
            if inv == 0.0 {
                continue;
            }
            let row_off = s_idx * num_domains;
            for lp in 0..w {
                let p_idx = p0 + lp;
                let dom = phrase_domain[p_idx] as usize;
                if dom >= num_domains {
                    continue;
                }
                let dot = span_dot_from_tables(&tile_m, &tile_i1, l, w, span, lp);
                let val = (dot * inv) * phrase_weight[p_idx];
                if phrase_is_prej[p_idx] {
                    if val > max_prej[row_off + dom] {
                        max_prej[row_off + dom] = val;
                    }
                } else if val > max_bias[row_off + dom] {
                    max_bias[row_off + dom] = val;
                }
            }
        }

        p0 += w;
    }

    for s_idx in 0..s_cnt {
        let row_off = s_idx * num_domains;
        for dom in 0..num_domains {
            if !has_bias_dom[dom] || max_bias[row_off + dom] == f32::NEG_INFINITY {
                max_bias[row_off + dom] = 0.0;
            }
            if !has_prej_dom[dom] || max_prej[row_off + dom] == f32::NEG_INFINITY {
                max_prej[row_off + dom] = 0.0;
            }
        }
    }

    (max_bias, max_prej)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5
            })
            .collect()
    }

    fn normalize(v: &mut [f32]) {
        let n = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if n > 1e-12 {
            for x in v.iter_mut() {
                *x = ((*x as f64) / n) as f32;
            }
        }
    }

    #[test]
    fn integral_gram_and_tiled_maxsim_match_naive_pooling_within_1e6() {
        let l = 16usize;
        let d = 256usize;
        let p = 180usize;
        let num_domains = 12usize;
        let tokens = det_vec(l * d, 42);
        let mut phrases = det_vec(p * d, 99);
        for j in 0..p {
            normalize(&mut phrases[j * d..(j + 1) * d]);
        }
        let phrase_domain: Vec<u32> = (0..p).map(|j| (j % num_domains) as u32).collect();
        let phrase_is_prej: Vec<bool> = (0..p).map(|j| (j / num_domains) % 3 == 2).collect();
        let phrase_weight: Vec<f32> = (0..p).map(|j| if j % 5 == 0 { 0.92 } else { 1.0 }).collect();

        let mut spans = Vec::new();
        for a in 0..l {
            for w in 1..=6 {
                if a + w <= l {
                    spans.push(SpanSpec::Contiguous { start: a, end: a + w });
                }
            }
        }
        spans.push(SpanSpec::DiscontinuousPair { a: 1, b: 12 });
        spans.push(SpanSpec::ContiguousPlusHead { start: 2, end: 5, head: 14 });
        spans.push(SpanSpec::Indices(vec![0, 4, 9, 15]));

        let (tiled_b, tiled_p) = tiled_span_domain_maxsim(
            &tokens,
            l,
            d,
            &spans,
            &phrases,
            &phrase_domain,
            &phrase_is_prej,
            &phrase_weight,
            num_domains,
        );

        let gram = IntegralGram2D::from_tokens(&tokens, l, d);
        let prefix = TokenPhrasePrefix::compute(&tokens, l, d, &phrases, p);

        let mut max_err = 0.0f32;
        for (s_idx, sp) in spans.iter().enumerate() {
            let mut pooled = vec![0.0f64; d];
            match sp {
                SpanSpec::Contiguous { start, end } => {
                    for t in *start..*end {
                        for k in 0..d {
                            pooled[k] += tokens[t * d + k] as f64;
                        }
                    }
                }
                SpanSpec::DiscontinuousPair { a, b } => {
                    for k in 0..d {
                        pooled[k] += tokens[*a * d + k] as f64 + tokens[*b * d + k] as f64;
                    }
                }
                SpanSpec::ContiguousPlusHead { start, end, head } => {
                    for t in *start..*end {
                        for k in 0..d {
                            pooled[k] += tokens[t * d + k] as f64;
                        }
                    }
                    for k in 0..d {
                        pooled[k] += tokens[*head * d + k] as f64;
                    }
                }
                SpanSpec::Indices(idxs) => {
                    for &t in idxs {
                        for k in 0..d {
                            pooled[k] += tokens[t * d + k] as f64;
                        }
                    }
                }
            }
            let norm = pooled.iter().map(|&x| x * x).sum::<f64>().sqrt();
            let mut want_b = vec![f32::NEG_INFINITY; num_domains];
            let mut want_p = vec![f32::NEG_INFINITY; num_domains];
            for j in 0..p {
                let mut dot = 0.0f64;
                for k in 0..d {
                    dot += pooled[k] * (phrases[j * d + k] as f64);
                }
                let cos = (dot / norm) as f32;
                max_err = max_err.max((prefix.span_cosine(&gram, sp, j) - cos).abs());
                let val = cos * phrase_weight[j];
                let dom = phrase_domain[j] as usize;
                if phrase_is_prej[j] {
                    want_p[dom] = want_p[dom].max(val);
                } else {
                    want_b[dom] = want_b[dom].max(val);
                }
            }
            for dom in 0..num_domains {
                max_err = max_err.max((tiled_b[s_idx * num_domains + dom] - want_b[dom]).abs());
                max_err = max_err.max((tiled_p[s_idx * num_domains + dom] - want_p[dom]).abs());
            }
        }
        assert!(max_err < 1e-6, "max_err={max_err}");
    }
}
