//! Ranking metrics, character error rate, deterministic SplitMix64 paired bootstrap CIs,
//! effective decode timing without double multiplication, and E3 / non-reversal gates.

use std::collections::{BTreeMap, HashSet};

/// Metric optimization direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Polarity {
    HigherIsBetter,
    LowerIsBetter,
}

/// Multi-level equivalence certification tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EquivalenceTier {
    E0,
    E1,
    PartialE2,
    FullE2,
    E3,
}

/// Gate exit codes matching CI scripts: 0 pass, 1 regression, 2 audit error.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GateExit {
    Pass = 0,
    Regressed = 1,
    AuditError = 2,
}

impl GateExit {
    pub const fn code(self) -> i32 {
        self as i32
    }
}

/// Mean Reciprocal Rank for one query (`0.0` if no relevant key appears).
pub fn mrr(ranked: &[&str], relevant: &[&str]) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let rel: HashSet<&str> = relevant.iter().copied().collect();
    for (idx, &k) in ranked.iter().enumerate() {
        if rel.contains(k) {
            return 1.0 / (idx as f64 + 1.0);
        }
    }
    0.0
}

/// Recall@k computed identically to `score_search.py`: `hits_in_top_k / min(k, unique_relevant)`.
pub fn recall_at_k(ranked: &[&str], relevant: &[&str], k: usize) -> f64 {
    if k == 0 || relevant.is_empty() {
        return 0.0;
    }
    let rel: HashSet<&str> = relevant.iter().copied().collect();
    let denom = k.min(rel.len()).max(1);
    let hits: HashSet<&str> = ranked.iter().take(k).copied().filter(|x| rel.contains(x)).collect();
    hits.len() as f64 / denom as f64
}

/// Normalized Discounted Cumulative Gain @ k (`1 / log2(rank + 2)`).
pub fn ndcg_at_k(ranked: &[&str], relevant: &[&str], k: usize) -> f64 {
    if k == 0 || relevant.is_empty() {
        return 0.0;
    }
    let rel: HashSet<&str> = relevant.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut dcg = 0.0;
    for (i, &item) in ranked.iter().take(k).enumerate() {
        if rel.contains(item) && seen.insert(item) {
            dcg += 1.0 / ((i + 2) as f64).log2();
        }
    }
    let ideal_len = k.min(rel.len());
    let ideal: f64 = (0..ideal_len).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
    if ideal > 0.0 {
        dcg / ideal
    } else {
        0.0
    }
}

/// Character-level error rate: Levenshtein edit distance divided by `max(reference_chars, 1)`.
pub fn cer_char_level(reference: &str, candidate: &str) -> f64 {
    let a: Vec<char> = reference.chars().collect();
    let b: Vec<char> = candidate.chars().collect();
    let denom = a.len().max(1) as f64;
    if a.is_empty() {
        return b.len() as f64;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()] as f64 / denom
}

/// Deterministic SplitMix64 PRNG so bootstrap intervals are bit-identical across OSes.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % (bound as u64)) as usize
    }
}

/// Paired bootstrap 95% empirical confidence interval `(ci_lo, ci_hi)` over `diffs = candidate - baseline`.
pub fn paired_bootstrap_ci95(diffs: &[f64], n_boot: usize, seed: u64) -> (f64, f64) {
    if diffs.is_empty() {
        return (0.0, 0.0);
    }
    let n = diffs.len();
    if n_boot == 0 {
        let m = diffs.iter().sum::<f64>() / n as f64;
        return (m, m);
    }
    let mut rng = SplitMix64::new(seed);
    let mut means = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut acc = 0.0;
        for _ in 0..n {
            acc += diffs[rng.next_usize(n)];
        }
        means.push(acc / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = ((n_boot as f64 * 0.025).floor() as usize).min(n_boot - 1);
    let hi_idx = ((n_boot as f64 * 0.975).floor() as usize).min(n_boot - 1);
    (means[lo_idx], means[hi_idx])
}

/// The criteria of one polarity-separated E3 slice (a language, a persona …)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct E3Criteria {
    pub polarity: Polarity,
    /// Paired bootstrap bound: `CI95_lo(d) >= -delta_max` (higher is better) or `CI95_hi(d) <= +delta_max` (lower is better)
    pub delta_max: f64,
    /// Absolute bound on the candidate's mean: `>= tau` (higher is better) or `<= tau` (lower is better); None = no bound
    pub tau: Option<f64>,
    /// Every subgroup's mean difference: `>= floor` (higher is better, e.g. -0.050) or `<= floor` (lower is better, e.g. +0.010)
    pub subgroup_floor: f64,
}

impl E3Criteria {
    /// Higher is better (completion, Recall@10, MRR, nDCG, shortcut win rate, tIoU), subgroup floor -0.050
    pub fn higher(delta_max: f64, tau_min: Option<f64>) -> E3Criteria {
        E3Criteria { polarity: Polarity::HigherIsBetter, delta_max, tau: tau_min, subgroup_floor: -0.050 }
    }

    /// Lower is better (CER, ECE, false fault penalty rate, RMSE), subgroup ceiling +0.010
    pub fn lower(delta_max: f64, tau_max: Option<f64>) -> E3Criteria {
        E3Criteria { polarity: Polarity::LowerIsBetter, delta_max, tau: tau_max, subgroup_floor: 0.010 }
    }
}

/// What [`check_e3_polarity_split`] measured
#[derive(Clone, Debug, PartialEq)]
pub struct E3Outcome {
    pub exit: GateExit,
    pub candidate_mean: f64,
    pub ci95: (f64, f64),
    /// The subgroup with the worst mean difference (lowest for higher-is-better, highest for lower-is-better)
    pub worst_subgroup: Option<(String, f64)>,
}

/// Polarity-separated E3 on one slice: the paired bootstrap bound of [`check_e3_non_inferiority`], the absolute bound on
/// the candidate mean and the bound on every subgroup's mean difference. `subgroups[i]` names the subgroup of pair `i`
/// (None = one group). Non-finite input or mismatched lengths are an audit error.
pub fn check_e3_polarity_split(
    baseline: &[f64],
    candidate: &[f64],
    subgroups: Option<&[&str]>,
    criteria: &E3Criteria,
    n_boot: usize,
    seed: u64,
) -> E3Outcome {
    let audit = |m: f64| E3Outcome { exit: GateExit::AuditError, candidate_mean: m, ci95: (0.0, 0.0), worst_subgroup: None };
    if baseline.is_empty()
        || baseline.len() != candidate.len()
        || subgroups.is_some_and(|g| g.len() != baseline.len())
        || baseline.iter().chain(candidate).any(|x| !x.is_finite())
        || !criteria.delta_max.is_finite()
        || criteria.delta_max < 0.0
        || criteria.tau.is_some_and(|t| !t.is_finite())
        || !criteria.subgroup_floor.is_finite()
    {
        return audit(f64::NAN);
    }
    let diffs: Vec<f64> = candidate.iter().zip(baseline).map(|(c, b)| c - b).collect();
    let candidate_mean = candidate.iter().sum::<f64>() / candidate.len() as f64;
    let ci95 = paired_bootstrap_ci95(&diffs, n_boot, seed);
    let higher = criteria.polarity == Polarity::HigherIsBetter;
    let ci_ok = if higher { ci95.0 >= -criteria.delta_max } else { ci95.1 <= criteria.delta_max };
    let tau_ok = criteria.tau.is_none_or(|t| if higher { candidate_mean >= t } else { candidate_mean <= t });
    let mut groups: std::collections::BTreeMap<&str, (f64, usize)> = std::collections::BTreeMap::new();
    for (i, d) in diffs.iter().enumerate() {
        let g = subgroups.map_or("", |s| s[i]);
        let e = groups.entry(g).or_insert((0.0, 0));
        e.0 += d;
        e.1 += 1;
    }
    let means = groups.into_iter().map(|(g, (sum, n))| (g.to_string(), sum / n as f64));
    let worst_subgroup = if higher { means.min_by(|a, b| a.1.total_cmp(&b.1)) } else { means.max_by(|a, b| a.1.total_cmp(&b.1)) };
    let sub_ok = worst_subgroup.as_ref().is_none_or(|(_, m)| if higher { *m >= criteria.subgroup_floor } else { *m <= criteria.subgroup_floor });
    let exit = if ci_ok && tau_ok && sub_ok { GateExit::Pass } else { GateExit::Regressed };
    E3Outcome { exit, candidate_mean, ci95, worst_subgroup }
}

/// Every slice must pass [`check_e3_polarity_split`] (slice `i` uses seed `seed + i`): one regressed slice fails the
/// whole gate even when every other slice improved; the first audit error wins.
pub fn check_e3_slices(slices: &[(&[f64], &[f64], Option<&[&str]>, E3Criteria)], n_boot: usize, seed: u64) -> GateExit {
    let mut exit = GateExit::Pass;
    for (i, (base, cand, groups, c)) in slices.iter().enumerate() {
        match check_e3_polarity_split(base, cand, *groups, c, n_boot, seed.wrapping_add(i as u64)).exit {
            GateExit::AuditError => return GateExit::AuditError,
            GateExit::Regressed => exit = GateExit::Regressed,
            GateExit::Pass => {}
        }
    }
    if slices.is_empty() {
        GateExit::AuditError
    } else {
        exit
    }
}

/// Effective decode ms per reference token `sum(decode_ms_1) / sum(n_gen_0)` without double-multiplying.
pub fn effective_ms_1(decode_ms_1: &[f64], n_gen_0: &[u64]) -> Result<f64, GateExit> {
    if decode_ms_1.is_empty() || decode_ms_1.len() != n_gen_0.len() {
        return Err(GateExit::AuditError);
    }
    let mut tot_ms = 0.0f64;
    let mut tot_tok = 0u64;
    for (&ms, &tok) in decode_ms_1.iter().zip(n_gen_0.iter()) {
        if !ms.is_finite() || ms < 0.0 {
            return Err(GateExit::AuditError);
        }
        tot_ms += ms;
        tot_tok = tot_tok.saturating_add(tok);
    }
    if tot_tok == 0 {
        return Err(GateExit::AuditError);
    }
    Ok(tot_ms / tot_tok as f64)
}

/// Checks paired E3 non-inferiority respecting [`Polarity`].
///
/// For [`Polarity::HigherIsBetter`], requires `ci_lo >= -delta_max`.
/// For [`Polarity::LowerIsBetter`], prevents sign inversion by requiring `ci_hi <= +delta_max`.
pub fn check_e3_non_inferiority(
    baseline: &[f64],
    candidate: &[f64],
    polarity: Polarity,
    delta_max: f64,
    n_boot: usize,
    seed: u64,
) -> GateExit {
    if baseline.is_empty() || baseline.len() != candidate.len() || !delta_max.is_finite() || delta_max < 0.0 {
        return GateExit::AuditError;
    }
    let mut diffs = Vec::with_capacity(baseline.len());
    for (&b, &c) in baseline.iter().zip(candidate.iter()) {
        if !b.is_finite() || !c.is_finite() {
            return GateExit::AuditError;
        }
        diffs.push(c - b);
    }
    let (ci_lo, ci_hi) = paired_bootstrap_ci95(&diffs, n_boot, seed);
    let ok = match polarity {
        Polarity::HigherIsBetter => ci_lo >= -delta_max,
        Polarity::LowerIsBetter => ci_hi <= delta_max,
    };
    if ok {
        GateExit::Pass
    } else {
        GateExit::Regressed
    }
}

/// Ensures candidate neither expands beyond `max_ratio` relative tolerance nor reverses polarity on mean.
pub fn check_expansion_and_non_reversal(
    baseline: &[f64],
    candidate: &[f64],
    polarity: Polarity,
    max_ratio: f64,
) -> GateExit {
    if baseline.is_empty() || baseline.len() != candidate.len() || !max_ratio.is_finite() || max_ratio < 0.0 {
        return GateExit::AuditError;
    }
    let mut sum_b = 0.0;
    let mut sum_c = 0.0;
    for (&b, &c) in baseline.iter().zip(candidate.iter()) {
        if !b.is_finite() || !c.is_finite() {
            return GateExit::AuditError;
        }
        sum_b += b;
        sum_c += c;
    }
    let mean_b = sum_b / baseline.len() as f64;
    let mean_c = sum_c / candidate.len() as f64;
    let scale = mean_b.abs().max(1e-12);
    let ok = match polarity {
        Polarity::HigherIsBetter => mean_c >= mean_b || ((mean_b - mean_c) / scale) <= max_ratio,
        Polarity::LowerIsBetter => mean_c <= mean_b || ((mean_c - mean_b) / scale) <= max_ratio,
    };
    if ok {
        GateExit::Pass
    } else {
        GateExit::Regressed
    }
}

/// Groups slice metrics in deterministic [`BTreeMap`] key order.
pub fn group_means(rows: &[(&str, f64)]) -> BTreeMap<String, f64> {
    let mut acc: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for &(k, v) in rows {
        if v.is_finite() {
            let e = acc.entry(k.to_string()).or_insert((0.0, 0));
            e.0 += v;
            e.1 += 1;
        }
    }
    acc.into_iter().map(|(k, (s, n))| (k, s / n.max(1) as f64)).collect()
}

/// Standard normal CDF approximation (Abramowitz & Stegun 7.1.26, error < 1.5e-7, `wasm32` clean).
fn norm_cdf(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_negative() { 0.0 } else { 1.0 };
    }
    let z = x / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.3275911 * z.abs());
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erf = 1.0 - poly * (-z * z).exp();
    let signed_erf = if z >= 0.0 { erf } else { -erf };
    0.5 * (1.0 + signed_erf)
}

/// Standard normal inverse CDF (Acklam rational approximation, error < 1.15e-9, `wasm32` clean).
fn norm_inv_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383577518672690e2,
        -3.066479806614716e1,
        2.506628277459239e0,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838e0,
        -2.549732539343734e0,
        4.374664141464968e0,
        2.938163982698783e0,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996e0,
        3.754408661907416e0,
    ];
    let p = p.clamp(1e-15, 1.0 - 1e-15);
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Paired Bias-Corrected and Accelerated (BCa) bootstrap `(1 - alpha)` confidence interval `(ci_lo, ci_hi)`
/// over `diffs` (`alpha = 0.05` yields 95% BCa CI, `alpha = 0.01` yields 99% BCa CI).
pub fn paired_bootstrap_bca_ci(diffs: &[f64], alpha: f64, n_boot: usize, seed: u64) -> (f64, f64) {
    if diffs.is_empty() || diffs.iter().any(|x| !x.is_finite()) || !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return (f64::NAN, f64::NAN);
    }
    let n = diffs.len();
    let theta_hat = diffs.iter().sum::<f64>() / n as f64;
    if n_boot == 0 || diffs.iter().all(|&x| (x - theta_hat).abs() <= 1e-15) {
        return (theta_hat, theta_hat);
    }
    let mut rng = SplitMix64::new(seed);
    let mut boot = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut acc = 0.0;
        for _ in 0..n {
            acc += diffs[rng.next_usize(n)];
        }
        boot.push(acc / n as f64);
    }
    boot.sort_by(|a, b| a.total_cmp(b));
    if (boot[n_boot - 1] - boot[0]).abs() <= 1e-15 {
        return (theta_hat, theta_hat);
    }

    let less = boot.iter().filter(|&&m| m < theta_hat - 1e-15).count() as f64;
    let ties = boot.iter().filter(|&&m| (m - theta_hat).abs() <= 1e-15).count() as f64;
    let p_bias = ((less + 0.5 * ties) / n_boot as f64).clamp(0.5 / (n_boot as f64 + 1.0), 1.0 - 0.5 / (n_boot as f64 + 1.0));
    let z0 = norm_inv_cdf(p_bias);

    let acc = if n >= 2 {
        let sum_all: f64 = diffs.iter().sum();
        let jack: Vec<f64> = diffs.iter().map(|&d| (sum_all - d) / (n - 1) as f64).collect();
        let jack_mean = jack.iter().sum::<f64>() / n as f64;
        let (mut num, mut den) = (0.0, 0.0);
        for j in jack {
            let diff = jack_mean - j;
            let sq = diff * diff;
            num += sq * diff;
            den += sq;
        }
        if den <= 1e-24 {
            0.0
        } else {
            num / (6.0 * den.powf(1.5))
        }
    } else {
        0.0
    };

    let bca_q = |z_q: f64| -> f64 {
        let w = z0 + z_q;
        let denom = 1.0 - acc * w;
        if denom <= 1e-9 {
            if w >= 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            norm_cdf(z0 + w / denom)
        }
    };
    let a1 = bca_q(norm_inv_cdf(alpha * 0.5));
    let a2 = bca_q(norm_inv_cdf(1.0 - alpha * 0.5));
    let lo_idx = ((a1 * n_boot as f64).floor() as usize).min(n_boot - 1);
    let hi_idx = ((a2 * n_boot as f64).floor() as usize).min(n_boot - 1);
    let (lo, hi) = (boot[lo_idx], boot[hi_idx]);
    if lo <= hi {
        (lo, hi)
    } else {
        (hi, lo)
    }
}

/// Sums the differences of each group, in the order of the group names; also the size of each group.
fn group_sums(diffs: &[f64], groups: &[&str]) -> Vec<(f64, usize)> {
    let mut by_name: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
    for (d, g) in diffs.iter().zip(groups) {
        let sum = by_name.entry(g).or_insert((0.0, 0));
        sum.0 += d;
        sum.1 += 1;
    }
    by_name.into_values().collect()
}

/// How much wider an interval from `g` groups has to be than the bootstrap makes it: Student's quantile over the normal one
/// (Cornish-Fisher expansion), and the degree of freedom that the mean takes.
fn student_widening(alpha: f64, g: usize) -> f64 {
    let (z, df) = (norm_inv_cdf(1.0 - alpha * 0.5), (g - 1) as f64);
    let student = z + (z.powi(3) + z) / (4.0 * df) + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * df * df);
    student / z * (g as f64 / df).sqrt()
}

/// `(1 - alpha)` interval of the mean difference when the cases of one group move together: pages of one site, one
/// passage in twelve languages, runs on one map. Whole groups are resampled, because ten pages of a site are not ten
/// witnesses. With few groups the interval is widened by Student's factor. NaN for fewer than two groups.
pub fn paired_group_bootstrap_ci(diffs: &[f64], groups: &[&str], alpha: f64, n_boot: usize, seed: u64) -> (f64, f64) {
    let bad = (f64::NAN, f64::NAN);
    if diffs.is_empty() || diffs.len() != groups.len() || diffs.iter().any(|x| !x.is_finite()) || !(alpha > 0.0 && alpha < 1.0) || n_boot == 0 {
        return bad;
    }
    let sums = group_sums(diffs, groups);
    let g = sums.len();
    if g < 2 {
        return bad;
    }
    let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mut rng = SplitMix64::new(seed);
    let mut boot: Vec<f64> = (0..n_boot)
        .map(|_| {
            let (sum, cases) = (0..g).map(|_| sums[rng.next_usize(g)]).fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            sum / cases as f64
        })
        .collect();
    boot.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| boot[((q * n_boot as f64).floor() as usize).min(n_boot - 1)];
    let widen = student_widening(alpha, g);
    (mean - (mean - at(alpha * 0.5)) * widen, mean + (at(1.0 - alpha * 0.5) - mean) * widen)
}

/// The lower end of the `(1 - alpha)` interval of `tried[0]`, the change that was put forward because it looked best among
/// all that were measured on the same cases. The best of ten changes without a gain looks like a gain one time in five, so
/// its lead has to beat the luckiest of as many changes without one. Whole groups are resampled for all changes at once:
/// ten settings of one rule share their luck and count for little more than one (Westfall and Young, studentised means).
pub fn chosen_lower_bound(tried: &[&[f64]], groups: &[&str], alpha: f64, n_boot: usize, seed: u64) -> f64 {
    let cases = groups.len();
    if tried.is_empty() || tried.iter().any(|d| d.len() != cases || d.iter().any(|x| !x.is_finite())) || !(alpha > 0.0 && alpha < 1.0) || n_boot < 2 {
        return f64::NAN;
    }
    let sums: Vec<Vec<(f64, usize)>> = tried.iter().map(|diffs| group_sums(diffs, groups)).collect();
    let g = sums[0].len();
    if g < 2 {
        return f64::NAN;
    }
    let means: Vec<f64> = tried.iter().map(|diffs| diffs.iter().sum::<f64>() / cases as f64).collect();
    let mut rng = SplitMix64::new(seed);
    let mut boot = vec![vec![0.0f64; tried.len()]; n_boot];
    for row in &mut boot {
        let picks: Vec<usize> = (0..g).map(|_| rng.next_usize(g)).collect();
        let drawn = picks.iter().map(|&i| sums[0][i].1).sum::<usize>() as f64;
        for (mean, own) in row.iter_mut().zip(&sums) {
            *mean = picks.iter().map(|&i| own[i].0).sum::<f64>() / drawn;
        }
    }
    let spread: Vec<f64> = (0..tried.len()).map(|j| (boot.iter().map(|row| (row[j] - means[j]).powi(2)).sum::<f64>() / n_boot as f64).sqrt()).collect();
    let mut luckiest: Vec<f64> = boot.iter().map(|row| (0..row.len()).filter(|&j| spread[j] > 1e-15).map(|j| (row[j] - means[j]) / spread[j]).fold(0.0, f64::max)).collect();
    luckiest.sort_by(|a, b| a.total_cmp(b));
    let lead = luckiest[(((1.0 - alpha * 0.5) * n_boot as f64).floor() as usize).min(n_boot - 1)];
    means[0] - lead * spread[0] * student_widening(alpha, g)
}

/// Which slices (languages, kinds of pages) got worse for a reason other than chance: a one-sided sign-flip test on the
/// sums of the groups of each slice, corrected for the number of slices (Holm). Returns the corrected p-value and the
/// verdict for each slice. A slice that is only noisy is not accused; twelve slices would always hold an unlucky one.
pub fn slices_shown_worse(slices: &[(&[f64], &[&str])], alpha: f64, n_perm: usize, seed: u64) -> Vec<(f64, bool)> {
    let raw: Vec<f64> = slices
        .iter()
        .enumerate()
        .map(|(i, (diffs, groups))| {
            let sums: Vec<f64> = group_sums(diffs, groups).into_iter().map(|(sum, _)| sum).collect();
            let two_sided = sign_flip_permutation_p(&sums, n_perm, seed.wrapping_add(i as u64));
            if two_sided.is_nan() || sums.iter().sum::<f64>() >= 0.0 { 1.0 } else { two_sided * 0.5 }
        })
        .collect();
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|&a, &b| raw[a].total_cmp(&raw[b]));
    let mut out = vec![(1.0, false); raw.len()];
    let mut so_far = 0.0f64;
    for (rank, &i) in order.iter().enumerate() {
        so_far = so_far.max((raw[i] * (raw.len() - rank) as f64).min(1.0));
        out[i] = (so_far, so_far < alpha);
    }
    out
}

/// Two-sided sign-flip permutation p-value over paired differences `diffs`.
/// Uses exact $2^n$ enumeration for `diffs.len() <= 14` and deterministic `SplitMix64` sampling otherwise.
pub fn sign_flip_permutation_p(diffs: &[f64], n_perm: usize, seed: u64) -> f64 {
    if diffs.is_empty() || diffs.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    let n = diffs.len();
    let obs_abs = (diffs.iter().sum::<f64>() / n as f64).abs();
    if obs_abs <= 1e-15 {
        return 1.0;
    }
    if n <= 14 {
        let total = 1usize << n;
        let mut exceed = 0usize;
        for mask in 0..total {
            let mut sum = 0.0;
            for (i, &d) in diffs.iter().enumerate() {
                sum += if (mask >> i) & 1 == 1 { d } else { -d };
            }
            if (sum / n as f64).abs() >= obs_abs - 1e-12 {
                exceed += 1;
            }
        }
        return exceed as f64 / total as f64;
    }
    let perms = n_perm.max(1);
    let mut rng = SplitMix64::new(seed);
    let mut exceed = 0usize;
    for _ in 0..perms {
        let mut sum = 0.0;
        let mut bits = rng.next_u64();
        let mut bit_idx = 0usize;
        for &d in diffs {
            if bit_idx == 64 {
                bits = rng.next_u64();
                bit_idx = 0;
            }
            sum += if (bits >> bit_idx) & 1 == 1 { d } else { -d };
            bit_idx += 1;
        }
        if (sum / n as f64).abs() >= obs_abs - 1e-12 {
            exceed += 1;
        }
    }
    (exceed + 1) as f64 / (perms + 1) as f64
}

/// Verdict of Gate E1: requires both 95% BCa CI lower bound `L > 0` and two-sided sign-flip `p < 0.05`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GateE1Verdict {
    pub observed_mean_diff: f64,
    pub bca_ci95: (f64, f64),
    pub bca_ci99: (f64, f64),
    pub permutation_p: f64,
    pub passed: bool,
    pub exit: GateExit,
}

/// Evaluates paired causal separation between `baseline` and `candidate` under Gate E1.
pub fn evaluate_gate_e1(
    baseline: &[f64],
    candidate: &[f64],
    polarity: Polarity,
    n_boot: usize,
    n_perm: usize,
    seed: u64,
) -> GateE1Verdict {
    if baseline.is_empty()
        || baseline.len() != candidate.len()
        || baseline.iter().chain(candidate).any(|x| !x.is_finite())
        || n_boot == 0
    {
        return GateE1Verdict {
            observed_mean_diff: f64::NAN,
            bca_ci95: (f64::NAN, f64::NAN),
            bca_ci99: (f64::NAN, f64::NAN),
            permutation_p: f64::NAN,
            passed: false,
            exit: GateExit::AuditError,
        };
    }
    let diffs: Vec<f64> = baseline
        .iter()
        .zip(candidate.iter())
        .map(|(&b, &c)| match polarity {
            Polarity::HigherIsBetter => c - b,
            Polarity::LowerIsBetter => b - c,
        })
        .collect();
    let observed_mean_diff = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let bca_ci95 = paired_bootstrap_bca_ci(&diffs, 0.05, n_boot, seed);
    let bca_ci99 = paired_bootstrap_bca_ci(&diffs, 0.01, n_boot, seed.wrapping_add(1));
    let permutation_p = sign_flip_permutation_p(&diffs, n_perm, seed.wrapping_add(2));
    let passed = bca_ci95.0.is_finite() && bca_ci95.0 > 0.0 && permutation_p.is_finite() && permutation_p < 0.05;
    GateE1Verdict {
        observed_mean_diff,
        bca_ci95,
        bca_ci99,
        permutation_p,
        passed,
        exit: if passed { GateExit::Pass } else { GateExit::Regressed },
    }
}

#[cfg(test)]
mod e3_split_tests {
    use super::*;

    #[test]
    fn polarity_split_e3_catches_a_worse_cer_and_a_hidden_minority_slice() {
        // lower is better: candidate CER 0.03 worse on every pair
        let base = vec![0.004; 40];
        let worse: Vec<f64> = base.iter().map(|b| b + 0.03).collect();
        let cer = E3Criteria::lower(0.005, Some(0.005));
        assert_eq!(check_e3_polarity_split(&base, &worse, None, &cer, 2_000, 7).exit, GateExit::Regressed);
        assert_eq!(check_e3_polarity_split(&base, &base, None, &cer, 2_000, 7).exit, GateExit::Pass);
        // higher is better: 14 slices improve, one minority slice drops by 0.04 (inside the -0.05 subgroup floor but
        // outside delta_max 0.010)
        let b = vec![0.80; 30];
        let up: Vec<f64> = b.iter().map(|x| x + 0.02).collect();
        let down: Vec<f64> = b.iter().map(|x| x - 0.04).collect();
        let crit = E3Criteria::higher(0.010, Some(0.70));
        let mut slices: Vec<(&[f64], &[f64], Option<&[&str]>, E3Criteria)> = (0..14).map(|_| (&b[..], &up[..], None, crit)).collect();
        assert_eq!(check_e3_slices(&slices, 2_000, 11), GateExit::Pass);
        slices.push((&b[..], &down[..], None, crit));
        assert_eq!(check_e3_slices(&slices, 2_000, 11), GateExit::Regressed);
        // the subgroup floor: the slice mean is fine but one subgroup falls 0.06
        let groups: Vec<&str> = (0..30).map(|i| if i < 5 { "p1" } else { "rest" }).collect();
        let mixed: Vec<f64> = (0..30).map(|i| if i < 5 { 0.74 } else { 0.83 }).collect();
        let o = check_e3_polarity_split(&b, &mixed, Some(&groups), &E3Criteria::higher(0.05, None), 2_000, 3);
        assert_eq!(o.exit, GateExit::Regressed);
        assert_eq!(o.worst_subgroup.as_ref().map(|(g, _)| g.as_str()), Some("p1"));
        // the absolute bound
        assert_eq!(check_e3_polarity_split(&b, &b, None, &E3Criteria::higher(0.01, Some(0.9)), 2_000, 3).exit, GateExit::Regressed);
        // audit errors
        assert_eq!(check_e3_polarity_split(&b, &b[..3], None, &crit, 10, 1).exit, GateExit::AuditError);
        assert_eq!(check_e3_polarity_split(&[f64::NAN], &[0.0], None, &crit, 10, 1).exit, GateExit::AuditError);
        assert_eq!(check_e3_slices(&[], 10, 1), GateExit::AuditError);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cer_and_lower_is_better_non_inferiority_polarity() {
        assert_eq!(cer_char_level("hello", "hello"), 0.0);
        assert!((cer_char_level("abcd", "abxd") - 0.25).abs() < 1e-9);

        // Regression on LowerIsBetter (CER rises 0.002 -> 0.250) MUST be caught as Regressed!
        let base_bad = vec![0.002; 16];
        let cand_bad = vec![0.250; 16];
        assert_eq!(
            check_e3_non_inferiority(&base_bad, &cand_bad, Polarity::LowerIsBetter, 0.01, 2000, 7),
            GateExit::Regressed
        );

        // Improvement on LowerIsBetter (CER drops 0.015 -> 0.005) MUST Pass!
        let base_ok = vec![0.015; 16];
        let cand_ok = vec![0.005; 16];
        assert_eq!(
            check_e3_non_inferiority(&base_ok, &cand_ok, Polarity::LowerIsBetter, 0.01, 2000, 7),
            GateExit::Pass
        );

        // Sample count mismatch MUST return AuditError (2), not Regressed (1)
        assert_eq!(
            check_e3_non_inferiority(&[0.1, 0.2], &[0.1], Polarity::HigherIsBetter, 0.01, 2000, 7),
            GateExit::AuditError
        );
    }

    #[test]
    fn effective_ms_and_ranking_metrics_are_exact() {
        // 300ms + 300ms over 100 + 200 baseline tokens = 2.0 ms/tok (no double multiplication)
        let eff = effective_ms_1(&[300.0, 300.0], &[100, 200]).unwrap();
        assert!((eff - 2.0).abs() < 1e-12);
        assert_eq!(effective_ms_1(&[300.0], &[100, 200]), Err(GateExit::AuditError));
        assert_eq!(effective_ms_1(&[300.0], &[0]), Err(GateExit::AuditError));

        assert!((mrr(&["b", "a", "c"], &["a"]) - 0.5).abs() < 1e-12);
        assert!((recall_at_k(&["a", "x", "b"], &["a", "b"], 3) - 1.0).abs() < 1e-12);
        assert!(ndcg_at_k(&["a", "b"], &["a", "b"], 2) > 0.999);
    }

    #[test]
    fn bootstrap_is_bit_deterministic_and_expansion_checks_polarity() {
        let diffs = [0.02, -0.01, 0.03, 0.01, 0.0, 0.04, -0.005, 0.015];
        let a = paired_bootstrap_ci95(&diffs, 2000, 7);
        let b = paired_bootstrap_ci95(&diffs, 2000, 7);
        assert_eq!(a.0.to_bits(), b.0.to_bits());
        assert_eq!(a.1.to_bits(), b.1.to_bits());

        assert_eq!(
            check_expansion_and_non_reversal(&[10.0, 10.0], &[10.4, 10.4], Polarity::LowerIsBetter, 0.05),
            GateExit::Pass
        );
        assert_eq!(
            check_expansion_and_non_reversal(&[10.0, 10.0], &[12.0, 12.0], Polarity::LowerIsBetter, 0.05),
            GateExit::Regressed
        );
    }

    #[test]
    fn bca_bootstrap_and_sign_flip_permutation_gate_e1() {
        assert!((norm_cdf(norm_inv_cdf(0.025)) - 0.025).abs() < 1e-6);
        assert!((norm_inv_cdf(0.975) - 1.95996398).abs() < 1e-5);

        let base = [0.62, 0.65, 0.60, 0.64, 0.63, 0.61, 0.66, 0.59, 0.62, 0.64, 0.60, 0.63];
        let improved = [0.85, 0.88, 0.82, 0.86, 0.84, 0.83, 0.89, 0.81, 0.86, 0.87, 0.84, 0.88];
        let pass = evaluate_gate_e1(&base, &improved, Polarity::HigherIsBetter, 2_000, 2_000, 2026_0501);
        assert!(pass.passed && pass.exit == GateExit::Pass, "{pass:?}");
        assert!(pass.bca_ci95.0 > 0.0 && pass.bca_ci99.0 > 0.0 && pass.permutation_p < 0.005);

        // Lower-is-better orientation (e.g. listening-adjusted time reduction)
        let fast = [1200.0, 1150.0, 1300.0, 1180.0, 1220.0, 1100.0, 1250.0, 1190.0, 1210.0, 1170.0];
        let slow = [2200.0, 2100.0, 2350.0, 2150.0, 2240.0, 2050.0, 2300.0, 2180.0, 2210.0, 2160.0];
        let pass_low = evaluate_gate_e1(&slow, &fast, Polarity::LowerIsBetter, 2_000, 2_000, 7);
        assert!(pass_low.passed && pass_low.exit == GateExit::Pass);

        // Null / centered noise around zero must fail Gate E1
        let mixed_b = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
        let mixed_c = [1.1, 1.9, 0.9, 2.1, 1.05, 1.95, 1.0, 2.0, 0.95, 2.05, 1.0, 2.0];
        let null_v = evaluate_gate_e1(&mixed_b, &mixed_c, Polarity::HigherIsBetter, 2_000, 2_000, 7);
        assert!(!null_v.passed && null_v.exit == GateExit::Regressed, "{null_v:?}");

        // Invalid input yields AuditError
        let err_v = evaluate_gate_e1(&[1.0], &[1.0, 2.0], Polarity::HigherIsBetter, 100, 100, 1);
        assert_eq!(err_v.exit, GateExit::AuditError);
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;

    #[test]
    fn ten_pages_of_a_site_are_one_witness() {
        // Three sites better, one worse: forty cases look convincing, four sites do not.
        let diffs: Vec<f64> = (0..40).map(|i| if i / 10 < 3 { 0.1 } else { -0.05 } + (i % 10) as f64 * 1e-3).collect();
        let sites: Vec<String> = (0..40).map(|i| format!("s{}", i / 10)).collect();
        let sites: Vec<&str> = sites.iter().map(String::as_str).collect();
        let alone: Vec<String> = (0..40).map(|i| format!("c{i:02}")).collect();
        let alone: Vec<&str> = alone.iter().map(String::as_str).collect();
        assert!(paired_group_bootstrap_ci(&diffs, &alone, 0.05, 4000, 1).0 > 0.0);
        assert!(paired_group_bootstrap_ci(&diffs, &sites, 0.05, 4000, 1).0 < 0.0);
        assert!(paired_group_bootstrap_ci(&diffs, &vec!["one"; 40], 0.05, 4000, 1).0.is_nan());
        assert!(paired_group_bootstrap_ci(&diffs, &sites[1..], 0.05, 4000, 1).0.is_nan());
        // The same change is less certain when it is the best of several, and as certain when the others are copies of it.
        let other: Vec<f64> = (0..40).map(|i| if (i * 7) % 5 < 2 { 0.12 } else { -0.08 }).collect();
        let alone_bound = chosen_lower_bound(&[&diffs], &alone, 0.05, 4000, 1);
        assert!(chosen_lower_bound(&[&diffs, &other], &alone, 0.05, 4000, 1) < alone_bound);
        assert!((chosen_lower_bound(&[&diffs, &diffs], &alone, 0.05, 4000, 1) - alone_bound).abs() < 1e-12);
        assert!(chosen_lower_bound(&[&diffs, &other[1..]], &alone, 0.05, 4000, 1).is_nan());
        // Every case its own group: close to the interval over cases.
        let (a, b) = (paired_group_bootstrap_ci(&diffs, &alone, 0.05, 10_000, 1), paired_bootstrap_ci95(&diffs, 10_000, 2));
        assert!((a.0 - b.0).abs() < 0.004 && (a.1 - b.1).abs() < 0.004, "{a:?} {b:?}");
    }

    #[test]
    fn a_noisy_slice_is_not_accused_and_a_worse_one_is() {
        let names: Vec<String> = (0..20).map(|i| format!("g{i}")).collect();
        let groups: Vec<&str> = names.iter().map(String::as_str).collect();
        let noisy: Vec<f64> = (0..20).map(|i| if i == 0 { -1.2 } else { 0.01 }).collect(); // one bad page out of twenty
        let worse: Vec<f64> = (0..20).map(|i| -0.1 + (i % 5) as f64 * 0.02).collect();
        let better: Vec<f64> = worse.iter().map(|d| -d).collect();
        let found = slices_shown_worse(&[(&noisy, &groups), (&worse, &groups), (&better, &groups)], 0.05, 10_000, 1);
        assert_eq!(found.iter().map(|f| f.1).collect::<Vec<_>>(), [false, true, false], "{found:?}");
        assert!(slices_shown_worse(&[], 0.05, 100, 1).is_empty());
    }
}
