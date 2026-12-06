//! Mergeable statistics (logis "6-1 records"). Every type merges entry by entry with one rule
//! (`merge` / `merge_from`), so a base ledger and a run can be combined per queried entry or per whole scope with
//! the same result. Rings keep the most recent values; `ring_len == 0` means unbounded.

use std::collections::{BTreeMap, HashMap};

use crate::chain::ConditionalChainStat;
use crate::moments::Moments;
use serde::{Deserialize, Serialize};

use crate::{TIE_SPECIFICITY_SLACK, TIE_WIN_RATE};

/// Running mean / variance (Welford) plus a ring of the latest values for drift. The arithmetic (push, Chan merge,
/// variance) is premium-discount's `premium_discount_sds::Moments`, shared with premium-discount-nav's friction
/// baselines; this type keeps its own fields and serialised shape (stored ledgers read as before) and adds the ring.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Welford {
    pub n: u64,
    pub mean: f64,
    pub m2: f64,
    #[serde(default)]
    pub ring: Vec<f64>,
}

impl Welford {
    /// The count, mean and m2 without the ring.
    pub fn moments(&self) -> Moments {
        Moments {
            n: self.n,
            mean: self.mean,
            m2: self.m2,
        }
    }

    fn set(&mut self, m: Moments) {
        (self.n, self.mean, self.m2) = (m.n, m.mean, m.m2);
    }

    /// Adds one value; non-finite values are ignored.
    pub fn push(&mut self, x: f64, ring_len: usize) {
        if !x.is_finite() {
            return;
        }
        let mut m = self.moments();
        m.push(x);
        self.set(m);
        self.ring.push(x);
        self.trim_ring(ring_len);
    }

    /// Chan et al. parallel merge; `other`'s ring is appended after ours (it is the newer side).
    pub fn merge(&mut self, other: &Welford, ring_len: usize) {
        if other.n == 0 {
            return;
        }
        let was_empty = self.n == 0;
        let mut m = self.moments();
        m.merge(&other.moments());
        self.set(m);
        if was_empty {
            self.ring = other.ring.clone();
        } else {
            self.ring.extend(other.ring.iter().copied());
        }
        self.trim_ring(ring_len);
    }

    /// Drops the oldest ring values beyond `ring_len` (no-op when `ring_len == 0`).
    pub fn trim_ring(&mut self, ring_len: usize) {
        if ring_len > 0 && self.ring.len() > ring_len {
            let excess = self.ring.len() - ring_len;
            self.ring.drain(0..excess);
        }
    }

    /// Sample variance (n − 1); 0 below two samples.
    pub fn variance(&self) -> f64 {
        self.moments().sample_variance()
    }

    pub fn sd(&self) -> f64 {
        self.variance().max(0.0).sqrt()
    }

    /// Mean of the ring; the overall mean when the ring is empty.
    pub fn recent_mean(&self) -> f64 {
        if self.ring.is_empty() {
            return self.mean;
        }
        self.ring.iter().sum::<f64>() / (self.ring.len() as f64)
    }

    /// `(recent mean − mean) / σ`: how far the latest values moved; 0 without spread or ring.
    pub fn drift_z(&self) -> f64 {
        let sd = self.sd();
        if sd <= 0.0 || self.ring.is_empty() {
            return 0.0;
        }
        (self.recent_mean() - self.mean) / sd
    }

    /// Adaptive half-life compressed by recent drift (`|drift_z| > 1.5`).
    pub fn adaptive_half_life_ms(&self, base_half_life_ms: f64) -> f64 {
        adaptive_half_life_ms(base_half_life_ms, self.drift_z(), DRIFT_HALF_LIFE_GAMMA, DRIFT_MIN_HALF_LIFE_MS)
    }
}

/// Drift z threshold above which half-life compression engages (Phase 5 Part 1).
pub const DRIFT_HALF_LIFE_TRIGGER_Z: f64 = 1.5;
/// Sensitivity multiplier γ for adaptive drift half-life compression.
pub const DRIFT_HALF_LIFE_GAMMA: f64 = 1.2;
/// Floor half-life (2 days in ms) so sudden spikes never collapse decay to zero.
pub const DRIFT_MIN_HALF_LIFE_MS: f64 = 2.0 * 86_400_000.0;

/// Compresses `base_half_life_ms` when `|drift_z|` exceeds [`DRIFT_HALF_LIFE_TRIGGER_Z`]:
/// `H_eff = max(min_half_life_ms, H_0 / (1 + gamma * max(0, |drift_z| - 1.5)))`.
pub fn adaptive_half_life_ms(base_half_life_ms: f64, drift_z: f64, gamma: f64, min_half_life_ms: f64) -> f64 {
    if !base_half_life_ms.is_finite() || base_half_life_ms <= 0.0 {
        return min_half_life_ms.max(1.0);
    }
    let excess = if drift_z.is_finite() { (drift_z.abs() - DRIFT_HALF_LIFE_TRIGGER_Z).max(0.0) } else { 0.0 };
    let denom = 1.0 + gamma.max(0.0) * excess;
    let floor = if min_half_life_ms.is_finite() && min_half_life_ms > 0.0 {
        min_half_life_ms.min(base_half_life_ms)
    } else {
        1.0
    };
    (base_half_life_ms / denom).max(floor)
}

/// Shape of one ranked score list: decisive (one clear winner) or flat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayShape {
    /// Finite scores used.
    pub n: usize,
    pub top1: f64,
    pub top2: f64,
    /// `top1 − top2`.
    pub margin: f64,
    /// Margin over the distance from top1 to the tail median, in [0, 1].
    pub top_gap_ratio: f64,
    /// Tail (2nd and below) σ over the full range, in [0, 1]; 1 when every score is equal.
    pub tail_flatness: f64,
    /// Softmax entropy (scaled by the tail σ) over ln n, in [0, 1]; 1 when the tail has no spread.
    pub entropy_norm: f64,
    /// Share of scores above 0.
    pub positive_ratio: f64,
}

/// Compresses a score list into its [`DecayShape`]; `None` below two finite scores.
pub fn decay_shape(scores: &[f32]) -> Option<DecayShape> {
    let mut v: Vec<f64> = scores.iter().filter(|s| s.is_finite()).map(|s| *s as f64).collect();
    if v.len() < 2 {
        return None;
    }
    v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    let top1 = v[0];
    let top2 = v[1];
    let margin = top1 - top2;
    let tail = &v[1..];
    let tail_median = tail[tail.len() / 2];
    let span = (top1 - tail_median).abs();
    let top_gap_ratio = if span > 1e-9 { (margin / span).clamp(0.0, 1.0) } else { 0.0 };
    let tail_mean = tail.iter().sum::<f64>() / (tail.len() as f64);
    let tail_var = tail.iter().map(|x| (x - tail_mean).powi(2)).sum::<f64>() / (tail.len() as f64);
    let full_range = (v[0] - v[n - 1]).abs();
    let tail_flatness = if full_range > 1e-9 {
        (tail_var.sqrt() / full_range).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let entropy_norm = {
        let scale = tail_var.sqrt();
        if scale <= 1e-9 {
            1.0
        } else {
            let mx = v[0];
            let exps: Vec<f64> = v.iter().map(|x| ((x - mx) / scale).exp()).collect();
            let sum = exps.iter().sum::<f64>().max(1e-12);
            let mut h = 0.0f64;
            for e in &exps {
                let p = e / sum;
                if p > 1e-12 {
                    h -= p * p.ln();
                }
            }
            let hmax = (n as f64).ln();
            if hmax > 1e-9 {
                (h / hmax).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
    };
    let positive_ratio = v.iter().filter(|x| **x > 0.0).count() as f64 / (n as f64);
    Some(DecayShape {
        n,
        top1,
        top2,
        margin,
        top_gap_ratio,
        tail_flatness,
        entropy_norm,
        positive_ratio,
    })
}

/// Distribution of [`DecayShape`]s on one axis: the scope's usual margin and flatness.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecayStat {
    pub margin: Welford,
    pub top_gap_ratio: Welford,
    pub tail_flatness: Welford,
    pub entropy_norm: Welford,
    #[serde(default)]
    pub positive_ratio: Welford,
}

impl DecayStat {
    pub fn push(&mut self, shape: &DecayShape, ring: usize) {
        self.margin.push(shape.margin, ring);
        self.top_gap_ratio.push(shape.top_gap_ratio, ring);
        self.tail_flatness.push(shape.tail_flatness, ring);
        self.entropy_norm.push(shape.entropy_norm, ring);
        self.positive_ratio.push(shape.positive_ratio, ring);
    }

    pub fn merge_from(&mut self, v: &DecayStat, ring: usize) {
        self.margin.merge(&v.margin, ring);
        self.top_gap_ratio.merge(&v.top_gap_ratio, ring);
        self.tail_flatness.merge(&v.tail_flatness, ring);
        self.entropy_norm.merge(&v.entropy_norm, ring);
        self.positive_ratio.merge(&v.positive_ratio, ring);
    }

    fn trim_rings(&mut self, ring: usize) {
        for w in [
            &mut self.margin,
            &mut self.top_gap_ratio,
            &mut self.tail_flatness,
            &mut self.entropy_norm,
            &mut self.positive_ratio,
        ] {
            w.trim_ring(ring);
        }
    }
}

/// One unordered pair `a|b` (a ≤ b): how often the two met closely and who won. `ties` counts every meeting,
/// decided or not, so undecided ties lower both win rates.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ConfusionStat {
    pub ties: u64,
    pub a_wins: u64,
    pub b_wins: u64,
    pub margin: Welford,
}

impl ConfusionStat {
    pub fn merge_from(&mut self, v: &ConfusionStat, ring: usize) {
        self.ties += v.ties;
        self.a_wins += v.a_wins;
        self.b_wins += v.b_wins;
        self.margin.merge(&v.margin, ring);
    }
}

/// How often an item was considered and how often (and why) it was rejected; replaces logis `FieldRejectStat`
/// with free-form reject kinds (`demoted`, `format`, `outcome_failed`, …).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectStat {
    pub seen: u64,
    pub rejected: u64,
    #[serde(default)]
    pub kinds: BTreeMap<String, u64>,
}

impl RejectStat {
    pub fn merge_from(&mut self, v: &RejectStat, _ring: usize) {
        self.seen += v.seen;
        self.rejected += v.rejected;
        for (k, n) in &v.kinds {
            *self.kinds.entry(k.clone()).or_insert(0) += n;
        }
    }

    /// Rejected share `rejected / max(seen, rejected, 1)` in [0, 1] (logis `learned_specificity`).
    pub fn specificity(&self) -> f32 {
        let denom = self.seen.max(self.rejected).max(1) as f64;
        (self.rejected as f64 / denom) as f32
    }
}

/// Shrinkage pseudo-count `k` for [`CalibrationStat`] geometric mean regularization.
pub const CALIBRATION_SHRINK_K: f64 = 5.0;

/// Per-gate evaluation / block / sole-block efficiency telemetry (`GateStat`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GateStat {
    pub evaluated: u64,
    pub blocked: u64,
    pub sole: u64,
    #[serde(default)]
    pub severity: Welford,
}

impl GateStat {
    pub fn record(&mut self, severity: u8, blocked: bool, sole: bool, ring: usize) {
        self.evaluated += 1;
        if blocked {
            self.blocked += 1;
        }
        if sole {
            self.sole += 1;
        }
        self.severity.push(severity as f64, ring);
    }

    pub fn merge_from(&mut self, v: &GateStat, ring: usize) {
        self.evaluated += v.evaluated;
        self.blocked += v.blocked;
        self.sole += v.sole;
        self.severity.merge(&v.severity, ring);
    }

    pub fn blocked_rate(&self) -> f64 {
        if self.evaluated == 0 {
            0.0
        } else {
            self.blocked as f64 / self.evaluated as f64
        }
    }

    pub fn sole_rate(&self) -> f64 {
        if self.evaluated == 0 {
            0.0
        } else {
            self.sole as f64 / self.evaluated as f64
        }
    }
}

/// Log-space multiplicative calibration accumulator that eliminates `exp(sigma^2 / 2)`
/// arithmetic-mean bias via shrinkage toward unit scale: `exp(mean * n / (n + 5.0))`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CalibrationStat(pub Welford);

impl CalibrationStat {
    pub fn push_ratio(&mut self, ratio: f64, ring: usize) {
        if ratio.is_finite() && ratio > 0.0 {
            self.0.push(ratio.ln(), ring);
        }
    }

    pub fn factor(&self) -> f64 {
        let n = self.0.n as f64;
        if n <= 0.0 {
            1.0
        } else {
            (self.0.mean * (n / (n + CALIBRATION_SHRINK_K))).exp()
        }
    }

    pub fn merge_from(&mut self, other: &CalibrationStat, ring: usize) {
        self.0.merge(&other.0, ring);
    }

    pub fn trim_ring(&mut self, ring: usize) {
        self.0.trim_ring(ring);
    }
}

/// Everything recorded under one scope key.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScopeStat {
    /// Per-axis baselines (`valence`, `credit.margin`, `align.cos`, …).
    #[serde(default)]
    pub baseline: HashMap<String, Welford>,
    /// Per-axis decay shapes.
    #[serde(default)]
    pub decay: HashMap<String, DecayStat>,
    /// Pair confusion ledger keyed `a|b` with a ≤ b.
    #[serde(default)]
    pub confusion: HashMap<String, ConfusionStat>,
    /// Per-item reject counts.
    #[serde(default)]
    pub reject: HashMap<String, RejectStat>,
    /// Transition counts keyed `from>to`.
    #[serde(default)]
    pub transition: HashMap<String, u64>,
    /// Gate telemetry keyed by gate ID.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub gates: HashMap<String, GateStat>,
    /// Log-normal shrinkage scale calibrations keyed by axis.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub calibration: HashMap<String, CalibrationStat>,
    /// Conditional multi-stage chains keyed by chain name (absent from older files; an older reader drops it on rewrite).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub chains: BTreeMap<String, ConditionalChainStat>,
    /// Last observation time (Unix ms).
    #[serde(default)]
    pub updated_ms: i64,
}

impl ScopeStat {
    /// Merges `other` into this scope entry by entry (same rules as the per-entry reads).
    pub fn absorb(&mut self, other: ScopeStat, ring: usize) {
        for (k, v) in other.baseline {
            self.baseline.entry(k).or_default().merge(&v, ring);
        }
        for (k, v) in other.decay {
            self.decay.entry(k).or_default().merge_from(&v, ring);
        }
        for (k, v) in other.confusion {
            self.confusion.entry(k).or_default().merge_from(&v, ring);
        }
        for (k, v) in other.reject {
            self.reject.entry(k).or_default().merge_from(&v, ring);
        }
        for (k, v) in other.transition {
            *self.transition.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.gates {
            self.gates.entry(k).or_default().merge_from(&v, ring);
        }
        for (k, v) in other.calibration {
            self.calibration.entry(k).or_default().merge_from(&v, ring);
        }
        for (k, v) in other.chains {
            self.chains.entry(k).or_default().merge_from(&v);
        }
        self.updated_ms = self.updated_ms.max(other.updated_ms);
    }

    pub fn is_empty(&self) -> bool {
        self.baseline.is_empty()
            && self.decay.is_empty()
            && self.confusion.is_empty()
            && self.reject.is_empty()
            && self.transition.is_empty()
            && self.gates.is_empty()
            && self.calibration.is_empty()
            && self.chains.values().all(ConditionalChainStat::is_empty)
    }

    /// Observation count used to rank scopes when a ledger must shed some.
    pub fn observations(&self) -> u64 {
        self.baseline.values().map(|w| w.n).sum::<u64>()
            + self.decay.values().map(|d| d.margin.n).sum::<u64>()
            + self.confusion.values().map(|c| c.ties).sum::<u64>()
            + self.reject.values().map(|r| r.seen.max(r.rejected)).sum::<u64>()
            + self.transition.values().sum::<u64>()
            + self.gates.values().map(|g| g.evaluated).sum::<u64>()
            + self.calibration.values().map(|c| c.0.n).sum::<u64>()
            + self.chains.values().map(|c| c.runs).sum::<u64>()
    }

    /// Re-applies a (changed) ring length to every ring in this scope.
    pub fn trim_rings(&mut self, ring: usize) {
        for w in self.baseline.values_mut() {
            w.trim_ring(ring);
        }
        for d in self.decay.values_mut() {
            d.trim_rings(ring);
        }
        for c in self.confusion.values_mut() {
            c.margin.trim_ring(ring);
        }
        for g in self.gates.values_mut() {
            g.severity.trim_ring(ring);
        }
        for c in self.calibration.values_mut() {
            c.trim_ring(ring);
        }
    }
}

/// Pure tie decision (logis `tie_verdict`): break the tie toward this item only if history names it the winner at
/// [`TIE_WIN_RATE`] or more and — when both specificities are known — it is not rejected more than
/// [`TIE_SPECIFICITY_SLACK`] more often than its rival. Unknown specificity (too few samples) checks the rate alone.
pub fn tie_verdict(history: Option<(bool, f32)>, spec_self: Option<f32>, spec_rival: Option<f32>) -> bool {
    let Some((self_wins, rate)) = history else { return false };
    if !self_wins || rate.is_nan() || rate < TIE_WIN_RATE {
        return false;
    }
    match (spec_self, spec_rival) {
        (Some(a), Some(b)) => a <= b + TIE_SPECIFICITY_SLACK,
        _ => true,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Deterministic values in [-5, 5) (Numerical Recipes LCG).
    pub(crate) fn lcg(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 10.0 - 5.0
            })
            .collect()
    }

    fn two_pass(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, var)
    }

    fn welford(xs: &[f64], ring: usize) -> Welford {
        let mut w = Welford::default();
        for x in xs {
            w.push(*x, ring);
        }
        w
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn welford_push_and_merge_match_two_pass() {
        let xs = lcg(42, 1000);
        let (mean, var) = two_pass(&xs);
        let w = welford(&xs, 0);
        assert_eq!(w.n, 1000);
        assert!(
            close(w.mean, mean) && close(w.variance(), var),
            "{} {} vs {} {}",
            w.mean,
            w.variance(),
            mean,
            var
        );

        for split in [1, 7, 500, 999] {
            let mut a = welford(&xs[..split], 0);
            a.merge(&welford(&xs[split..], 0), 0);
            assert_eq!(a.n, 1000);
            assert!(close(a.mean, mean) && close(a.variance(), var), "split {split}");
            assert_eq!(a.ring, xs, "ring keeps order across the merge");
        }
        let mut empty = Welford::default();
        empty.merge(&w, 0);
        assert_eq!(empty, w);
        let mut same = w.clone();
        same.merge(&Welford::default(), 0);
        assert_eq!(same, w);
        assert!(!Welford {
            n: 1,
            ..Default::default()
        }
        .variance()
        .is_nan());
    }

    #[test]
    fn ring_trims_to_the_latest() {
        let mut w = welford(&[1.0, 2.0, 3.0, 4.0, 5.0], 3);
        assert_eq!(w.ring, vec![3.0, 4.0, 5.0]);
        assert_eq!(w.n, 5);
        w.push(f64::NAN, 3);
        assert_eq!(w.n, 5, "non-finite ignored");
        w.merge(&welford(&[6.0, 7.0], 3), 3);
        assert_eq!(w.ring, vec![5.0, 6.0, 7.0]);
        let unbounded = welford(&[1.0, 2.0, 3.0, 4.0], 0);
        assert_eq!(unbounded.ring.len(), 4);
    }

    #[test]
    fn drift_z_follows_the_recent_values() {
        let mut up = welford(&[0.0; 20], 4);
        for _ in 0..4 {
            up.push(1.0, 4);
        }
        assert!(up.drift_z() > 1.0, "{}", up.drift_z());
        let mut down = welford(&[1.0; 20], 4);
        for _ in 0..4 {
            down.push(0.0, 4);
        }
        assert!(down.drift_z() < -1.0, "{}", down.drift_z());
        assert_eq!(welford(&[0.5; 10], 4).drift_z(), 0.0, "no spread, no drift");
        assert_eq!(Welford::default().recent_mean(), 0.0);
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn decay_shape_known_vectors() {
        // One clear winner over a uniform tail.
        let d = decay_shape(&[0.5, 1.0, 0.5, 0.5]).unwrap();
        assert_eq!((d.n, d.top1, d.top2, d.margin), (4, 1.0, 0.5, 0.5));
        assert_eq!(
            (d.top_gap_ratio, d.tail_flatness, d.entropy_norm, d.positive_ratio),
            (1.0, 0.0, 1.0, 1.0)
        );

        // [0.9, 0.8, 0.1]: tail [0.8, 0.1], median 0.1, tail σ 0.35, range 0.8.
        let d = decay_shape(&[0.1, 0.9, f32::NAN, 0.8]).unwrap();
        assert_eq!(d.n, 3);
        assert!(near(d.margin, 0.1) && near(d.top_gap_ratio, 0.125), "{d:?}");
        assert!(near(d.tail_flatness, 0.4375), "{d:?}");
        assert!(near(d.entropy_norm, 0.7813), "{d:?}");
        assert!(near(d.positive_ratio, 1.0));

        // All equal: no gap, fully flat.
        let d = decay_shape(&[0.3, 0.3, 0.3]).unwrap();
        assert_eq!((d.margin, d.top_gap_ratio, d.tail_flatness, d.entropy_norm), (0.0, 0.0, 1.0, 1.0));

        let d = decay_shape(&[1.0, -1.0]).unwrap();
        assert_eq!(d.positive_ratio, 0.5);
        assert!(decay_shape(&[1.0]).is_none());
        assert!(decay_shape(&[1.0, f32::INFINITY]).is_none());
    }

    /// Per-entry merge (the ledger's read rule) equals whole-scope absorb (logis `entry_merge_tests`).
    #[test]
    fn entry_merge_matches_whole_scope_absorb() {
        const RING: usize = 8;
        let mut base = ScopeStat::default();
        let mut run = ScopeStat::default();
        base.baseline.insert("both".into(), welford(&[0.1, 0.4, 0.2, 0.9, 1.3], RING));
        run.baseline
            .insert("both".into(), welford(&[0.7, 0.3, 0.8, 0.2, 0.6, 0.5, 0.4], RING));
        base.baseline.insert("base_only".into(), welford(&[1.0, 2.0, 4.0], RING));
        run.baseline.insert("run_only".into(), welford(&[3.0, 5.0], RING));
        for (st, salt) in [(&mut base, 1.0f64), (&mut run, 2.0)] {
            let d = st.decay.entry("axis".into()).or_default();
            for k in 0..6 {
                let x = salt * 0.1 + k as f64 * 0.07;
                d.margin.push(x, RING);
                d.top_gap_ratio.push(x * 0.5, RING);
                d.tail_flatness.push(1.0 - x, RING);
                d.entropy_norm.push(x * x, RING);
                d.positive_ratio.push(0.3 + x, RING);
            }
            let r = st.reject.entry("record-12".into()).or_default();
            r.seen += 3 + salt as u64;
            r.rejected += 1;
            *r.kinds.entry("demoted".into()).or_default() += salt as u64;
            let c = st.confusion.entry("a|b".into()).or_default();
            c.ties += 4;
            c.a_wins += salt as u64;
            c.b_wins += 4 - salt as u64;
            c.margin.push(0.05 * salt, RING);
            *st.transition.entry("x>y".into()).or_default() += salt as u64;
        }
        let mut merged = base.clone();
        merged.absorb(run.clone(), RING);

        let entry = |b: Option<&Welford>, r: Option<&Welford>| match (b, r) {
            (Some(b), Some(r)) => {
                let mut m = b.clone();
                m.merge(r, RING);
                m
            }
            (Some(e), None) | (None, Some(e)) => e.clone(),
            (None, None) => unreachable!(),
        };
        for k in ["both", "base_only", "run_only"] {
            assert_eq!(entry(base.baseline.get(k), run.baseline.get(k)), merged.baseline[k], "baseline {k}");
        }
        let mut d = base.decay["axis"].clone();
        d.merge_from(&run.decay["axis"], RING);
        assert_eq!(d, merged.decay["axis"]);
        let mut r = base.reject["record-12"].clone();
        r.merge_from(&run.reject["record-12"], RING);
        assert_eq!(r, merged.reject["record-12"]);
        assert_eq!((r.seen, r.rejected, r.kinds["demoted"]), (9, 2, 3));
        let mut c = base.confusion["a|b"].clone();
        c.merge_from(&run.confusion["a|b"], RING);
        assert_eq!(c, merged.confusion["a|b"]);
        assert_eq!(merged.transition["x>y"], 3);
    }

    #[test]
    fn specificity_and_tie_verdict() {
        let r = RejectStat {
            seen: 10,
            rejected: 3,
            ..Default::default()
        };
        assert!((r.specificity() - 0.3).abs() < 1e-6);
        assert_eq!(
            RejectStat {
                seen: 0,
                rejected: 2,
                ..Default::default()
            }
            .specificity(),
            1.0
        );
        assert_eq!(RejectStat::default().specificity(), 0.0);

        assert!(!tie_verdict(None, None, None));
        assert!(!tie_verdict(Some((false, 0.9)), None, None), "rival is the historical winner");
        assert!(!tie_verdict(Some((true, 0.6)), None, None), "bare majority is not enough");
        assert!(!tie_verdict(Some((true, f32::NAN)), None, None));
        assert!(tie_verdict(Some((true, TIE_WIN_RATE)), None, None));
        assert!(
            tie_verdict(Some((true, 0.8)), Some(0.5), None),
            "unknown rival specificity: rate alone"
        );
        assert!(tie_verdict(Some((true, 0.8)), Some(0.3), Some(0.2)), "within slack");
        assert!(
            !tie_verdict(Some((true, 0.8)), Some(0.4), Some(0.2)),
            "rejected 0.2 more often than the rival"
        );
    }

    #[test]
    fn adaptive_half_life_compresses_under_patch_drift_and_respects_floor() {
        let h0 = 14.0 * 86_400_000.0;
        // Normal operation: |drift_z| <= 1.5 keeps exact base half-life.
        assert_eq!(adaptive_half_life_ms(h0, 0.0, DRIFT_HALF_LIFE_GAMMA, DRIFT_MIN_HALF_LIFE_MS), h0);
        assert_eq!(adaptive_half_life_ms(h0, 1.5, DRIFT_HALF_LIFE_GAMMA, DRIFT_MIN_HALF_LIFE_MS), h0);
        // Patch drift z = +3.0 => 14 / (1 + 1.2 * 1.5) = 14 / 2.8 = 5.0 days.
        let h_patch = adaptive_half_life_ms(h0, 3.0, DRIFT_HALF_LIFE_GAMMA, DRIFT_MIN_HALF_LIFE_MS);
        assert!((h_patch - 5.0 * 86_400_000.0).abs() < 1.0, "got {h_patch}");
        // Extreme drift clamps to 2-day floor.
        let h_extreme = adaptive_half_life_ms(h0, 20.0, DRIFT_HALF_LIFE_GAMMA, DRIFT_MIN_HALF_LIFE_MS);
        assert_eq!(h_extreme, DRIFT_MIN_HALF_LIFE_MS);
        // Welford wrapper reacts to sudden shift in the recent ring.
        let mut w = Welford::default();
        for _ in 0..20 {
            w.push(1.0, 4);
        }
        w.push(1.1, 4);
        for _ in 0..4 {
            w.push(6.0, 4);
        }
        assert!(w.drift_z() > 1.5);
        assert!(w.adaptive_half_life_ms(h0) < h0);
    }

    #[test]
    fn bank_internal_cohesion_and_keff_behave_consistently() {
        let e1 = [1.0f32, 0.0, 0.0];
        let e2 = [0.0f32, 1.0, 0.0];
        let e3 = [0.0f32, 0.0, 1.0];
        let ortho_c = bank_internal_cohesion(&[&e1, &e2, &e3]);
        assert!(ortho_c.abs() < 1e-6, "orthogonal cohesion={ortho_c}");

        let dup_c = bank_internal_cohesion(&[&e1, &e1, &e1]);
        assert!((dup_c - 0.95).abs() < 1e-6, "identical clamped cohesion={dup_c}");

        assert_eq!(gumbel_expected_max_keff(0, 0.5), 0.0);
        assert_eq!(gumbel_expected_max_keff(1, 0.5), 0.0);

        let k = 64usize;
        let iid = gumbel_expected_max_keff(k, 0.0);
        let expected_iid = ((2.0 * (k as f32).ln()).sqrt() - 0.5772 / (k as f32)).max(0.0);
        assert!((iid - expected_iid).abs() < 1e-6);

        let corr = gumbel_expected_max_keff(k, 0.90);
        assert!(corr > 0.0 && corr < iid, "corr={corr} iid={iid}");
    }

    #[test]
    fn spherical_beta_bounds_and_arcsine_consistency() {
        assert_eq!(spherical_beta_expected_max_keff(0, 2, 0.0), 0.0);
        assert_eq!(spherical_beta_expected_max_keff(1, 2, 0.0), 0.0);
        assert_eq!(spherical_beta_expected_max_keff(56, 0, 0.0), 0.0);
        assert!((spherical_beta_expected_max_keff(56, 2, 0.0) - 1.0).abs() < 1e-6);
        assert!((spherical_beta_expected_max_keff(6, 2, 0.0) - 1.0).abs() < 1e-6);

        // Q=3 exact Beta(0.5, 0.5) check: F^{-1}(p) = sin^2(pi * p / 2)
        let b_3_56 = spherical_beta_expected_max_keff(56, 3, 0.0);
        let p = 1.0 - 2.0 / (56.0 * 3.0);
        let exact_x = (std::f64::consts::FRAC_PI_2 * p).sin().powi(2);
        let exact_b = (2.0 * exact_x).sqrt() as f32;
        assert!((b_3_56 - exact_b).abs() < 1e-5, "b_3_56={b_3_56} exact={exact_b}");
        assert!(b_3_56 < std::f32::consts::SQRT_2);

        for q in 2..=8usize {
            let bound = ((q - 1) as f32).sqrt();
            let v6 = spherical_beta_expected_max(6, q);
            let v56 = spherical_beta_expected_max(56, q);
            assert!(v6 <= bound + 1e-5 && v56 <= bound + 1e-5, "q={q} v6={v6} v56={v56}");
            if q >= 3 {
                assert!(v56 > v6, "q={q} monotonicity v56={v56} v6={v6}");
            }
        }
        assert!(spherical_beta_expected_max(56, 1) > spherical_beta_expected_max(6, 1));
    }
}

/// Standard normal inverse CDF (Acklam rational approximation, max error < 1.2e-7).
fn norm_inv_cdf(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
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
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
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

fn ln_gamma(z: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * z).sin().abs().ln()
            - ln_gamma(1.0 - z)
    } else {
        let zm1 = z - 1.0;
        let mut x = COEF[0];
        for (i, &c) in COEF.iter().enumerate().skip(1) {
            x += c / (zm1 + i as f64);
        }
        let t = zm1 + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
    }
}

fn beta_cf(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-13;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (bt * beta_cf(x, a, b) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - bt * beta_cf(1.0 - x, b, a) / b).clamp(0.0, 1.0)
    }
}

fn beta_inv_cdf(p: f64, a: f64, b: f64) -> f64 {
    let p = p.clamp(0.0, 1.0);
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let mut lo = 0.0;
    let mut hi = 1.0;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        if regularized_incomplete_beta(mid, a, b) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Finite-DOF Spherical-Beta expected maximum `B(K, Q)` correcting bounded support `<= sqrt(Q - 1)`
/// after row standardization (`Q >= 2`) and intra-bank correlation (`cohesion` in `[0, 0.95]`).
pub fn spherical_beta_expected_max_keff(k: usize, q: usize, bank_cohesion: f32) -> f32 {
    if k <= 1 || q == 0 {
        return 0.0;
    }
    let indep_frac = (1.0 - bank_cohesion.clamp(0.0, 0.95)).clamp(0.10, 1.0);
    let k_eff = 1.0 + ((k - 1) as f64) * (indep_frac as f64);
    if k_eff <= 1.0 + 1e-5 {
        return 0.0;
    }
    if q == 1 {
        let p = ((k_eff - 0.375) / (k_eff + 0.25)).clamp(0.5, 1.0 - 1e-12);
        return norm_inv_cdf(p).max(0.0) as f32;
    }
    if q == 2 {
        return 1.0;
    }
    let n_eff = (k_eff * (q as f64)).max(3.0);
    let p = (1.0 - 2.0 / n_eff).clamp(0.5, 1.0 - 1e-12);
    let x = beta_inv_cdf(p, 0.5, ((q - 2) as f64) * 0.5);
    (((q - 1) as f64) * x).sqrt() as f32
}

/// Convenience wrapper for [`spherical_beta_expected_max_keff`] assuming zero intra-bank cohesion.
pub fn spherical_beta_expected_max(k: usize, q: usize) -> f32 {
    spherical_beta_expected_max_keff(k, q, 0.0)
}

/// Pairwise cosine cohesion of an embedding bank (`0.0..=0.95`), deterministically strided above 64 items.
pub fn bank_internal_cohesion(vectors: &[&[f32]]) -> f32 {
    let valid: Vec<(&[f32], f32)> = vectors
        .iter()
        .copied()
        .filter_map(|v| {
            if v.is_empty() {
                return None;
            }
            let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
            if !norm_sq.is_finite() || norm_sq <= 1e-24 {
                None
            } else {
                Some((v, norm_sq.sqrt()))
            }
        })
        .collect();
    let total = valid.len();
    if total < 2 {
        return 0.0;
    }
    let sample: Vec<(&[f32], f32)> = if total > 64 {
        (0..64)
            .map(|s| valid[(s * (total - 1)) / 63])
            .collect()
    } else {
        valid
    };
    let n = sample.len();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for i in 0..n {
        let (vi, ni) = sample[i];
        for j in (i + 1)..n {
            let (vj, nj) = sample[j];
            let d = vi.len().min(vj.len());
            let mut dot = 0.0f64;
            for kk in 0..d {
                dot += (vi[kk] as f64) * (vj[kk] as f64);
            }
            let cos = dot / ((ni as f64) * (nj as f64));
            if cos.is_finite() {
                sum += cos;
                cnt += 1;
            }
        }
    }
    if cnt == 0 {
        0.0
    } else {
        ((sum / cnt as f64) as f32).clamp(0.0, 0.95)
    }
}

/// Effective-count Gumbel expected maximum correcting for intra-bank correlation (`cohesion` in `[0, 0.95]`).
pub fn gumbel_expected_max_keff(k: usize, bank_cohesion: f32) -> f32 {
    if k <= 1 {
        return 0.0;
    }
    let indep_frac = (1.0 - bank_cohesion.clamp(0.0, 0.95)).clamp(0.10, 1.0);
    let k_eff = 1.0 + ((k - 1) as f32) * indep_frac;
    if k_eff <= 1.0 + 1e-5 {
        return 0.0;
    }
    ((2.0 * k_eff.ln()).sqrt() - 0.5772 / k_eff.max(2.0)).max(0.0)
}
