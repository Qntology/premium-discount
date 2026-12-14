//! Zero-extra-dot-product streaming ring-buffer cosine moment tracker (`S_1, S_2`) and
//! Hutch++ trace estimator for deterministic adaptive semantic NMS thresholds (`mu + 3*sigma`).

/// Pairwise cosine at or above this is treated as an evident duplicate (surface match /
/// repeated command) and censored out of the background distribution used by
/// [`RingMomentTracker::adaptive_tau_robust`]. Mirrors the cross-audit gate (cos ≥ 0.88).
pub const DUPLICATE_CENSOR_COS: f32 = 0.88;

/// Hard upper bound of the robust adaptive threshold (replaces the old 0.995 saturation cap
/// that disabled duplicate suppression once contaminated pairs inflated σ).
pub const CENSORED_TAU_CAP: f32 = 0.95;

/// Slack on the censor boundary when *removing*: push and eviction compute the same dot through
/// different summation orders, so a pair pushed just under `DUPLICATE_CENSOR_COS` can be recomputed
/// just above it. Without the slack it would never leave `bg` and the background would drift stale.
pub const CENSOR_SLACK: f32 = 1e-6;

/// Normal-consistency factor converting a median absolute deviation to an σ estimate.
pub const MAD_TO_SD: f64 = 1.4826;

/// Number of left-tail σ above the background median the robust threshold sits at.
pub const MAD_SIGMAS: f64 = 3.0;

/// Background pairs below this count carry no order statistics, and the threshold stays on `base_tau`.
pub const MIN_BG_PAIRS: usize = 8;

/// Median of `sorted` (ascending). Even lengths take the mean of the two central values.
pub fn median_sorted(sorted: &[f32]) -> Option<f64> {
    let n = sorted.len();
    if n == 0 {
        return None;
    }
    let lo = sorted[(n - 1) / 2] as f64;
    let hi = sorted[n / 2] as f64;
    Some((lo + hi) / 2.0)
}

/// Removes the occurrence nearest to `v` within `tolerance` (push and eviction recompute the same
/// dot independently, so the last bits may differ); `false` when nothing is that close.
pub fn remove_nearest(sorted: &mut Vec<f32>, v: f32, tolerance: f32) -> bool {
    let at = match sorted.binary_search_by(|x| x.partial_cmp(&v).unwrap_or(std::cmp::Ordering::Equal)) {
        Ok(i) => i,
        Err(i) => {
            let mut best: Option<usize> = None;
            for j in i.saturating_sub(1)..=(i + 1).min(sorted.len().saturating_sub(1)) {
                if (sorted[j] - v).abs() <= tolerance && best.is_none_or(|b| (sorted[j] - v).abs() < (sorted[b] - v).abs()) {
                    best = Some(j);
                }
            }
            match best {
                Some(j) => j,
                None => return false,
            }
        }
    };
    sorted.remove(at);
    true
}

/// Tracks off-diagonal pairwise cosine sum `S_1 = sum_{i != j} cos(x_i, x_j)` and
/// sum-of-squares `S_2 = sum_{i != j} cos(x_i, x_j)^2` incrementally in `f64`.
///
/// Also keeps the censored background pairs — the unordered pairs with `cos < DUPLICATE_CENSOR_COS`
/// in a sorted list — so a median + left-tail MAD threshold can be read off them. Order statistics
/// cannot come out of sums: the duplicates that must be flagged are exactly the values inflating σ.
#[derive(Debug, Clone)]
pub struct RingMomentTracker {
    pub s1: f64,
    pub s2: f64,
    pub count: usize,
    pub updates_since_resync: usize,
    pub resync_interval: usize,
    /// Censored background cosines (one entry per unordered pair), ascending whenever `bg_dirty` is
    /// `false`. Pushes append in O(1) and the list is sorted once per read, so a growing pool costs
    /// O(P log P) per threshold, not O(P) per pair.
    pub bg: Vec<f32>,
    pub bg_dirty: bool,
    /// `false` after a dual-covariance resync (`m > d`), which never materializes pairwise dots,
    /// so `bg` cannot be reproduced exactly there.
    pub bg_censurable: bool,
}

impl Default for RingMomentTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl RingMomentTracker {
    pub const DEFAULT_RESYNC_INTERVAL: usize = 4096;

    pub fn new() -> Self {
        Self::with_resync_interval(Self::DEFAULT_RESYNC_INTERVAL)
    }

    pub fn with_resync_interval(resync_interval: usize) -> Self {
        Self {
            s1: 0.0,
            s2: 0.0,
            count: 0,
            updates_since_resync: 0,
            resync_interval: resync_interval.max(1),
            bg: Vec::new(),
            bg_dirty: false,
            bg_censurable: true,
        }
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn needs_resync(&self) -> bool {
        self.updates_since_resync >= self.resync_interval
    }

    pub fn clear(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
        self.count = 0;
        self.updates_since_resync = 0;
        self.bg.clear();
        self.bg_dirty = false;
        self.bg_censurable = true;
    }

    /// Incorporates a newly admitted vector using its already-computed cosines against the `count` existing vectors.
    #[inline]
    pub fn push_with_existing_dots(&mut self, dots_against_existing: &[f32]) {
        let mut add1 = 0.0f64;
        let mut add2 = 0.0f64;
        for &d in dots_against_existing {
            if !d.is_finite() {
                continue;
            }
            let df = d as f64;
            add1 += df;
            add2 += df * df;
            if self.bg_censurable && d < DUPLICATE_CENSOR_COS {
                self.bg.push(d);
                self.bg_dirty = true;
            }
        }
        self.s1 += 2.0 * add1;
        self.s2 += 2.0 * add2;
        self.count += 1;
        self.updates_since_resync += 1;
    }

    /// Removes an expired vector using its cosines against the remaining `count - 1` active vectors.
    #[inline]
    pub fn remove_with_remaining_dots(&mut self, dots_against_remaining: &[f32]) {
        if self.count == 0 {
            return;
        }
        let mut sub1 = 0.0f64;
        let mut sub2 = 0.0f64;
        for &d in dots_against_remaining {
            if d.is_finite() {
                let df = d as f64;
                sub1 += df;
                sub2 += df * df;
                if d < DUPLICATE_CENSOR_COS + CENSOR_SLACK {
                    self.sort_bg();
                    remove_nearest(&mut self.bg, d, CENSOR_SLACK);
                }
            }
        }
        self.count -= 1;
        if self.count <= 1 {
            self.s1 = 0.0;
            self.s2 = 0.0;
            self.bg.clear();
            self.bg_dirty = false;
        } else {
            self.s1 -= 2.0 * sub1;
            self.s2 = (self.s2 - 2.0 * sub2).max(0.0);
        }
        self.updates_since_resync += 1;
    }

    /// Recomputes exact `(S_1, S_2)` from raw vectors (normalizing in `f64`), using the dual covariance
    /// identity `Tr((X X^T)^2) = ||X^T X||_F^2` when `M > D` and exact pairwise dots when `M <= D`.
    pub fn exact_resync_from_vectors(&mut self, vecs: &[&[f32]]) {
        let m = vecs.len();
        self.count = m;
        self.updates_since_resync = 0;
        self.bg.clear();
        self.bg_dirty = false;
        self.bg_censurable = true;
        if m < 2 {
            self.s1 = 0.0;
            self.s2 = 0.0;
            return;
        }
        let d = vecs.iter().map(|v| v.len()).min().unwrap_or(0);
        if d == 0 {
            self.s1 = 0.0;
            self.s2 = 0.0;
            return;
        }

        // L2-normalize vectors in f64 (zero/non-finite vectors stay 0).
        let mut norm_vecs = vec![0.0f64; m * d];
        let mut diag_sq_sum = 0.0f64;
        let mut diag_fourth_sum = 0.0f64;
        for (i, v) in vecs.iter().enumerate() {
            let mut nsq = 0.0f64;
            for &x in &v[..d] {
                if x.is_finite() {
                    nsq += (x as f64) * (x as f64);
                }
            }
            if nsq > 1e-24 {
                let inv = 1.0 / nsq.sqrt();
                let dst = &mut norm_vecs[i * d..(i + 1) * d];
                for k in 0..d {
                    let x = v[k];
                    dst[k] = if x.is_finite() { (x as f64) * inv } else { 0.0 };
                }
                diag_sq_sum += 1.0;
                diag_fourth_sum += 1.0;
            }
        }

        if m > d {
            // Dual covariance path: O(M * D^2) instead of O(M^2 * D)
            let mut sum_vec = vec![0.0f64; d];
            let mut cov = vec![0.0f64; d * d];
            for i in 0..m {
                let row = &norm_vecs[i * d..(i + 1) * d];
                for k in 0..d {
                    let xk = row[k];
                    sum_vec[k] += xk;
                    for l in k..d {
                        cov[k * d + l] += xk * row[l];
                    }
                }
            }
            let sum_norm_sq: f64 = sum_vec.iter().map(|&x| x * x).sum();
            let mut cov_frob_sq = 0.0f64;
            for k in 0..d {
                let diag = cov[k * d + k];
                cov_frob_sq += diag * diag;
                for l in (k + 1)..d {
                    let v = cov[k * d + l];
                    cov_frob_sq += 2.0 * v * v;
                }
            }
            self.s1 = sum_norm_sq - diag_sq_sum;
            self.s2 = (cov_frob_sq - diag_fourth_sum).max(0.0);
            // The covariance path never materializes pairwise dots, so censoring cannot be
            // reproduced exactly here.
            self.bg_censurable = false;
        } else {
            // Exact pairwise path: O(M^2 * D)
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut bg: Vec<f32> = Vec::with_capacity(m * m / 2);
            for a in 0..m {
                let ra = &norm_vecs[a * d..(a + 1) * d];
                for b in (a + 1)..m {
                    let rb = &norm_vecs[b * d..(b + 1) * d];
                    let mut dot = 0.0f64;
                    for k in 0..d {
                        dot += ra[k] * rb[k];
                    }
                    s1 += 2.0 * dot;
                    s2 += 2.0 * dot * dot;
                    if (dot as f32) < DUPLICATE_CENSOR_COS {
                        bg.push(dot as f32);
                    }
                }
            }
            self.s1 = s1;
            self.s2 = s2.max(0.0);
            bg.sort_by(f32::total_cmp);
            self.bg = bg;
            self.bg_dirty = false;
        }
    }

    /// Returns `(mean, population_sd)` across all ordered pairs `(i != j)`.
    #[inline]
    pub fn mean_and_sd(&self) -> Option<(f64, f64)> {
        if self.count < 2 {
            return None;
        }
        let n_pairs = (self.count as f64) * ((self.count - 1) as f64);
        let mu = self.s1 / n_pairs;
        let var = (self.s2 / n_pairs - mu * mu).max(0.0);
        Some((mu, var.sqrt()))
    }

    /// Computes `clamp(mu + 3*sigma, base_tau, 0.995)`, returning `base_tau` when `count < 8`.
    #[inline]
    pub fn adaptive_tau(&self, base_tau: f32) -> f32 {
        if self.count < 8 {
            return base_tau;
        }
        let Some((mu, sd)) = self.mean_and_sd() else {
            return base_tau;
        };
        ((mu + 3.0 * sd) as f32).clamp(base_tau, 0.995)
    }

    /// Keeps `bg` ascending; called once before any order statistic rather than per push.
    pub fn sort_bg(&mut self) {
        if self.bg_dirty {
            self.bg.sort_by(f32::total_cmp);
            self.bg_dirty = false;
        }
    }

    /// Robust censored threshold: `clamp(median(P_bg) + 3 · 1.4826 · MAD⁻(P_bg), base_tau, 0.95)`
    /// over background pairs only (`P_bg = {cos < DUPLICATE_CENSOR_COS}`), where `MAD⁻` is the median
    /// of the *left* deviations `{m − s | s <= m}`. Plain μ+3σ suffers a masking breakdown — the
    /// duplicates it must flag are the very pairs inflating σ, driving τ to the 0.995 cap and
    /// collapsing paraphrase suppression to 0%. A symmetric MAD still leans on the duplicate cluster
    /// (it drags the centre once the cluster passes a quarter of the mass); reading only the left
    /// slope of the background mode cannot be pulled by it. Falls back to `base_tau` (suppression is
    /// already most aggressive there) when fewer than 8 vectors, the resync path skipped censoring,
    /// or fewer than [`MIN_BG_PAIRS`] background pairs remain.
    pub fn adaptive_tau_robust(&mut self, base_tau: f32) -> f32 {
        if self.count < 8 || !self.bg_censurable {
            return base_tau;
        }
        self.sort_bg();
        if self.bg.len() < MIN_BG_PAIRS {
            return base_tau;
        }
        let med = match median_sorted(&self.bg) {
            Some(m) => m,
            None => return base_tau,
        };
        // Reversal leaves a median untouched, so the median of {med − s | s <= med} is med minus the
        // median of the sorted left prefix — no allocation.
        let left_cnt = self.bg.partition_point(|&s| (s as f64) <= med);
        let mad_minus = match median_sorted(&self.bg[..left_cnt]) {
            Some(m) => med - m,
            None => return base_tau,
        };
        ((med + MAD_SIGMAS * MAD_TO_SD * mad_minus) as f32).clamp(base_tau, CENSORED_TAU_CAP)
    }

    /// Hutch++ (Meyer et al., SIAM SOSA 2021) unbiased stochastic trace estimator for `Tr((U U^T)^2)`.
    pub fn hutch_pp_trace_sq(vecs: &[&[f32]], num_queries: usize, seed: u64) -> f64 {
        let m = vecs.len();
        let d = vecs.iter().map(|v| v.len()).min().unwrap_or(0);
        if m == 0 || d == 0 {
            return 0.0;
        }
        let q_budget = num_queries.max(6);
        let k_sub = (q_budget / 3).max(2).min(d);
        let k_rem = (q_budget - 2 * k_sub).max(2);

        // Normalize rows into [m, d]
        let mut u = vec![0.0f64; m * d];
        for (i, v) in vecs.iter().enumerate() {
            let mut nsq = 0.0f64;
            for &x in &v[..d] {
                if x.is_finite() {
                    nsq += (x as f64) * (x as f64);
                }
            }
            if nsq > 1e-24 {
                let inv = 1.0 / nsq.sqrt();
                for j in 0..d {
                    let x = v[j];
                    u[i * d + j] = if x.is_finite() { (x as f64) * inv } else { 0.0 };
                }
            }
        }

        // Helper: apply A = U^T U (D x D) to vector x in R^D in O(M * D)
        let apply_cov = |x: &[f64]| -> Vec<f64> {
            let mut ux = vec![0.0f64; m];
            for i in 0..m {
                let row = &u[i * d..(i + 1) * d];
                let mut s = 0.0f64;
                for j in 0..d {
                    s += row[j] * x[j];
                }
                ux[i] = s;
            }
            let mut y = vec![0.0f64; d];
            for i in 0..m {
                let row = &u[i * d..(i + 1) * d];
                let c = ux[i];
                for j in 0..d {
                    y[j] += c * row[j];
                }
            }
            y
        };

        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_rad = || -> f64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if (rng >> 63) == 0 {
                1.0
            } else {
                -1.0
            }
        };

        // Sketch Y = C S in R^{D x k_sub}, orthonormalize into Q via modified Gram-Schmidt
        let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(k_sub);
        for _ in 0..k_sub {
            let s: Vec<f64> = (0..d).map(|_| next_rad()).collect();
            let mut y = apply_cov(&s);
            for q in &q_cols {
                let dot: f64 = y.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for j in 0..d {
                    y[j] -= dot * q[j];
                }
            }
            let nrm = y.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if nrm > 1e-12 {
                let inv = 1.0 / nrm;
                for v in &mut y {
                    *v *= inv;
                }
                q_cols.push(y);
            }
        }

        // Exact low-rank trace sum_{q in Q} ||C q||_2^2? Actually Tr((U^T U)^2) = Tr(C^2):
        // Tr(Q^T C^2 Q) = sum_i ||C q_i||^2
        let mut trace_q = 0.0f64;
        for q in &q_cols {
            let cq = apply_cov(q);
            trace_q += cq.iter().map(|&v| v * v).sum::<f64>();
        }

        // Residual trace on (I - Q Q^T) C^2 (I - Q Q^T)
        let mut trace_res = 0.0f64;
        for _ in 0..k_rem {
            let mut g: Vec<f64> = (0..d).map(|_| next_rad()).collect();
            for q in &q_cols {
                let dot: f64 = g.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                for j in 0..d {
                    g[j] -= dot * q[j];
                }
            }
            let cg = apply_cov(&g);
            trace_res += cg.iter().map(|&v| v * v).sum::<f64>();
        }
        trace_q + (trace_res / (k_rem as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_unit_vecs(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut s = seed ^ 0x517cc1b727220a95;
        (0..n)
            .map(|_| {
                let mut v = Vec::with_capacity(dim);
                let mut nsq = 0.0f64;
                for _ in 0..dim {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let x = ((s >> 40) as f32 / (1u32 << 24) as f32) - 0.5;
                    v.push(x);
                    nsq += (x as f64) * (x as f64);
                }
                let inv = 1.0 / nsq.sqrt();
                for x in &mut v {
                    *x = ((*x as f64) * inv) as f32;
                }
                v
            })
            .collect()
    }

    #[test]
    fn incremental_ring_moments_match_exact_over_streaming_ticks() {
        let pool = det_unit_vecs(120, 64, 11);
        let mut active: Vec<&[f32]> = Vec::new();
        let mut tracker = RingMomentTracker::with_resync_interval(4096);

        for tick in 0..120usize {
            let v = &pool[tick];
            let dots: Vec<f32> = active
                .iter()
                .map(|&a| a.iter().zip(v.iter()).map(|(x, y)| x * y).sum())
                .collect();
            tracker.push_with_existing_dots(&dots);
            active.push(v);

            if active.len() > 35 {
                let evicted = active.remove(0);
                let rem_dots: Vec<f32> = active
                    .iter()
                    .map(|&a| a.iter().zip(evicted.iter()).map(|(x, y)| x * y).sum())
                    .collect();
                tracker.remove_with_remaining_dots(&rem_dots);
            }

            if active.len() >= 8 {
                let mut exact = RingMomentTracker::new();
                exact.exact_resync_from_vectors(&active);
                let tau_inc = tracker.adaptive_tau(0.6);
                let tau_exact = exact.adaptive_tau(0.6);
                assert!(
                    (tau_inc - tau_exact).abs() < 1e-6,
                    "tick={tick} tau_inc={tau_inc} tau_exact={tau_exact}"
                );
            }
        }
    }

    #[test]
    fn dual_covariance_and_exact_pairwise_resync_match_and_var_is_non_negative() {
        // Test M > D (dual covariance path) vs M == D identical-vector edge case (var ~ 0)
        let vecs = det_unit_vecs(96, 32, 77);
        let refs: Vec<&[f32]> = vecs.iter().map(|v| v.as_slice()).collect();
        let mut t_dual = RingMomentTracker::new();
        t_dual.exact_resync_from_vectors(&refs);

        let (mu, sd) = t_dual.mean_and_sd().unwrap();
        let norms: Vec<f64> = refs
            .iter()
            .map(|r| r.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt())
            .collect();
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for i in 0..refs.len() {
            for j in (i + 1)..refs.len() {
                let d: f64 = refs[i]
                    .iter()
                    .zip(refs[j].iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>()
                    / (norms[i] * norms[j]);
                s1 += 2.0 * d;
                s2 += 2.0 * d * d;
            }
        }
        let n_pairs = (refs.len() * (refs.len() - 1)) as f64;
        let want_mu = s1 / n_pairs;
        let want_sd = (s2 / n_pairs - want_mu * want_mu).max(0.0).sqrt();
        assert!((mu - want_mu).abs() < 1e-12);
        assert!((sd - want_sd).abs() < 1e-12);

        // Identical vectors: var must clamp safely to >= 0 (no NaN)
        let dup = vec![refs[0]; 40];
        let mut t_dup = RingMomentTracker::new();
        t_dup.exact_resync_from_vectors(&dup);
        let tau = t_dup.adaptive_tau(0.6);
        assert!(tau.is_finite() && (tau - 0.995).abs() < 1e-6);

        // Hutch++ estimate is within reasonable accuracy on M=96, D=32
        let hpp = RingMomentTracker::hutch_pp_trace_sq(&refs, 36, 123);
        let exact_tr_sq = s2 + 96.0;
        assert!((hpp - exact_tr_sq).abs() / exact_tr_sq < 0.15, "hpp={hpp} exact={exact_tr_sq}");
    }

    #[test]
    fn censored_tau_survives_duplicate_contamination_where_plain_tau_saturates() {
        // Bimodal pool (cross-audit 취약점 B): background pairs ~0.55 ± 0.03, evident duplicate
        // pairs ~0.92-0.95 at 15% of all pairs. Plain mu + 3*sigma inflates past the duplicate
        // cluster (saturation near the 0.995 cap -> suppression recall collapses); the censored
        // estimator reads only the background tail and stays below the duplicate band.
        let n = 12usize;
        let is_dup = |i: usize| i >= 7;
        let dot = |i: usize, j: usize| -> f32 {
            let (a, b) = (i.max(j), i.min(j));
            if is_dup(a) && is_dup(b) {
                0.92 + 0.004 * ((a + b) % 8) as f32
            } else {
                0.40 + 0.02 * ((a * 5 + b * 3) % 16) as f32
            }
        };
        let mut t = RingMomentTracker::with_resync_interval(4096);
        for i in 0..n {
            let dots: Vec<f32> = (0..i).map(|j| dot(i, j)).collect();
            t.push_with_existing_dots(&dots);
        }
        let plain = t.adaptive_tau(0.6);
        let robust = t.adaptive_tau_robust(0.6);
        assert!(plain >= 0.95, "uncensored estimate must saturate on a contaminated pool: {plain}");
        // The pass invariant is functional, not a fixed number: above every background pair (no false
        // suppression) and below the duplicate band (recall intact).
        assert!(
            robust > 0.70 && robust < 0.92,
            "robust tau {robust} must clear the 0.40..0.70 background and stay under the 0.92+ duplicate band"
        );
        assert!(robust < plain, "censoring must lower the threshold: robust={robust} plain={plain}");

        // Cold-start and census-unavailable fallbacks stay on base_tau.
        let mut tiny = RingMomentTracker::new();
        for i in 0..7usize {
            let dots: Vec<f32> = (0..i).map(|j| dot(i, j)).collect();
            tiny.push_with_existing_dots(&dots);
        }
        assert_eq!(tiny.adaptive_tau_robust(0.6), 0.6);

        // Incremental push/remove bookkeeping matches an exact pairwise resync of the same pool.
        let mut again = RingMomentTracker::new();
        for i in 0..n {
            let dots: Vec<f32> = (0..i).map(|j| dot(i, j)).collect();
            again.push_with_existing_dots(&dots);
        }
        // `bg` is ascending only after a read sorts it, so put both through the same sort.
        again.sort_bg();
        t.sort_bg();
        assert_eq!(again.bg, t.bg);

        // Half the pairs in the duplicate cluster: a symmetric MAD is dragged by the right mode,
        // the left-tail read keeps τ inside the gap (report P0-1 pass invariant, 10..50% contamination).
        let heavy_dup = |i: usize| i >= 4;
        let heavy = |i: usize, j: usize| -> f32 {
            let (a, b) = (i.max(j), i.min(j));
            if heavy_dup(a) && heavy_dup(b) {
                0.90 + 0.004 * ((a + b) % 8) as f32
            } else {
                0.40 + 0.02 * ((a * 5 + b * 3) % 16) as f32
            }
        };
        let mut t_heavy = RingMomentTracker::new();
        for i in 0..n {
            let dots: Vec<f32> = (0..i).map(|j| heavy(i, j)).collect();
            t_heavy.push_with_existing_dots(&dots);
        }
        let dup_items = (n - 4) as f64;
        let share = dup_items * (dup_items - 1.0) / ((n * (n - 1)) as f64);
        assert!(share > 0.4, "the heavy pool must carry a >40% duplicate pair share, got {share}");
        let tau_heavy = t_heavy.adaptive_tau_robust(0.6);
        assert!(
            tau_heavy > 0.70 && tau_heavy < 0.90,
            "at half the pool duplicated tau {tau_heavy} must still sit between the background (max 0.70) and the duplicate band (>= 0.90)"
        );
    }

    #[test]
    fn incremental_censored_tau_matches_exact_over_streaming_ticks() {
        let mut pool = det_unit_vecs(120, 64, 11);
        // Seed evident duplicates (cos == 1 against their source vector) into the censor band.
        for i in 100..120 {
            pool[i] = pool[i - 93].clone();
        }
        let mut active: Vec<&[f32]> = Vec::new();
        let mut tracker = RingMomentTracker::with_resync_interval(4096);

        for tick in 0..120usize {
            let v = &pool[tick];
            let dots: Vec<f32> = active
                .iter()
                .map(|&a| a.iter().zip(v.iter()).map(|(x, y)| x * y).sum())
                .collect();
            tracker.push_with_existing_dots(&dots);
            active.push(v);

            if active.len() > 35 {
                let evicted = active.remove(0);
                let rem_dots: Vec<f32> = active
                    .iter()
                    .map(|&a| a.iter().zip(evicted.iter()).map(|(x, y)| x * y).sum())
                    .collect();
                tracker.remove_with_remaining_dots(&rem_dots);
            }

            if active.len() >= 8 {
                let mut exact = RingMomentTracker::new();
                exact.exact_resync_from_vectors(&active);
                let tau_inc = tracker.adaptive_tau_robust(0.6);
                let tau_exact = exact.adaptive_tau_robust(0.6);
                assert!(
                    (tau_inc - tau_exact).abs() < 1e-6,
                    "tick={tick} tau_inc={tau_inc} tau_exact={tau_exact}"
                );
            }
        }
    }
}
