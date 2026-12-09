//! Zero-extra-dot-product streaming ring-buffer cosine moment tracker (`S_1, S_2`) and
//! Hutch++ trace estimator for deterministic adaptive semantic NMS thresholds (`mu + 3*sigma`).

/// Tracks off-diagonal pairwise cosine sum `S_1 = sum_{i != j} cos(x_i, x_j)` and
/// sum-of-squares `S_2 = sum_{i != j} cos(x_i, x_j)^2` incrementally in `f64`.
#[derive(Debug, Clone)]
pub struct RingMomentTracker {
    pub s1: f64,
    pub s2: f64,
    pub count: usize,
    pub updates_since_resync: usize,
    pub resync_interval: usize,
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
    }

    /// Incorporates a newly admitted vector using its already-computed cosines against the `count` existing vectors.
    #[inline]
    pub fn push_with_existing_dots(&mut self, dots_against_existing: &[f32]) {
        let mut add1 = 0.0f64;
        let mut add2 = 0.0f64;
        for &d in dots_against_existing {
            if d.is_finite() {
                let df = d as f64;
                add1 += df;
                add2 += df * df;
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
            }
        }
        self.count -= 1;
        if self.count <= 1 {
            self.s1 = 0.0;
            self.s2 = 0.0;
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
        } else {
            // Exact pairwise path: O(M^2 * D)
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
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
                }
            }
            self.s1 = s1;
            self.s2 = s2.max(0.0);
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
}
