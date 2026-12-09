//! Gallery-cached Cross-Domain Similarity Local Scaling (`CSLS`) and Querybank Normalization
//! (`QB-Norm`) for hubness suppression in multilingual dense retrieval without re-training.

/// Computes per-document mean top-`k` cosine similarity `r_T(d)` across gallery vectors.
///
/// Only the document-side neighborhood density `r_T(d)` is needed at query time because the
/// query-side term `r_S(q)` is constant across all documents for a single query.
pub fn compute_gallery_rt(vectors: &[&[f32]], k_neighbors: usize) -> Vec<f32> {
    let n = vectors.len();
    if n <= 1 || k_neighbors == 0 {
        return vec![0.0; n];
    }
    let k = k_neighbors.min(n - 1);
    let mut rt = vec![0.0f32; n];
    let mut sims = Vec::with_capacity(n - 1);
    let norms: Vec<f64> = vectors
        .iter()
        .map(|v| {
            v.iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    for i in 0..n {
        if vectors[i].is_empty() || norms[i] <= 1e-12 || !norms[i].is_finite() {
            continue;
        }
        sims.clear();
        for j in 0..n {
            if i == j || vectors[j].is_empty() || norms[j] <= 1e-12 || !norms[j].is_finite() {
                continue;
            }
            let d = vectors[i].len().min(vectors[j].len());
            let mut dot = 0.0f64;
            for t in 0..d {
                dot += (vectors[i][t] as f64) * (vectors[j][t] as f64);
            }
            let c = (dot / (norms[i] * norms[j])) as f32;
            if c.is_finite() {
                sims.push(c);
            }
        }
        if sims.is_empty() {
            continue;
        }
        let take = k.min(sims.len());
        if take < sims.len() {
            let nth = take - 1;
            sims.select_nth_unstable_by(nth, |a, b| b.total_cmp(a));
        }
        let sum: f64 = sims[..take].iter().map(|&v| v as f64).sum();
        rt[i] = (sum / (take as f64)) as f32;
    }
    rt
}

/// Evaluates query-document CSLS score using pre-cached gallery `r_T(d)` (0 extra inner products).
#[inline]
pub fn csls_score(cos_qd: f32, doc_rt: f32) -> f32 {
    2.0 * cos_qd - doc_rt
}

/// Reference query-bank per-key statistics for Querybank Normalization (`QB-Norm`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct QbNormStats {
    pub mean: Vec<f32>,
    pub sd: Vec<f32>,
}

impl QbNormStats {
    const MIN_SD: f64 = 1e-4;

    /// Fits per-key mean and population standard deviation from `key_vecs` against `query_bank`.
    pub fn fit(key_vecs: &[&[f32]], query_bank: &[&[f32]]) -> Self {
        let k_len = key_vecs.len();
        if k_len == 0 || query_bank.is_empty() {
            return Self {
                mean: vec![0.0; k_len],
                sd: vec![1.0; k_len],
            };
        }
        let mut mean = Vec::with_capacity(k_len);
        let mut sd = Vec::with_capacity(k_len);
        for kv in key_vecs {
            let kn = kv
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            if kv.is_empty() || kn <= 1e-12 || !kn.is_finite() {
                mean.push(0.0);
                sd.push(1.0);
                continue;
            }
            let mut sum = 0.0f64;
            let mut sq = 0.0f64;
            let mut cnt = 0usize;
            for qv in query_bank {
                let qn = qv
                    .iter()
                    .map(|&x| (x as f64) * (x as f64))
                    .sum::<f64>()
                    .sqrt();
                if qv.is_empty() || qn <= 1e-12 || !qn.is_finite() {
                    continue;
                }
                let d = kv.len().min(qv.len());
                let mut dot = 0.0f64;
                for t in 0..d {
                    dot += (kv[t] as f64) * (qv[t] as f64);
                }
                let cos = dot / (kn * qn);
                if cos.is_finite() {
                    sum += cos;
                    sq += cos * cos;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                mean.push(0.0);
                sd.push(1.0);
            } else {
                let mu = sum / (cnt as f64);
                let var = (sq / (cnt as f64) - mu * mu).max(0.0);
                mean.push(mu as f32);
                sd.push(var.sqrt().max(Self::MIN_SD) as f32);
            }
        }
        Self { mean, sd }
    }

    /// Z-normalizes raw per-key cosine scores using the fitted query-bank reference statistics.
    pub fn normalize_key_scores(&self, raw_scores: &[f32]) -> Vec<f32> {
        raw_scores
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                let mu = self.mean.get(i).copied().unwrap_or(0.0);
                let sd = self.sd.get(i).copied().unwrap_or(1.0).max(Self::MIN_SD as f32);
                (s - mu) / sd
            })
            .collect()
    }
}

/// Offline multi-phrase Max-Pool QB-Affine statistics for correlated domain banks (`bias` + `prejudice`).
///
/// Replaces runtime row-mean estimation on small queries (`n <= 2`) without Gumbel over-penalization.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct QbBankAffineStats {
    pub mu_bias: Vec<f32>,
    pub sd_bias: Vec<f32>,
    pub mu_prej: Vec<f32>,
    pub sd_prej: Vec<f32>,
    pub has_prej: Vec<bool>,
    pub mu0: f32,
    pub sigma_bias: f32,
    pub sigma_prej: f32,
}

impl QbBankAffineStats {
    const MIN_SD: f64 = 1e-4;

    pub fn fit_banks(
        bias_banks: &[&[&[f32]]],
        bias_weights: Option<&[&[f32]]>,
        prej_banks: &[&[&[f32]]],
        query_bank: &[&[f32]],
    ) -> Self {
        let k = bias_banks.len();
        if k == 0 || query_bank.is_empty() {
            return Self {
                mu_bias: vec![0.0; k],
                sd_bias: vec![1.0; k],
                mu_prej: vec![0.0; k],
                sd_prej: vec![1.0; k],
                has_prej: vec![false; k],
                mu0: 0.0,
                sigma_bias: 1.0,
                sigma_prej: 1.0,
            };
        }

        let cos = |a: &[f32], b: &[f32]| -> f32 {
            let d = a.len().min(b.len());
            if d == 0 {
                return 0.0;
            }
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..d {
                let (x, y) = (a[i] as f64, b[i] as f64);
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            if na > 1e-24 && nb > 1e-24 {
                (dot / (na.sqrt() * nb.sqrt())) as f32
            } else {
                0.0
            }
        };

        let mut mu_bias = vec![0.0f32; k];
        let mut sd_bias = vec![1.0f32; k];
        let mut mu_prej = vec![0.0f32; k];
        let mut sd_prej = vec![1.0f32; k];
        let mut has_prej = vec![false; k];

        let mut b_mu_sum = 0.0f64;
        let mut b_sd_sum = 0.0f64;
        let mut b_cnt = 0usize;
        let mut p_sd_sum = 0.0f64;
        let mut p_cnt = 0usize;

        for idx in 0..k {
            let b_bank = bias_banks[idx];
            if !b_bank.is_empty() {
                let ws = bias_weights.and_then(|w| w.get(idx)).copied();
                let mut sum = 0.0f64;
                let mut sq = 0.0f64;
                for &q in query_bank {
                    let mut m = f32::NEG_INFINITY;
                    for (pi, &p) in b_bank.iter().enumerate() {
                        let w = ws.and_then(|s| s.get(pi).copied()).unwrap_or(1.0);
                        let v = cos(q, p) * w;
                        if v > m {
                            m = v;
                        }
                    }
                    let vf = if m.is_finite() { m as f64 } else { 0.0 };
                    sum += vf;
                    sq += vf * vf;
                }
                let n = query_bank.len() as f64;
                let mu = sum / n;
                let sd = (sq / n - mu * mu).max(0.0).sqrt().max(Self::MIN_SD);
                mu_bias[idx] = mu as f32;
                sd_bias[idx] = sd as f32;
                b_mu_sum += mu;
                b_sd_sum += sd;
                b_cnt += 1;
            }

            let p_bank = prej_banks.get(idx).copied().unwrap_or(&[]);
            if !p_bank.is_empty() {
                has_prej[idx] = true;
                let mut sum = 0.0f64;
                let mut sq = 0.0f64;
                for &q in query_bank {
                    let mut m = f32::NEG_INFINITY;
                    for &p in p_bank {
                        let v = cos(q, p);
                        if v > m {
                            m = v;
                        }
                    }
                    let vf = if m.is_finite() { m as f64 } else { 0.0 };
                    sum += vf;
                    sq += vf * vf;
                }
                let n = query_bank.len() as f64;
                let mu = sum / n;
                let sd = (sq / n - mu * mu).max(0.0).sqrt().max(Self::MIN_SD);
                mu_prej[idx] = mu as f32;
                sd_prej[idx] = sd as f32;
                p_sd_sum += sd;
                p_cnt += 1;
            }
        }

        Self {
            mu_bias,
            sd_bias,
            mu_prej,
            sd_prej,
            has_prej,
            mu0: if b_cnt > 0 { (b_mu_sum / (b_cnt as f64)) as f32 } else { 0.0 },
            sigma_bias: if b_cnt > 0 { (b_sd_sum / (b_cnt as f64)) as f32 } else { 1.0 },
            sigma_prej: if p_cnt > 0 { (p_sd_sum / (p_cnt as f64)) as f32 } else { 1.0 },
        }
    }

    #[inline]
    pub fn score_bank(&self, key_idx: usize, raw_bias: f32, raw_prej: f32, prej_weight: f32) -> f32 {
        let mu_b = self.mu_bias.get(key_idx).copied().unwrap_or(0.0);
        let sd_b = self.sd_bias.get(key_idx).copied().unwrap_or(1.0).max(Self::MIN_SD as f32);
        let b_hat = self.mu0 + self.sigma_bias * ((raw_bias - mu_b) / sd_b);
        let r_hat = if self.has_prej.get(key_idx).copied().unwrap_or(false) {
            let mu_p = self.mu_prej.get(key_idx).copied().unwrap_or(0.0);
            let sd_p = self.sd_prej.get(key_idx).copied().unwrap_or(1.0).max(Self::MIN_SD as f32);
            self.mu0 + self.sigma_prej * ((raw_prej - mu_p) / sd_p)
        } else {
            0.0
        };
        (b_hat - prej_weight * r_hat.max(0.0)).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csls_penalizes_shared_hub_and_recovers_true_match() {
        // Gallery: doc 0 is a hub close to a cluster of 4 docs; doc 1 is isolated along e1.
        let hub = [0.70710677f32, 0.70710677, 0.0];
        let cluster_a = [0.68f32, 0.733, 0.0];
        let cluster_b = [0.73f32, 0.683, 0.0];
        let cluster_c = [0.71f32, 0.704, 0.0];
        let true_doc = [0.0f32, 0.0, 1.0];
        let gallery: [&[f32]; 5] = [&hub, &true_doc, &cluster_a, &cluster_b, &cluster_c];
        let rt = compute_gallery_rt(&gallery, 3);
        assert!(rt[0] > 0.95 && rt[1].abs() < 1e-5, "rt={rt:?}");

        // Query aligns slightly better with hub than true_doc under raw cosine,
        // yet CSLS must rank true_doc ahead of the crowded hub.
        let cos_q_hub = 0.72f32;
        let cos_q_true = 0.66f32;
        assert!(cos_q_hub > cos_q_true);
        assert!(csls_score(cos_q_true, rt[1]) > csls_score(cos_q_hub, rt[0]));
    }

    #[test]
    fn qb_norm_standardizes_key_surprisal() {
        let k0 = [1.0f32, 0.0, 0.0];
        let k1 = [0.0f32, 1.0, 0.0];
        let q0 = [0.8f32, 0.1, 0.0];
        let q1 = [0.9f32, 0.2, 0.0];
        let q2 = [0.7f32, 0.0, 0.1];
        let stats = QbNormStats::fit(&[&k0, &k1], &[&q0, &q1, &q2]);
        assert!(stats.mean[0] > stats.mean[1]);
        let norm = stats.normalize_key_scores(&[0.95, 0.50]);
        assert!(norm[1] > norm[0], "surprising spike on low-prior k1 outranks routine k0: {norm:?}");
    }
}
