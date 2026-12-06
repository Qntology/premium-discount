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
