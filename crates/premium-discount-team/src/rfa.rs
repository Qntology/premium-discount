//! Smoothed Weiszfeld robust federated aggregation.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RfaConfig {
    pub max_iterations: usize,
    pub smoothing_nu: f64,
    pub tolerance: f64,
}

impl Default for RfaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            smoothing_nu: 1e-6,
            tolerance: 1e-10,
        }
    }
}

pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na <= 1e-20 || nb <= 1e-20 {
        0.0
    } else {
        (dot / (na * nb)).clamp(-1.0, 1.0)
    }
}

pub fn geometric_median(
    vectors: &[Vec<f64>],
    config: &RfaConfig,
) -> Result<Vec<f64>, String> {
    if vectors.is_empty() {
        return Err("at least one vector is required".into());
    }
    let dim = vectors[0].len();
    if dim == 0 || vectors.iter().any(|v| v.len() != dim) {
        return Err("vectors must be non-empty and equal length".into());
    }
    if vectors.iter().flatten().any(|x| !x.is_finite()) {
        return Err("non-finite vector".into());
    }
    let nu = config.smoothing_nu.max(1e-12);
    let mut estimate = vec![0.0; dim];
    for vector in vectors {
        for (acc, value) in estimate.iter_mut().zip(vector) {
            *acc += value / vectors.len() as f64;
        }
    }
    for _ in 0..config.max_iterations {
        let mut numerator = vec![0.0; dim];
        let mut denominator = 0.0;
        for vector in vectors {
            let distance = estimate
                .iter()
                .zip(vector)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                .max(nu);
            let weight = 1.0 / distance;
            denominator += weight;
            for (acc, value) in numerator.iter_mut().zip(vector) {
                *acc += weight * value;
            }
        }
        if denominator <= 0.0 || !denominator.is_finite() {
            break;
        }
        let next = numerator
            .into_iter()
            .map(|value| value / denominator)
            .collect::<Vec<_>>();
        let change = next
            .iter()
            .zip(&estimate)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        estimate = next;
        if change <= config.tolerance {
            break;
        }
    }
    Ok(estimate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_median_resists_one_third_reverse_updates() {
        let base = (0..16)
            .map(|i| ((i * 7) as f64 * 0.1).sin() + 0.25)
            .collect::<Vec<_>>();
        let mut vectors = Vec::new();
        for i in 0..4 {
            let mut v = base.clone();
            v[i] += 0.01 * (i + 1) as f64;
            vectors.push(v);
        }
        for _ in 0..2 {
            vectors.push(base.iter().map(|x| -x).collect());
        }
        let median = geometric_median(&vectors, &RfaConfig::default()).unwrap();
        let true_consensus = base.clone();
        assert!(cosine(&median, &true_consensus) >= 0.97);
        let mean = vectors
            .iter()
            .fold(vec![0.0; 16], |mut acc, v| {
                for (a, b) in acc.iter_mut().zip(v) {
                    *a += b / vectors.len() as f64;
                }
                acc
            });
        assert!(cosine(&median, &true_consensus) >= cosine(&mean, &true_consensus));
    }

    #[test]
    fn invalid_vectors_are_rejected() {
        assert!(geometric_median(&[], &RfaConfig::default()).is_err());
        assert!(geometric_median(&[vec![1.0], vec![1.0, 2.0]], &RfaConfig::default()).is_err());
        assert!(geometric_median(&[vec![f64::NAN]], &RfaConfig::default()).is_err());
    }
}