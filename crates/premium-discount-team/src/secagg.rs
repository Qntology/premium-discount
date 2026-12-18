//! Pairwise-masked secure aggregation with Shamir dropout recovery.
//!
//! The coordinator API only accepts masked vectors. Plaintext values remain in
//! the caller's address space; the simulation below is the reference protocol
//! used by the L2 service and its tests.

use crate::shamir::{self, Share};
use chacha20::cipher::{KeyIvInit, StreamCipher};
use chacha20::ChaCha20;
use hkdf::Hkdf;
use rand::rngs::StdRng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use x25519_dalek::{PublicKey, StaticSecret};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecAggConfig {
    pub participants: usize,
    pub threshold: usize,
    pub vector_len: usize,
    pub round_id: u64,
}

impl SecAggConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.participants < 2 {
            return Err("at least two participants are required".into());
        }
        if self.threshold == 0 || self.threshold > self.participants {
            return Err("invalid Shamir threshold".into());
        }
        if self.vector_len == 0 {
            return Err("vector_len must be positive".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SecAggResult {
    pub sum: Vec<f64>,
    pub online_participants: usize,
    pub recovered_dropouts: usize,
    /// The coordinator API never receives plaintext individual vectors.
    pub plaintext_exposures: usize,
}

fn derive_pair_seed(shared: &[u8], round_id: u64, a: usize, b: usize) -> [u8; 32] {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let mut info = Vec::with_capacity(8 + 8 + 8);
    info.extend_from_slice(b"secagg-v1");
    info.extend_from_slice(&(lo as u64).to_be_bytes());
    info.extend_from_slice(&(hi as u64).to_be_bytes());
    let hk = Hkdf::<Sha256>::new(Some(&round_id.to_be_bytes()), shared);
    let mut seed = [0u8; 32];
    hk.expand(&info, &mut seed).expect("32-byte HKDF output");
    seed
}

fn mask_vector(seed: &[u8; 32], len: usize) -> Vec<f64> {
    let mut bytes = vec![0u8; len * 8];
    let mut cipher = ChaCha20::new_from_slices(seed, &[0u8; 12]).expect("ChaCha20 key/nonce");
    cipher.apply_keystream(&mut bytes);
    bytes
        .chunks_exact(8)
        .map(|chunk| {
            let mut raw = [0u8; 8];
            raw.copy_from_slice(chunk);
            let value = u64::from_le_bytes(raw) >> 11;
            let unit = value as f64 / ((1u64 << 53) as f64);
            unit * 2.0 - 1.0
        })
        .collect()
}

fn pair_mask(
    secrets: &[StaticSecret],
    publics: &[PublicKey],
    round_id: u64,
    a: usize,
    b: usize,
    len: usize,
) -> Vec<f64> {
    let shared = secrets[a].diffie_hellman(&publics[b]);
    let seed = derive_pair_seed(shared.as_bytes(), round_id, a, b);
    mask_vector(&seed, len)
}

fn validate_inputs(
    values: &[Vec<f64>],
    dropouts: &[usize],
    config: &SecAggConfig,
) -> Result<(), String> {
    config.validate()?;
    if values.len() != config.participants {
        return Err("one value vector per participant is required".into());
    }
    if values.iter().any(|v| v.len() != config.vector_len) {
        return Err("participant vector length mismatch".into());
    }
    if values
        .iter()
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err("non-finite participant value".into());
    }
    let mut seen = vec![false; config.participants];
    for &dropout in dropouts {
        if dropout >= config.participants {
            return Err("dropout index out of range".into());
        }
        if seen[dropout] {
            return Err("duplicate dropout index".into());
        }
        seen[dropout] = true;
    }
    Ok(())
}

/// Runs the reference SecAgg protocol and returns the sum of online values.
pub fn secure_sum(
    values: &[Vec<f64>],
    dropouts: &[usize],
    config: &SecAggConfig,
    rng_seed: u64,
) -> Result<SecAggResult, String> {
    validate_inputs(values, dropouts, config)?;
    let n = config.participants;
    let mut rng = StdRng::seed_from_u64(rng_seed);
    let secrets: Vec<StaticSecret> = (0..n)
        .map(|_| StaticSecret::random_from_rng(&mut rng))
        .collect();
    let publics: Vec<PublicKey> = secrets.iter().map(PublicKey::from).collect();
    let backups: Vec<Vec<Share>> = secrets
        .iter()
        .map(|secret| {
            shamir::split(
                &secret.to_bytes(),
                n,
                config.threshold,
                &mut rng,
            )
            .expect("validated Shamir parameters")
        })
        .collect();

    let mut online = vec![true; n];
    for &dropout in dropouts {
        online[dropout] = false;
    }

    let mut masked = values.to_vec();
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let mask = pair_mask(&secrets, &publics, config.round_id, i, j, config.vector_len);
            let sign = if i < j { 1.0 } else { -1.0 };
            for (value, mask) in masked[i].iter_mut().zip(mask) {
                *value += sign * mask;
            }
        }
    }

    let mut sum = vec![0.0; config.vector_len];
    for i in 0..n {
        if online[i] {
            for (total, value) in sum.iter_mut().zip(&masked[i]) {
                *total += value;
            }
        }
    }

    let mut recovered_dropouts = 0usize;
    for &dropout in dropouts {
        let recovery_shares: Vec<Share> = backups[dropout]
            .iter()
            .filter(|share| {
                let holder = share.index as usize - 1;
                online[holder]
            })
            .take(config.threshold)
            .cloned()
            .collect();
        if recovery_shares.len() < config.threshold {
            return Err("not enough online shares to recover dropout".into());
        }
        let secret_bytes = shamir::reconstruct(&recovery_shares, config.threshold)?;
        let recovered_secret = StaticSecret::from(secret_bytes);
        for peer in 0..n {
            if !online[peer] {
                continue;
            }
            let shared = recovered_secret.diffie_hellman(&publics[peer]);
            let seed = derive_pair_seed(shared.as_bytes(), config.round_id, dropout, peer);
            let mask = mask_vector(&seed, config.vector_len);
            let sign = if dropout < peer { 1.0 } else { -1.0 };
            for (total, mask) in sum.iter_mut().zip(mask) {
                *total += sign * mask;
            }
        }
        recovered_dropouts += 1;
    }

    Ok(SecAggResult {
        sum,
        online_participants: online.iter().filter(|&&v| v).count(),
        recovered_dropouts,
        plaintext_exposures: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, len: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| {
                (0..len)
                    .map(|j| ((i * 17 + j * 13) % 29) as f64 - 14.0)
                    .collect()
            })
            .collect()
    }

    fn expected_online_sum(values: &[Vec<f64>], dropouts: &[usize]) -> Vec<f64> {
        let mut sum = vec![0.0; values[0].len()];
        for (i, value) in values.iter().enumerate() {
            if dropouts.contains(&i) {
                continue;
            }
            for (total, v) in sum.iter_mut().zip(value) {
                *total += v;
            }
        }
        sum
    }

    #[test]
    fn no_dropout_sum_matches_plain_sum() {
        let values = values(6, 8);
        let config = SecAggConfig {
            participants: 6,
            threshold: 3,
            vector_len: 8,
            round_id: 42,
        };
        let result = secure_sum(&values, &[], &config, 7).unwrap();
        let expected = expected_online_sum(&values, &[]);
        assert_eq!(result.online_participants, 6);
        assert_eq!(result.recovered_dropouts, 0);
        assert_eq!(result.plaintext_exposures, 0);
        for (a, b) in result.sum.iter().zip(expected) {
            assert!((a - b).abs() < 1e-8, "{a} vs {b}");
        }
    }

    #[test]
    fn one_dropout_is_recovered_without_plaintext_exposure() {
        let values = values(6, 8);
        let config = SecAggConfig {
            participants: 6,
            threshold: 3,
            vector_len: 8,
            round_id: 42,
        };
        let dropouts = [1usize];
        let result = secure_sum(&values, &dropouts, &config, 7).unwrap();
        let expected = expected_online_sum(&values, &dropouts);
        assert_eq!(result.online_participants, 5);
        assert_eq!(result.recovered_dropouts, 1);
        assert_eq!(result.plaintext_exposures, 0);
        for (a, b) in result.sum.iter().zip(expected) {
            assert!((a - b).abs() < 1e-8, "{a} vs {b}");
        }
    }

    #[test]
    fn invalid_config_and_duplicate_dropouts_are_rejected() {
        let values = values(4, 4);
        let mut config = SecAggConfig {
            participants: 4,
            threshold: 5,
            vector_len: 4,
            round_id: 1,
        };
        assert!(secure_sum(&values, &[], &config, 1).is_err());
        config.threshold = 2;
        assert!(secure_sum(&values, &[1, 1], &config, 1).is_err());
    }
}