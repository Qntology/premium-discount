//! Minimal Shamir secret sharing over GF(2^8) for 32-byte SecAgg seeds.

use rand::RngCore;
use serde::{Deserialize, Serialize};

pub const SECRET_BYTES: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Share {
    pub index: u8,
    pub data: [u8; SECRET_BYTES],
}

fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut product = 0u8;
    for _ in 0..8 {
        if b & 1 != 0 {
            product ^= a;
        }
        let high = a & 0x80;
        a <<= 1;
        if high != 0 {
            a ^= 0x1b;
        }
        b >>= 1;
    }
    product
}

fn gf_pow(mut base: u8, mut exp: u8) -> u8 {
    let mut out = 1u8;
    while exp > 0 {
        if exp & 1 != 0 {
            out = gf_mul(out, base);
        }
        base = gf_mul(base, base);
        exp >>= 1;
    }
    out
}

fn gf_inv(value: u8) -> u8 {
    if value == 0 { 0 } else { gf_pow(value, 254) }
}

fn eval_polynomial(coefficients: &[u8], x: u8) -> u8 {
    let mut y = 0u8;
    for &coefficient in coefficients.iter().rev() {
        y = gf_mul(y, x) ^ coefficient;
    }
    y
}

pub fn split(
    secret: &[u8; SECRET_BYTES],
    shares: usize,
    threshold: usize,
    rng: &mut impl RngCore,
) -> Result<Vec<Share>, String> {
    if shares == 0 || shares > 255 {
        return Err("shares must be in 1..=255".into());
    }
    if threshold == 0 || threshold > shares {
        return Err("threshold must be in 1..=shares".into());
    }
    let mut out = vec![
        Share {
            index: 0,
            data: [0u8; SECRET_BYTES],
        };
        shares
    ];
    for (index, share) in out.iter_mut().enumerate() {
        share.index = (index + 1) as u8;
    }
    for byte in 0..SECRET_BYTES {
        let mut coefficients = vec![0u8; threshold];
        coefficients[0] = secret[byte];
        for coefficient in coefficients.iter_mut().skip(1) {
            *coefficient = (rng.next_u32() & 0xff) as u8;
        }
        for share in &mut out {
            share.data[byte] = eval_polynomial(&coefficients, share.index);
        }
    }
    Ok(out)
}

pub fn reconstruct(shares: &[Share], threshold: usize) -> Result<[u8; SECRET_BYTES], String> {
    if threshold == 0 || shares.len() < threshold {
        return Err("not enough shares for threshold".into());
    }
    let selected = &shares[..threshold];
    for i in 0..threshold {
        if selected[i].index == 0 {
            return Err("share index 0 is invalid".into());
        }
        for j in (i + 1)..threshold {
            if selected[i].index == selected[j].index {
                return Err("duplicate share index".into());
            }
        }
    }
    let mut secret = [0u8; SECRET_BYTES];
    for byte in 0..SECRET_BYTES {
        let mut value = 0u8;
        for i in 0..threshold {
            let xi = selected[i].index;
            let mut lagrange = 1u8;
            for j in 0..threshold {
                if i == j {
                    continue;
                }
                let xj = selected[j].index;
                lagrange = gf_mul(lagrange, gf_mul(xj, gf_inv(xi ^ xj)));
            }
            value ^= gf_mul(selected[i].data[byte], lagrange);
        }
        secret[byte] = value;
    }
    Ok(secret)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn any_threshold_subset_reconstructs_and_short_subset_fails() {
        let secret = [42u8; SECRET_BYTES];
        let mut rng = StdRng::seed_from_u64(7);
        let shares = split(&secret, 6, 3, &mut rng).unwrap();
        assert_eq!(reconstruct(&shares[..3], 3).unwrap(), secret);
        assert_eq!(reconstruct(&shares[2..5], 3).unwrap(), secret);
        assert_eq!(reconstruct(&shares[3..], 3).unwrap(), secret);
        assert!(reconstruct(&shares[..2], 3).is_err());
        let mut duplicate = shares[..3].to_vec();
        duplicate[1].index = duplicate[0].index;
        assert!(reconstruct(&duplicate, 3).is_err());
    }

    #[test]
    fn gf_arithmetic_has_expected_identities() {
        for a in 1..=255u8 {
            assert_eq!(gf_mul(a, 1), a);
            assert_eq!(gf_mul(a, gf_inv(a)), 1);
        }
    }
}