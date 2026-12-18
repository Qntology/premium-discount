//! Deterministic software math for cross-runtime Tier-0 contracts.
//!
//! Host libm (`exp`, `ln`, `powf`) is not part of the OrgXSD contract surface:
//! native and wasm builds must produce the same values without depending on the
//! operating system, V8 fdlibm, or a particular LLVM contraction choice.
//!
//! The implementation uses fixed-order Horner/series evaluation and IEEE-754
//! exponent-bit construction. It intentionally avoids `mul_add`, lookup tables
//! with platform-dependent generation, and non-finite propagation.

// Split ln(2) into a high part with low mantissa bits cleared and a low
// correction. This keeps k*ln(2) accurate even for |k| near 1024.
const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
const LN2: f64 = 0.693_147_180_559_945_3;
const LN2_INV: f64 = 1.442_695_040_888_963_4;
const SQRT2: f64 = 1.414_213_562_373_095_1;

#[inline]
fn horner(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// exp(x) for finite inputs. Non-finite inputs canonicalize to 0.0.
pub fn det_exp_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    if x < -745.0 {
        return 0.0;
    }
    if x > 709.782_712_893_384 {
        return f64::MAX;
    }

    // x = k*ln(2) + r, r in [-ln2/2, ln2/2].
    let k = (x * LN2_INV).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // Taylor series through r^14. |r| <= 0.3466, so the truncation error is
    // far below the 1e-12 contract budget.
    let coeffs = [
        1.0,
        1.0,
        0.5,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
        1.0 / 87_178_291_200.0,
    ];
    let exp_r = horner(&coeffs, r);

    let ki = k as i64;
    if ki > 1023 {
        return f64::MAX;
    }
    if ki < -1022 {
        return 0.0;
    }
    let scale = f64::from_bits(((ki + 1023) as u64) << 52);
    exp_r * scale
}

/// ln(x) for positive finite inputs. Non-positive/non-finite inputs canonicalize to 0.0.
pub fn det_ln_f64(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }

    let bits = x.to_bits();
    let mut exponent = ((bits >> 52) & 0x7ff) as i64;
    let mut mantissa_bits = bits & ((1u64 << 52) - 1);
    if exponent == 0 {
        // Subnormal: normalize once into the normal range.
        let normalized = x * (1u64 << 52) as f64;
        return det_ln_f64(normalized) - 52.0 * LN2;
    }
    exponent -= 1023;
    mantissa_bits |= 1023u64 << 52;
    let mut m = f64::from_bits(mantissa_bits);
    let mut e = exponent;
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }

    // atanh series: ln(m) = 2*(y + y^3/3 + y^5/5 + ...), y in [0, 0.1716].
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    let mut divisor = 1.0;
    for _ in 0..18 {
        sum += term / divisor;
        term *= y2;
        divisor += 2.0;
    }
    2.0 * sum + (e as f64) * LN2
}

/// Deterministic `base.powf(exponent)` for the positive-base contract cases.
pub fn det_powf_f64(base: f64, exponent: f64) -> f64 {
    if !base.is_finite() || !exponent.is_finite() || base <= 0.0 {
        return 0.0;
    }
    det_exp_f64(exponent * det_ln_f64(base))
}

/// Stable log(sum(exp(values))) with fixed left-to-right accumulation.
pub fn det_logsumexp(values: impl Iterator<Item = f64>) -> f64 {
    let mut max = f64::NEG_INFINITY;
    let mut vals = Vec::new();
    for v in values {
        max = max.max(v);
        vals.push(v);
    }
    if !max.is_finite() {
        return max;
    }
    let mut sum = 0.0;
    for v in vals {
        sum += det_exp_f64(v - max);
    }
    max + det_ln_f64(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_host_libm_within_contract_tolerance() {
        for i in -7450..=7090 {
            let x = i as f64 / 10.0;
            let got = det_exp_f64(x);
            let want = x.exp();
            let tol = 2e-14 * want.abs().max(1.0);
            assert!((got - want).abs() <= tol, "x={x} got={got} want={want}");
        }
    }

    #[test]
    fn ln_matches_host_libm_within_contract_tolerance() {
        for i in 1..=200_000 {
            let x = i as f64 / 1000.0;
            let got = det_ln_f64(x);
            let want = x.ln();
            assert!((got - want).abs() < 2e-13, "x={x} got={got} want={want}");
        }
        for x in [f64::MIN_POSITIVE, 1e-300, 1.0, 2.0, f64::MAX] {
            let got = det_ln_f64(x);
            let want = x.ln();
            let tol = 2e-13 * want.abs().max(1.0);
            assert!((got - want).abs() <= tol, "x={x} got={got} want={want}");
        }
    }

    #[test]
    fn pow_and_logsumexp_are_stable_and_deterministic() {
        let p = det_powf_f64(2.0, -0.25);
        assert!((p - 2f64.powf(-0.25)).abs() < 2e-14);
        let vals = [-1000.0, -1001.0, -999.0];
        let a = det_logsumexp(vals.into_iter());
        let b = det_logsumexp(vals.into_iter());
        assert_eq!(a.to_bits(), b.to_bits());
        let expected = -999.0 + (1.0 + (-1f64).exp() + (-2f64).exp()).ln();
        assert!((a - expected).abs() < 2e-13, "{a} vs {expected}");
    }

    #[test]
    fn non_finite_inputs_have_canonical_results() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(det_exp_f64(x), 0.0);
            assert_eq!(det_ln_f64(x), 0.0);
            assert_eq!(det_powf_f64(x, 2.0), 0.0);
        }
        assert_eq!(det_ln_f64(-1.0), 0.0);
        assert_eq!(det_powf_f64(-2.0, 0.5), 0.0);
    }
}