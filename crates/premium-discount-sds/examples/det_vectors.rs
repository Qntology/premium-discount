//! Prints deterministic math vectors for native/wasm cross-runtime comparison.

use premium_discount_sds::det_math::{det_exp_f64, det_ln_f64, det_logsumexp, det_powf_f64};

fn main() {
    for x in [-700.0, -20.0, -1.0, -0.03, 0.0, 0.03, 1.0, 20.0, 700.0] {
        println!("exp {x:?} {:016x}", det_exp_f64(x).to_bits());
    }
    for x in [1e-300, 0.03, 0.5, 1.0, 2.0, 1e300] {
        println!("ln {x:?} {:016x}", det_ln_f64(x).to_bits());
    }
    for (base, exponent) in [(2.0, -0.25), (2.0, -1.0), (10.0, 0.5)] {
        println!(
            "pow {base:?} {exponent:?} {:016x}",
            det_powf_f64(base, exponent).to_bits()
        );
    }
    let values = [-1000.0, -1001.0, -999.0, -0.03, 0.0, 0.03];
    println!(
        "logsumexp {:016x}",
        det_logsumexp(values.into_iter()).to_bits()
    );
}