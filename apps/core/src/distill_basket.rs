//! Basket rollout for scoped KPM2 operators.
//!
//! The batch loop order is weight-major: each A/B/G weight is read once per step
//! and reused across all 32 symbols. This is the memory-traffic contract behind
//! the 32x reduction; a loop that simply calls `KoopmanDynamics::step` 32 times
//! does not satisfy it.

use anyhow::{bail, Result};
use premium_discount_distill::shards::KoopmanDynamics;

pub const BASKET_SYMBOLS: usize = 32;
pub const BASKET_STEPS: usize = 16;

pub fn validate_basket_shape(
    initial_states: &[Vec<f32>],
    controls: &[Vec<Vec<f32>>],
    state_dim: usize,
    control_dim: usize,
) -> Result<()> {
    if initial_states.len() != BASKET_SYMBOLS {
        bail!("basket requires exactly {BASKET_SYMBOLS} initial states");
    }
    if controls.len() != BASKET_STEPS {
        bail!("basket requires exactly {BASKET_STEPS} control steps");
    }
    if initial_states.iter().any(|z| z.len() != state_dim) {
        bail!("initial state dimension mismatch");
    }
    if controls
        .iter()
        .any(|step| step.len() != BASKET_SYMBOLS || step.iter().any(|u| u.len() != control_dim))
    {
        bail!("control shape mismatch");
    }
    Ok(())
}

/// Rolls 32 symbols for 16 steps with weight-major reuse.
pub fn rollout_koopman_basket_32(
    op: &KoopmanDynamics,
    expected_scope: &str,
    initial_states: &[Vec<f32>],
    controls: &[Vec<Vec<f32>>],
) -> Result<Vec<Vec<f32>>> {
    op.validate()?;
    op.check_scope(expected_scope)?;
    validate_basket_shape(
        initial_states,
        controls,
        op.state_dim,
        op.control_dim,
    )?;
    let dz = op.state_dim;
    let du = op.control_dim;
    let mut states = initial_states.to_vec();

    for step in controls {
        let mut next = vec![vec![0.0f32; dz]; BASKET_SYMBOLS];
        // A and B: weight-major, symbol-minor.
        for i in 0..dz {
            for j in 0..dz {
                let weight = op.a[i * dz + j];
                for symbol in 0..BASKET_SYMBOLS {
                    next[symbol][i] += weight * states[symbol][j];
                }
            }
            for m in 0..du {
                let weight = op.b[i * du + m];
                for symbol in 0..BASKET_SYMBOLS {
                    next[symbol][i] += weight * step[symbol][m];
                }
            }
        }

        if op.rank == 0 {
            let mat_elems = dz * dz;
            for m in 0..du {
                let gm = &op.g_full[m * mat_elems..(m + 1) * mat_elems];
                for i in 0..dz {
                    for j in 0..dz {
                        let weight = gm[i * dz + j];
                        for symbol in 0..BASKET_SYMBOLS {
                            next[symbol][i] += step[symbol][m] * weight * states[symbol][j];
                        }
                    }
                }
            }
        } else {
            let rank = op.rank;
            let pair_elems = 2 * dz * rank;
            let mut tmp = vec![vec![0.0f32; rank]; BASKET_SYMBOLS];
            for m in 0..du {
                let base = m * pair_elems;
                let u_mat = &op.g_lowrank[base..base + dz * rank];
                let v_mat = &op.g_lowrank[base + dz * rank..base + pair_elems];
                for j in 0..dz {
                    for r in 0..rank {
                        let weight = v_mat[j * rank + r];
                        for symbol in 0..BASKET_SYMBOLS {
                            tmp[symbol][r] += weight * states[symbol][j];
                        }
                    }
                }
                for i in 0..dz {
                    for r in 0..rank {
                        let weight = u_mat[i * rank + r];
                        for symbol in 0..BASKET_SYMBOLS {
                            next[symbol][i] +=
                                step[symbol][m] * weight * tmp[symbol][r];
                        }
                    }
                }
            }
        }
        states = next;
    }
    Ok(states)
}

pub fn koopman_weight_elements(op: &KoopmanDynamics) -> u64 {
    (op.a.len() + op.b.len() + op.g_full.len() + op.g_lowrank.len()) as u64
}

pub fn estimated_weight_reads(
    op: &KoopmanDynamics,
    steps: usize,
    symbols: usize,
    batched: bool,
) -> u64 {
    let weights = koopman_weight_elements(op);
    if batched {
        steps as u64 * weights
    } else {
        steps as u64 * symbols as u64 * weights
    }
}

/// Power-iteration upper estimate of `sigma_max(A)`.
pub fn a_spectral_norm_estimate(op: &KoopmanDynamics) -> f64 {
    let n = op.state_dim;
    if n == 0 {
        return 0.0;
    }
    let mut v = vec![1.0f64 / (n as f64).sqrt(); n];
    let mut sigma = 0.0;
    for _ in 0..64 {
        let mut w = vec![0.0f64; n];
        for i in 0..n {
            for j in 0..n {
                w[i] += op.a[i * n + j] as f64 * v[j];
            }
        }
        let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm <= 1e-20 {
            return 0.0;
        }
        for (vi, wi) in v.iter_mut().zip(&w) {
            *vi = wi / norm;
        }
        sigma = norm;
    }
    sigma
}

pub fn enforce_a_spectral_cap(op: &mut KoopmanDynamics, cap: f64) -> f64 {
    let sigma = a_spectral_norm_estimate(op);
    if sigma > cap && sigma > 0.0 {
        let scale = (cap / sigma) as f32;
        for value in &mut op.a {
            *value *= scale;
        }
        sigma
    } else {
        sigma
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_op(rank: usize) -> KoopmanDynamics {
        let dz = 8usize;
        let du = 3usize;
        let mut a = vec![0.0f32; dz * dz];
        for i in 0..dz {
            a[i * dz + i] = 0.5;
        }
        let b = (0..dz * du)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.01)
            .collect::<Vec<_>>();
        let mut op = KoopmanDynamics {
            scope_id: "basket-test".into(),
            state_dim: dz,
            control_dim: du,
            rank,
            a,
            b,
            g_full: Vec::new(),
            g_lowrank: Vec::new(),
        };
        if rank == 0 {
            op.g_full = (0..du * dz * dz)
                .map(|i| ((i % 11) as f32 - 5.0) * 0.001)
                .collect();
        } else {
            op.g_lowrank = (0..du * 2 * dz * rank)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.002)
                .collect();
        }
        op
    }

    fn fixture(op: &KoopmanDynamics, rank_seed: usize) -> (Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>) {
        let initial = (0..BASKET_SYMBOLS)
            .map(|s| {
                (0..op.state_dim)
                    .map(|j| (((s * 7 + j * 3 + rank_seed) % 17) as f32 - 8.0) * 0.03)
                    .collect()
            })
            .collect();
        let controls = (0..BASKET_STEPS)
            .map(|t| {
                (0..BASKET_SYMBOLS)
                    .map(|s| {
                        (0..op.control_dim)
                            .map(|m| (((t + s + m) % 5) as f32 - 2.0) * 0.1)
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (initial, controls)
    }

    #[test]
    fn basket_matches_single_rollout_for_full_and_lowrank_operators() {
        for rank in [0, 2] {
            let op = synthetic_op(rank);
            let (initial, controls) = fixture(&op, rank + 1);
            let batched = rollout_koopman_basket_32(&op, "basket-test", &initial, &controls).unwrap();
            for symbol in 0..BASKET_SYMBOLS {
                let mut single = initial[symbol].clone();
                for step in &controls {
                    single = op.step("basket-test", &single, &step[symbol]).unwrap();
                }
                for (a, b) in batched[symbol].iter().zip(&single) {
                    assert!((a - b).abs() < 1e-6, "rank={rank} {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn weight_read_model_is_32x_lower_and_spectral_cap_holds() {
        let mut op = synthetic_op(0);
        let single = estimated_weight_reads(&op, BASKET_STEPS, BASKET_SYMBOLS, false);
        let batched = estimated_weight_reads(&op, BASKET_STEPS, BASKET_SYMBOLS, true);
        assert_eq!(single / batched, BASKET_SYMBOLS as u64);
        op.a[0] = 2.0;
        let before = a_spectral_norm_estimate(&op);
        assert!(before > 0.999);
        enforce_a_spectral_cap(&mut op, 0.999);
        assert!(a_spectral_norm_estimate(&op) <= 0.999 + 1e-6);
    }

    #[test]
    fn invalid_shapes_and_scope_are_rejected() {
        let op = synthetic_op(0);
        let (initial, mut controls) = fixture(&op, 0);
        assert!(rollout_koopman_basket_32(&op, "other", &initial, &controls).is_err());
        controls[0].pop();
        assert!(rollout_koopman_basket_32(&op, "basket-test", &initial, &controls).is_err());
    }
}