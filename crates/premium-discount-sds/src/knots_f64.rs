//! f64 monotone calibration tables and the 5x5 cross-domain calibration matrix.
//!
//! The legacy [`crate::knots`] API is f32 and remains for existing callers. Cross-domain
//! contracts require f64 arithmetic so native and wasm round-trips stay below 1e-9.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnotTable {
    pub knots: Vec<(f64, f64)>,
}

impl KnotTable {
    pub fn new(knots: Vec<(f64, f64)>) -> Self {
        Self { knots }
    }

    pub fn calibrate(&self, x: f64) -> f64 {
        calibrate_f64(x, &self.knots)
    }

    pub fn uncalibrate(&self, y: f64) -> f64 {
        uncalibrate_f64(y, &self.knots)
    }
}

pub fn calibrate_f64(x: f64, knots: &[(f64, f64)]) -> f64 {
    if !x.is_finite() || knots.is_empty() {
        return x;
    }
    if x <= knots[0].0 {
        return knots[0].1;
    }
    for w in knots.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if x <= x1 {
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    knots[knots.len() - 1].1
}

pub fn uncalibrate_f64(y: f64, knots: &[(f64, f64)]) -> f64 {
    if !y.is_finite() || knots.is_empty() {
        return y;
    }
    if y <= knots[0].1 {
        return knots[0].0;
    }
    for w in knots.windows(2) {
        let ((x0, y0), (x1, y1)) = (w[0], w[1]);
        if y <= y1 {
            let dy = (y1 - y0).max(1e-15);
            return x0 + (x1 - x0) * (y - y0) / dy;
        }
    }
    knots[knots.len() - 1].0
}

/// `CrossDomainKnots[from][to]`. Diagonal entries use the domain's native threshold;
/// off-diagonal entries use `tau = (tau_from + tau_to)/2 - 0.015` at probability 0.80.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossDomainKnots {
    pub tables: Vec<Vec<KnotTable>>,
}

impl CrossDomainKnots {
    pub fn new(tables: Vec<Vec<KnotTable>>) -> Self {
        assert_eq!(tables.len(), 5, "five source domains");
        assert!(
            tables.iter().all(|row| row.len() == 5),
            "five target domains"
        );
        Self { tables }
    }

    pub fn get(&self, from: usize, to: usize) -> &KnotTable {
        &self.tables[from][to]
    }

    pub fn calibrate(&self, from: usize, to: usize, raw: f64) -> f64 {
        self.get(from, to).calibrate(raw)
    }

    pub fn uncalibrate(&self, from: usize, to: usize, probability: f64) -> f64 {
        self.get(from, to).uncalibrate(probability)
    }
}

pub const DOMAIN_TAU: [f64; 5] = [0.1800, 0.2100, 0.1900, 0.1500, 0.2200];

fn table_for_tau(tau: f64) -> KnotTable {
    let lo = -0.50f64;
    let hi = 0.65f64;
    let left = (tau - 0.05).max(lo + 1e-3);
    let right = (tau + 0.05).min(hi - 1e-3);
    let lower_mid = lo + 0.5 * (left - lo);
    KnotTable::new(vec![
        (lo, 0.0),
        (lower_mid, 0.25),
        (left, 0.5),
        (tau, 0.8),
        (right, 0.95),
        (hi, 1.0),
    ])
}

pub fn default_cross_domain_knots() -> CrossDomainKnots {
    let tables = (0..5)
        .map(|from| {
            (0..5)
                .map(|to| {
                    let tau = if from == to {
                        DOMAIN_TAU[from]
                    } else {
                        0.5 * (DOMAIN_TAU[from] + DOMAIN_TAU[to]) - 0.015
                    };
                    table_for_tau(tau)
                })
                .collect()
        })
        .collect();
    CrossDomainKnots::new(tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_round_trip_is_below_contract_tolerance() {
        let k = default_cross_domain_knots();
        for from in 0..5 {
            for to in 0..5 {
                let table = k.get(from, to);
                for i in 0..=1000 {
                    let x = -0.5 + (i as f64) * 0.00115;
                    let y = table.calibrate(x);
                    let back = table.uncalibrate(y);
                    assert!(
                        (back - x).abs() < 1e-12,
                        "from={from} to={to} x={x} back={back}"
                    );
                }
            }
        }
    }

    #[test]
    fn cross_domain_tau_maps_to_point_eighty() {
        let k = default_cross_domain_knots();
        for from in 0..5 {
            for to in 0..5 {
                let tau = if from == to {
                    DOMAIN_TAU[from]
                } else {
                    0.5 * (DOMAIN_TAU[from] + DOMAIN_TAU[to]) - 0.015
                };
                let table = &k.get(from, to).knots;
                assert_eq!(table.len(), 6);
                assert!(table.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1));
                assert!((k.calibrate(from, to, tau) - 0.8).abs() < 1e-12);
                assert!((k.uncalibrate(from, to, 0.8) - tau).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn non_finite_and_empty_tables_are_safe() {
        assert!(calibrate_f64(f64::NAN, &[]).is_nan());
        assert_eq!(calibrate_f64(0.3, &[]), 0.3);
        assert_eq!(uncalibrate_f64(0.3, &[]), 0.3);
    }
}
