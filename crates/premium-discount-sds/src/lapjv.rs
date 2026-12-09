//! Rectangular Jonker-Volgenant (`LAPJV`) optimal 1:1 assignment solver in `f64`
//! with margin-gated exclusive assignment helper for multi-column table cells and records.

use crate::matrix::{Assignment, ABSENT};

/// Solution of rectangular maximum-weight 1:1 bipartite assignment.
#[derive(Debug, Clone)]
pub struct LapJvResult {
    pub row_to_col: Vec<Option<usize>>,
    pub total_score: f64,
    pub row_duals: Vec<f64>,
    pub col_duals: Vec<f64>,
}

/// Solves rectangular maximum-weight 1:1 assignment over entries strictly above `absent_floor`
/// (and finite), maximizing matched cardinality first and total score second.
///
/// Uses the `O(n^2 m)` Jonker-Volgenant / Dijkstra shortest-augmenting-path dual formulation
/// with per-row unmatched dustbin columns so invalid or surplus rows cleanly map to `None`.
pub fn lapjv_max(scores: &[Vec<f32>], absent_floor: f32) -> LapJvResult {
    let rows = scores.len();
    let cols = scores.iter().map(Vec::len).max().unwrap_or(0);
    if rows == 0 || cols == 0 {
        return LapJvResult {
            row_to_col: vec![None; rows],
            total_score: 0.0,
            row_duals: vec![0.0; rows],
            col_duals: vec![0.0; cols],
        };
    }

    let mut min_valid = f64::INFINITY;
    let mut max_valid = f64::NEG_INFINITY;
    let mut has_valid = false;
    for row in scores {
        for &v in row {
            if v.is_finite() && v > absent_floor {
                let vf = v as f64;
                min_valid = min_valid.min(vf);
                max_valid = max_valid.max(vf);
                has_valid = true;
            }
        }
    }

    if !has_valid {
        return LapJvResult {
            row_to_col: vec![None; rows],
            total_score: 0.0,
            row_duals: vec![0.0; rows],
            col_duals: vec![0.0; cols],
        };
    }

    let span = (max_valid - min_valid).max(1.0);
    let dummy_cost = (rows as f64 + 1.0) * span + 1.0;
    let forbidden_cost = 100.0 * dummy_cost;

    let n = rows;
    let m = cols + rows; // columns 1..=cols are real; cols+1..=cols+rows are personal dustbins

    let cost_of = |r0: usize, c1: usize| -> f64 {
        if c1 <= cols {
            let c0 = c1 - 1;
            if let Some(&v) = scores[r0].get(c0) {
                if v.is_finite() && v > absent_floor {
                    return max_valid - (v as f64);
                }
            }
            forbidden_cost
        } else {
            let dummy_owner = c1 - cols - 1;
            if dummy_owner == r0 {
                dummy_cost
            } else {
                forbidden_cost
            }
        }
    };

    let mut u = vec![0.0f64; n + 1];
    let mut v = vec![0.0f64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=m {
                if used[j] {
                    continue;
                }
                let cur = cost_of(i0 - 1, j) - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![None; rows];
    let mut total_score = 0.0f64;
    for j in 1..=cols {
        let i = p[j];
        if i >= 1 && i <= rows {
            let r0 = i - 1;
            let c0 = j - 1;
            if let Some(&val) = scores[r0].get(c0) {
                if val.is_finite() && val > absent_floor {
                    row_to_col[r0] = Some(c0);
                    total_score += val as f64;
                }
            }
        }
    }

    let row_duals = (1..=rows).map(|i| max_valid - u[i]).collect();
    let col_duals = (1..=cols).map(|j| -v[j]).collect();

    LapJvResult {
        row_to_col,
        total_score,
        row_duals,
        col_duals,
    }
}

/// Optimal 1:1 bipartite matching via [`lapjv_max`] filtered by `abs_threshold` and column-rival
/// `margin_threshold` (matching [`crate::matrix::exclusive_assign`] contract without greedy order bias).
pub fn lapjv_exclusive_assign(
    matrix: &[Vec<f32>],
    abs_threshold: f32,
    margin_threshold: f32,
) -> Assignment {
    let rows = matrix.len();
    if rows == 0 {
        return Vec::new();
    }
    let cols = matrix.iter().map(Vec::len).max().unwrap_or(0);
    if cols == 0 {
        return vec![None; rows];
    }

    // Filter to entries >= abs_threshold (and > ABSENT)
    let mut filtered = vec![vec![ABSENT; cols]; rows];
    for r in 0..rows {
        for (c, &v) in matrix[r].iter().enumerate() {
            if v.is_finite() && v >= abs_threshold && v > -1e8 {
                filtered[r][c] = v;
            }
        }
    }

    let solved = lapjv_max(&filtered, -1e8);
    let mut out = vec![None; rows];
    for (r, opt_c) in solved.row_to_col.into_iter().enumerate() {
        let Some(c) = opt_c else { continue };
        let own = filtered[r][c];
        if !own.is_finite() || own < abs_threshold || own <= -1e8 {
            continue;
        }
        let mut rival = abs_threshold;
        for r2 in 0..rows {
            if r2 == r {
                continue;
            }
            let rv = filtered[r2][c];
            if rv.is_finite() && rv > rival {
                rival = rv;
            }
        }
        let margin = own - rival;
        if margin >= margin_threshold {
            out[r] = Some((c, own, margin));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lapjv_max_beats_greedy_and_handles_absent_and_rectangular_inputs() {
        // Classic greedy failure: greedy picks (0,0)=0.9 and gets 0.9+0.1=1.0,
        // whereas optimal 1:1 matching picks (0,1)=0.8 and (1,0)=0.85 -> total 1.65.
        let m = vec![vec![0.9, 0.8], vec![0.85, 0.1]];
        let res = lapjv_max(&m, -1e8);
        assert_eq!(res.row_to_col, vec![Some(1), Some(0)]);
        assert!((res.total_score - 1.65).abs() < 1e-6);

        // Rectangular 4x3 with ABSENT entries
        let rect = vec![
            vec![0.7, -1e9, 0.2],
            vec![0.8, 0.9, -1e9],
            vec![0.6, 0.85, 0.95],
            vec![0.1, 0.2, 0.3],
        ];
        let r_rect = lapjv_max(&rect, -1e8);
        // Check brute force best over 4 rows picking 3 distinct cols
        let mut best_bf = f64::NEG_INFINITY;
        for c0 in 0..3 {
            for c1 in 0..3 {
                if c1 == c0 { continue; }
                for c2 in 0..3 {
                    if c2 == c0 || c2 == c1 { continue; }
                    for leave in 0..4 {
                        let cols = [c0, c1, c2];
                        let mut k = 0;
                        let mut sum = 0.0f64;
                        let mut ok = true;
                        for r in 0..4 {
                            if r == leave { continue; }
                            let val = rect[r][cols[k]];
                            if val <= -1e8 { ok = false; break; }
                            sum += val as f64;
                            k += 1;
                        }
                        if ok && sum > best_bf {
                            best_bf = sum;
                        }
                    }
                }
            }
        }
        assert!((r_rect.total_score - best_bf).abs() < 1e-6, "got={} want={best_bf}", r_rect.total_score);

        // Margin gate filters weak rival margin
        let gated = lapjv_exclusive_assign(&[vec![0.80, 0.60], vec![0.78, 0.10]], 0.0, 0.05);
        // Optimal matching assigns r0->c1 (0.60, rival 0.10, margin 0.50 -> kept), r1->c0 (0.78, rival 0.80 -> margin -0.02 -> rejected)
        assert_eq!(gated[0].map(|x| x.0), Some(1));
        assert_eq!(gated[1], None);
    }
}
