//! Tokenless 4-slot DAG pointer head (`JevDagHead`):
//! Evaluates boundary hidden vectors at `<obs>`, `<topo>`, `<cons>`, and `<verd>` markers
//! without autoregressive token generation, enforcing `NormWatchdog` bounds and outputting
//! factorized constraint probabilities + reason bitmask (`min_factor_prob >= 0.95` auto-finalize).

use anyhow::{bail, Result};

use crate::math::{NormWatchdog, WatchdogVerdict};

#[derive(Debug, Clone, PartialEq)]
pub struct JevDagConfig {
    pub hidden_dim: usize,
    pub num_factors: usize,
    pub num_verdicts: usize,
    pub auto_finalize_threshold: f32,
}

impl Default for JevDagConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 768,
            num_factors: 4,
            num_verdicts: 4,
            auto_finalize_threshold: 0.95,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JevDagOutput {
    pub verdict_idx: usize,
    pub verdict_probs: Vec<f32>,
    pub factor_probs: Vec<f32>,
    pub min_factor_prob: f32,
    pub auto_finalize: bool,
    pub audit_reason_bits: u32,
    pub generated_tokens: usize,
    pub watchdog_triggered: bool,
}

/// Tokenless 4-slot DAG linear head (`wasm32`-clean, 0 autoregressive decoding).
#[derive(Debug, Clone)]
pub struct JevDagHead {
    pub cfg: JevDagConfig,
    /// `[hidden_dim, hidden_dim]` linear step weights for `<obs> -> <topo> -> <cons> -> <verd>`
    pub w_slot: [Vec<f32>; 4],
    /// `[num_factors, hidden_dim]` constraint factor projection on `<cons>` state
    pub w_factors: Vec<f32>,
    pub b_factors: Vec<f32>,
    /// `[num_verdicts, hidden_dim]` verdict projection on `<verd>` state
    pub w_verdict: Vec<f32>,
    pub b_verdict: Vec<f32>,
    pub watchdog: NormWatchdog,
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc = row[c].mul_add(x[c], acc);
        }
        out[r] = acc;
    }
    out
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_l = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        return vec![1.0 / (logits.len().max(1) as f32); logits.len()];
    }
    let mut exps: Vec<f64> = logits
        .iter()
        .map(|&v| if v.is_finite() { ((v - max_l) as f64).exp() } else { 0.0 })
        .collect();
    let sum: f64 = exps.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / (logits.len().max(1) as f32); logits.len()];
    }
    exps.drain(..).map(|e| (e / sum) as f32).collect()
}

impl JevDagHead {
    pub fn synthetic_for_tests(cfg: JevDagConfig, seed: u64) -> Self {
        let d = cfg.hidden_dim;
        let nf = cfg.num_factors;
        let nv = cfg.num_verdicts;
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_w = |scale: f32| -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((s >> 40) as f32) / 16777216.0) - 0.5) * 2.0 * scale
        };
        let inv_d = 1.0 / (d.max(1) as f32).sqrt();
        let w_slot = [
            (0..d * d).map(|_| next_w(inv_d)).collect(),
            (0..d * d).map(|_| next_w(inv_d)).collect(),
            (0..d * d).map(|_| next_w(inv_d)).collect(),
            (0..d * d).map(|_| next_w(inv_d)).collect(),
        ];
        Self {
            cfg,
            w_slot,
            w_factors: (0..nf * d).map(|_| next_w(inv_d)).collect(),
            b_factors: vec![0.0; nf],
            w_verdict: (0..nv * d).map(|_| next_w(inv_d)).collect(),
            b_verdict: vec![0.0; nv],
            watchdog: NormWatchdog::default(),
        }
    }

    /// Evaluates 4 boundary hidden vectors `[obs, topo, cons, verd]` in a single sequential
    /// DAG pass without generating any vocabulary tokens.
    pub fn forward_slots(&self, slots: [&[f32]; 4]) -> Result<JevDagOutput> {
        let d = self.cfg.hidden_dim;
        for (i, s) in slots.iter().enumerate() {
            if s.len() != d {
                bail!("slot[{i}] len {} != hidden_dim {d}", s.len());
            }
        }
        let mut watchdog_triggered = false;
        let mut state = vec![0.0f32; d];
        let mut cons_state = vec![0.0f32; d];
        for (idx, s) in slots.iter().enumerate() {
            if matches!(self.watchdog.check(s), WatchdogVerdict::FallbackToRule(_)) {
                watchdog_triggered = true;
            }
            let mut proj = matvec(&self.w_slot[idx], s, d, d);
            for j in 0..d {
                // Residual sequential DAG state flow across `<obs> -> <topo> -> <cons> -> <verd>`.
                let v = (0.5 * state[j] + proj[j]).tanh();
                proj[j] = v;
            }
            state = proj;
            if idx == 2 {
                cons_state = state.clone();
            }
        }
        if matches!(self.watchdog.check(&state), WatchdogVerdict::FallbackToRule(_)) {
            watchdog_triggered = true;
        }

        let mut factor_logits = matvec(&self.w_factors, &cons_state, self.cfg.num_factors, d);
        for (i, l) in factor_logits.iter_mut().enumerate() {
            *l += self.b_factors[i];
        }
        let factor_probs: Vec<f32> = factor_logits.into_iter().map(sigmoid).collect();
        let min_factor_prob = factor_probs
            .iter()
            .copied()
            .fold(1.0f32, f32::min);
        let mut audit_reason_bits = 0u32;
        for (i, &p) in factor_probs.iter().enumerate() {
            if i < 32 && p >= 0.5 {
                audit_reason_bits |= 1u32 << i;
            }
        }

        let mut verdict_logits = matvec(&self.w_verdict, &state, self.cfg.num_verdicts, d);
        for (i, l) in verdict_logits.iter_mut().enumerate() {
            *l += self.b_verdict[i];
        }
        let verdict_probs = softmax(&verdict_logits);
        let verdict_idx = verdict_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);

        let auto_finalize =
            !watchdog_triggered && min_factor_prob >= self.cfg.auto_finalize_threshold;

        Ok(JevDagOutput {
            verdict_idx,
            verdict_probs,
            factor_probs,
            min_factor_prob,
            auto_finalize,
            audit_reason_bits,
            generated_tokens: 0,
            watchdog_triggered,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jev_dag_head_emits_zero_tokens_and_respects_watchdog_and_auto_finalize() -> Result<()> {
        let cfg = JevDagConfig {
            hidden_dim: 16,
            num_factors: 4,
            num_verdicts: 3,
            auto_finalize_threshold: 0.95,
        };
        let mut head = JevDagHead::synthetic_for_tests(cfg, 42);
        head.b_factors = vec![4.0, 4.0, 4.0, 4.0];
        let s = vec![0.25f32; 16];
        let out = head.forward_slots([&s, &s, &s, &s])?;
        assert_eq!(out.generated_tokens, 0);
        assert!(!out.watchdog_triggered);
        assert!(out.min_factor_prob >= 0.95);
        assert!(out.auto_finalize);
        assert_eq!(out.audit_reason_bits, 0b1111);
        assert_eq!(out.verdict_probs.len(), 3);

        // Zero-norm input triggers NormWatchdog and disables auto_finalize.
        let zeros = vec![0.0f32; 16];
        let out_wd = head.forward_slots([&zeros, &s, &s, &s])?;
        assert!(out_wd.watchdog_triggered);
        assert!(!out_wd.auto_finalize);
        Ok(())
    }
}
