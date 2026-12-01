//! Conditional chains: a multi-stage task completes with `∏ P(L_k | L_{k−1}, C_{k−1})`, so a failure is charged to the
//! first layer that broke, not to every layer after it.
//!
//! [`ChainRun`] records one attempt step by step. A step fails when it did not complete, and also when it lost a
//! context bit the next layer needs (an unperceived failure: the user hears "done" while the unit scale or the slot
//! lock was dropped on the way). A step taken through a modality switch (magnifier to speech, for example) is exempt
//! from failure, but its context carry is still checked. The root-cause layer is the first failing one, and the fault
//! mask carries that bit alone. [`ConditionalChainStat`] pools runs: attempts and successes per transition and carried
//! context, root-cause counts per layer.
//!
//! Model-free, `wasm32-unknown-unknown` clean, no global state.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Context that must survive a layer change (`C_{k−1}`), as bits
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContextCarryMask(pub u16);

impl ContextCarryMask {
    /// The spoken slot lock (badge numbers frozen while the user listens)
    pub const SPOKEN_SLOT_LOCK: u16 = 1 << 0;
    /// The support hand's anchor force is held
    pub const ANCHOR_FORCE_HELD: u16 = 1 << 1;
    /// Audio gain restored after ducking
    pub const AUDIO_GAIN_UNDUCKED: u16 = 1 << 2;
    /// A table or drawing unit scale carried to the next reading
    pub const UNIT_SCALE_CARRIED: u16 = 1 << 3;
    /// The privacy epoch was zeroized without residue
    pub const ZEROIZE_CLEAN: u16 = 1 << 4;
    /// The live peek and the committed reading agree (|Δz| < 1e-12)
    pub const PEEK_LIVE_UNPOLLUTED: u16 = 1 << 5;
    /// The relay key of the record being worked on
    pub const RELAY_KEY_CARRIED: u16 = 1 << 6;

    pub const fn new(bits: u16) -> Self {
        ContextCarryMask(bits)
    }

    pub fn contains(self, other: ContextCarryMask) -> bool {
        self.0 & other.0 == other.0
    }

    /// Bits of `required` this mask does not carry
    pub fn missing(self, required: ContextCarryMask) -> ContextCarryMask {
        ContextCarryMask(required.0 & !self.0)
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// One layer change of an attempt
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainStep {
    pub from_layer: u8,
    pub to_layer: u8,
    /// What reached `to_layer`
    pub carry: ContextCarryMask,
    /// What `to_layer` needs
    pub required: ContextCarryMask,
    /// The step itself completed
    pub succeeded: bool,
    /// The step went through a modality switch (its slowness or rewind is not a failure)
    pub exempted_by_modality_switch: bool,
}

/// How one step was judged
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum StepVerdict {
    Passed,
    /// Completed through a modality switch with its context intact
    Exempted,
    /// Lost context (charged to `from_layer`, which failed to hand it over) or did not complete (charged to `to_layer`)
    Failed { layer: u8, lost: ContextCarryMask },
}

/// One attempt, step by step
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainRun {
    pub steps: Vec<(ChainStep, StepVerdict)>,
    pub root_cause: Option<u8>,
}

impl ChainRun {
    pub fn step(&mut self, s: ChainStep) -> StepVerdict {
        let lost = s.carry.missing(s.required);
        let verdict = if !lost.is_empty() {
            StepVerdict::Failed { layer: s.from_layer, lost }
        } else if s.exempted_by_modality_switch {
            StepVerdict::Exempted
        } else if s.succeeded {
            StepVerdict::Passed
        } else {
            StepVerdict::Failed { layer: s.to_layer, lost }
        };
        if let StepVerdict::Failed { layer, .. } = verdict {
            self.root_cause.get_or_insert(layer);
        }
        self.steps.push((s, verdict));
        verdict
    }

    /// The fault mask: the root-cause layer's bit only (layer 1 is bit 0)
    pub fn fault_steps_mask(&self) -> u16 {
        self.root_cause.filter(|l| (1..=16).contains(l)).map_or(0, |l| 1u16 << (l - 1))
    }

    /// Every step passed or was exempt
    pub fn completed(&self) -> bool {
        self.root_cause.is_none() && !self.steps.is_empty()
    }
}

/// Pooled runs of one scope
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConditionalChainStat {
    /// `"from>to|carry"` → (attempts, successes)
    #[serde(default)]
    pub transitions: BTreeMap<String, (u64, u64)>,
    /// Root-cause layer → runs it broke
    #[serde(default)]
    pub root_cause_counts: BTreeMap<u8, u64>,
    #[serde(default)]
    pub runs: u64,
    #[serde(default)]
    pub completed_runs: u64,
}

fn transition_key(from: u8, to: u8, carry: ContextCarryMask) -> String {
    format!("{from}>{to}|{:#06x}", carry.0)
}

impl ConditionalChainStat {
    /// Adds one attempt. Steps after the root cause are not counted: the chain was already broken there.
    pub fn absorb_run(&mut self, run: &ChainRun) {
        if run.steps.is_empty() {
            return;
        }
        self.runs += 1;
        if run.completed() {
            self.completed_runs += 1;
        }
        for (s, v) in &run.steps {
            let e = self.transitions.entry(transition_key(s.from_layer, s.to_layer, s.carry)).or_insert((0, 0));
            e.0 += 1;
            match v {
                StepVerdict::Passed | StepVerdict::Exempted => e.1 += 1,
                StepVerdict::Failed { .. } => break,
            }
        }
        if let Some(l) = run.root_cause {
            *self.root_cause_counts.entry(l).or_insert(0) += 1;
        }
    }

    pub fn merge_from(&mut self, other: &ConditionalChainStat) {
        for (k, (a, s)) in &other.transitions {
            let e = self.transitions.entry(k.clone()).or_insert((0, 0));
            e.0 += a;
            e.1 += s;
        }
        for (l, n) in &other.root_cause_counts {
            *self.root_cause_counts.entry(*l).or_insert(0) += n;
        }
        self.runs += other.runs;
        self.completed_runs += other.completed_runs;
    }

    /// `P(L_to | L_from, carry)`, or None before any attempt
    pub fn conditional_prob(&self, from_layer: u8, to_layer: u8, carry: ContextCarryMask) -> Option<f64> {
        self.transitions
            .get(&transition_key(from_layer, to_layer, carry))
            .filter(|(a, _)| *a > 0)
            .map(|(a, s)| *s as f64 / *a as f64)
    }

    /// The product along a path of transitions, or None when one of them was never attempted
    pub fn end_to_end(&self, path: &[(u8, u8, ContextCarryMask)]) -> Option<f64> {
        path.iter().try_fold(1.0, |acc, (f, t, c)| self.conditional_prob(*f, *t, *c).map(|p| acc * p))
    }

    /// The layer that broke most runs
    pub fn dominant_root_cause(&self) -> Option<u8> {
        self.root_cause_counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|(l, _)| *l)
    }

    pub fn is_empty(&self) -> bool {
        self.runs == 0 && self.transitions.is_empty()
    }

    /// Log-survival hazard attribution along `path`: `w_m = -ln(S_m) / sum_j(-ln(S_j))`.
    /// Returns `None` if any transition on `path` has not been attempted; returns zero weights
    /// across all stages if every stage survives with probability `1.0`.
    pub fn log_survival_hazard_weights(&self, path: &[(u8, u8, ContextCarryMask)]) -> Option<Vec<StageHazardWeight>> {
        if path.is_empty() {
            return Some(Vec::new());
        }
        let mut raw = Vec::with_capacity(path.len());
        let mut total_h = 0.0f64;
        for &(from_layer, to_layer, carry) in path {
            let s = self.conditional_prob(from_layer, to_layer, carry)?.clamp(1e-12, 1.0);
            let h = if (s - 1.0).abs() <= 1e-15 { 0.0 } else { -s.ln() };
            total_h += h;
            raw.push((from_layer, to_layer, s, h));
        }
        Some(
            raw.into_iter()
                .map(|(from_layer, to_layer, survival_prob, neg_log_survival)| StageHazardWeight {
                    from_layer,
                    to_layer,
                    survival_prob,
                    neg_log_survival,
                    weight: if total_h > 0.0 { neg_log_survival / total_h } else { 0.0 },
                })
                .collect(),
        )
    }
}

/// Proportional hazard weight assigned to one stage via `-ln(S_m)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageHazardWeight {
    pub from_layer: u8,
    pub to_layer: u8,
    pub survival_prob: f64,
    pub neg_log_survival: f64,
    pub weight: f64,
}

/// Completion of `k` stages with per-stage probability `p` and `traps` stages that pass only `trap_p` of the time
pub fn chain_completion(p: f64, k: u32, traps: u32, trap_p: f64) -> f64 {
    let plain = k.saturating_sub(traps);
    p.powi(plain as i32) * trap_p.powi(traps.min(k) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLOT: u16 = ContextCarryMask::SPOKEN_SLOT_LOCK;
    const UNIT: u16 = ContextCarryMask::UNIT_SCALE_CARRIED;

    fn step(from: u8, carry: u16, required: u16, ok: bool, switch: bool) -> ChainStep {
        ChainStep {
            from_layer: from,
            to_layer: from + 1,
            carry: ContextCarryMask(carry),
            required: ContextCarryMask(required),
            succeeded: ok,
            exempted_by_modality_switch: switch,
        }
    }

    #[test]
    fn the_first_broken_layer_is_the_only_one_charged() {
        let mut run = ChainRun::default();
        run.step(step(1, SLOT, SLOT, true, false));
        run.step(step(2, SLOT, SLOT, false, false));
        // the later layer fails as well, but the chain was already broken at layer 3
        run.step(step(3, SLOT, SLOT, false, false));
        assert_eq!(run.root_cause, Some(3));
        assert_eq!(run.fault_steps_mask(), 1 << 2);
        assert!(!run.completed());
    }

    #[test]
    fn a_step_that_succeeds_but_drops_the_unit_scale_is_an_unperceived_failure() {
        let mut run = ChainRun::default();
        run.step(step(1, SLOT | UNIT, SLOT, true, false));
        let v = run.step(step(2, SLOT, SLOT | UNIT, true, false));
        assert_eq!(v, StepVerdict::Failed { layer: 2, lost: ContextCarryMask(UNIT) });
        run.step(step(3, SLOT | UNIT, SLOT, true, false));
        run.step(step(4, SLOT | UNIT, SLOT, true, false));
        assert_eq!(run.root_cause, Some(2), "the layer that failed to hand the unit scale over");
        assert_eq!(run.fault_steps_mask(), 1 << 1);
    }

    #[test]
    fn a_modality_switch_is_exempt_only_while_the_context_carries() {
        let mut clean = ChainRun::default();
        assert_eq!(clean.step(step(3, SLOT | UNIT, SLOT | UNIT, false, true)), StepVerdict::Exempted);
        clean.step(step(4, SLOT | UNIT, SLOT, true, false));
        assert!(clean.completed());
        assert_eq!(clean.fault_steps_mask(), 0);
        let mut lossy = ChainRun::default();
        assert_eq!(lossy.step(step(3, UNIT, SLOT | UNIT, true, true)), StepVerdict::Failed { layer: 3, lost: ContextCarryMask(SLOT) });
    }

    #[test]
    fn pooled_runs_give_conditional_and_end_to_end_probabilities() {
        let mut stat = ConditionalChainStat::default();
        for i in 0..20 {
            let mut run = ChainRun::default();
            run.step(step(1, SLOT, SLOT, true, false));
            // one in four attempts breaks at layer 3
            run.step(step(2, SLOT, SLOT, i % 4 != 0, false));
            run.step(step(3, SLOT, SLOT, true, false));
            stat.absorb_run(&run);
        }
        let c = ContextCarryMask(SLOT);
        assert_eq!(stat.conditional_prob(1, 2, c), Some(1.0));
        assert_eq!(stat.conditional_prob(2, 3, c), Some(0.75));
        assert_eq!(stat.conditional_prob(3, 4, c), Some(1.0), "steps after a break are not counted");
        assert_eq!(stat.transitions["3>4|0x0001"].0, 15);
        assert_eq!(stat.end_to_end(&[(1, 2, c), (2, 3, c), (3, 4, c)]), Some(0.75));
        assert_eq!(stat.end_to_end(&[(1, 2, c), (4, 5, c)]), None);
        assert_eq!(stat.root_cause_counts.get(&3), Some(&5));
        assert_eq!(stat.dominant_root_cause(), Some(3));
        assert_eq!((stat.runs, stat.completed_runs), (20, 15));
        let mut merged = stat.clone();
        merged.merge_from(&stat);
        assert_eq!(merged.conditional_prob(2, 3, c), Some(0.75));
        assert_eq!(merged.runs, 40);
        let json = serde_json::to_string(&stat).unwrap();
        assert_eq!(serde_json::from_str::<ConditionalChainStat>(&json).unwrap(), stat);
        assert_eq!(serde_json::from_str::<ConditionalChainStat>("{}").unwrap(), ConditionalChainStat::default());
    }

    #[test]
    fn a_scope_keeps_its_chains_and_older_files_read_without_them() {
        use crate::stats::ScopeStat;
        let mut s = ScopeStat::default();
        assert!(!serde_json::to_string(&s).unwrap().contains("chains"), "an empty chain map is not written");
        let mut run = ChainRun::default();
        run.step(step(1, SLOT, SLOT, true, false));
        s.chains.entry("blind-course".into()).or_default().absorb_run(&run);
        assert!(!s.is_empty(), "a chain-only scope is not empty");
        assert_eq!(s.observations(), 1);
        let mut pooled = ScopeStat::default();
        pooled.absorb(s.clone(), 0);
        pooled.absorb(s.clone(), 0);
        assert_eq!(pooled.chains["blind-course"].runs, 2);
        let back: ScopeStat = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back, s);
        let old: ScopeStat = serde_json::from_str("{}").unwrap();
        assert!(old.chains.is_empty());
    }

    #[test]
    fn five_stages_at_85_percent_complete_44_percent_and_two_traps_ten() {
        assert!((chain_completion(0.85, 5, 0, 0.40) - 0.4437).abs() < 1e-4);
        assert!((chain_completion(0.85, 5, 1, 0.40) - 0.2088).abs() < 1e-4);
        assert!((chain_completion(0.85, 5, 2, 0.40) - 0.0983).abs() < 1e-4);
    }

    #[test]
    fn log_survival_hazard_weights_attribute_root_bottlenecks_and_sum_to_one() {
        let mut stat = ConditionalChainStat::default();
        let c = ContextCarryMask(SLOT);
        // Transition 1->2 survives 1/2 of attempts, transition 2->3 survives 1/4 of attempts -> -ln(0.5) : -ln(0.25) = 1 : 2
        stat.transitions.insert(transition_key(1, 2, c), (4, 2));
        stat.transitions.insert(transition_key(2, 3, c), (4, 1));
        let w = stat.log_survival_hazard_weights(&[(1, 2, c), (2, 3, c)]).unwrap();
        assert_eq!(w.len(), 2);
        assert!((w[0].weight - 1.0 / 3.0).abs() < 1e-12);
        assert!((w[1].weight - 2.0 / 3.0).abs() < 1e-12);
        assert!(((w[0].weight + w[1].weight) - 1.0).abs() < 1e-12);

        stat.transitions.insert(transition_key(3, 4, c), (4, 4));
        stat.transitions.insert(transition_key(4, 5, c), (4, 4));
        let clean = stat.log_survival_hazard_weights(&[(3, 4, c), (4, 5, c)]).unwrap();
        assert!(clean.iter().all(|s| s.weight == 0.0));
        assert!(stat.log_survival_hazard_weights(&[(1, 2, c), (9, 10, c)]).is_none());
    }
}
