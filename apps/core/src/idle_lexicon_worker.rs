//! Preemptible on-device idle lexicon distillation gates.
//!
//! Ties `InteractiveHoldGuard` to the idle worker, skips cold model loads
//! under high recent fact-drop rates, and validates synthesized semantic
//! definitions against the source value sheet before they can enter L3.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Compatible with `commands::InteractiveHoldGuard`'s atomic counter.
#[derive(Debug, Default, Clone)]
pub struct PreemptionHoldTracker {
    active_interactive_holds: Arc<AtomicUsize>,
}

impl PreemptionHoldTracker {
    pub fn from_counter(counter: Arc<AtomicUsize>) -> Self {
        Self {
            active_interactive_holds: counter,
        }
    }

    pub fn counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.active_interactive_holds)
    }

    pub fn is_interactive_busy(&self) -> bool {
        self.active_interactive_holds.load(Ordering::Acquire) > 0
    }

    pub fn acquire_hold(&self) -> ScopedInteractiveHold {
        self.active_interactive_holds.fetch_add(1, Ordering::AcqRel);
        ScopedInteractiveHold {
            counter: Arc::clone(&self.active_interactive_holds),
        }
    }
}

pub struct ScopedInteractiveHold {
    counter: Arc<AtomicUsize>,
}

impl Drop for ScopedInteractiveHold {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreloadGateDecision {
    Proceed,
    /// Live search/UI command is running; yield immediately.
    SkipInteractiveBusy,
    /// Recent fact-gate drop rate is high and the model is cold; do not load it.
    SkipHighDropRateColdModel,
}

/// Evaluate before mapping model weights into RAM/VRAM.
pub fn evaluate_lexicon_preload_gate(
    tracker: &PreemptionHoldTracker,
    llm_currently_resident: bool,
    recent_fact_drop_rate: f32,
    skip_drop_threshold: f32,
) -> PreloadGateDecision {
    if tracker.is_interactive_busy() {
        return PreloadGateDecision::SkipInteractiveBusy;
    }
    if !llm_currently_resident && recent_fact_drop_rate >= skip_drop_threshold {
        return PreloadGateDecision::SkipHighDropRateColdModel;
    }
    PreloadGateDecision::Proceed
}

/// Runs one lexicon synthesis job only when the preload gate permits it.
/// `Ok(None)` means the job was skipped without loading the model.
pub fn run_guarded_lexicon_synthesis<T>(
    tracker: &PreemptionHoldTracker,
    llm_currently_resident: bool,
    recent_fact_drop_rate: f32,
    skip_drop_threshold: f32,
    synthesize: impl FnOnce() -> Result<T, String>,
) -> Result<Option<T>, String> {
    match evaluate_lexicon_preload_gate(
        tracker,
        llm_currently_resident,
        recent_fact_drop_rate,
        skip_drop_threshold,
    ) {
        PreloadGateDecision::Proceed => synthesize().map(Some),
        PreloadGateDecision::SkipInteractiveBusy
        | PreloadGateDecision::SkipHighDropRateColdModel => Ok(None),
    }
}

/// Source values extracted from a confirmed document.
#[derive(Debug, Clone)]
pub struct VerifiedValueSheet {
    /// (field, confirmed source value); at least two are required.
    pub confirmed_anchors: Vec<(String, String)>,
    /// Proper nouns/terms that must survive verbatim.
    pub protected_proper_terms: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SynthesisFactVerdict {
    Accepted { grounded_anchor_count: usize },
    RejectedInsufficientSheetAnchors,
    RejectedUngroundedGeneration,
    RejectedTermMutation { missing_or_mutated: String },
}

/// Deterministic `synthesis_fact_gate`:
/// 1. the source value sheet has at least two anchors,
/// 2. the target term and every protected proper term appear verbatim,
/// 3. at least two confirmed source values appear in the generated definition.
pub fn verify_synthesis_fact_gate(
    target_term: &str,
    synthesized_semantic: &str,
    sheet: &VerifiedValueSheet,
) -> SynthesisFactVerdict {
    if sheet.confirmed_anchors.len() < 2 {
        return SynthesisFactVerdict::RejectedInsufficientSheetAnchors;
    }

    let norm_syn = synthesized_semantic.to_lowercase();
    if !norm_syn.contains(&target_term.trim().to_lowercase()) {
        return SynthesisFactVerdict::RejectedTermMutation {
            missing_or_mutated: target_term.to_string(),
        };
    }

    for prop in &sheet.protected_proper_terms {
        let p = prop.trim();
        if !p.is_empty() && !norm_syn.contains(&p.to_lowercase()) {
            return SynthesisFactVerdict::RejectedTermMutation {
                missing_or_mutated: p.to_string(),
            };
        }
    }

    let grounded_anchor_count = sheet
        .confirmed_anchors
        .iter()
        .filter(|(_, val)| {
            let v = val.trim().to_lowercase();
            !v.is_empty() && norm_syn.contains(&v)
        })
        .count();

    if grounded_anchor_count < 2 {
        return SynthesisFactVerdict::RejectedUngroundedGeneration;
    }

    SynthesisFactVerdict::Accepted {
        grounded_anchor_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preload_gate_yields_to_interactive_hold_and_fact_gate_enforces_two_anchors() {
        let tracker = PreemptionHoldTracker::default();
        {
            let _hold = tracker.acquire_hold();
            assert_eq!(
                evaluate_lexicon_preload_gate(&tracker, true, 0.0, 0.5),
                PreloadGateDecision::SkipInteractiveBusy
            );
        }
        assert_eq!(
            evaluate_lexicon_preload_gate(&tracker, false, 0.65, 0.50),
            PreloadGateDecision::SkipHighDropRateColdModel
        );
        assert_eq!(
            evaluate_lexicon_preload_gate(&tracker, true, 0.65, 0.50),
            PreloadGateDecision::Proceed
        );

        let sheet = VerifiedValueSheet {
            confirmed_anchors: vec![
                ("cbam_embedded_co2".into(), "14.2 tCO2e".into()),
                ("batch_no".into(), "LOT-2026".into()),
            ],
            protected_proper_terms: vec!["CBAM".into()],
        };
        let good = "CBAM 신고서(LOT-2026)의 내재배출량은 14.2 tCO2e로 확정됨";
        assert_eq!(
            verify_synthesis_fact_gate("CBAM", good, &sheet),
            SynthesisFactVerdict::Accepted {
                grounded_anchor_count: 2
            }
        );
        assert_eq!(
            verify_synthesis_fact_gate("CBAM", "CBAM 신고서의 배출량을 확정함", &sheet),
            SynthesisFactVerdict::RejectedUngroundedGeneration
        );
    }

    #[test]
    fn tracker_shares_interactive_guard_counter() {
        let counter = Arc::new(AtomicUsize::new(0));
        let tracker = PreemptionHoldTracker::from_counter(Arc::clone(&counter));
        assert!(!tracker.is_interactive_busy());
        counter.fetch_add(1, Ordering::AcqRel);
        assert!(tracker.is_interactive_busy());
        counter.fetch_sub(1, Ordering::AcqRel);
        assert!(!tracker.is_interactive_busy());
    }
}
