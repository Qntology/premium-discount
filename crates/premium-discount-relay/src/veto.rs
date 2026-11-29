//! Physical veto: touch outranks sight.
//!
//! No optical or language inference beats a collapse under a probe, a slip, or a contact where vision saw free space.
//! Those are quarantined at once, whatever the camera's confidence (a dead-end mark, grade −2). The reverse holds as
//! well: a sweep that passes below the probe force through something vision or lidar marked as a wall (a bush, smoke)
//! supersedes the old occupancy. Records that contradict the field are locked, and level candidates are never matched:
//! more probing is requested, or a person decides. Only when touch says nothing does the visual score decide, and then
//! an uncertain camera asks for a probe before the step.
//!
//! [`PhysicalQuarantine`] keeps the marks: a quarantined place stays avoided until a solid re-probe at the same key, and
//! a superseded ghost stays passable. Model-free, no scenario literals.

use std::collections::{BTreeMap, BTreeSet};

use premium_discount_sds::TieKind;
use serde::{Deserialize, Serialize};

/// What a deferred decision needs
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainDisposition {
    /// Walk this many more steps or touches before deciding (a material boundary, an edge)
    RequestExtraTactileSteps { steps: u8 },
    /// A document and the field contradict each other: lock the disposition
    G2RejectContradictionLock,
    /// Nothing left to observe would separate the candidates: a person decides
    PendingOfficer,
}

/// The arbiter's verdict on one place or one decision
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum PhysicalVetoOutcome {
    /// Sight is confident and touch agrees or has nothing to add
    ConfirmedPass,
    /// Sight is unsure and nothing touched yet: probe before committing weight
    ProbeBeforeStep,
    /// Sight marks an obstacle and nothing contradicts it: route around
    VisualObstacle,
    /// Touch contradicted sight: avoid this place (grade −2 for a collapse, a slip or an unseen contact, −1 for soft ground)
    PhysicalTrapQuarantined { quarantine_key: String, grade: i32 },
    /// A low-force sweep passed through what sight called a wall
    TraversableGhostSupersede { superseded_mark_id: String },
    /// Deferred: contradiction or tie
    AbstainDefer { disposition: AbstainDisposition },
}

/// What was seen and felt at one place
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VetoEvidence {
    /// How sure sight is that the way is clear and firm (0 ..= 1)
    pub visual_score: f32,
    /// Measured over reference support under a probe (0 gave way, 1 solid); None when nothing probed
    pub support_ratio: Option<f32>,
    /// A slip at the contact
    pub slip: bool,
    /// Contact force where sight claimed free space (glass, a mirror) (N)
    pub unexpected_contact_n: Option<f32>,
    /// Sight or lidar marked this place as an obstacle
    pub vision_says_obstacle: bool,
    /// Peak force of a sweep through that obstacle (N); None when nothing swept
    pub sweep_through_obstacle_n: Option<f32>,
    /// Shape and top gap of a candidate match at this place
    pub tie: Option<(TieKindTag, f32)>,
    /// More steps or touches could still separate the candidates
    pub can_probe_more: bool,
    /// A record and the field contradict each other
    pub record_contradiction: bool,
}

/// [`TieKind`] as a serialisable tag
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TieKindTag {
    Decisive,
    PairConfusion,
    Flat,
}

impl From<TieKind> for TieKindTag {
    fn from(t: TieKind) -> Self {
        match t {
            TieKind::Decisive => TieKindTag::Decisive,
            TieKind::PairConfusion => TieKindTag::PairConfusion,
            TieKind::Flat => TieKindTag::Flat,
        }
    }
}

/// Thresholds of the arbiter
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicalVetoArbiter {
    /// At or below: the ground gave way (grade −2)
    pub collapse_ratio: f32,
    /// Below: not solid ground (soft, grade −1); at or above: firm
    pub solid_ratio: f32,
    /// A contact force at or above this, where sight saw nothing, is a real contact (N)
    pub contact_threshold_n: f32,
    /// A sweep below this through an obstacle proves it passable (N)
    pub ghost_pass_max_n: f32,
    /// A visual score below this asks for a probe before committing weight
    pub visual_trust_min: f32,
    /// A decisive top gap
    pub decisive_gap: f32,
    /// Steps requested when a tie can still be broken
    pub extra_steps: u8,
}

impl Default for PhysicalVetoArbiter {
    fn default() -> Self {
        PhysicalVetoArbiter {
            collapse_ratio: 0.3,
            solid_ratio: 0.8,
            contact_threshold_n: 0.2,
            ghost_pass_max_n: 5.0,
            visual_trust_min: 0.85,
            decisive_gap: 1.0,
            extra_steps: 5,
        }
    }
}

impl PhysicalVetoArbiter {
    /// Judges one place. Touch is read first and its verdict ignores `visual_score`.
    pub fn judge(&self, key: &str, e: &VetoEvidence) -> PhysicalVetoOutcome {
        let quarantine = |grade: i32| PhysicalVetoOutcome::PhysicalTrapQuarantined { quarantine_key: key.to_string(), grade };
        if let Some(c) = e.support_ratio.filter(|c| c.is_finite()) {
            if c <= self.collapse_ratio {
                return quarantine(-2);
            }
            if c < self.solid_ratio {
                return quarantine(-1);
            }
        }
        if e.slip {
            return quarantine(-2);
        }
        if !e.vision_says_obstacle && e.unexpected_contact_n.is_some_and(|f| f.is_finite() && f >= self.contact_threshold_n) {
            return quarantine(-2);
        }
        if e.vision_says_obstacle {
            if let Some(f) = e.sweep_through_obstacle_n.filter(|f| f.is_finite()) {
                if f < self.ghost_pass_max_n {
                    return PhysicalVetoOutcome::TraversableGhostSupersede { superseded_mark_id: key.to_string() };
                }
            }
        }
        if e.record_contradiction {
            return PhysicalVetoOutcome::AbstainDefer { disposition: AbstainDisposition::G2RejectContradictionLock };
        }
        if let Some((tie, gap)) = e.tie {
            if tie != TieKindTag::Decisive || !gap.is_finite() || gap < self.decisive_gap {
                let disposition = if e.can_probe_more {
                    AbstainDisposition::RequestExtraTactileSteps { steps: self.extra_steps }
                } else {
                    AbstainDisposition::PendingOfficer
                };
                return PhysicalVetoOutcome::AbstainDefer { disposition };
            }
        }
        if e.vision_says_obstacle {
            return PhysicalVetoOutcome::VisualObstacle;
        }
        let probed_firm = e.support_ratio.is_some_and(|c| c.is_finite() && c >= self.solid_ratio);
        if !probed_firm && !(e.visual_score.is_finite() && e.visual_score >= self.visual_trust_min) {
            return PhysicalVetoOutcome::ProbeBeforeStep;
        }
        PhysicalVetoOutcome::ConfirmedPass
    }
}

/// One avoided place
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalQuarantineEntry {
    pub grade: i32,
    pub since_ms: i64,
    pub hits: u32,
}

/// Places avoided after touch contradicted sight, and obstacles touch proved passable
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalQuarantine {
    #[serde(default)]
    pub entries: BTreeMap<String, PhysicalQuarantineEntry>,
    #[serde(default)]
    pub ghosts: BTreeSet<String>,
}

impl PhysicalQuarantine {
    /// Books an outcome; a later quarantine of the same key keeps the worst grade
    pub fn record(&mut self, outcome: &PhysicalVetoOutcome, now_ms: i64) {
        match outcome {
            PhysicalVetoOutcome::PhysicalTrapQuarantined { quarantine_key, grade } => {
                self.ghosts.remove(quarantine_key);
                let e = self.entries.entry(quarantine_key.clone()).or_insert(PhysicalQuarantineEntry { grade: *grade, since_ms: now_ms, hits: 0 });
                e.grade = e.grade.min(*grade);
                e.hits += 1;
            }
            PhysicalVetoOutcome::TraversableGhostSupersede { superseded_mark_id } => {
                if !self.entries.contains_key(superseded_mark_id) {
                    self.ghosts.insert(superseded_mark_id.clone());
                }
            }
            _ => {}
        }
    }

    pub fn is_quarantined(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub fn is_ghost(&self, key: &str) -> bool {
        self.ghosts.contains(key)
    }

    /// Lifts a quarantine only on a solid re-probe at the same key
    pub fn release_on_reprobe(&mut self, key: &str, support_ratio: f32, arbiter: &PhysicalVetoArbiter) -> bool {
        if support_ratio.is_finite() && support_ratio >= arbiter.solid_ratio {
            return self.entries.remove(key).is_some();
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arb() -> PhysicalVetoArbiter {
        PhysicalVetoArbiter::default()
    }

    #[test]
    fn a_collapse_under_the_probe_beats_any_visual_confidence() {
        let mut seen = Vec::new();
        for v in [0.0f32, 0.5, 0.97, 1.0] {
            let mud = VetoEvidence { visual_score: v, support_ratio: Some(0.05), ..Default::default() };
            seen.push(arb().judge("cell-7", &mud));
        }
        assert!(seen.iter().all(|o| *o == PhysicalVetoOutcome::PhysicalTrapQuarantined { quarantine_key: "cell-7".into(), grade: -2 }));
        let soft = VetoEvidence { visual_score: 1.0, support_ratio: Some(0.6), ..Default::default() };
        assert_eq!(arb().judge("k", &soft), PhysicalVetoOutcome::PhysicalTrapQuarantined { quarantine_key: "k".into(), grade: -1 });
        let slip = VetoEvidence { visual_score: 1.0, support_ratio: Some(0.95), slip: true, ..Default::default() };
        assert!(matches!(arb().judge("k", &slip), PhysicalVetoOutcome::PhysicalTrapQuarantined { grade: -2, .. }));
        let glass = VetoEvidence { visual_score: 0.99, unexpected_contact_n: Some(0.4), ..Default::default() };
        assert!(matches!(arb().judge("k", &glass), PhysicalVetoOutcome::PhysicalTrapQuarantined { grade: -2, .. }));
    }

    #[test]
    fn a_light_sweep_through_a_ghost_wall_restores_it_and_a_real_wall_stays() {
        let bush = VetoEvidence { visual_score: 0.1, vision_says_obstacle: true, sweep_through_obstacle_n: Some(3.4), ..Default::default() };
        assert_eq!(arb().judge("wall-3", &bush), PhysicalVetoOutcome::TraversableGhostSupersede { superseded_mark_id: "wall-3".into() });
        let wall = VetoEvidence { visual_score: 0.1, vision_says_obstacle: true, sweep_through_obstacle_n: Some(40.0), ..Default::default() };
        assert_eq!(arb().judge("wall-4", &wall), PhysicalVetoOutcome::VisualObstacle);
        let untouched = VetoEvidence { visual_score: 0.1, vision_says_obstacle: true, ..Default::default() };
        assert_eq!(arb().judge("wall-5", &untouched), PhysicalVetoOutcome::VisualObstacle);
    }

    #[test]
    fn without_touch_the_visual_score_decides() {
        let sure = VetoEvidence { visual_score: 0.95, ..Default::default() };
        let unsure = VetoEvidence { visual_score: 0.62, ..Default::default() };
        assert_eq!(arb().judge("k", &sure), PhysicalVetoOutcome::ConfirmedPass);
        assert_eq!(arb().judge("k", &unsure), PhysicalVetoOutcome::ProbeBeforeStep);
        let probed = VetoEvidence { visual_score: 0.62, support_ratio: Some(0.92), ..Default::default() };
        assert_eq!(arb().judge("k", &probed), PhysicalVetoOutcome::ConfirmedPass);
    }

    #[test]
    fn ties_and_contradictions_are_deferred_never_matched() {
        let corners = VetoEvidence { visual_score: 0.9, tie: Some((TieKindTag::Flat, 0.0)), can_probe_more: true, ..Default::default() };
        assert_eq!(arb().judge("k", &corners), PhysicalVetoOutcome::AbstainDefer { disposition: AbstainDisposition::RequestExtraTactileSteps { steps: 5 } });
        let twins = VetoEvidence { visual_score: 0.9, tie: Some((TieKindTag::Decisive, 0.4)), can_probe_more: false, ..Default::default() };
        assert_eq!(arb().judge("k", &twins), PhysicalVetoOutcome::AbstainDefer { disposition: AbstainDisposition::PendingOfficer });
        let clear = VetoEvidence { visual_score: 0.9, tie: Some((TieKindTag::Decisive, 1.9)), ..Default::default() };
        assert_eq!(arb().judge("k", &clear), PhysicalVetoOutcome::ConfirmedPass);
        let report = VetoEvidence { visual_score: 0.9, record_contradiction: true, ..Default::default() };
        assert_eq!(arb().judge("k", &report), PhysicalVetoOutcome::AbstainDefer { disposition: AbstainDisposition::G2RejectContradictionLock });
        // touch still outranks a contradiction or a tie
        let both = VetoEvidence { support_ratio: Some(0.1), record_contradiction: true, tie: Some((TieKindTag::Flat, 0.0)), ..Default::default() };
        assert!(matches!(arb().judge("k", &both), PhysicalVetoOutcome::PhysicalTrapQuarantined { .. }));
        assert_eq!(TieKindTag::from(TieKind::PairConfusion), TieKindTag::PairConfusion);
    }

    #[test]
    fn the_quarantine_sticks_until_a_solid_reprobe() {
        let a = arb();
        let mut q = PhysicalQuarantine::default();
        q.record(&a.judge("cell-7", &VetoEvidence { support_ratio: Some(0.6), ..Default::default() }), 10);
        q.record(&a.judge("cell-7", &VetoEvidence { support_ratio: Some(0.1), ..Default::default() }), 20);
        assert_eq!(q.entries["cell-7"], PhysicalQuarantineEntry { grade: -2, since_ms: 10, hits: 2 });
        // a ghost verdict never lifts a quarantine
        q.record(&PhysicalVetoOutcome::TraversableGhostSupersede { superseded_mark_id: "cell-7".into() }, 30);
        assert!(q.is_quarantined("cell-7") && !q.is_ghost("cell-7"));
        assert!(!q.release_on_reprobe("cell-7", 0.7, &a));
        assert!(q.release_on_reprobe("cell-7", 0.9, &a));
        assert!(!q.is_quarantined("cell-7"));
        q.record(&PhysicalVetoOutcome::TraversableGhostSupersede { superseded_mark_id: "wall-3".into() }, 40);
        assert!(q.is_ghost("wall-3"));
        let json = serde_json::to_string(&q).unwrap();
        assert_eq!(serde_json::from_str::<PhysicalQuarantine>(&json).unwrap(), q);
    }
}
