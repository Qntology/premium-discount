//! Closed-loop routing: which of five operators leads and in what order they run, chosen from the situation instead of
//! a fixed pipeline.
//!
//! The operators are perceive (the vision library extracts cues), arbitrate (the judge: abstention, drift, ties,
//! physical veto, friction exemptions), decompose (split into sub-problems a slow, local sense can handle), guard and
//! act (protective posture, grip, a stop within one frame, zeroizing) and anchor and course (verified courses, fixed
//! badges, the slot lock, dead-end marks, the context baton). Five topologies recombine them:
//!
//! | topology | entry condition | order |
//! |---|---|---|
//! | [`Topology::CourseFirst`] | a verified course or baseline exists and the area is large | course → decompose → perceive → arbitrate |
//! | [`Topology::GuardFirst`] | harm would come before perception finishes | guard + decompose → arbitrate → perceive (veto) → course |
//! | [`Topology::GateBlockFirst`] | the first input is unstable (unreadable, shaking, cut-off speech) | arbitrate (block) → decompose ⇄ perceive → arbitrate → course |
//! | [`Topology::DualPlane`] | a privacy exposure, a link loss or audio ducking interrupts the task | guard on both planes (zeroize ∥ hold) → rejoin |
//! | [`Topology::CrossTestimony`] | sources contradict or tie, or nothing else applies | perceive in parallel → arbitrate → decompose (probe) → seal |
//!
//! The reflex plane (guard and act within one frame) runs whenever harm comes before perception, whatever the
//! topology. [`route`] is called again whenever the situation changes, so one scenario can move between topologies.
//! [`LoopTrace`] records what ran and reports loop violations: perception before the L0 gate, a split that was never
//! decomposed, a seal without a re-perception after the decomposition, and a lead operator other than the topology's.
//!
//! Model-free, `wasm32-unknown-unknown` clean.

use serde::{Deserialize, Serialize};

use crate::dimension::SurfaceDimension;

/// The five operators
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operator {
    Perceive,
    Arbitrate,
    Decompose,
    GuardAct,
    AnchorCourse,
}

/// The five problem-solving topologies
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Topology {
    CourseFirst,
    GuardFirst,
    GateBlockFirst,
    DualPlane,
    CrossTestimony,
}

impl Topology {
    pub const ALL: [Topology; 5] = [Topology::CourseFirst, Topology::GuardFirst, Topology::GateBlockFirst, Topology::DualPlane, Topology::CrossTestimony];

    /// The operator that runs first after this topology is chosen
    pub fn leading(self) -> Operator {
        match self {
            Topology::CourseFirst => Operator::AnchorCourse,
            Topology::GuardFirst | Topology::DualPlane => Operator::GuardAct,
            Topology::GateBlockFirst => Operator::Arbitrate,
            Topology::CrossTestimony => Operator::Perceive,
        }
    }

    /// The canonical order (a repeated pair stands for the decompose ⇄ perceive loop)
    pub fn order(self) -> &'static [Operator] {
        use Operator::*;
        match self {
            Topology::CourseFirst => &[AnchorCourse, Decompose, Perceive, Arbitrate],
            Topology::GuardFirst => &[GuardAct, Decompose, Arbitrate, Perceive, AnchorCourse],
            Topology::GateBlockFirst => &[Arbitrate, Decompose, Perceive, Decompose, Perceive, Arbitrate, AnchorCourse],
            Topology::DualPlane => &[GuardAct, Perceive, AnchorCourse],
            Topology::CrossTestimony => &[Perceive, Arbitrate, Decompose, Perceive, Arbitrate],
        }
    }
}

/// What interrupts a task
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interrupt {
    Privacy,
    CommsLoss,
    AudioDucked,
}

/// How the sources disagree
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Testimony {
    /// Two sources say opposite things (a checklist says "no corrosion", the photo shows corrosion)
    Contradiction,
    /// Candidates are level (`top_gap` below the decisive margin)
    Tie { top_gap: f32 },
    /// Nothing more can be observed that would separate them
    Unresolvable,
}

/// The situation the router reads. Every field is derived from observations by the caller's engines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Situation {
    /// A verified course, layout or drawing baseline exists for this place
    pub prior_course: bool,
    /// The area to search is large compared with what one look covers
    pub search_area_large: bool,
    /// Time until a fall, a collision or a slip would happen if nothing is done (ms)
    pub time_to_harm_ms: Option<f64>,
    /// Time the slowest perception route needed here takes (ms)
    pub perception_latency_ms: f64,
    /// The first input is unreadable, shaking, occluded or cut off
    pub input_unstable: bool,
    pub interrupt: Option<Interrupt>,
    pub testimony: Option<Testimony>,
}

impl Situation {
    /// Harm would arrive before perception could finish
    pub fn harm_before_perception(&self) -> bool {
        self.time_to_harm_ms.is_some_and(|t| t.is_finite() && t < self.perception_latency_ms)
    }
}

/// Why the router chose a topology
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteReason {
    InterruptDuringTask,
    HarmBeforePerception,
    UnstableInput,
    ContradictionOrTie,
    CourseBaseline,
    PerceiveFirst,
}

/// The router's choice
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Routing {
    pub topology: Topology,
    /// The reflex plane runs guard-and-act (harm comes before perception)
    pub reflex_guard: bool,
    pub reason: RouteReason,
}

/// Picks the topology for the cognitive plane: an interrupt first (the physical plane keeps holding underneath it),
/// then harm before perception, an unstable input, contradicting or tied sources, a course baseline over a large area,
/// and otherwise perception first.
pub fn route(s: &Situation) -> Routing {
    let harm = s.harm_before_perception();
    let (topology, reason) = if s.interrupt.is_some() {
        (Topology::DualPlane, RouteReason::InterruptDuringTask)
    } else if harm {
        (Topology::GuardFirst, RouteReason::HarmBeforePerception)
    } else if s.input_unstable {
        (Topology::GateBlockFirst, RouteReason::UnstableInput)
    } else if s.testimony.is_some() {
        (Topology::CrossTestimony, RouteReason::ContradictionOrTie)
    } else if s.prior_course && s.search_area_large {
        (Topology::CourseFirst, RouteReason::CourseBaseline)
    } else {
        (Topology::CrossTestimony, RouteReason::PerceiveFirst)
    };
    Routing { topology, reflex_guard: harm, reason }
}

/// What starts a split into sub-problems
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SplitTrigger {
    /// Unreadable (low resolution, tilt, glare holes, tremor): no language-model read, aim first
    ReadabilityBlocked { min_px_per_mm: f32, required_px_per_mm: f32 },
    /// The camera degraded (dark, fog, glass): probe by touch before stepping
    SensoryDegeneracy { valid_ratio: f32, drift_z: f64 },
    /// Vision says safe, touch says otherwise: veto and route around
    CrossModalContradiction { visual_score: f32, tactile_support_ratio: f32 },
    /// Candidates are level: probe more or defer to a person
    PerceptualTie { candidate_count: usize, top_gap: f32 },
    /// A private screen or ducked audio: split into a zeroizing plane and a holding plane
    PrivacyOrAudioInterrupt { epoch: u64, audio_ducked: bool },
    /// A record and the field (or two records) say opposite things: lock and escalate
    RecordContradiction { sources: usize },
    /// The utterance is still in flight (a dysarthric pause, a cut-off start): wait, then read it once
    UtteranceIncomplete { fragments: usize },
}

/// Which plane an operator ran on
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Plane {
    /// Within one frame, never queued behind language or speech
    Reflex,
    /// Perception, judgement and briefing
    Cognitive,
}

/// One loop event
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum LoopEvent {
    /// The L0 gate settled the surface (`probes` spent: 0 or 1)
    Gate { dim: SurfaceDimension, probes: u8 },
    Route { topology: Topology },
    Op { op: Operator, plane: Plane },
    Split { trigger: SplitTrigger },
    /// A verified outcome was sealed
    Seal,
    /// Deferred with a disposition (extra probing requested, a lock, an officer)
    Abstain,
}

/// A broken loop
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "violation", rename_all = "snake_case")]
pub enum LoopViolation {
    /// Cognitive perception ran before the L0 gate settled the surface
    PerceiveBeforeGate { at: usize },
    /// A split was never decomposed before the loop ended or sealed
    SplitNotDecomposed { at: usize },
    /// A split was decomposed and then sealed without perceiving again
    SealedWithoutReperception { at: usize },
    /// The first operator after a route is not the topology's leading one
    LeadMismatch { at: usize },
    /// The loop never sealed nor abstained
    NoTerminal,
}

/// The record of one closed loop
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LoopTrace {
    pub events: Vec<LoopEvent>,
}

impl LoopTrace {
    pub fn push(&mut self, e: LoopEvent) {
        self.events.push(e);
    }

    pub fn op(&mut self, op: Operator, plane: Plane) {
        self.events.push(LoopEvent::Op { op, plane });
    }

    /// Cognitive operators in the order they ran
    pub fn cognitive_order(&self) -> Vec<Operator> {
        self.events
            .iter()
            .filter_map(|e| match e {
                LoopEvent::Op { op, plane: Plane::Cognitive } => Some(*op),
                _ => None,
            })
            .collect()
    }

    /// Topologies in the order the router chose them
    pub fn routes(&self) -> Vec<Topology> {
        self.events
            .iter()
            .filter_map(|e| match e {
                LoopEvent::Route { topology } => Some(*topology),
                _ => None,
            })
            .collect()
    }

    pub fn violations(&self) -> Vec<LoopViolation> {
        let ev = &self.events;
        let mut out = Vec::new();
        let gate_at = ev.iter().position(|e| matches!(e, LoopEvent::Gate { .. }));
        if let Some(p) = ev.iter().position(|e| matches!(e, LoopEvent::Op { op: Operator::Perceive, plane: Plane::Cognitive })) {
            if gate_at.is_none_or(|g| g > p) {
                out.push(LoopViolation::PerceiveBeforeGate { at: p });
            }
        }
        for (i, e) in ev.iter().enumerate() {
            match e {
                LoopEvent::Split { .. } => {
                    let end = ev[i + 1..].iter().position(|x| matches!(x, LoopEvent::Seal | LoopEvent::Abstain)).map(|k| i + 1 + k);
                    let window = &ev[i + 1..end.unwrap_or(ev.len())];
                    match window.iter().position(|x| matches!(x, LoopEvent::Op { op: Operator::Decompose, .. })) {
                        None => out.push(LoopViolation::SplitNotDecomposed { at: i }),
                        Some(d) => {
                            let sealed = end.is_some_and(|j| matches!(ev[j], LoopEvent::Seal));
                            let reperceived = window[d + 1..].iter().any(|x| matches!(x, LoopEvent::Op { op: Operator::Perceive, .. }));
                            if sealed && !reperceived {
                                out.push(LoopViolation::SealedWithoutReperception { at: i });
                            }
                        }
                    }
                }
                LoopEvent::Route { topology } => {
                    let next = ev[i + 1..].iter().find_map(|x| match x {
                        LoopEvent::Op { op, .. } => Some(*op),
                        _ => None,
                    });
                    if next.is_some_and(|op| op != topology.leading()) {
                        out.push(LoopViolation::LeadMismatch { at: i });
                    }
                }
                _ => {}
            }
        }
        if !ev.iter().any(|e| matches!(e, LoopEvent::Seal | LoopEvent::Abstain)) {
            out.push(LoopViolation::NoTerminal);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sit() -> Situation {
        Situation { perception_latency_ms: 3_100.0, ..Default::default() }
    }

    #[test]
    fn each_entry_condition_picks_its_topology() {
        let mut s = sit();
        assert_eq!(route(&s).topology, Topology::CrossTestimony);
        assert_eq!(route(&s).reason, RouteReason::PerceiveFirst);
        s.prior_course = true;
        s.search_area_large = true;
        assert_eq!(route(&s).topology, Topology::CourseFirst);
        s.testimony = Some(Testimony::Tie { top_gap: 0.4 });
        assert_eq!(route(&s).topology, Topology::CrossTestimony);
        s.input_unstable = true;
        assert_eq!(route(&s).topology, Topology::GateBlockFirst);
        // a fall in 583 ms comes long before a 3.1 s answer
        s.time_to_harm_ms = Some(583.0);
        let r = route(&s);
        assert_eq!((r.topology, r.reflex_guard), (Topology::GuardFirst, true));
        s.interrupt = Some(Interrupt::Privacy);
        let r = route(&s);
        assert_eq!((r.topology, r.reflex_guard), (Topology::DualPlane, true), "the reflex plane keeps holding under the dual plane");
        // harm that perception can outrun does not lead
        let slow = Situation { time_to_harm_ms: Some(5_000.0), ..sit() };
        assert!(!route(&slow).reflex_guard);
    }

    fn closed_gate_block_loop() -> LoopTrace {
        let mut t = LoopTrace::default();
        t.push(LoopEvent::Gate { dim: SurfaceDimension::Planar2_5D, probes: 0 });
        t.push(LoopEvent::Route { topology: Topology::GateBlockFirst });
        t.op(Operator::Arbitrate, Plane::Cognitive);
        t.push(LoopEvent::Split { trigger: SplitTrigger::ReadabilityBlocked { min_px_per_mm: 3.2, required_px_per_mm: 4.0 } });
        t.op(Operator::Decompose, Plane::Cognitive);
        t.op(Operator::Perceive, Plane::Cognitive);
        t.op(Operator::Arbitrate, Plane::Cognitive);
        t.op(Operator::AnchorCourse, Plane::Cognitive);
        t.push(LoopEvent::Seal);
        t
    }

    #[test]
    fn a_closed_loop_has_no_violations() {
        let t = closed_gate_block_loop();
        assert_eq!(t.violations(), vec![]);
        assert_eq!(t.cognitive_order(), vec![Operator::Arbitrate, Operator::Decompose, Operator::Perceive, Operator::Arbitrate, Operator::AnchorCourse]);
        assert_eq!(t.routes(), vec![Topology::GateBlockFirst]);
    }

    #[test]
    fn broken_loops_are_reported() {
        // perception before the gate
        let mut t = LoopTrace::default();
        t.op(Operator::Perceive, Plane::Cognitive);
        t.push(LoopEvent::Gate { dim: SurfaceDimension::Fixed2D, probes: 0 });
        t.push(LoopEvent::Seal);
        assert_eq!(t.violations(), vec![LoopViolation::PerceiveBeforeGate { at: 0 }]);
        // a reflex guard before the gate is fine
        let mut r = LoopTrace::default();
        r.op(Operator::GuardAct, Plane::Reflex);
        r.push(LoopEvent::Gate { dim: SurfaceDimension::True3D, probes: 0 });
        r.push(LoopEvent::Seal);
        assert_eq!(r.violations(), vec![]);
        // a decomposition thrown away: sealed without perceiving again
        let mut d = closed_gate_block_loop();
        d.events.retain(|e| !matches!(e, LoopEvent::Op { op: Operator::Perceive, .. }));
        assert_eq!(d.violations(), vec![LoopViolation::SealedWithoutReperception { at: 3 }]);
        // a split with no decomposition at all
        let mut n = closed_gate_block_loop();
        n.events.retain(|e| !matches!(e, LoopEvent::Op { op: Operator::Decompose, .. }));
        assert_eq!(n.violations(), vec![LoopViolation::SplitNotDecomposed { at: 3 }]);
        // a fixed pipeline that perceives first under a gate-block route
        let mut p = LoopTrace::default();
        p.push(LoopEvent::Gate { dim: SurfaceDimension::Fixed2D, probes: 0 });
        p.push(LoopEvent::Route { topology: Topology::GateBlockFirst });
        p.op(Operator::Perceive, Plane::Cognitive);
        p.push(LoopEvent::Abstain);
        assert_eq!(p.violations(), vec![LoopViolation::LeadMismatch { at: 1 }]);
        // an abstention may end a split without a re-perception (a person decides)
        let mut a = LoopTrace::default();
        a.push(LoopEvent::Gate { dim: SurfaceDimension::Planar2_5D, probes: 0 });
        a.push(LoopEvent::Route { topology: Topology::CrossTestimony });
        a.op(Operator::Perceive, Plane::Cognitive);
        a.op(Operator::Arbitrate, Plane::Cognitive);
        a.push(LoopEvent::Split { trigger: SplitTrigger::PerceptualTie { candidate_count: 2, top_gap: 0.4 } });
        a.op(Operator::Decompose, Plane::Cognitive);
        a.push(LoopEvent::Abstain);
        assert_eq!(a.violations(), vec![]);
        assert_eq!(LoopTrace::default().violations(), vec![LoopViolation::NoTerminal]);
    }

    #[test]
    fn every_topology_leads_with_its_first_operator() {
        for t in Topology::ALL {
            assert_eq!(t.order()[0], t.leading(), "{t:?}");
        }
        let json = serde_json::to_string(&LoopEvent::Split { trigger: SplitTrigger::PerceptualTie { candidate_count: 4, top_gap: 0.0 } }).unwrap();
        assert!(json.contains("\"event\":\"split\""), "{json}");
    }
}
