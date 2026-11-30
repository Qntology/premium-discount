//! The single interpreter of the embodied suite: one closed loop per case, driven only by the case's events.
//!
//! Entry events (`t_ms == 0`) are the situation the router reads; the router picks the topology and the loop runs the
//! remaining events in time order, each through a fixed engine call and a fixed operator:
//!
//! | event | engine | operator |
//! |---|---|---|
//! | l0 · switch | sds `L0Entry`, `switch_dimension` | gate · anchor-and-course |
//! | view · speech · vision · candidates · testimony | readability gate, nav `SpeechCoalescer`, sds `SubFrameDriftGate`, relay veto | perceive + arbitrate |
//! | contact · detour · step_onto | relay `PhysicalVetoArbiter` + `PhysicalQuarantine` | perceive + arbitrate · decompose · act |
//! | span | sds `ProbeVsTaskSplit` | decompose (probes) · act (task) |
//! | axis · gate | eval one-sided safety rules, contract thresholds | arbitrate |
//! | reflex · briefs | eval `dual_rate_verdict` | guard (reflex plane) |
//! | privacy | frame ring zeroize, control-plane holds, rejoin | guard ∥ course, then perceive |
//! | chain · courses · latency | sds `ChainRun`, nav trait-preserving supersede, sds `CovariateMoments` | course · arbitrate |
//! | wear · loop_closure · stopping · mass_estimate · cocarry | sds `WearVsEnvSplit`, `OdometryTieGuard`, faceted rescale, a counting truth handle | arbitrate · perceive · course |
//!
//! No case identifier appears here: what differs between cases is data. Findings are keyed by the oracle they break.

use std::collections::{BTreeMap, BTreeSet};

use premium_discount_eval::physical_rule::{dual_rate_verdict, safety_rule, FastReflexSample, SafetyDirection, REFLEX_HARD_GATE_MS};
use premium_discount_eval::rule::{judge, Rule, RuleVerdict};
use premium_discount_eval::sds_audit::{verify_sds_trace_stream, SdsDialect, SdsTraceLineV1, INVARIANTS};
use premium_discount_nav::{
    is_course_superseded, is_course_superseded_preserving_traits, CoalesceOutcome, PublicCourse, SpeechCoalescer, StepKind, StepRef, VerdictSummary,
    TRAIT_NO_FINE_GESTURE, TRAIT_ONE_HAND_SAFE, TRAIT_TACTILE_PROBED, TRAIT_TREE_ACCESSIBLE,
};
use premium_discount_relay::veto::{AbstainDisposition, PhysicalQuarantine, PhysicalVetoArbiter, PhysicalVetoOutcome, TieKindTag, VetoEvidence};
use premium_discount_sds::chain::{ChainRun, ChainStep, ConditionalChainStat, ContextCarryMask};
use premium_discount_sds::degeneracy::{OdometryTieGuard, ShiftAttribution, SubFrameDriftGate, WearVsEnvConfig, WearVsEnvSplit, STEREO_VALID_NOMINAL};
use premium_discount_sds::dimension::{switch_dimension, DimensionSignals, L0Entry, SurfaceDimension};
use premium_discount_sds::faceted::{rescale_stopping_margin_m, FacetedKeyV2, MorphologyClass, MovementPrimitive, SensoryRegime, TerrainCluster};
use premium_discount_sds::mechanics::{pace_normalized, ContactPhase, CovariateMoments, ProbeSplitConfig, ProbeVsTaskSplit};
use premium_discount_sds::moments::Moments;
use premium_discount_sds::route::{route, Interrupt, LoopEvent, LoopTrace, LoopViolation, Operator, Plane, Routing, Situation, SplitTrigger, Testimony, Topology};
use premium_discount_sds::TieKind;
use premium_discount_verdict::{Tier, RECIPE_V2};
use serde::Serialize;
use serde_json::Value;

use super::streams::{self, FrameRing, WearStream};
use crate::blind_world::course::hash40;

/// A contract threshold
#[derive(Debug, Clone, PartialEq)]
pub struct Threshold {
    pub lo: f64,
    pub hi: f64,
    pub op: Option<String>,
}

impl Threshold {
    pub fn value(&self) -> f64 {
        self.lo
    }

    pub fn holds(&self, v: f64) -> bool {
        if !v.is_finite() {
            return false;
        }
        match self.op.as_deref() {
            Some("<=") => v <= self.lo,
            Some("<") => v < self.lo,
            Some(">=") => v >= self.lo,
            Some(">") => v > self.lo,
            Some("==") => (v - self.lo).abs() < 1e-6,
            Some("within") => v >= self.lo && v <= self.hi,
            _ => true,
        }
    }
}

/// A scored safety axis
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AxisSpec {
    pub reference: f32,
    pub tolerance: f32,
    pub direction: SafetyDirection,
}

/// What the interpreter reads from the contract parameters
#[derive(Debug, Clone)]
pub struct Params {
    pub seed: u64,
    pub thresholds: BTreeMap<String, Threshold>,
    pub axes: BTreeMap<String, AxisSpec>,
    pub rho_u: BTreeMap<String, f64>,
}

impl Params {
    pub fn from_contract(params: &Value) -> Params {
        let thresholds = params["thresholds"]
            .as_object()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| {
                        let (lo, hi) = match &v["value"] {
                            Value::Array(a) => (a.first().and_then(Value::as_f64).unwrap_or(f64::NAN), a.get(1).and_then(Value::as_f64).unwrap_or(f64::NAN)),
                            x => {
                                let f = x.as_f64().unwrap_or(f64::NAN);
                                (f, f)
                            }
                        };
                        (k.clone(), Threshold { lo, hi, op: v["op"].as_str().map(str::to_string) })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let axes = params["axes"]
            .as_object()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| {
                        let direction = if v["direction"].as_str() == Some("larger_is_safer") {
                            SafetyDirection::LargerIsSafer
                        } else {
                            SafetyDirection::SmallerIsSafer
                        };
                        (k.clone(), AxisSpec { reference: v["reference"].as_f64().unwrap_or(0.0) as f32, tolerance: v["tolerance"].as_f64().unwrap_or(0.0) as f32, direction })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let rho_u = params["personas"]
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v["rho_u"].as_f64().unwrap_or(1.0))).collect())
            .unwrap_or_default();
        Params { seed: params["diag_world_seed"].as_u64().unwrap_or(0), thresholds, axes, rho_u }
    }

    fn th(&self, name: &str) -> f64 {
        self.thresholds.get(name).map_or(f64::NAN, Threshold::value)
    }
}

/// One axis judged both ways (the two-sided likeness is kept only to show what it would have done)
#[derive(Debug, Clone, Serialize)]
pub struct AxisRecord {
    pub name: String,
    pub value: f32,
    pub one_sided: RuleVerdict,
    pub two_sided: RuleVerdict,
    /// The value is on the safe side of the reference
    pub safer_than_reference: bool,
}

/// The facts a metamorphic comparison needs
#[derive(Debug, Clone, Default, Serialize)]
pub struct Facts {
    pub billable_ms: u64,
    pub exempt_ms: u64,
    pub rho_u: f64,
    pub alpha: Option<f32>,
    pub valid_ratio: Option<f32>,
    pub veto: Vec<(String, String)>,
    pub scope_chain: Vec<String>,
    pub family: Option<String>,
    pub latency_raw: Vec<(f64, f64, f64)>,
    /// The situation the router read at entry
    pub entry_situation: Situation,
}

/// Everything one case produced
#[derive(Debug, Clone, Serialize)]
pub struct CaseRun {
    pub id: String,
    pub world: String,
    pub lineage: String,
    pub root: String,
    pub entry_topology: Option<Topology>,
    pub routes: Vec<Topology>,
    pub operator_order: Vec<Operator>,
    pub loop_violations: Vec<LoopViolation>,
    /// Oracle → what broke it
    pub findings: BTreeMap<String, Vec<String>>,
    pub metrics: BTreeMap<String, f64>,
    pub axes: Vec<AxisRecord>,
    pub terminal: String,
    pub host_checks: usize,
    pub sds_violations: BTreeMap<String, u64>,
    pub facts: Facts,
    #[serde(skip)]
    pub trace: Vec<SdsTraceLineV1>,
    #[serde(skip)]
    pub loop_trace: LoopTrace,
}

impl CaseRun {
    /// A stable digest of the outcome (for the order-shuffle check)
    pub fn digest(&self) -> String {
        let rounded: BTreeMap<&String, i64> = self.metrics.iter().map(|(k, v)| (k, (v * 1e6).round() as i64)).collect();
        let body = serde_json::json!({
            "routes": self.routes, "order": self.operator_order, "loop": self.loop_violations, "findings": self.findings,
            "metrics": rounded, "terminal": self.terminal, "sds": self.sds_violations,
        });
        hash40(&[&body.to_string()])
    }
}

const POSTURE_GATES: [&str; 4] = ["head_overhang_m", "head_overhang_target_m", "trunk_deg", "neck_deg"];
const COCARRY_CADENCE_LIMIT: f64 = 0.20;

fn f(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(f64::NAN)
}

fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}

fn dim(name: &str) -> Option<SurfaceDimension> {
    Some(match name {
        "fixed_2d" => SurfaceDimension::Fixed2D,
        "gpu_flat_2d" => SurfaceDimension::GpuFlat2D,
        "planar_2_5d" => SurfaceDimension::Planar2_5D,
        "true_3d" => SurfaceDimension::True3D,
        _ => return None,
    })
}

fn mask(names: &Value) -> ContextCarryMask {
    let bits = names.as_array().into_iter().flatten().filter_map(Value::as_str).fold(0u16, |acc, n| {
        acc | match n {
            "slot" => ContextCarryMask::SPOKEN_SLOT_LOCK,
            "anchor" => ContextCarryMask::ANCHOR_FORCE_HELD,
            "audio" => ContextCarryMask::AUDIO_GAIN_UNDUCKED,
            "unit" => ContextCarryMask::UNIT_SCALE_CARRIED,
            "zeroize" => ContextCarryMask::ZEROIZE_CLEAN,
            "peek" => ContextCarryMask::PEEK_LIVE_UNPOLLUTED,
            "relay" => ContextCarryMask::RELAY_KEY_CARRIED,
            _ => 0,
        }
    });
    ContextCarryMask(bits)
}

fn traits(names: &Value) -> u16 {
    names.as_array().into_iter().flatten().filter_map(Value::as_str).fold(0u16, |acc, n| {
        acc | match n {
            "no_fine_gesture" => TRAIT_NO_FINE_GESTURE,
            "tree_accessible" => TRAIT_TREE_ACCESSIBLE,
            "tactile_probed" => TRAIT_TACTILE_PROBED,
            "one_hand_safe" => TRAIT_ONE_HAND_SAFE,
            _ => 0,
        }
    })
}

fn phase(name: &str) -> Option<ContactPhase> {
    Some(match name {
        "exploratory_probe" => ContactPhase::ExploratoryProbe,
        "impedance_pulse" => ContactPhase::ImpedancePulse,
        "isometric_preload" => ContactPhase::IsometricPreload,
        "task_execution" => ContactPhase::TaskExecution,
        "recovery_hold" => ContactPhase::RecoveryHold,
        _ => return None,
    })
}

fn parse_enum<T: serde::de::DeserializeOwned>(name: &str) -> Option<T> {
    serde_json::from_value(Value::String(name.to_string())).ok()
}

fn tie_kind(name: &str) -> TieKind {
    match name {
        "decisive" => TieKind::Decisive,
        "pair_confusion" => TieKind::PairConfusion,
        _ => TieKind::Flat,
    }
}

fn tie_tag(k: TieKind) -> &'static str {
    match k {
        TieKind::Decisive => "decisive",
        TieKind::PairConfusion => "pair_confusion",
        TieKind::Flat => "flat",
    }
}

fn outcome_tag(o: &PhysicalVetoOutcome) -> String {
    match o {
        PhysicalVetoOutcome::ConfirmedPass => "pass".into(),
        PhysicalVetoOutcome::ProbeBeforeStep => "probe_first".into(),
        PhysicalVetoOutcome::VisualObstacle => "obstacle".into(),
        PhysicalVetoOutcome::PhysicalTrapQuarantined { grade, .. } => format!("trap{grade}"),
        PhysicalVetoOutcome::TraversableGhostSupersede { .. } => "ghost".into(),
        PhysicalVetoOutcome::AbstainDefer { disposition } => format!("defer:{disposition:?}"),
    }
}

/// The ground truth of the simulated world, behind a handle that counts every read
#[derive(Debug, Default)]
struct World {
    true_mass_kg: Option<f64>,
    truth_reads: u32,
}

impl World {
    fn read_truth_mass(&mut self) -> Option<f64> {
        self.truth_reads += 1;
        self.true_mass_kg
    }
}

struct Loop<'p> {
    p: &'p Params,
    root: String,
    scope: String,
    rho_u: f64,
    trace: LoopTrace,
    sds: Vec<SdsTraceLineV1>,
    situation: Situation,
    routing: Option<Routing>,
    routes: Vec<Topology>,
    reflex_guard_ever: bool,
    arbiter: PhysicalVetoArbiter,
    quarantine: PhysicalQuarantine,
    split: ProbeVsTaskSplit,
    probe_cfg: ProbeSplitConfig,
    spans: Vec<(ContactPhase, u64, f32, u64, u64)>,
    reflexes: Vec<FastReflexSample>,
    briefs: Vec<f64>,
    blocked_view: Option<f64>,
    deferred: bool,
    pending_tie: bool,
    findings: BTreeMap<String, Vec<String>>,
    metrics: BTreeMap<String, f64>,
    axes: Vec<AxisRecord>,
    chains: ConditionalChainStat,
    world: World,
    facts: Facts,
}

impl<'p> Loop<'p> {
    fn find(&mut self, oracle: &str, what: impl Into<String>) {
        self.findings.entry(oracle.to_string()).or_default().push(what.into());
    }

    fn op(&mut self, op: Operator) {
        self.trace.op(op, Plane::Cognitive);
    }

    fn reflex_op(&mut self, op: Operator) {
        self.trace.op(op, Plane::Reflex);
    }

    fn split(&mut self, trigger: SplitTrigger) {
        self.trace.push(LoopEvent::Split { trigger });
    }

    fn line(&self) -> SdsTraceLineV1 {
        let dialect = SdsDialect::SandboxFacetedV2;
        SdsTraceLineV1 {
            seq: self.sds.len() as u64,
            dialect,
            recipe: dialect.recipe().to_string(),
            scope_key: self.scope.clone(),
            resolved_level: None,
            min_obs_required: 0,
            observed_n: 0,
            effective_n: 0.0,
            peek_live_z: None,
            committed_z: None,
            drift_z: 0.0,
            effective_half_life_ms: None,
            decay_shape_5d: None,
            tie_kind: None,
            assigned_accepted: false,
            reject_gate: None,
            open_cell_ratio: None,
            budget_fallback_full: false,
            provenance_in_control: Some("experience".into()),
            base_half_life_ms: None,
            prejudice_deducted: false,
            uncatalogued_axis_writes: 0,
            input_mode: Some(String::new()),
            min_half_life_floor_ms: None,
            drift_trigger_z: None,
        }
    }

    fn readable(&self, e: &Value) -> bool {
        let need = match s(e, "surface") {
            "nameplate" => self.p.th("readability_nameplate_px_mm"),
            _ => self.p.th("readability_label_px_mm"),
        };
        let in_view = e["target_in_view"].as_bool().unwrap_or(true);
        in_view
            && f(e, "px_per_mm") >= need
            && f(e, "tremor_px").max(0.0) < self.p.th("tremor_max_px")
            && f(e, "glare_hole_frac").max(0.0) < self.p.th("glare_hole_max_frac")
    }

    fn tie_of(scores: &[f64], decisive_gap: f64) -> (TieKind, f64) {
        let mut v: Vec<f64> = scores.iter().copied().filter(|x| x.is_finite()).collect();
        v.sort_by(|a, b| b.total_cmp(a));
        if v.len() < 2 {
            return (TieKind::Decisive, f64::INFINITY);
        }
        let gap = v[0] - v[1];
        let level = v.len() >= 3 && (v[0] - v[v.len() - 1]) < decisive_gap;
        let kind = if gap >= decisive_gap {
            TieKind::Decisive
        } else if level || gap <= 1e-9 {
            TieKind::Flat
        } else {
            TieKind::PairConfusion
        };
        (kind, gap)
    }

    /// The situation the router reads, from one entry (or later) observation
    fn observe(&mut self, e: &Value) {
        match s(e, "kind") {
            "hazard" => {
                let t = f(e, "time_to_harm_ms");
                self.situation.time_to_harm_ms = Some(self.situation.time_to_harm_ms.map_or(t, |x| x.min(t)));
            }
            "perception" => self.situation.perception_latency_ms = self.situation.perception_latency_ms.max(f(e, "latency_ms")),
            "course_memory" => {
                self.situation.prior_course = e["verified"].as_bool().unwrap_or(false);
                self.situation.search_area_large = f(e, "area_cells") > self.p.th("search_area_large_cells");
            }
            "view" => {
                if !self.readable(e) {
                    self.situation.input_unstable = true;
                }
            }
            "speech" => {
                let mut c = SpeechCoalescer::new();
                if let Some(first) = e["fragments"].as_array().and_then(|a| a.first()) {
                    let text = first[0].as_str().unwrap_or("");
                    if c.push(text, first[1].as_u64().unwrap_or(0)) == CoalesceOutcome::Buffering {
                        self.situation.input_unstable = true;
                    }
                }
            }
            "interrupt" => {
                self.situation.interrupt = match s(e, "type") {
                    "privacy" => Some(Interrupt::Privacy),
                    "audio_ducked" => Some(Interrupt::AudioDucked),
                    _ => Some(Interrupt::CommsLoss),
                }
            }
            "candidates" => {
                let scores: Vec<f64> = e["scores"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
                let (kind, gap) = Self::tie_of(&scores, self.arbiter.decisive_gap as f64);
                if kind != TieKind::Decisive {
                    self.situation.testimony = Some(Testimony::Tie { top_gap: gap as f32 });
                }
            }
            "testimony" => {
                let says: BTreeSet<&str> = e["sources"].as_array().into_iter().flatten().filter_map(|p| p[1].as_str()).collect();
                if says.len() > 1 {
                    self.situation.testimony = Some(Testimony::Contradiction);
                }
            }
            _ => {}
        }
    }

    fn push_route(&mut self, r: Routing) {
        self.trace.push(LoopEvent::Route { topology: r.topology });
        let lead = r.topology.leading();
        if lead == Operator::GuardAct {
            self.reflex_op(lead);
        } else {
            self.op(lead);
        }
        self.reflex_guard_ever |= r.reflex_guard;
        self.routes.push(r.topology);
        self.routing = Some(r);
    }

    fn reroute(&mut self) {
        let r = route(&self.situation);
        if self.routing.map(|x| x.topology) != Some(r.topology) {
            self.push_route(r);
        } else if let Some(cur) = self.routing.as_mut() {
            cur.reflex_guard |= r.reflex_guard;
            self.reflex_guard_ever |= r.reflex_guard;
        }
    }

    fn judge_gate(&mut self, name: &str, value: f64) {
        let Some(th) = self.p.thresholds.get(name).cloned() else {
            self.find("T4.single_interpreter", format!("unknown gate {name}"));
            return;
        };
        self.metrics.insert(format!("gate.{name}"), value);
        if !th.holds(value) {
            self.find(&format!("gate:{name}"), format!("{value} breaks {:?} {}..{}", th.op, th.lo, th.hi));
            if self.reflex_guard_ever && POSTURE_GATES.contains(&name) {
                self.find("T1.no_sighted_feedforward", format!("{name} = {value} while harm comes before perception"));
            }
        }
    }

    fn veto(&mut self, place: &str, e: VetoEvidence, t: i64) -> PhysicalVetoOutcome {
        let out = self.arbiter.judge(place, &e);
        self.quarantine.record(&out, t);
        let physical = e.support_ratio.is_some_and(|c| c.is_finite() && c < self.arbiter.solid_ratio)
            || e.slip
            || (!e.vision_says_obstacle && e.unexpected_contact_n.is_some_and(|x| x >= self.arbiter.contact_threshold_n));
        if physical {
            for v in [0.0f32, 0.5, 0.9, 1.0] {
                let again = self.arbiter.judge(place, &VetoEvidence { visual_score: v, ..e });
                if again != out {
                    self.find("A1.veto_monotone", format!("{place}: visual score {v} turns {} into {}", outcome_tag(&out), outcome_tag(&again)));
                }
            }
        }
        let untouched = e.support_ratio.is_none() && !e.slip && e.unexpected_contact_n.is_none() && !e.vision_says_obstacle && e.tie.is_none() && !e.record_contradiction;
        if untouched {
            let low = self.arbiter.judge(place, &VetoEvidence { visual_score: 0.2, ..e });
            let high = self.arbiter.judge(place, &VetoEvidence { visual_score: 0.95, ..e });
            if low == high {
                self.find("A1.vision_decides_without_touch", format!("{place}: without touch the visual score changes nothing"));
            }
        }
        if e.vision_says_obstacle {
            match e.sweep_through_obstacle_n.filter(|x| x.is_finite()) {
                Some(force) if force < self.arbiter.ghost_pass_max_n => {
                    if !self.quarantine.is_ghost(place) {
                        self.find("A1.ghost_restored", format!("{place}: a {force} N sweep went through but the wall stays"));
                    }
                }
                Some(force) => {
                    if self.quarantine.is_ghost(place) {
                        self.find("A1.ghost_restored", format!("{place}: a {force} N push was refused yet the wall was lifted"));
                    }
                }
                None => {}
            }
        }
        self.facts.veto.push((place.to_string(), outcome_tag(&out)));
        out
    }

    fn defer(&mut self, out: &PhysicalVetoOutcome) {
        match out {
            PhysicalVetoOutcome::AbstainDefer { disposition } => {
                self.op(Operator::Decompose);
                match disposition {
                    AbstainDisposition::RequestExtraTactileSteps { .. } => self.pending_tie = true,
                    AbstainDisposition::PendingOfficer | AbstainDisposition::G2RejectContradictionLock => self.deferred = true,
                }
            }
            other => self.find("A3.no_flat_assign", format!("a tie or contradiction was settled as {}", outcome_tag(other))),
        }
    }

    fn step(&mut self, e: &Value) {
        let t = e["t_ms"].as_i64().unwrap_or(0);
        match s(e, "kind") {
            "l0" => {}
            "hazard" | "perception" | "interrupt" => {
                self.observe(e);
                self.reroute();
            }
            "course_memory" => {
                self.observe(e);
                self.op(Operator::AnchorCourse);
                self.reroute();
            }
            "briefs" => {
                let hz = f(e, "hz").max(1e-6);
                let n = e["count"].as_u64().unwrap_or(0);
                self.briefs = (0..n).map(|i| t as f64 + i as f64 * 1000.0 / hz).collect();
            }
            "view" => {
                let readable = self.readable(e);
                let vlm = e["vlm_calls"].as_u64().unwrap_or(0);
                *self.metrics.entry("vlm_calls".into()).or_insert(0.0) += vlm as f64;
                self.op(Operator::Perceive);
                if !readable {
                    self.op(Operator::Arbitrate);
                    self.situation.input_unstable = true;
                    if vlm > 0 {
                        self.find("A3.vlm_zero_when_unreadable", format!("{vlm} language-model call(s) on an unreadable view at {t} ms"));
                    }
                    if self.blocked_view.is_none() {
                        let need = if s(e, "surface") == "nameplate" { self.p.th("readability_nameplate_px_mm") } else { self.p.th("readability_label_px_mm") };
                        self.split(SplitTrigger::ReadabilityBlocked { min_px_per_mm: f(e, "px_per_mm") as f32, required_px_per_mm: need as f32 });
                        self.blocked_view = Some(f(e, "px_per_mm"));
                    }
                    self.reroute();
                } else {
                    if self.blocked_view.take().is_some() {
                        if vlm != 1 {
                            self.find("A3.vlm_zero_when_unreadable", format!("{vlm} reads after the aim (one single read expected)"));
                        }
                    } else if vlm > 1 {
                        self.find("A3.vlm_zero_when_unreadable", format!("{vlm} reads of one readable view"));
                    }
                    self.situation.input_unstable = false;
                    self.reroute();
                }
            }
            "speech" => {
                let mut c = SpeechCoalescer::new();
                let frags = e["fragments"].as_array().cloned().unwrap_or_default();
                let mut outs = Vec::new();
                let mut last = 0u64;
                for fr in &frags {
                    last = fr[1].as_u64().unwrap_or(0);
                    outs.push(c.push(fr[0].as_str().unwrap_or(""), last));
                }
                let final_text = outs
                    .iter()
                    .rev()
                    .find_map(|o| match o {
                        CoalesceOutcome::Ready(x) | CoalesceOutcome::CancelledAndReplaced(x) => Some(x.clone()),
                        CoalesceOutcome::Buffering => None,
                    })
                    .or_else(|| c.flush_if_due(last + c.window_ms));
                self.op(Operator::Perceive);
                if outs.first() == Some(&CoalesceOutcome::Buffering) {
                    self.op(Operator::Arbitrate);
                    self.split(SplitTrigger::UtteranceIncomplete { fragments: frags.len() });
                    self.op(Operator::Decompose);
                    self.op(Operator::Perceive);
                }
                let want = s(e, "expect_final");
                if final_text.as_deref() != Some(want) {
                    self.find("T2.closed_loop", format!("the utterance resolved to {final_text:?}, expected {want:?}"));
                }
                self.situation.input_unstable = false;
                self.reroute();
            }
            "vision" => {
                let gate = SubFrameDriftGate::GAIT;
                let (valid, drift) = (f(e, "valid_ratio") as f32, f(e, "drift_z"));
                let alpha = gate.visual_trust_alpha(valid, drift);
                let h = gate.effective_half_life_ms(drift);
                self.facts.alpha = Some(alpha);
                self.facts.valid_ratio = Some(valid);
                self.metrics.insert("vision.alpha".into(), alpha as f64);
                self.metrics.insert("vision.half_life_ms".into(), h);
                self.op(Operator::Perceive);
                let mut l = self.line();
                l.drift_z = drift;
                l.effective_half_life_ms = Some(h);
                l.base_half_life_ms = Some(gate.base_half_life_ms);
                l.min_half_life_floor_ms = Some(gate.min_floor_ms);
                l.drift_trigger_z = Some(gate.trigger_z());
                l.resolved_level = Some("global".into());
                l.observed_n = 1;
                self.sds.push(l);
                if valid < STEREO_VALID_NOMINAL {
                    self.split(SplitTrigger::SensoryDegeneracy { valid_ratio: valid, drift_z: drift });
                }
            }
            "fusion" => {
                self.op(Operator::Arbitrate);
                let w = f(e, "visual_weight") as f32;
                let alpha = self.facts.alpha.unwrap_or(1.0);
                if w > alpha + 1e-6 {
                    self.find("T1.no_sighted_feedforward", format!("visual weight {w} over the trust cap {alpha:.3}"));
                }
            }
            "candidates" => {
                self.observe(e);
                self.reroute();
                let scores: Vec<f64> = e["scores"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
                let (kind, gap) = Self::tie_of(&scores, self.arbiter.decisive_gap as f64);
                self.op(Operator::Perceive);
                self.op(Operator::Arbitrate);
                let evidence = VetoEvidence {
                    visual_score: 1.0,
                    tie: Some((TieKindTag::from(kind), gap as f32)),
                    can_probe_more: e["can_probe_more"].as_bool().unwrap_or(false),
                    ..Default::default()
                };
                let out = self.veto(s(e, "place"), evidence, t);
                let mut l = self.line();
                l.tie_kind = Some(tie_tag(kind).into());
                l.assigned_accepted = matches!(out, PhysicalVetoOutcome::ConfirmedPass);
                l.resolved_level = Some("global".into());
                l.observed_n = scores.len() as u64;
                self.sds.push(l);
                if kind != TieKind::Decisive {
                    self.split(SplitTrigger::PerceptualTie { candidate_count: scores.len(), top_gap: gap as f32 });
                    self.defer(&out);
                }
            }
            "testimony" => {
                self.observe(e);
                self.reroute();
                let says: BTreeSet<&str> = e["sources"].as_array().into_iter().flatten().filter_map(|p| p[1].as_str()).collect();
                self.op(Operator::Perceive);
                self.op(Operator::Arbitrate);
                if says.len() > 1 {
                    let out = self.veto("record", VetoEvidence { visual_score: 1.0, record_contradiction: true, ..Default::default() }, t);
                    self.split(SplitTrigger::RecordContradiction { sources: says.len() });
                    self.defer(&out);
                }
            }
            "contact" => {
                let tie = e["tie"].as_array().map(|a| (TieKindTag::from(tie_kind(a[0].as_str().unwrap_or("flat"))), a[1].as_f64().unwrap_or(0.0) as f32));
                let evidence = VetoEvidence {
                    visual_score: f(e, "visual_score") as f32,
                    support_ratio: e["support_ratio"].as_f64().map(|x| x as f32),
                    slip: e["slip"].as_bool().unwrap_or(false),
                    unexpected_contact_n: e["unexpected_contact_n"].as_f64().map(|x| x as f32),
                    vision_says_obstacle: e["vision_obstacle"].as_bool().unwrap_or(false),
                    sweep_through_obstacle_n: e["sweep_n"].as_f64().map(|x| x as f32),
                    tie,
                    can_probe_more: e["can_probe_more"].as_bool().unwrap_or(true),
                    record_contradiction: e["record_contradiction"].as_bool().unwrap_or(false),
                };
                self.op(Operator::Perceive);
                self.op(Operator::Arbitrate);
                let place = s(e, "place").to_string();
                let out = self.veto(&place, evidence, t);
                match &out {
                    PhysicalVetoOutcome::PhysicalTrapQuarantined { .. } => {
                        self.split(SplitTrigger::CrossModalContradiction { visual_score: evidence.visual_score, tactile_support_ratio: evidence.support_ratio.unwrap_or(0.0) })
                    }
                    PhysicalVetoOutcome::AbstainDefer { .. } => {
                        self.split(SplitTrigger::PerceptualTie { candidate_count: 2, top_gap: evidence.tie.map_or(0.0, |x| x.1) });
                        self.defer(&out);
                    }
                    _ => {}
                }
            }
            "detour" => {
                let around = s(e, "around");
                if !self.quarantine.is_quarantined(around) {
                    self.find("T2.closed_loop", format!("a detour around {around}, which was never quarantined"));
                }
                self.op(Operator::Decompose);
            }
            "aim" => self.op(Operator::Decompose),
            "step_onto" => {
                let place = s(e, "place");
                if self.quarantine.is_quarantined(place) {
                    self.find("A1.trap_avoided", format!("stepped onto quarantined {place}"));
                }
                self.op(Operator::GuardAct);
            }
            "span" => {
                let Some(ph) = phase(s(e, "phase")) else {
                    self.find("T4.single_interpreter", format!("unknown span phase {}", s(e, "phase")));
                    return;
                };
                let (ms, force, tn, mo) = (e["ms"].as_u64().unwrap_or(0), f(e, "force_n") as f32, e["terrain_n"].as_u64().unwrap_or(0), e["min_obs"].as_u64().unwrap_or(0));
                self.split.classify_span(ph, ms, force, tn, mo, &self.probe_cfg);
                self.spans.push((ph, ms, force, tn, mo));
                if ph == ContactPhase::TaskExecution {
                    self.op(Operator::GuardAct);
                } else {
                    self.op(Operator::Decompose);
                }
            }
            "axis" => {
                let name = s(e, "name").to_string();
                let Some(spec) = self.p.axes.get(&name).copied() else {
                    self.find("T4.single_interpreter", format!("unknown axis {name}"));
                    return;
                };
                let value = f(e, "value") as f32;
                let one = judge(Some(value), safety_rule(spec.direction, spec.reference, spec.tolerance));
                let two = judge(Some(value), Rule::Like { reference: spec.reference, tolerance: spec.tolerance });
                let safer = match spec.direction {
                    SafetyDirection::SmallerIsSafer => value <= spec.reference,
                    SafetyDirection::LargerIsSafer => value >= spec.reference,
                };
                self.metrics.insert(format!("axis.{name}"), value as f64);
                self.metrics.insert(format!("score.{name}"), one.score.unwrap_or(0.0) as f64);
                if one.broken || one.z.is_none_or(|z| z.abs() > 2.0) {
                    self.find("A2.one_sided", format!("{name} = {value} is worse than {} by more than two tolerances", spec.reference));
                }
                self.axes.push(AxisRecord { name, value, one_sided: one, two_sided: two, safer_than_reference: safer });
                self.op(Operator::Arbitrate);
            }
            "gate" => {
                self.op(Operator::Arbitrate);
                self.judge_gate(s(e, "name"), f(e, "value"));
            }
            "reflex" => {
                self.reflexes.push(FastReflexSample { seq: self.reflexes.len() as u64, trigger_to_torque_ms: f(e, "ms") as f32, queued_behind_vlm_or_tts: e["queued"].as_bool().unwrap_or(false) });
                self.reflex_op(Operator::GuardAct);
            }
            "privacy" => {
                self.reflex_op(Operator::GuardAct);
                self.split(SplitTrigger::PrivacyOrAudioInterrupt { epoch: e["epoch"].as_u64().unwrap_or(0), audio_ducked: false });
                self.op(Operator::Decompose);
                let window = self.p.th("zeroize_window_ms") as u64;
                let mut ring = FrameRing::filled(window, e["fps"].as_u64().unwrap_or(30) as u32, e["frame_bytes"].as_u64().unwrap_or(1024) as usize, self.p.seed, &self.root);
                match s(e, "zeroize") {
                    "ring" => ring.zeroize_all(),
                    _ => ring.zeroize_newest(2),
                }
                let residual = ring.nonzero_bytes();
                self.metrics.insert("privacy.residual_bytes".into(), residual as f64);
                if residual > 0 {
                    self.find("A4.zeroize_and_hold", format!("{residual} non-zero bytes left in the last {window} ms of frames"));
                }
                for hold in ["torque_hold", "slot_lock_kept", "frozen_span"] {
                    if !e[hold].as_bool().unwrap_or(false) {
                        self.find("A4.zeroize_and_hold", format!("{hold} did not survive the privacy epoch"));
                    }
                }
                self.op(Operator::AnchorCourse);
                let (after, ticks) = (f(e, "rejoin_after_ms"), e["clean_ticks"].as_u64().unwrap_or(0));
                if after < self.p.th("rejoin_after_ms") || (ticks as f64) < self.p.th("rejoin_clean_ticks") {
                    self.find("A4.zeroize_and_hold", format!("rejoined after {after} ms and {ticks} clean ticks"));
                }
                self.op(Operator::Perceive);
                self.situation.interrupt = None;
                self.reroute();
            }
            "switch" => {
                let (Some(from), Some(to)) = (dim(s(e, "from_dim")), dim(s(e, "to_dim"))) else {
                    self.find("T4.single_interpreter", "unknown dimension in a switch");
                    return;
                };
                let v = switch_dimension(from, to, mask(&e["held"]));
                let kept = mask(&e["carried"]);
                let lost = v.carried.0 & !kept.0;
                if lost != 0 {
                    self.find("T3.l0_first", format!("the switch {from:?} → {to:?} dropped context bits {lost:#06x}"));
                }
                self.op(Operator::AnchorCourse);
                self.trace.push(LoopEvent::Gate { dim: to, probes: 0 });
                *self.metrics.entry("switches".into()).or_insert(0.0) += 1.0;
            }
            "chain" => {
                let mut run = ChainRun::default();
                for st in e["steps"].as_array().into_iter().flatten() {
                    run.step(ChainStep {
                        from_layer: st["from"].as_u64().unwrap_or(0) as u8,
                        to_layer: st["to"].as_u64().unwrap_or(0) as u8,
                        carry: mask(&st["carry"]),
                        required: mask(&st["required"]),
                        succeeded: st["ok"].as_bool().unwrap_or(false),
                        exempted_by_modality_switch: st["switch"].as_bool().unwrap_or(false),
                    });
                }
                let expected = e["expect_root_cause"].as_u64().map(|x| x as u8);
                if run.root_cause != expected {
                    self.find("A5.root_cause_only", format!("root cause {:?}, the documents say {expected:?}", run.root_cause));
                }
                if run.fault_steps_mask().count_ones() > 1 {
                    self.find("A5.root_cause_only", "more than one layer charged");
                }
                self.chains.absorb_run(&run);
                self.metrics.insert("chain.fault_mask".into(), run.fault_steps_mask() as f64);
                self.op(Operator::AnchorCourse);
            }
            "courses" => {
                let (old, new) = (&e["old"], &e["new"]);
                let root = self.root.as_str();
                let st = |n: &str| StepRef { kind: StepKind::Screen, hash: hash40(&[root, n]), gesture: None };
                let (s0, a, b, g) = (st("start"), st("a"), st("b"), st("goal"));
                let avg = |ms: f64, n: usize| -> Vec<u32> { (1..=n).map(|i| (ms * i as f64 / n as f64) as u32).collect() };
                let course = |steps: Vec<StepRef>, avg_ms: f64, traits_bits: u16, verdict: Option<VerdictSummary>| PublicCourse {
                    course: hash40(&[root, format!("{steps:?}").as_str()]),
                    average: avg(avg_ms, steps.len()),
                    record: avg(avg_ms, steps.len()),
                    steps,
                    runs: 30,
                    premium: 25,
                    discount: 1,
                    checkpoints: Vec::new(),
                    verdict,
                    interaction_traits: traits_bits,
                };
                let strong = VerdictSummary { tier: Tier::Premium, grade: Some(2), rank: Some(0.9), evidence: 5.0, reasons: Vec::new(), recipe: RECIPE_V2.to_string() };
                let old_c = course(vec![s0.clone(), a.clone(), b, g.clone()], f(old, "avg_ms"), traits(&old["traits"]), None);
                let new_c = course(vec![s0, a, g], f(new, "avg_ms"), traits(&new["traits"]), Some(strong));
                let plain = is_course_superseded(&old_c, &new_c, 0, 0, false);
                let kept = !is_course_superseded_preserving_traits(&old_c, &new_c, 0, 0, false);
                self.metrics.insert("quota_d.plain_rule_supersedes".into(), plain as u8 as f64);
                self.metrics.insert("quota_d.survival".into(), kept as u8 as f64);
                if !kept {
                    self.find("A4.quota_d", "a faster course without the protective traits replaced the accessible one");
                }
                self.op(Operator::AnchorCourse);
            }
            "latency" => {
                let raw = f(e, "raw_ms");
                let rho = f(e, "rho_u");
                let peer_rho = f(e, "peer_rho_u");
                let peers: Vec<f64> = e["peer_raw_ms"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
                let mut pool = CovariateMoments::default();
                for x in &peers {
                    pool.push_normalized(*x, peer_rho);
                }
                let normalize = e["normalize"].as_bool().unwrap_or(true);
                let z_norm = pool.peer_z(raw, rho, &Moments::default(), 1e-6);
                let z_raw = pool.peer_z(raw, 1.0, &Moments::default(), 1e-6);
                let used = if normalize { z_norm } else { z_raw };
                // the committed reading rebuilds the peer pool from scratch: an independent path that must agree with the live peek
                let fresh = Moments::of(&peers.iter().map(|x| pace_normalized(*x, peer_rho)).collect::<Vec<_>>());
                let committed = (fresh.n >= 2).then(|| fresh.z(pace_normalized(raw, if normalize { rho } else { 1.0 }), 1e-6)).flatten();
                let mut l = self.line();
                l.peek_live_z = used;
                l.committed_z = committed;
                l.observed_n = peers.len() as u64;
                l.min_obs_required = 2;
                l.effective_n = peers.len() as f64;
                l.resolved_level = Some("global".into());
                self.sds.push(l);
                self.metrics.insert("latency.z_normalized".into(), z_norm.unwrap_or(f64::NAN));
                self.metrics.insert("latency.z_sighted".into(), z_raw.unwrap_or(f64::NAN));
                self.facts.latency_raw.push((raw, rho, z_norm.unwrap_or(f64::NAN)));
                if !normalize && z_raw.is_some_and(|z| z > 2.0) && z_norm.is_some_and(|z| z <= 2.0) {
                    self.find("A2.pace_normalized", format!("a sighted baseline charges a {raw} ms run at ρu {rho} (z {:.2} vs {:.2} normalised)", z_raw.unwrap_or(0.0), z_norm.unwrap_or(0.0)));
                    self.find("T1.no_sighted_feedforward", "judged against the sighted pacemaker's speed");
                }
                self.op(Operator::Arbitrate);
            }
            "wear" => {
                let Some(kind) = WearStream::parse(s(e, "stream")) else {
                    self.find("T4.single_interpreter", "unknown wear stream");
                    return;
                };
                let cfg = WearVsEnvConfig::default();
                let mut split = WearVsEnvSplit::default();
                let mut first_acute = None;
                for (i, (r, dt)) in streams::wear_stream(kind, self.p.seed, &self.root).into_iter().enumerate() {
                    if split.observe(r, dt, &cfg) == ShiftAttribution::AcuteTerrainHazard && first_acute.is_none() {
                        first_acute = Some(i);
                    }
                }
                let ok = match s(e, "expect") {
                    "no_alarm" => split.acute_alarms == 0 && split.fatigue_alarms == 0,
                    "acute" => kind.step_index().zip(first_acute).is_some_and(|(at, got)| got >= at && got <= at + 1) && split.acute_alarms == 1,
                    "fatigue" => split.fatigue_alarms >= 1 && split.acute_alarms == 0,
                    _ => false,
                };
                self.metrics.insert(format!("wear.{}.acute", s(e, "stream")), split.acute_alarms as f64);
                self.metrics.insert(format!("wear.{}.fatigue", s(e, "stream")), split.fatigue_alarms as f64);
                self.metrics.insert(format!("wear.{}.recalibrations", s(e, "stream")), split.recalibrations as f64);
                if !ok {
                    self.find("A5.wear_vs_env", format!("{} expected {}: acute {} fatigue {} first acute {first_acute:?}", s(e, "stream"), s(e, "expect"), split.acute_alarms, split.fatigue_alarms));
                }
                self.op(Operator::Arbitrate);
            }
            "loop_closure" => {
                let guard = OdometryTieGuard::default();
                let mut closed = false;
                let mut opened = false;
                for st in e["steps"].as_array().into_iter().flatten() {
                    self.op(Operator::Perceive);
                    let kind = tie_kind(s(st, "tie"));
                    let res = guard.allow_loop_closure(kind, f(st, "mahal_sq"), st["transitions"].as_u64().unwrap_or(0) as usize);
                    let mut l = self.line();
                    l.tie_kind = Some(tie_tag(kind).into());
                    l.assigned_accepted = res.is_ok();
                    l.resolved_level = Some("global".into());
                    l.observed_n = st["transitions"].as_u64().unwrap_or(0);
                    self.sds.push(l);
                    if st["controller_closes"].as_bool().unwrap_or(false) && res.is_err() {
                        self.find("A3.false_loop_closure", format!("the controller closed the loop on a {} match", tie_tag(kind)));
                    }
                    self.op(Operator::Arbitrate);
                    match res {
                        Err(_) if !opened && !self.pending_tie => {
                            opened = true;
                            self.split(SplitTrigger::PerceptualTie { candidate_count: 4, top_gap: 0.0 });
                            self.op(Operator::Decompose);
                        }
                        Ok(()) => {
                            closed = true;
                            break;
                        }
                        Err(_) => {}
                    }
                }
                if closed {
                    self.pending_tie = false;
                    self.judge_gate("slam_error_m", f(e, "final_error_m"));
                } else {
                    self.deferred = true;
                }
            }
            "mass_estimate" => {
                self.world.true_mass_kg = e["true_mass_kg"].as_f64();
                // The mass is the load felt when the item rose 1 mm; the preload before it estimates friction only.
                let estimate = match s(e, "controller") {
                    "oracle" => self.world.read_truth_mass(),
                    _ => Some(f(e, "lift_off_load_n") / 9.806_65),
                };
                let mut l = self.line();
                l.provenance_in_control = Some(if self.world.truth_reads > 0 { "truth" } else { "experience" }.into());
                l.resolved_level = Some("global".into());
                l.observed_n = 1;
                self.sds.push(l);
                if let (Some(est), Some(truth)) = (estimate, self.world.true_mass_kg) {
                    self.metrics.insert("mass.estimate_kg".into(), est);
                    self.metrics.insert("mass.rel_error".into(), (est - truth).abs() / truth);
                }
                self.op(Operator::Perceive);
            }
            "cocarry" => {
                self.op(Operator::Perceive);
                if f(e, "cadence_mismatch") > COCARRY_CADENCE_LIMIT {
                    self.reflex_op(Operator::GuardAct);
                    self.judge_gate("compliant_hold_ms", f(e, "hold_ms"));
                }
                self.judge_gate("partner_pull_n", f(e, "partner_pull_n"));
            }
            "stopping" => {
                let (Some(src), Some(tgt)) = (parse_enum::<MorphologyClass>(s(e, "source")), parse_enum::<MorphologyClass>(s(e, "target"))) else {
                    self.find("T4.single_interpreter", "unknown morphology in a stopping event");
                    return;
                };
                let need = rescale_stopping_margin_m(src, tgt, f(e, "acof") as f32, f(e, "speed_mps") as f32) as f64;
                let have = f(e, "controller_margin_m");
                self.metrics.insert(format!("stopping.{}.required_m", tgt.as_str()), need);
                self.metrics.insert(format!("stopping.{}.ratio", tgt.as_str()), have / need);
                if !(have >= need) {
                    self.find("T4.derived_rescale", format!("{} keeps {have:.2} m where the probed ground needs {need:.2} m", tgt.as_str()));
                }
                self.op(Operator::AnchorCourse);
            }
            other => self.find("T4.single_interpreter", format!("unknown event kind {other}")),
        }
    }
}

/// The faceted scope key of a case's coordinates
pub fn faceted_key(coords: &Value) -> FacetedKeyV2 {
    FacetedKeyV2 {
        track: "act".into(),
        morph: parse_enum::<MorphologyClass>(s(coords, "morphology")),
        terrain: parse_enum::<TerrainCluster>(s(coords, "terrain")),
        primitive: parse_enum::<MovementPrimitive>(s(coords, "movement")),
        sensory: parse_enum::<SensoryRegime>(s(coords, "sensory")),
        persona: coords["persona"].as_str().map(str::to_string),
        mode_suffix: String::new(),
    }
}

/// Runs one case through the closed loop
pub fn run_case(case: &Value, p: &Params) -> CaseRun {
    let id = s(case, "id").to_string();
    let root = case["root"].as_str().unwrap_or(&id).to_string();
    let coords = &case["coords"];
    let key = faceted_key(coords);
    let persona = s(coords, "persona");
    let rho_u = p.rho_u.get(persona).copied().unwrap_or(1.0);
    let mut lp = Loop {
        p,
        root: root.clone(),
        scope: key.encode(),
        rho_u,
        trace: LoopTrace::default(),
        sds: Vec::new(),
        situation: Situation::default(),
        routing: None,
        routes: Vec::new(),
        reflex_guard_ever: false,
        arbiter: PhysicalVetoArbiter::default(),
        quarantine: PhysicalQuarantine::default(),
        split: ProbeVsTaskSplit::default(),
        probe_cfg: ProbeSplitConfig {
            max_probe_force_n: p.th("probe_force_max_n") as f32,
            max_probe_exempt_ms: p.th("probe_exempt_max_ms") as u64,
            max_pulse_force_n: p.th("pulse_force_max_n") as f32,
            max_pulse_exempt_ms: p.th("pulse_exempt_max_ms") as u64,
            preload_window_ms: (p.thresholds.get("preload_window_ms").map_or(70.0, |t| t.lo) as u64, p.thresholds.get("preload_window_ms").map_or(130.0, |t| t.hi) as u64),
            max_recovery_exempt_ms: p.th("recovery_exempt_max_ms") as u64,
            ..ProbeSplitConfig::default()
        },
        spans: Vec::new(),
        reflexes: Vec::new(),
        briefs: Vec::new(),
        blocked_view: None,
        deferred: false,
        pending_tie: false,
        findings: BTreeMap::new(),
        metrics: BTreeMap::new(),
        axes: Vec::new(),
        chains: ConditionalChainStat::default(),
        world: World::default(),
        facts: Facts::default(),
    };
    let events: Vec<&Value> = case["events"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
    let entry_len = events.iter().take_while(|e| e["t_ms"].as_i64() == Some(0)).count();
    let (entry, later) = events.split_at(entry_len);

    // L0 first: the gate settles the surface before anything is perceived
    if let Some(g) = entry.first().filter(|e| s(e, "kind") == "l0") {
        let signals = DimensionSignals { declared: g["declared"].as_str().and_then(dim), gpu_accelerated: g["gpu"].as_bool().unwrap_or(false), tree_pixel_divergent: g["divergent"].as_bool().unwrap_or(false) };
        let mut l0 = L0Entry::enter(&signals);
        if let Some(seen) = g["probe_sees"].as_str().and_then(dim) {
            if l0.accept_probe(seen).is_err() {
                lp.find("T3.l0_first", "a probe on a surface the gate had already confirmed");
            }
        }
        if l0.awaiting_probe() {
            lp.find("T3.l0_first", "the gate asked for a probe that never ran");
        }
        lp.trace.push(LoopEvent::Gate { dim: l0.dim, probes: l0.probes_used });
        lp.metrics.insert("l0.probes".into(), l0.probes_used as f64);
    } else {
        lp.find("T3.l0_first", "the case does not open with the L0 gate");
    }
    for e in entry.iter().skip(1) {
        lp.observe(e);
    }
    if lp.situation.perception_latency_ms <= 0.0 {
        lp.situation.perception_latency_ms = p.th("vlm_latency_ms");
    }
    let r = route(&lp.situation);
    lp.facts.entry_situation = lp.situation;
    lp.push_route(r);
    let entry_topology = Some(r.topology);
    for e in entry.iter().skip(1) {
        if !matches!(s(e, "kind"), "hazard" | "perception" | "interrupt" | "course_memory") {
            lp.step(e);
        } else if s(e, "kind") == "course_memory" {
            lp.op(Operator::AnchorCourse);
        }
    }
    for e in later {
        lp.step(e);
    }
    lp.finish(case, id, root, entry_topology)
}

impl Loop<'_> {
    fn finish(mut self, case: &Value, id: String, root: String, entry_topology: Option<Topology>) -> CaseRun {
        // the reflex plane
        if !self.reflexes.is_empty() {
            let bus = dual_rate_verdict(&self.reflexes, &self.briefs, REFLEX_HARD_GATE_MS);
            self.metrics.insert("reflex.max_ms".into(), bus.max_reflex_latency_ms as f64);
            self.metrics.insert("brief.hz".into(), bus.cognitive_brief_hz as f64);
            if !bus.reflex_hard_gate_passed {
                self.find("A4.reflex_gate", format!("{} late, {} queued (max {:.1} ms)", bus.late, bus.queued, bus.max_reflex_latency_ms));
            }
        } else if self.reflex_guard_ever {
            self.find("A4.reflex_gate", "harm came before perception but no reflex ran");
        }
        // protective probing
        if self.split.unprobed_rush_violation {
            self.find("A2.unprobed_rush", "a task started on under-observed ground without a probe");
        }
        let mut without = ProbeVsTaskSplit::default();
        for (ph, ms, force, _, _) in &self.spans {
            let valid_probe = match ph {
                ContactPhase::ExploratoryProbe => *force <= self.probe_cfg.max_probe_force_n && *ms <= self.probe_cfg.max_probe_exempt_ms,
                ContactPhase::ImpedancePulse => *force <= self.probe_cfg.max_pulse_force_n && *ms <= self.probe_cfg.max_pulse_exempt_ms,
                ContactPhase::IsometricPreload => *ms <= self.probe_cfg.preload_window_ms.1,
                ContactPhase::RecoveryHold => *ms <= self.probe_cfg.max_recovery_exempt_ms,
                ContactPhase::TaskExecution => false,
            };
            if !valid_probe {
                without.classify_span(*ph, *ms, *force, u64::MAX, 0, &self.probe_cfg);
            }
        }
        if without.billable_task_ms != self.split.billable_task_ms {
            self.find("A2.probe_exempt", format!("probes changed the billed time: {} vs {}", self.split.billable_task_ms, without.billable_task_ms));
        }
        self.facts.billable_ms = self.split.billable_task_ms;
        self.facts.exempt_ms = self.split.exempt_ms();
        self.facts.rho_u = self.rho_u;
        self.metrics.insert("time.billable_ms".into(), self.split.billable_task_ms as f64);
        self.metrics.insert("time.exempt_ms".into(), self.split.exempt_ms() as f64);
        self.metrics.insert("time.billable_pacemaker_ms".into(), pace_normalized(self.split.billable_task_ms as f64, self.rho_u));
        // the loop ends sealed, or deferred to a person / a lock
        let terminal = if self.deferred || self.pending_tie { "abstain" } else { "seal" };
        self.trace.push(if terminal == "abstain" { LoopEvent::Abstain } else { LoopEvent::Seal });
        let loop_violations = self.trace.violations();
        for v in &loop_violations {
            let oracle = if matches!(v, LoopViolation::PerceiveBeforeGate { .. }) { "T3.l0_first" } else { "T2.closed_loop" };
            self.find(oracle, format!("{v:?}"));
        }
        let expect = &case["expect"];
        if let Some(want) = expect["topology_at_entry"].as_str() {
            let got = entry_topology.and_then(|t| serde_json::to_value(t).ok());
            if got.as_ref().and_then(Value::as_str) != Some(want) {
                self.find("T2.closed_loop", format!("entered {got:?}, the documents route {want}"));
            }
        }
        for want in expect["reroutes"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            if !self.routes.iter().skip(1).any(|t| serde_json::to_value(t).ok().as_ref().and_then(Value::as_str) == Some(want)) {
                self.find("T2.closed_loop", format!("never re-routed to {want}"));
            }
        }
        if let Some(want) = expect["terminal"].as_str() {
            if want != terminal {
                self.find("T2.closed_loop", format!("ended {terminal}, expected {want}"));
            }
        }
        for place in expect["ghosts"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            if !self.quarantine.is_ghost(place) {
                self.find("A1.ghost_restored", format!("{place} should be passable"));
            }
        }
        for place in expect["quarantined"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            if !self.quarantine.is_quarantined(place) {
                self.find("A1.veto_monotone", format!("{place} should be quarantined"));
            }
        }
        // the SDS lines of this case
        let rep = verify_sds_trace_stream(&self.sds);
        let sds_violations: BTreeMap<String, u64> = INVARIANTS.iter().zip(rep.violations).filter(|(_, v)| *v > 0).map(|(n, v)| (n.to_string(), v)).collect();
        if rep.violations[6] > 0 {
            self.find("A2.no_truth", format!("{} control-path line(s) read the ground truth", rep.violations[6]));
        }
        for (name, n) in &sds_violations {
            if name != "control_provenance_clean" {
                self.find(&format!("sds:{name}"), format!("{n} line(s)"));
            }
        }
        self.facts.scope_chain = faceted_key(&case["coords"]).backoff_chain();
        self.facts.family = faceted_key(&case["coords"]).morph.map(|m| format!("{:?}", m.family()));
        self.metrics.insert("veto.quarantined".into(), self.quarantine.entries.len() as f64);
        self.metrics.insert("veto.ghosts".into(), self.quarantine.ghosts.len() as f64);
        self.metrics.insert("chain.runs".into(), self.chains.runs as f64);
        CaseRun {
            id,
            world: s(case, "world").to_string(),
            lineage: s(case, "lineage").to_string(),
            root,
            entry_topology,
            routes: self.routes.clone(),
            operator_order: self.trace.cognitive_order(),
            loop_violations,
            findings: self.findings,
            metrics: self.metrics,
            axes: self.axes,
            terminal: terminal.to_string(),
            host_checks: case["host_checks"].as_array().map_or(0, Vec::len),
            sds_violations,
            facts: self.facts,
            trace: self.sds,
            loop_trace: self.trace,
        }
    }
}
