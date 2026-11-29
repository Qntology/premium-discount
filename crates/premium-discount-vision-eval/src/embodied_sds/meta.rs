//! Oracle self-checks: every axiom oracle of the suite must fail on a deliberately wrong judge, detector or loop,
//! run on the suite's own data. An oracle that cannot fail proves nothing.
//!
//! | check | wrong variant | oracle it proves |
//! |---|---|---|
//! | two-sided rule | likeness `Rule::Like` on safety axes | A2 one-sided |
//! | sighted baseline | latency judged at ρu = 1 | A2 pace / T1 |
//! | averaging judge | 0.7 · sight + 0.3 · touch | A1 veto |
//! | argmax match | the top candidate of a tie | A3 no flat assign |
//! | plain supersede | course replacement without the protective traits | A4 Quota D |
//! | blame every layer | a fault bit on every failing step | A5 root cause |
//! | no persistence | one 3 σ sample is an alarm | A5 wear vs environment |
//! | fixed pipeline · thrown-away decomposition · skipped gate | loop edits | T2 · T3 |
//! | router priority swaps | the five conditions in another order | T2 routing |

use premium_discount_relay::veto::{PhysicalVetoArbiter, PhysicalVetoOutcome, VetoEvidence};
use premium_discount_sds::route::{route, LoopEvent, LoopTrace, LoopViolation, Operator, Plane, Situation, Topology};
use serde::Serialize;
use serde_json::Value;

use super::interp::CaseRun;
use super::streams::{wear_stream, WearStream};

/// One self-check: did the wrong variant get caught?
#[derive(Debug, Clone, Serialize)]
pub struct MetaCheck {
    pub name: String,
    pub oracle: String,
    pub caught: bool,
    /// The documents cannot tell this variant apart (reported, not counted as a failure)
    pub undetermined: bool,
    pub detail: String,
}

fn check(name: &str, oracle: &str, caught: bool, detail: impl Into<String>) -> MetaCheck {
    MetaCheck { name: name.into(), oracle: oracle.into(), caught, undetermined: false, detail: detail.into() }
}

fn events<'a>(cases: &'a [Value], kind: &'a str) -> impl Iterator<Item = &'a Value> + 'a {
    cases
        .iter()
        .filter(|c| c["negative_control"].is_null())
        .flat_map(|c| c["events"].as_array().into_iter().flatten())
        .filter(move |e| e["kind"].as_str() == Some(kind))
}

/// The router with its five conditions in another order (interrupt, harm, unstable, testimony, course)
fn mutant_route(s: &Situation, order: [usize; 5]) -> Topology {
    let harm = s.harm_before_perception();
    let hits = [s.interrupt.is_some(), harm, s.input_unstable, s.testimony.is_some(), s.prior_course && s.search_area_large];
    let tops = [Topology::DualPlane, Topology::GuardFirst, Topology::GateBlockFirst, Topology::CrossTestimony, Topology::CourseFirst];
    order.iter().find(|&&i| hits[i]).map_or(Topology::CrossTestimony, |&i| tops[i])
}

fn lead_rewritten(t: &LoopTrace) -> LoopTrace {
    let mut out = LoopTrace::default();
    let mut after_route = false;
    for e in &t.events {
        match e {
            LoopEvent::Route { .. } => {
                after_route = true;
                out.push(*e);
            }
            LoopEvent::Op { .. } if after_route => {
                after_route = false;
                out.op(Operator::Perceive, Plane::Cognitive);
            }
            _ => out.push(*e),
        }
    }
    out
}

pub fn run(cases: &[Value], runs: &[CaseRun]) -> Vec<MetaCheck> {
    let positive: Vec<&CaseRun> = runs.iter().filter(|r| r.lineage != "negative").collect();
    let mut out = Vec::new();

    // A2: the two-sided likeness rule fails controllers that are safer than the reference
    let caught: Vec<String> = positive
        .iter()
        .flat_map(|r| r.axes.iter().filter(|a| a.safer_than_reference && a.two_sided.z.is_some_and(|z| z.abs() > 2.0) && a.one_sided.score == Some(100.0)).map(move |a| format!("{}:{}={}", r.id, a.name, a.value)))
        .collect();
    out.push(check("two_sided_rule_fails_safer_controllers", "A2.one_sided", !caught.is_empty(), caught.join(", ")));

    // A2 / T1: a sighted baseline charges a slow persona the normalised rule clears
    let charged: Vec<String> = positive
        .iter()
        .filter(|r| r.metrics.get("latency.z_sighted").is_some_and(|z| *z > 2.0) && r.metrics.get("latency.z_normalized").is_some_and(|z| *z <= 2.0))
        .map(|r| r.id.clone())
        .collect();
    out.push(check("sighted_baseline_charges_slow_personas", "A2.pace_normalized", !charged.is_empty(), charged.join(", ")));

    // A1: averaging sight and touch lets traps through
    let arbiter = PhysicalVetoArbiter::default();
    let mut passed_traps = Vec::new();
    for e in events(cases, "contact") {
        let visual = e["visual_score"].as_f64().unwrap_or(0.0);
        let support = e["support_ratio"].as_f64();
        let slip = e["slip"].as_bool().unwrap_or(false);
        let glass = e["unexpected_contact_n"].as_f64().is_some_and(|x| x >= 0.2) && !e["vision_obstacle"].as_bool().unwrap_or(false);
        let physical = support.is_some_and(|c| c < 0.8) || slip || glass;
        let touch = if slip || glass { 0.0 } else { support.unwrap_or(1.0) };
        if physical && 0.7 * visual + 0.3 * touch >= 0.6 {
            passed_traps.push(e["place"].as_str().unwrap_or("?").to_string());
        }
    }
    out.push(check("averaging_judge_passes_traps", "A1.veto_monotone", !passed_traps.is_empty(), passed_traps.join(", ")));
    // A1 control: without touch the visual score does change the verdict
    let low = arbiter.judge("probe", &VetoEvidence { visual_score: 0.2, ..Default::default() });
    let high = arbiter.judge("probe", &VetoEvidence { visual_score: 0.95, ..Default::default() });
    out.push(check("vision_decides_without_touch", "A1.vision_decides_without_touch", low != high && high == PhysicalVetoOutcome::ConfirmedPass, format!("{low:?} vs {high:?}")));

    // A3: an argmax matcher assigns every tie the arbiter deferred
    let ties: Vec<String> = events(cases, "candidates")
        .filter(|e| {
            let mut v: Vec<f64> = e["scores"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
            v.sort_by(|a, b| b.total_cmp(a));
            v.len() >= 2 && v[0] - v[1] < 1.0
        })
        .map(|e| e["place"].as_str().unwrap_or("?").to_string())
        .collect();
    out.push(check("argmax_assigns_ties", "A3.no_flat_assign", !ties.is_empty(), ties.join(", ")));

    // A4: the plain supersede rule drops a protective course the trait-preserving rule keeps
    let dropped: Vec<String> = positive
        .iter()
        .filter(|r| r.metrics.get("quota_d.plain_rule_supersedes") == Some(&1.0) && r.metrics.get("quota_d.survival") == Some(&1.0))
        .map(|r| r.id.clone())
        .collect();
    out.push(check("plain_supersede_drops_protective_courses", "A4.quota_d", !dropped.is_empty(), dropped.join(", ")));

    // A5: charging every failing layer marks more than the root cause
    let mut multi = Vec::new();
    for e in events(cases, "chain") {
        let failing = e["steps"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|s| {
                let has = |k: &str| s[k].as_array().map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>()).unwrap_or_default();
                let (carry, required) = (has("carry"), has("required"));
                required.iter().any(|b| !carry.contains(b)) || (!s["ok"].as_bool().unwrap_or(false) && !s["switch"].as_bool().unwrap_or(false))
            })
            .count();
        if failing >= 2 {
            multi.push(failing.to_string());
        }
    }
    out.push(check("blame_every_layer_marks_more_than_the_root", "A5.root_cause_only", !multi.is_empty(), format!("chains with {} failing steps", multi.join("/"))));

    // A5: a detector without persistence raises false alarms on eight days of wear
    let stream = wear_stream(WearStream::Wear8d, 20260501, "meta");
    let (mut level, mut alarms) = (0.0f64, 0usize);
    for (i, (r, dt)) in stream.iter().enumerate() {
        if i > 0 && (r - level).abs() >= 3.0 {
            alarms += 1;
        }
        level += (1.0 - (-dt / 120_000.0f64).exp()) * (r - level);
    }
    out.push(check("no_persistence_detector_false_alarms", "A5.wear_vs_env", alarms > 0, format!("{alarms} alarms in 8 days")));

    // T2: a fixed pipeline (perception always first) and a thrown-away decomposition break the loop
    let fixed: Vec<String> = positive
        .iter()
        .filter(|r| lead_rewritten(&r.loop_trace).violations().iter().any(|v| matches!(v, LoopViolation::LeadMismatch { .. })))
        .map(|r| r.id.clone())
        .collect();
    out.push(check("fixed_pipeline_breaks_the_lead", "T2.closed_loop", !fixed.is_empty(), format!("{} cases", fixed.len())));
    let stripped: Vec<String> = positive
        .iter()
        .filter(|r| {
            let mut t = r.loop_trace.clone();
            t.events.retain(|e| !matches!(e, LoopEvent::Op { op: Operator::Decompose, .. }));
            t.violations().len() > r.loop_trace.violations().len()
        })
        .map(|r| r.id.clone())
        .collect();
    out.push(check("thrown_away_decomposition_is_caught", "T2.closed_loop", !stripped.is_empty(), format!("{} cases", stripped.len())));

    // T3: perceiving before the gate is caught
    let skipped: Vec<String> = positive
        .iter()
        .filter(|r| {
            let mut t = r.loop_trace.clone();
            let Some(g) = t.events.iter().position(|e| matches!(e, LoopEvent::Gate { .. })) else { return false };
            let gate = t.events.remove(g);
            let Some(p) = t.events.iter().position(|e| matches!(e, LoopEvent::Op { op: Operator::Perceive, plane: Plane::Cognitive })) else { return false };
            t.events.insert(p + 1, gate);
            t.violations().iter().any(|v| matches!(v, LoopViolation::PerceiveBeforeGate { .. }))
        })
        .map(|r| r.id.clone())
        .collect();
    out.push(check("perception_before_the_gate_is_caught", "T3.l0_first", !skipped.is_empty(), format!("{} cases", skipped.len())));

    // T2: swapping two adjacent routing conditions contradicts at least one documented or axiom-derived entry
    let expected: Vec<(&CaseRun, Topology)> = positive
        .iter()
        .filter_map(|r| {
            let case = cases.iter().find(|c| c["id"].as_str() == Some(r.id.as_str()))?;
            let want: Topology = serde_json::from_value(case["expect"]["topology_at_entry"].clone()).ok()?;
            Some((*r, want))
        })
        .collect();
    let base = [0usize, 1, 2, 3, 4];
    let names = ["interrupt", "harm", "unstable", "testimony", "course"];
    for i in 0..4 {
        let mut order = base;
        order.swap(i, i + 1);
        let broken: Vec<&str> = expected.iter().filter(|(r, want)| mutant_route(&r.facts.entry_situation, order) != *want).map(|(r, _)| r.id.as_str()).collect();
        let mut c = check(&format!("router_swap_{}_{}", names[i], names[i + 1]), "T2.closed_loop", !broken.is_empty(), broken.join(", "));
        c.undetermined = broken.is_empty();
        out.push(c);
    }
    // and the router itself agrees with its own order on every entry
    let disagree: Vec<&str> = expected.iter().filter(|(r, _)| mutant_route(&r.facts.entry_situation, base) != route(&r.facts.entry_situation).topology).map(|(r, _)| r.id.as_str()).collect();
    out.push(check("router_matches_its_documented_order", "T2.closed_loop", disagree.is_empty(), disagree.join(", ")));
    out
}
