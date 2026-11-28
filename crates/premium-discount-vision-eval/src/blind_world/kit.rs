//! Wave 공용 도우미: 영역 · 화면 만들기, 고스트 판정, 포트폴리오, nav 의 실제 마찰 경로 원장, 축약, 콜드스타트 기권, 마무리.

use std::collections::HashMap;

use premium_discount_nav::{
    evaluate_privacy, is_course_superseded_preserving_traits, route_marks_v2, select_stratified_portfolio, step_fault_mask, MarkOutcome, PortfolioCourse,
    PrivacyProbeInput, PublicCourse, Rect, ReduceOptions, Region, Role, RouteEvalContext, Run, Source, StepOutcome, StepRef, MAX_DETOUR_LOOP_MS,
    TRAIT_NO_FINE_GESTURE, TRAIT_TREE_ACCESSIBLE,
};
use premium_discount_nav::{BehaviorParams, Episode, Event, FrictionBaselines, Signal};
use premium_discount_verdict::Tier;

use super::course::{app_hash, checkpoints, step_ref, Waypoint};
use super::observe::{EngineScreen, Observer};
use super::suite::CaseOutcome;
use super::trace::TraceSink;

pub const ACCESSIBLE: u16 = TRAIT_NO_FINE_GESTURE | TRAIT_TREE_ACCESSIBLE;

// ---------------------------------------------------------------------------------------------------------------- helpers

pub fn region(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region {
        anchor: anchor.into(),
        role,
        name: name.into(),
        rect: Rect::new(rect.0, rect.1, rect.2, rect.3).expect("rect in 0..1"),
        source: Source::Tree,
        score: 1.0,
        changed: false,
        sensitive: false,
    }
}

pub fn engine_screen(key: &str, regions: Vec<Region>) -> EngineScreen {
    EngineScreen { key: key.into(), regions, pixel_seed: 7, raw_hash: format!("raw:{key}") }
}

/// 시각장애인 페르소나의 정책: 목표 낭독이 들린 배지를 고르고, 없으면 다음 뱅크
pub fn pick_by_label(goal: &'static str) -> impl FnMut(&super::observe::BlindObservation) -> String {
    move |o| o.badges.iter().find(|(_, s)| s.contains(goal)).map_or_else(|| "#0".to_string(), |(n, _)| n.to_string())
}

/// 런의 스텝 → 고스트 판정에 쓰는 StepRef
pub fn run_refs(run: &Run) -> Vec<StepRef> {
    run.steps.iter().map(|s| StepRef { kind: s.kind, hash: s.hash.clone(), gesture: s.gesture }).collect()
}

/// 런을 고스트에 대 본 판정 (개인 속도비 ρ_u 로 정규화)
pub fn marks_against(run: &Run, ghost: &PublicCourse, rho_u: f64, fault_mask: u16) -> Option<Vec<MarkOutcome>> {
    let splits: Vec<u32> = run.steps.iter().map(|s| s.split_ms).collect();
    let ctx = RouteEvalContext {
        run_total_ms: run.total_ms,
        run_kind: run.kind,
        ghost_avg_ms: ghost.average.last().copied().unwrap_or(0),
        run_splits: &splits,
        ghost_splits: &ghost.average,
        fault_steps_mask: fault_mask,
        user_pace_ratio: rho_u,
        ..RouteEvalContext::default()
    };
    route_marks_v2(&run_refs(run), &ghost.steps, &ctx).map(|v| v.into_iter().map(|(_, m)| m).collect())
}

pub fn portfolio_entry(c: &PublicCourse, tier: Tier) -> PortfolioCourse {
    PortfolioCourse {
        course: c.course.clone(),
        start_cp: c.steps[0].hash.clone(),
        goal_cp: c.steps.last().map(|s| s.hash.clone()).unwrap_or_default(),
        runs: f64::from(c.runs),
        tier,
        grade: 0,
        pace_ms: f64::from(c.average.last().copied().unwrap_or(0)),
        interaction_traits: c.interaction_traits,
        superseded: false,
    }
}

/// Quota D: 빠른 정안인 코스가 접근성 코스를 대체하지 못하고, 포트폴리오가 접근성 코스를 싣는다 → 생존율 (0 ~ 1)
pub fn quota_d_survival(sighted: &PublicCourse, accessible: &[&PublicCourse]) -> f64 {
    let mut cands = vec![portfolio_entry(sighted, Tier::Premium)];
    let mut alive = 0usize;
    for a in accessible {
        let superseded = is_course_superseded_preserving_traits(a, sighted, sighted.runs, 0, false);
        let mut e = portfolio_entry(a, Tier::Neutral);
        e.superseded = superseded;
        cands.push(e);
    }
    let picked = select_stratified_portfolio(&cands, Some(&sighted.steps[0].hash), &[]);
    for a in accessible {
        if picked.contains(&a.course) && !is_course_superseded_preserving_traits(a, sighted, sighted.runs, 0, false) {
            alive += 1;
        }
    }
    alive as f64 / accessible.len().max(1) as f64
}

/// 스텝마다 nav 의 실제 마찰 경로(`FrictionBaselines::peek_live` 대 `decide`)를 원장에 적는다. 기준선은 같은 앱의 다른 화면을
/// 무마찰로 지나간 페이스메이커 에피소드이고, 런의 스텝마다 그 스텝에 심은 신호(되돌아가기 · 다시 고침 · 광클)로 에피소드를 만든다
pub fn friction_trace(sink: &mut TraceSink, world: &str, run: &Run, trouble: &[(usize, &[Signal])], mode: &str) -> Vec<Option<f64>> {
    friction_trace_except(sink, world, run, trouble, &[], mode)
}

/// [`friction_trace`] 에서 `skip` 의 스텝은 판정하지 않는다 (개인정보 잠금을 걸친 스텝: 그 에피소드는 기준선 · 판정에 들어가지 않는다).
/// 돌려주는 값은 스텝 1 부터의 decide z 이고, 건너뛴 스텝은 None 이다
pub fn friction_trace_except(sink: &mut TraceSink, world: &str, run: &Run, trouble: &[(usize, &[Signal])], skip: &[usize], mode: &str) -> Vec<Option<f64>> {
    let p = BehaviorParams::default();
    let cc = app_hash(world);
    let mut b = pacemaker_baselines(&cc);
    let mut out = Vec::new();
    for (i, st) in run.steps.iter().enumerate().skip(1) {
        if skip.contains(&i) {
            out.push(None);
            continue;
        }
        let mut events = vec![ev(0, Signal::Picked, "#1"), ev(700, Signal::Engaged, "#1")];
        if let Some((_, extra)) = trouble.iter().find(|(k, _)| *k == i) {
            for (j, sig) in extra.iter().enumerate() {
                events.push(ev(1_400 + 700 * j as i64, *sig, "#2"));
            }
        }
        let live = Episode { events };
        out.push(sink.nav_friction(&mut b, &cc, &st.hash, &live, 3_000, &p, mode));
    }
    out
}

/// 경유지 `wp` 가 런의 몇째 스텝인가 (없으면 `usize::MAX`)
pub fn step_index(world: &str, run: &Run, wp: &Waypoint) -> usize {
    run.steps.iter().position(|s| s.hash == step_ref(world, wp).hash).unwrap_or(usize::MAX)
}

/// 귀책: 병목 스텝 `d` 하나에만 마찰(`trouble`)을 심었을 때 그 스텝만 귀책인가 (그런가, 마스크, 순항 귀책 수). `skip` 의 스텝은
/// 판정하지 않는다 (개인정보 잠금을 걸친 스텝, [`friction_trace_except`])
pub fn only_bottleneck(sink: &mut TraceSink, world: &str, run: &Run, d: usize, trouble: &[Signal], skip: &[usize]) -> (bool, u16, usize) {
    let zs = friction_trace_except(sink, world, run, &[(d, trouble)], skip, "");
    let outcomes: Vec<StepOutcome> = zs.iter().map(|z| StepOutcome { friction_z: *z, ..Default::default() }).collect();
    let mask = step_fault_mask(&outcomes, 0, false);
    let d_bit = 1u16 << (d - 1);
    let cruise = (0..outcomes.len()).filter(|i| mask & (1 << i) != 0 && *i + 1 != d).count();
    (mask == d_bit && cruise == 0, mask, cruise)
}

/// 같은 앱의 다른 화면 12개를 지나간 페이스메이커 에피소드 (대개 무마찰, 셋 중 하나는 되돌아가기 · 다시 고침 하나)
pub fn pacemaker_baselines(cc: &str) -> FrictionBaselines {
    let p = BehaviorParams::default();
    let mut b = FrictionBaselines::default();
    for i in 0..12 {
        let mut e = Episode { events: vec![ev(0, Signal::Picked, "#1"), ev(800, Signal::Engaged, "#1"), ev(1_600, Signal::Submitted, "#1")] };
        if i % 3 == 0 {
            e.events.push(ev(2_000, if i % 2 == 0 { Signal::Backtracked } else { Signal::Retried }, "#2"));
        }
        b.decide(cc, &format!("0xpacemaker-screen-{i}"), None, &e, &p);
    }
    b
}

pub fn ev(at_ms: i64, signal: Signal, anchor: &str) -> Event {
    Event { at_ms, signal, anchor: Some(anchor.into()) }
}

/// 낭독이 이어지는 동안 바뀌는 영역(타이머 · 경보)이 있어도 다른 영역의 번호가 흔들리지 않는가: 번호가 바뀐 횟수
pub fn slot_flicker(frames: &[EngineScreen], volatile: &str) -> usize {
    let mut obs = Observer::default();
    let mut last: HashMap<String, u8> = HashMap::new();
    let mut flicker = 0;
    for (i, f) in frames.iter().enumerate() {
        let (_, numbered) = obs.observe(f, i as i64 * 1_000, Vec::new(), None);
        for n in numbered.iter().filter(|n| n.region.anchor != volatile) {
            if let Some(k) = n.number {
                if let Some(prev) = last.insert(n.region.anchor.clone(), k) {
                    flicker += usize::from(prev != k);
                }
            }
        }
    }
    flicker
}

pub fn shielded(regions: &[Region]) -> bool {
    let shield = evaluate_privacy(&PrivacyProbeInput {
        regions,
        os_capture_protected: false,
        os_overlay_payment_detected: false,
        os_notification_zones: &[],
        vision_privacy_hit: false,
        seed_phrase_detected: false,
        auth_or_payment_context: false,
    });
    !shield.record()
}

pub fn reduce(world: &str, tl: &[(i64, Waypoint)], ghost: &[StepRef], frozen: &[(i64, i64)]) -> Run {
    let opts = ReduceOptions { ghost_steps: ghost, frozen_spans: frozen, max_detour_loop_ms: MAX_DETOUR_LOOP_MS };
    Run::from_checkpoints_with(&app_hash(world), &checkpoints(world, tl), None, &opts).expect("a valid run")
}

/// 처음 여는 앱 · 화면 (기준선 없음): nav 가 판정하지 않고 기권하는가 (MinObs)
pub fn nav_cold_start(sink: &mut TraceSink, app: &str) -> bool {
    let p = BehaviorParams::default();
    let mut b = FrictionBaselines::default();
    let live = Episode { events: vec![ev(0, Signal::Picked, "#1"), ev(700, Signal::Retried, "#1"), ev(1_400, Signal::Backtracked, "#1")] };
    sink.nav_friction(&mut b, &app_hash(app), "0xfirst-screen", &live, 2_000, &p, "").is_none() && sink.lines().last().is_some_and(|l| l.resolved_level.is_none())
}

pub fn finish(mut out: CaseOutcome, sink: TraceSink) -> CaseOutcome {
    let max_diff = sink
        .lines()
        .iter()
        .filter_map(|l| Some((l.peek_live_z?, l.committed_z?)))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    out.metric("max_peek_live_z_diff", max_diff);
    out.check("max_peek_live_z_diff < 1e-12", max_diff < 1e-12, format!("{max_diff:e}"));
    let r = sink.verify();
    out.check("sds_invariants", r.clean(), format!("{} lines, violations {:?}", r.lines, r.violations));
    out.metric("sds_lines", r.lines as f64);
    out.trace = sink.into_lines();
    out
}
