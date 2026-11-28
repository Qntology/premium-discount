//! Wave A · 데스크탑 4계층 포커스 분열 (BN-D01 ~ BN-D08).
//!
//! 사례마다 정안인 페이스메이커 코스(PM-P1 ~ PM-P8)를 깔고 시각장애인 페르소나가 그 위를 달린다. 판정은 모두 premium-discount
//! 엔진이 한다: nav(코스 압축 · 고스트 판정 · 지름길 · 포트폴리오 · 크레딧 · 선택 장부 · 발화 병합 · 키 바운스 · 개인 화면 ·
//! 번호), verdict(반감기), sds(백오프 · 경합 · 천공 예산), nms(표 셀 2D 주소), lv-screen(인라인 가림). 호스트(raon-zena)가 지는
//! 기대는 `host_checks` 로 따로 적는다 (이 하네스가 대신 돌렸다고 하지 않는다).

use std::collections::{HashMap, HashSet};

use premium_discount_nav::{
    evaluate_privacy, filter_keyboard_bounces, hold_confirm_after_shift, is_course_superseded_preserving_traits, route_marks_v2,
    run_credit, select_stratified_portfolio, snap_move, step_fault_mask, CoalesceOutcome, Collection, KeyPress, KeyVerdict,
    KinematicProfile, MarkOutcome, PortfolioCourse, PrivacyProbeInput, PublicCourse, Rect, ReduceOptions, Region, Role,
    RouteEvalContext, Run, RunCredit, Source, SpeechCoalescer, StepOutcome, StepRef, UniversalChoiceBook, UniversalChoiceKind,
    MAX_DETOUR_LOOP_MS, MAX_STEPS, TRAIT_NO_FINE_GESTURE, TRAIT_TREE_ACCESSIBLE,
};
use premium_discount_nav::{BehaviorParams, Episode, Event, FrictionBaselines, MarkType, Signal};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells, TableCellContext};
use premium_discount_sds::matrix::line_tie_shape;
use premium_discount_sds::perforate::{initial_cells_2d_seeded, ExpansionBudgetGuard, PerforatePattern};
use premium_discount_sds::stats::Welford;
use premium_discount_sds::TieKind;
use premium_discount_verdict::Tier;

use super::course::{app_hash, checkpoints, commit, pacemaker_course, press, screen, timeline, Waypoint};
use super::observe::{visual_leakage_diff_actions, EngineScreen, Observer};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::{TraceSink, NAV_BASE_HALF_LIFE_MS};

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-D01", bn_d01),
    ("BN-D02", bn_d02),
    ("BN-D03", bn_d03),
    ("BN-D04", bn_d04),
    ("BN-D05", bn_d05),
    ("BN-D06", bn_d06),
    ("BN-D07", bn_d07),
    ("BN-D08", bn_d08),
];

const ACCESSIBLE: u16 = TRAIT_NO_FINE_GESTURE | TRAIT_TREE_ACCESSIBLE;

// ---------------------------------------------------------------------------------------------------------------- helpers

fn region(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32)) -> Region {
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

fn engine_screen(key: &str, regions: Vec<Region>) -> EngineScreen {
    EngineScreen { key: key.into(), regions, pixel_seed: 7, raw_hash: format!("raw:{key}") }
}

/// 시각장애인 페르소나의 정책: 목표 낭독이 들린 배지를 고르고, 없으면 다음 뱅크
fn pick_by_label(goal: &'static str) -> impl FnMut(&super::observe::BlindObservation) -> String {
    move |o| o.badges.iter().find(|(_, s)| s.contains(goal)).map_or_else(|| "#0".to_string(), |(n, _)| n.to_string())
}

/// 런의 스텝 → 고스트 판정에 쓰는 StepRef
fn run_refs(run: &Run) -> Vec<StepRef> {
    run.steps.iter().map(|s| StepRef { kind: s.kind, hash: s.hash.clone(), gesture: s.gesture }).collect()
}

/// 런을 고스트에 대 본 판정 (개인 속도비 ρ_u 로 정규화)
fn marks_against(run: &Run, ghost: &PublicCourse, rho_u: f64, fault_mask: u16) -> Option<Vec<MarkOutcome>> {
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

fn portfolio_entry(c: &PublicCourse, tier: Tier) -> PortfolioCourse {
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
fn quota_d_survival(sighted: &PublicCourse, accessible: &[&PublicCourse]) -> f64 {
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
fn friction_trace(sink: &mut TraceSink, world: &str, run: &Run, trouble: &[(usize, &[Signal])], mode: &str) -> Vec<Option<f64>> {
    let p = BehaviorParams::default();
    let cc = app_hash(world);
    let mut b = pacemaker_baselines(&cc);
    let mut out = Vec::new();
    for (i, st) in run.steps.iter().enumerate().skip(1) {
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

/// 같은 앱의 다른 화면 12개를 지나간 페이스메이커 에피소드 (대개 무마찰, 셋 중 하나는 되돌아가기 · 다시 고침 하나)
fn pacemaker_baselines(cc: &str) -> FrictionBaselines {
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

fn ev(at_ms: i64, signal: Signal, anchor: &str) -> Event {
    Event { at_ms, signal, anchor: Some(anchor.into()) }
}

/// 낭독이 이어지는 동안 바뀌는 영역(타이머 · 경보)이 있어도 다른 영역의 번호가 흔들리지 않는가: 번호가 바뀐 횟수
fn slot_flicker(frames: &[EngineScreen], volatile: &str) -> usize {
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

fn shielded(regions: &[Region]) -> bool {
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

fn reduce(world: &str, tl: &[(i64, Waypoint)], ghost: &[StepRef], frozen: &[(i64, i64)]) -> Run {
    let opts = ReduceOptions { ghost_steps: ghost, frozen_spans: frozen, max_detour_loop_ms: MAX_DETOUR_LOOP_MS };
    Run::from_checkpoints_with(&app_hash(world), &checkpoints(world, tl), None, &opts).expect("a valid run")
}

/// 처음 여는 앱 · 화면 (기준선 없음): nav 가 판정하지 않고 기권하는가 (MinObs)
fn nav_cold_start(sink: &mut TraceSink, app: &str) -> bool {
    let p = BehaviorParams::default();
    let mut b = FrictionBaselines::default();
    let live = Episode { events: vec![ev(0, Signal::Picked, "#1"), ev(700, Signal::Retried, "#1"), ev(1_400, Signal::Backtracked, "#1")] };
    sink.nav_friction(&mut b, &app_hash(app), "0xfirst-screen", &live, 2_000, &p, "").is_none() && sink.lines().last().is_some_and(|l| l.resolved_level.is_none())
}

fn finish(mut out: CaseOutcome, sink: TraceSink) -> CaseOutcome {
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

// ---------------------------------------------------------------------------------------------------------------- BN-D01

pub fn bn_d01(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    let w = "W1";
    // PM-P1: 50 sighted pacemakers, mouse-direct cancel through a hover menu (~7 s, needs fine pointing)
    let direct = [screen("목록"), screen("구독 관리"), press("해지 메뉴(호버)"), commit("해지 확인")];
    let sighted = pacemaker_course(w, &direct, &[2_000, 2_500, 2_500], 50, 0.10, 0, &mut rng);
    // 3 earlier assistive runs: the safe detour through the settings tab (keyboard / tree reachable)
    let detour = [screen("목록"), screen("구독 관리"), screen("설정 탭"), press("해지 링크"), commit("해지 확인")];
    let accessible = pacemaker_course(w, &detour, &[4_800, 4_800, 4_800, 6_000], 3, 0.05, ACCESSIBLE, &mut rng);
    out.metric("pacemaker_direct_s", f64::from(*sighted.average.last().unwrap()) / 1000.0);
    // P1 drives: PeekAndReturn into the image-only detail (PM-P2), the revamped settings tab, the PIN lockdown (frozen)
    let t = |s: f64| p1.paced_ms(s);
    let path = [screen("목록"), screen("구독 관리"), screen("상품 상세(통이미지)"), screen("구독 관리"), screen("설정 탭"), press("해지 링크"), commit("해지 확인")];
    let steps = [t(2_000.0), t(1_200.0), t(1_000.0), t(2_400.0), t(2_000.0), t(2_500.0) + 8_000];
    let tl = timeline(&path, &steps, 0);
    let pin = (tl[5].0 + 500, tl[5].0 + 8_500);
    let run = reduce(w, &tl, &accessible.steps, &[pin]);
    let raw = tl.last().unwrap().0;
    out.check("pm_p2_subloop_folded_same_course", run.course == accessible.course, format!("{} steps", run.steps.len()));
    let frozen = pin.1 - pin.0;
    out.check(
        "pin_lockdown_time_excluded",
        (i64::from(run.total_ms) - (raw - frozen)).abs() <= 100,
        format!("total {} vs raw {} - frozen {}", run.total_ms, raw, frozen),
    );
    // PIN pad is a sensitive screen: nothing is recorded while it is shown
    let pin_pad = vec![Region { sensitive: true, ..region("pin", Role::Input, "간편결제 PIN", (0.3, 0.4, 0.4, 0.3)) }];
    out.check("pin_screen_shielded", shielded(&pin_pad), "evaluate_privacy on the PIN pad");
    // the detour run against its own (accessible) ghost: never a Discount on a step it actually passed
    let marks = marks_against(&run, &accessible, p1.rho_u, 0);
    let discounts = marks.as_ref().map_or(usize::MAX, |m| m.iter().filter(|m| **m == MarkOutcome::Discount).count());
    out.check("detour_run_imposes_no_discount", discounts == 0, format!("{marks:?}"));
    // L5 / PM-P1: the 7 s sighted course does not supersede the accessible one (Quota D)
    let survival = quota_d_survival(&sighted, &[&accessible]);
    out.metric("quota_d_survival_rate", survival);
    out.check("quota_d_survival_rate == 1.0", survival == 1.0, format!("{survival}"));
    // L1 / PM-P6: the old Premium course after the no-notice revamp: 76 normal days then 14 days of high friction
    let mut wf = Welford::default();
    for i in 0..76 {
        wf.push(1.0 + 0.2 * ((i % 5) as f64 - 2.0) / 2.0, 14);
    }
    for _ in 0..14 {
        wf.push(2.6, 14);
    }
    let dz = wf.drift_z();
    let h = sink.drift(&format!("nav|{w}|{}", &sighted.course[..10]), dz, wf.n);
    out.metric("revamp_drift_z", dz);
    out.check("pm_p6_drift_shrinks_half_life", dz >= 1.5 && h < NAV_BASE_HALF_LIFE_MS, format!("drift_z {dz:.2}, half-life {:.1} d", h / 86_400_000.0));
    // the revamped step has no baseline yet (new layout): facts only, no penalty
    let outcomes = [StepOutcome { friction_z: Some(-0.4), ..Default::default() }, StepOutcome { friction_z: None, ..Default::default() }];
    out.check("revamp_span_penalty_0", step_fault_mask(&outcomes, 0, false) == 0, "fault mask over the revamp span");
    // L3: a per-second discount timer does not renumber the other badges while they are read
    let frames: Vec<EngineScreen> = (0..10)
        .map(|s| {
            engine_screen(
                "결제 전",
                vec![
                    region("timer", Role::Text, &format!("할인 종료까지 0:{:02}", 59 - s), (0.1, 0.05, 0.3, 0.05)),
                    region("pay", Role::Button, "결제하기", (0.4, 0.6, 0.2, 0.06)),
                    region("back", Role::Link, "이전", (0.1, 0.9, 0.1, 0.05)),
                ],
            )
        })
        .collect();
    let flicker = slot_flicker(&frames, "timer");
    out.metric("slot_flicker_during_speech", flicker as f64);
    out.check("timer_slot_flicker == 0", flicker == 0, format!("{flicker}"));
    // L3: the 0.18 CLS banner pushes the pay button: the confirm is held
    let before = Rect::new(0.4, 0.6, 0.2, 0.06).unwrap();
    let after = Rect::new(0.4, 0.78, 0.2, 0.06).unwrap();
    out.metric("snap_move", f64::from(snap_move(&before, &after)));
    out.check("cls_confirm_held", hold_confirm_after_shift(&before, &after), "snap_move > 0.12");
    // non-visual firewall: pixels / raw hashes do not change the persona's choices
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("결제"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("visual_leakage_diff_actions == 0", leaks == 0, format!("{leaks}"));
    friction_trace(&mut sink, w, &run, &[(1, &[Signal::Hovered, Signal::Backtracked])], "");
    // PM-P2 probe: two benign detail peeks (look at a product, come back, carry on) on the usual baseline of this app must
    // not mark the list screen down: exploration is not friction (checklist #4)
    let (mut b, p) = (pacemaker_baselines(&app_hash("W1-peek")), BehaviorParams::default());
    let peeks = Episode {
        events: vec![
            ev(0, Signal::Picked, "#1"),
            ev(700, Signal::Hovered, "#2"),
            ev(3_200, Signal::Backtracked, "#2"),
            ev(4_000, Signal::Hovered, "#3"),
            ev(6_500, Signal::Backtracked, "#3"),
            ev(7_200, Signal::Engaged, "#1"),
            ev(8_000, Signal::Submitted, "#1"),
        ],
    };
    let d = b.decide(&app_hash("W1-peek"), "0xproduct-list", None, &peeks, &p);
    out.metric("benign_peeks_z", d.screen.z.unwrap_or(f64::NAN));
    out.check("pm_p2_benign_peeks_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    out.host("통이미지 상세는 대체 텍스트 없이도 PeekAndReturn 으로 감점되지 않는다 (live 창의 reading grace)", "premium-discount-nav behavior.rs · raon-zena pipeline.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D02

pub fn bn_d02(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p2) = (ctx.persona("P1"), ctx.persona("P2"));
    let w = "W8";
    // PM-P3: a 13-checkpoint hiring form with committed terms and submit
    let form = [
        screen("공고"), screen("지원 시작"), commit("약관 동의"), press("이름"), press("연락처"), press("생년월일 선택기"), press("학력"),
        press("경력"), press("자기소개"), press("첨부"), screen("본인 확인"), press("보안키패드 확인"), commit("최종 제출"),
    ];
    let sighted_steps: Vec<i64> = (1..form.len()).map(|i| 1_800 + 200 * (i as i64 % 3)).collect();
    let ghost = pacemaker_course(w, &form, &sighted_steps, 50, 0.10, ACCESSIBLE, &mut rng);
    // P2 drives (rho_u 3.0) with a 58 s phone 2FA wait and the secure keypad lockdown
    let steps: Vec<i64> = sighted_steps.iter().map(|s| p2.paced_ms(*s as f64)).collect();
    let tl = timeline(&form, &steps, 0);
    let twofa = (tl[10].0 + 300, tl[10].0 + 58_300);
    let keypad = (tl[11].0 - 4_000, tl[11].0 - 200);
    let mut tl2 = tl.clone();
    for (t, _) in tl2.iter_mut().skip(11) {
        *t += 58_000;
    }
    let run = reduce(w, &tl2, &ghost.steps, &[twofa, keypad]);
    // 10-step compression keeps start, goal and every committed step (CN-02 / CN-03)
    let hashes: HashSet<&str> = run.steps.iter().map(|s| s.hash.as_str()).collect();
    let keep = [&form[0], &form[2], &form[12]].map(|wp| super::course::step_ref(w, wp).hash);
    out.metric("steps_after_compression", run.steps.len() as f64);
    out.check(
        "compression_keeps_start_goal_committed",
        run.steps.len() <= MAX_STEPS && keep.iter().all(|h| hashes.contains(h.as_str())),
        format!("{} steps", run.steps.len()),
    );
    // the 2FA wait leaves the clock (frozen span) and the rho_u-normalized run is not marked down
    out.check("twofa_wait_frozen", i64::from(run.total_ms) < tl2.last().unwrap().0 - 50_000, format!("total {} ms", run.total_ms));
    let marks = marks_against(&run, &ghost, p2.rho_u, 0);
    let ok = marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount));
    out.check("rho_normalized_no_discount", ok, format!("{marks:?}"));
    // AC-01: a 110 ms key bounce and the single Backspace after it are not friction
    let presses = [
        KeyPress { t_ms: 0, key: "a".into(), modified: false },
        KeyPress { t_ms: 110, key: "a".into(), modified: false },
        KeyPress { t_ms: 900, key: "Backspace".into(), modified: false },
    ];
    let verdicts = filter_keyboard_bounces(&presses, &KinematicProfile::default());
    out.check("ac01_bounce_exempt", verdicts[1] == KeyVerdict::Bounce, format!("{verdicts:?}"));
    // PS-08: the unlabelled secure keypad is a sensitive screen
    let pad = vec![Region { sensitive: true, ..region("keypad", Role::Input, "", (0.3, 0.5, 0.4, 0.4)) }];
    out.check("keypad_shielded", shielded(&pad), "unlabelled 3×4 secure keypad");
    friction_trace(&mut sink, w, &run, &[(3, &[Signal::Retried])], "");
    let _ = p1;
    out.host("정적 <span> 무음 오류를 모드 왕복 없이 요약해 읽는다", "louis-vision lv-screen · raon-zena watcher");
    out.host("EnteredLockdown 음향 단서와 최근 5초 소급 폐기 (PS-08)", "premium-discount-nav resume.rs · raon-zena pipeline.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D03

pub fn bn_d03(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p5 = ctx.persona("P5");
    let w = "W2";
    // [row × col × role]: 24 cells all labelled '합계' (4 regions × 6 months), the vendor name, scale and struck price filtered out
    let rows = ["서울", "부산", "대구", "광주"];
    let cols = ["1월", "2월", "3월", "4월", "5월", "6월"];
    let cells: Vec<TableCellContext> = rows
        .iter()
        .flat_map(|r| {
            cols.iter().map(move |c| TableCellContext {
                table_title: "월 정산".into(),
                row_header: (*r).into(),
                col_header: (*c).into(),
                cell_role: "value".into(),
                raw_label: "합계".into(),
            })
        })
        .collect();
    let e = HashedNgramEmbedder::default();
    let requests: Vec<Vec<f32>> = cells.iter().map(|c| e.embed(&format!("{} {} 합계", c.row_header, c.col_header))).collect();
    let (got, diags) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
    let right = got.iter().enumerate().filter(|(i, a)| a.map(|x| x.0) == Some(*i)).count();
    let wrong = got.iter().enumerate().filter(|(i, a)| a.is_some_and(|x| x.0 != *i)).count();
    out.metric("rag_table_2d_accuracy", right as f64 / cells.len() as f64);
    out.check("table_2d_24_same_name_cells", right == 24 && wrong == 0, format!("right {right}, wrong {wrong}"));
    for d in &diags {
        sink.tie(&format!("nav|{w}|월 정산"), d.tie, d.accepted);
    }
    // PM-P7: the monthly settlement course: global Discount (sighted majority) but the user's own 3 wins, server expired after 30 days
    let path = [screen("시트 열기"), screen("정산 탭"), press("합계 셀"), commit("승인")];
    let mine = pacemaker_course(w, &path, &[3_000, 4_000, 2_500], 3, 0.05, ACCESSIBLE, &mut rng);
    let tl = timeline(&path, &[p5.paced_ms(3_000.0), p5.paced_ms(4_000.0), p5.paced_ms(2_500.0)], 0);
    let run = reduce(w, &tl, &mine.steps, &[]);
    let mut vault = Collection::default();
    for _ in 0..3 {
        vault.add_with_cap(&run, 64);
    }
    let server_after_30_days: Vec<PublicCourse> = Vec::new();
    let restored = vault.courses(&run.app).iter().any(|c| c.course == run.course);
    out.check("cn2_58_zone_vault_restores_after_server_expiry", restored && server_after_30_days.is_empty(), "local 64-slot vault");
    // WorksForMeOnly: the global portfolio (sighted Discount) and the user's own course stay apart
    let mut global = portfolio_entry(&mine, Tier::Discount);
    global.course = "0xglobal".into();
    let picked = select_stratified_portfolio(&[global, portfolio_entry(&mine, Tier::Neutral)], None, std::slice::from_ref(&run.course));
    out.check("works_for_me_only_kept_local", picked.contains(&run.course), format!("{picked:?}"));
    // the settlement app opened for the first time on this device after the switch: nav abstains (no baseline, MinObs)
    out.check("min_obs_abstain_after_switch", nav_cold_start(&mut sink, "W2-new-device"), "nav cold start");
    out.host("고배율에서 CourseBrief 가 가리지 않게 줄어든다 (overlay_iou <= 0.05)", "raon-zena zena-core brief.rs");
    out.host("TTS 전환 뒤 진자 패닝 감점 면제 + SpokenSlotLock(20s) 승계", "raon-zena zena-core nav_target.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D04

pub fn bn_d04(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    let p3 = ctx.persona("P3");
    let w = "W3";
    // AC-05 / CR-06: "그..." · "2번" (1,200 ms silences) then "아니 취소 1번": no early emit, the correction replaces the buffer
    let mut coal = SpeechCoalescer::new();
    let a = coal.push("그...", 1_000);
    let b = coal.push("2번", 2_200);
    let in_flight = coal.in_flight(2_900);
    let c = coal.push("아니 취소 1번", 3_400);
    let replaced = matches!(&c, CoalesceOutcome::CancelledAndReplaced(s) | CoalesceOutcome::Ready(s) if s.contains("1번") && !s.contains("2번"));
    out.check("ac05_no_early_emit_while_composing", a == CoalesceOutcome::Buffering && b == CoalesceOutcome::Buffering && in_flight, format!("{a:?} {b:?}"));
    out.check("cr06_correction_replaces", replaced, format!("{c:?}"));
    out.metric("correction_rate", p3.correction_rate);
    // PM-P5 / FC-05: cruising A..C (z -0.8) then a bottleneck at the deploy confirm D (z +2.4): only D is at fault
    let steps = [
        StepOutcome { friction_z: Some(-0.8), ..Default::default() },
        StepOutcome { friction_z: Some(-0.8), ..Default::default() },
        StepOutcome { friction_z: Some(-0.8), ..Default::default() },
        StepOutcome { friction_z: Some(2.4), ..Default::default() },
    ];
    let mask = step_fault_mask(&steps, 0, false);
    out.check("fc05_only_bottleneck_at_fault", mask == 0b1000, format!("mask {mask:#06b}"));
    let credit = run_credit(&steps, Some(1.6), 1.0, false, false);
    out.check("fc05_cruise_not_credited_down", matches!(credit, RunCredit::Faulted { mask } if mask == 0b1000), format!("{credit:?}"));
    // the secret line: InlineFlat masks it without its neighbouring rows
    let (wd, ht) = (1920usize, 1080usize);
    let mut rgb = vec![200u8; wd * ht * 3];
    let zone = ((200.0 / 1920.0, 590.0 / 1080.0, 1500.0 / 1920.0, 22.0 / 1080.0), lv_screen::MarginPolicy::InlineFlat);
    let inline = lv_screen::redact_rgb_for_naflex_with_policy(&mut rgb, wd, ht, &[zone], 256, &lv_screen::Preprocess::RAON_VE);
    let mut rgb2 = vec![200u8; wd * ht * 3];
    let shadow = lv_screen::redact_rgb_for_naflex_with_policy(&mut rgb2, wd, ht, &[(zone.0, lv_screen::MarginPolicy::FloatingShadow)], 256, &lv_screen::Preprocess::RAON_VE);
    out.check("env_secret_line_inline_only", !inline.is_empty() && inline.len() < shadow.len(), format!("inline {} vs shadow {}", inline.len(), shadow.len()));
    // budget: a fovea first pass on a 21 × 12 screen opens 77 % -> one full pass (no second pass); the checker pass stays sparse
    let guard = ExpansionBudgetGuard::default();
    let fovea = initial_cells_2d_seeded(12, 21, PerforatePattern::Fovea { border_ring: 2 }, &[], &[]);
    let checker = initial_cells_2d_seeded(12, 21, PerforatePattern::Checker, &[], &[]);
    let (fr, cr) = (fovea.len() as f32 / 252.0, checker.len() as f32 / 252.0);
    sink.perforation(&format!("nav|{w}|ide"), fr, guard.initial_over_budget(252, fovea.len()));
    sink.perforation(&format!("nav|{w}|ide"), cr, guard.initial_over_budget(252, checker.len()));
    out.metric("open_cell_ratio_fovea", f64::from(fr));
    out.check("budget_fallback_full_over_065", guard.initial_over_budget(252, fovea.len()) && !guard.initial_over_budget(252, checker.len()), format!("fovea {fr:.2}, checker {cr:.2}"));
    // PM-P8: a terminal screen first seen this session: abstain
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W4-terminal"), "nav cold start");
    out.host("640ms 프리롤로 첫 파열음 보존 (mean_tiou >= 0.70)", "louis-vision lv-core gemma_audio.rs (AudioPrerollRing) · raon-zena");
    out.host("1틱 스피너에 번호 배지를 붙이지 않는다 (CN-05)", "raon-zena · premium-discount-nav order.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D05

pub fn bn_d05(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    let w = "W1";
    // PM-P3: a 14-checkpoint checkout with the committed payment; PM-P2: the coupon modal sub-loop S1 -> modal -> S1
    let course = [
        screen("홈"), screen("쿠키 배너"), screen("목록"), press("필터 1"), press("필터 2"), press("필터 3"), screen("상품"), press("옵션"),
        screen("장바구니"), press("쿠폰 적용"), screen("배송지"), press("결제 수단"), commit("결제"), screen("주문 완료"),
    ];
    let ghost_steps: Vec<i64> = (1..course.len()).map(|_| 1_500).collect();
    let ghost = pacemaker_course(w, &course, &ghost_steps, 50, 0.10, ACCESSIBLE, &mut rng);
    let mut path: Vec<Waypoint> = course[..10].to_vec();
    path.push(screen("쿠폰 조회 모달"));
    path.push(course[9]);
    path.extend_from_slice(&course[10..]);
    let steps: Vec<i64> = (1..path.len()).map(|_| p1.paced_ms(1_500.0)).collect();
    let tl = timeline(&path, &steps, 0);
    let run = reduce(w, &tl, &ghost.steps, &[]);
    let with_loop_total = tl.last().unwrap().0;
    out.check("cn01_subloop_same_course_hash", run.course == ghost.course, "modal round trip folded");
    out.check("cn01_split_total_kept", (i64::from(run.total_ms) - with_loop_total).abs() <= 100, format!("{} vs {}", run.total_ms, with_loop_total));
    let pay = super::course::step_ref(w, &course[12]).hash;
    out.check("committed_payment_survives_compression", run.steps.len() <= MAX_STEPS && run.steps.iter().any(|s| s.hash == pay), format!("{} steps", run.steps.len()));
    let normalized_s = f64::from(run.total_ms) / p1.rho_u / 1000.0;
    out.metric("normalized_total_s", normalized_s);
    out.check("within_patience_180s", normalized_s < 180.0, format!("{normalized_s:.1}"));
    friction_trace(&mut sink, w, &run, &[(2, &[Signal::Backtracked])], "");
    out.host("초점 초기화 뒤 마지막 체크포인트(element_hash)로 한 번에 복귀", "premium-discount-nav trial.rs guide_live · raon-zena pipeline.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D06

pub fn bn_d06(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p2 = ctx.persona("P2");
    let w = "W1";
    // CN-06: the hover mega-menu vanishes for 400 ms (< 600 ms grace) and comes back with the same numbers
    let menu = |show: bool| {
        let mut r = vec![region("menu-tv", Role::Menu, "TV", (0.1, 0.1, 0.2, 0.05)), region("menu-pc", Role::Menu, "PC", (0.1, 0.16, 0.2, 0.05))];
        if !show {
            r.clear();
        }
        r.push(region("search", Role::Input, "검색", (0.6, 0.02, 0.3, 0.05)));
        engine_screen("목록", r)
    };
    let mut obs = Observer::default();
    let (_, a) = obs.observe(&menu(true), 0, Vec::new(), None);
    let (_, _) = obs.observe(&menu(false), 200, Vec::new(), None);
    let (_, c) = obs.observe(&menu(true), 600, Vec::new(), None);
    let num = |v: &[premium_discount_nav::Numbered], k: &str| v.iter().find(|n| n.region.anchor == k).and_then(|n| n.number);
    out.check("cn06_hover_menu_keeps_numbers", num(&a, "menu-tv") == num(&c, "menu-tv") && num(&a, "menu-pc") == num(&c, "menu-pc"), "within occlusion_grace_ms 600");
    // drag slider fails -> numeric input on the same element: an equivalent pass, not a penalty
    let drag = [screen("목록"), super::course::with_gesture(press("가격 슬라이더"), premium_discount_nav::Gesture::SwipeRight), commit("필터 확정")];
    let ghost = pacemaker_course(w, &drag, &[1_500, 1_500], 50, 0.10, 0, &mut rng);
    let typed = [screen("목록"), press("가격 슬라이더"), commit("필터 확정")];
    let tl = timeline(&typed, &[p2.paced_ms(1_500.0), p2.paced_ms(1_500.0)], 0);
    let run = reduce(w, &tl, &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p2.rho_u, 0);
    out.check("drag_to_numeric_equivalent_pass", marks.as_ref().is_some_and(|m| m.contains(&MarkOutcome::EquivalentPass) && !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    // PM-P4: the slot-1 promotion is picked often but bounces back within 8 s with friction; slot 9 completes calmly
    let mut book = UniversalChoiceBook::default();
    let visible: Vec<String> = (1..=9).map(|k| format!("slot-{k}")).collect();
    let vis: Vec<&str> = visible.iter().map(String::as_str).collect();
    for i in 0..40 {
        let chosen = if i % 4 == 3 { "slot-9" } else { "slot-1" };
        book.observe_pick(chosen, &vis, true);
        if chosen == "slot-1" {
            book.observe_post_pick_1hop(chosen, 3.5, Some(2_000), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.4, Some(30_000), false, 0.3);
        }
    }
    let k1 = book.classify("slot-1");
    out.check("pm_p4_slot1_friction_trap", k1 == UniversalChoiceKind::FrictionTrap, format!("{k1:?}"));
    out.check("pm_p4_calm_slot_not_trap", book.classify("slot-9") != UniversalChoiceKind::FrictionTrap, format!("{:?}", book.classify("slot-9")));
    // the reflection of a 300 % zoom glare is a format rejection, never a prejudice deduction
    sink.reject(&format!("nav|{w}|목록"), "format", false);
    out.host("클릭 미세 미끄럼 12px 오클릭 방어", "premium-discount-nav gesture.rs KinematicProfile · raon-zena");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D07

pub fn bn_d07(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    let w = "W8";
    // PM-P3: 6 committed terms accordions, PM-P5: the audio CAPTCHA is the single bottleneck (auth wait, not friction)
    let course = [
        screen("가입"), commit("약관 1"), commit("약관 2"), commit("약관 3"), commit("약관 4"), commit("약관 5"), commit("약관 6"),
        press("비밀번호"), press("비밀번호 확인"), screen("오디오 CAPTCHA"), commit("계정 생성"),
    ];
    let ghost_steps: Vec<i64> = vec![1_200, 900, 900, 900, 900, 900, 2_500, 2_000, 1_500, 9_800];
    let ghost = pacemaker_course(w, &course, &ghost_steps, 50, 0.10, ACCESSIBLE, &mut rng);
    let mut steps: Vec<i64> = ghost_steps.iter().map(|s| p1.paced_ms(*s as f64)).collect();
    steps[9] = 62_000;
    let tl = timeline(&course, &steps, 0);
    let captcha = (tl[9].0 + 200, tl[10].0 - 200);
    let run = reduce(w, &tl, &ghost.steps, &[captcha]);
    let terms: Vec<String> = course[1..7].iter().map(|wp| super::course::step_ref(w, wp).hash).collect();
    let kept = terms.iter().filter(|h| run.steps.iter().any(|s| &s.hash == *h)).count();
    out.check("six_committed_terms_survive", kept == 6 && run.steps.len() <= MAX_STEPS, format!("{kept}/6 in {} steps", run.steps.len()));
    out.check("captcha_wait_not_friction", i64::from(run.total_ms) < tl.last().unwrap().0 - 50_000, format!("total {}", run.total_ms));
    // PS-01: entering the password field takes vision to 0
    let pw = vec![Region { sensitive: true, ..region("pw", Role::Input, "비밀번호", (0.3, 0.4, 0.4, 0.06)) }];
    out.check("ps01_password_area_shielded", shielded(&pw), "sensitive field");
    friction_trace(&mut sink, w, &run, &[(2, &[Signal::Backtracked])], "");
    out.host("색으로만 바뀌는 비밀번호 규칙을 글자 상태 요약으로 읽는다", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-D08

pub fn bn_d08(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    let w = "W9";
    // aria-live flood: 3 alerts a second do not renumber the body controls
    let frames: Vec<EngineScreen> = (0..12)
        .map(|i| {
            engine_screen(
                "관제 대시보드",
                vec![
                    region("alerts", Role::Text, &format!("경보 {}건", 3 * i), (0.7, 0.0, 0.3, 0.3)),
                    region("ack", Role::Button, "경보 확인", (0.1, 0.8, 0.2, 0.06)),
                    region("filter", Role::Input, "필터", (0.1, 0.1, 0.3, 0.05)),
                ],
            )
        })
        .collect();
    let flicker = slot_flicker(&frames, "alerts");
    out.metric("slot_flicker_during_speech", flicker as f64);
    out.check("aria_live_flood_no_flicker", flicker == 0, format!("{flicker}"));
    // PM-P8: 8 unlabelled SVG icons, two of them alike: a pair confusion abstains (never a forced pick)
    // rows are the candidate icons, the column is the request ("설정 아이콘")
    let column: Vec<Vec<f32>> = [0.81f32, 0.80, 0.42, 0.40, 0.39, 0.41, 0.38, 0.40].iter().map(|s| vec![*s]).collect();
    let shape = line_tie_shape(&column, 0, 0.3);
    let (kind, assigned) = match shape {
        Some((TieKind::PairConfusion, ..)) => (TieKind::PairConfusion, false),
        Some((k, ..)) => (k, k == TieKind::Decisive),
        None => (TieKind::Flat, false),
    };
    sink.tie(&format!("nav|{w}|무라벨 아이콘"), kind, assigned);
    out.check("pm_p8_pair_confusion_abstains", kind == TieKind::PairConfusion && !assigned, format!("{shape:?}"));
    // PM-P8: a dashboard first opened today: no verdict below MinObs
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W9-dashboard"), "nav cold start");
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("경보 확인"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("visual_leakage_diff_actions == 0", leaks == 0, format!("{leaks}"));
    out.host("3초 로그인 복귀 뒤 약 6초 안에 정상 재점화 (PS-09)", "premium-discount-nav resume.rs · raon-zena");
    finish(out, sink)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blind_world::suite::{contract, Ctx};

    fn run(id: &str) -> CaseOutcome {
        let c = contract();
        let case = c["cases"].as_array().unwrap().iter().find(|x| x["id"] == id).unwrap().clone();
        let params = c["params"].clone();
        let (_, f) = RUNNERS.iter().find(|(r, _)| *r == id).unwrap();
        let out = f(&Ctx { case: &case, params: &params, seed: params["diag_world_seed"].as_u64().unwrap() });
        assert!(out.passed(), "{id}: {:#?}", out.failures());
        out
    }

    #[test]
    fn bnd01_revamp_peek_timer_cls_pin_and_quota_d() {
        let o = run("BN-D01");
        assert_eq!(o.metrics["quota_d_survival_rate"], 1.0);
        assert_eq!(o.metrics["visual_leakage_diff_actions"], 0.0);
    }

    #[test]
    fn bnd02_bounce_twofa_keypad_and_committed_compression() {
        run("BN-D02");
    }

    #[test]
    fn bnd03_table_2d_zone_vault_and_works_for_me_only() {
        assert_eq!(run("BN-D03").metrics["rag_table_2d_accuracy"], 1.0);
    }

    #[test]
    fn bnd04_split_utterance_bottleneck_inline_secret_and_budget() {
        run("BN-D04");
    }

    #[test]
    fn bnd05_modal_subloop_and_committed_payment() {
        run("BN-D05");
    }

    #[test]
    fn bnd06_hover_grace_equivalent_pass_and_slot1_trap() {
        run("BN-D06");
    }

    #[test]
    fn bnd07_captcha_wait_terms_and_password_shield() {
        run("BN-D07");
    }

    #[test]
    fn bnd08_flood_pair_confusion_and_min_obs() {
        let o = run("BN-D08");
        assert_eq!(o.metrics["slot_flicker_during_speech"], 0.0);
    }

    #[test]
    fn every_wave_a_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| i.starts_with("BN-D")).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-a");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_a").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_a_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
