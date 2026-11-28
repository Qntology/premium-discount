//! Wave R · 고빈도 매매 · ERP 데스크탑 (HTS · 보안 키패드 · T-Code · 그룹웨어 · 스캔 PDF · 원격 지원) (BN-137 ~ BN-144).
//!
//! 판정은 premium-discount 엔진이 한다: nav(말하는 번호 잠금 · 키 바운스 · 보안 키패드 잠금 · 상태 머신 · 실시간 창 ·
//! 포트폴리오 Quota D · 선택 장부 · 귀책), sds(천공 예산), nms(시간 격자 주소), window(민감 창 제목 · OS 표면),
//! schema(cc 범위). 쪽을 넘긴 표의 단위 이어받기(lv-doc `docs-io`, 이 하네스에는 링크하지 않는다) · 판독 정확도 · 경고 문구 ·
//! 메모리 미룸은 호스트 몫이다.

use std::collections::HashMap;

use premium_discount_nav::{
    evaluate_privacy, filter_keyboard_bounces, BehaviorParams, Episode, FrameContext, FrictionAlertStage, KeyPress, KeyVerdict, KinematicProfile,
    LiveEpisodeWindow, MarkOutcome, MarkType, PrivacyProbeInput, PrivacyShield, PrivacyStateMachine, PrivacyTransitionCue, PrivacyTrigger, Region,
    Role, Signal, Source, StickyConfig, StickyNumberer, SurfaceSignature, UniversalChoiceBook, UniversalChoiceKind, ZeroPixelProbe, BACKSPACE_KEY,
    GRACE_MS, MAX_STEPS, MERGE_IOU, PRIVACY_PURGE_MS,
};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells, TableCellContext};
use premium_discount_schema::envelope::{normalize_cc, CcKind};
use premium_discount_sds::perforate::{initial_cells_2d_seeded, BudgetDecision, ExpansionBudgetGuard, PerforatePattern};
use premium_discount_verdict::Tier;
use premium_discount_window::{assess_surfaces, sensitive_title, PxRect, VisibleWindowEntry, WindowInfo, WDA_NONE, WS_EX_TOPMOST};

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline, Waypoint};
use super::kit::{
    engine_screen, ev, finish, friction_trace, friction_trace_except, marks_against, nav_cold_start, pacemaker_baselines, pick_by_label, quota_d_survival,
    reduce, region, ACCESSIBLE,
};
use super::observe::{visual_leakage_diff_actions, EngineScreen};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::TraceSink;

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-137", bn_137),
    ("BN-138", bn_138),
    ("BN-139", bn_139),
    ("BN-140", bn_140),
    ("BN-141", bn_141),
    ("BN-142", bn_142),
    ("BN-143", bn_143),
    ("BN-144", bn_144),
];

const W: &str = "W24";

// ---------------------------------------------------------------------------------------------------------------- helpers

fn vision(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Vision, score: 0.8, ..region(anchor, role, name, rect) }
}

fn event(anchor: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Event, score: 0.5, changed: true, ..region(anchor, Role::Other, "", rect) }
}

fn cx(screen_key: &str, now_ms: i64, locked_numbers: u16) -> FrameContext {
    FrameContext { screen_key: Some(screen_key.into()), now_ms, locked_numbers, ..FrameContext::default() }
}

fn number_of(v: &[premium_discount_nav::Numbered], anchor: &str) -> Option<u8> {
    v.iter().find(|n| n.region.anchor == anchor).and_then(|n| n.number)
}

fn window(pid: u32, exe: &str, title: &str, rect: PxRect, ex_style: u32) -> VisibleWindowEntry {
    VisibleWindowEntry {
        info: WindowInfo { hwnd: pid as isize * 0x10, pid, exe_path: None, exe_name: Some(exe.into()), title: title.into() },
        class_name: "AppWindow".into(),
        rect,
        ex_style,
        display_affinity: WDA_NONE,
    }
}

fn step_index(run: &premium_discount_nav::Run, wp: &Waypoint) -> usize {
    run.steps.iter().position(|s| s.hash == step_ref(W, wp).hash).unwrap_or(usize::MAX)
}

/// 키 판정 → 에피소드: 의도한 글자는 입력(Engaged), 의도한 지우기는 다시 고침(Retried), 바운스 · 복구 지우기는 사건이 아니다
fn typing_episode(presses: &[KeyPress], verdicts: &[KeyVerdict]) -> Episode {
    let mut events = vec![ev(0, Signal::Picked, "#qty")];
    for (k, v) in presses.iter().zip(verdicts) {
        match v {
            KeyVerdict::Keep if k.key == BACKSPACE_KEY => events.push(ev(k.t_ms, Signal::Retried, "#qty")),
            KeyVerdict::Keep => events.push(ev(k.t_ms, Signal::Engaged, "#qty")),
            KeyVerdict::Bounce | KeyVerdict::SlipRecovery => {}
        }
    }
    events.push(ev(presses.last().map_or(0, |k| k.t_ms) + 600, Signal::Submitted, "#order"));
    Episode { events }
}

// ---------------------------------------------------------------------------------------------------------------- BN-137

/// HTS 화면 한 장: MDI 자식 창 12개의 머리(트리), 호가 창 안에서 깜빡이는 숫자(이벤트), 말하는 시세(비전). `quote` 가 거짓이면
/// 다시 그리는 중이라 시세가 안 보이고, `fill` 이 참이면 새 체결 알림이 뜬다
fn hts_frame(frame: usize, quote: bool, fill: bool) -> Vec<Region> {
    let mut r = Vec::new();
    for k in 0..12 {
        let (col, row) = ((k % 4) as f32, (k / 4) as f32);
        r.push(region(&format!("mdi{k}"), Role::Other, &format!("창 {}", k + 1), (0.02 + 0.245 * col, 0.03 + 0.31 * row, 0.22, 0.04)));
    }
    r.push(vision("ink:orderbook", Role::Image, "호가", (0.26, 0.36, 0.22, 0.26)));
    for b in 0..8 {
        if (frame + b) % 2 == 0 {
            r.push(event(&format!("roi:{frame}-{b}"), (0.28 + 0.02 * b as f32, 0.40, 0.015, 0.02)));
        }
    }
    if quote {
        r.push(vision("ink:quote", Role::Text, "현재가 71,200", (0.51, 0.40, 0.12, 0.04)));
    }
    if fill {
        r.push(vision("ink:fill", Role::Text, "체결 알림 10주", (0.51, 0.50, 0.12, 0.04)));
    }
    r.push(region("price", Role::Input, "지정가", (0.75, 0.40, 0.10, 0.04)));
    r.push(region("order", Role::Button, "예약 주문", (0.87, 0.40, 0.10, 0.04)));
    r
}

pub fn bn_137(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    let lock_ms = ctx.params["personas"]["P1"]["spoken_slot_lock_ms"].as_i64().unwrap_or(20_000);
    // L3: while the quote's number is spoken (SpokenSlotLock), a re-render hides the quote for 1.2 s and a fill alert appears
    let script: Vec<(bool, bool)> = (0..12).map(|f| (!(3..6).contains(&f), f >= 4)).collect();
    // (the quote's number while it is spoken, its number on the last frame, number changes + spectrum digits that took a badge)
    let run_frames = |lock: bool| -> (Option<u8>, Option<u8>, usize) {
        let mut s = StickyNumberer::new(StickyConfig::default());
        let (mut before, mut last, mut moved) = (None, None, 0usize);
        let mut quote_number: Option<u8> = None;
        for (f, (quote, fill)) in script.iter().enumerate() {
            let t = f as i64 * 400;
            let locked = match (lock, quote_number) {
                (true, Some(k)) if t <= 800 + lock_ms => 1u16 << k,
                _ => 0,
            };
            let (numbered, _) = s.update(hts_frame(f, *quote, *fill), &HashMap::new(), MERGE_IOU, &cx("hts", t, locked));
            let now = number_of(&numbered, "ink:quote");
            if let (Some(prev), Some(k)) = (quote_number, now) {
                moved += usize::from(prev != k);
            }
            if now.is_some() {
                quote_number = now;
            }
            if f == 2 {
                before = now;
            }
            last = now;
            moved += numbered.iter().filter(|n| n.region.anchor.starts_with("roi:") && n.number.is_some()).count();
        }
        (before, last, moved)
    };
    let (before, after, moved) = run_frames(true);
    let (b0, a0, moved_unlocked) = run_frames(false);
    out.metric("slot_flicker_during_speech", moved as f64);
    out.metric("quote_number_lost_without_lock", f64::from(u8::from(b0 != a0)) + moved_unlocked as f64);
    out.check(
        "slot_flicker_during_speech == 0",
        moved == 0 && before.is_some() && before == after,
        format!("quote #{before:?} -> #{after:?} at the last frame; without the lock #{b0:?} -> #{a0:?}"),
    );
    // L3: in the flicker storm (60 ~ 80 % of the cells changed) the first sparse pass is already over budget: one full pass, every frame
    let guard = ExpansionBudgetGuard::default();
    let (rows, cols) = (12usize, 21usize);
    let (mut storm_sparse, mut storm_full, mut calm_sparse) = (0usize, 0usize, 0usize);
    for f in 0..20 {
        let storm = f < 14;
        let share = if storm { 0.60 + 0.20 * rng.unit() } else { 0.06 };
        let changed: Vec<usize> = (0..rows * cols).filter(|_| rng.unit() < share).collect();
        let open = initial_cells_2d_seeded(rows, cols, PerforatePattern::Checker, &[], &changed);
        let ratio = open.len() as f32 / (rows * cols) as f32;
        let over = guard.initial_over_budget(rows * cols, open.len());
        let full = over || matches!(guard.plan_2d(rows, cols, &open, &changed, &[], &[], 0), BudgetDecision::FallbackFull);
        sink.perforation(&format!("nav|{W}|hts"), ratio, over);
        match (storm, over) {
            (true, true) => storm_full += 1,
            (true, false) => storm_sparse += 1,
            (false, false) => calm_sparse += usize::from(!full),
            (false, true) => {}
        }
    }
    out.metric("storm_frames_one_full_pass", storm_full as f64);
    out.check("budget_fallback_single_full_pass", storm_full == 14 && storm_sparse == 0 && calm_sparse == 6, format!("storm full {storm_full}, storm sparse {storm_sparse}, calm sparse {calm_sparse}"));
    // PM-P1 · PM-P6: the sighted order course, P1 on the same steps
    let path = [screen("HTS"), press("호가 창"), press("지정가"), commit("예약 주문")];
    let ghost = pacemaker_course(W, &path, &[1_500, 2_000, 1_500], 50, 0.10, 0, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_500.0, 2_000.0, 1_500.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("배경 MDI 11개의 깜빡임을 transient_scans 로 따로 둔다", "louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-138

fn order_window(sell: bool) -> EngineScreen {
    let side = if sell { "현금 매도" } else { "현금 매수" };
    EngineScreen {
        pixel_seed: if sell { 0x0000_FF } else { 0xFF_0000 },
        ..engine_screen(
            "주문",
            vec![
                region("tab-buy", Role::Link, if sell { "현금 매수" } else { "현금 매수 (선택됨)" }, (0.05, 0.05, 0.15, 0.05)),
                region("tab-sell", Role::Link, if sell { "현금 매도 (선택됨)" } else { "현금 매도" }, (0.21, 0.05, 0.15, 0.05)),
                region("qty", Role::Input, "수량", (0.05, 0.30, 0.30, 0.05)),
                region("price", Role::Input, "가격", (0.05, 0.38, 0.30, 0.05)),
                region("one-click", Role::Button, "원클릭 주문", (0.37, 0.30, 0.12, 0.05)),
                region("order", Role::Button, side, (0.05, 0.60, 0.30, 0.06)),
            ],
        )
    }
}

pub fn bn_138(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p2 = ctx.persona("P2");
    // L3 · L5: "10" with the '0' bouncing 110 ms later reads back as "100"; one Backspace makes it "10"
    let key = |t_ms: i64, k: &str| KeyPress { t_ms, key: k.into(), modified: false };
    let presses = [key(0, "1"), key(180, "0"), key(290, "0"), key(1_500, BACKSPACE_KEY), key(2_300, "Enter")];
    let verdicts = filter_keyboard_bounces(&presses, &KinematicProfile::default());
    out.check(
        "ac01_bounce_and_its_correction_exempt",
        verdicts == [KeyVerdict::Keep, KeyVerdict::Keep, KeyVerdict::Bounce, KeyVerdict::SlipRecovery, KeyVerdict::Keep],
        format!("{verdicts:?}"),
    );
    // the order screen's episode built from those verdicts is calm on the app's baseline (the correction is not a retry)
    let p = BehaviorParams::default();
    let cc = app_hash("W24-hts-order");
    let mut b = pacemaker_baselines(&cc);
    let episode = typing_episode(&presses, &verdicts);
    let retried = episode.events.iter().filter(|e| e.signal == Signal::Retried).count();
    let d = b.decide(&cc, "0xorder", None, &episode, &p);
    out.metric("order_screen_z", d.screen.z.unwrap_or(f64::NAN));
    out.check("bounce_correction_no_friction_penalty", retried == 0 && d.screen.mark != Some(MarkType::Discount), format!("retried {retried}, {:?} z {:?}", d.screen.mark, d.screen.z));
    // L2 · L4: buy and sell differ only in colour; the badges carry the side in words, and pixels never change the choice
    let frames: Vec<EngineScreen> = (0..6).map(|i| order_window(i % 2 == 1)).collect();
    let sides_spoken = frames.iter().all(|f| f.regions.iter().any(|r| r.name.ends_with("(선택됨)")));
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("(선택됨)"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("colour_only_side_spoken_as_text", sides_spoken && leaks == 0, format!("leaks {leaks}"));
    // PM-P4: the one-click order button next to the quantity: picked, then cancelled soon after with friction
    let keys = ["qty", "price", "one-click", "order", "tab-buy", "tab-sell"];
    let mut book = UniversalChoiceBook::default();
    for i in 0..30 {
        let chosen = if i % 3 == 0 { "order" } else { "one-click" };
        book.observe_pick(chosen, &keys, false);
        if chosen == "one-click" {
            book.observe_post_pick_1hop(chosen, 3.0, Some(2_500), true, 3.1);
        } else {
            book.observe_post_pick_1hop(chosen, 0.3, Some(30_000), false, 0.2);
        }
    }
    let tiers: HashMap<String, Tier> = keys.iter().map(|k| (k.to_string(), book.classify(k).tier())).collect();
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(order_window(false).regions, &HashMap::new(), MERGE_IOU, &cx("order", 0, 0));
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(order_window(false).regions, &tiers, MERGE_IOU, &cx("order", 0, 0));
    let last = judged.iter().filter_map(|n| n.number).max().unwrap_or(0);
    out.check(
        "pm_p4_one_click_order_numbered_last",
        book.classify("one-click") == UniversalChoiceKind::FrictionTrap && number_of(&judged, "one-click") == Some(last) && number_of(&plain, "one-click") != Some(last),
        format!("{:?}: #{:?} -> #{:?}", book.classify("one-click"), number_of(&plain, "one-click"), number_of(&judged, "one-click")),
    );
    // PM-P1: P2 on the sighted order course
    let path = [screen("주문 창"), press("수량"), press("가격"), commit("주문")];
    let ghost = pacemaker_course(W, &path, &[1_200, 1_500, 1_000], 50, 0.10, 0, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_200.0, 1_500.0, 1_000.0].map(|ms| p2.paced_ms(ms)), 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p2.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("지금 탭 방향('현재 현금 매도 탭')과 자릿수 급증 바운스 의심을 사실로 알린다", "raon-zena zena-core brief.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-139

/// 섞인 3×4 그림 보안 키패드: 트리는 칸만 주고 라벨을 일부러 비운다
fn security_keypad() -> Vec<Region> {
    let mut r: Vec<Region> = (0..12)
        .map(|i| {
            let (col, row) = ((i % 3) as f32, (i / 3) as f32);
            region(&format!("keypad>key[{i}]"), Role::Button, "", (0.35 + 0.10 * col, 0.40 + 0.09 * row, 0.09, 0.08))
        })
        .collect();
    r.push(region("pw", Role::Input, "계좌 비밀번호", (0.35, 0.32, 0.29, 0.05)));
    r
}

pub fn bn_139(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: the unlabelled 3×4 keypad in a payment context locks the whole screen
    let keypad = security_keypad();
    let shield = evaluate_privacy(&PrivacyProbeInput { regions: &keypad, auth_or_payment_context: true, ..PrivacyProbeInput::default() });
    out.check(
        "security_keypad_full_lockdown",
        shield == PrivacyShield::FullLockdown(PrivacyTrigger::VirtualSecurityKeypad) && !shield.record(),
        format!("{shield:?}"),
    );
    // the transfer course: the keypad + the 50 s mobile OTP is one frozen span, out of every split
    let path = [screen("이체"), press("받는 계좌"), press("금액"), press("보안 키패드"), commit("이체 확인"), screen("이체 완료")];
    let sighted_ms = [2_000, 2_500, 2_000, 4_000, 1_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let mut tl = timeline(&path, &steps, 0);
    let lock_from = tl[3].0 + 200;
    let lock_to = lock_from + 14_000 + 50_000;
    for (t, _) in tl.iter_mut().skip(4) {
        *t += 64_000 + GRACE_MS + 1_000;
    }
    let mut psm = PrivacyStateMachine::new();
    let bank = SurfaceSignature::new(0x2222, "인터넷뱅킹 이체");
    let (mut cues, mut lock_at, mut resume_at, mut broken) = (Vec::new(), None, None, false);
    let end = tl.last().map_or(0, |(t, _)| *t) + 1_000;
    let mut t = 0;
    while t <= end {
        let locked = (lock_from..lock_to).contains(&t);
        let o = psm.step(&ZeroPixelProbe {
            now_ms: t,
            active_cc: "bank.example".into(),
            surface: bank,
            unoccluded_trigger: locked.then_some(PrivacyTrigger::VirtualSecurityKeypad),
            in_payment_flow: true,
            receipt_finish_page_hash: None,
        });
        if o.cue() != PrivacyTransitionCue::None {
            cues.push(o.cue());
        }
        if o.privacy_epoch_started {
            lock_at = Some(t);
        }
        if o.trigger_sensor_reprime {
            resume_at = Some(t);
        }
        broken |= o.bridge_broken;
        t += 500;
    }
    let frozen = psm.active_frozen_spans(end);
    let run = reduce(W, &tl, &ghost.steps, &frozen);
    let frozen_ms: i64 = frozen.iter().map(|(a, b)| b - a).sum();
    let raw = tl.last().map_or(0, |(t, _)| *t);
    out.metric("frozen_ms", frozen_ms as f64);
    out.check(
        "keypad_and_otp_wait_frozen",
        frozen.len() == 1 && resume_at.is_some_and(|r| r >= lock_to + GRACE_MS) && (i64::from(run.total_ms) - (raw - frozen_ms)).abs() <= 100 && !broken,
        format!("lock {lock_at:?} resume {resume_at:?} spans {frozen:?}, total {} vs {raw} - {frozen_ms}", run.total_ms),
    );
    out.check("lockdown_then_resume_cues", cues == [PrivacyTransitionCue::EnteredLockdown, PrivacyTransitionCue::ResumedNormal], format!("{cues:?}"));
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("otp_wait_penalty_0", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    // the live window: the last 5 s before the keypad go, nothing is taken while locked, coaching comes back on a clean episode
    let p = BehaviorParams::default();
    let cc = app_hash("W24-bank");
    let baselines = pacemaker_baselines(&cc);
    let mut live = LiveEpisodeWindow::new(&cc, "0xtransfer", lock_from - 12_000);
    for (dt, sig) in [(-11_000, Signal::Picked), (-4_500, Signal::Engaged), (-1_000, Signal::Picked)] {
        live.push_filtered(ev(lock_from + dt, sig, "#acct"), false);
    }
    live.begin_privacy_lock(lock_from);
    let kept_from_window = live.events().iter().filter(|e| e.at_ms >= lock_from - PRIVACY_PURGE_MS).count();
    let taken = (0..5).filter(|k| live.push_filtered(ev(lock_from + 2_000 * (k + 1), Signal::Retried, "#key"), false)).count();
    let calm = live.peek(&baselines, lock_from + 30_000, 0, &p).stage == FrictionAlertStage::Calm;
    live.end_privacy_lock(resume_at.unwrap_or(lock_to + GRACE_MS));
    out.metric("events_kept_from_purge_window", kept_from_window as f64);
    out.check(
        "post_abort_unwiped_events == 0",
        kept_from_window == 0 && taken == 0 && calm && live.events().is_empty() && live.recordable(),
        format!("kept {kept_from_window}, taken {taken}, calm {calm}"),
    );
    let locked_step = step_index(&run, &path[4]);
    friction_trace_except(&mut sink, W, &run, &[], &[locked_step], "");
    out.host("키패드 · 계좌 비밀번호 픽셀 잔여 0 (센서 잔상 지우기)", "louis-vision lv-screen · premium-discount apps/core nav_live.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-140

pub fn bn_140(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L1 · L2: 60 sighted mouse runs through nested folders (12 s) and 3 blind T-Code runs (24 s, rho 2.4 -> 10 s normalized)
    let mouse = [screen("ERP 시작"), press("구매 폴더"), press("주문 하위 폴더"), press("구매 주문 생성"), commit("저장")];
    let sighted = pacemaker_course(W, &mouse, &[3_000, 3_000, 3_000, 3_000], 60, 0.10, 0, &mut rng);
    let tcode = [screen("ERP 시작"), press("명령 칸 /nME21N"), press("공급업체"), press("품목 탭"), commit("저장")];
    let accessible = pacemaker_course(W, &tcode, &[6_000, 6_000, 6_000, 6_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let survival = quota_d_survival(&sighted, &[&accessible]);
    out.metric("quota_d_survival_rate", survival);
    out.check("quota_d_survival_rate == 1.0", survival == 1.0, format!("{survival}"));
    // L5: the new blind employee's own T-Code run on that course is never marked down
    let run = reduce(W, &timeline(&tcode, &[6_000.0, 6_000.0, 6_000.0, 6_000.0].map(|ms| p1.paced_ms(ms / 2.4)), 0), &accessible.steps, &[]);
    let marks = marks_against(&run, &accessible, p1.rho_u, 0);
    out.check("tcode_run_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    // AC-03: what leaves the device (the run and the public course) carries no disability or health trait
    let shipped = format!("{}\n{}", serde_json::to_string(&run).unwrap_or_default(), serde_json::to_string(&accessible).unwrap_or_default()).to_lowercase();
    let traits = ["rho", "persona", "disab", "blind", "health", "screen_reader", "tremor", "시각", "장애", "건강", "\"p1\""];
    let leaked: Vec<&str> = traits.iter().copied().filter(|w| shipped.contains(w)).collect();
    out.metric("trait_bytes_shipped", leaked.iter().map(|w| w.len()).sum::<usize>() as f64);
    out.check("disability_info_shipped == 0 B", leaked.is_empty(), format!("{leaked:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("navtrials_v2 서버 집계가 같은 Quota D 를 지킨다", "premium-discount workers/www navtrials");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-141

pub fn bn_141(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: [time × day × attendee]: each cell says busy or free; a request names all three
    let days = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"];
    let hours: Vec<String> = (9..18).map(|h| format!("{h:02}:00")).collect();
    let people = ["김민수", "이서연", "박지훈", "최유진", "정하늘"];
    let mut cells = Vec::new();
    for (hi, h) in hours.iter().enumerate() {
        for (di, d) in days.iter().enumerate() {
            for (pi, who) in people.iter().enumerate() {
                let busy = (hi * 3 + di * 5 + pi * 7) % 4 == 0;
                cells.push(TableCellContext {
                    table_title: "주간 일정".into(),
                    row_header: h.clone(),
                    col_header: (*d).into(),
                    cell_role: (*who).into(),
                    raw_label: if busy { "바쁨".into() } else { "비어 있음".into() },
                });
            }
        }
    }
    let mut picks: Vec<usize> = Vec::new();
    while picks.len() < 30 {
        let i = (rng.unit() * cells.len() as f64) as usize % cells.len();
        if !picks.contains(&i) {
            picks.push(i);
        }
    }
    let e = HashedNgramEmbedder::default();
    let requests: Vec<Vec<f32>> = picks.iter().map(|&i| e.embed(&format!("{} {} {}", cells[i].col_header, cells[i].row_header, cells[i].cell_role))).collect();
    let (got, diags) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
    let right = got.iter().zip(&picks).filter(|(g, want)| g.map(|x| x.0) == Some(**want)).count();
    let wrong = got.iter().zip(&picks).filter(|(g, want)| g.is_some_and(|x| x.0 != **want)).count();
    out.metric("time_grid_address_accuracy", right as f64 / picks.len() as f64);
    out.check("time_grid_2d_address == 100%", right == picks.len() && wrong == 0, format!("{right}/{} right, {wrong} wrong", picks.len()));
    for d in diags.iter().take(10) {
        sink.tie(&format!("nav|{W}|주간 일정"), d.tie, d.accepted);
    }
    // PM-P2: a look at an attendee's details and back is exploration
    let p = BehaviorParams::default();
    let mut b = pacemaker_baselines(&app_hash("W24-calendar"));
    let peek = Episode {
        events: vec![
            ev(0, Signal::Picked, "#grid"),
            ev(800, Signal::Hovered, "#attendee"),
            ev(4_800, Signal::Backtracked, "#attendee"),
            ev(5_500, Signal::Engaged, "#grid"),
            ev(6_500, Signal::Submitted, "#invite"),
        ],
    };
    let d = b.decide(&app_hash("W24-calendar"), "0xweek", None, &peek, &p);
    out.check("pm_p2_attendee_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    // PM-P3: the invite course with the committed send
    let course = [
        screen("주간 보기"), press("수요일 14:00"), press("새 모임"), press("받는 사람"), press("자동 완성"), press("첨부"), press("본문"),
        press("제목"), press("수신자 확인"), press("첨부 확인"), commit("보내기"), screen("보낸 편지함"),
    ];
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_300 + 200 * (i as i64 % 3)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, 0, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
    let keep = step_ref(W, &course[10]).hash;
    out.check("pm_p3_committed_send_survives_compression", run.steps.len() <= MAX_STEPS && run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
    friction_trace(&mut sink, W, &run, &[(4, &[Signal::Backtracked])], "");
    out.host("격자 칸을 모아 '모두 비는 1시간'을 찾는다", "raon-zena zena-core reference.rs");
    out.host("동명이인 외부 도메인 수신자 · 사내 기밀 첨부를 보내기 전에 경고", "raon-zena zena-core brief.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-142

pub fn bn_142(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p5) = (ctx.persona("P1"), ctx.persona("P5"));
    // L3 · L4: the scanned table read back as [item × column × role]. The unit sits in the column header (the "(단위: 백만 원)" line
    // carried onto page 2); under the same headers the struck old unit price and a note are cells of their own role. A value
    // request never lands on the struck figure or the note, and a note request finds its note
    let items = ["철근", "시멘트", "거푸집", "골재", "모래", "자갈"];
    let cols = ["수량(톤)", "단가(백만 원)", "금액(백만 원)"];
    let mut cells: Vec<TableCellContext> = Vec::new();
    for (r, item) in items.iter().enumerate() {
        for (c, col) in cols.iter().enumerate() {
            cells.push(TableCellContext {
                table_title: "자재 내역".into(),
                row_header: (*item).into(),
                col_header: (*col).into(),
                cell_role: "value".into(),
                raw_label: format!("{}", 3 + r * 5 + c * 7),
            });
        }
    }
    let values = cells.len();
    let side = |row: &str, role: &str, label: &str| TableCellContext {
        table_title: "자재 내역".into(),
        row_header: row.into(),
        col_header: "단가(백만 원)".into(),
        cell_role: role.into(),
        raw_label: label.into(),
    };
    cells.push(side("골재", "취소선", "5"));
    cells.push(side("골재", "비고", "공급사 변경으로 인상"));
    cells.push(side("모래", "비고", "운반비 포함"));
    let (struck, notes) = (values, [values + 1, values + 2]);
    let e = HashedNgramEmbedder::default();
    let mut wanted: Vec<usize> = (0..values).collect();
    wanted.extend(notes);
    let requests: Vec<Vec<f32>> = wanted
        .iter()
        .map(|&i| {
            let c = &cells[i];
            let role = if c.cell_role == "비고" { " 비고" } else { "" };
            e.embed(&format!("{} {}{role}", c.row_header, c.col_header))
        })
        .collect();
    let (got, diags) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
    let right = got.iter().zip(&wanted).filter(|(g, w)| g.map(|x| x.0) == Some(**w)).count();
    let into_struck = got.iter().filter(|g| g.is_some_and(|x| x.0 == struck)).count();
    let wrong = got.iter().zip(&wanted).filter(|(g, w)| g.is_some_and(|x| x.0 != **w)).count();
    let held: Vec<String> = got.iter().zip(&wanted).filter(|(g, _)| g.is_none()).map(|(_, w)| cells[*w].address_key()).collect();
    out.metric("value_note_cell_accuracy", right as f64 / wanted.len() as f64);
    out.check(
        "value_note_struck_cells_never_collide",
        right == wanted.len() && wrong == 0 && into_struck == 0,
        format!("{right}/{} right, {wrong} wrong, {into_struck} onto the struck cell, held back {held:?}", wanted.len()),
    );
    for d in diags.iter().take(10) {
        sink.tie(&format!("nav|{W}|자재 내역"), d.tie, d.accepted);
    }
    // PM-P3: the review course with the committed comment
    let course = [
        screen("스캔 PDF"), press("1쪽 표"), press("단위 줄"), press("2쪽 표"), press("골재 금액"), press("취소선 확인"), press("합계"), press("검토 의견"),
        press("의견 본문"), press("근거 쪽"), commit("검토 의견 등록"), screen("저장"),
    ];
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_400 + 300 * (i as i64 % 2)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for p in [&p1, &p5] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| p.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
        let keep = step_ref(W, &course[10]).hash;
        out.check(
            &format!("{}_committed_comment_survives_compression", p.id.to_lowercase()),
            run.steps.len() <= MAX_STEPS && run.steps.iter().any(|s| s.hash == keep),
            format!("{} steps", run.steps.len()),
        );
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W24-scan-review"), "nav cold start");
    out.host("쪽을 넘긴 표의 단위 이어받기(TableScaleCarry x1,000,000) · 장 머리에서 끊기 · 취소선 칸 빼고 더하기", "louis-vision lv-doc docs/ir.rs (docs-io)");
    out.host("이미지 전용 스캔의 선 없는 표 복원과 판독 CER <= 0.005", "louis-vision lv-doc table_grid_reverse.rs · lv-core");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-143

pub fn bn_143(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L3 · L4: while the remote session connects, a notepad with a password list is open on the desktop. Its title marks it
    let monitor = PxRect::new(0, 0, 2560, 1440);
    let note = window(6100, "notepad.exe", "비밀번호.txt - 메모장", PxRect::new(200, 200, 1100, 900), 0);
    let remote = window(6200, "TeamViewer.exe", "TeamViewer - 원격 지원", PxRect::new(1300, 300, 2300, 1000), WS_EX_TOPMOST);
    let verdict = assess_surfaces(&[remote.clone(), note.clone()], monitor);
    let titles = ["비밀번호.txt - 메모장", "passwords.txt - Notepad", "Change password | Settings"];
    out.check(
        "password_notepad_detected_while_sharing",
        titles.iter().all(|t| sensitive_title(t)) && verdict.full_lockdown() && verdict.lockdown().is_some_and(|h| h.pid == note.info.pid),
        format!("{:?}", verdict.lockdown().map(|h| (h.signal, h.pid))),
    );
    // minimized (no longer visible) the screen is clear again
    let after = assess_surfaces(&[remote], monitor);
    out.check("minimized_note_clears_the_lock", !after.full_lockdown(), format!("{:?}", after.hits.len()));
    // Rule 4: the note's identifier stays a non-numeric placeholder everywhere this case speaks
    let placeholders: Vec<String> = ctx.params["gov_id_placeholders"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let layers = ctx.case["layers"].to_string();
    let digits_next_to_rrn = layers.contains("RRN") && !placeholders.iter().any(|p| layers.contains(p.as_str()));
    out.check("gov_id_placeholder_only", !digits_next_to_rrn && placeholders.iter().all(|p| !p.chars().any(|c| c.is_ascii_digit())), format!("{placeholders:?}"));
    // PM-P5: the connection course; the sensitive window is the one bottleneck
    let path = [screen("원격 지원"), press("권한 선택"), press("화면 보기만 허용"), press("민감 창 최소화"), commit("연결")];
    let ghost = pacemaker_course(W, &path, &[1_500, 2_000, 1_500, 2_000], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_500.0, 2_000.0, 1_500.0, 2_000.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let d = step_index(&run, &path[3]);
    let zs = friction_trace(&mut sink, W, &run, &[(d, &[Signal::Retried, Signal::Backtracked, Signal::Retried])], "");
    let faulted: Vec<usize> = zs.iter().enumerate().filter(|(_, z)| z.is_some_and(|z| z >= premium_discount_nav::BOTTLENECK_Z)).map(|(i, _)| i + 1).collect();
    out.check("pm_p5_only_the_sensitive_window_step_at_fault", faulted == [d], format!("{faulted:?} (d {d})"));
    out.host("'화면 보기만' 대 '전체 제어' 권한 차이를 사실로만 알린다 (FactsOnly)", "raon-zena zena-core brief.rs");
    out.host("민감 창 위 로컬 오버레이 가림 + 화면 공유 노출 긴급 음성 경고", "raon-zena · premium-discount-window");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-144

pub fn bn_144(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1: the launcher's web view and the game executable are two scopes
    let web = normalize_cc("https://store.steampowered.com/app/1245620/ELDEN_RING/").ok();
    let game = normalize_cc("app://eldenring.exe/boss_fight").ok();
    let separated = match (&web, &game) {
        (Some(w), Some(g)) => w.cc == "store.steampowered.com" && w.kind == CcKind::Web && g.cc == "eldenring.exe" && g.kind == CcKind::App && w.cc != g.cc,
        _ => false,
    };
    out.check("web_and_app_cc_scopes_separated", separated, format!("{web:?} / {game:?}"));
    // L2 · L4: Shift+Tab opened the overlay over the game. An active overlay locks the screen (payment can live there), yet its close
    // control (tree) keeps a number, so the way back is spoken at once
    let monitor = PxRect::new(0, 0, 2560, 1440);
    let overlay = VisibleWindowEntry { info: WindowInfo { hwnd: 0x7777, pid: 7777, exe_path: None, exe_name: Some("GameOverlayUI.exe".into()), title: "Steam 오버레이".into() }, class_name: "SDL_app".into(), rect: monitor, ex_style: 0, display_affinity: WDA_NONE };
    let game_window = window(7000, "eldenring.exe", "ELDEN RING", monitor, 0);
    let verdict = assess_surfaces(&[overlay, game_window], monitor);
    let candidates = vec![
        region("overlay>close", Role::Button, "오버레이 닫기 (Shift+Tab)", (0.90, 0.02, 0.08, 0.04)),
        region("overlay>friends", Role::Link, "친구", (0.02, 0.02, 0.08, 0.04)),
        Region { source: Source::Vision, score: 0.6, ..region("ink:chat", Role::Text, "", (0.30, 0.30, 0.40, 0.40)) },
    ];
    let shield = evaluate_privacy(&PrivacyProbeInput { regions: &candidates, os_overlay_payment_detected: verdict.overlay_payment(), ..PrivacyProbeInput::default() });
    let kept = shield.redact(candidates);
    let (numbered, _) = StickyNumberer::new(StickyConfig::default()).update(kept, &HashMap::new(), MERGE_IOU, &cx("overlay", 0, 0));
    out.check(
        "overlay_locks_but_close_keeps_a_number",
        matches!(shield, PrivacyShield::FullLockdown(PrivacyTrigger::OverlayPaymentWindow)) && number_of(&numbered, "overlay>close").is_some() && number_of(&numbered, "ink:chat").is_none(),
        format!("{shield:?}, close #{:?}", number_of(&numbered, "overlay>close")),
    );
    // PM-P8: the overlay screen first seen: abstain
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W24-game-overlay"), "nav cold start");
    out.host("메모리 650 MiB 미만이면 백그라운드 재임베딩 100% 미룸 (CN2-75), 프레임 끊김 · OOM 0", "raon-zena zena-lexicon lexicon.rs");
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
        assert!(out.passed(), "{id}: {:#?}\n{:#?}", out.failures(), out.metrics);
        out
    }

    #[test]
    fn bn137_spoken_quote_number_locked_and_one_full_pass_in_the_storm() {
        assert_eq!(run("BN-137").metrics["slot_flicker_during_speech"], 0.0);
    }

    #[test]
    fn bn138_bounce_correction_exempt_and_one_click_last() {
        run("BN-138");
    }

    #[test]
    fn bn139_keypad_lockdown_frozen_and_purged() {
        run("BN-139");
    }

    #[test]
    fn bn140_tcode_course_survives_and_no_trait_leaves() {
        let o = run("BN-140");
        assert_eq!(o.metrics["quota_d_survival_rate"], 1.0);
        assert_eq!(o.metrics["trait_bytes_shipped"], 0.0);
    }

    #[test]
    fn bn141_time_grid_addresses_and_committed_send() {
        assert_eq!(run("BN-141").metrics["time_grid_address_accuracy"], 1.0);
    }

    #[test]
    fn bn142_value_note_and_struck_cells_apart_and_committed_comment() {
        assert_eq!(run("BN-142").metrics["value_note_cell_accuracy"], 1.0);
    }

    #[test]
    fn bn143_password_note_detected_and_placeholder_only() {
        run("BN-143");
    }

    #[test]
    fn bn144_web_and_app_scopes_and_overlay_close_number() {
        run("BN-144");
    }

    #[test]
    fn every_wave_r_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-137".."BN-145").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-r");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_r").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_r_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
