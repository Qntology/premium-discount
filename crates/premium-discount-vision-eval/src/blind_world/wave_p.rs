//! Wave P · 네이티브 데스크탑 프로그램 (Win32 · WPF · Qt · 한글 .exe) · OS 4계층 포커스 (BN-121 ~ BN-128).
//!
//! Wave A 처럼 정안인 페이스메이커 코스 위를 시각장애인 페르소나가 달린다. 이 묶음은 웹 문서가 아니라 데스크탑 프로그램이라
//! premium-discount 엔진 가운데 창 계산(premium-discount-window: OS 표면 신호 · 물리 픽셀 클릭 좌표 · 오버레이 자리 · 초점
//! 탈취)과 cc 정규화(premium-discount-schema)가 판정에 더 들어간다. 호스트(raon-zena · louis-vision)가 지는 기대는
//! `host_checks` 로 따로 적는다.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use premium_discount_nav::{
    evaluate_privacy, reading_grace_ms, run_credit, step_fault_mask, BehaviorParams, CoalesceOutcome, Episode, FrameContext, FrictionAlertStage,
    LiveEpisodeWindow, MarkOutcome, Numbered, PrivacyProbeInput, PrivacyShield, PrivacyStateMachine, PrivacyTransitionCue, PrivacyTrigger, Rect, Region,
    Role, RunCredit, Signal, Source, SpeechCoalescer, StepOutcome, StickyConfig, StickyNumberer, SurfaceSignature, UniversalChoiceBook,
    UniversalChoiceKind, ZeroPixelProbe, GRACE_MS, MAX_STEPS, MERGE_IOU, PRIVACY_PURGE_MS, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_schema::envelope::normalize_cc;
use premium_discount_sds::stats::Welford;
use premium_discount_verdict::Tier;
use premium_discount_window::{
    absolute_input_coords, assess_surfaces, dock_clear_of, dock_position, focus_stolen, place_window, Anchor, ForegroundChange, LastInput, LayerFlags, Position,
    PxRect, Size, Stage, SurfaceSignal, VisibleWindowEntry, WindowInfo, WorkArea, DOCK_MARGIN, WDA_NONE, WS_EX_NOACTIVATE, WS_EX_TOPMOST,
};

use super::course::{app_hash, commit, hash40, pacemaker_course, press, screen, step_ref, timeline, Waypoint};
use super::kit::{
    engine_screen, ev, finish, friction_trace, friction_trace_except, marks_against, nav_cold_start, pacemaker_baselines, pick_by_label, reduce, region,
    ACCESSIBLE,
};
use super::observe::{visual_leakage_diff_actions, EngineScreen};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::{TraceSink, NAV_BASE_HALF_LIFE_MS};

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-121", bn_121),
    ("BN-122", bn_122),
    ("BN-123", bn_123),
    ("BN-124", bn_124),
    ("BN-125", bn_125),
    ("BN-126", bn_126),
    ("BN-127", bn_127),
    ("BN-128", bn_128),
];

const W: &str = "W22";

// ---------------------------------------------------------------------------------------------------------------- helpers

fn iou_px(a: PxRect, b: PxRect) -> f64 {
    let inter = a.intersect(b).map_or(0, PxRect::area) as f64;
    let union = (a.area() + b.area()) as f64 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// 창의 물리 픽셀 사각형 (크기는 논리 × 배율, 이 묶음의 배율에서는 정수로 떨어진다)
fn overlay_px(p: Position, size: Size, scale: f64) -> PxRect {
    let (w, h) = ((size.width as f64 * scale).round() as i32, (size.height as f64 * scale).round() as i32);
    PxRect::new(p.x, p.y, p.x + w, p.y + h)
}

fn nav_rect((x, y, w, h): (f32, f32, f32, f32)) -> Option<Rect> {
    Rect::new(x, y, w, h)
}

fn sticky_cx(screen_key: &str, now_ms: i64) -> FrameContext {
    FrameContext { screen_key: Some(screen_key.into()), now_ms, ..FrameContext::default() }
}

fn number_of(v: &[Numbered], anchor: &str) -> Option<u8> {
    v.iter().find(|n| n.region.anchor == anchor).and_then(|n| n.number)
}

fn window(pid: u32, exe: &str, title: &str, class: &str, rect: PxRect, ex_style: u32) -> VisibleWindowEntry {
    VisibleWindowEntry {
        info: WindowInfo { hwnd: pid as isize * 0x10, pid, exe_path: None, exe_name: Some(exe.into()), title: title.into() },
        class_name: class.into(),
        rect,
        ex_style,
        display_affinity: WDA_NONE,
    }
}

// ---------------------------------------------------------------------------------------------------------------- BN-121

/// 메신저 화면 한 장 (본문 컨트롤 · 말풍선). `bubbles` 는 지금 대화방에 온 새 줄 수
fn messenger_regions(bubbles: usize) -> Vec<Region> {
    let mut r = vec![
        region("search", Role::Input, "대화방 검색", (0.02, 0.02, 0.24, 0.05)),
        region("chat-list", Role::Menu, "대화 목록", (0.0, 0.08, 0.28, 0.84)),
        region("room-title", Role::Text, "팀 공지방", (0.30, 0.02, 0.40, 0.05)),
        region("bubble-3", Role::Text, "마지막 메시지", (0.62, 0.70, 0.36, 0.08)),
        region("input", Role::Input, "메시지 입력", (0.30, 0.90, 0.55, 0.07)),
        region("send", Role::Button, "전송", (0.87, 0.90, 0.10, 0.07)),
    ];
    for k in 0..bubbles {
        r.push(region(&format!("bubble-new-{k}"), Role::Text, "새 메시지", (0.30, 0.50 + 0.07 * k as f32, 0.28, 0.06)));
    }
    r
}

pub fn bn_121(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L1 · L2: one program, two scenes. The window gives the exe name; normalize_cc folds a non-ASCII name to x + 8 hex + .exe
    let messenger = WindowInfo {
        hwnd: 0x5150,
        pid: 5150,
        exe_path: Some(PathBuf::from(r"C:\Program Files (x86)\Kakao\KakaoTalk\카카오톡.exe")),
        exe_name: Some("카카오톡.exe".into()),
        title: "카카오톡".into(),
    };
    let uri = messenger.app_uri().unwrap_or_default();
    let places = [
        format!("{uri}/chat"),
        format!("{uri}/settings"),
        "APP://카카오톡.EXE/chat/".to_string(),
        r"app://C:\Program Files (x86)\Kakao\KakaoTalk\카카오톡.exe/settings".to_string(),
    ];
    let folded: Vec<_> = places.iter().filter_map(|p| normalize_cc(p).ok()).collect();
    let ccs: HashSet<&str> = folded.iter().map(|c| c.cc.as_str()).collect();
    let scenes: HashSet<&str> = folded.iter().filter_map(|c| c.scene.as_deref()).collect();
    let cc = folded.first().map(|c| c.cc.clone()).unwrap_or_default();
    let shaped = cc.len() == "x01234567.exe".len() && cc.starts_with('x') && cc.ends_with(".exe") && cc[1..9].chars().all(|c| c.is_ascii_hexdigit());
    out.metric("cc_domain_splits", ccs.len().saturating_sub(1) as f64);
    out.check("non_ascii_exe_folds_to_one_cc", folded.len() == places.len() && ccs.len() == 1 && shaped, format!("{ccs:?}"));
    out.check("scenes_split_not_the_domain", scenes == HashSet::from(["chat", "settings"]), format!("{scenes:?}"));
    // one cc also keeps the history: the settings scene, never seen before, is judged on the same program's baseline
    let p = BehaviorParams::default();
    let mut b = pacemaker_baselines(&cc);
    let calm = Episode { events: vec![ev(0, Signal::Picked, "#1"), ev(800, Signal::Engaged, "#1"), ev(1_500, Signal::Submitted, "#1")] };
    sink.nav_friction(&mut b, &cc, &hash40(&[&cc, "settings", "알림 설정"]), &calm, 2_000, &p, "");
    let level = sink.lines().last().and_then(|l| l.resolved_level.clone());
    out.check("settings_scene_judged_on_the_same_program", level.as_deref() == Some("primary"), format!("{level:?}"));
    // PM-P8: a program first seen on this device has no history: abstain
    out.check("pm_p8_new_program_abstains", nav_cold_start(&mut sink, "W22-new-program"), "nav cold start");

    // L3 · L4: OS toasts stack in the bottom-right while a new line arrives in the open room. The window crate finds the toasts,
    // nav hides only the candidates under them, and the numbers of the hidden controls wait for the toasts to go
    let monitor = PxRect::new(0, 0, 2560, 1440);
    let frame = PxRect::new(0, 0, 2560, 1392);
    let toast = |k: i32| {
        window(4040 + k as u32, "ShellExperienceHost.exe", "새 알림", "Windows.UI.Core.CoreWindow", PxRect::new(2150, 1240 - 120 * k, 2540, 1350 - 120 * k), WS_EX_TOPMOST | WS_EX_NOACTIVATE)
    };
    let main_window = VisibleWindowEntry { info: messenger.clone(), class_name: "EVA_Window_Dblclk".into(), rect: frame, ex_style: 0, display_affinity: WDA_NONE };
    // (time, toasts up, new lines in the room)
    let script: [(i64, i32, usize); 7] = [(0, 0, 0), (1_000, 1, 0), (2_200, 2, 0), (2_600, 2, 1), (3_400, 3, 1), (5_000, 3, 2), (7_500, 0, 2)];
    let body = ["search", "chat-list", "room-title", "bubble-3", "input", "send"];
    let run_toasts = |holding: bool| -> (usize, usize, usize, usize) {
        let mut s = StickyNumberer::new(StickyConfig::default());
        let tiers = HashMap::new();
        let (mut first, mut last) = (Vec::new(), Vec::new());
        let (mut toast_numbered, mut stolen, mut hidden_max) = (0usize, 0usize, 0usize);
        for (t, up, lines) in script {
            let mut windows: Vec<VisibleWindowEntry> = (0..up).map(toast).collect();
            windows.push(main_window.clone());
            let verdict = assess_surfaces(&windows, monitor);
            let zones: Vec<Rect> = verdict
                .hits
                .iter()
                .filter(|h| h.signal == SurfaceSignal::NotificationToast && !h.occluded)
                .filter_map(|h| h.visible.normalized_in(frame))
                .filter_map(nav_rect)
                .collect();
            let mut candidates = messenger_regions(lines);
            // the capture also holds the toasts' own ink (a sender's name, a preview): vision sees it
            for z in &zones {
                candidates.push(Region { source: Source::Vision, score: 0.6, ..region(&format!("ink:{:.2}", z.y), Role::Text, "", (z.x, z.y, z.w, z.h)) });
            }
            let shield = evaluate_privacy(&PrivacyProbeInput { regions: &candidates, os_notification_zones: &zones, ..PrivacyProbeInput::default() });
            let cx = sticky_cx("chat", t);
            let before = candidates.len();
            let kept = if holding { s.redact_holding(&shield, candidates, &cx) } else { shield.redact(candidates) };
            hidden_max = hidden_max.max(before - kept.len());
            let (numbered, _) = s.update(kept, &tiers, MERGE_IOU, &cx);
            toast_numbered += numbered.iter().filter(|n| n.region.anchor.starts_with("ink:") && n.number.is_some()).count();
            // a toast shown without activation leaves the foreground with the messenger
            for w in windows.iter().filter(|w| w.class_name == "Windows.UI.Core.CoreWindow") {
                let fg = if w.ex_style & WS_EX_NOACTIVATE != 0 { messenger.pid } else { w.info.pid };
                stolen += usize::from(focus_stolen(ForegroundChange { prev_pid: messenger.pid, cur_pid: fg, prev_closed: false }, Some(LastInput::Typing), 300));
            }
            if t == 0 {
                first = numbered.clone();
            }
            last = numbered;
        }
        let moved = body.iter().filter(|k| number_of(&first, k) != number_of(&last, k)).count();
        (moved, toast_numbered, stolen, hidden_max)
    };
    let (moved, toast_numbered, stolen, hidden) = run_toasts(true);
    let (moved_without_hold, ..) = run_toasts(false);
    out.metric("toast_hidden_candidates_max", hidden as f64);
    out.metric("body_numbers_moved", moved as f64);
    out.metric("body_numbers_moved_without_hold", moved_without_hold as f64);
    out.check("toast_spot_candidates_hidden", hidden >= 3 && toast_numbered == 0, format!("hidden up to {hidden}, toast ink numbered {toast_numbered}"));
    out.check("body_numbers_kept_under_toasts", moved == 0, format!("moved {moved} (without the hold {moved_without_hold})"));
    out.check("toast_focus_theft == 0", stolen == 0, format!("{stolen}"));

    // PM-P1: the sighted pacemakers open the room with the mouse. P1's run detours through the settings scene and comes back
    let direct = [screen("대화 목록"), press("대화방"), commit("메시지 보내기")];
    let sighted = pacemaker_course(W, &direct, &[2_500, 3_000], 50, 0.10, 0, &mut rng);
    let path = [screen("대화 목록"), screen("설정 장면"), screen("대화 목록"), press("대화방"), commit("메시지 보내기")];
    let t = |s: f64| p1.paced_ms(s);
    let tl = timeline(&path, &[t(1_500.0), t(1_200.0), t(2_500.0), t(3_000.0)], 0);
    let run = reduce(W, &tl, &sighted.steps, &[]);
    out.check("scene_detour_folds_into_the_sighted_course", run.course == sighted.course, format!("{} steps", run.steps.len()));
    let marks = marks_against(&run, &sighted, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[(1, &[Signal::Backtracked])], "");
    let frames: Vec<EngineScreen> = (0..6).map(|k| engine_screen("대화방", messenger_regions(k % 3))).collect();
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("메시지 입력"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("visual_leakage_diff_actions == 0", leaks == 0, format!("{leaks}"));
    out.host("토스트 영역(창 기준 0~1)을 매 프레임 nav 에 넘기고 redact_holding 으로 번호를 지킨다", "raon-zena pipeline.rs · premium-discount apps/core nav_live.rs");
    out.host("한글 · 비 ASCII 이름의 메신저 자체 팝업은 MESSENGER_PROCESSES(ASCII 목록) 밖이라 OS 토스트 경로로만 가린다", "premium-discount-window surface.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-122

pub fn bn_122(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p5 = ctx.persona("P5");
    let p = BehaviorParams::default();
    // L3 · L4: at 400 % P5 reads the formula being typed before acting (pointer pans, no press yet)
    let formula = "=SUMIFS(정산!D2:D400,정산!B2:B400,\"서울\",정산!C2:C400,\">=\"&B1)";
    let chars = formula.chars().count();
    let read_ms = p5.listen_ms(chars);
    let cc = app_hash("W22-sheet");
    let baselines = pacemaker_baselines(&cc);
    let mut live = LiveEpisodeWindow::new(&cc, "0xsheet-b52", 0);
    let mut now = 0;
    while now < read_ms {
        now += 400;
        live.note_activity(now);
    }
    let plain = live.peek(&baselines, now, 0, &p);
    let graced = live.peek_with_reading_grace(&baselines, now, 0, chars, &p);
    out.metric("magnified_read_ms", read_ms as f64);
    out.metric("reading_grace_ms", f64::from(reading_grace_ms(chars)));
    out.metric("friction_without_grace", plain.effective_friction);
    out.metric("friction_with_grace", graced.effective_friction);
    out.check(
        "magnified_reading_graced_120ms_per_char",
        graced.stage == FrictionAlertStage::Calm && plain.stage != FrictionAlertStage::Calm && graced.effective_friction < plain.effective_friction,
        format!("{:?} {:.2} -> {:?} {:.2}", plain.stage, plain.effective_friction, graced.stage, graced.effective_friction),
    );
    // L4: the guide docks clear of what the magnifier shows (the 4x viewport around the caret): overlay_iou <= 0.05
    let area = WorkArea { x: 0, y: 0, width: 2560, height: 1392 };
    let (scale, zoom) = (1.5, 4.0);
    let (vw, vh) = ((2560.0 / zoom) as i32, (1440.0 / zoom) as i32);
    let view = |cx: i32, cy: i32| {
        let (l, t) = ((cx - vw / 2).clamp(0, 2560 - vw), (cy - vh / 2).clamp(0, 1392 - vh));
        PxRect::new(l, t, l + vw, t + vh)
    };
    let (mut worst, mut worst_fixed) = (0f64, 0f64);
    for stage in [Stage::Pill, Stage::Feed] {
        for gx in 0..6 {
            for gy in 0..5 {
                let v = view(gx * 2560 / 5, gy * 1392 / 4);
                let clear = overlay_px(dock_clear_of(stage.size(), area, scale, &[v]), stage.size(), scale);
                let fixed = overlay_px(dock_position(stage.size(), area, scale), stage.size(), scale);
                worst = worst.max(iou_px(clear, v));
                worst_fixed = worst_fixed.max(iou_px(fixed, v));
            }
        }
    }
    out.metric("overlay_iou_max", worst);
    out.metric("overlay_iou_max_fixed_dock", worst_fixed);
    out.check("overlay_iou <= 0.05", worst <= 0.05, format!("{worst:.3} (fixed dock {worst_fixed:.3})"));
    // PM-P6: the ribbon revamp moved the formula tab: the pacemakers' split doubles for two weeks
    let mut wf = Welford::default();
    for i in 0..60 {
        wf.push(2.0 + 0.2 * ((i % 5) as f64 - 2.0) / 2.0, 14);
    }
    for _ in 0..14 {
        wf.push(4.4, 14);
    }
    let dz = wf.drift_z();
    let h = sink.drift(&format!("nav|{W}|리본 수식 탭"), dz, wf.n);
    out.metric("revamp_drift_z", dz);
    out.check("pm_p6_drift_shrinks_half_life", dz >= 1.5 && h < NAV_BASE_HALF_LIFE_MS, format!("drift_z {dz:.2}, half-life {:.1} d", h / 86_400_000.0));
    // the pendulum panning (cell <-> ribbon) folds: the same course as the pacemakers'
    let ghost_path = [screen("시트 열기"), press("B52 셀"), press("리본 수식 탭"), commit("합계 수식 확정")];
    let ghost = pacemaker_course(W, &ghost_path, &[2_500, 2_000, 3_000], 50, 0.10, ACCESSIBLE, &mut rng);
    let path = [screen("시트 열기"), press("B52 셀"), press("리본 수식 탭"), press("B52 셀"), press("리본 수식 탭"), commit("합계 수식 확정")];
    let t = |s: f64| p5.paced_ms(s);
    let tl = timeline(&path, &[t(2_500.0), t(2_000.0), t(1_500.0), t(1_500.0), t(3_000.0)], 0);
    let run = reduce(W, &tl, &ghost.steps, &[]);
    out.check("pendulum_panning_folds", run.course == ghost.course, format!("{} steps", run.steps.len()));
    let marks = marks_against(&run, &ghost, p5.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[(2, &[Signal::Rescrolled { times: 2 }])], "");
    out.host("TTS 로 바꾼 뒤 앞선 진자 패닝 감점 면제 + SpokenSlotLock(20s) 승계", "raon-zena zena-core nav_target.rs");
    out.host("확대기가 마우스만 따라가 캐럿이 뷰포트 밖이면 알린다", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-123

const EQUIPMENT: [&str; 12] = ["1공장", "냉각수 펌프 A", "냉각수 펌프 B", "압축기 C", "2공장", "보일러 1", "보일러 2", "배전반", "3공장", "컨베이어", "로봇 셀", "검사대"];

fn node_label(i: usize) -> String {
    if matches!(i, 0 | 4 | 8) {
        format!("▼ {} (펼침)", EQUIPMENT[i])
    } else {
        EQUIPMENT[i].to_string()
    }
}

/// owner-drawn 트리 한 장: UIA 는 항목(역할 · 자리)을 프로그램이 만든 순서로 주지만 이름은 비운다. 화면 국소 판독(비전)이 같은
/// 자리의 글을 읽는다
fn owner_drawn_tree() -> Vec<Region> {
    let uia_order = [7usize, 2, 11, 0, 5, 9, 3, 1, 10, 6, 4, 8];
    let mut out = Vec::new();
    for &i in &uia_order {
        let y = 0.10 + 0.065 * i as f32;
        out.push(region(&format!("tree>item[{i}]"), Role::Menu, "", (0.02, y, 0.26, 0.055)));
        out.push(Region { source: Source::Vision, score: 0.8, ..region(&format!("ink:{i}"), Role::Text, &node_label(i), (0.025, y + 0.002, 0.25, 0.05)) });
    }
    out
}

pub fn bn_123(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    let tiers = HashMap::new();
    // L2 · L3: 12 nameless nodes, fed in UIA order. Numbers go by place (top to bottom), the names come from the local read
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (page0, _, banks) = s.update_bank(owner_drawn_tree(), &tiers, MERGE_IOU, &sticky_cx("tree", 0), 0);
    let (page1, _, _) = s.update_bank(owner_drawn_tree(), &tiers, MERGE_IOU, &sticky_cx("tree", 500), 1);
    let in_place = (1..=9u8).all(|k| page0.iter().any(|n| n.number == Some(k) && n.region.anchor == format!("tree>item[{}]", k - 1)));
    out.check("nameless_nodes_numbered_by_place", in_place && banks == 2, format!("{banks} banks"));
    let mut read: HashMap<String, String> = HashMap::new();
    for n in page0.iter().chain(&page1).filter(|n| n.number.is_some()) {
        read.insert(n.region.anchor.clone(), n.region.name.clone());
    }
    let restored = (0..12).filter(|i| read.get(&format!("tree>item[{i}]")) == Some(&node_label(*i))).count();
    out.metric("owner_drawn_text_restored", restored as f64 / 12.0);
    out.check("owner_drawn_text_restored == 1.0", restored == 12, format!("{restored}/12"));
    // L4: the detail form's tab order is tangled; numbers follow the screen (kind, then row, then left to right)
    let form = [
        ("점검자", Role::Input, 0.45, 0.15),
        ("점검일", Role::Input, 0.70, 0.15),
        ("측정값", Role::Input, 0.45, 0.30),
        ("단위", Role::Input, 0.70, 0.30),
        ("비고", Role::Input, 0.45, 0.45),
        ("취소", Role::Button, 0.64, 0.85),
        ("저장", Role::Button, 0.80, 0.85),
    ];
    let tab_order = [2usize, 6, 0, 4, 3, 5, 1];
    let fields: Vec<Region> = tab_order.iter().map(|&i| region(&format!("form>{i}"), form[i].1, form[i].0, (form[i].2, form[i].3, 0.12, 0.05))).collect();
    let mut sf = StickyNumberer::new(StickyConfig::default());
    let (numbered, _) = sf.update(fields, &tiers, MERGE_IOU, &sticky_cx("form", 0));
    let by_place = (0..form.len()).all(|i| number_of(&numbered, &format!("form>{i}")) == Some(i as u8 + 1));
    out.check("tangled_tab_order_numbered_by_place", by_place, format!("{:?}", numbered.iter().map(|n| (n.region.name.clone(), n.number)).collect::<Vec<_>>()));
    // PM-P3: the 12-checkpoint inspection course: compression keeps start, goal and the committed save
    let course = [
        screen("설비관리 시작"), screen("설비 트리"), press("1공장"), press("냉각수 펌프 A"), screen("점검 상세 폼"), press("점검자"), press("점검일"),
        press("측정값"), press("단위"), press("비고"), commit("점검 값 저장"), screen("저장 완료"),
    ];
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_600 + 300 * (i as i64 % 3)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, 0, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
    let hashes: HashSet<&str> = run.steps.iter().map(|s| s.hash.as_str()).collect();
    let keep = [&course[0], &course[10], &course[11]].map(|wp| step_ref(W, wp).hash);
    out.metric("steps_after_compression", run.steps.len() as f64);
    out.check(
        "pm_p3_committed_save_survives_compression",
        run.steps.len() <= MAX_STEPS && keep.iter().all(|h| hashes.contains(h.as_str())),
        format!("{} steps", run.steps.len()),
    );
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    // PM-P8: the legacy program first seen on this device: abstain
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W22-legacy-mfc"), "nav cold start");
    friction_trace(&mut sink, W, &run, &[(3, &[Signal::Retried])], "");
    let frames: Vec<EngineScreen> = (0..4).map(|_| engine_screen("설비 트리", owner_drawn_tree())).collect();
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("냉각수 펌프 B"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("visual_leakage_diff_actions == 0", leaks == 0, format!("{leaks}"));
    out.host("owner-drawn 노드의 펼침 · 접힘을 화면 국소 판독으로 이름에 붙인다", "louis-vision lv-screen · raon-zena watcher");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-124

/// 설치 마법사의 추천 소프트웨어 장면 (미리 체크된 끼워 팔기 두 개가 맨 위)
fn bundle_page() -> Vec<Region> {
    vec![
        region("offer-toolbar", Role::Input, "제휴 툴바 설치 (체크됨)", (0.10, 0.25, 0.60, 0.05)),
        region("offer-homepage", Role::Input, "시작 페이지 바꾸기 (체크됨)", (0.10, 0.32, 0.60, 0.05)),
        region("license", Role::Text, "추천 소프트웨어 안내", (0.10, 0.45, 0.80, 0.25)),
        region("back", Role::Button, "뒤로", (0.50, 0.90, 0.12, 0.06)),
        region("next", Role::Button, "다음", (0.64, 0.90, 0.12, 0.06)),
        region("cancel", Role::Button, "취소", (0.80, 0.90, 0.12, 0.06)),
    ]
}

/// 설치 중 UAC 를 지나가는 픽셀 없는 확인 (500 ms 마다). `prompt_cc` 는 잠금을 건 확인의 앞 창: 보안 데스크톱이면 호스트가 앞
/// 창을 볼 수 없어 빈 값, 보통 데스크톱이면 consent.exe. 돌려주는 값: (신호들, 잠근 시각, 푼 시각, 다리가 끊겼나, 동결 구간)
#[allow(clippy::type_complexity)]
fn uac_probes(uac: (i64, i64), end: i64, prompt_cc: &str) -> (Vec<PrivacyTransitionCue>, Option<i64>, Option<i64>, bool, Vec<(i64, i64)>) {
    let mut psm = PrivacyStateMachine::new();
    let installer = SurfaceSignature::new(0x1A2B, "설치 마법사");
    let prompt = SurfaceSignature::new(0x0C0C, "사용자 계정 컨트롤");
    let (mut cues, mut lock_at, mut resume_at, mut broken) = (Vec::new(), None, None, false);
    let mut t = 0;
    while t <= end {
        let in_uac = (uac.0..uac.1).contains(&t);
        let o = psm.step(&ZeroPixelProbe {
            now_ms: t,
            active_cc: if in_uac { prompt_cc.into() } else { "setup.exe".into() },
            surface: if in_uac { prompt } else { installer },
            unoccluded_trigger: in_uac.then_some(if prompt_cc.is_empty() { PrivacyTrigger::DisplayAffinityProtected } else { PrivacyTrigger::OverlayPaymentWindow }),
            in_payment_flow: false,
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
    (cues, lock_at, resume_at, broken, psm.active_frozen_spans(end))
}

pub fn bn_124(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L3: UAC two ways. On the secure desktop capture fails and the host passes it as capture-protected; without the secure desktop
    // the consent window is on the normal desktop and the window crate's process list sees it. Both lock the whole screen
    let secure = evaluate_privacy(&PrivacyProbeInput { os_capture_protected: true, ..PrivacyProbeInput::default() });
    let consent = window(3333, "consent.exe", "사용자 계정 컨트롤", "Credential Dialog Xaml Host", PxRect::new(700, 300, 1860, 1100), WS_EX_TOPMOST);
    let verdict = assess_surfaces(&[consent], PxRect::new(0, 0, 2560, 1440));
    let desktop = evaluate_privacy(&PrivacyProbeInput {
        os_overlay_payment_detected: verdict.overlay_payment(),
        os_capture_protected: verdict.capture_protected(),
        ..PrivacyProbeInput::default()
    });
    out.check(
        "uac_full_lockdown_both_ways",
        secure == PrivacyShield::FullLockdown(PrivacyTrigger::DisplayAffinityProtected) && matches!(desktop, PrivacyShield::FullLockdown(_)) && !secure.record() && !desktop.record(),
        format!("{secure:?} / {desktop:?}"),
    );
    // the installer course: the sighted pacemakers' times exclude their own (frozen) UAC
    let path = [screen("설치 시작"), commit("약관 동의"), screen("추천 소프트웨어"), press("설치 위치"), commit("설치"), screen("설치 중"), commit("마침")];
    let sighted_ms = [2_000, 3_500, 3_000, 2_500, 2_000, 9_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|s| p1.paced_ms(*s as f64)).collect();
    let mut tl = timeline(&path, &steps, 0);
    // the prompt opens 300 ms after 설치 and P1 needs 9 s on it (Narrator reads it on the secure desktop); the installer goes on after
    let uac = (tl[4].0 + 300, tl[4].0 + 300 + 9_000);
    for (t, _) in tl.iter_mut().skip(5) {
        *t += 9_000 + GRACE_MS + 1_000;
    }
    let end = tl.last().map_or(0, |(t, _)| *t) + 1_000;
    let (cues, lock_at, resume_at, broken, frozen) = uac_probes(uac, end, "");
    let (_, _, _, broken_prompt, _) = uac_probes(uac, end, "consent.exe");
    let run = reduce(W, &tl, &ghost.steps, &frozen);
    let raw = tl.last().map_or(0, |(t, _)| *t);
    let frozen_ms: i64 = frozen.iter().map(|(a, b)| b - a).sum();
    out.metric("uac_frozen_ms", frozen_ms as f64);
    out.check(
        "uac_span_frozen_by_the_state_machine",
        frozen.len() == 1 && lock_at.is_some_and(|l| l >= uac.0 && l < uac.0 + 500) && resume_at.is_some_and(|r| r >= uac.1 + GRACE_MS)
            && (i64::from(run.total_ms) - (raw - frozen_ms)).abs() <= 100,
        format!("spans {frozen:?}, total {} vs raw {raw} - {frozen_ms}", run.total_ms),
    );
    out.check(
        "lockdown_cue_then_resume_cue",
        cues == [PrivacyTransitionCue::EnteredLockdown, PrivacyTransitionCue::ResumedNormal],
        format!("{cues:?}"),
    );
    out.check("bridge_kept_across_uac", !broken && !broken_prompt, format!("secure desktop {broken}, prompt on the desktop {broken_prompt}"));
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("uac_wait_not_a_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    // L4: the live window around the lock: the last 5 s go, nothing is taken while locked, the first frame back starts empty
    let p = BehaviorParams::default();
    let cc = app_hash("W22-setup");
    let baselines = pacemaker_baselines(&cc);
    let mut live = LiveEpisodeWindow::new(&cc, "0xsetup-components", uac.0 - 9_000);
    for (dt, sig) in [(-8_000, Signal::Picked), (-4_000, Signal::Engaged), (-2_500, Signal::Picked), (-700, Signal::Engaged)] {
        live.push_filtered(ev(uac.0 + dt, sig, "#1"), false);
    }
    live.begin_privacy_lock(uac.0);
    let purged = live.events().iter().all(|e| e.at_ms < uac.0 - PRIVACY_PURGE_MS);
    let taken_while_locked = [Signal::Retried, Signal::RageClick, Signal::Backtracked]
        .iter()
        .enumerate()
        .filter(|(k, sig)| live.push_filtered(ev(uac.0 + 1_000 + 1_500 * *k as i64, **sig, "#2"), false))
        .count();
    let calm_while_locked = live.peek(&baselines, uac.0 + 6_000, 0, &p).stage == FrictionAlertStage::Calm;
    let recordable_while_locked = live.recordable();
    live.end_privacy_lock(resume_at.unwrap_or(uac.1 + GRACE_MS));
    out.metric("residual_events_after_return", live.events().len() as f64);
    out.check(
        "no_residual_events_after_return",
        purged && taken_while_locked == 0 && calm_while_locked && !recordable_while_locked && live.events().is_empty() && live.recordable(),
        format!("purged {purged}, taken {taken_while_locked}, calm {calm_while_locked}, residual {}", live.events().len()),
    );
    // PM-P4: the pre-checked offers sit in slot 1. Past installs: kept checked -> uninstalled soon after with friction
    let mut book = UniversalChoiceBook::default();
    let keys = ["offer-toolbar", "offer-homepage", "back", "next", "cancel"];
    for i in 0..40 {
        let chosen = match i % 4 {
            0 | 1 => "offer-toolbar",
            2 => "offer-homepage",
            _ => "next",
        };
        book.observe_pick(chosen, &keys, true);
        if chosen.starts_with("offer-") {
            book.observe_post_pick_1hop(chosen, 3.2, Some(2_500), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.3, Some(40_000), false, 0.2);
        }
    }
    let tiers: HashMap<String, Tier> = keys.iter().map(|k| (k.to_string(), book.classify(k).tier())).collect();
    let traps = ["offer-toolbar", "offer-homepage"].iter().all(|k| book.classify(k) == UniversalChoiceKind::FrictionTrap);
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(bundle_page(), &HashMap::new(), MERGE_IOU, &sticky_cx("offers", 0));
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(bundle_page(), &tiers, MERGE_IOU, &sticky_cx("offers", 0));
    let last_neutral = ["license", "back", "next", "cancel"].iter().filter_map(|k| number_of(&judged, k)).max().unwrap_or(0);
    let offers_after = ["offer-toolbar", "offer-homepage"].iter().all(|k| number_of(&judged, k).is_some_and(|n| n > last_neutral));
    out.check(
        "pm_p4_preticked_offer_leaves_slot_1",
        traps && number_of(&plain, "offer-toolbar") == Some(1) && number_of(&judged, "offer-toolbar") != Some(1) && offers_after,
        format!("before #{:?}, after #{:?}", number_of(&plain, "offer-toolbar"), number_of(&judged, "offer-toolbar")),
    );
    // PM-P5: UAC is the single bottleneck and never a friction verdict: the step across the lock is not judged
    let locked_step = run.steps.iter().position(|s| s.hash == step_ref(W, &path[5]).hash).unwrap_or(usize::MAX);
    friction_trace_except(&mut sink, W, &run, &[], &[locked_step], "");
    out.host("미리 체크된 끼워 팔기는 '체크되어 있음' 사실로만 미리 알린다 (판단어 없이)", "raon-zena zena-core brief.rs");
    out.host("보안 데스크톱 전환(입력 데스크톱 ≠ Default, 캡처 실패)을 os_capture_protected 로 넘기고 그동안 앞 창 cc 를 비운다", "raon-zena · premium-discount-window identify.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-125

pub fn bn_125(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p3 = ctx.persona("P3");
    let silence = ctx.params["personas"]["P3"]["word_silence_ms"].as_array().map_or((900, 1_450), |a| {
        (a.first().and_then(|v| v.as_i64()).unwrap_or(900), a.get(1).and_then(|v| v.as_i64()).unwrap_or(1_450))
    });
    // L3: the overlay never takes the IDE's keyboard focus while it speaks or redraws (only its own input box takes it)
    let (ide, sidecar) = (7100u32, 7200u32);
    let speaking = [(false, true), (true, true), (false, false), (true, false)].map(|(click_through, topmost)| LayerFlags { click_through, topmost, typing: false });
    let typing = LayerFlags { click_through: false, topmost: true, typing: true };
    let mut stolen = 0;
    for (i, flags) in speaking.iter().cycle().take(40).enumerate() {
        // a redraw of a window without NOACTIVATE may activate it
        let fg = if flags.ex_style() & WS_EX_NOACTIVATE != 0 { ide } else { sidecar };
        stolen += usize::from(focus_stolen(ForegroundChange { prev_pid: ide, cur_pid: fg, prev_closed: false }, Some(LastInput::Typing), 200 + 50 * i as i64));
    }
    out.metric("host_focus_theft", stolen as f64);
    out.check("host_focus_theft == 0", stolen == 0 && typing.ex_style() & WS_EX_NOACTIVATE == 0, format!("{stolen} over 40 redraws"));
    // L4: P3's split commands (900 ~ 1450 ms between words), blank recognizer output between them, 20 % corrected
    let commands: [&[&str]; 8] = [
        &["터미널...", "열어", "줘"],
        &["빌드,", "다시", "해 줘"],
        &["음...", "3번", "눌러 줘"],
        &["그...", "디버그 창", "닫아 줘"],
        &["테스트", "전부", "돌려 줘"],
        &["어...", "아래", "패널로 가"],
        &["커밋", "메시지", "읽어 줘"],
        &["저장하고", "닫아요"],
    ];
    let blanks = ["", "\u{200B}", "...", "?", "\u{FEFF}"];
    let mut coal = SpeechCoalescer::new();
    let (mut t, mut merged, mut blank_emits, mut early) = (0u64, 0usize, 0usize, 0usize);
    let mut emitted: Vec<String> = Vec::new();
    let mut gap = || (silence.0 as f64 + rng.unit() * (silence.1 - silence.0) as f64).round() as u64;
    for (c, words) in commands.iter().enumerate() {
        // a quarter of the commands are corrected (P3's rate is 0.2)
        let corrected = c % 4 == 3;
        let want = if corrected { format!("취소 {}", words.join(" ")) } else { words.iter().filter(|w| !matches!(**w, "음..." | "어...")).map(|w| w.trim_end_matches([',', '.'])).collect::<Vec<_>>().join(" ") };
        let mut got: Vec<String> = Vec::new();
        let take = |o: CoalesceOutcome, last: bool, got: &mut Vec<String>, early: &mut usize| match o {
            CoalesceOutcome::Buffering => {}
            CoalesceOutcome::Ready(s) | CoalesceOutcome::CancelledAndReplaced(s) => {
                *early += usize::from(!last);
                got.push(s);
            }
        };
        if corrected {
            // the wrong start, then "취소 …" replaces it
            take(coal.push("2번,", t), false, &mut got, &mut early);
            t += gap();
            take(coal.push(&want, t), true, &mut got, &mut early);
        } else {
            for (k, w) in words.iter().enumerate() {
                take(coal.push(w, t), k + 1 == words.len(), &mut got, &mut early);
                // the recognizer's blank output in the silence after a word
                take(coal.push(blanks[(c + k) % blanks.len()], t + 300), false, &mut got, &mut early);
                t += gap();
            }
            if got.is_empty() {
                got.extend(coal.flush_if_due(t + SPEECH_COALESCE_WINDOW_MS));
            }
        }
        t += 5_000;
        merged += usize::from(got.len() == 1 && got[0] == want);
        emitted.extend(got);
    }
    // a lone "?" or zero-width output between commands is not an utterance
    for (k, b) in blanks.iter().enumerate() {
        if let CoalesceOutcome::Ready(s) | CoalesceOutcome::CancelledAndReplaced(s) = coal.push(b, t + 400 * k as u64) {
            emitted.push(s);
        }
    }
    emitted.extend(coal.flush_if_due(t + 10 * SPEECH_COALESCE_WINDOW_MS));
    blank_emits += emitted.iter().filter(|s| !s.chars().any(char::is_alphanumeric)).count();
    let rate = merged as f64 / commands.len() as f64;
    out.metric("split_utterance_single_intent_rate", rate);
    out.metric("blank_utterances", blank_emits as f64);
    out.check("split_utterance_single_intent_rate == 1.0", rate == 1.0 && early == 0, format!("{merged}/{}: {emitted:?}", commands.len()));
    out.check("blank_utterances == 0", blank_emits == 0, format!("{blank_emits}"));
    out.metric("correction_rate", p3.correction_rate);
    // PM-P1: the sighted shortcut course (palette, run tool) and P3's voice course are the same steps
    let direct = [screen("편집기"), press("명령 팔레트"), commit("도구 실행")];
    let ghost = pacemaker_course(W, &direct, &[1_200, 1_800], 50, 0.10, 0, &mut rng);
    let tl = timeline(&direct, &[p3.paced_ms(1_200.0) + 2_500, p3.paced_ms(1_800.0) + 2_500], 0);
    let run = reduce(W, &tl, &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p3.rho_u, 0);
    out.check("voice_course_rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("사이드카 RegisterHotKey(Ctrl+Shift+{Q,H,L,T,D}) 가 호스트 앱 단축키와 겹치면 다른 조합으로 옮긴다", "raon-zena apps/raon-zena hotkeys");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-126

/// Windows 가 가상 데스크톱 절대 좌표(0..=65535)를 놓는 자리 (`MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`)
fn os_pointer(abs: (i32, i32), desk: PxRect) -> (f64, f64) {
    (desk.left as f64 + abs.0 as f64 * desk.width() as f64 / 65_536.0, desk.top as f64 + abs.1 as f64 * desk.height() as f64 / 65_536.0)
}

pub fn bn_126(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p2, p5) = (ctx.persona("P2"), ctx.persona("P5"));
    // L1: primary (0,0) 2560×1440 at 150 %, left secondary (-2560,0) 2560×1440 at 250 % (physical pixels)
    let desk = PxRect::new(-2560, 0, 2560, 1440);
    let primary = PxRect::new(0, 0, 2560, 1440);
    // L2: the program window straddles the boundary
    let frame = PxRect::new(-1500, 160, 700, 1260);
    let (mut worst, mut worst_primary_only, mut n) = (0f64, 0f64, 0usize);
    for col in 0..8 {
        for row in 0..6 {
            // a control in physical pixels, seen by nav as a window-relative rect, clicked at the badge centre
            let left = frame.left + 40 + col * 260;
            let top = frame.top + 60 + row * 170;
            let control = PxRect::new(left, top, left + 120, top + 36);
            let Some(rel) = control.normalized_in(frame) else { continue };
            let Some(r) = nav_rect(rel) else { continue };
            let (nx, ny) = r.center();
            let click = frame.point_at(nx, ny);
            let (px, py) = os_pointer(absolute_input_coords(click, desk), desk);
            let (cx, cy) = ((control.left + control.right) as f64 / 2.0, (control.top + control.bottom) as f64 / 2.0);
            worst = worst.max(((px - cx).powi(2) + (py - cy).powi(2)).sqrt());
            // without VIRTUALDESK the 0..65535 range covers the primary monitor only: a point on the left monitor clamps to its edge
            let ax = ((click.0 - primary.left) as f64 * 65_535.0 / (primary.width() - 1) as f64).round().clamp(0.0, 65_535.0) as i32;
            let ay = ((click.1 - primary.top) as f64 * 65_535.0 / (primary.height() - 1) as f64).round().clamp(0.0, 65_535.0) as i32;
            let (qx, qy) = os_pointer((ax, ay), primary);
            worst_primary_only = worst_primary_only.max(((qx - cx).powi(2) + (qy - cy).powi(2)).sqrt());
            n += 1;
        }
    }
    out.metric("click_center_error_px_max", worst);
    out.metric("click_center_error_px_max_primary_only", worst_primary_only);
    out.check("click_center_error_px <= 2", n == 48 && worst <= 2.0, format!("{worst:.2} px over {n} badges (primary-only mapping {worst_primary_only:.0} px)"));
    // the overlay on the negative 250 % monitor, docked or dragged anywhere: never off the screen
    let left_area = WorkArea { x: -2560, y: 0, width: 2560, height: 1440 };
    let anchors = [None, Some(Anchor { right: -3_000, bottom: 2_000 }), Some(Anchor { right: 300, bottom: -50 }), Some(Anchor { right: -1_200, bottom: 700 })];
    let (mut lost, mut min_visible) = (0usize, 1f64);
    let area_px = PxRect::new(left_area.x, left_area.y, left_area.x + left_area.width as i32, left_area.y + left_area.height as i32);
    for stage in Stage::ALL {
        for a in anchors {
            let at = place_window(stage.size(), left_area, 2.5, a, DOCK_MARGIN);
            let r = overlay_px(at, stage.size(), 2.5);
            let visible = r.intersect(area_px).map_or(0, PxRect::area) as f64 / r.area().max(1) as f64;
            min_visible = min_visible.min(visible);
            lost += usize::from(visible < 0.95 || !area_px.contains(PxRect::new(r.left, r.top, r.left + 1, r.top + 1)));
        }
    }
    out.metric("overlay_min_visible_ratio", min_visible);
    out.check("overlay_never_off_screen", lost == 0, format!("{lost} placements, min visible {min_visible:.3}"));
    // PM-P1: the sighted mouse-direct click and the badge press are the same course
    let direct = [screen("관리 프로그램"), press("보조 모니터 쪽 탭"), commit("적용")];
    let ghost = pacemaker_course(W, &direct, &[2_000, 2_500], 50, 0.10, 0, &mut rng);
    for p in [&p2, &p5] {
        let tl = timeline(&direct, &[p.paced_ms(2_000.0), p.paced_ms(2_500.0)], 0);
        let run = reduce(W, &tl, &ghost.steps, &[]);
        let marks = marks_against(&run, &ghost, p.rho_u, 0);
        out.check(&format!("{}_badge_press_no_discount", p.id.to_lowercase()), marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.host("캡처 · 배지 · 클릭을 물리 픽셀 하나로 두고 SendInput 에 MOUSEEVENTF_VIRTUALDESK 를 쓴다", "raon-zena · premium-discount apps (입력 주입)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-127

pub fn bn_127(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // PM-P3 · PM-P2: the sighted pacemakers switch the type filter at once. P1's focus first cycles to the favourites tree and back
    // (a sub-loop inside the modal), then finds the filter
    let ghost_path: [Waypoint; 7] = [
        screen("본 창"), screen("파일 열기"), press("형식 드롭다운"), press("모든 파일 (*.*)"), press("대상 .csv"), commit("열기"), screen("본 창 편집 영역"),
    ];
    let ghost_ms = [1_200, 2_000, 1_000, 1_500, 800, 600];
    let ghost = pacemaker_course(W, &ghost_path, &ghost_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let detour = [screen("즐겨찾기 트리"), ghost_path[1]];
    let path: Vec<Waypoint> = [&ghost_path[..2], &detour[..], &ghost_path[2..]].concat();
    let steps: Vec<i64> = [1_200, 2_500, 2_500, 2_000, 1_000, 1_500, 800, 600].iter().map(|ms| p1.paced_ms(f64::from(*ms))).collect();
    let tl = timeline(&path, &steps, 0);
    let run = reduce(W, &tl, &ghost.steps, &[]);
    let raw = tl.last().map_or(0, |(t, _)| *t);
    out.check("modal_subloop_same_course_hash", run.course == ghost.course, format!("{} steps", run.steps.len()));
    out.check("modal_subloop_split_total_kept", (i64::from(run.total_ms) - raw).abs() <= 100, format!("{} vs {raw}", run.total_ms));
    let normalized_s = f64::from(run.total_ms) / p1.rho_u / 1000.0;
    out.metric("normalized_total_s", normalized_s);
    out.check("within_patience_180s", normalized_s < 180.0, format!("{normalized_s:.1}"));
    // L3: the list has no .csv under the *.xlsx filter. P1 arrows through the 18 names the screen reader speaks, without a press.
    // Listening to them is graced (120 ms a character); past that the live reading has to reach CoachReady (the coach then says
    // what is filtered) well inside the 180 s patience
    let p = BehaviorParams::default();
    let cc = app_hash("W22-editor");
    let baselines = pacemaker_baselines(&cc);
    let ghost_split = i64::from(ghost.average.get(2).copied().unwrap_or(0)) - i64::from(ghost.average.get(1).copied().unwrap_or(0));
    let listed: usize = (1..=18).map(|m| format!("{m:02}월 정산 보고서.xlsx").chars().count()).sum();
    let mut live = LiveEpisodeWindow::new(&cc, "0xopen-dialog", 0);
    let (mut coach_at, mut prewarm_at, mut coach_plain_at) = (None, None, None);
    let mut now = 0;
    while now < 180_000 && coach_at.is_none() {
        now += 500;
        live.note_non_pointer_activity(now);
        let overrun = u32::try_from((now - ghost_split).max(0)).unwrap_or(u32::MAX);
        if coach_plain_at.is_none() && live.peek(&baselines, now, overrun, &p).stage == FrictionAlertStage::CoachReady {
            coach_plain_at = Some(now);
        }
        match live.peek_with_reading_grace(&baselines, now, overrun, listed, &p).stage {
            FrictionAlertStage::CoachReady => coach_at = Some(now),
            FrictionAlertStage::PreWarm if prewarm_at.is_none() => prewarm_at = Some(now),
            _ => {}
        }
    }
    out.metric("listed_chars", listed as f64);
    out.metric("coach_ready_after_ms", coach_at.map_or(f64::NAN, |t| t as f64));
    out.metric("coach_ready_after_ms_without_grace", coach_plain_at.map_or(f64::NAN, |t| t as f64));
    out.check(
        "filter_dead_end_coached_inside_patience",
        coach_at.is_some_and(|t| t < 180_000 && t > i64::from(reading_grace_ms(listed)) && prewarm_at.is_some_and(|w| w <= t)),
        format!("grace {} ms, prewarm {prewarm_at:?}, coach {coach_at:?} (without grace {coach_plain_at:?})", reading_grace_ms(listed)),
    );
    friction_trace(&mut sink, W, &run, &[(2, &[Signal::Backtracked])], "");
    out.host("'지금 *.xlsx 만 표시 중' 사실 안내 → '모든 파일(*.*)' 배지", "raon-zena zena-core coach");
    out.host("모달을 닫으면 초점이 본 창 편집 영역(마지막 체크포인트)으로 돌아온다", "raon-zena pipeline.rs · premium-discount-nav trial.rs guide_live");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-128

/// 호스트의 키 붙잡기: 앞 창이 바뀔 때 [`focus_stolen`] 이면 다음 키를 붙잡는다. (넘어간 창으로 간 키, 붙잡은 키)
fn guard_keys(events: &[(i64, Option<LastInput>, Option<u32>)], doc: u32) -> (usize, usize) {
    let (mut fg, mut last): (u32, Option<(LastInput, i64)>) = (doc, None);
    let (mut misdirected, mut held, mut holding) = (0usize, 0usize, false);
    for &(t, key, switch) in events {
        if let Some(to) = switch {
            holding |= focus_stolen(ForegroundChange { prev_pid: fg, cur_pid: to, prev_closed: false }, last.map(|l| l.0), last.map_or(i64::MAX, |l| t - l.1));
            fg = to;
        }
        if let Some(k) = key {
            if holding {
                held += 1;
            } else if fg != doc && k != LastInput::FocusGesture {
                misdirected += 1;
            }
            last = Some((k, t));
        }
    }
    (misdirected, held)
}

pub fn bn_128(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p2) = (ctx.persona("P1"), ctx.persona("P2"));
    let (doc, updater, messenger, browser) = (8800u32, 9911u32, 5150u32, 6060u32);
    let typing = |from: i64, n: i64| (0..n).map(move |i| (from + 150 * i, Some(LastInput::Typing), None));
    // L2 · L3: (a) the updater's popup takes the foreground mid-word and the next keys are Space · Enter
    let mut a: Vec<_> = typing(0, 40).collect();
    a.push((6_010, None, Some(updater)));
    a.extend(typing(6_100, 6));
    // (b) the popup comes after a 4 s pause to read back the paragraph
    let mut b: Vec<_> = typing(0, 40).collect();
    b.push((9_950, None, Some(updater)));
    b.extend(typing(10_400, 4));
    let (miss_a, held_a) = guard_keys(&a, doc);
    let (miss_b, held_b) = guard_keys(&b, doc);
    // (c) the user's own Alt+Tab to the messenger and (d) Enter on a link that opens the browser: never held
    let mut c: Vec<_> = typing(0, 10).collect();
    c.push((1_600, Some(LastInput::FocusGesture), None));
    c.push((1_700, None, Some(messenger)));
    let mut d: Vec<_> = typing(0, 10).collect();
    d.push((1_600, Some(LastInput::Activation), None));
    d.push((2_300, None, Some(browser)));
    let (_, held_c) = guard_keys(&c, doc);
    let (_, held_d) = guard_keys(&d, doc);
    out.metric("misdirected_keys", (miss_a + miss_b) as f64);
    out.metric("held_keys", (held_a + held_b) as f64);
    out.check("focus_theft_misclicks == 0", miss_a + miss_b == 0 && held_a == 6 && held_b == 4, format!("mid-word {miss_a}/{held_a}, after a pause {miss_b}/{held_b}"));
    out.check("user_switches_never_held", held_c == 0 && held_d == 0, format!("alt-tab {held_c}, link {held_d}"));
    // PM-P5: cruising A..C, the popup is the bottleneck D: only D is at fault, the cruise carries no penalty
    let path = [screen("보고서"), press("본문 A"), press("본문 B"), press("본문 C"), press("팝업 닫기"), commit("저장")];
    let ghost = pacemaker_course(W, &path, &[2_000, 2_000, 2_000, 1_500, 1_000], 50, 0.10, ACCESSIBLE, &mut rng);
    for p in [&p1, &p2] {
        let tl = timeline(&path, &[2_000.0, 2_000.0, 2_000.0, 1_500.0, 1_000.0].map(|ms| p.paced_ms(ms)), 0);
        let run = reduce(W, &tl, &ghost.steps, &[]);
        let d = run.steps.iter().position(|s| s.hash == step_ref(W, &path[4]).hash).unwrap_or(usize::MAX);
        let zs = friction_trace(&mut sink, W, &run, &[(d, &[Signal::Retried, Signal::RageClick, Signal::Backtracked])], "");
        let outcomes: Vec<StepOutcome> = zs.iter().map(|z| StepOutcome { friction_z: *z, ..StepOutcome::default() }).collect();
        let mask = step_fault_mask(&outcomes, 0, false);
        let d_bit = 1u16 << (d - 1);
        let cruise = (0..outcomes.len()).filter(|i| mask & (1 << i) != 0 && *i + 1 != d).count();
        let credit = run_credit(&outcomes, None, 1.0, true, false);
        out.metric(&format!("{}_cruise_steps_faulted", p.id.to_lowercase()), cruise as f64);
        out.check(
            &format!("{}_only_bottleneck_d_at_fault", p.id.to_lowercase()),
            mask == d_bit && cruise == 0 && matches!(credit, RunCredit::Faulted { mask } if mask == d_bit),
            format!("mask {mask:#06b}, z {zs:?}, {credit:?}"),
        );
    }
    out.host("팝업을 닫으면 원래 문서의 줄 · 칸(캐럿)을 그대로 되돌린다", "raon-zena · premium-discount-window");
    out.host("붙잡은 키는 버리고 '외부 팝업이 초점을 가져감' 을 알린다", "raon-zena pipeline.rs");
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
    fn bn121_one_cc_for_a_hangul_exe_and_numbers_kept_under_toasts() {
        let o = run("BN-121");
        assert_eq!(o.metrics["cc_domain_splits"], 0.0);
        assert_eq!(o.metrics["body_numbers_moved"], 0.0);
    }

    #[test]
    fn bn122_reading_grace_clear_dock_and_revamp_drift() {
        assert!(run("BN-122").metrics["overlay_iou_max"] <= 0.05);
    }

    #[test]
    fn bn123_owner_drawn_names_and_place_order() {
        assert_eq!(run("BN-123").metrics["owner_drawn_text_restored"], 1.0);
    }

    #[test]
    fn bn124_uac_lockdown_frozen_by_the_state_machine_and_slot_1_offer() {
        run("BN-124");
    }

    #[test]
    fn bn125_no_focus_theft_split_commands_and_no_blank_utterance() {
        let o = run("BN-125");
        assert_eq!(o.metrics["split_utterance_single_intent_rate"], 1.0);
        assert_eq!(o.metrics["blank_utterances"], 0.0);
    }

    #[test]
    fn bn126_negative_mixed_dpi_click_and_overlay_on_screen() {
        assert!(run("BN-126").metrics["click_center_error_px_max"] <= 2.0);
    }

    #[test]
    fn bn127_modal_subloop_and_filter_dead_end_coached() {
        run("BN-127");
    }

    #[test]
    fn bn128_focus_theft_held_and_bottleneck_d_only() {
        assert_eq!(run("BN-128").metrics["misdirected_keys"], 0.0);
    }

    #[test]
    fn every_wave_p_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-121".."BN-129").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-p");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_p").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_p_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
