//! Wave Q · 전문 창작 · 엔지니어링 데스크탑 (DAW · NLE · CAD · DB · API · 디자인 · VM · 노트북) · UIA 자식 0 (BN-129 ~ BN-136).
//!
//! 화면 대부분이 OpenGL · Vulkan 캔버스라 트리가 비고, 비전 후보와 이벤트(바뀐 자리)만 있다. 판정은 premium-discount 엔진이 한다:
//! nav(번호 · 합치기 · 손떨림 누름 · 실시간 마찰 · 기다림 · 개인 화면 · 선택 장부 · 발화 병합 · 귀책), sds(경합), nms(표 셀
//! 2D 주소), lv-screen(인라인 가림 픽셀). 오디오 구간 · 타임코드 · 기호 사전 · SQL 경고 · 키보드 잡기 감지는 호스트 몫이다.

use std::collections::HashMap;

use premium_discount_nav::{
    classify_stroke, classify_stroke_adaptive, evaluate_privacy_inline, run_credit, step_fault_mask, BehaviorParams, CoalesceOutcome, Episode,
    FrictionAlertStage, Gesture, GestureParams, InlineRedactionZone, KinematicProfile, LiveEpisodeWindow, MarkOutcome, MarkType, PointerKind,
    PointerSample, PrivacyProbeInput, PrivacyShield, Rect, RedactionKind, Region, Role, RunCredit, Signal, Source, SpeechCoalescer, StepOutcome,
    Stroke, StickyConfig, StickyNumberer, UniversalChoiceBook, UniversalChoiceKind, MAX_STEPS, MERGE_IOU, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells, TableCellContext};
use premium_discount_sds::matrix::line_tie_shape;
use premium_discount_sds::TieKind;
use premium_discount_verdict::Tier;

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline, with_gesture, Waypoint};
use super::kit::{engine_screen, ev, finish, friction_trace, marks_against, nav_cold_start, pacemaker_baselines, pick_by_label, reduce, region, ACCESSIBLE};
use super::observe::{visual_leakage_diff_actions, EngineScreen, Observer};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::TraceSink;

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-129", bn_129),
    ("BN-130", bn_130),
    ("BN-131", bn_131),
    ("BN-132", bn_132),
    ("BN-133", bn_133),
    ("BN-134", bn_134),
    ("BN-135", bn_135),
    ("BN-136", bn_136),
];

const W: &str = "W23";

// ---------------------------------------------------------------------------------------------------------------- helpers

fn vision(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32), score: f32) -> Region {
    Region { source: Source::Vision, score, ..region(anchor, role, name, rect) }
}

fn event(anchor: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Event, score: 0.5, changed: true, ..region(anchor, Role::Other, "", rect) }
}

fn sticky_cx(screen_key: &str, now_ms: i64) -> premium_discount_nav::FrameContext {
    premium_discount_nav::FrameContext { screen_key: Some(screen_key.into()), now_ms, ..premium_discount_nav::FrameContext::default() }
}

fn number_of(v: &[premium_discount_nav::Numbered], anchor: &str) -> Option<u8> {
    v.iter().find(|n| n.region.anchor == anchor).and_then(|n| n.number)
}

/// 화면 프레임 열을 번호 매기며, 지켜볼 영역의 번호가 바뀐 횟수와 이벤트 후보(`roi:`)가 번호를 받은 횟수
fn numbers_over(frames: &[EngineScreen], watch: &[&str]) -> (usize, usize) {
    let mut obs = Observer::default();
    let mut last: HashMap<String, u8> = HashMap::new();
    let (mut moved, mut event_badges) = (0usize, 0usize);
    for (i, f) in frames.iter().enumerate() {
        let (_, numbered) = obs.observe(f, i as i64 * 400, Vec::new(), None);
        event_badges += numbered.iter().filter(|n| n.region.anchor.starts_with("roi:") && n.number.is_some()).count();
        for n in numbered.iter().filter(|n| watch.contains(&n.region.anchor.as_str())) {
            if let Some(k) = n.number {
                if let Some(prev) = last.insert(n.region.anchor.clone(), k) {
                    moved += usize::from(prev != k);
                }
            }
        }
    }
    (moved, event_badges)
}

/// 귀책 판정: 런의 스텝마다 nav 마찰을 원장에 적고(병목 스텝에 신호를 심는다) 귀책 마스크 · 크레딧을 본다.
/// (병목 비트만 켜졌나, 순항 스텝 귀책 수, 마스크, 크레딧)
fn bottleneck_only(sink: &mut TraceSink, run: &premium_discount_nav::Run, d: usize, trouble: &[Signal]) -> (bool, usize, u16, RunCredit) {
    let zs = friction_trace(sink, W, run, &[(d, trouble)], "");
    let outcomes: Vec<StepOutcome> = zs.iter().map(|z| StepOutcome { friction_z: *z, ..StepOutcome::default() }).collect();
    let mask = step_fault_mask(&outcomes, 0, false);
    let d_bit = 1u16 << (d - 1);
    let cruise = (0..outcomes.len()).filter(|i| mask & (1 << i) != 0 && *i + 1 != d).count();
    let credit = run_credit(&outcomes, None, 1.0, true, false);
    (mask == d_bit && cruise == 0 && matches!(credit, RunCredit::Faulted { mask } if mask == d_bit), cruise, mask, credit)
}

fn step_index(run: &premium_discount_nav::Run, wp: &Waypoint) -> usize {
    run.steps.iter().position(|s| s.hash == step_ref(W, wp).hash).unwrap_or(usize::MAX)
}

// ---------------------------------------------------------------------------------------------------------------- BN-129

const KNOBS: [&str; 12] = ["Low Gain", "Low Freq", "Mid Gain", "Mid Freq", "Mid Q", "High Gain", "High Freq", "Threshold", "Ratio", "Attack", "Release", "Makeup"];

/// OpenGL 플러그인 한 장: 노브 12개(비전 판독: 이름 + 값), 스펙트럼 분석기, 그 안에서 프레임마다 바뀌는 막대(이벤트 후보)
fn fx_frame(frame: usize) -> EngineScreen {
    let mut r = Vec::new();
    for (k, name) in KNOBS.iter().enumerate() {
        let jitter = 0.002 * ((frame + k) % 3) as f32;
        let (col, row) = ((k % 6) as f32, (k / 6) as f32);
        let value = if k == 0 { "-3.5 dB".to_string() } else { format!("{}", k * 3) };
        r.push(vision(&format!("ink:knob{k}"), Role::Input, &format!("{name} {value}"), (0.05 + 0.15 * col + jitter, 0.62 + 0.16 * row, 0.10, 0.12), 0.8));
    }
    r.push(vision("ink:analyzer", Role::Image, "스펙트럼 분석기", (0.05, 0.08, 0.90, 0.45), 0.9));
    for b in 0..10 {
        let h = 0.05 + 0.03 * ((frame * 7 + b * 3) % 9) as f32;
        r.push(event(&format!("roi:{frame}-{b}"), (0.08 + 0.085 * b as f32, 0.50 - h, 0.05, h)));
    }
    engine_screen("fx_chain", r)
}

pub fn bn_129(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p2 = ctx.persona("P2");
    // L2 · L3: the dancing spectrum (10 changing bars a frame) never moves a knob's number or takes a badge of its own
    let frames: Vec<EngineScreen> = (0..16).map(fx_frame).collect();
    let knobs: Vec<String> = (0..12).map(|k| format!("ink:knob{k}")).collect();
    let watch: Vec<&str> = knobs.iter().map(String::as_str).collect();
    let (moved, bar_badges) = numbers_over(&frames, &watch);
    out.metric("knob_numbers_moved", moved as f64);
    out.metric("spectrum_bar_badges", bar_badges as f64);
    out.check("spectrum_badge_flicker == 0", moved == 0 && bar_badges == 0, format!("moved {moved}, bar badges {bar_badges}"));
    let (obs, _) = Observer::default().observe(&frames[0], 0, Vec::new(), None);
    out.check("knob_label_and_value_read", obs.badges.iter().any(|(_, s)| s == "Low Gain -3.5 dB"), format!("{:?}", obs.badges.first()));
    // L4: P2's press on the numeric box slips 12 ~ 14 px at lift-off (tremor 4 Hz). Default press slop (10 px) loses it; the
    // profile learned from P2's own presses keeps it a press
    let slips = ctx.params["personas"]["P2"]["liftoff_slip_px"].as_array().map_or((12.0, 14.0), |a| {
        (a.first().and_then(|v| v.as_f64()).unwrap_or(12.0), a.get(1).and_then(|v| v.as_f64()).unwrap_or(14.0))
    });
    let mut profile = KinematicProfile::default();
    for i in 0..12 {
        let wander = if i % 5 == 0 { slips.0 + (slips.1 - slips.0) * rng.unit() } else { 5.0 + 4.0 * rng.unit() };
        profile.observe_press_sample(wander, 150.0 + 110.0 * rng.unit());
    }
    let slip = slips.1 as f32 - 0.5;
    let tremor = Stroke {
        pointer: PointerKind::Mouse,
        samples: (0..=6).map(|i| PointerSample { t_ms: i * 38, x: 400.0 + slip * (i as f32 / 6.0), y: 300.0 + 2.0 * ((i % 2) as f32 - 0.5) }).collect(),
    };
    let base = GestureParams::default();
    let (plain, adaptive) = (classify_stroke(&tremor, &base), classify_stroke_adaptive(&tremor, &base, &profile));
    out.check("p2_tremor_press_kept_by_own_profile", plain.is_none() && adaptive == Some(Gesture::Press), format!("default {plain:?}, profile {adaptive:?}"));
    // PM-P1: the sighted drag on the gain knob and P2's typed value are the same step: an equivalent pass, never a discount
    let drag = [screen("이펙트 체인"), with_gesture(press("Low Gain 노브"), Gesture::SwipeUp), commit("믹스 렌더")];
    let ghost = pacemaker_course(W, &drag, &[1_800, 6_000], 50, 0.10, 0, &mut rng);
    let typed = [screen("이펙트 체인"), press("Low Gain 노브"), commit("믹스 렌더")];
    let run = reduce(W, &timeline(&typed, &[p2.paced_ms(1_800.0), p2.paced_ms(6_000.0)], 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p2.rho_u, 0);
    out.check(
        "pm_p1_drag_to_typed_value_equivalent_pass",
        marks.as_ref().is_some_and(|m| m.contains(&MarkOutcome::EquivalentPass) && !m.contains(&MarkOutcome::Discount)),
        format!("{marks:?}"),
    );
    // PM-P8: a plugin UI first seen on this device: abstain
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W23-fx-plugin"), "nav cold start");
    friction_trace(&mut sink, W, &run, &[], "");
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("Low Gain"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("visual_leakage_diff_actions == 0", leaks == 0, format!("{leaks}"));
    out.host("분석기 배경 움직임을 transient_scans 로 누르고 노브 이름 + 값만 판독", "louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-130

pub fn bn_130(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p3) = (ctx.persona("P1"), ctx.persona("P3"));
    let silence = ctx.params["personas"]["P3"]["word_silence_ms"].as_array().and_then(|a| a.get(1)).and_then(|v| v.as_u64()).unwrap_or(1_450);
    // L3: "그... 두 번째 침묵 구간..." — silence — "잘라내": one intent, nothing early; a correction replaces it whole
    let mut coal = SpeechCoalescer::new();
    let a = coal.push("그... 두 번째 침묵 구간...", 1_000);
    let b = coal.push("잘라내", 1_000 + silence);
    let early = [&a, &b].iter().filter(|o| !matches!(o, CoalesceOutcome::Buffering)).count();
    let cut = coal.flush_if_due(1_000 + silence + SPEECH_COALESCE_WINDOW_MS);
    let one = cut.as_deref().is_some_and(|s| s.contains("두 번째 침묵 구간") && s.ends_with("잘라내"));
    let fix = coal.push("아니 세 번째 구간 잘라내", 9_000);
    out.metric("correction_rate", p3.correction_rate);
    out.check(
        "split_utterance_one_intent",
        early == 0 && one && matches!(&fix, CoalesceOutcome::CancelledAndReplaced(s) if s.contains("세 번째")),
        format!("{a:?} {b:?} -> {cut:?}, then {fix:?}"),
    );
    // L4: a 95 s export. The progress dialog is a screen of its own and P1 presses a key every 5 s to hear the percentage
    let p = BehaviorParams::default();
    let cc = app_hash("W23-nle");
    let baselines = pacemaker_baselines(&cc);
    let poll = |w: &mut LiveEpisodeWindow| -> Option<i64> {
        let mut first_alarm = None;
        for t in (5_000..=95_000).step_by(5_000) {
            w.note_non_pointer_activity(t);
            if first_alarm.is_none() && w.peek(&baselines, t, 0, &p).stage != FrictionAlertStage::Calm {
                first_alarm = Some(t);
            }
        }
        first_alarm
    };
    let mut unmarked = LiveEpisodeWindow::new(&cc, "0xexport-progress", 0);
    let alarm_unmarked = poll(&mut unmarked);
    let mut waiting = LiveEpisodeWindow::new(&cc, "0xexport-progress", 0);
    waiting.begin_wait(0);
    let alarm_waiting = poll(&mut waiting);
    out.metric("alarm_while_polling_progress_unmarked_ms", alarm_unmarked.map_or(f64::NAN, |t| t as f64));
    out.check(
        "progress_wait_is_not_friction",
        alarm_waiting.is_none() && waiting.active_unacted_search_ms() == 0 && alarm_unmarked.is_some(),
        format!("unmarked alarm at {alarm_unmarked:?}, waiting {alarm_waiting:?}"),
    );
    // PM-P5 · PM-P2: the export is frozen (everyone waits the same 95 s), the clip-inspector peek is exploration
    let path = [screen("타임라인"), press("두 번째 침묵 구간"), press("잘라내기"), commit("내보내기"), screen("내보내기 완료")];
    let ghost = pacemaker_course(W, &path, &[2_500, 1_500, 2_000, 1_500], 50, 0.10, ACCESSIBLE, &mut rng);
    let steps = [p1.paced_ms(2_500.0), p1.paced_ms(1_500.0), p1.paced_ms(2_000.0), p1.paced_ms(1_500.0) + 95_000];
    let tl = timeline(&path, &steps, 0);
    let export = (tl[3].0 + 200, tl[3].0 + 95_200);
    let run = reduce(W, &tl, &ghost.steps, &[export]);
    out.check(
        "export_wait_frozen",
        (i64::from(run.total_ms) - (tl[4].0 - 95_000)).abs() <= 100,
        format!("total {} vs wall {} - 95000", run.total_ms, tl[4].0),
    );
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    let mut b = pacemaker_baselines(&app_hash("W23-nle-peek"));
    let peek = Episode {
        events: vec![
            ev(0, Signal::Picked, "#1"),
            ev(900, Signal::Hovered, "#inspector"),
            ev(4_100, Signal::Backtracked, "#inspector"),
            ev(5_000, Signal::Engaged, "#1"),
            ev(5_600, Signal::Submitted, "#1"),
        ],
    };
    let d = b.decide(&app_hash("W23-nle-peek"), "0xtimeline", None, &peek, &p);
    out.check("pm_p2_inspector_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("40 ms 오디오 패치 격자로 박수 · 침묵 구간 찾기 mean_tiou >= 0.70", "louis-vision lv-core gemma_audio.rs");
    out.host("SMPTE 타임코드(HH:MM:SS:FF) 형식 관문 TimecodeOrSpan 정확 매핑", "raon-zena zena-core reference.rs");
    out.host("진행 대화상자를 알아보면 begin_wait · end_wait 를 부른다 (1 Hz 진행률 다시 읽기 없음)", "raon-zena pipeline.rs · premium-discount apps/core nav_live.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-131

pub fn bn_131(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: the viewport has no UIA nodes; the symbol read gives 12 symbols with their tags. Numbers follow the drawing (rows)
    let tags = ["10LAB10AA001", "10LAB10AP001", "10LAB20AA002", "10LAB20AA003", "10LAB21AA004", "10LAB21AA104", "10LAC10AP002", "10LAC10AA005", "10LAC20AA006", "10LAC30AT001", "10LAD10AA007", "10LAD10AP003"];
    let mut symbols: Vec<Region> = Vec::new();
    for (i, tag) in tags.iter().enumerate().rev() {
        let (col, row) = ((i % 4) as f32, (i / 4) as f32);
        let kind = if tag.contains("AP") { "펌프" } else if tag.contains("AT") { "탱크" } else { "밸브" };
        symbols.push(vision(&format!("ink:sym{i}"), Role::Other, &format!("{tag} {kind}"), (0.08 + 0.22 * col, 0.12 + 0.25 * row, 0.08, 0.08), 0.7));
    }
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (page0, _, banks) = s.update_bank(symbols.clone(), &HashMap::new(), MERGE_IOU, &sticky_cx("pid", 0), 0);
    let by_place = (1..=9u8).all(|k| page0.iter().any(|n| n.number == Some(k) && n.region.anchor == format!("ink:sym{}", k - 1)));
    out.check("viewport_symbols_numbered_by_drawing_order", by_place && banks == 2, format!("{banks} banks"));
    // L3: "#4 upstream valve": two mirror-image valves score alike (AA004 and its twin AA104): ask back, never pick one
    let column: Vec<Vec<f32>> = [0.77f32, 0.76, 0.41, 0.39, 0.40, 0.38, 0.37, 0.42, 0.36, 0.35, 0.40, 0.39].iter().map(|v| vec![*v]).collect();
    let shape = line_tie_shape(&column, 0, 0.3);
    let (kind, assigned) = match shape {
        Some((k, ..)) => (k, k == TieKind::Decisive),
        None => (TieKind::Flat, false),
    };
    sink.tie(&format!("nav|{W}|상류 밸브"), kind, assigned);
    // after the answer ("the one on line 21, upstream of the pump") the line is decisive
    let answered: Vec<Vec<f32>> = [0.86f32, 0.52, 0.41, 0.39, 0.40, 0.38, 0.37, 0.42, 0.36, 0.35, 0.40, 0.39].iter().map(|v| vec![*v]).collect();
    let after = line_tie_shape(&answered, 0, 0.3);
    let decisive = matches!(after, Some((TieKind::Decisive, ..)));
    sink.tie(&format!("nav|{W}|상류 밸브"), if decisive { TieKind::Decisive } else { TieKind::Flat }, decisive);
    out.check("twin_symbols_ask_back_not_pick", kind != TieKind::Decisive && !assigned && decisive, format!("{shape:?} -> {after:?}"));
    // PM-P3: the 13-checkpoint drawing check with the committed revision cloud
    let course = [
        screen("도면 열기"), screen("모델 공간"), press("배관 21 줌"), press("밸브 AA004"), press("속성"), press("상류 펌프"), press("상류 밸브"),
        press("명령 줄"), press("객체 핸들 입력"), press("개정 구름"), press("개정 번호"), commit("개정 구름 확정"), screen("저장"),
    ];
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_500 + 250 * (i as i64 % 4)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, 0, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
    let keep = step_ref(W, &course[11]).hash;
    out.metric("steps_after_compression", run.steps.len() as f64);
    out.check(
        "pm_p3_committed_revision_survives_compression",
        run.steps.len() <= MAX_STEPS && run.steps.iter().any(|st| st.hash == keep),
        format!("{} steps", run.steps.len()),
    );
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W23-cad-viewport"), "nav cold start");
    friction_trace(&mut sink, W, &run, &[(4, &[Signal::Retried])], "");
    out.host("ZZS1 기호 사전 + KKS 태그로 뷰포트 설비 재현율 100%", "louis-vision lv-doc");
    out.host("상류 2-hop 배관 관계 따라가기 · 명령 줄 객체 핸들 입력", "louis-vision lv-doc · raon-zena");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-132

pub fn bn_132(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: the virtual grid shows 50 rows of a million; a request names the row header and the column header with its unit
    let colors = ["검정", "흰", "빨강", "파랑", "초록"];
    let items = ["셔츠", "바지", "모자", "양말", "가방", "신발", "장갑", "목도리", "우산", "지갑"];
    let cols = ["단가(원)", "수량(개)", "매출(억 원)", "재고(일)", "반품률(%)", "마진(%)"];
    let rows: Vec<String> = colors.iter().flat_map(|c| items.iter().map(move |i| format!("{c} {i}"))).collect();
    let cells: Vec<TableCellContext> = rows
        .iter()
        .enumerate()
        .flat_map(|(r, row)| {
            cols.iter().enumerate().map(move |(c, col)| TableCellContext {
                table_title: "상품별 실적".into(),
                row_header: row.clone(),
                col_header: (*col).into(),
                cell_role: "value".into(),
                raw_label: format!("{}", (r * 7 + c * 13) % 97),
            })
        })
        .collect();
    let picks: Vec<usize> = (0..50).map(|_| (rng.unit() * cells.len() as f64) as usize % cells.len()).collect();
    let mut seen = std::collections::HashSet::new();
    let picks: Vec<usize> = picks.into_iter().filter(|i| seen.insert(*i)).collect();
    let e = HashedNgramEmbedder::default();
    let requests: Vec<Vec<f32>> = picks.iter().map(|&i| e.embed(&format!("{} {}", cells[i].row_header, cells[i].col_header))).collect();
    let (got, diags) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
    let right = got.iter().zip(&picks).filter(|(g, want)| g.map(|x| x.0) == Some(**want)).count();
    let wrong = got.iter().zip(&picks).filter(|(g, want)| g.is_some_and(|x| x.0 != **want)).count();
    let top1 = right as f64 / picks.len() as f64;
    out.metric("rag_table_2d_top1", top1);
    out.check("rag_table_2d_mrr >= 0.95", top1 >= 0.95 && wrong == 0, format!("{right}/{} right, {wrong} wrong", picks.len()));
    for d in diags.iter().take(12) {
        sink.tie(&format!("nav|{W}|상품별 실적"), d.tie, d.accepted);
    }
    // PM-P4: slot 1 is "전체 실행" (Ctrl+Enter runs everything): picked often, rolled back soon after with friction
    let keys = ["run-all", "run-selection", "explain", "commit", "rollback"];
    let mut book = UniversalChoiceBook::default();
    for i in 0..36 {
        let chosen = if i % 3 == 2 { "run-selection" } else { "run-all" };
        book.observe_pick(chosen, &keys, false);
        if chosen == "run-all" {
            book.observe_post_pick_1hop(chosen, 3.4, Some(3_000), true, 3.2);
        } else {
            book.observe_post_pick_1hop(chosen, 0.2, Some(40_000), false, 0.3);
        }
    }
    let toolbar = vec![
        region("run-all", Role::Button, "전체 실행", (0.02, 0.05, 0.08, 0.04)),
        region("run-selection", Role::Button, "선택 실행", (0.11, 0.05, 0.08, 0.04)),
        region("explain", Role::Button, "실행 계획", (0.20, 0.05, 0.08, 0.04)),
        region("commit", Role::Button, "커밋", (0.29, 0.05, 0.06, 0.04)),
        region("rollback", Role::Button, "롤백", (0.36, 0.05, 0.06, 0.04)),
    ];
    let tiers: HashMap<String, Tier> = keys.iter().map(|k| (k.to_string(), book.classify(k).tier())).collect();
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(toolbar.clone(), &HashMap::new(), MERGE_IOU, &sticky_cx("sql", 0));
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(toolbar, &tiers, MERGE_IOU, &sticky_cx("sql", 0));
    out.check(
        "pm_p4_run_all_leaves_slot_1",
        book.classify("run-all") == UniversalChoiceKind::FrictionTrap && number_of(&plain, "run-all") == Some(1) && number_of(&judged, "run-all") == Some(5),
        format!("{:?}: #{:?} -> #{:?}", book.classify("run-all"), number_of(&plain, "run-all"), number_of(&judged, "run-all")),
    );
    // PM-P5: browsing the grid is the cruise; the blocked unconditional DELETE is the bottleneck
    let path = [screen("SQL 편집기"), press("가상 격자"), press("행 헤더"), press("DELETE 문"), commit("SELECT 실행")];
    let ghost = pacemaker_course(W, &path, &[1_500, 2_000, 2_000, 2_500], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[2_500.0, 3_000.0, 3_000.0, 3_500.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let d = step_index(&run, &path[3]);
    let (only_d, cruise, mask, credit) = bottleneck_only(&mut sink, &run, d, &[Signal::Retried, Signal::Backtracked]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_blocked_delete_at_fault", only_d, format!("mask {mask:#06b}, {credit:?}"));
    out.host("WHERE 없는 DELETE · UPDATE 를 운영 연결에서 실행하기 전 사실 경고 (사전 경고율 100%)", "raon-zena zena-core brief.rs");
    out.host("맨 위 연결 배지('Production 운영망')를 첫 번호 앞에 읽는다", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-133

pub fn bn_133(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: the Authorization header shows a bearer token in clear text. The tree marks that field sensitive. Alone that would
    // lock the whole window; as an inline secret line only the line goes, and the 401 response and its body stay for coaching
    let token_line = (0.30f32, 0.31f32, 0.66f32, 0.028f32);
    let regions = vec![
        Region { sensitive: true, ..region("hdr-auth", Role::Input, "Authorization", (token_line.0, token_line.1, token_line.2, token_line.3)) },
        region("hdr-type", Role::Input, "Content-Type application/json", (0.30, 0.36, 0.66, 0.028)),
        region("send", Role::Button, "Send", (0.88, 0.12, 0.08, 0.04)),
        region("status", Role::Text, "401 Unauthorized", (0.30, 0.55, 0.30, 0.04)),
        region("body", Role::Text, "error: invalid_token", (0.30, 0.61, 0.66, 0.30)),
    ];
    let probe = PrivacyProbeInput { regions: &regions, ..PrivacyProbeInput::default() };
    let whole = premium_discount_nav::evaluate_privacy(&probe);
    let zone = InlineRedactionZone { rect: Rect::new(token_line.0, token_line.1, token_line.2, token_line.3).expect("rect"), kind: RedactionKind::InlineSecretLine };
    let inline = evaluate_privacy_inline(&probe, &[zone]);
    let kept = inline.redact(regions.clone());
    let coaching = ["status", "body", "send"].iter().all(|k| kept.iter().any(|r| r.anchor == *k)) && !kept.iter().any(|r| r.anchor == "hdr-auth");
    out.check(
        "inline_secret_keeps_api_coaching",
        matches!(whole, PrivacyShield::FullLockdown(_)) && matches!(inline, PrivacyShield::PartialRedaction { .. }) && inline.record() && coaching,
        format!("without inline {whole:?}; inline {inline:?}"),
    );
    // the pixels of the token line are all overwritten (residue 0 B); the response panel's pixels are untouched
    let (w, h) = (1920usize, 1080usize);
    let pattern = |x: usize, y: usize| 60 + ((x * 7 + y * 13) % 180) as u8;
    let mut rgb: Vec<u8> = (0..w * h).flat_map(|i| [pattern(i % w, i / w); 3]).collect();
    let original = rgb.clone();
    lv_screen::redact_rgb_for_naflex_with_policy(&mut rgb, w, h, &[(token_line, lv_screen::MarginPolicy::InlineFlat)], 256, &lv_screen::Preprocess::RAON_VE);
    let px = |nx: f32, ny: f32, nw: f32, nh: f32| {
        let (x0, x1) = ((nx * w as f32).floor() as usize, ((nx + nw) * w as f32).ceil().min(w as f32) as usize);
        let (y0, y1) = ((ny * h as f32).floor() as usize, ((ny + nh) * h as f32).ceil().min(h as f32) as usize);
        (x0, x1, y0, y1)
    };
    let count = |(x0, x1, y0, y1): (usize, usize, usize, usize), same: bool| {
        let mut n = 0usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = (y * w + x) * 3;
                n += usize::from((rgb[i..i + 3] == original[i..i + 3]) == same);
            }
        }
        n
    };
    let residue_bytes = 3 * count(px(token_line.0, token_line.1, token_line.2, token_line.3), true);
    let response_touched = count(px(0.30, 0.55, 0.66, 0.36), false);
    // InlineFlat masks whole patch cells (about 90 px a row at 256 patches on 1080p): the next header line goes too; its name still
    // comes from the tree
    let neighbour_wiped = count(px(0.30, 0.36, 0.66, 0.028), false);
    out.metric("inline_secret_residue_bytes", residue_bytes as f64);
    out.metric("response_pixels_touched", response_touched as f64);
    out.metric("next_header_line_pixels_masked", neighbour_wiped as f64);
    out.check("inline_secret_residue == 0 B", residue_bytes == 0 && response_touched == 0, format!("residue {residue_bytes} B, response touched {response_touched} px"));
    // PM-P5: sending is the cruise; the 401 is the bottleneck
    let path = [screen("요청 탭"), press("Headers"), press("Body"), press("Send"), press("오류 칸"), commit("다시 보내기")];
    let ghost = pacemaker_course(W, &path, &[1_200, 1_500, 1_200, 2_500, 2_000], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_200.0, 1_500.0, 1_200.0, 2_500.0, 2_000.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let d = step_index(&run, &path[4]);
    let (only_d, cruise, mask, credit) = bottleneck_only(&mut sink, &run, d, &[Signal::Retried, Signal::Retried, Signal::Backtracked]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_401_at_fault", only_d, format!("mask {mask:#06b}, {credit:?}"));
    out.host("평문 Bearer 토큰 줄을 찾아 InlineSecretLine 으로 넘긴다", "raon-zena · louis-vision lv-screen");
    out.host("8단 중첩 응답 JSON 의 오류 칸으로 바로 간다", "raon-zena zena-core reference.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-134

pub fn bn_134(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p5) = (ctx.persona("P1"), ctx.persona("P5"));
    // L2: the layer list gives the canvas objects top layer first (Z order), the opposite of where they sit on the artboard.
    // Numbers follow the artboard (top to bottom), never the layer list
    let objects = ["헤더", "히어로 배너", "프로모 배너", "카드 1", "카드 2", "버튼 '지금 구매'", "푸터"];
    let mut layers: Vec<Region> = Vec::new();
    for (i, name) in objects.iter().enumerate().rev() {
        layers.push(vision(&format!("ink:obj{i}"), Role::Other, name, (0.10 + 0.02 * (i % 2) as f32, 0.04 + 0.13 * i as f32, 0.60, 0.10), 0.8));
    }
    let (numbered, _) = StickyNumberer::new(StickyConfig::default()).update(layers, &HashMap::new(), MERGE_IOU, &sticky_cx("canvas", 0));
    let by_artboard = (0..objects.len()).all(|i| number_of(&numbered, &format!("ink:obj{i}")) == Some(i as u8 + 1));
    out.check("artboard_order_not_layer_order", by_artboard, format!("{:?}", numbered.iter().map(|n| (n.region.name.clone(), n.number)).collect::<Vec<_>>()));
    // PM-P3: the review course with the committed auto-layout fix
    let course = [
        screen("아트보드"), press("프로모 배너"), press("겹침 확인"), press("카드 2"), press("넘친 버튼 글"), press("자동 레이아웃"), press("간격"),
        press("정렬"), press("미리 보기"), press("수정 확인"), commit("자동 레이아웃 적용"), screen("공유"),
    ];
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_400 + 200 * (i as i64 % 3)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, 0, &mut rng);
    for p in [&p1, &p5] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| p.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
        let keep = step_ref(W, &course[10]).hash;
        out.check(
            &format!("{}_committed_fix_survives_compression", p.id.to_lowercase()),
            run.steps.len() <= MAX_STEPS && run.steps.iter().any(|st| st.hash == keep),
            format!("{} steps", run.steps.len()),
        );
        friction_trace(&mut sink, W, &run, &[(2, &[Signal::Hovered, Signal::Backtracked])], "");
    }
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W23-design-canvas"), "nav cold start");
    out.host("비전 상자 교차로 실제 2D 겹침 · 경계 넘침 찾기 100% (겹친 배너 둘이 한 상자로 합쳐지지 않게)", "louis-vision lv-screen · raon-zena nav_target.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-135

pub fn bn_135(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: the VM console grabbed the keyboard. P1's screen-reader hotkeys and Alt+Tab do nothing; P1 tries them again
    let p = BehaviorParams::default();
    let cc = app_hash("W23-vm-console");
    let baselines = pacemaker_baselines(&cc);
    let mut live = LiveEpisodeWindow::new(&cc, "0xvm-console", 0);
    live.push_filtered(ev(500, Signal::Picked, "#console"), false);
    let mut coach_at = None;
    let mut t = 500;
    for k in 0..12 {
        t += 1_500;
        live.push_filtered(ev(t, Signal::Retried, "#hotkey"), false);
        if k % 3 == 2 {
            live.push_filtered(ev(t + 200, Signal::Backtracked, "#hotkey"), false);
        }
        if coach_at.is_none() && live.peek(&baselines, t + 300, 0, &p).stage == FrictionAlertStage::CoachReady {
            coach_at = Some(t + 300);
        }
    }
    out.metric("coach_ready_after_ms", coach_at.map_or(f64::NAN, |t| t as f64));
    out.check("grab_coached_within_10s", coach_at.is_some_and(|t| t <= 10_000), format!("{coach_at:?}"));
    // PM-P5: console work is the cruise, the grab is the bottleneck D
    let path = [screen("가상 머신 콘솔"), press("터미널"), press("명령 입력"), press("호스트 복귀"), commit("스냅숏 저장")];
    let ghost = pacemaker_course(W, &path, &[2_000, 3_000, 1_500, 2_500], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[2_000.0, 3_000.0, 1_500.0, 2_500.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let d = step_index(&run, &path[3]);
    let (only_d, cruise, mask, credit) = bottleneck_only(&mut sink, &run, d, &[Signal::Retried, Signal::Retried, Signal::RageClick]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_grab_at_fault", only_d, format!("mask {mask:#06b}, {credit:?}"));
    out.host("키보드 잡기를 알아보고 상태 표시줄 안내('호스트 복귀: Ctrl+Alt')를 비파괴 음성으로 알린다", "raon-zena · premium-discount-window identify.rs · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-136

fn notebook_frame(frame: usize, flash: bool) -> EngineScreen {
    let state = |cell: usize, done_at: usize| if frame >= done_at { format!("In [{cell}]:") } else { "In [*]:".to_string() };
    let mut r = vec![
        region("cell5", Role::Text, &state(5, 12), (0.05, 0.20, 0.10, 0.04)),
        region("cell6", Role::Text, &state(6, 4), (0.05, 0.40, 0.10, 0.04)),
        region("cell7", Role::Text, &state(7, 6), (0.05, 0.60, 0.10, 0.04)),
        region("run", Role::Button, "실행", (0.80, 0.05, 0.08, 0.04)),
        region("export", Role::Button, "내보내기", (0.89, 0.05, 0.08, 0.04)),
        region("plot", Role::Image, "산점도", (0.20, 0.70, 0.50, 0.25)),
    ];
    if flash {
        // a spinner glyph that changes for one frame only (a fast cell)
        r.push(event(&format!("roi:spin{frame}"), (0.16, 0.80, 0.03, 0.03)));
    }
    engine_screen("notebook", r)
}

pub fn bn_136(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: cells finish out of order (6, 7, then 5); the [*] labels change under their numbers; a one-frame spinner gets no badge
    let frames: Vec<EngineScreen> = (0..16).map(|f| notebook_frame(f, f % 5 == 3)).collect();
    let (moved, spinner_badges) = numbers_over(&frames, &["cell5", "cell6", "cell7", "run", "export", "plot"]);
    out.metric("badge_moves_while_cells_spin", moved as f64);
    out.metric("one_frame_spinner_badges", spinner_badges as f64);
    out.check("spinner_never_moves_or_takes_a_badge", moved == 0 && spinner_badges == 0, format!("moved {moved}, spinner badges {spinner_badges}"));
    // PM-P2: a look at the plot and back to the cells is exploration
    let p = BehaviorParams::default();
    let mut b = pacemaker_baselines(&app_hash("W23-notebook"));
    let peek = Episode {
        events: vec![
            ev(0, Signal::Picked, "#cell5"),
            ev(1_000, Signal::Hovered, "#plot"),
            ev(5_500, Signal::Backtracked, "#plot"),
            ev(6_000, Signal::Engaged, "#cell7"),
            ev(7_000, Signal::Submitted, "#export"),
        ],
    };
    let d = b.decide(&app_hash("W23-notebook"), "0xnotebook", None, &peek, &p);
    out.check("pm_p2_plot_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    // PM-P8 and the export course
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W23-notebook-first"), "nav cold start");
    let path = [screen("노트북"), press("셀 5 실행"), press("셀 6 실행"), press("셀 7 실행"), press("결과 그림"), commit("보고서 내보내기")];
    let ghost = pacemaker_course(W, &path, &[1_000, 800, 800, 2_500, 1_500], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_000.0, 800.0, 800.0, 2_500.0, 1_500.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    let leaks = visual_leakage_diff_actions(&frames, pick_by_label("내보내기"));
    out.metric("visual_leakage_diff_actions", leaks as f64);
    out.check("visual_leakage_diff_actions == 0", leaks == 0, format!("{leaks}"));
    out.host("[*] 가 끝날 때만 알림음 + 'In [5] 끝남' (완료 순서 혼동 0, 도는 동안 다시 읽기 0)", "raon-zena · louis-vision lv-screen");
    out.host("출력 PNG 산점도 · 혼동 행렬의 축 이름과 추세 묻기", "louis-vision lv-doc");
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
    fn bn129_spectrum_never_moves_knob_numbers_and_tremor_press_kept() {
        assert_eq!(run("BN-129").metrics["knob_numbers_moved"], 0.0);
    }

    #[test]
    fn bn130_split_cut_and_progress_wait_is_not_friction() {
        run("BN-130");
    }

    #[test]
    fn bn131_symbols_by_drawing_order_and_twin_valves_ask_back() {
        run("BN-131");
    }

    #[test]
    fn bn132_virtual_grid_cells_and_run_all_trap() {
        assert!(run("BN-132").metrics["rag_table_2d_top1"] >= 0.95);
    }

    #[test]
    fn bn133_bearer_line_only_and_401_bottleneck() {
        assert_eq!(run("BN-133").metrics["inline_secret_residue_bytes"], 0.0);
    }

    #[test]
    fn bn134_artboard_order_and_committed_fix() {
        run("BN-134");
    }

    #[test]
    fn bn135_keyboard_grab_coached_within_10s() {
        assert!(run("BN-135").metrics["coach_ready_after_ms"] <= 10_000.0);
    }

    #[test]
    fn bn136_spinner_no_badge_and_plot_peek() {
        assert_eq!(run("BN-136").metrics["one_frame_spinner_badges"], 0.0);
    }

    #[test]
    fn every_wave_q_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-129".."BN-137").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-q");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_q").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_q_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
