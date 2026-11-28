//! Wave S · 복잡한 SPA 웹앱 (Shadow DOM · 칸반 · 가상 스크롤 · HTML-in-Canvas · pushState) (BN-145 ~ BN-152).
//!
//! 판정은 premium-discount 엔진이 한다: nav(합치기 이름 물려받기 · 번호 · 뱅크 · 떨림 연타 · 가린 초점 · 모달 범위 · 실시간 마찰 ·
//! 포트폴리오 Quota D · 주소 틀 해시 · 귀책), sds(경합), nms(표 셀), schema(cc). 화면 국소 판독 · 캐럿 추적 · pointercancel 되돌림 ·
//! 가상 스크롤 용기 알아보기 · 안내 문구는 호스트 몫이다.

use std::collections::HashMap;

use premium_discount_nav::{
    inside_modal, obscured_ratio, page_hash, rage_presses, rage_presses_adaptive, unobscure_scroll, BehaviorParams, Episode, FrameContext,
    FrictionAlertStage, FrictionBaselines, GestureParams, KinematicProfile, LiveEpisodeWindow, MarkOutcome, MarkType, Rect, Region, Role, Signal,
    Source, StickyConfig, StickyNumberer, MAX_STEPS, MERGE_IOU,
};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells, TableCellContext};
use premium_discount_schema::envelope::{normalize_cc, CcKind};
use premium_discount_sds::matrix::line_tie_shape;
use premium_discount_sds::TieKind;

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline, with_gesture, Waypoint};
use super::kit::{
    ev, finish, friction_trace, marks_against, nav_cold_start, pacemaker_baselines, quota_d_survival, reduce, region, ACCESSIBLE,
};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::TraceSink;

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-145", bn_145),
    ("BN-146", bn_146),
    ("BN-147", bn_147),
    ("BN-148", bn_148),
    ("BN-149", bn_149),
    ("BN-150", bn_150),
    ("BN-151", bn_151),
    ("BN-152", bn_152),
];

const W: &str = "W25";

// ---------------------------------------------------------------------------------------------------------------- helpers

fn vision(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Vision, score: 0.8, ..region(anchor, role, name, rect) }
}

fn cx(screen_key: &str, now_ms: i64) -> FrameContext {
    FrameContext { screen_key: Some(screen_key.into()), now_ms, ..FrameContext::default() }
}

fn step_index(run: &premium_discount_nav::Run, wp: &Waypoint) -> usize {
    run.steps.iter().position(|s| s.hash == step_ref(W, wp).hash).unwrap_or(usize::MAX)
}

/// 귀책: 병목 스텝 하나에만 마찰을 심었을 때 그 스텝만 귀책인가 (마스크, 순항 귀책 수)
fn only_bottleneck(sink: &mut TraceSink, run: &premium_discount_nav::Run, d: usize, trouble: &[Signal]) -> (bool, u16, usize) {
    let zs = friction_trace(sink, W, run, &[(d, trouble)], "");
    let outcomes: Vec<premium_discount_nav::StepOutcome> = zs.iter().map(|z| premium_discount_nav::StepOutcome { friction_z: *z, ..Default::default() }).collect();
    let mask = premium_discount_nav::step_fault_mask(&outcomes, 0, false);
    let d_bit = 1u16 << (d - 1);
    let cruise = (0..outcomes.len()).filter(|i| mask & (1 << i) != 0 && *i + 1 != d).count();
    (mask == d_bit && cruise == 0, mask, cruise)
}

/// 실시간 판독이 처음 CoachReady 가 된 시각 (`script` 의 사건을 차례로 넣으며 500 ms 마다 본다)
fn first_coach(baselines: &FrictionBaselines, cc: &str, screen: &str, script: &[(i64, Signal)], until_ms: i64) -> Option<i64> {
    let p = BehaviorParams::default();
    let mut live = LiveEpisodeWindow::new(cc, screen, 0);
    let mut next = 0usize;
    let mut t = 0;
    while t <= until_ms {
        while next < script.len() && script[next].0 <= t {
            live.push_filtered(ev(script[next].0, script[next].1, "#search"), false);
            next += 1;
        }
        live.note_non_pointer_activity(t);
        if live.peek(baselines, t, 0, &p).stage == FrictionAlertStage::CoachReady {
            return Some(t);
        }
        t += 500;
    }
    None
}

// ---------------------------------------------------------------------------------------------------------------- BN-145

const SETTINGS: [&str; 10] = ["저장", "취소", "되돌리기", "알림 설정", "계정 보안", "팀 초대", "결제 수단", "데이터 내보내기", "언어", "도움말"];

/// 3단 Shadow Root: 트리는 버튼 10개를 주지만 aria-labelledby 가 Shadow 경계에서 끊겨 이름이 비었다. 화면 국소 판독이 같은 자리의
/// 아이콘 · 글을 읽는다
fn shadow_buttons() -> Vec<Region> {
    let mut r = Vec::new();
    for (i, label) in SETTINGS.iter().enumerate() {
        let (col, row) = ((i % 5) as f32, (i / 5) as f32);
        let rect = (0.05 + 0.18 * col, 0.30 + 0.20 * row, 0.15, 0.08);
        r.push(region(&format!("app-shell>settings-panel>x-button[{i}]"), Role::Button, "", rect));
        r.push(vision(&format!("ink:btn{i}"), Role::Button, label, (rect.0 + 0.003, rect.1 + 0.002, rect.2 - 0.006, rect.3 - 0.004)));
    }
    r
}

pub fn bn_145(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L2 · L3: the 10 nameless buttons take the names read at their places; 9 on the first page, the 10th behind #0
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (page0, _, banks) = s.update_bank(shadow_buttons(), &HashMap::new(), MERGE_IOU, &cx("settings", 0), 0);
    let (page1, _, _) = s.update_bank(shadow_buttons(), &HashMap::new(), MERGE_IOU, &cx("settings", 400), 1);
    let mut reached: HashMap<String, String> = HashMap::new();
    for n in page0.iter().chain(&page1).filter(|n| n.number.is_some()) {
        reached.insert(n.region.anchor.clone(), n.region.name.clone());
    }
    let named = (0..SETTINGS.len()).filter(|i| reached.get(&format!("app-shell>settings-panel>x-button[{i}]")).map(String::as_str) == Some(SETTINGS[*i])).count();
    out.metric("shadow_button_reach", named as f64 / SETTINGS.len() as f64);
    out.check("shadow_broken_buttons_reached_by_name == 100%", named == SETTINGS.len() && banks == 2, format!("{named}/{} by name, {banks} banks", SETTINGS.len()));
    // L4: two unlabelled gear icons ("설정" · "환경설정") score alike for "설정 열어 줘": ask back, never pick one
    let line: Vec<Vec<f32>> = [0.74f32, 0.73, 0.31, 0.29, 0.33, 0.30, 0.28, 0.32].iter().map(|v| vec![*v]).collect();
    let shape = line_tie_shape(&line, 0, 0.25);
    let (kind, assigned) = match shape {
        Some((k, ..)) => (k, k == TieKind::Decisive),
        None => (TieKind::Flat, false),
    };
    sink.tie(&format!("nav|{W}|톱니 아이콘"), kind, assigned);
    out.check("similar_gear_icons_not_forced", kind != TieKind::Decisive && !assigned, format!("{shape:?}"));
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W25-design-system"), "nav cold start");
    out.host("Shadow 트리와 화면 국소 판독(아이콘 · 글)을 같은 자리로 합쳐 이름을 채운다", "louis-vision lv-screen · raon-zena browser_uia.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-146

pub fn bn_146(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p2) = (ctx.persona("P1"), ctx.persona("P2"));
    // PM-P1: 50 sighted drags (card -> 완료 column) and 3 context-menu detours (no drag): the detour survives (Quota D)
    let drag = [screen("칸반 보드"), with_gesture(press("티켓 카드"), premium_discount_nav::Gesture::SwipeRight), commit("완료 열")];
    let sighted = pacemaker_course(W, &drag, &[1_500, 1_800], 50, 0.10, 0, &mut rng);
    let menu = [screen("칸반 보드"), press("티켓 카드"), press("문맥 메뉴"), commit("상태 변경: 완료")];
    let detour = pacemaker_course(W, &menu, &[2_500, 2_000, 2_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let survival = quota_d_survival(&sighted, &[&detour]);
    out.metric("quota_d_survival_rate", survival);
    out.check("context_menu_detour_quota_d == 1.0", survival == 1.0, format!("{survival}"));
    // L2 · L3: the cancelled drag leaves P2 pressing the stuck card again: tremor bounces (within the spastic window) are one press,
    // not a rage click
    let base = GestureParams::default();
    // the default spastic bounce window (SPASTIC_BOUNCE_MS, 80 ms)
    let profile = KinematicProfile::default();
    let presses = [(0i64, 400.0f32, 300.0f32), (45, 402.0, 301.0), (85, 399.0, 302.0), (130, 401.0, 300.0)];
    let plain = rage_presses(&presses, &base);
    let adapted = rage_presses_adaptive(&presses, &base, &profile);
    out.check("tremor_repress_after_pointercancel_not_rage", plain && !adapted, format!("plain rage {plain}, with the spastic bounce window {adapted}"));
    // PM-P3: the detour course keeps its committed status change through compression, for P1 and P2
    for p in [&p1, &p2] {
        let run = reduce(W, &timeline(&menu, &[2_500.0, 2_000.0, 2_000.0].map(|ms| p.paced_ms(ms)), 0), &detour.steps, &[]);
        let keep = step_ref(W, &menu[3]).hash;
        out.check(&format!("{}_committed_status_change_kept", p.id.to_lowercase()), run.steps.len() <= MAX_STEPS && run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
        let marks = marks_against(&run, &detour, p.rho_u, 0);
        out.check(&format!("{}_detour_no_discount", p.id.to_lowercase()), marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.host("pointercancel 로 반쯤 끌린 카드를 원자적으로 되돌리고, 끝나지 않은 포인터 거래는 마찰로 세지 않는다", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-147

pub fn bn_147(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L4: 20 rows × 12 columns; three cells hold formula errors among hundreds of numbers. Asked by the error, each is found at once
    let months: Vec<String> = (1..=12).map(|m| format!("{m}월")).collect();
    let rows: Vec<String> = (1..=20).map(|r| format!("거래처 {r:02}")).collect();
    let errors = [(3usize, 4usize, "#REF!"), (11, 9, "#VALUE!"), (17, 1, "#DIV/0!")];
    let mut cells: Vec<TableCellContext> = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        for (c, col) in months.iter().enumerate() {
            let label = errors.iter().find(|(er, ec, _)| *er == r && *ec == c).map_or_else(|| format!("{}", 1_000 + (r * 37 + c * 11) % 900), |(_, _, e)| e.to_string());
            cells.push(TableCellContext { table_title: "월별 정산".into(), row_header: row.clone(), col_header: col.clone(), cell_role: "value".into(), raw_label: label });
        }
    }
    let e = HashedNgramEmbedder::default();
    let requests: Vec<Vec<f32>> = errors.iter().map(|(_, _, err)| e.embed(&format!("{err} 오류 칸"))).collect();
    let (got, diags) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
    let found = got.iter().zip(&errors).filter(|(g, (r, c, _))| g.map(|x| x.0) == Some(r * months.len() + c)).count();
    out.metric("formula_error_cells_found", found as f64);
    out.check("formula_error_cells_pinpointed", found == errors.len(), format!("{found}/{} ({got:?})", errors.len()));
    for d in &diags {
        sink.tie(&format!("nav|{W}|월별 정산"), d.tie, d.accepted);
    }
    // PM-P5: sweeping the grid is the cruise; the error cell is the bottleneck
    let path = [screen("정산 격자"), press("머리 3번 정렬"), press("머리 7번 다중 정렬"), press("오류 칸"), commit("수식 고쳐 확정")];
    let ghost = pacemaker_course(W, &path, &[1_500, 1_200, 2_000, 2_500], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_500.0, 1_200.0, 2_000.0, 2_500.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let d = step_index(&run, &path[3]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, &run, d, &[Signal::Retried, Signal::Retried, Signal::Backtracked]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_error_cell_at_fault", only_d, format!("mask {mask:#06b}"));
    out.host("두 번 눌러 인라인 편집에 들어가고 나올 때 '편집 중' · '읽기' 상태를 알린다 (100%)", "raon-zena · louis-vision lv-screen");
    out.host("머리 번호 명령으로 Shift+Click 다중 정렬", "raon-zena browser_uia.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-148

pub fn bn_148(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p2, p5) = (ctx.persona("P2"), ctx.persona("P5"));
    // L1 · L2: a 120 px fixed top bar and a 140 px floating bottom banner on a 1,000 px viewport; Tab walks 12 required fields
    // while the page scrolls under them (no scroll-padding-top)
    let chrome = [Rect::new(0.0, 0.0, 1.0, 0.12).expect("top bar"), Rect::new(0.0, 0.86, 1.0, 0.14).expect("bottom banner")];
    let (mut hidden, mut fixed, mut left_hidden) = (0usize, 0usize, 0usize);
    for k in 0..12 {
        // the field lands where the browser scrolled it: right under the top bar every third time, under the banner every third time
        let y = match k % 3 {
            0 => 0.03,
            1 => 0.88,
            _ => 0.30 + 0.04 * k as f32,
        };
        let field = Rect::new(0.20, y, 0.50, 0.05).expect("field");
        let before = obscured_ratio(&field, &chrome);
        if before > 0.0 {
            hidden += 1;
            if let Some(dy) = unobscure_scroll(&field, &chrome) {
                let moved = Rect::new(field.x, field.y + dy, field.w, field.h).expect("moved field");
                if obscured_ratio(&moved, &chrome) == 0.0 {
                    fixed += 1;
                } else {
                    left_hidden += 1;
                }
            } else {
                left_hidden += 1;
            }
        }
    }
    out.metric("focus_hidden_detected", hidden as f64);
    out.metric("focus_left_hidden_after_scroll", left_hidden as f64);
    out.check("obscured_focus_detected_and_cleared", hidden == 8 && fixed == 8 && left_hidden == 0, format!("hidden {hidden}, cleared {fixed}, left {left_hidden}"));
    // PM-P3: the 12-field form with the committed submit
    let mut course: Vec<Waypoint> = vec![screen("신청 양식")];
    let fields = ["이름", "생년월일", "연락처", "주소", "우편번호", "이메일", "직업", "소득", "계좌", "약관", "동의 확인", "서명"];
    course.extend(fields.iter().map(|f| press(f)));
    course.push(commit("제출"));
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_200 + 150 * (i as i64 % 4)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for p in [&p2, &p5] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| p.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
        let keep = step_ref(W, &course[course.len() - 1]).hash;
        out.check(&format!("{}_committed_submit_kept", p.id.to_lowercase()), run.steps.len() <= MAX_STEPS && run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W25-long-form"), "nav cold start");
    out.host("가린 초점이면 보기 영역을 unobscure_scroll 만큼 옮기거나 배너 접기 자리를 안내", "raon-zena nav_target.rs · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-149

pub fn bn_149(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L3 · L4: 14 paragraphs on the canvas page (both render paths give the same text regions): none is left out of the numbers
    let paragraphs: Vec<Region> = (0..14).map(|i| vision(&format!("ink:para{i}"), Role::Text, &format!("{}번째 문단", i + 1), (0.10, 0.04 + 0.065 * i as f32, 0.80, 0.055))).collect();
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (page0, _, banks) = s.update_bank(paragraphs.clone(), &HashMap::new(), MERGE_IOU, &cx("canvas-doc", 0), 0);
    let (page1, _, _) = s.update_bank(paragraphs.clone(), &HashMap::new(), MERGE_IOU, &cx("canvas-doc", 400), 1);
    let mut seen: Vec<String> = page0.iter().chain(&page1).filter(|n| n.number.is_some()).map(|n| n.region.anchor.clone()).collect();
    seen.sort();
    seen.dedup();
    let in_order = (1..=9u8).all(|k| page0.iter().any(|n| n.number == Some(k) && n.region.anchor == format!("ink:para{}", k - 1)));
    out.metric("paragraphs_reached", seen.len() as f64);
    out.check("paragraph_omission == 0", seen.len() == paragraphs.len() && banks == 2 && in_order, format!("{} of {} in {banks} banks", seen.len(), paragraphs.len()));
    // PM-P2: a look at the comment pane and back is exploration
    let p = BehaviorParams::default();
    let mut b = pacemaker_baselines(&app_hash("W25-canvas-doc"));
    let peek = Episode {
        events: vec![
            ev(0, Signal::Picked, "#para4"),
            ev(1_000, Signal::Hovered, "#comments"),
            ev(5_000, Signal::Backtracked, "#comments"),
            ev(5_800, Signal::Engaged, "#para4"),
            ev(7_000, Signal::Submitted, "#comment"),
        ],
    };
    let d = b.decide(&app_hash("W25-canvas-doc"), "0xcanvas-doc", None, &peek, &p);
    out.check("pm_p2_comment_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &app_hash("W25-canvas-doc"), "0xcanvas-doc-2", &peek, 7_500, &p, "");
    out.host("사이드카 DOM · layoutsubtree 두 방식 모두 실제 입력 캐럿 추적 오차 <= 4 px", "louis-vision lv-screen · lv-doc");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-150

pub fn bn_150(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: Ctrl+F says "0건 일치" for a row that exists off-screen; P1 searches again, rewords, tries once more. The coach must step
    // in before P1 would give up (P1 abandons after 120 s in this script)
    let cc = app_hash("W25-log-viewer");
    let baselines = pacemaker_baselines(&cc);
    let script = [(1_000, Signal::Picked), (6_000, Signal::Retried), (14_000, Signal::Retried), (24_000, Signal::Backtracked), (40_000, Signal::Retried)];
    let coach = first_coach(&baselines, &cc, "0xlog-viewer", &script, 120_000);
    out.metric("coach_ready_after_ms", coach.map_or(f64::NAN, |t| t as f64));
    out.check("false_zero_search_coached_before_abandon", coach.is_some_and(|t| t < 120_000), format!("{coach:?}"));
    // PM-P5 · PM-P8: the search step is the bottleneck; the log viewer is new on this device
    let path = [screen("로그 뷰어"), press("시각 거르개"), press("검색 칸"), press("Row #50,000"), commit("사고 로그 복사")];
    let ghost = pacemaker_course(W, &path, &[1_500, 1_500, 3_000, 2_000], 50, 0.10, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_500.0, 1_500.0, 3_000.0, 2_000.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let d = step_index(&run, &path[2]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, &run, d, &[Signal::Retried, Signal::Retried, Signal::Backtracked]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_search_at_fault", only_d, format!("mask {mask:#06b}"));
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W25-log-viewer-first"), "nav cold start");
    out.host("aria-rowcount 없는 가상 스크롤 용기를 알아보고 앱의 검색 칸 · 시각 거르개 자리로 안내", "raon-zena browser_uia.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-151

/// 예전 www 워커(index.ts, 배포되지 않는 원본)의 규칙: 호스트가 두 단 접미사로 "끝나면" 셋째 낱말까지 cc
fn legacy_two_part_cc(host: &str) -> String {
    let two = ["co.kr", "co.uk", "co.jp", "com.cn", "co.in", "com.mx", "co.id", "com.my", "com.sg", "com.ph", "com.vn"];
    let labels: Vec<&str> = host.split('.').collect();
    let n = labels.len();
    if two.iter().any(|d| host.ends_with(d)) && n >= 3 {
        labels[n - 3..].join(".")
    } else {
        labels[n.saturating_sub(2)..].join(".")
    }
}

pub fn bn_151(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2 · L3: PD's cc is the host (www. dropped); no suffix list is involved, so a ".co.kr" look-alike cannot be misjudged
    let urls = ["https://shop.deco.kr/item/301", "https://www.costco.kr/item/9", "https://SHOP.deco.kr/cart", "https://costco.kr/checkout"];
    let ccs: Vec<String> = urls.iter().filter_map(|u| normalize_cc(u).ok()).filter(|c| c.kind == CcKind::Web).map(|c| c.cc).collect();
    let separated = ccs == ["shop.deco.kr", "costco.kr", "shop.deco.kr", "costco.kr"];
    out.check("sites_keep_their_own_cc", separated, format!("{ccs:?}"));
    // the deployed worker no longer computes this; the original rule would have folded both look-alikes into three labels
    let legacy: Vec<String> = ["shop.deco.kr", "www.costco.kr"].iter().map(|h| legacy_two_part_cc(h)).collect();
    let legacy_wrong = legacy.iter().zip(["deco.kr", "costco.kr"]).filter(|(got, want)| got.as_str() != *want).count();
    out.metric("legacy_two_part_rule_misjudged", legacy_wrong as f64);
    // L4: per-site ledgers: 12 episodes on shop.deco.kr give its baseline; costco.kr still starts cold (no mixing)
    let p = BehaviorParams::default();
    let mut b = pacemaker_baselines("shop.deco.kr");
    let calm = Episode { events: vec![ev(0, Signal::Picked, "#1"), ev(700, Signal::Engaged, "#1")] };
    sink.nav_friction(&mut b, "shop.deco.kr", "0xdeco-cart", &calm, 1_500, &p, "");
    let deco_level = sink.lines().last().and_then(|l| l.resolved_level.clone());
    let costco = b.peek_live("costco.kr", "0xcostco-cart", &calm, &premium_discount_nav::LiveProbeContext { now_ms: 1_500, ..Default::default() }, &p);
    sink.nav_friction(&mut b, "costco.kr", "0xcostco-cart", &calm, 1_500, &p, "");
    let costco_line = sink.lines().last().and_then(|l| l.resolved_level.clone());
    out.check(
        "per_site_ledgers_never_mix",
        deco_level.as_deref() == Some("primary") && costco_line.as_deref() != Some("primary") && costco.screen.level != Some(premium_discount_verdict::Level::Primary),
        format!("deco {deco_level:?}, costco {costco_line:?}"),
    );
    out.host("cc 를 등록 가능한 도메인(deco.kr)으로 묶을지(지금은 호스트 그대로)는 결정할 일", "premium-discount schema envelope.rs · workers/www");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-152

pub fn bn_152(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L1 · L3: pushState without a title or focus change: the variable-ID-stripped path hash still tells the step changed
    let h = |u: &str| page_hash(u);
    let cart = h("https://shop.example/order/12345/cart");
    let shipping = h("https://shop.example/order/12345/shipping");
    let shipping_other = h("https://shop.example/order/67890/shipping");
    out.check(
        "spa_step_change_detected_without_reload",
        cart.is_some() && cart != shipping && shipping == shipping_other,
        format!("cart {cart:?}, shipping {shipping:?}, other order {shipping_other:?}"),
    );
    // L2 · L3: the address modal has no inert: candidates behind it are still in the tree. Numbers stay inside the modal
    let modal = Rect::new(0.25, 0.20, 0.50, 0.55).expect("modal");
    let page = vec![
        region("dlg>addr-home", Role::Button, "집 주소", (0.30, 0.30, 0.40, 0.06)),
        region("dlg>addr-work", Role::Button, "회사 주소", (0.30, 0.38, 0.40, 0.06)),
        region("dlg>new", Role::Link, "새 주소 추가", (0.30, 0.48, 0.20, 0.04)),
        region("dlg>ok", Role::Button, "확인", (0.55, 0.66, 0.15, 0.05)),
        region("footer>terms", Role::Link, "이용약관", (0.05, 0.93, 0.10, 0.03)),
        region("footer>privacy", Role::Link, "개인정보 처리방침", (0.17, 0.93, 0.14, 0.03)),
        region("nav>home", Role::Link, "홈", (0.05, 0.02, 0.08, 0.03)),
        region("cart>coupon", Role::Input, "쿠폰 번호", (0.78, 0.30, 0.18, 0.05)),
    ];
    let (all, _) = StickyNumberer::new(StickyConfig::default()).update(page.clone(), &HashMap::new(), MERGE_IOU, &cx("shipping", 0));
    let (scoped, _) = StickyNumberer::new(StickyConfig::default()).update(inside_modal(page, &modal), &HashMap::new(), MERGE_IOU, &cx("shipping", 0));
    let leak = |v: &[premium_discount_nav::Numbered]| v.iter().filter(|n| n.number.is_some() && !n.region.anchor.starts_with("dlg>")).count();
    out.metric("background_badges_without_scope", leak(&all) as f64);
    out.metric("background_badges", leak(&scoped) as f64);
    out.check("modal_background_badge_leak == 0", leak(&scoped) == 0 && scoped.iter().filter(|n| n.number.is_some()).count() == 4, format!("without the scope {} leaked", leak(&all)));
    // PM-P1: the sighted cart -> shipping course, P1 on the same steps
    let path = [screen("장바구니"), screen("배송지"), press("집 주소"), commit("다음 단계")];
    let ghost = pacemaker_course(W, &path, &[1_500, 2_500, 1_200], 50, 0.10, 0, &mut rng);
    let run = reduce(W, &timeline(&path, &[1_500.0, 2_500.0, 1_200.0].map(|ms| p1.paced_ms(ms)), 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("경로 해시가 바뀌면 새 단계 안내, 모달이 열리면 inside_modal 로 배지 범위를 좁힌다", "raon-zena browser_uia.rs · premium-discount-analytic");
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
    fn bn145_shadow_broken_buttons_named_and_gear_pair_held() {
        assert_eq!(run("BN-145").metrics["shadow_button_reach"], 1.0);
    }

    #[test]
    fn bn146_menu_detour_survives_and_tremor_repress_not_rage() {
        assert_eq!(run("BN-146").metrics["quota_d_survival_rate"], 1.0);
    }

    #[test]
    fn bn147_formula_error_cells_and_bottleneck() {
        assert_eq!(run("BN-147").metrics["formula_error_cells_found"], 3.0);
    }

    #[test]
    fn bn148_obscured_focus_cleared() {
        assert_eq!(run("BN-148").metrics["focus_left_hidden_after_scroll"], 0.0);
    }

    #[test]
    fn bn149_no_paragraph_left_out() {
        assert_eq!(run("BN-149").metrics["paragraphs_reached"], 14.0);
    }

    #[test]
    fn bn150_false_zero_search_coached() {
        assert!(run("BN-150").metrics["coach_ready_after_ms"] < 120_000.0);
    }

    #[test]
    fn bn151_sites_apart_and_ledgers_unmixed() {
        run("BN-151");
    }

    #[test]
    fn bn152_spa_step_hash_and_modal_scope() {
        assert_eq!(run("BN-152").metrics["background_badges"], 0.0);
    }

    #[test]
    fn every_wave_s_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-145".."BN-153").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-s");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_s").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_s_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
