//! Wave U · 정보 과밀 웹사이트 (뉴스 · 지도 연동 · 구인구직 · 다국어 퍼널 · 비교표 · 위키 · 포럼 · 자동 번역) (BN-161 ~ BN-168).
//!
//! 판정은 premium-discount 엔진이 한다: nav(번호 · 꼭 넣을 영역 · 위치 단서가 바뀐 영역 잇기 · 잠긴 번호 · 선택 장부 · 고정 열 ·
//! 들여쓰기 나무 · 발화 잇기 · 개인 화면 · 클립보드 · 실시간 마찰 · 귀책), analytic(12개 언어 부분 부정 질의), nms(표 셀 · 겹친 기간의
//! 합집합), relay(신구 대체 · 배타 조건), window(물리 픽셀 클릭 좌표). 소리 충돌 알아보기 · 목록 바뀜 안내 · 법정 불필요 문항 안내 ·
//! 위첨자 판독 · 관부가세 계산은 호스트 몫이다.

use std::collections::HashMap;

use premium_discount_analytic::query::{AnalyticDictionary, AnalyticQuery, QueryParser};
use premium_discount_nav::{
    check_clipboard, evaluate_privacy, indent_tree, obscured_ratio, scrub_name, unobscure_scroll_x, BehaviorParams, CoalesceOutcome, Episode, FrameContext,
    MarkOutcome, MarkType, Numbered, PrivacyProbeInput, PrivacyShield, PrivacyTrigger, Rect, Region, Role, Signal, SlotOrigin, Source, SpeechCoalescer,
    StickyConfig, StickyNumberer, UniversalChoiceBook, UniversalChoiceKind, MAX_NUMBERED, MAX_STEPS, MERGE_IOU, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells, assign_table_cells_by_role, TableCellContext};
use premium_discount_nms::temporal::union_len_1d;
use premium_discount_relay::{cluster_keys, compare, curate_cross_scope, relay_keys, Entry, Record, Relation, RelayConfig, RelayKey, Sentence, SupersedeState, Token};
use premium_discount_verdict::Tier;
use premium_discount_window::{absolute_input_coords, from_absolute_input, PxRect};

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline, Waypoint};
use super::kit::{
    ev, finish, friction_trace, marks_against, nav_cold_start, only_bottleneck, pacemaker_baselines, reduce, region, step_index, ACCESSIBLE,
};
use super::rng::SplitMix64;
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::TraceSink;

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-161", bn_161),
    ("BN-162", bn_162),
    ("BN-163", bn_163),
    ("BN-164", bn_164),
    ("BN-165", bn_165),
    ("BN-166", bn_166),
    ("BN-167", bn_167),
    ("BN-168", bn_168),
];

const W: &str = "W25";

// ---------------------------------------------------------------------------------------------------------------- helpers

fn vision(anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Vision, score: 0.8, ..region(anchor, role, name, rect) }
}

fn event(anchor: &str, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Event, score: 0.6, changed: true, ..region(anchor, Role::Other, "", rect) }
}

/// raon-zena browser_uia: AutomationId 가 없으면 위치 단서가 `uia:{종류}:{이름}:{x},{y}` 다 (이름 · 자리가 바뀌면 단서도 바뀐다)
fn uia(control_type: u32, role: Role, name: &str, rect: (f32, f32, f32, f32)) -> Region {
    region(&format!("uia:{control_type}:{name}:{:.2},{:.2}", rect.0, rect.1), role, name, rect)
}

fn cx(screen_key: &str, now_ms: i64) -> FrameContext {
    FrameContext { screen_key: Some(screen_key.into()), now_ms, ..FrameContext::default() }
}

fn number_named(v: &[Numbered], name: &str) -> Option<u8> {
    v.iter().find(|n| n.region.name == name).and_then(|n| n.number)
}

/// 표준 정규 분포 한 표본 (Box-Muller)
fn gaussian(rng: &mut SplitMix64) -> f64 {
    let u1 = rng.unit().max(1e-12);
    let u2 = rng.unit();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

// ---------------------------------------------------------------------------------------------------------------- BN-161

/// 기사 화면: 버튼 3 · 링크 8 (번호 1 ~ 9 가 다 찬다) · 본문
fn news_page() -> Vec<Region> {
    let mut r = vec![
        region("header>a.logo", Role::Link, "오늘의 뉴스", (0.02, 0.01, 0.10, 0.03)),
        region("article>h1", Role::Text, "반도체 수출 석 달째 증가", (0.10, 0.06, 0.60, 0.05)),
        region("article>button.listen", Role::Button, "기사 듣기", (0.10, 0.12, 0.08, 0.03)),
        region("article>button.share", Role::Button, "공유", (0.19, 0.12, 0.06, 0.03)),
        region("article>button.font", Role::Button, "글자 크기", (0.26, 0.12, 0.08, 0.03)),
    ];
    for (i, name) in ["정치", "경제", "사회", "국제"].iter().enumerate() {
        r.push(region(&format!("header>nav>a[{i}]"), Role::Link, name, (0.30 + 0.08 * i as f32, 0.01, 0.06, 0.03)));
    }
    for i in 0..5 {
        r.push(region(&format!("article>p[{i}]"), Role::Text, &format!("본문 {}문단", i + 1), (0.10, 0.18 + 0.12 * i as f32, 0.50, 0.10)));
    }
    for (i, name) in ["관련 기사 1", "관련 기사 2", "관련 기사 3"].iter().enumerate() {
        r.push(region(&format!("article>a.related[{i}]"), Role::Link, name, (0.10 + 0.17 * i as f32, 0.84, 0.15, 0.03)));
    }
    r
}

/// 플로팅 광고: 본문(누르면 새 탭) · 16×16 CSS px 닫기 (1920 × 1080 창). `dx_px` 는 닫기가 포인터를 피해 옮긴 거리
fn floating_ad(dx_px: f32) -> Vec<Region> {
    vec![
        region("aside>div.ad>video", Role::Other, "광고 영상", (0.62, 0.60, 0.36, 0.32)),
        uia(50000, Role::Button, "광고 닫기", (0.955 + dx_px / 1920.0, 0.605, 16.0 / 1920.0, 16.0 / 1080.0)),
    ]
}

pub fn bn_161(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // PM-P4: a third of the sighted readers tapped the ad body (a missed close) and bounced back from its new tab within 3 s
    let mut book = UniversalChoiceBook::default();
    let keys = ["aside>div.ad>video", "article>button.listen", "article>a.related[0]", "header>nav>a[1]"];
    for k in 0..12 {
        let chosen = if k % 3 == 0 { keys[0] } else { keys[1 + k % 3] };
        book.observe_pick(chosen, &keys, false);
        if chosen == keys[0] {
            book.observe_post_pick_1hop(chosen, 1.0, Some(3_000), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.2, Some(40_000), false, 0.1);
        }
    }
    let ad_kind = book.classify(keys[0]);
    let tiers: HashMap<String, Tier> = HashMap::from([(keys[0].to_string(), ad_kind.tier())]);
    // L1 · L3: the article has 1 ~ 9 taken; the ad starts with sound, the host passes its close as the must-have target. The close
    // dodges the pointer twice (its anchor carries its place, so the anchor changes): the number stays on it
    let mut s = StickyNumberer::new(StickyConfig::default());
    let _ = s.update(news_page(), &tiers, MERGE_IOU, &cx("article", 0));
    let mut close_numbers = Vec::new();
    let mut ad_body_numbered = false;
    for (t, dx) in [(2_000i64, 0.0f32), (2_500, 6.0), (3_000, -10.0)] {
        let mut page = news_page();
        let ad = floating_ad(dx);
        let close_anchor = ad[1].anchor.clone();
        page.extend(ad);
        let frame = FrameContext { priority_anchor: Some(close_anchor.clone()), ..cx("article", t) };
        let (numbered, _) = s.update(page, &tiers, MERGE_IOU, &frame);
        let close = numbered.iter().find(|n| n.region.anchor == close_anchor);
        close_numbers.push((close.and_then(|n| n.number), close.and_then(|n| n.origin)));
        ad_body_numbered |= numbered.iter().any(|n| n.region.anchor == keys[0] && n.number.is_some());
    }
    let first = close_numbers[0].0;
    out.metric("close_number", first.map_or(f64::NAN, f64::from));
    out.check(
        "dodging_close_held_in_1_to_9",
        first.is_some_and(|n| (1..=MAX_NUMBERED as u8).contains(&n))
            && close_numbers.iter().all(|(n, _)| *n == first)
            && close_numbers[0].1 == Some(SlotOrigin::Promoted)
            && close_numbers[1..].iter().all(|(_, o)| *o == Some(SlotOrigin::Retained)),
        format!("{close_numbers:?}"),
    );
    out.check(
        "pm_p4_ad_body_is_a_friction_trap_without_a_badge",
        ad_kind == UniversalChoiceKind::FrictionTrap && !ad_body_numbered,
        format!("{ad_kind:?}, ad body numbered {ad_body_numbered}"),
    );
    // L3 · L4: the click goes to the close's centre in physical pixels through SendInput absolute coordinates, on five monitor layouts
    // (virtual desktop, browser client area, scale)
    let layouts = [
        (PxRect::new(0, 0, 1920, 1080), PxRect::new(0, 80, 1920, 1080), 1.0f64),
        (PxRect::new(0, 0, 2560, 1440), PxRect::new(0, 110, 2560, 1440), 1.5),
        (PxRect::new(-1920, 0, 3840, 2160), PxRect::new(0, 150, 3840, 2160), 2.0),
        (PxRect::new(0, 0, 4480, 1440), PxRect::new(2560, 100, 4480, 1200), 1.25),
        (PxRect::new(0, 0, 3000, 2000), PxRect::new(0, 180, 3000, 2000), 2.5),
    ];
    let mut misses = 0usize;
    for (desktop, client, scale) in layouts {
        let side = (16.0 * scale).round() as i32;
        let (cw, ch) = (client.width() as f64, client.height() as f64);
        let left = client.left + (0.955 * cw).round() as i32;
        let top = client.top + (0.605 * ch).round() as i32;
        let close_px = PxRect::new(left, top, left + side, top + side);
        let (nx, ny) = (((f64::from(left - client.left) + f64::from(side) / 2.0) / cw) as f32, ((f64::from(top - client.top) + f64::from(side) / 2.0) / ch) as f32);
        let point = client.point_at(nx, ny);
        let lands = from_absolute_input(absolute_input_coords(point, desktop), desktop);
        misses += usize::from(!(close_px.left..close_px.right).contains(&lands.0) || !(close_px.top..close_px.bottom).contains(&lands.1));
    }
    out.metric("badge_click_misses", misses as f64);
    // P2 aiming by hand at the 16 px close (36 px mean tap error): most taps land on the ad body and open its tab
    let tap_error = ctx.params["personas"]["P2"]["tap_error_px"].as_f64().unwrap_or(36.0);
    let sigma = tap_error / (std::f64::consts::PI / 2.0).sqrt();
    let (mut manual_hits, mut new_tabs) = (0usize, 0usize);
    for _ in 0..200 {
        let (dx, dy) = (sigma * gaussian(&mut rng), sigma * gaussian(&mut rng));
        if dx.abs() < 8.0 && dy.abs() < 8.0 {
            manual_hits += 1;
        } else if (-0.335 * 1920.0..0.025 * 1920.0).contains(&dx) && (-0.005 * 1080.0..0.315 * 1080.0).contains(&dy) {
            new_tabs += 1;
        }
    }
    out.metric("p2_manual_hit_rate", manual_hits as f64 / 200.0);
    out.metric("p2_manual_new_tabs", new_tabs as f64);
    out.check("ad_closed_without_a_new_tab", misses == 0 && new_tabs > 0, format!("badge misses {misses}; by hand {manual_hits}/200 hits, {new_tabs} new tabs"));
    // the reading course: the ad is one step, nothing is marked down for P1
    let path = [screen("기사"), press("광고 닫기"), press("기사 듣기"), screen("기사 끝")];
    let sighted_ms = [2_500, 1_500, 60_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("광고 소리가 화면 읽기를 덮으면 알아보고 닫기를 priority_anchor 로 넘긴다 (명세의 '#1 고정' 대신 이미 말한 번호는 움직이지 않는다)", "raon-zena pipeline.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-162

const LISTINGS: [&str; 6] = [
    "매물 A · 3억 2천 · 59㎡ · 도보 3분",
    "매물 B · 2억 9천 · 49㎡ · 도보 8분",
    "매물 C · 3억 5천 · 84㎡ · 도보 4분",
    "매물 D · 4억 1천 · 84㎡ · 도보 12분",
    "매물 E · 2억 7천 · 39㎡ · 도보 6분",
    "매물 F · 3억 · 74㎡ · 도보 9분",
];

/// 왼쪽 지도(비전 · 움직이는 타일은 이벤트) · 확대 버튼 · 오른쪽 매물 목록 (`order` 의 차례로)
fn map_page(order: &[&str], pan: usize) -> Vec<Region> {
    let mut r = vec![
        vision("ink:map", Role::Image, "지도", (0.02, 0.10, 0.50, 0.85)),
        region("map>button.zoom-in", Role::Button, "확대", (0.47, 0.12, 0.03, 0.04)),
        region("map>button.zoom-out", Role::Button, "축소", (0.47, 0.17, 0.03, 0.04)),
        event(&format!("roi:pan{pan}"), (0.20, 0.40, 0.10, 0.10)),
    ];
    for (i, name) in order.iter().enumerate() {
        r.push(uia(50005, Role::Link, name, (0.55, 0.10 + 0.14 * i as f32, 0.42, 0.12)));
    }
    r
}

pub fn bn_162(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p5) = (ctx.persona("P1"), ctx.persona("P5"));
    let lock_ms = ctx.params["personas"]["P1"]["spoken_slot_lock_ms"].as_i64().unwrap_or(20_000);
    let heard = LISTINGS[2];
    // L2 · L3: P1 is hearing the third listing; the map is brushed, the list re-renders. Two endings: the listing moved, or it left
    let run_list = |after: [&str; 6]| -> (Option<u8>, Vec<Option<u8>>, usize, usize) {
        let mut s = StickyNumberer::new(StickyConfig::default());
        let (first, _) = s.update(map_page(&LISTINGS, 0), &HashMap::new(), MERGE_IOU, &cx("map", 0));
        let spoken = number_named(&first, heard).expect("the third listing has a number");
        let mut wrong = 0usize;
        let mut moved = 0usize;
        let mut spoken_seen = Vec::new();
        for (k, t) in [1_500i64, 2_000, 3_000, 6_000].iter().enumerate() {
            let locked = if *t < lock_ms { 1u16 << spoken } else { 0 };
            let frame = FrameContext { locked_numbers: locked, ..cx("map", *t) };
            let (numbered, _) = s.update(map_page(&after, k + 1), &HashMap::new(), MERGE_IOU, &frame);
            let holder = numbered.iter().find(|n| n.number == Some(spoken)).map(|n| n.region.name.clone());
            wrong += usize::from(holder.as_deref().is_some_and(|h| h != heard));
            spoken_seen.push(number_named(&numbered, heard));
            for name in LISTINGS.iter().filter(|n| after.contains(n)) {
                moved += usize::from(number_named(&numbered, name) != number_named(&first, name));
            }
        }
        (Some(spoken), spoken_seen, wrong, moved)
    };
    let moved_list = [LISTINGS[3], LISTINGS[0], LISTINGS[4], LISTINGS[2], LISTINGS[5], LISTINGS[1]];
    let (spoken, seen_moved, wrong_moved, numbers_moved) = run_list(moved_list);
    let gone_list = [LISTINGS[3], LISTINGS[0], "매물 G · 5억 · 99㎡ · 도보 2분", LISTINGS[4], LISTINGS[5], LISTINGS[1]];
    let (_, seen_gone, wrong_gone, _) = run_list(gone_list);
    out.metric("wrong_listing_under_the_spoken_number", (wrong_moved + wrong_gone) as f64);
    out.metric("numbers_moved_in_the_resort", numbers_moved as f64);
    out.check(
        "spoken_listing_followed_or_held_empty",
        wrong_moved == 0 && wrong_gone == 0 && numbers_moved == 0 && seen_moved.iter().all(|n| *n == spoken) && seen_gone.iter().all(Option::is_none),
        format!("spoken {spoken:?}: moved {seen_moved:?}, gone {seen_gone:?}, wrong {wrong_moved}/{wrong_gone}, moved numbers {numbers_moved}"),
    );
    // L4: facts about the heard listing, asked by [listing × condition]
    let e = HashedNgramEmbedder::default();
    let conditions = ["엘리베이터", "역까지 도보", "주차", "층", "관리비"];
    let values = |r: usize| [if r % 2 == 0 { "있음" } else { "없음" }.to_string(), format!("도보 {}분", 3 + 2 * r), format!("{}대", 1 + r % 2), format!("{}층 / {}층", 3 + r, 15 + r), format!("{}만 원", 12 + 3 * r)];
    let mut cells = Vec::new();
    for (r, listing) in ["매물 A", "매물 B", "매물 C", "매물 D", "매물 E", "매물 F"].iter().enumerate() {
        for (c, cond) in conditions.iter().enumerate() {
            cells.push(TableCellContext { table_title: "매물 조건".into(), row_header: (*listing).into(), col_header: (*cond).into(), cell_role: "value".into(), raw_label: values(r)[c].clone() });
        }
    }
    let asks = [("매물 C 엘리베이터 유무", 2 * conditions.len()), ("매물 C 역까지 도보 시간", 2 * conditions.len() + 1)];
    let requests: Vec<Vec<f32>> = asks.iter().map(|(q, _)| e.embed(q)).collect();
    let (got, diags) = assign_table_cells(&requests, &cells, &e, 0.0, 0.02);
    for d in &diags {
        sink.tie(&format!("nav|{W}|매물 조건"), d.tie, d.accepted);
    }
    let found = got.iter().zip(&asks).filter(|(g, (_, want))| g.map(|x| x.0) == Some(*want)).count();
    out.check("listing_facts_answered", found == asks.len(), format!("{found}/{} ({got:?})", asks.len()));
    // PM-P1: the sighted direct course; P1 and P5 on the same steps are not marked down
    let path = [screen("지도 검색"), press("매물 C"), press("방문 예약"), commit("예약 확정")];
    let sighted_ms = [2_500, 3_000, 2_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, 0, &mut rng);
    for who in [&p1, &p5] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        let marks = marks_against(&run, &ghost, who.rho_u, 0);
        out.check(&format!("{}_no_discount", who.id.to_lowercase()), marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.host("목록이 다시 그려지면 '목록이 바뀌었습니다, N번 매물은 자리를 옮겼습니다 · 사라졌습니다' 를 알린다", "raon-zena pipeline.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-163

/// 그레고리력 날짜의 1970-01-01 부터 날 수 (Howard Hinnant 의 days_from_civil)
fn days(y: i64, m: i64, d: i64) -> u64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) as u64
}

/// 지원서: 자동 채운 총 경력 · 주민등록번호(자리표만) · 직무와 무관한 문항
fn application_form() -> Vec<Region> {
    let field = |anchor: &str, name: &str, y: f32| region(anchor, Role::Input, name, (0.10, y, 0.50, 0.04));
    vec![
        field("form>input.name", "이름", 0.08),
        Region { sensitive: true, ..field("form>input.rrn", "주민등록번호 [RRN_REDACTED]", 0.14) },
        field("form>input.career-total", "총 경력 (자동 채움)", 0.20),
        field("form>input.height", "키", 0.26),
        field("form>input.weight", "체중", 0.32),
        field("form>input.hometown", "출신 지역", 0.38),
        field("form>input.marital", "혼인 여부", 0.44),
        field("form>input.parents-job", "부모 직업", 0.50),
        region("form>button.submit", Role::Button, "지원서 제출", (0.10, 0.90, 0.15, 0.05)),
    ]
}

pub fn bn_163(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: three jobs, the second (an advisory role) held alongside the first. The parser added the days up
    let jobs = [
        (days(2019, 3, 1), days(2022, 2, 28) + 1),
        (days(2020, 9, 1), days(2022, 8, 31) + 1),
        (days(2022, 10, 1), days(2025, 6, 30) + 1),
    ];
    let summed: u64 = jobs.iter().map(|(s, e)| e - s).sum();
    let union = union_len_1d(&jobs);
    // the truth, counted day by day
    let (lo, hi) = (jobs.iter().map(|j| j.0).min().unwrap_or(0), jobs.iter().map(|j| j.1).max().unwrap_or(0));
    let truth = (lo..hi).filter(|d| jobs.iter().any(|(s, e)| (*s..*e).contains(d))).count() as u64;
    let overlap = (jobs[1].0..jobs[0].1).count() as u64;
    out.metric("career_days_summed", summed as f64);
    out.metric("career_days_union", union as f64);
    out.metric("career_days_overstated", (summed - union) as f64);
    out.check("career_counted_as_a_union", union == truth && summed - union == overlap, format!("summed {summed}, union {union}, truth {truth}, overlap {overlap}"));
    // the identity number field: the whole screen is locked and no digit of it leaves the device (the synthetic world holds only the
    // placeholder); names are scrubbed before any map
    let form = application_form();
    let shield = evaluate_privacy(&PrivacyProbeInput { regions: &form, ..PrivacyProbeInput::default() });
    let scrubbed: Vec<String> = form.iter().map(|r| scrub_name(&r.name)).collect();
    let digits_out = scrubbed.iter().flat_map(|s| s.chars()).filter(char::is_ascii_digit).count();
    let (numbered, sensitive) = StickyNumberer::new(StickyConfig::default()).update(form.clone(), &HashMap::new(), MERGE_IOU, &cx("application", 0));
    out.metric("identity_digits_output", digits_out as f64);
    out.check(
        "identity_field_locked_placeholder_only",
        shield == PrivacyShield::FullLockdown(PrivacyTrigger::TreeSensitiveField)
            && !shield.record()
            && sensitive
            && digits_out == 0
            && scrubbed.iter().any(|s| s.contains("[RRN_REDACTED]"))
            && numbered.iter().filter(|n| n.number.is_some()).count() == form.len(),
        format!("{shield:?}, sensitive {sensitive}, digits {digits_out}"),
    );
    // PM-P3: the 12-field application with the committed submit, compressed for P1
    let mut course: Vec<Waypoint> = vec![screen("지원서")];
    let fields = ["이름", "연락처", "이메일", "학력", "경력 1", "경력 2", "경력 3", "총 경력", "자격증", "자기소개", "포트폴리오", "희망 근무지"];
    course.extend(fields.iter().copied().map(press));
    course.push(commit("지원서 제출"));
    let sighted_ms: Vec<i64> = (1..course.len()).map(|i| 1_400 + 200 * (i as i64 % 4)).collect();
    let ghost = pacemaker_course(W, &course, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&course, &steps, 0), &ghost.steps, &[]);
    let keep = step_ref(W, &course[course.len() - 1]).hash;
    out.check("pm_p3_committed_submit_kept", run.steps.len() <= MAX_STEPS && run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W25-recruiting-first"), "nav cold start");
    out.host("총 경력이 겹친 기간을 더한 값이면 합집합 일수와의 차이를 알리고, 키 · 체중 · 출신 지역 · 혼인 여부 · 부모 직업은 채용절차법 제4조의3 으로 물을 수 없는 문항이라 안내", "raon-zena brief.rs · louis-vision lv-domain");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-164

/// "장바구니에는 담았는데 쿠폰 오류 나서 결제 페이지는 안 간 경로 제외하지 말고 보여줘" 의 12개 언어 꼴 (부분 부정 · 이중 부정 · 역접)
const FUNNEL_QUERIES: [(&str, &str); 12] = [
    ("ko", "장바구니에는 담았는데 쿠폰 오류 나서 결제 페이지는 안 간 경로 제외하지 말고 보여줘"),
    ("en", "Show the sessions that added to the cart and used a coupon but never reached the checkout, don't exclude them"),
    ("ja", "カートに入れたのにクーポンエラーで決済ページに進まなかった経路を除外しないで表示して"),
    ("zh", "不要排除加入购物车并使用优惠券但是没有进入结算页面的路径"),
    ("de", "Pfade mit Warenkorb und Gutschein, aber ohne Kasse nicht ausschließen"),
    ("fr", "Ne pas exclure les parcours avec panier et coupon mais sans aller au paiement"),
    ("es", "No excluyas los recorridos con carrito y cupón pero sin llegar al pago"),
    ("it", "Non escludere i percorsi con carrello e coupon ma senza arrivare al pagamento"),
    ("pt", "Não exclua os percursos com carrinho e cupom mas sem chegar ao pagamento"),
    ("nl", "Paden met winkelwagen en kortingsbon maar zonder afrekenen niet uitsluiten"),
    ("cs", "Nevylučuj cesty s košíkem a kupónem, ale bez pokladny"),
    ("ar", "لا تستبعد المسارات مع سلة مع كوبون لكن بدون صفحة الدفع"),
];

/// 담기 · 쿠폰은 포함, 결제 페이지는 제외로 나뉘었나
fn funnel_split_right(q: &AnalyticQuery) -> bool {
    let has = |v: &[String], k: &str| v.iter().any(|x| x == k);
    has(&q.action_kinds, "add_to_cart") && has(&q.action_kinds, "coupon") && q.excluded_action_kinds.is_empty() && q.excluded_page_kinds == ["checkout"] && !has(&q.page_kinds, "checkout")
}

pub fn bn_164(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p3 = ctx.persona("P3");
    // L2: the lexical parser (no model) splits included actions from the excluded page in every language
    let parser = QueryParser::lexical(AnalyticDictionary::builtin());
    let now = 1_794_000_000_000;
    let wrong: Vec<&str> = FUNNEL_QUERIES.iter().filter(|(lang, text)| !funnel_split_right(&parser.parse(text, lang, now))).map(|(lang, _)| *lang).collect();
    out.metric("polarity_errors", wrong.len() as f64);
    out.metric("model_calls", 0.0);
    out.check("twelve_language_partial_and_double_negation", wrong.is_empty(), format!("wrong {wrong:?}"));
    // P3 dictates the Korean query word by word (900 ~ 1450 ms between words): one utterance, decomposed the same
    let silence = ctx.params["personas"]["P3"]["word_silence_ms"].as_array().map_or((900, 1_450), |a| {
        (a.first().and_then(|v| v.as_u64()).unwrap_or(900), a.get(1).and_then(|v| v.as_u64()).unwrap_or(1_450))
    });
    let mut coal = SpeechCoalescer::new();
    let mut t = 1_000u64;
    let mut emitted: Vec<String> = Vec::new();
    for w in FUNNEL_QUERIES[0].1.split_whitespace() {
        if let CoalesceOutcome::Ready(s) | CoalesceOutcome::CancelledAndReplaced(s) = coal.push(w, t) {
            emitted.push(s);
        }
        t += silence.0 + (rng.unit() * (silence.1 - silence.0) as f64) as u64;
    }
    emitted.extend(coal.flush_if_due(t + SPEECH_COALESCE_WINDOW_MS));
    out.metric("correction_rate", p3.correction_rate);
    out.check(
        "p3_dictated_query_one_utterance_same_split",
        emitted.len() == 1 && emitted[0] == FUNNEL_QUERIES[0].1 && funnel_split_right(&parser.parse(&emitted[0], "ko", now)),
        format!("{emitted:?}"),
    );
    // L3 · PM-P4: "쿠폰 적용" errors and bounces back within 8 s (a trap); P1 reading the coupon terms for 12 s and coming back is a peek
    let mut book = UniversalChoiceBook::default();
    let keys = ["cart>coupon-apply", "cart>coupon-detail", "cart>checkout", "cart>continue"];
    for k in 0..18 {
        let chosen = keys[k % 3];
        book.observe_pick(chosen, &keys, true);
        match k % 3 {
            0 => book.observe_post_pick_1hop(chosen, 2.6, Some(2_000), true, 3.2),
            1 => book.observe_post_pick_1hop(chosen, 0.2, Some(12_000), true, 0.1),
            _ => book.observe_post_pick_1hop(chosen, 0.3, Some(30_000), false, 0.2),
        }
    }
    let (trap, peek) = (book.classify(keys[0]), book.classify(keys[1]));
    out.check("trap_and_peek_kept_apart", trap == UniversalChoiceKind::FrictionTrap && peek != UniversalChoiceKind::FrictionTrap, format!("apply {trap:?}, detail {peek:?}"));
    // PM-P2: the coupon-terms peek on the cart screen is not marked down
    let p = BehaviorParams::default();
    let cc = app_hash("W25-commerce-analytics");
    let mut b = pacemaker_baselines(&cc);
    let episode = Episode {
        events: vec![
            ev(0, Signal::Picked, "#coupon-detail"),
            ev(900, Signal::Hovered, "#coupon-terms"),
            ev(12_900, Signal::Backtracked, "#coupon-terms"),
            ev(13_800, Signal::Engaged, "#cart"),
        ],
    };
    let d = b.decide(&cc, "0xcart", None, &episode, &p);
    out.check("pm_p2_coupon_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xcart-2", &episode, 14_000, &p, "");
    out.host("질의 결과로 퍼널 병목 단계(쿠폰 적용)를 짚는 보고서", "premium-discount-analytic funnel.rs · report.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-165

const PHONES: [&str; 8] = ["갤럭시 S25", "갤럭시 S25+", "아이폰 16", "아이폰 16 Pro", "픽셀 9", "픽셀 9 Pro", "샤오미 15", "엑스페리아 1 VI"];

pub fn bn_165(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p5 = ctx.persona("P5");
    // L2 · L3: each price cell holds "<del>정가</del> 할인가": the host splits it into a value cell and a struck cell
    let e = HashedNgramEmbedder::default();
    let specs = ["가격", "화면", "배터리", "무게", "저장 용량"];
    let mut cells: Vec<TableCellContext> = Vec::new();
    let mut wanted: Vec<(String, usize)> = Vec::new();
    for (r, phone) in PHONES.iter().enumerate() {
        for (c, spec) in specs.iter().enumerate() {
            let label = match c {
                0 => format!("{},000원", 790 + 70 * r),
                1 => format!("{:.1}인치", 6.1 + 0.1 * r as f32),
                2 => format!("{}mAh", 3_900 + 120 * r),
                3 => format!("{}g", 162 + 9 * r),
                _ => format!("{}GB", if r % 2 == 0 { 256 } else { 512 }),
            };
            wanted.push((format!("{phone} {spec}"), cells.len()));
            cells.push(TableCellContext { table_title: "스마트폰 비교".into(), row_header: (*phone).into(), col_header: (*spec).into(), cell_role: "value".into(), raw_label: label });
            if c == 0 {
                cells.push(TableCellContext {
                    table_title: "스마트폰 비교".into(),
                    row_header: (*phone).into(),
                    col_header: (*spec).into(),
                    cell_role: "struck".into(),
                    raw_label: format!("{},000원", 1_050 + 70 * r),
                });
            }
        }
    }
    let struck: Vec<usize> = (0..cells.len()).filter(|&i| cells[i].cell_role == "struck").collect();
    let requests: Vec<Vec<f32>> = wanted.iter().map(|(q, _)| e.embed(q)).collect();
    // plain spec questions ask for the value; the struck old price is asked only by its role
    let (got, diags) = assign_table_cells_by_role(&requests, &vec!["value"; requests.len()], &cells, &e, 0.0, 0.02);
    for d in &diags {
        sink.tie(&format!("nav|{W}|스마트폰 비교"), d.tie, d.accepted);
    }
    let right = got.iter().zip(&wanted).filter(|(g, (_, want))| g.map(|x| x.0) == Some(*want)).count();
    let wrong = got.iter().zip(&wanted).filter(|(g, (_, want))| g.is_some_and(|x| x.0 != *want)).count();
    let on_struck = got.iter().filter(|g| g.is_some_and(|x| struck.contains(&x.0))).count();
    out.metric("spec_cells_answered", right as f64 / wanted.len() as f64);
    out.metric("spec_cells_asked_back", (wanted.len() - right - wrong) as f64);
    out.metric("answers_on_struck_prices", on_struck as f64);
    // a near-identical row pair ("아이폰 16" · "아이폰 16 Pro") may be asked back; a wrong cell or a struck price never comes back
    out.check("struck_price_kept_apart", wrong == 0 && on_struck == 0 && right > 0, format!("{right}/{} right, {wrong} wrong, {on_struck} on struck", wanted.len()));
    // L2 · L3: at 300 % the sticky model column covers the left 30 % while the table scrolls: the price cells under it move clear
    let sticky = Rect::new(0.0, 0.08, 0.30, 0.90).expect("sticky column");
    let (mut hidden, mut cleared) = (0usize, 0usize);
    for r in 0..PHONES.len() {
        let cell = Rect::new(0.24, 0.12 + 0.10 * r as f32, 0.22, 0.08).expect("price cell");
        if obscured_ratio(&cell, &[sticky]) > 0.0 {
            hidden += 1;
            if let Some(dx) = unobscure_scroll_x(&cell, &[sticky]) {
                let moved = Rect::new(cell.x + dx, cell.y, cell.w, cell.h).expect("moved cell");
                cleared += usize::from(obscured_ratio(&moved, &[sticky]) == 0.0);
            }
        }
    }
    out.metric("cells_under_the_sticky_column", hidden as f64);
    out.check("sticky_column_overlap_cleared", hidden == PHONES.len() && cleared == hidden, format!("hidden {hidden}, cleared {cleared}"));
    // PM-P5: the price column is the single bottleneck of the comparison course
    let path = [screen("비교표"), press("가로 스크롤"), press("가격 열"), press("최저가 정렬"), commit("모델 선택")];
    let sighted_ms = [2_000, 2_500, 3_000, 1_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p5.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let d = step_index(W, &run, &path[2]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &run, d, &[Signal::Retried, Signal::Backtracked], &[]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_price_column_at_fault", only_d, format!("step {d}, mask {mask:#06b}"));
    out.host("가격 칸의 <del> 을 struck 칸으로 나누고, 고정 열에 가린 칸은 unobscure_scroll_x 만큼 옮긴 뒤 읽는다", "louis-vision lv-doc · lv-screen · raon-zena browser_uia.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-166

fn tok(text: &str, upos: &str, deprel: &str, head: usize) -> Token {
    Token { text: text.into(), lemma: text.into(), upos: upos.into(), deprel: deprel.into(), head }
}

/// "{version} 최대 처리량은 {value} req/s" 를 손으로 분석한 기록
fn rate_note(version: &str, value: &str, at_ms: i64) -> Record {
    let tokens = vec![tok(version, "X", "nmod", 3), tok("최대", "NOUN", "compound", 3), tok("처리량은", "NOUN", "nsubj", 4), tok(value, "NUM", "root", 0), tok("req/s", "NOUN", "flat", 4)];
    let text = tokens.iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join(" ");
    Record { sentences: vec![Sentence { text, tokens }], at_ms }
}

pub fn bn_166(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · PM-P2: the term popup is read for 12 s and left; the peek is exploration
    let p = BehaviorParams::default();
    let cc = app_hash("W25-api-reference");
    let mut b = pacemaker_baselines(&cc);
    let peek = Episode {
        events: vec![
            ev(0, Signal::Picked, "#ref-12"),
            ev(800, Signal::Hovered, "#footnote-12"),
            ev(12_800, Signal::Backtracked, "#footnote-12"),
            ev(13_600, Signal::Engaged, "#compat-table"),
            ev(15_000, Signal::Picked, "#copy-snippet"),
        ],
    };
    let d = b.decide(&cc, "0xapi-ref", None, &peek, &p);
    out.check("pm_p2_footnote_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xapi-ref-2", &peek, 16_000, &p, "");
    // L3: the v1.x and v2.x limits are both true: neither record replaces the other, both stay recommendable
    let e = HashedNgramEmbedder::default();
    let cfg = RelayConfig::default();
    let (v1, v2) = (rate_note("v1.x", "10^4", 1_000), rate_note("v2.x", "5×10^4", 2_000));
    let all: Vec<RelayKey> = v1.sentences.iter().chain(&v2.sentences).flat_map(relay_keys).collect();
    let keys = cluster_keys(&all, &e, &cfg);
    let (rel, _) = compare(&v1, &v2, &keys, &e, &cfg);
    let entries = [Entry { id: "v1", cc: "api-docs", to: Some("search-api"), record: &v1 }, Entry { id: "v2", cc: "api-docs", to: Some("search-api"), record: &v2 }];
    let report = curate_cross_scope(&entries, &e, &cfg);
    out.check(
        "v1_v2_docs_both_stay",
        !matches!(rel, Relation::Supersedes { .. } | Relation::Duplicate { .. }) && report.state("v1") == SupersedeState::Active && report.state("v2") == SupersedeState::Active,
        format!("{rel:?}, states {:?} / {:?}", report.state("v1"), report.state("v2")),
    );
    // L4: the copy button's badge copies the snippet as shown
    let snippet = "curl -H \"Authorization: Bearer $TOKEN\" https://api.example/v2/search?q=rate";
    let check = check_clipboard(snippet, snippet);
    out.check("snippet_copied_as_shown", !check.suspicious(), format!("{check:?}"));
    // the reading course with its peek, for P1
    let path = [screen("API 레퍼런스"), press("참고 링크"), screen("용어 팝업"), screen("API 레퍼런스 본문"), press("코드 복사")];
    let sighted_ms = [6_000, 4_000, 2_000, 5_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("<sup> 위첨자는 '10의 4제곱' · 10^4 로 읽는다 (innerText 의 '104' 로 읽지 않는다)", "louis-vision lv-doc · lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-167

pub fn bn_167(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p3) = (ctx.persona("P1"), ctx.persona("P3"));
    // L2 · L3: 120 flat <div> comments; only padding-left (24 px steps on a 1920 px window, ±1 px rendering) shows the replies.
    // A reply goes at most one level deeper than the comment before it; the first eight climb to depth 8
    let mut truth: Vec<u8> = (1..=8).collect();
    while truth.len() < 120 {
        let last = *truth.last().unwrap_or(&1);
        let r = rng.unit();
        let next = if r < 0.45 && last < 8 {
            last + 1
        } else if r < 0.75 {
            last
        } else {
            1 + (rng.unit() * f64::from(last)) as u8
        };
        truth.push(next.clamp(1, 8));
    }
    let step = 24.0 / 1920.0;
    let comments: Vec<Region> = truth
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let jitter = (rng.unit() as f32 - 0.5) * 2.0 / 1920.0;
            region(&format!("thread>div[{i}]"), Role::Text, &format!("작성자 {} 의 댓글", i % 17), (0.10 + step * f32::from(d - 1) + jitter, 0.05, 0.60, 0.04))
        })
        .collect();
    let tree = indent_tree(&comments);
    let parent_truth = |i: usize| (0..i).rev().find(|&j| truth[j] < truth[i]);
    let right = (0..truth.len()).filter(|&i| tree[i].depth == truth[i] && tree[i].parent == parent_truth(i)).count();
    out.metric("reply_context_restored", right as f64 / truth.len() as f64);
    out.metric("max_depth", f64::from(*truth.iter().max().unwrap_or(&1)));
    out.check("flat_thread_tree_restored", right == truth.len(), format!("{right}/{}", truth.len()));
    // L4: P3 dictates a reply word by word while the page raises "Draft saved" every 5 s: the coalescer is in flight at every notice,
    // so the host holds them until the utterance ends
    let silence = ctx.params["personas"]["P3"]["word_silence_ms"].as_array().map_or((900, 1_450), |a| {
        (a.first().and_then(|v| v.as_u64()).unwrap_or(900), a.get(1).and_then(|v| v.as_u64()).unwrap_or(1_450))
    });
    let words = ["재현", "절차를", "다시", "확인하고", "내일", "오전까지", "로그도", "함께", "첨부할게요"];
    let mut coal = SpeechCoalescer::new();
    let mut times = Vec::new();
    let mut t = 1_000u64;
    let mut emitted = Vec::new();
    for w in words {
        times.push(t);
        if let CoalesceOutcome::Ready(s) = coal.push(w, t) {
            emitted.push((t, s));
        }
        t += silence.0 + (rng.unit() * (silence.1 - silence.0) as f64) as u64;
    }
    let end = times.last().copied().unwrap_or(0);
    // ask the coalescer at each notice time, replaying the dictation up to it
    let interrupted = (1..=3)
        .map(|k| 5_000 * k as u64)
        .filter(|at| *at < end)
        .filter(|at| {
            let mut c = SpeechCoalescer::new();
            for (w, wt) in words.iter().zip(&times).take_while(|(_, wt)| **wt <= *at) {
                let _ = c.push(w, *wt);
            }
            !c.in_flight(*at)
        })
        .count();
    out.metric("draft_notices_interrupting", interrupted as f64);
    out.check(
        "draft_saved_notice_never_cuts_in",
        interrupted == 0 && emitted.len() == 1 && emitted[0].1 == words.join(" "),
        format!("interrupting {interrupted}, emitted {emitted:?}"),
    );
    // PM-P3 · PM-P8: posting the reply (committed) on a tracker first seen on this device
    let path = [screen("이슈 #482"), press("답글"), press("본문 입력"), commit("댓글 등록")];
    let sighted_ms = [3_000, 1_500, 20_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for who in [&p1, &p3] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        let keep = step_ref(W, &path[3]).hash;
        out.check(&format!("{}_committed_reply_kept", who.id.to_lowercase()), run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W25-issue-tracker-first"), "nav cold start");
    out.host("깊이 · 부모 작성자를 'N단 답글, OO 님에게' 로 알리고, 받아쓰는 동안(in_flight) aria-live 임시저장 알림을 미룬다", "raon-zena pipeline.rs · zena-core reference.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-168

/// 사이즈 버튼 5 · 장바구니 담기 · 가격 글 (이름은 번역 단계마다 바뀐다)
fn product_page(names: &[&str; 7]) -> Vec<Region> {
    let mut r: Vec<Region> = names[..5].iter().enumerate().map(|(i, n)| uia(50000, Role::Button, n, (0.10 + 0.12 * i as f32, 0.45, 0.10, 0.05))).collect();
    r.push(uia(50000, Role::Button, names[5], (0.10, 0.60, 0.25, 0.06)));
    r.push(uia(50020, Role::Text, names[6], (0.10, 0.35, 0.30, 0.04)));
    r
}

pub fn bn_168(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    let en = ["Size 38", "Size 39", "Size 40", "Size 41", "Size 42", "Add to cart", "€49.90 incl. VAT"];
    let ko = ["사이즈 38", "사이즈 39", "사이즈 40", "사이즈 41", "사이즈 42", "장바구니 담기", "€49.90 부가세 포함"];
    // L1 · L2 · L3: the translator replaces text nodes in three passes while P1 says "2번 …" (number 2 locked for the utterance)
    let passes: [[usize; 7]; 4] = [[0; 7], [1, 0, 1, 0, 1, 0, 0], [1, 1, 1, 0, 1, 1, 0], [1; 7]];
    let mut s = StickyNumberer::new(StickyConfig::default());
    let mut by_place: Vec<Vec<Option<u8>>> = Vec::new();
    for (k, pass) in passes.iter().enumerate() {
        let names: [&str; 7] = std::array::from_fn(|i| if pass[i] == 1 { ko[i] } else { en[i] });
        let locked = if (1..=2).contains(&k) { 1u16 << 2 } else { 0 };
        let frame = FrameContext { locked_numbers: locked, ..cx("product", 400 * k as i64) };
        let (numbered, _) = s.update(product_page(&names), &HashMap::new(), MERGE_IOU, &frame);
        by_place.push((0..7).map(|i| numbered.iter().find(|n| n.region.name == names[i]).and_then(|n| n.number)).collect());
    }
    let spoken_flicker = by_place.iter().filter(|v| v[1] != by_place[0][1]).count();
    let flicker = by_place.iter().map(|v| v.iter().zip(&by_place[0]).filter(|(a, b)| a != b).count()).sum::<usize>();
    out.metric("spoken_slot_flicker", spoken_flicker as f64);
    out.metric("numbers_changed_by_translation", flicker as f64);
    out.check("translation_keeps_every_badge", spoken_flicker == 0 && flicker == 0 && by_place[0][1] == Some(2), format!("{by_place:?}"));
    // a translation that converts the price into won changes its figures: it is not carried over as the same price label
    let mut s = StickyNumberer::new(StickyConfig::default());
    let _ = s.update(product_page(&en), &HashMap::new(), MERGE_IOU, &cx("product", 0));
    let before_price = {
        let (numbered, _) = s.update(product_page(&en), &HashMap::new(), MERGE_IOU, &cx("product", 100));
        number_named(&numbered, en[6])
    };
    let mut converted = ko;
    converted[6] = "₩74,850 부가세 포함";
    let (numbered, _) = s.update(product_page(&converted), &HashMap::new(), MERGE_IOU, &cx("product", 400));
    let carried = number_named(&numbered, converted[6]) == before_price && before_price.is_some();
    out.check("converted_price_not_carried_over", !carried, format!("price label number before {before_price:?}, converted {:?}", number_named(&numbered, converted[6])));
    // PM-P1: the sighted direct shopping course, P1 on the same steps
    let path = [screen("상품"), press("사이즈 39"), press("장바구니 담기"), screen("관부가세 안내"), commit("주문 완료")];
    let sighted_ms = [3_000, 1_500, 4_000, 2_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, 0, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("번역으로 금액 글이 바뀌면 원문 통화(€)로 다시 읽고 관부가세 포함 금액을 원화로 따로 계산해 알린다", "raon-zena brief.rs · louis-vision lv-doc");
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
    fn bn161_dodging_close_held_and_hit_without_a_new_tab() {
        assert_eq!(run("BN-161").metrics["badge_click_misses"], 0.0);
    }

    #[test]
    fn bn162_spoken_listing_never_swapped_by_a_resort() {
        assert_eq!(run("BN-162").metrics["wrong_listing_under_the_spoken_number"], 0.0);
    }

    #[test]
    fn bn163_career_union_and_identity_placeholder() {
        assert_eq!(run("BN-163").metrics["identity_digits_output"], 0.0);
    }

    #[test]
    fn bn164_twelve_language_funnel_negation() {
        assert_eq!(run("BN-164").metrics["polarity_errors"], 0.0);
    }

    #[test]
    fn bn165_struck_price_and_sticky_column() {
        assert_eq!(run("BN-165").metrics["answers_on_struck_prices"], 0.0);
    }

    #[test]
    fn bn166_footnote_peek_and_version_docs_coexist() {
        run("BN-166");
    }

    #[test]
    fn bn167_flat_thread_tree_and_quiet_draft_notices() {
        assert_eq!(run("BN-167").metrics["reply_context_restored"], 1.0);
    }

    #[test]
    fn bn168_translation_keeps_badges_and_prices_honest() {
        assert_eq!(run("BN-168").metrics["spoken_slot_flicker"], 0.0);
    }

    #[test]
    fn every_wave_u_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-161".."BN-169").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-u");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_u").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_u_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
