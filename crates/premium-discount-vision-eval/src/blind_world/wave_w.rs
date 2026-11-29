//! Wave W · 브라우저 DevTools · 네트워크 프로파일러 · 접근성 인스펙터 퍼널 (BN-177 ~ BN-184).
//!
//! 판정은 premium-discount 엔진이 한다: nav(번호 · 꼭 넣을 영역 · 말한 번호 잠금 · 같은 영역 잇기, 들여쓰기 나무, 자격 증명 값 찾기 ·
//! 인라인 가림 · 자격 증명 표 잠금 · 개인정보 상태 머신, 알림 묶기, 트리 · 픽셀 어긋남, 안쪽 틀 좌표, 바운스, 선택 장부, 실시간 마찰 ·
//! 귀책), nms(플레임 차트 자기 시간), window(물리 픽셀 배지 자리), lv-screen(인라인 픽셀 지우기 · 센서 다시 채우기). 창틀 이동 안내 ·
//! CSS 규칙 점프 · 함수명 호버 판독 · 디버거 정지 줄 번호 낭독은 호스트 몫이다.

use std::collections::HashMap;

use lv_screen::sensor::{LogLumSensor, PurgableSensor};
use premium_discount_nav::{
    evaluate_privacy, evaluate_privacy_inline, group_repeats, indent_tree, rage_presses, rage_presses_adaptive, secret_spans, secret_zones,
    tree_pixel_divergence, BehaviorParams, Episode, FrameContext, GestureParams, KinematicProfile, MarkOutcome, MarkType, Numbered,
    PrivacyProbeInput, PrivacyShield, PrivacyStateMachine, PrivacyTransitionCue, PrivacyTrigger, Rect, Region, Role, Signal, Source, StickyConfig,
    StickyNumberer, SurfaceSignature, UniversalChoiceBook, UniversalChoiceKind, ZeroPixelProbe, GRACE_MS, MERGE_IOU, PRIVACY_PURGE_MS,
};
use premium_discount_nms::spatial::{top_self_time, FlameBar};
use premium_discount_verdict::Tier;
use premium_discount_window::PxRect;

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline};
use super::kit::{
    ev, finish, friction_trace, friction_trace_except, marks_against, nav_cold_start, only_bottleneck, pacemaker_baselines, quota_d_survival, reduce,
    region, step_index, ACCESSIBLE,
};
use super::rng::SplitMix64;
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::TraceSink;

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-177", bn_177),
    ("BN-178", bn_178),
    ("BN-179", bn_179),
    ("BN-180", bn_180),
    ("BN-181", bn_181),
    ("BN-182", bn_182),
    ("BN-183", bn_183),
    ("BN-184", bn_184),
];

const W: &str = "W28";

// ---------------------------------------------------------------------------------------------------------------- helpers

fn vision(anchor: &str, role: Role, rect: (f32, f32, f32, f32)) -> Region {
    Region { source: Source::Vision, score: 0.8, ..region(anchor, role, "", rect) }
}

fn cx(screen_key: &str, now_ms: i64, locked_numbers: u16, priority: Option<&str>) -> FrameContext {
    FrameContext { screen_key: Some(screen_key.into()), now_ms, locked_numbers, priority_anchor: priority.map(str::to_string), ..FrameContext::default() }
}

fn number_of(v: &[Numbered], anchor: &str) -> Option<u8> {
    v.iter().find(|n| n.region.anchor == anchor).and_then(|n| n.number)
}

/// 본 화면에서 다른 창틀 · 화면을 잠깐 보고 돌아온 에피소드 (PeekAndReturn)
fn peek_episode(away: &str, dwell_ms: i64) -> Episode {
    Episode {
        events: vec![
            ev(0, Signal::Picked, "#main"),
            ev(900, Signal::Hovered, away),
            ev(900 + dwell_ms, Signal::Backtracked, away),
            ev(1_800 + dwell_ms, Signal::Engaged, "#main"),
        ],
    }
}

/// 다른 픽셀을 그린 프레임 (1920 × 1080 RGB): 지운 자리를 셀 수 있게 자리마다 다른 값
fn patterned_frame(w: usize, h: usize) -> Vec<u8> {
    (0..w * h).flat_map(|i| [60 + ((i % w * 7 + i / w * 13) % 180) as u8; 3]).collect()
}

/// 창 기준 사각형의 픽셀 범위 (x0, x1, y0, y1)
fn px_box(r: (f32, f32, f32, f32), w: usize, h: usize) -> (usize, usize, usize, usize) {
    let x0 = (r.0 * w as f32).floor() as usize;
    let x1 = ((r.0 + r.2) * w as f32).ceil().min(w as f32) as usize;
    let y0 = (r.1 * h as f32).floor() as usize;
    let y1 = ((r.1 + r.3) * h as f32).ceil().min(h as f32) as usize;
    (x0, x1, y0, y1)
}

/// 범위 안에서 원본과 같은(`same`) · 다른 픽셀 수
fn count_px(now: &[u8], before: &[u8], w: usize, b: (usize, usize, usize, usize), same: bool) -> usize {
    let mut n = 0;
    for y in b.2..b.3 {
        for x in b.0..b.1 {
            let i = (y * w + x) * 3;
            n += usize::from((now[i..i + 3] == before[i..i + 3]) == same);
        }
    }
    n
}

// ---------------------------------------------------------------------------------------------------------------- BN-177

fn host_page() -> Vec<Region> {
    vec![
        region("page>header>a.home", Role::Link, "홈", (0.02, 0.05, 0.06, 0.03)),
        region("page>main>section.summary", Role::Text, "주문 요약", (0.04, 0.18, 0.52, 0.36)),
        region("page>main>button.save", Role::Button, "저장", (0.46, 0.60, 0.10, 0.05)),
    ]
}

/// DevTools Elements 트리: 40단으로 들어가는 요소 줄과, 다섯 군데의 형제 줄 (깊이, 이름)
fn dom_rows() -> Vec<(u8, String)> {
    let mut rows = Vec::new();
    for k in 1..=40u8 {
        rows.push((k, format!("<div class=\"lv-{k}\">")));
        if [5u8, 12, 20, 27, 33].contains(&k) {
            rows.push((k + 1, format!("<span class=\"note-{k}\">")));
        }
    }
    rows
}

/// 그 줄들을 오른쪽 도킹 패널(창 x 0.625 ~ 0.995)에 단마다 12 px 들여 그린 트리 영역 (1920 × 1080, 왼쪽 끝 ±1 px 흔들림).
/// `gen` 은 DevTools 가 줄을 다시 만들 때 바뀌는 위치 단서, `keep` 은 보이는 줄
fn elements_tree(rows: &[(u8, String)], gen: &str, keep: impl Fn(usize) -> bool, rng: &mut SplitMix64) -> Vec<Region> {
    let mut out = Vec::new();
    let mut line = 0usize;
    for (i, (depth, name)) in rows.iter().enumerate() {
        if !keep(i) {
            continue;
        }
        let jitter = (rng.next_u64() % 3) as f32 - 1.0;
        let x = 0.625 + (f32::from(*depth) - 1.0) * 12.0 / 1920.0 + jitter / 1920.0;
        let y = 0.08 + line as f32 * 18.0 / 1080.0;
        out.push(region(&format!("devtools>elements>{gen}>{i}"), Role::Other, name, (x, y, 0.995 - x, 16.0 / 1080.0)));
        line += 1;
    }
    out
}

pub fn bn_177(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    // L3: the Elements tree is 40 levels deep (45 rows with five sibling rows). indent_tree rebuilds every depth and parent from the
    // left offsets (12 px a level, ±1 px), and the broken container is two hops up the breadcrumb from the selected node
    let rows = dom_rows();
    let tree = elements_tree(&rows, "g1", |_| true, &mut rng);
    let nodes = indent_tree(&tree);
    let truth_parent = |i: usize| (0..i).rev().find(|&j| rows[j].0 < rows[i].0);
    let depth_ok = nodes.iter().zip(&rows).filter(|(n, r)| n.depth == r.0).count();
    let parent_ok = (0..rows.len()).filter(|&i| nodes.get(i).is_some_and(|n| n.parent == truth_parent(i))).count();
    let sel = rows.len() - 1;
    let two_up = nodes.get(sel).and_then(|n| n.parent).and_then(|p| nodes.get(p)).and_then(|n| n.parent);
    out.metric("dom_rows", rows.len() as f64);
    out.metric("dom_depths_recovered", depth_ok as f64 / rows.len() as f64);
    out.check(
        "forty_levels_and_the_two_hop_breadcrumb",
        nodes.len() == rows.len() && depth_ok == rows.len() && parent_ok == rows.len() && two_up.map(|i| rows[i].1.as_str()) == Some("<div class=\"lv-38\">"),
        format!("depth {depth_ok}/{n}, parent {parent_ok}/{n}, two hops up {:?}", two_up.map(|i| &rows[i].1), n = rows.len()),
    );
    // L2: F6 moves focus between the page and the docked panel six times. Both panes stay on screen, so the window is one screen and
    // both panes' candidates go in: every number stays where it was. Scoping the candidates to the focused pane loses the page's numbers
    let selected = tree[sel].anchor.clone();
    let mut sticky = StickyNumberer::new(StickyConfig::default());
    let mut seen: Vec<(Option<u8>, Option<u8>)> = Vec::new();
    for f in 0..6i64 {
        let mut cands = host_page();
        cands.extend(tree.iter().cloned());
        let (numbered, _) = sticky.update(cands, &HashMap::new(), MERGE_IOU, &cx("W28-browser-window", f * 700, 0, Some(&selected)));
        seen.push((number_of(&numbered, "page>main>button.save"), number_of(&numbered, &selected)));
    }
    let evaporated = seen.iter().filter(|s| s.0.is_none() || s.1.is_none() || **s != seen[0]).count();
    let mut scoped = StickyNumberer::new(StickyConfig::default());
    let mut scoped_lost = 0usize;
    for f in 0..6i64 {
        let (key, cands) = if f % 2 == 1 { ("devtools://devtools/elements", tree.clone()) } else { ("https://app.example/orders", host_page()) };
        let (numbered, _) = scoped.update(cands, &HashMap::new(), MERGE_IOU, &cx(key, f * 700, 0, Some(&selected)));
        scoped_lost += usize::from(number_of(&numbered, "page>main>button.save") != seen[0].0);
    }
    out.metric("pane_switch_evaporations", evaporated as f64);
    out.metric("pane_scoped_evaporations", scoped_lost as f64);
    out.check(
        "pane_switch_keeps_every_number",
        evaporated == 0 && seen[0].0.is_some() && seen[0].1.is_some(),
        format!("{:?}; scoped to the focused pane, 저장 loses its number {scoped_lost}/6", seen[0]),
    );
    // L4: a MutationObserver re-renders the subtree under lv-20 four times (collapsed, rebuilt with new anchors, a row above removed so
    // everything below shifts, rebuilt again) while the selected node's number, just spoken, is locked for 20 s
    let spoken = seen[0].1.unwrap_or(0);
    let lock = if spoken > 0 { 1u16 << spoken } else { 0 };
    let fold = rows.iter().position(|r| r.1 == "<div class=\"lv-21\">").unwrap_or(rows.len());
    let frames = [
        elements_tree(&rows, "g1", |i| i < fold, &mut rng),
        elements_tree(&rows, "g2", |_| true, &mut rng),
        elements_tree(&rows, "g2", |i| i != 3, &mut rng),
        elements_tree(&rows, "g3", |_| true, &mut rng),
    ];
    let (mut flicker, mut taken, mut visible) = (0usize, 0usize, 0usize);
    for (f, tr) in frames.iter().enumerate() {
        let now = 4_200 + f as i64 * 1_500;
        let sel_anchor = tr.iter().find(|r| r.name == rows[sel].1).map(|r| r.anchor.clone());
        let mut cands = host_page();
        cands.extend(tr.iter().cloned());
        let (numbered, _) = sticky.update(cands, &HashMap::new(), MERGE_IOU, &cx("W28-browser-window", now, lock, sel_anchor.as_deref()));
        match &sel_anchor {
            Some(a) => {
                visible += 1;
                flicker += usize::from(number_of(&numbered, a) != Some(spoken));
            }
            None => taken += numbered.iter().filter(|n| n.number == Some(spoken)).count(),
        }
    }
    out.metric("spoken_slot_flicker", flicker as f64);
    out.check(
        "mutation_keeps_the_spoken_number",
        spoken > 0 && visible == 3 && flicker == 0 && taken == 0,
        format!("#{spoken}: flicker {flicker} over {visible} visible frames, taken while folded {taken}"),
    );
    // PM-P2: the page -> DevTools -> page round trip is a peek, not friction on the form
    let p = BehaviorParams::default();
    let cc = app_hash("W28-webapp");
    let mut b = pacemaker_baselines(&cc);
    let episode = peek_episode("#devtools", 14_000);
    let d = b.decide(&cc, "0xwebapp-form", None, &episode, &p);
    out.check("pm_p2_devtools_round_trip_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xwebapp-form-2", &episode, 16_000, &p, "");
    out.host("창 전체를 한 화면 키로 두고 두 창틀(페이지 · DevTools)의 후보를 함께 넘긴다 (초점 창틀로 좁히면 페이지 번호가 사라진다)", "raon-zena browser_uia.rs");
    out.host("F6 창틀 이동 안내 · 브레드크럼 2홉 낭독 · 스타일을 고친 뒤 페이지로 초점 돌려주기", "raon-zena");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-178

const OAUTH_TOKEN: &str = "eyJhbGciOiJSUzI1NiIsImtpZCI6IjIwMjYtMTEifQ.eyJzdWIiOiJ1c3ItNDQxIiwic2NvcGUiOiJldmFsOndyaXRlIn0.Zm9vYmFyLXNpZ25hdHVyZS12YWx1ZS0xMjM0NTY";

/// Network 패널: 요청 목록 (120개 가운데 보이는 22줄) + 고른 OPTIONS 요청의 머리글 창. 머리글 창의 토큰 줄 번호도 돌려준다
fn network_panel(rng: &mut SplitMix64) -> (Vec<Region>, usize) {
    let mut v = Vec::new();
    for i in 0..22 {
        let (name, status) = match i {
            7 => ("OPTIONS /v1/evaluations".to_string(), "204"),
            8 => ("POST /v1/evaluations".to_string(), "201"),
            13 => ("OPTIONS /v1/evaluations (origin https://evil.example)".to_string(), "405"),
            17 => (format!("GET /oauth/callback?access_token={OAUTH_TOKEN}"), "302"),
            _ => (format!("GET /v1/items?page={i}"), "200"),
        };
        let ms = 40 + (rng.next_u64() % 160) + if i == 8 { 1_840 } else { 0 };
        v.push(region(&format!("network>row{i}"), Role::Text, &format!("{name} {status} xhr {ms} ms"), (0.01, 0.12 + i as f32 * 0.03, 0.40, 0.025)));
    }
    let headers = [
        "Request URL: https://api.example.com/v1/evaluations".to_string(),
        "Request Method: OPTIONS".to_string(),
        "Status Code: 204 No Content".to_string(),
        "access-control-allow-origin: tauri://localhost".to_string(),
        "access-control-allow-methods: POST, OPTIONS".to_string(),
        "access-control-allow-headers: content-type, x-oauth-token".to_string(),
        "origin: tauri://localhost".to_string(),
        format!("x-oauth-token: {OAUTH_TOKEN}"),
        "sec-fetch-mode: cors".to_string(),
    ];
    let token_at = v.len() + 7;
    for (k, h) in headers.iter().enumerate() {
        v.push(region(&format!("network>headers>{k}"), Role::Text, h, (0.55, 0.12 + k as f32 * 0.03, 0.44, 0.025)));
    }
    (v, token_at)
}

pub fn bn_178(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p3) = (ctx.persona("P1"), ctx.persona("P3"));
    // L3 · L4: the request headers show the real token, and one row of the list carries a token in its address. Each value gets an inline
    // zone of its own; the allowed origin, the allow-headers line that names the header, and every status stay readable
    let (panel, token_at) = network_panel(&mut rng);
    let secret_rows: Vec<usize> = (0..panel.len()).filter(|&i| !secret_spans(&panel[i].name).is_empty()).collect();
    let zones = secret_zones(&panel);
    let probe = PrivacyProbeInput { regions: &panel, ..PrivacyProbeInput::default() };
    let before = evaluate_privacy(&probe);
    let shield = evaluate_privacy_inline(&probe, &zones);
    let kept = shield.redact(panel.clone());
    let plain: Vec<&Region> = panel.iter().enumerate().filter(|(i, _)| !secret_rows.contains(i)).map(|(_, r)| r).collect();
    let readable = plain.iter().filter(|r| kept.iter().any(|k| k.anchor == r.anchor)).count();
    let statuses = ["204 No Content", " 405 ", "access-control-allow-origin: tauri://localhost"].iter().all(|s| kept.iter().any(|k| k.name.contains(s)));
    out.metric("secret_regions", secret_rows.len() as f64);
    out.metric("readable_plain_regions", readable as f64 / plain.len() as f64);
    out.check(
        "token_values_masked_inline_rest_readable",
        secret_rows == [17, token_at]
            && zones.len() == 2
            && before == PrivacyShield::Clear
            && matches!(shield, PrivacyShield::PartialRedaction { .. })
            && shield.record()
            && readable == plain.len()
            && statuses,
        format!("secret rows {secret_rows:?}, zones {}, before {before:?}, after {shield:?}, readable {readable}/{}", zones.len(), plain.len()),
    );
    // the token's pixels are all overwritten (residue 0 B). lv-screen zeroes whole NaFlex patches (256 patches: a 21 x 12 grid on 16:9),
    // so the lines sharing those patches go dark too, but nothing outside them; InlineFlat takes fewer patches than a floating shadow
    let (w, h) = (1920usize, 1080usize);
    let original = patterned_frame(w, h);
    let mut rgb = original.clone();
    let policy_zones = |policy: lv_screen::MarginPolicy| -> Vec<((f32, f32, f32, f32), lv_screen::MarginPolicy)> { zones.iter().map(|z| ((z.rect.x, z.rect.y, z.rect.w, z.rect.h), policy)).collect() };
    let inline_patches = lv_screen::redact_rgb_for_naflex_with_policy(&mut rgb, w, h, &policy_zones(lv_screen::MarginPolicy::InlineFlat), 256, &lv_screen::Preprocess::RAON_VE);
    let mut shadowed = original.clone();
    let shadow_patches = lv_screen::redact_rgb_for_naflex_with_policy(&mut shadowed, w, h, &policy_zones(lv_screen::MarginPolicy::FloatingShadow), 256, &lv_screen::Preprocess::RAON_VE);
    let line = &panel[token_at];
    let chars = line.name.chars().count() as f32;
    let value_x = line.rect.x + line.rect.w * (15.0 / chars);
    let token_box = px_box((value_x, line.rect.y, line.rect.x + line.rect.w - value_x, line.rect.h), w, h);
    let residue = count_px(&rgb, &original, w, token_box, true);
    let residue_before = count_px(&original, &original, w, token_box, true);
    // regions two patch rows away from both zones, or a patch column apart, keep every pixel
    let near = |r: &Rect, z: &Rect| {
        let dy = (r.y + r.h / 2.0 - (z.y + z.h / 2.0)).abs();
        let gap_x = (z.x - (r.x + r.w)).max(r.x - (z.x + z.w));
        dy < 2.0 / 12.0 && gap_x < 1.0 / 21.0
    };
    let far: Vec<&Region> = panel.iter().filter(|r| !zones.iter().any(|z| near(&r.rect, &z.rect))).collect();
    let far_touched: usize = far.iter().map(|r| count_px(&rgb, &original, w, px_box((r.rect.x, r.rect.y, r.rect.w, r.rect.h), w, h), false)).sum();
    out.metric("token_residue_px", residue as f64);
    out.metric("token_residue_px_without_zones", residue_before as f64);
    out.metric("masked_patches_inline", inline_patches.len() as f64);
    out.metric("masked_patches_floating_shadow", shadow_patches.len() as f64);
    out.check(
        "token_patches_zeroed_rest_of_the_screen_untouched",
        residue == 0 && residue_before > 0 && far_touched == 0 && !far.is_empty() && inline_patches.len() < shadow_patches.len(),
        format!(
            "residue {residue} (without zones {residue_before}); {} far regions, pixels touched {far_touched}; patches inline {} vs shadow {}",
            far.len(),
            inline_patches.len(),
            shadow_patches.len()
        ),
    );
    // PM-P5: the preflight step is the single bottleneck of the CORS course, for P1 and for P3
    let path = [screen("Network 탭"), press("요청 목록"), press("OPTIONS /evaluations"), press("Headers"), commit("CORS 원인 정리")];
    let sighted_ms = [2_000, 4_000, 3_000, 2_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for who in [&p1, &p3] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        let d = step_index(W, &run, &path[2]);
        let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &run, d, &[Signal::Retried, Signal::Backtracked], &[]);
        out.check(&format!("pm_p5_{}_only_the_preflight_at_fault", who.id.to_lowercase()), only_d && cruise == 0, format!("step {d}, mask {mask:#06b}"));
    }
    out.host("CORS 설명: Allow-Origin 은 tauri://localhost 만 허용, evil.example 사전 요청은 Allow-Origin 없이 405 (workers/www util.rs ALLOWED_ORIGINS 와 같은 규칙)", "raon-zena · premium-discount workers/www");
    out.host("<canvas> 워터폴 막대를 요청 줄과 이어 TTFB 병목(POST /v1/evaluations 1.8 s)을 읽는다", "louis-vision lv-screen · raon-zena");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-179

/// 메인 스레드 플레임 차트: 작업 120개(깊이 0, 100 ms 마다 90 ms) 밑에 함수 호출 · 앱 함수 사슬 · 잎. 병목 잎 다섯은 자기 시간이
/// 36 ~ 60 ms 이고, 다른 잎은 4 ~ 12 ms, 사슬 막대는 양쪽 1 ms 씩만 자기 시간이다. 이름은 호버로만 보인다(호스트가 읽는다)
struct Profile {
    bars: Vec<FlameBar>,
    names: Vec<String>,
    heavy: Vec<usize>,
}

fn flame_profile(rng: &mut SplitMix64) -> Profile {
    const FUNCS: [&str; 10] = ["renderList", "computeLayout", "parseJSON", "diffTree", "hydrate", "formatPrice", "applyFilters", "measureText", "sortRows", "fetchRetry"];
    let heavy_tasks = [(7usize, 60.0f32), (23, 52.0), (41, 47.0), (66, 41.0), (88, 36.0)];
    let mut p = Profile { bars: Vec::new(), names: Vec::new(), heavy: Vec::new() };
    let push = |p: &mut Profile, depth: u16, start: f32, end: f32, name: String| {
        p.bars.push(FlameBar { depth, start, end });
        p.names.push(name);
        p.bars.len() - 1
    };
    for t in 0..120usize {
        let t0 = t as f32 * 100.0;
        push(&mut p, 0, t0, t0 + 90.0, "Task".into());
        push(&mut p, 1, t0 + 1.0, t0 + 89.0, "Function Call".into());
        let chain = 6 + (rng.next_u64() % 5) as u16;
        let (mut a, mut b) = (t0 + 2.0, t0 + 88.0);
        for d in 0..chain {
            push(&mut p, 2 + d, a, b, FUNCS[(t + d as usize) % FUNCS.len()].to_string());
            a += 1.0;
            b -= 1.0;
        }
        let depth = 2 + chain;
        if let Some((_, heavy)) = heavy_tasks.iter().find(|(k, _)| *k == t) {
            let i = push(&mut p, depth, a, a + heavy, format!("{}::hot", FUNCS[t % FUNCS.len()]));
            p.heavy.push(i);
            a += heavy;
        }
        // the rest of the chain's span is split into small leaves of 4 ~ 12 ms
        while b - a >= 4.0 {
            let w = (4.0 + (rng.next_u64() % 9) as f32).min(b - a);
            push(&mut p, depth, a, a + w, "(anonymous)".into());
            a += w + 0.5;
        }
    }
    p
}

pub fn bn_179(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p5 = ctx.persona("P5");
    // L2 · L4: the canvas flame chart at 300 % (0.45 px a ms): the vision pass reads each bar's depth and pixel extent (rounded, bars
    // under 1 px dropped). The engine ranks bars by self time; the widest bars (tasks, function calls) have almost none
    let profile = flame_profile(&mut rng);
    let px_per_ms = 0.45f32;
    let mut kept_index = Vec::new();
    let mut seen_bars = Vec::new();
    for (i, b) in profile.bars.iter().enumerate() {
        let (s, e) = ((b.start * px_per_ms).round(), (b.end * px_per_ms).round());
        if e - s >= 1.0 {
            seen_bars.push(FlameBar { depth: b.depth, start: s, end: e });
            kept_index.push(i);
        }
    }
    let top: Vec<(usize, f32)> = top_self_time(&seen_bars, 5).into_iter().map(|(i, share)| (kept_index[i], share)).collect();
    let hits = top.iter().filter(|(i, _)| profile.heavy.contains(i)).count();
    let mut widest: Vec<usize> = (0..seen_bars.len()).collect();
    widest.sort_by(|&a, &b| (seen_bars[b].end - seen_bars[b].start).total_cmp(&(seen_bars[a].end - seen_bars[a].start)));
    let naive_hits = widest.iter().take(5).filter(|i| profile.heavy.contains(&kept_index[**i])).count();
    let slots: Vec<String> = top.iter().map(|(i, share)| format!("[깊이 {} × {:.1}% × {}]", profile.bars[*i].depth, share * 100.0, profile.names[*i])).collect();
    out.metric("flame_bars", seen_bars.len() as f64);
    out.metric("top5_self_time_hits", hits as f64 / 5.0);
    out.metric("widest_bar_hits", naive_hits as f64 / 5.0);
    out.check(
        "top5_bottlenecks_by_self_time",
        seen_bars.len() >= 2_000 && hits == 5 && naive_hits == 0 && slots.iter().all(|s| s.contains("::hot")),
        format!("{} bars; {slots:?}; widest-five hits {naive_hits}", seen_bars.len()),
    );
    // L3: pendulum panning at 300 % (chart <-> source) folds into the pacemakers' course after the TTS switch
    let ghost_path = [screen("Performance 녹화"), press("플레임 차트"), press("병목 막대"), commit("소스 줄 열기")];
    let ghost = pacemaker_course(W, &ghost_path, &[2_000, 4_000, 3_000], 50, 0.10, 0, &mut rng);
    let path = [screen("Performance 녹화"), press("플레임 차트"), press("병목 막대"), press("플레임 차트"), press("병목 막대"), commit("소스 줄 열기")];
    let t = |s: f64| p5.paced_ms(s);
    let run = reduce(W, &timeline(&path, &[t(2_000.0), t(4_000.0), t(1_500.0), t(1_500.0), t(3_000.0)], 0), &ghost.steps, &[]);
    out.check("pendulum_panning_folds", run.course == ghost.course, format!("{} steps", run.steps.len()));
    // PM-P1: 50 sighted hover runs and 3 slot-query detours: the detour survives (Quota D) and is not marked down for P5's pace
    let detour_path = [screen("Performance 녹화"), press("병목 슬롯 질의"), press("슬롯 1"), commit("소스 줄 열기")];
    let detour = pacemaker_course(W, &detour_path, &[2_000, 3_500, 2_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let survival = quota_d_survival(&ghost, &[&detour]);
    let p5_run = reduce(W, &timeline(&detour_path, &[t(2_000.0), t(3_500.0), t(2_000.0)], 0), &detour.steps, &[]);
    let marks = marks_against(&p5_run, &detour, p5.rho_u, 0);
    out.metric("quota_d_survival_rate", survival);
    out.check(
        "pm_p1_slot_detour_survives_and_is_not_marked_down",
        survival == 1.0 && marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)),
        format!("survival {survival}, marks {marks:?}"),
    );
    friction_trace(&mut sink, W, &run, &[(2, &[Signal::Rescrolled { times: 2 }])], "");
    out.host("TTS 로 바꾼 뒤 앞선 진자 패닝 감점 면제 + SpokenSlotLock(20s) 승계", "raon-zena zena-core nav_target.rs");
    out.host("고른 막대 다섯에만 마우스를 올려 함수명을 읽고 [깊이 × 점유율 × 함수명] 으로 낭독, 소스 줄로 이동", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-180

fn console_rows(expanded: bool) -> Vec<Region> {
    let mut v = vec![
        region("console>group0", Role::Text, "같은 오류 142번: GET https://api.example.com/v1/sync net::ERR_CONNECTION_REFUSED", (0.02, 0.10, 0.90, 0.04)),
        region("console>obj", Role::Button, "▶ Object {status: 0, retry: 142}", (0.02, 0.15, 0.60, 0.04)),
    ];
    if expanded {
        for (k, prop) in ["status: 0", "retry: 142", "url: \"/v1/sync\"", "method: \"GET\"", "headers: {…}", "[[Prototype]]: Object"].iter().enumerate() {
            v.push(region(&format!("console>obj>prop{k}"), Role::Text, prop, (0.05, 0.19 + k as f32 * 0.04, 0.50, 0.035)));
        }
    }
    let prompt_y = if expanded { 0.19 + 6.0 * 0.04 } else { 0.19 };
    v.push(region("console>prompt", Role::Input, "> ", (0.02, prompt_y, 0.95, 0.04)));
    v
}

pub fn bn_180(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L1 · L2: 50 errors a second for 2.84 s: 142 of the same retry error (the counter changing) and one violation warning in between
    let mut msgs: Vec<(i64, String)> =
        (0..142).map(|i| (i as i64 * 20, format!("GET https://api.example.com/v1/sync?attempt={} net::ERR_CONNECTION_REFUSED (retry.js:42)", i + 1))).collect();
    msgs.insert(71, (1_410, "[Violation] 'setTimeout' handler took 118ms".to_string()));
    let refs: Vec<(i64, &str)> = msgs.iter().map(|(t, s)| (*t, s.as_str())).collect();
    let groups = group_repeats(&refs, 1_000);
    // read one by one, each new assertive message cuts the one being read; read politely, the queue takes minutes
    let speak = |s: &str| p1.listen_ms(s.chars().count());
    let truncations = msgs.windows(2).filter(|m| m[1].0 < m[0].0 + speak(&m[0].1)).count();
    let backlog_ms: i64 = msgs.iter().map(|(_, s)| speak(s)).sum();
    // grouped: each group is read once after it settles, one after another
    let mut at = 0i64;
    let mut grouped_cut = 0usize;
    let mut spoken = Vec::new();
    for g in &groups {
        let text = if g.count > 1 { format!("같은 오류 {}번: {}", g.count, g.text) } else { g.text.clone() };
        let start = at.max(g.last_ms + 1_000);
        grouped_cut += usize::from(start < at);
        at = start + speak(&text);
        spoken.push(text);
    }
    let grouped_ms = at - groups.first().map_or(0, |g| g.last_ms + 1_000);
    out.metric("assertive_truncations", truncations as f64);
    out.metric("polite_backlog_s", backlog_ms as f64 / 1_000.0);
    out.metric("grouped_utterances", spoken.len() as f64);
    out.metric("grouped_listen_s", grouped_ms as f64 / 1_000.0);
    out.check(
        "flood_folded_into_two_utterances",
        groups.iter().map(|g| g.count).collect::<Vec<_>>() == [142, 1] && grouped_cut == 0 && grouped_ms < 30_000 && truncations > 100,
        format!("{spoken:?}; one by one {truncations} cut off, politely {:.0} s", backlog_ms as f64 / 1_000.0),
    );
    // L3: expanding ▶ Object inserts six rows above the prompt: the object row and the prompt keep their numbers, the rows take free ones
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (before, _) = s.update(console_rows(false), &HashMap::new(), MERGE_IOU, &cx("W28-console", 3_000, 0, None));
    let (after, _) = s.update(console_rows(true), &HashMap::new(), MERGE_IOU, &cx("W28-console", 4_000, 0, None));
    let stays = |a: &str| number_of(&before, a).is_some() && number_of(&before, a) == number_of(&after, a);
    let props = after.iter().filter(|n| n.region.anchor.starts_with("console>obj>prop") && n.number.is_some()).count();
    out.check(
        "expanding_the_object_slides_nothing_onto_the_prompt",
        stays("console>obj") && stays("console>prompt") && props == 6,
        format!("object {:?} -> {:?}, prompt {:?} -> {:?}, rows numbered {props}", number_of(&before, "console>obj"), number_of(&after, "console>obj"), number_of(&before, "console>prompt"), number_of(&after, "console>prompt")),
    );
    // L4 · PM-P2: the look at the stack and back to the prompt is a peek
    let p = BehaviorParams::default();
    let cc = app_hash("W28-console");
    let mut b = pacemaker_baselines(&cc);
    let episode = peek_episode("#stack", 6_000);
    let d = b.decide(&cc, "0xconsole-prompt", None, &episode, &p);
    out.check("pm_p2_stack_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xconsole-prompt-2", &episode, 8_000, &p, "");
    out.host("aria-live 콘솔 폭주를 묶음 낭독으로 바꿔 읽기 (같은 오류 n번), 새 묶음만 알린다", "raon-zena · louis-vision lv-screen transient_scans");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-181

/// 주문 화면(트리)과 비전이 본 것. 정지 중에는 페이지 위의 회색 덮개와 'Paused in debugger' 배너가 픽셀에만 있다
fn paused_page(paused: bool) -> Vec<Region> {
    let mut v = vec![
        region("doc", Role::Other, "주문 화면", (0.0, 0.0, 0.62, 1.0)),
        region("doc>input.qty", Role::Input, "수량", (0.10, 0.40, 0.20, 0.05)),
        region("doc>button.submit", Role::Button, "주문 보내기", (0.40, 0.70, 0.14, 0.06)),
        region("devtools>sources>line42", Role::Text, "42  if (order.total > limit) {", (0.64, 0.42, 0.34, 0.025)),
        vision("v:qty", Role::Input, (0.10, 0.401, 0.20, 0.049)),
        vision("v:submit", Role::Button, (0.401, 0.70, 0.139, 0.06)),
    ];
    if paused {
        v.push(vision("v:scrim", Role::Other, (0.0, 0.0, 0.62, 1.0)));
        v.push(vision("v:paused-banner", Role::Other, (0.20, 0.02, 0.22, 0.04)));
    }
    v
}

pub fn bn_181(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p2) = (ctx.persona("P1"), ctx.persona("P2"));
    // L1 · L3: the pause adds pixels the tree never announces: the banner is the one pixels-only region (the scrim matches the page)
    let scanned = Rect::new(0.0, 0.0, 1.0, 1.0).expect("rect");
    let divergence = |paused: bool| {
        let page = paused_page(paused);
        tree_pixel_divergence(&page, &scanned, 0.5).pixels_only.into_iter().map(|i| page[i].anchor.clone()).collect::<Vec<_>>()
    };
    let (running, paused, resumed) = (divergence(false), divergence(true), divergence(false));
    out.check(
        "silent_pause_overlay_found_in_the_first_paused_frame",
        running.is_empty() && paused == ["v:paused-banner"] && resumed.is_empty(),
        format!("running {running:?}, paused {paused:?}, resumed {resumed:?}"),
    );
    // L2 · L3: P2 thinks the app froze and presses three more times 65 ms apart: tremor bounces, one press, no rage click (AC-01)
    let presses = [(0i64, 980.0f32, 760.0f32), (65, 981.0, 761.0), (130, 979.0, 760.0), (195, 980.0, 762.0)];
    let plain = rage_presses(&presses, &GestureParams::default());
    let adapted = rage_presses_adaptive(&presses, &GestureParams::default(), &KinematicProfile::default());
    out.check("bounce_presses_waived_from_rage", plain && !adapted, format!("plain rage {plain}, with the spastic bounce window {adapted}"));
    // PM-P5: the pause is frozen out of the splits and only the paused step is at fault, for P1 and P2
    let path = [screen("주문 화면"), press("주문 보내기"), screen("디버거 정지"), press("Scope 변수"), commit("F8 Resume")];
    let sighted_ms = [2_000, 1_500, 3_000, 1_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for who in [&p1, &p2] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let mut tl = timeline(&path, &steps, 0);
        // the pause: from the press until the briefing has been heard (12 s), then the rest moves on
        let pause = (tl[1].0 + 300, tl[1].0 + 300 + 12_000);
        for (t, _) in tl.iter_mut().skip(2) {
            *t += 12_000;
        }
        let run = reduce(W, &tl, &ghost.steps, &[pause]);
        let raw = tl.last().map_or(0, |(t, _)| *t);
        let d = step_index(W, &run, &path[2]);
        let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &run, d, &[Signal::Retried], &[]);
        out.check(
            &format!("pm_p5_{}_pause_frozen_and_only_it_at_fault", who.id.to_lowercase()),
            (i64::from(run.total_ms) - (raw - 12_000)).abs() <= 100 && only_d && cruise == 0,
            format!("total {} vs {} - 12000, step {d}, mask {mask:#06b}", run.total_ms, raw),
        );
    }
    out.host("'42번 줄 브레이크포인트에서 대기 중' 브리핑 (줄 번호는 Sources 창 트리에서) 과 F8 Resume 배지", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-182

/// Application 패널: 왼쪽 저장소 나무 + 오른쪽 표 (`kind` = local · cookies · cache)
fn storage_view(kind: &str) -> Vec<Region> {
    let mut v = vec![
        region("app>tree>local", Role::Link, "Local Storage", (0.62, 0.20, 0.12, 0.03)),
        region("app>tree>cookies", Role::Link, "Cookies", (0.62, 0.24, 0.12, 0.03)),
        region("app>tree>cache", Role::Link, "Cache Storage", (0.62, 0.28, 0.12, 0.03)),
    ];
    let rows: Vec<(&str, String)> = match kind {
        "local" => vec![("theme", "dark".into()), ("lastVisited", "2026-11-28".into()), ("cart.v2.cache", "{\"items\":3}".into()), ("onboarding", "done".into())],
        "cookies" => vec![
            ("sid", "s%3AWm9uZVNlc3Npb24tNDQx.Hx9QnK2Lz7Vb3MqT".into()),
            ("__Host-session", OAUTH_TOKEN.into()),
            ("csrf_token", "dGhpcy1pcy1hLWNzcmYtdG9rZW4tOTk4MQ".into()),
            ("_ga", "GA1.1.123456789.1700000000".into()),
            ("lang", "ko".into()),
            ("remember_me", "true".into()),
        ],
        _ => vec![("https://cdn.example.com/app.js", "basic".into()), ("https://cdn.example.com/app.css", "basic".into()), ("https://cdn.example.com/logo.svg", "cors".into())],
    };
    for (i, (k, val)) in rows.iter().enumerate() {
        let y = 0.20 + i as f32 * 0.03;
        v.push(region(&format!("app>table>{kind}>{i}>name"), Role::Text, k, (0.75, y, 0.09, 0.025)));
        v.push(region(&format!("app>table>{kind}>{i}>value"), Role::Text, val, (0.85, y, 0.14, 0.025)));
    }
    v
}

/// 64 × 64 BGRA 프레임 (화면마다 다른 밝기 · 줄무늬)
fn bgra(level: u8, stripe: usize) -> Vec<u8> {
    (0..64 * 64).flat_map(|i| {
        let v = if (i / 64) % stripe == 0 { level.saturating_add(40) } else { level };
        [v, v, v, 255]
    }).collect()
}

pub fn bn_182(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: the cookie table renders at 2.8 s (grazing Cookies); the zero-pixel probe every 500 ms asks nav whether the screen locks.
    // Vision frames are taken every 100 ms while capture is allowed; on the lock the last PRIVACY_PURGE_MS of frames are zeroed
    let (cookies_at, cache_at, end) = (2_800i64, 9_000i64, 16_000i64);
    let view_at = |t: i64| if t < cookies_at { "local" } else if t < cache_at { "cookies" } else { "cache" };
    let devtools = SurfaceSignature::new(0x3300, "devtools/application");
    let mut psm = PrivacyStateMachine::new();
    let (mut cues, mut lock_at, mut resume_at) = (Vec::new(), None, None);
    let mut frames: Vec<(i64, &str)> = Vec::new();
    let mut allowed = true;
    let (mut sensor, mut stale) = (LogLumSensor::new(64, 64, 0.25), LogLumSensor::new(64, 64, 0.25));
    let (mut events_on_return, mut stale_events_on_return) = (None, None);
    let frame_of = |kind: &str| match kind {
        "local" => bgra(90, 7),
        "cookies" => bgra(150, 3),
        _ => bgra(210, 5),
    };
    let mut t = 0i64;
    while t <= end {
        if t % 500 == 0 {
            let regions = storage_view(view_at(t));
            let trigger = evaluate_privacy(&PrivacyProbeInput { regions: &regions, ..PrivacyProbeInput::default() }).trigger();
            let o = psm.step(&ZeroPixelProbe {
                now_ms: t,
                active_cc: "devtools://application".into(),
                surface: devtools,
                unoccluded_trigger: trigger,
                in_payment_flow: false,
                receipt_finish_page_hash: None,
            });
            if o.cue() != PrivacyTransitionCue::None {
                cues.push(o.cue());
            }
            if o.privacy_epoch_started {
                lock_at.get_or_insert(t);
                frames.retain(|(ft, _)| *ft < t - PRIVACY_PURGE_MS);
                sensor.purge_privacy_residue();
            }
            if o.trigger_sensor_reprime {
                resume_at = Some(t);
                let f = frame_of(view_at(t));
                events_on_return = Some(sensor.process_bgra(&f).count.iter().sum::<u32>());
                stale_events_on_return = Some(stale.process_bgra(&f).count.iter().sum::<u32>());
            }
            allowed = o.capture_and_record_allowed;
        }
        if allowed {
            let kind = view_at(t);
            frames.push((t, kind));
            if resume_at.is_none_or(|r| r != t) {
                let f = frame_of(kind);
                sensor.process_bgra(&f);
                stale.process_bgra(&f);
            }
        }
        t += 100;
    }
    let cookie_frames = frames.iter().filter(|(_, k)| *k == "cookies").count();
    out.metric("cookie_frames_kept", cookie_frames as f64);
    out.metric("first_frame_events_after_resume", f64::from(events_on_return.unwrap_or(u32::MAX)));
    out.metric("first_frame_events_without_reprime", f64::from(stale_events_on_return.unwrap_or(0)));
    out.check(
        "credential_table_locks_and_purges_back",
        evaluate_privacy(&PrivacyProbeInput { regions: &storage_view("cookies"), ..PrivacyProbeInput::default() }) == PrivacyShield::FullLockdown(PrivacyTrigger::CredentialExposure)
            && lock_at == Some(3_000)
            && cookie_frames == 0
            && cues == [PrivacyTransitionCue::EnteredLockdown, PrivacyTransitionCue::ResumedNormal],
        format!("lock {lock_at:?}, resume {resume_at:?}, cookie frames kept {cookie_frames}, cues {cues:?}"),
    );
    out.check(
        "resume_after_grace_with_no_false_first_event",
        resume_at.is_some_and(|r| r >= cache_at + GRACE_MS) && events_on_return == Some(0) && stale_events_on_return.is_some_and(|n| n > 0),
        format!("resume {resume_at:?} (cache tab at {cache_at}), events on the first frame {events_on_return:?}, without the purge {stale_events_on_return:?}"),
    );
    // the local storage and cache tables are not credential tables
    let plain = ["local", "cache"].iter().all(|k| evaluate_privacy(&PrivacyProbeInput { regions: &storage_view(k), ..PrivacyProbeInput::default() }) == PrivacyShield::Clear);
    out.check("local_and_cache_tables_stay_clear", plain, "local storage · cache storage");
    // PM-P3: the course keeps the committed delete through the lockdown (the locked step is not judged)
    let path = [screen("Application 탭"), press("Local Storage"), press("Cookies"), press("Cache Storage"), commit("캐시 키 삭제")];
    let sighted_ms = [1_500, 1_300, 1_200, 2_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &psm.active_frozen_spans(end));
    let keep = step_ref(W, &path[4]).hash;
    out.check("pm_p3_committed_delete_kept", run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
    let locked_step = step_index(W, &run, &path[2]);
    friction_trace_except(&mut sink, W, &run, &[], &[locked_step], "");
    out.host("잠금 · 풀림 효과음(EnteredLockdown · ResumedNormal)과 '자격 증명 표가 보여 화면을 잠갔습니다' 안내", "raon-zena · premium-discount apps/core nav_live.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-183

/// 결제 화면: 트리의 조작 영역 10개. 셋은 유령이다(opacity 0 의 결제하기, z-index -1 로 배너 밑에 숨은 쿠폰 받기, clip-path 로
/// 잘린 회원 혜택). 비전은 보이는 일곱(±2 px)과 배너 그림을 본다. `jitter` 는 프레임마다 다른 비전 흔들림
fn checkout(jitter: f32) -> Vec<Region> {
    let controls = [
        ("cart", Role::Link, "장바구니", (0.05, 0.08, 0.10, 0.04), true),
        ("coupon", Role::Button, "쿠폰 받기", (0.30, 0.30, 0.12, 0.05), false),
        ("member", Role::Button, "회원 혜택", (0.05, 0.60, 0.15, 0.05), false),
        ("qty", Role::Input, "수량", (0.55, 0.52, 0.10, 0.05), true),
        ("addr", Role::Input, "배송지", (0.55, 0.60, 0.30, 0.05), true),
        ("pay-ghost", Role::Button, "결제하기", (0.70, 0.86, 0.14, 0.05), false),
        ("order", Role::Button, "주문하기", (0.70, 0.78, 0.14, 0.05), true),
        ("cancel", Role::Button, "주문 취소", (0.52, 0.78, 0.14, 0.05), true),
        ("terms", Role::Link, "약관 보기", (0.05, 0.90, 0.10, 0.04), true),
        ("help", Role::Link, "도움말", (0.88, 0.05, 0.08, 0.04), true),
    ];
    let mut v = vec![region("checkout>img.promo", Role::Image, "봄맞이 할인 배너", (0.10, 0.25, 0.80, 0.20))];
    for (k, role, name, r, _) in controls {
        v.push(region(&format!("checkout>{k}"), role, name, r));
    }
    v.push(vision("v:promo", Role::Image, (0.10 + jitter, 0.25, 0.80, 0.20)));
    for (k, role, _, r, visible) in controls {
        if visible {
            v.push(vision(&format!("v:{k}"), role, (r.0 + jitter, r.1 - jitter, r.2, r.3)));
        }
    }
    v
}

pub fn bn_183(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    let p7 = ctx.persona("P7");
    let cells = p7.braille_cells.unwrap_or(40) as usize;
    // L2 · L3: the static tree check sees ten good controls (role, name, size); the tree-pixel cross-check finds exactly the three ghosts
    let scanned = Rect::new(0.0, 0.0, 1.0, 1.0).expect("rect");
    let ghosts = ["checkout>coupon", "checkout>member", "checkout>pay-ghost"];
    let page = checkout(0.0);
    let static_flags = page.iter().filter(|r| r.source == Source::Tree && (r.name.trim().is_empty() || r.rect.area() < 1e-4)).count();
    let d = tree_pixel_divergence(&page, &scanned, 0.5);
    let found: Vec<&str> = d.tree_only.iter().map(|&i| page[i].anchor.as_str()).collect();
    out.metric("ghost_detection_rate", ghosts.iter().filter(|g| found.contains(g)).count() as f64 / ghosts.len() as f64);
    out.metric("static_check_flags", static_flags as f64);
    out.check("ghost_nodes_found_by_the_pixel_cross_check", found == ghosts && static_flags == 0 && d.pixels_only.is_empty(), format!("found {found:?}, static flags {static_flags}, pixels only {:?}", d.pixels_only));
    // braille: eight frames with ±2 px vision jitter; the 40-cell report line and the visible controls' numbers do not flicker
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (mut lines, mut numbers): (Vec<String>, Vec<Vec<(String, Option<u8>)>>) = (Vec::new(), Vec::new());
    for f in 0..8 {
        let jitter = [0.0, 0.001, -0.001, 0.0005, -0.0005, 0.001, 0.0, -0.001][f];
        let page = checkout(jitter);
        let d = tree_pixel_divergence(&page, &scanned, 0.5);
        let report: String = d.tree_only.iter().map(|&i| page[i].name.clone()).collect::<Vec<_>>().join(", ");
        lines.push(format!("트리에만 있음: {report}").chars().take(cells).collect());
        let (numbered, _) = s.update(page, &HashMap::new(), MERGE_IOU, &cx("W28-checkout", f as i64 * 1_000, 0, None));
        numbers.push(numbered.iter().filter(|n| n.region.source == Source::Tree).map(|n| (n.region.anchor.clone(), n.number)).collect());
    }
    let line_flicker = lines.windows(2).filter(|w| w[0] != w[1]).count();
    let number_flicker = numbers.windows(2).filter(|w| w[0] != w[1]).count();
    out.metric("braille_line_flicker", line_flicker as f64);
    out.check("braille_report_and_numbers_steady", line_flicker == 0 && number_flicker == 0 && lines[0].chars().count() <= cells, format!("{:?}; number changes {number_flicker}", lines[0]));
    // PM-P4: tree readers reach the ghost 결제하기 first, press it, nothing happens, back within 3 s: a friction trap that gets no number
    let mut book = UniversalChoiceBook::default();
    let keys = ["checkout>pay-ghost", "checkout>order", "checkout>cancel", "checkout>terms"];
    for k in 0..12 {
        let chosen = if k % 3 == 0 { keys[0] } else { keys[1 + k % 3] };
        book.observe_pick(chosen, &keys, false);
        if chosen == keys[0] {
            book.observe_post_pick_1hop(chosen, 1.0, Some(3_000), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.2, Some(40_000), false, 0.1);
        }
    }
    let ghost_kind = book.classify(keys[0]);
    let tiers: HashMap<String, Tier> = HashMap::from([(keys[0].to_string(), ghost_kind.tier())]);
    let (numbered, _) = StickyNumberer::new(StickyConfig::default()).update(checkout(0.0), &tiers, MERGE_IOU, &cx("W28-checkout-2", 0, 0, None));
    let ghost_numbered = number_of(&numbered, keys[0]).is_some();
    out.check("pm_p4_ghost_is_a_friction_trap_without_a_badge", ghost_kind == UniversalChoiceKind::FrictionTrap && !ghost_numbered, format!("{ghost_kind:?}, numbered {ghost_numbered}"));
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W28-checkout-audit"), "nav cold start");
    out.host("점자 커서 라우팅 키로 해당 CSS 규칙(opacity · z-index · clip-path)으로 옮겨 가기", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-184

/// 에뮬레이트한 페이지의 요소 (CSS px, 뷰포트 안): 세로 390 × 844 · 가로 844 × 390
fn emulated(portrait: bool) -> Vec<(&'static str, Role, &'static str, (f32, f32, f32, f32))> {
    if portrait {
        vec![
            ("menu", Role::Button, "메뉴", (12.0, 10.0, 44.0, 44.0)),
            ("search", Role::Input, "검색", (68.0, 12.0, 250.0, 40.0)),
            ("login", Role::Button, "로그인", (24.0, 760.0, 342.0, 48.0)),
        ]
    } else {
        vec![
            ("menu", Role::Button, "메뉴", (12.0, 8.0, 44.0, 44.0)),
            ("search", Role::Input, "검색", (68.0, 10.0, 420.0, 40.0)),
            ("login", Role::Button, "로그인", (600.0, 320.0, 220.0, 44.0)),
        ]
    }
}

pub fn bn_184(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // the browser's client area on a 150 % monitor; the emulated viewport is drawn at 50 % (CSS), centred below the device toolbar
    let client = PxRect::new(0, 110, 2560, 1440);
    let (cw, ch) = (client.width() as f32, client.height() as f32);
    let (scale, zoom) = (1.5f32, 0.5f32);
    let mut worst = 0f32;
    let mut worst_naive = 0f32;
    let mut s = StickyNumberer::new(StickyConfig::default());
    let mut numbers: Vec<(Option<u8>, Option<u8>)> = Vec::new();
    for (f, portrait) in [true, true, false, false].into_iter().enumerate() {
        let (vw, vh) = if portrait { (390.0f32, 844.0f32) } else { (844.0, 390.0) };
        let (pw, ph) = (vw * zoom * scale, vh * zoom * scale);
        let (left, top) = (((cw - pw) / 2.0).round(), 180.0f32);
        let frame = Rect::new(left / cw, top / ch, pw / cw, ph / ch).expect("frame");
        let mut cands = Vec::new();
        for (k, role, name, (x, y, w, h)) in emulated(portrait) {
            let inner = Rect::new(x / vw, y / vh, w / vw, h / vh).expect("inner");
            // L3: the tree reports the element in the emulated viewport; the engine maps it out through the emulator's frame
            let mapped = inner.within(&frame).expect("mapped");
            let (nx, ny) = mapped.center();
            let point = client.point_at(nx, ny);
            let truth = (client.left as f32 + left + (x + w / 2.0) * zoom * scale, client.top as f32 + top + (y + h / 2.0) * zoom * scale);
            worst = worst.max((point.0 as f32 - truth.0).hypot(point.1 as f32 - truth.1));
            let (ix, iy) = inner.center();
            let naive = client.point_at(ix, iy);
            worst_naive = worst_naive.max((naive.0 as f32 - truth.0).hypot(naive.1 as f32 - truth.1));
            cands.push(Region { anchor: format!("emulator>{k}"), role, name: name.into(), rect: mapped, source: Source::Tree, score: 1.0, changed: false, sensitive: false });
        }
        // Slow 3G: a spinner blinks for one scan while the page loads (frame 1) and gets no number
        if f == 1 {
            cands.push(Region { source: Source::Event, score: 0.6, changed: true, ..region("emulator>spinner", Role::Other, "", (0.49, 0.45, 0.02, 0.03)) });
        }
        let (numbered, _) = s.update(cands, &HashMap::new(), MERGE_IOU, &cx("W28-device-toolbar", f as i64 * 900, 0, None));
        if f == 1 {
            out.check("slow_3g_spinner_unnumbered", number_of(&numbered, "emulator>spinner").is_none(), format!("{:?}", number_of(&numbered, "emulator>spinner")));
        }
        numbers.push((number_of(&numbered, "emulator>menu"), number_of(&numbered, "emulator>login")));
    }
    out.metric("badge_click_error_px", f64::from(worst));
    out.metric("badge_click_error_px_unmapped", f64::from(worst_naive));
    out.check("badge_click_error_within_2px", worst <= 2.0 && worst_naive > 100.0, format!("mapped {worst:.2} px, unmapped {worst_naive:.0} px"));
    // L4: rotation relays the page out; the menu and the login button keep their numbers
    out.check("rotation_keeps_the_numbers", numbers.iter().all(|n| *n == numbers[0] && n.0.is_some() && n.1.is_some()), format!("{numbers:?}"));
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W28-device-toolbar"), "nav cold start");
    out.host("에뮬레이터 틀(뷰포트 사각형 · 배율)을 DevTools 에서 읽어 안쪽 트리 좌표를 틀 기준으로 넘긴다", "raon-zena browser_uia.rs");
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
    fn bn177_devtools_tree_breadcrumb_and_spoken_number() {
        assert_eq!(run("BN-177").metrics["spoken_slot_flicker"], 0.0);
    }

    #[test]
    fn bn178_token_masked_inline_and_cors_readable() {
        assert_eq!(run("BN-178").metrics["token_residue_px"], 0.0);
    }

    #[test]
    fn bn179_flame_chart_self_time_top5() {
        assert_eq!(run("BN-179").metrics["top5_self_time_hits"], 1.0);
    }

    #[test]
    fn bn180_console_flood_grouped() {
        assert_eq!(run("BN-180").metrics["grouped_utterances"], 2.0);
    }

    #[test]
    fn bn181_silent_pause_and_bounce_waiver() {
        run("BN-181");
    }

    #[test]
    fn bn182_credential_table_lockdown_and_reprime() {
        assert_eq!(run("BN-182").metrics["cookie_frames_kept"], 0.0);
    }

    #[test]
    fn bn183_ghost_nodes_and_braille_steady() {
        assert_eq!(run("BN-183").metrics["ghost_detection_rate"], 1.0);
    }

    #[test]
    fn bn184_emulator_badges_within_2px() {
        run("BN-184");
    }

    #[test]
    fn every_wave_w_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-177".."BN-185").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-w");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_w").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_w_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
