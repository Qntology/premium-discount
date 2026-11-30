//! Wave V · 데스크탑 상주 사이드카 (Single-Anchor ✦ · Omni-Bar · BiasedTieredBank) × 웹 · 프로그램 복합 오케스트레이션 (BN-169 ~ BN-176).
//!
//! 판정은 premium-discount 엔진과 louis-vision 엔진 크레이트가 한다: window(클릭 통과 창 스타일 · 보내지 않은 글 보호 단계 · Esc 하강),
//! nms(섹터 편향 2층 은행 · 돌지 못한 트랙을 빼는 순위 융합), relay(긴 글 천공의 문단 고르기), analytic(기간 사전), nav(발화 잇기 · 기기 안
//! 금고 · 실시간 마찰 · 귀책), lv-router(앱 사이 조정: ( ✦ ) 하나 · 짧은 임대 회수 · 무대 잠금 · IME 중 Esc), lv-core(임베딩 경로 ·
//! 정밀도 · 모델 갈래 · 언어 꼬리표), lv-sds(감사 기록 플러시). louis-vision 데스크탑 앱(router_host · sql_guard)과 shared-ui JS 의
//! 몫, 그리고 이번에 찾은 louis-vision 결함은 호스트 기대로 적는다 (louis-vision 재고정 회차에서 고친다).

use std::collections::HashMap;

use lv_core::device::{RuntimeBackendKind, RuntimeDeviceSummary};
use lv_core::gemma_embed::{select_perforated_document_text, EmbedIntent, EmbedMode, Role as EmbedRole};
use lv_core::qwen35::{check_tier2_fallback_lossless, select_cascade_step, select_heavy4b_precision, CascadeStep, QwenPrecision};
use lv_core::vocab_trim::normalize_lang_tag;
use lv_router::cross_app_coord::{build_vision_stage_deeplink, AppSurfaceFocus};
use lv_router::{CrossAppCoordinator, GpuLeaseState, STAGE_PINNED_LOUIS_CAP_MB};
use lv_sds::{ReflectionFlushGuard, ReflectionSyncPolicy};
use premium_discount_analytic::query::{AnalyticDictionary, QueryParser};
use premium_discount_eval::sds_audit::PERFORATION_BUDGET;
use premium_discount_nav::{
    select_stratified_portfolio, BehaviorParams, CoalesceOutcome, Collection, Episode, MarkOutcome, MarkType, Signal, SpeechCoalescer,
    StickyConfig, StickyNumberer, MERGE_IOU, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_nms::domain::{BiasedTieredBank, TieredBankConfig, TieredEntry};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::fusion::{fuse_available_tracks, RankedTrack};
use premium_discount_relay::select_perforated_paragraphs;
use premium_discount_verdict::Tier;
use premium_discount_window::{next_stage, next_stage_guarded, LayerFlags, Stage, StageEvent, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TRANSPARENT};

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline};
use super::kit::{
    ev, finish, friction_trace, marks_against, nav_cold_start, only_bottleneck, pacemaker_baselines, portfolio_entry, reduce, region, step_index,
    ACCESSIBLE,
};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::TraceSink;

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-169", bn_169),
    ("BN-170", bn_170),
    ("BN-171", bn_171),
    ("BN-172", bn_172),
    ("BN-173", bn_173),
    ("BN-174", bn_174),
    ("BN-175", bn_175),
    ("BN-176", bn_176),
];

const W: &str = "W27";

/// 들여다보고 돌아오는 에피소드 (PM-P2): 고르고 · 머물고 · 되돌아오고 · 이어 씀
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

/// P3 가 낱말마다 쉬며 말한 발화 (쉼 900 ~ 1,450 ms): 한 발화로 나왔으면 그 글
fn dictated(ctx: &Ctx, rng: &mut super::rng::SplitMix64, text: &str) -> Vec<String> {
    let silence = ctx.params["personas"]["P3"]["word_silence_ms"].as_array().map_or((900, 1_450), |a| {
        (a.first().and_then(|v| v.as_u64()).unwrap_or(900), a.get(1).and_then(|v| v.as_u64()).unwrap_or(1_450))
    });
    let mut coal = SpeechCoalescer::new();
    let mut t = 1_000u64;
    let mut emitted = Vec::new();
    for w in text.split_whitespace() {
        if let CoalesceOutcome::Ready(s) | CoalesceOutcome::CancelledAndReplaced(s) = coal.push(w, t) {
            emitted.push(s);
        }
        t += silence.0 + (rng.unit() * (silence.1 - silence.0) as f64) as u64;
    }
    emitted.extend(coal.flush_if_due(t + SPEECH_COALESCE_WINDOW_MS));
    emitted
}

// ---------------------------------------------------------------------------------------------------------------- BN-169

pub fn bn_169(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p5) = (ctx.persona("P1"), ctx.persona("P5"));
    // L1 · L2: idle, the mini overlay lets clicks through to the browser / sheet below and never takes focus; with the popover's input
    // open it takes clicks and keys
    let idle = LayerFlags { click_through: true, topmost: true, typing: false };
    let compose = LayerFlags { click_through: true, topmost: true, typing: true };
    let passes = idle.ex_style() & (WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_LAYERED) == WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_LAYERED;
    let takes_input = compose.ex_style() & (WS_EX_TRANSPARENT | WS_EX_NOACTIVATE) == 0;
    out.check(
        "idle_overlay_lets_host_clicks_through",
        passes && takes_input && idle.alpha(true) < idle.alpha(false),
        format!("idle {:#x} (alpha over {} / away {}), composing {:#x}", idle.ex_style(), idle.alpha(true), idle.alpha(false), compose.ex_style()),
    );
    // L3 · L4: a draft in the popover survives an outside click and one Esc; the second Esc closes as before. Without the guard both
    // slips close the drawer (the draft is gone)
    let outside = next_stage_guarded(Stage::Drawer, StageEvent::Collapse, true, true, false);
    let first = next_stage_guarded(Stage::Drawer, StageEvent::Escape, true, true, false);
    let second = next_stage_guarded(Stage::Drawer, StageEvent::Escape, true, true, first.armed);
    let lost = usize::from(outside.stage != Stage::Drawer) + usize::from(first.stage != Stage::Drawer);
    let lost_unguarded = usize::from(next_stage(Stage::Drawer, StageEvent::Collapse, true) != Stage::Drawer) + usize::from(next_stage(Stage::Drawer, StageEvent::Escape, true) != Stage::Drawer);
    out.metric("drafts_lost_to_slips", lost as f64);
    out.metric("drafts_lost_to_slips_unguarded", lost_unguarded as f64);
    out.check(
        "unsent_draft_survives_slips",
        lost == 0 && outside.held && first.held && first.armed && !second.held && second.stage != Stage::Drawer && lost_unguarded == 2,
        format!("outside {outside:?}, first Esc {first:?}, second Esc {second:?}; unguarded loses {lost_unguarded}"),
    );
    // Esc during Korean IME composition never closes; F12 always blacks out. ( ✦ ) stays one across hand-overs
    let mut coord = CrossAppCoordinator { ime_composing: true, ..CrossAppCoordinator::default() };
    let esc_while_composing = coord.handle_key_event(false);
    let f12 = coord.handle_key_event(true);
    let widgets: Vec<usize> = [AppSurfaceFocus::LouisDocsStudio, AppSurfaceFocus::VisionSimSandbox, AppSurfaceFocus::LouisDesktop].iter().map(|o| coord.handoff_star_widget(*o)).collect();
    out.check(
        "one_star_widget_and_ime_safe_escape",
        !esc_while_composing && f12 && coord.blackout_active && widgets.iter().all(|n| *n == 1),
        format!("Esc while composing closes {esc_while_composing}, F12 {f12}, widgets {widgets:?}"),
    );
    // PM-P3: writing and sending the query (committed) for P1 and P5
    let path = [screen("바탕화면"), press("( ✦ )"), press("질의 입력"), commit("보내기")];
    let sighted_ms = [1_500, 6_000, 800];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for who in [&p1, &p5] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        let keep = step_ref(W, &path[3]).hash;
        out.check(&format!("{}_committed_send_kept", who.id.to_lowercase()), run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.host("( ✦ ) 팝오버의 보내지 않은 글 보호와 두 번 Esc (shared-ui star-widget.js 의 handleOutsideBlur · escAwaitConfirm)", "louis-vision apps/shared-ui");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-170

pub fn bn_170(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: the period comes from the deterministic guide, never from a model: the same words at the same clock give the same range,
    // a month later the range moves with the clock
    let parser = QueryParser::lexical(AnalyticDictionary::builtin());
    let text = "지난달 3분기 거래처별 미정산 차액 상위 5곳 뽑아줘";
    let now = 1_794_000_000_000i64;
    let (a, b) = (parser.parse(text, "ko", now), parser.parse(text, "ko", now));
    let later = parser.parse(text, "ko", now + 31 * 86_400_000);
    out.metric("model_calls", 0.0);
    out.metric("quarter_cue_read", f64::from(u8::from(a.season_key.is_some())));
    out.check(
        "period_from_the_guide_not_a_model",
        a.time_key.as_deref() == Some("last_month") && a.range.is_some() && a.range == b.range && later.range.is_some() && later.range != a.range,
        format!("key {:?}, range {:?}; a month later {:?}", a.time_key, a.range.as_ref().map(|r| (r.start, r.end)), later.range.as_ref().map(|r| (r.start, r.end))),
    );
    // P3 says it word by word: one utterance, parsed the same
    let emitted = dictated(ctx, &mut rng, text);
    out.check(
        "p3_dictated_query_one_utterance",
        emitted.len() == 1 && emitted[0] == text && parser.parse(&emitted[0], "ko", now).range == a.range,
        format!("{emitted:?}"),
    );
    // PM-P5: the SQL step is the single bottleneck of the Omni-Bar course
    let path = [screen("브라우저"), press("Alt+Space"), press("질의"), press("SQL 집계"), commit("요약 듣기")];
    let sighted_ms = [1_000, 4_000, 3_000, 2_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let d = step_index(W, &run, &path[3]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &run, d, &[Signal::Retried, Signal::Backtracked], &[]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_sql_step_at_fault", only_d, format!("step {d}, mask {mask:#06b}"));
    out.host("SQL 5중 가드: SELECT 하나 · 허용 열 · vault_id 와 등급 강제 바인딩 · LIMIT 200 · 키오스크 거절 (INSERT/DROP · 다른 금고 0)", "louis-vision apps/louis sql_guard.rs");
    out.host("기간 사전에 분기(3분기 · Q3)가 없다: 지금은 '지난달' 만 쓰고 '3분기' 는 읽지 않는다 (지어내지 않음)", "premium-discount-analytic time.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-171

const COMMERCE: [&str; 12] = [
    "상품 상세 보기", "주문 내역 조회", "장바구니에 담기", "배송 조회", "환불 요청", "쿠폰 적용", "리뷰 쓰기", "찜 목록", "결제 수단 변경", "교환 신청", "재입고 알림", "포인트 사용",
];
const PLANT: [&str; 12] = [
    "열교환기 압력 강하", "펌프 캐비테이션 점검", "밸브 개도율 보정", "보일러 급수 경보", "선하증권 발행", "원산지 증명서", "통관 보류 사유", "품목 분류 번호", "냉각탑 수질 관리", "배관 응력 해석",
    "컨테이너 반입 예약", "신용장 개설",
];

fn tiered_bank(e: &HashedNgramEmbedder, with_plant: bool) -> BiasedTieredBank<String> {
    let dim = e.embed("x").len();
    let mut entries: Vec<TieredEntry<String>> = Vec::new();
    for (sector, phrases) in [(0u32, &COMMERCE), (1u32, &PLANT)] {
        if sector == 1 && !with_plant {
            continue;
        }
        for p in phrases.iter() {
            entries.push(TieredEntry { key: (*p).into(), sector, priority_pinned: false, payload: (*p).into(), bias_unit: vec![(e.embed(p), 1.0)], prej_unit: Vec::new() });
        }
    }
    BiasedTieredBank::new(dim, entries, TieredBankConfig::default())
}

pub fn bn_171(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    let e = HashedNgramEmbedder::default();
    let bank = tiered_bank(&e, true);
    let commerce_only = tiered_bank(&e, false);
    // L1: shopping queries with the commerce sector active never open the cold (inactive) sector
    let shopping = ["상품 상세 보기 화면", "지난 주문 내역 조회", "배송 조회 부탁해", "환불 요청 하고 싶어", "쿠폰 적용 해줘", "리뷰 쓰기 열어", "찜 목록 보여줘", "포인트 사용 방법"];
    let mut cold_scanned = 0usize;
    let mut shop_right = 0usize;
    for q in shopping {
        let m = bank.match_query(&e.embed(q), 0);
        cold_scanned += m.cold_entries_scored;
        shop_right += usize::from(m.best_index.is_some_and(|i| q.contains(bank.entry(i).key.split_whitespace().next().unwrap_or(""))));
    }
    out.metric("cold_entries_scored_while_shopping", cold_scanned as f64);
    // L2 · L3: Alt+Tab to the plant / trade program; the sector is still commerce, the cold clusters that cross the gate are opened
    let switch = [
        ("펌프 캐비테이션 점검 절차", "펌프 캐비테이션 점검"),
        ("열교환기 압력 강하 원인", "열교환기 압력 강하"),
        ("선하증권 발행 방법", "선하증권 발행"),
        ("통관 보류 사유 확인", "통관 보류 사유"),
        ("원산지 증명서 서식", "원산지 증명서"),
        ("신용장 개설 수수료", "신용장 개설"),
        ("냉각탑 수질 관리 기준", "냉각탑 수질 관리"),
        ("밸브 개도율 보정 값", "밸브 개도율 보정"),
    ];
    let mut rescued = 0usize;
    let mut drift = 0.0f64;
    for (q, want) in switch {
        let qv = e.embed(q);
        let m = bank.match_query(&qv, 0);
        rescued += usize::from(m.rescued_from_cold && m.best_index.is_some_and(|i| bank.entry(i).key == want));
        // L4: the active tier's z (mean · sd of the commerce scores) is the same as on a bank with no cold sector at all
        let plain = commerce_only.match_query(&qv, 0);
        for (idx, z) in plain.neutral_z.iter() {
            if let Some((_, z2)) = m.neutral_z.iter().find(|(i, _)| i == idx) {
                drift = drift.max(f64::from((z - z2).abs()));
            }
        }
    }
    out.metric("cross_sector_rescued", rescued as f64 / switch.len() as f64);
    out.metric("active_z_drift", drift);
    out.check(
        "cold_sector_rescued_only_when_needed",
        cold_scanned == 0 && shop_right == shopping.len() && rescued == switch.len() && drift < 1e-6,
        format!("shopping {shop_right}/{} with {cold_scanned} cold entries scanned; switch {rescued}/{}; z drift {drift:e}", shopping.len(), switch.len()),
    );
    // PM-P2: the Alt+Tab round trip (look at the plant program, come back) is exploration
    let p = BehaviorParams::default();
    let cc = app_hash("W27-shop");
    let mut b = pacemaker_baselines(&cc);
    let episode = peek_episode("#plant-app", 9_000);
    let d = b.decide(&cc, "0xshop", None, &episode, &p);
    out.check("pm_p2_alt_tab_round_trip_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xshop-2", &episode, 11_000, &p, "");
    out.host("앞 창이 다른 프로그램으로 바뀌면 활성 섹터를 그 프로그램으로 옮긴다 (그 사이는 차가운 섹터 구출로 버틴다)", "raon-zena pipeline.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-172

pub fn bn_172(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: a one-off 3D question is answered by a short headless lease; it is reclaimed after 45 s idle, back down to 32 MB
    let mut coord = CrossAppCoordinator { chat_seq: 42, ..CrossAppCoordinator::default() };
    let warm = coord.tick_speculative_reclaim(30_000);
    let reclaimed = coord.tick_speculative_reclaim(45_000);
    out.check(
        "speculative_lease_reclaimed_after_45s",
        !warm && reclaimed && coord.louis_resident_vram_mb <= STAGE_PINNED_LOUIS_CAP_MB,
        format!("30 s {warm}, 45 s {reclaimed}, resident {} MB", coord.louis_resident_vram_mb),
    );
    // L3 · L4: the deep link promotes to the 3D twin; ( ✦ ) moves over with the conversation sequence intact and stays one
    let link = build_vision_stage_deeplink("twin-7", 20_260_501, 3, "obb-12");
    let counts: Vec<usize> = [AppSurfaceFocus::VisionSimSandbox, AppSurfaceFocus::LouisDocsStudio].iter().map(|o| coord.handoff_star_widget(*o)).collect();
    out.check(
        "handoff_keeps_one_widget_and_the_chat",
        link.starts_with("vision://stage/twin-7?") && counts.iter().all(|n| *n == 1) && coord.chat_seq == 42 && coord.active_star_owner == AppSurfaceFocus::LouisDocsStudio,
        format!("{link}, widgets {counts:?}, chat_seq {}", coord.chat_seq),
    );
    // L5: Esc steps down one stage at a time (drawer → feed → pill), never straight off
    let mut stage = Stage::Drawer;
    let mut walk = vec![stage];
    for _ in 0..3 {
        stage = next_stage(stage, StageEvent::Escape, true);
        walk.push(stage);
    }
    out.check("escape_descends_step_by_step", walk == [Stage::Drawer, Stage::Feed, Stage::Pill, Stage::Pill], format!("{walk:?}"));
    // PM-P2: the doc → 3D twin → doc round trip
    let path = [screen("문서 스튜디오"), press("3D 정합 질의"), screen("3D 트윈"), screen("문서 스튜디오 복귀")];
    let sighted_ms = [4_000, 6_000, 3_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let marks = marks_against(&run, &ghost, p1.rho_u, 0);
    out.check("rho_normalized_no_discount", marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("{marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("단발 조회는 CREATE_NO_WINDOW 헤드리스로 돌리고, HandoffStarWidget { to, last_chat_seq, active_tasks } 로 #lv-star-root 에 넘긴다", "louis-vision apps/louis router_host.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-173

pub fn bn_173(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: the XR stage takes the pinned lock: the background app drops to 32 MB and only queues to disk; it returns afterwards
    let mut coord = CrossAppCoordinator::default();
    let before = coord.louis_resident_vram_mb;
    coord.acquire_stage_pinned_lock();
    let locked = matches!(coord.gpu_lease, GpuLeaseState::StagePinnedLock { louis_cap_mb_x10 } if louis_cap_mb_x10 as f32 / 10.0 <= 32.0)
        && coord.louis_resident_vram_mb <= 32.0
        && coord.louis_disk_queue_only;
    coord.release_stage_pinned_lock();
    let released = coord.gpu_lease == GpuLeaseState::LouisExclusive && !coord.louis_disk_queue_only;
    out.metric("vram_before_mb", f64::from(before));
    out.check("stage_lock_yields_vram_and_queues_to_disk", locked && released, format!("locked {locked}, released {released}"));
    // L4: with no VRAM the vector tracks do not run. Fusing the tracks that did run (renormalised) keeps the lexical · structural
    // answer on top; a zero-vector stand-in ties every document and hands the rank to insertion order
    let docs: Vec<String> = (1..=12).map(|i| format!("d{i:02}")).collect();
    let lexical: Vec<String> = ["d07", "d03", "d11", "d05", "d02"].iter().map(|s| s.to_string()).collect();
    let structure: Vec<String> = ["d03", "d07", "d02", "d09"].iter().map(|s| s.to_string()).collect();
    let fused = fuse_available_tracks(
        &[RankedTrack { weight: 0.30, ranked: Some(&lexical) }, RankedTrack { weight: 0.20, ranked: Some(&structure) }, RankedTrack { weight: 0.30, ranked: None }, RankedTrack { weight: 0.20, ranked: None }],
        1.0,
    );
    let polluted = fuse_available_tracks(
        &[
            RankedTrack { weight: 0.30, ranked: Some(&lexical) },
            RankedTrack { weight: 0.20, ranked: Some(&structure) },
            RankedTrack { weight: 0.30, ranked: Some(&docs) },
            RankedTrack { weight: 0.20, ranked: Some(&docs) },
        ],
        1.0,
    );
    let outside_tracks = fused.iter().filter(|(k, _)| !lexical.contains(k) && !structure.contains(k)).count();
    out.metric("zero_vector_top_changed", f64::from(u8::from(polluted.first().map(|x| &x.0) != fused.first().map(|x| &x.0))));
    out.check(
        "zero_vram_search_uses_only_tracks_that_ran",
        fused.first().is_some_and(|(k, _)| k == "d07") && outside_tracks == 0,
        format!("fused top {:?}, zero-vector top {:?}, keys outside the ran tracks {outside_tracks}", fused.first(), polluted.first()),
    );
    // PM-P5: the search during the stage is the single bottleneck
    let path = [screen("문서 코칭"), press("무대 알림"), press("자연어 검색"), commit("답 열기")];
    let sighted_ms = [3_000, 2_000, 3_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let d = step_index(W, &run, &path[2]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &run, d, &[Signal::Retried, Signal::Backtracked], &[]);
    out.metric("cruise_steps_faulted", cruise as f64);
    out.check("pm_p5_only_the_search_at_fault", only_d, format!("step {d}, mask {mask:#06b}"));
    out.host("무대 중에는 interlock_violation · rig_sync_warn · cue_status 만 알리고 나머지는 디스크 큐로 (STAGE_BLACKOUT_ALLOWLIST)", "louis-vision apps/shared-ui star-widget.js");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-174

/// BN-174 의 처음 보는 쇼핑몰 상품 쪽 (정답 표지, 문단): H 머리말 · N 부정 · C 조건 · P 그 밖. N · C 는 첫 천공 패스에 반드시 남는다
const PRODUCT_PAGE: &[(char, &str)] = &[
    ('H', "캠핑 의자 하이백 상세 안내"),
    ('P', "이 의자는 가벼운 알루미늄 뼈대에 두꺼운 천을 씌워 오래 앉아도 허리가 편하다."),
    ('P', "접으면 우산만 한 크기로 줄어 배낭 옆 주머니에 꽂고 다닐 수 있다."),
    ('P', "팔걸이 양쪽에 컵을 둘 자리가 있고 등받이 뒤에는 그물 주머니가 달려 있다."),
    ('P', "색은 숲색과 모래색 두 가지이고 사진은 모두 해가 드는 낮에 밖에서 찍었다."),
    ('P', "조립은 다리 네 개를 끼우고 천을 걸면 끝나서 처음 펼치는 사람도 금방 따라 한다."),
    ('N', "의자 천은 세탁기에 넣어 빨지 않는다. 젖은 수건으로 닦은 뒤 그늘에서 말린다."),
    ('P', "원하는 높이에 맞춰 다리 길이를 세 단계로 고를 수 있다."),
    ('P', "등받이는 머리까지 받쳐 주어 바닷가에서 낮잠을 자기에도 좋다."),
    ('P', "The seat fabric breathes well, so it stays cool on long summer afternoons."),
    ('P', "Each chair ships in a padded carry bag with a wide shoulder strap."),
    ('P', "가방에는 손잡이가 두 개 달려 있어 한 손으로 들고 다니기 편하다."),
    ('N', "모래밭이나 진흙에서는 다리가 가라앉아 균형을 잡을 수 없다."),
    ('P', "바닥 패드를 함께 쓰면 잔디 위에서도 의자가 단단히 서 있다."),
    ('P', "Our team takes every chair outdoors for a full week before it ships to you."),
    ('P', "천 아래 받침살은 여섯 개라 오래 앉아도 가운데가 처지는 느낌이 적다."),
    ('P', "다리 끝 고무마개는 미끄럼을 줄이고 마룻바닥에 자국이 남는 일도 줄인다."),
    ('N', "등받이 각도는 한 번 정하면 앉은 채로는 안 바뀐다."),
    ('P', "The armrests are wrapped in soft foam that dries quickly after a rain shower."),
    ('P', "회원으로 가입하면 다음 주문부터 적립금이 쌓인다."),
    ('P', "사진 후기를 남긴 손님에게는 다음 주문에 쓸 적립금을 드린다."),
    ('P', "주문한 다음 날 아침에 보내고 보통 이틀 안에 집 앞에 도착한다."),
    ('C', "주문 금액이 5만 원 이상인 경우 배송비를 따로 받지 않는다."),
    ('P', "택배 상자는 종이로만 만들어 분리배출하기 쉽다."),
    ('P', "Many campers take it on fishing trips and to backyard dinners as well."),
    ('P', "의자를 펼친 크기는 가로 육십 세로 칠십 높이 백 센티미터쯤 된다."),
    ('P', "손님 사진 후기에는 해변과 숲속 캠핑장에서 찍은 모습이 많다."),
    ('N', "The frame can't be returned once the seal on the carry bag is broken."),
    ('P', "어른 둘이 함께 앉는 넓은 의자는 다음 달에 따로 나온다."),
    ('P', "Spare rubber caps and straps come in the same bag as the chair."),
    ('P', "가을에는 두꺼운 방석을 얹어 쓰는 손님도 많다."),
    ('P', "뼈대 이음새는 두 번 접어 끼우는 방식이라 손가락이 끼일 틈이 작다."),
    ('N', "어린이 혼자서는 의자를 접지 못한다."),
    ('P', "자주 묻는 질문은 아래 게시판에 모아 두었다."),
    ('P', "The bag has a small inner pocket that holds the repair kit."),
    ('P', "포장 비닐은 다음에 의자를 넣어 두는 덮개로 다시 써도 좋다."),
    ('P', "The chair folds flat in about ten seconds once you know the trick."),
    ('C', "Free returns apply only if the chair is still in its original bag."),
    ('P', "상담 버튼을 누르면 담당 직원이 바로 답한다."),
    ('P', "아이들이 앉아도 넉넉한 폭이라 가족 나들이에 잘 맞는다."),
    ('P', "Customers often pair it with our folding side table and a lantern."),
    ('N', "이 제품은 낚시용 의자가 아니라 일반 캠핑용이다."),
    ('P', "등받이 천은 지퍼로 열어 안쪽 쿠션을 꺼내 말릴 수 있다."),
    ('P', "바람이 센 날에는 다리 고리에 끈을 걸어 말뚝에 묶어 두면 든든하다."),
    ('P', "검은색 손잡이 끈은 손에 땀이 나도 덜 미끄럽다."),
    ('C', "의자 하나에 앉는 무게는 백 킬로그램 이하로 한다."),
    ('P', "The fabric color stays bright after a whole season in the sun."),
    ('P', "주말에는 주문이 몰려 보내는 날이 하루 늦어질 수 있다."),
    ('P', "매장에서 직접 앉아 보고 고르고 싶은 손님은 지도에서 가까운 곳을 찾으면 된다."),
    ('N', "Never leave the chair next to an open campfire or a gas heater."),
    ('P', "의자 아래 공간에 신발이나 작은 가방을 넣어 두기 좋다."),
    ('P', "The shoulder strap can be lengthened for taller campers."),
    ('P', "등받이 그물 주머니에는 휴대전화나 손전등을 넣기 알맞다."),
    ('N', "주문을 마친 뒤에는 색을 바꿀 수 없습니다."),
    ('P', "오래 쓰다 보면 천이 조금 늘어나 몸에 더 잘 맞는다."),
    ('P', "캠핑장에서 만난 이웃들이 어디서 샀는지 자주 묻는다는 후기가 많다."),
    ('P', "여름밤 별을 보며 기대어 앉기에 등받이 높이가 알맞다."),
    ('P', "The aluminum frame weighs about as much as a large water bottle."),
    ('P', "천을 갈아 끼우는 부품은 같은 모양 의자에 모두 맞는다."),
    ('P', "즐거운 캠핑 되시기를 바란다."),
];

/// 같은 쇼핑몰의 환불 규정: 문단 대부분이 조건 · 부정이라 천공할 것이 없다
const REFUND_POLICY: &[(char, &str)] = &[
    ('H', "환불 · 교환 규정"),
    ('C', "상품을 받은 날부터 칠 일 안에 신청한 경우에만 환불한다."),
    ('N', "사용한 흔적이 있으면 환불할 수 없다."),
    ('N', "포장을 뜯은 상품은 교환하지 않는다."),
    ('C', "단순 변심으로 반품하면 왕복 배송비 6000원을 받는다."),
    ('N', "할인 쿠폰으로 산 상품은 다른 상품으로 바꾸지 못한다."),
    ('P', "환불은 카드 결제를 취소하는 방식으로 진행한다."),
    ('C', "Refunds are issued only if the original receipt is attached."),
    ('N', "Gift cards cannot be exchanged for cash."),
    ('P', "처리 결과는 문자로 알려 준다."),
    ('N', "주문 제작 상품은 어떤 경우에도 환불이 되지 않는다."),
    ('P', "궁금한 점은 고객 센터에 문의하면 된다."),
];

pub fn bn_174(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L3: which path each vector takes
    let auto = EmbedMode::Auto;
    let live_page = auto.resolve(EmbedIntent::LocalExplore, EmbedRole::Document, true, 900, None, false);
    let outbox = auto.resolve(EmbedIntent::CanonicalShared, EmbedRole::Document, true, 900, None, false);
    let forced_outbox = EmbedMode::LocalPerforated.resolve(EmbedIntent::CanonicalShared, EmbedRole::Document, true, 900, None, false);
    let query = auto.resolve(EmbedIntent::LocalExplore, EmbedRole::Query, true, 900, None, false);
    let small_crop = auto.resolve(EmbedIntent::LocalExplore, EmbedRole::Document, true, 0, Some(12), false);
    out.check(
        "outbox_never_perforated_live_pages_are",
        live_page == EmbedMode::LocalPerforated
            && outbox == EmbedMode::CanonicalFull
            && forced_outbox == EmbedMode::CanonicalFull
            && query == EmbedMode::CanonicalFull
            && small_crop == EmbedMode::CanonicalFull
            && EmbedMode::LocalPerforated.sds_mode_suffix() != EmbedMode::CanonicalFull.sds_mode_suffix(),
        format!("live page {live_page:?}, outbox {outbox:?} / {forced_outbox:?}, query {query:?}, small crop {small_crop:?}"),
    );
    // L2: a long product page on a site seen for the first time. Live passes perforate long text by paragraph with the selector
    // apps/core embeddinggemma.rs calls: a paragraph with a negated clause or a condition word stays, with its neighbours
    let join = |page: &[(char, &str)]| page.iter().map(|(_, p)| *p).collect::<Vec<_>>().join("\n\n");
    let must = |page: &[(char, &str)]| page.iter().enumerate().filter(|(_, e)| matches!(e.0, 'N' | 'C')).map(|(i, _)| i).collect::<Vec<_>>();
    let page = join(PRODUCT_PAGE);
    let words = page.split_whitespace().count();
    let must_a = must(PRODUCT_PAGE);
    let pd = select_perforated_paragraphs(&page, PERFORATION_BUDGET);
    let kept_must = must_a.iter().filter(|i| pd.kept.contains(i)).count();
    let false_anchors: Vec<usize> = pd.anchors.iter().copied().filter(|&i| PRODUCT_PAGE[i].0 == 'P').collect();
    let savings = 1.0 - pd.text.split_whitespace().count() as f64 / words as f64;
    out.metric("page_words", words as f64);
    out.metric("negation_pins_kept", kept_must as f64 / must_a.len() as f64);
    out.metric("false_anchor_paragraphs", false_anchors.len() as f64);
    out.metric("perforation_savings", savings);
    out.check(
        "negation_and_condition_pins_kept_and_compute_saved",
        words >= 512 && pd.perforated() && kept_must == must_a.len() && false_anchors.is_empty() && savings >= 0.35,
        format!(
            "{words} words in {} paragraphs: {kept_must}/{} negated or conditioned kept, {} kept, anchors {:?}, false anchors {false_anchors:?}, savings {savings:.2}",
            pd.paragraphs,
            must_a.len(),
            pd.kept.len(),
            pd.anchors
        ),
    );
    // the louis-vision selector on the same page, for its defect record (it reads its word list as substrings)
    let lv = select_perforated_document_text(&page, PERFORATION_BUDGET);
    let lv_paras: Vec<&str> = lv.split("\n\n").collect();
    let lv_kept: Vec<usize> = (0..PRODUCT_PAGE.len()).filter(|&i| lv_paras.contains(&PRODUCT_PAGE[i].1)).collect();
    out.metric("lv_selector_fallback_full", if lv == page { 1.0 } else { 0.0 });
    out.metric("lv_selector_negation_pins_kept", must_a.iter().filter(|i| lv_kept.contains(i)).count() as f64 / must_a.len() as f64);
    out.metric("lv_selector_extra_paragraphs", lv_kept.iter().filter(|i| !pd.kept.contains(i)).count() as f64);
    // a refund policy where most paragraphs carry a condition: pinning would open more than the budget, so one full pass runs
    let policy = join(REFUND_POLICY);
    let dense = select_perforated_paragraphs(&policy, PERFORATION_BUDGET);
    out.check(
        "dense_policy_runs_one_full_pass",
        dense.fallback_full && !dense.perforated() && dense.text == policy,
        format!("{}/{} paragraphs would stay ({:.2}), fallback {}", dense.kept.len(), dense.paragraphs, dense.kept_ratio(), dense.fallback_full),
    );
    // L4: both passes go to the ledger under the perforated secondary scope, the full one with its fallback flag
    sink.perforation(&format!("nav|{W}|live-page"), pd.kept_ratio(), pd.fallback_full);
    sink.perforation(&format!("nav|{W}|policy-page"), dense.kept_ratio(), dense.fallback_full);
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W27-new-site"), "nav cold start");
    out.host("첫 프레임은 밀집 스캔, Frame 1+ 는 EmbedMode::Auto, 서버 · 로컬 병합 검색(search_merged)은 무왜곡", "premium-discount apps/core nav_live.rs · embeddinggemma.rs");
    out.host(
        "louis-vision 결함: select_perforated_document_text 가 낱말 목록을 부분 문자열로 견주어 '회원' · '직원' · '원하는' 을 금액으로 고정한다 (같은 쪽에서 4문단 더 남김). premium-discount-relay select_perforated_paragraphs 에 맡긴다",
        "louis-vision lv-core gemma_embed.rs (재고정 회차)",
    );
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-175

pub fn bn_175(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L1 · L2: 14 audit records in a Batch buffer (it flushes every 16). The RAII guard flushes on drop; the shutdown hook's flush_now
    // keeps them even when the guard is never dropped (a static that dies with the process)
    let dir = std::env::temp_dir().join(format!("pd-blind-nav-bn175-{}", ctx.seed));
    let _ = std::fs::create_dir_all(&dir);
    let lines = |path: &std::path::Path| std::fs::read_to_string(path).map_or(0, |t| t.lines().count());
    let write = |path: &std::path::Path| -> std::io::Result<ReflectionFlushGuard> {
        let _ = std::fs::remove_file(path);
        let g = ReflectionFlushGuard::open(path, ReflectionSyncPolicy::Batch)?;
        for i in 0..14 {
            g.write_raw_line(&format!("{{\"seq\":{i},\"kind\":\"index_audit\"}}"))?;
        }
        Ok(g)
    };
    let (dropped, hooked, lost) = (dir.join("dropped.jsonl"), dir.join("hooked.jsonl"), dir.join("lost.jsonl"));
    let mut io_ok = true;
    match write(&dropped) {
        Ok(g) => drop(g),
        Err(_) => io_ok = false,
    }
    match write(&hooked) {
        Ok(g) => {
            io_ok &= g.flush_now().is_ok();
            std::mem::forget(g);
        }
        Err(_) => io_ok = false,
    }
    match write(&lost) {
        Ok(g) => std::mem::forget(g),
        Err(_) => io_ok = false,
    }
    let (n_dropped, n_hooked, n_lost) = (lines(&dropped), lines(&hooked), lines(&lost));
    out.metric("records_lost_without_drop_or_hook", (14 - n_lost.min(14)) as f64);
    out.check(
        "audit_records_flushed_on_drop_and_by_the_hook",
        io_ok && n_dropped == 14 && n_hooked == 14 && n_lost < 14,
        format!("dropped {n_dropped}/14, hook {n_hooked}/14, neither {n_lost}/14"),
    );
    // L3 · L4: after the forced exit the on-device vault comes back from disk as it was, and the next run continues it
    let path = [screen("문서 색인"), press("폴더 고르기"), commit("색인 시작"), screen("색인 완료")];
    let ghost = pacemaker_course(W, &path, &[2_000, 3_000, 30_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let tl = timeline(&path, &[p1.paced_ms(2_000.0), p1.paced_ms(3_000.0), 30_000], 0);
    let run = reduce(W, &tl, &ghost.steps, &[]);
    let mut vault = Collection::default();
    for _ in 0..3 {
        vault.add_with_cap(&run, 64);
    }
    let saved = serde_json::to_string(&vault).unwrap_or_default();
    let mut restored: Collection = serde_json::from_str(&saved).unwrap_or_default();
    let same = restored == vault;
    restored.add_with_cap(&run, 64);
    let runs_after = restored.courses(&run.app).iter().find(|c| c.course == run.course).map_or(0, |c| c.runs);
    // PM-P7: the user's own course stays local even when the global portfolio marks it down
    let mut global = portfolio_entry(&ghost, Tier::Discount);
    global.course = "0xglobal".into();
    let picked = select_stratified_portfolio(&[global, portfolio_entry(&ghost, Tier::Neutral)], None, std::slice::from_ref(&run.course));
    out.check(
        "vault_restored_after_the_crash_and_continued",
        same && runs_after == 4 && picked.contains(&run.course),
        format!("restored equal {same}, runs after resuming {runs_after}, own course kept {}", picked.contains(&run.course)),
    );
    // the recovery banner: resume #1, discard #2
    let banner = vec![region("banner>resume", premium_discount_nav::Role::Button, "중단된 작업 재개", (0.30, 0.40, 0.18, 0.06)), region("banner>discard", premium_discount_nav::Role::Button, "버리기", (0.52, 0.40, 0.18, 0.06))];
    let (numbered, _) = StickyNumberer::new(StickyConfig::default()).update(banner, &HashMap::new(), MERGE_IOU, &premium_discount_nav::FrameContext { screen_key: Some("recovery".into()), ..Default::default() });
    let order: Vec<(Option<u8>, &str)> = numbered.iter().map(|n| (n.number, n.region.name.as_str())).collect();
    out.check("recovery_banner_resume_is_1_discard_is_2", order == [(Some(1), "중단된 작업 재개"), (Some(2), "버리기")], format!("{order:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W27-indexer-first"), "nav cold start");
    out.host("louis-vision 결함: ReflectionLogWriter 에 크기 회전이 없다 (force_rotate_files 없음, 20 MB 를 넘겨도 한 파일에 덧붙인다)", "louis-vision lv-sds audit_chain.rs (재고정 회차)");
    out.host("다시 켤 때 합치지 못한 원장을 접고 '중단된 작업 재개(#1) / 버리기(#2)' 를 묻는다", "louis-vision apps/louis · raon-zena pd_bridge.rs");
    let _ = std::fs::remove_dir_all(&dir);
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-176

fn device(total_gib: u64, unified: bool) -> RuntimeDeviceSummary {
    RuntimeDeviceSummary {
        backend_kind: if unified { RuntimeBackendKind::Vulkan } else { RuntimeBackendKind::Cuda },
        runtime_ordinal: 0,
        pci_bus_id: None,
        device_uuid: None,
        total_vram_bytes: Some(total_gib << 30),
        is_unified_memory: unified,
        is_software_adapter: false,
    }
}

pub fn bn_176(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2: case A, an 8 GB discrete GPU with 4,800 MiB usable and the idle vision model (1,438 MB) still resident
    let mib = 1u64 << 20;
    let a = device(8, false);
    let with_vision = select_heavy4b_precision(&a, (4_800 - 1_438) * mib, true);
    let after_purge = select_heavy4b_precision(&a, 4_800 * mib, true);
    // L3: case B, an 8 GB unified-memory laptop: never automatic Q8_0 (the system RAM would swap)
    let b = select_heavy4b_precision(&device(8, true), 6_000 * mib, true);
    let big_uma = select_heavy4b_precision(&device(32, true), 20_000 * mib, true);
    out.check(
        "purge_first_then_q8_and_uma_8gb_stays_q4",
        with_vision == QwenPrecision::Q4Km && after_purge == QwenPrecision::Q8_0 && b == QwenPrecision::Q4Km && big_uma == QwenPrecision::Q8_0,
        format!("A with vision {with_vision:?}, A after purge {after_purge:?}, B {b:?}, 32 GB UMA {big_uma:?}"),
    );
    // L4: language tags and the tier-2 script path. zh-tw stays its own slice; ru · th go to the 2B base; a broken glyph is caught
    let zh_tw = normalize_lang_tag("zh_TW");
    let plain_ru = select_cascade_step(false, true, false);
    let lossless = check_tier2_fallback_lossless("Привет, как дела? สวัสดีครับ");
    let broken = check_tier2_fallback_lossless("Пр\u{FFFD}вет");
    out.check(
        "zh_tw_own_slice_and_tier2_scripts_on_2b",
        zh_tw.as_deref() == Some("zh-tw") && normalize_lang_tag("zh").as_deref() == Some("zh") && plain_ru == CascadeStep::Step2Base2B && lossless && !broken,
        format!("zh_TW → {zh_tw:?}, ru · th step {plain_ru:?}, lossless {lossless}, broken caught {}", !broken),
    );
    // a tier-2 script page that also asks for crop escalation: measured, the 4B-only vocabulary would break the script
    let escalated_ru = select_cascade_step(false, true, true);
    out.metric("tier2_script_escalated_to_4b", f64::from(u8::from(escalated_ru == CascadeStep::Step3Heavy4B)));
    // Fixed in louis-vision and picked up by the re-pin: the tier-2 script is checked before crop escalation.
    out.check(
        "tier2_script_held_on_2b_under_crop_escalation",
        escalated_ru == CascadeStep::Step2Base2B,
        format!("ru · th asking for crop escalation → {escalated_ru:?}"),
    );
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W27-new-device"), "nav cold start");
    out.host("louis-vision 결함: 장치 환경 변수(LV_DEVICE · LV_GPU …)를 부를 때마다 다시 읽는다 (OnceLock 캐시 없음)", "louis-vision lv-core device.rs (재고정 회차)");
    out.host("유휴 비전을 CostBook 기준 PurgeScope::Phase 로 먼저 내린 뒤 정밀도를 고른다 (피크 4,306 MiB)", "premium-discount apps/core residency.rs · louis-vision lv-core");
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
    fn bn169_click_through_draft_guard_and_one_widget() {
        assert_eq!(run("BN-169").metrics["drafts_lost_to_slips"], 0.0);
    }

    #[test]
    fn bn170_period_from_the_guide_and_sql_bottleneck() {
        assert_eq!(run("BN-170").metrics["model_calls"], 0.0);
    }

    #[test]
    fn bn171_cold_sector_rescue_without_z_drift() {
        assert_eq!(run("BN-171").metrics["cross_sector_rescued"], 1.0);
    }

    #[test]
    fn bn172_lease_reclaim_handoff_and_escape_descent() {
        run("BN-172");
    }

    #[test]
    fn bn173_stage_lock_and_zero_vram_fusion() {
        run("BN-173");
    }

    #[test]
    fn bn174_outbox_full_and_negation_pins() {
        assert_eq!(run("BN-174").metrics["negation_pins_kept"], 1.0);
    }

    #[test]
    fn bn175_flush_guard_and_vault_restore() {
        run("BN-175");
    }

    #[test]
    fn bn176_precision_by_device_and_language_paths() {
        run("BN-176");
    }

    #[test]
    fn every_wave_v_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-169".."BN-177").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-v");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_v").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_v_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
