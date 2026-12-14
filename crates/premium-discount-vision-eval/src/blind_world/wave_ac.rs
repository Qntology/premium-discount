//! Wave AC · 엔터프라이즈 포렌식 감사 스튜디오(Docs Studio) · 5년 WORM 원장 (BN-225 ~ BN-232).
//!
//! 판정은 premium-discount 엔진과 louis-vision 엔진 크레이트가 한다: relay(고친 흔적 층 · 엄격한 금액 읽기), sds(감사 원장 해시 사슬 ·
//! 바깥 앵커 대조 · 드리프트), nav(화면 차이 · 마찰 함정 · 발화 잇기 · 무점멸 번호 · 화면 해시 · 실시간 마찰 · 귀책), nms(표 칸 주소),
//! lv-doc(A0 4 × 4 타일 · 겹침 덮기), lv-domain(7종 단서 설비 식별과 기권 · 연결자 상류 추적). Docs Studio 의 5관문 판정(G1 ~ G4) ·
//! 자동 종결 정책 · SQL AST 가드 · 보존 등급 · DSLI 와 결정론 10 % 사후감사 표집은 louis-vision 앱 몫이다.

use std::collections::{BTreeSet, HashMap, HashSet};

use lv_doc::vision::tiling::{a0_tiles, covering};
use lv_domain::identify::{identify_entity, trace_upstream_connectors, ConnectorEdge, EntityCandidate, EntityClues, IdentifyOutcome};
use premium_discount_eval::GateExit;
use premium_discount_nav::{
    region_delta, screen_hash, BehaviorParams, CoalesceOutcome, Episode, FrameContext, MarkOutcome, MarkType, Numbered, Region, Role, Signal,
    SpeechCoalescer, StickyConfig, StickyNumberer, UniversalChoiceBook, UniversalChoiceKind, MERGE_IOU, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells_by_role, TableCellContext};
use premium_discount_relay::{revision_layers, strict_amount, RevisionMark, RevisionRun};
use premium_discount_sds::audit::{verify_dir, verify_file, verify_with_anchor, AuditLog};
use premium_discount_sds::stats::Welford;
use premium_discount_verdict::Tier;

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline};
use super::kit::{
    ev, finish, friction_trace, marks_against, nav_cold_start, only_bottleneck, pacemaker_baselines, quota_d_survival, reduce, region, step_index, ACCESSIBLE,
};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::{TraceSink, NAV_BASE_HALF_LIFE_MS};

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-225", bn_225),
    ("BN-226", bn_226),
    ("BN-227", bn_227),
    ("BN-228", bn_228),
    ("BN-229", bn_229),
    ("BN-230", bn_230),
    ("BN-231", bn_231),
    ("BN-232", bn_232),
];

const W: &str = "W34";

fn cx(screen_key: &str, now_ms: i64) -> FrameContext {
    FrameContext { screen_key: Some(screen_key.into()), now_ms, ..FrameContext::default() }
}

fn number_of(v: &[Numbered], anchor: &str) -> Option<u8> {
    v.iter().find(|n| n.region.anchor == anchor).and_then(|n| n.number)
}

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

fn utterances(pieces: &[(u64, &str)]) -> Vec<String> {
    let mut coal = SpeechCoalescer::new();
    let mut said = Vec::new();
    for (t, piece) in pieces {
        if let CoalesceOutcome::Ready(s) | CoalesceOutcome::CancelledAndReplaced(s) = coal.push(piece, *t) {
            said.push(s);
        }
    }
    let last = pieces.last().map_or(0, |p| p.0);
    said.extend(coal.flush_if_due(last + SPEECH_COALESCE_WINDOW_MS));
    said
}

/// 글 안의 금액들 (낱말마다 엄격히 읽는다)
fn amounts(text: &str) -> Vec<i64> {
    text.split_whitespace().filter_map(|t| strict_amount(t.trim_end_matches([',', ')', '(']))).collect()
}

// ---------------------------------------------------------------------------------------------------------------- BN-225

pub fn bn_225(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: a purchase order with a tracked-change increase and an agreement whose old unit price is struck through, among plain lines
    let run = |text: &str, mark: RevisionMark| RevisionRun { text: text.into(), mark };
    let lines: Vec<Vec<RevisionRun>> = vec![
        vec![run("발주 금액 ", RevisionMark::None), run("1,000,000원", RevisionMark::Deleted), run("1,500,000원", RevisionMark::Inserted), run(" (부가세 별도)", RevisionMark::None)],
        vec![run("부품 단가 ", RevisionMark::None), run("18,000원", RevisionMark::Struck), run(" 12,000원", RevisionMark::None)],
        vec![run("운송비 ", RevisionMark::None), run("240,000원", RevisionMark::None)],
        vec![run("설치비 ", RevisionMark::None), run("380,000원", RevisionMark::None)],
        vec![run("검수비 ", RevisionMark::None), run("95,000원", RevisionMark::Struck), run(" 85,000원", RevisionMark::None)],
    ];
    let truth: i64 = 1_500_000 + 12_000 + 240_000 + 380_000 + 85_000;
    let (mut total, mut naive_total, mut removed, mut inserted) = (0i64, 0i64, Vec::new(), Vec::new());
    for l in &lines {
        let layers = revision_layers(l);
        total += amounts(&layers.current).iter().sum::<i64>();
        removed.extend(layers.removed.clone());
        inserted.extend(layers.inserted.clone());
        // the naive reading takes every run as text
        let all: String = l.iter().map(|r| format!("{} ", r.text)).collect();
        naive_total += amounts(&all).iter().sum::<i64>();
    }
    out.metric("current_total", total as f64);
    out.metric("naive_total", naive_total as f64);
    out.check(
        "deleted_and_struck_prices_never_summed",
        total == truth && naive_total != truth && removed.len() == 3 && inserted == ["1,500,000원"],
        format!("current total {total} (truth {truth}), naive {naive_total}; removed {removed:?}, inserted {inserted:?}"),
    );
    // PM-P3: the contradiction lock is committed, kept in the course
    let path = [screen("Docs Studio"), press("포렌식 토글"), press("고친 흔적 대조"), commit("G2 모순 잠금")];
    let sighted_ms = [2_000, 1_500, 4_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let r = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let keep = step_ref(W, &path[3]).hash;
    out.check("pm_p3_contradiction_lock_kept", r.steps.iter().any(|s| s.hash == keep), format!("{} steps", r.steps.len()));
    friction_trace(&mut sink, W, &r, &[], "");
    out.host("G2RejectContradictionLock 확정, Auto 모드여도 불이익 처분은 PendingOfficer (자동 종결 0)", "louis-vision lv-agent gates.rs · policy.rs · apps/louis");
    out.host("고친 흔적을 epistemic_plane 배지로 갈라 낭독하고, 경계에서 잘린 금액은 15 % 패딩 크롭으로 다시 읽는다", "louis-vision lv-doc · apps/louis (D1 · D9)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-226

pub fn bn_226(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p5 = ctx.persona("P5");
    // L1 · L2: a 35-megapixel A0 drawing in a 4 x 4 grid (10 % overlap); the delta pass marked two tiles with red-line edits
    let page = (7_016u32, 4_967u32);
    let tiles = a0_tiles(page);
    let changed: Vec<String> = vec![tiles[5].id.clone(), tiles[10].id.clone()];
    // 40 pieces of equipment; some straddle tile borders
    let mut equipment: Vec<(String, [f32; 4])> = Vec::new();
    for k in 0..40 {
        let (x, y) = (0.02 + 0.94 * rng.unit() as f32, 0.02 + 0.94 * rng.unit() as f32);
        equipment.push((format!("EQ-{k:02}"), [x, y, (x + 0.03).min(0.999), (y + 0.03).min(0.999)]));
    }
    // a piece placed across the border of the first changed tile (its centre in the neighbouring tile)
    let t5 = &tiles[5];
    let border_x = t5.x1 as f32 / page.0 as f32;
    equipment.push(("XV-1203".into(), [border_x - 0.005, t5.y0 as f32 / page.1 as f32 + 0.05, border_x + 0.03, t5.y0 as f32 / page.1 as f32 + 0.08]));
    // re-reading a changed tile sees every piece that touches it; a piece cut at its edge is read whole from the tile that covering()
    // names for it (with the 10 % overlap that is often the unchanged neighbour)
    let changed_tiles: Vec<&lv_doc::vision::tiling::Tile> = tiles.iter().filter(|t| changed.contains(&t.id)).collect();
    let detected: Vec<&(String, [f32; 4])> = equipment.iter().filter(|(_, b)| changed_tiles.iter().any(|t| t.touches(*b, page))).collect();
    let mut rescan: BTreeSet<String> = changed.iter().cloned().collect();
    for (_, b) in &detected {
        if !changed_tiles.iter().any(|t| t.contains(*b, page)) {
            rescan.extend(covering(&tiles, *b, page).into_iter().map(|t| t.id.clone()));
        }
    }
    let read_whole = |b: [f32; 4]| tiles.iter().filter(|t| rescan.contains(&t.id)).any(|t| t.contains(b, page)) || covering(&tiles, b, page).iter().all(|t| rescan.contains(&t.id));
    let engine: BTreeSet<&str> = detected.iter().filter(|(_, b)| read_whole(*b)).map(|(n, _)| n.as_str()).collect();
    // the truth from pixel intervals: a box overlaps a changed tile's rectangle
    let px = |b: [f32; 4]| [b[0] * page.0 as f32, b[1] * page.1 as f32, b[2] * page.0 as f32, b[3] * page.1 as f32];
    let truth: BTreeSet<&str> = equipment
        .iter()
        .filter(|(_, b)| {
            let p = px(*b);
            tiles.iter().filter(|t| changed.contains(&t.id)).any(|t| p[0] < t.x1 as f32 && p[2] > t.x0 as f32 && p[1] < t.y1 as f32 && p[3] > t.y0 as f32)
        })
        .map(|(n, _)| n.as_str())
        .collect();
    let saved = 1.0 - rescan.len() as f64 / tiles.len() as f64;
    out.metric("vlm_tiles_saved", saved);
    out.metric("border_rescans", (rescan.len() - changed.len()) as f64);
    out.check(
        "changed_tiles_only_and_border_equipment_kept",
        tiles.len() == 16 && engine == truth && engine.len() == detected.len() && engine.contains("XV-1203") && saved >= 0.75,
        format!(
            "{} changed tiles + {} border rescans of 16 ({:.1} % saved); {} pieces read whole of {} touching, the border valve included {}",
            changed.len(),
            rescan.len() - changed.len(),
            saved * 100.0,
            engine.len(),
            truth.len(),
            engine.contains("XV-1203")
        ),
    );
    // L3 · L4: from the downstream alarm, across the off-page connector, two hops up to the stuck valve
    let edges = [
        ConnectorEdge { from_node: "FT-77".into(), to_node: "ALARM-07".into(), connector_id: "OPC-103-101".into() },
        ConnectorEdge { from_node: "XV-1203".into(), to_node: "FT-77".into(), connector_id: "LINE-2PW-14".into() },
        ConnectorEdge { from_node: "TK-1".into(), to_node: "XV-1203".into(), connector_id: "LINE-2PW-12".into() },
        ConnectorEdge { from_node: "PSV-9".into(), to_node: "ALARM-11".into(), connector_id: "OPC-103-102".into() },
    ];
    let reached = trace_upstream_connectors(&edges, "ALARM-07", 2);
    let valve = reached.iter().find(|(n, _, _)| n == "XV-1203");
    out.check(
        "two_hop_upstream_valve_reached",
        valve.is_some_and(|(_, d, trail)| *d == 2 && trail[0] == "OPC-103-101") && !reached.iter().any(|(n, _, _)| n == "TK-1" || n == "PSV-9"),
        format!("{reached:?}"),
    );
    // PM-P1: 50 sighted pan-and-zoom passes over the whole sheet against 3 changed-tile walks: the detour survives
    let sighted = [screen("A0 도면"), press("확대 · 이동하며 찾기"), commit("리비전 확인")];
    let ghost = pacemaker_course(W, &sighted, &[9_000, 2_000], 50, 0.10, 0, &mut rng);
    let detour_path = [screen("A0 도면"), press("변경 타일 배지"), press("OPC 2홉 점프"), commit("리비전 확인")];
    let detour = pacemaker_course(W, &detour_path, &[3_000, 2_000, 2_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let survival = quota_d_survival(&ghost, &[&detour]);
    let run = reduce(W, &timeline(&detour_path, &[3_000.0, 2_000.0, 2_000.0].map(|ms| p5.paced_ms(ms)), 0), &detour.steps, &[]);
    let marks = marks_against(&run, &detour, p5.rho_u, 0);
    out.check("pm_p1_changed_tile_walk_survives", survival == 1.0 && marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("survival {survival}, marks {marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("ZZD1 로 바뀐 타일을 고르고, 표제란(TitleBlock 5/5) 리비전을 확인한다", "louis-vision lv-doc vision/delta.rs · apps/louis (D12)");
    out.host("#btn-opc-jump 로 다른 도면의 상류 밸브(개도 18 %)로 뷰포트 · 음성 초점을 옮긴다", "louis-vision apps/louis");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-227

fn pump(id: &str) -> EntityCandidate {
    EntityCandidate {
        id: id.into(),
        symbol_class: "centrifugal_pump".into(),
        canonical_tag: id.into(),
        upstream: Some("TK-1".into()),
        downstream: Some("HX-2".into()),
        line_spec: Some("2\"-PW-101".into()),
        zone: Some("Z3".into()),
    }
}

pub fn bn_227(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2: the nameplate is lost to soot (L3: no text); the twin standby pumps share symbol, line, zone and upstream tank
    let pool = [pump("P-101A"), pump("P-101B")];
    let clues = EntityClues {
        symbol_class: Some("centrifugal_pump".into()),
        residual_tag: None,
        neighbor_upstream: Some("TK-1".into()),
        neighbor_downstream: None,
        line_spec: Some("2\"-PW-101".into()),
        embed_sim_by_candidate: HashMap::from([("P-101A".to_string(), 1.0 / 3.0), ("P-101B".to_string(), 0.0)]),
        nominal_zone: Some("Z3".into()),
    };
    let outcome = identify_entity(&clues, &pool);
    let abstained = matches!(&outcome, IdentifyOutcome::PendingOfficer { top: Some(t), margin, reason, .. } if t == "P-101A" && (*margin - 0.4).abs() < 1e-3 && *reason == "ambiguous_gap_below_1_0");
    // which clues tell the twins apart: only the picture similarity
    let differ: Vec<&str> = [
        ("기호", pool[0].symbol_class == pool[1].symbol_class),
        ("상류", pool[0].upstream == pool[1].upstream),
        ("배관 규격", pool[0].line_spec == pool[1].line_spec),
        ("구역", pool[0].zone == pool[1].zone),
        ("그림 유사도", clues.embed_sim_by_candidate.get("P-101A") == clues.embed_sim_by_candidate.get("P-101B")),
    ]
    .iter()
    .filter(|(_, same)| !same)
    .map(|(n, _)| *n)
    .collect();
    out.check(
        "twin_pumps_left_to_the_officer",
        abstained && differ == ["그림 유사도"],
        format!("{outcome:?}; the twins differ only in {differ:?}"),
    );
    // with the residual tag readable (L1 damage), the same engine identifies at once: it does not always abstain
    let readable = EntityClues { residual_tag: Some("101A".into()), ..clues.clone() };
    let clear = identify_entity(&readable, &pool);
    out.check("readable_tag_identifies", matches!(&clear, IdentifyOutcome::Identified { id, .. } if id == "P-101A"), format!("{clear:?}"));
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W34-l1-l3-card"), "nav cold start");
    out.host("[Field-3D 현장 명판 재촬영 요청] 으로 SessionStatus::AwaitingField 보류를 하달하고 7종 단서 기여도를 항목별로 낭독", "louis-vision apps/louis · lv-domain identify (D12)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-228

pub fn bn_228(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2: the officer picks "ApprovalNotice" for an expired, contradicted case; the selector snaps back and a badge appears
    let hud = |form: &str, badge: bool| {
        let mut v = vec![
            region("gate-hud>verdict", Role::Text, "G1ExpiredMandatoryReject · 모순 거절", (0.70, 0.10, 0.28, 0.05)),
            region("gate-hud>form", Role::Input, form, (0.70, 0.20, 0.28, 0.05)),
            region("gate-hud>amount", Role::Input, "수동 금액", (0.70, 0.30, 0.28, 0.05)),
            region("gate-hud>issue", Role::Button, "통지서 발행", (0.70, 0.40, 0.16, 0.05)),
        ];
        if badge {
            v.push(region("gate-hud>form-override-badge", Role::Text, "overridden: true · 양식 자동 교정", (0.70, 0.26, 0.28, 0.03)));
        }
        v
    };
    let before = hud("처분 양식: ApprovalNotice (승인 통지)", false);
    let after = hud("처분 양식: RejectNotice (거절 통지)", true);
    let d = region_delta(&before, &after);
    let renamed: Vec<&str> = d.renamed.iter().map(|j| after[*j].name.as_str()).collect();
    let added: Vec<&str> = d.added.iter().map(|j| after[*j].name.as_str()).collect();
    out.check(
        "form_snap_and_override_badge_briefed",
        renamed == ["처분 양식: RejectNotice (거절 통지)"] && added == ["overridden: true · 양식 자동 교정"] && d.moved.is_empty() && d.removed.is_empty(),
        format!("renamed {renamed:?}, added {added:?}"),
    );
    // L3 · L4: a manual increase above the evidence limit is read strictly and held before submit; a decrease passes
    let limit = strict_amount("85,000,000원");
    let tries = ["90,000,000원", "80,000,000원", "85,000,0000원"];
    let verdicts: Vec<(&str, &str)> = tries
        .iter()
        .map(|t| match (strict_amount(t), limit) {
            (Some(v), Some(l)) if v > l => (*t, "증액 차단"),
            (Some(_), Some(_)) => (*t, "감액 허용"),
            _ => (*t, "다시 입력"),
        })
        .collect();
    out.metric("unproven_increases_passed", verdicts.iter().filter(|(t, v)| *t == "90,000,000원" && *v != "증액 차단").count() as f64);
    out.check(
        "manual_increase_above_the_evidence_is_held",
        verdicts == [("90,000,000원", "증액 차단"), ("80,000,000원", "감액 허용"), ("85,000,0000원", "다시 입력")],
        format!("{verdicts:?}"),
    );
    // PM-P4: "ApprovalNotice" heads the dropdown; past picks of it on reject cases were snapped back with friction: a trap, ordered last
    let options = vec![
        region("form>approval", Role::Menu, "ApprovalNotice (승인 통지)", (0.70, 0.26, 0.28, 0.04)),
        region("form>supplement", Role::Menu, "SupplementNotice (보완 통지)", (0.70, 0.31, 0.28, 0.04)),
        region("form>reject", Role::Menu, "RejectNotice (거절 통지)", (0.70, 0.36, 0.28, 0.04)),
    ];
    let keys: Vec<&str> = options.iter().map(|r| r.anchor.as_str()).collect();
    let mut book = UniversalChoiceBook::default();
    for i in 0..40 {
        let chosen = match i % 4 {
            0 => "form>approval",
            1 => "form>supplement",
            _ => "form>reject",
        };
        book.observe_pick(chosen, &keys, true);
        if chosen == "form>approval" {
            book.observe_post_pick_1hop(chosen, 3.0, Some(1_200), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.2, Some(20_000), false, 0.1);
        }
    }
    let tiers: HashMap<String, Tier> = keys.iter().map(|k| (k.to_string(), book.classify(k).tier())).collect();
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(options.clone(), &HashMap::new(), MERGE_IOU, &cx("W34-form", 0));
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(options, &tiers, MERGE_IOU, &cx("W34-form", 0));
    let last = judged.iter().filter_map(|n| n.number).max();
    out.check(
        "pm_p4_approval_notice_is_a_friction_trap_ordered_last",
        book.classify("form>approval") == UniversalChoiceKind::FrictionTrap && number_of(&plain, "form>approval") == Some(1) && number_of(&judged, "form>approval") == last,
        format!("before #{:?}, after #{:?} of {last:?}", number_of(&plain, "form>approval"), number_of(&judged, "form>approval")),
    );
    sink.nav_friction(&mut pacemaker_baselines(&app_hash("W34-gate-hud")), &app_hash("W34-gate-hud"), "0xgate-hud", &peek_episode("#evidence-pane", 3_000), 9_000, &BehaviorParams::default(), "");
    out.host("G2BlockUnprovenEdit 로 증빙 없는 수동 증액을 막고(감액만 허용), 셀렉터를 RejectNotice 로 강제 스냅", "louis-vision lv-agent gates.rs · apps/louis (UI-L3)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-229

pub fn bn_229(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p3) = (ctx.persona("P1"), ctx.persona("P3"));
    // L2 · L3: the G3 panel; approving with no justification is locked, and the law exception still needs evidence and the team lead
    let panel = |justification: &str, evidence: bool, cosign: bool| {
        vec![
            region("g3>justification", Role::Input, &format!("소명 사유: {justification}"), (0.30, 0.20, 0.40, 0.05)),
            region("g3>evidence", Role::Button, if evidence { "근거 첨부됨" } else { "근거 첨부" }, (0.30, 0.28, 0.18, 0.05)),
            region("g3>cosign", Role::Input, if cosign { "팀장 공동서명 (서명됨)" } else { "팀장 공동서명 (미서명)" }, (0.50, 0.28, 0.20, 0.05)),
            region("g3>approve", Role::Button, "승인", (0.30, 0.36, 0.12, 0.05)),
        ]
    };
    let missing = |p: &[Region]| -> Vec<&'static str> {
        let mut m = Vec::new();
        if p[0].name.ends_with("None") {
            m.push("소명 사유");
        }
        if !p[1].name.ends_with("됨") {
            m.push("근거 첨부");
        }
        if p[2].name.contains("미서명") {
            m.push("팀장 공동서명");
        }
        m
    };
    let steps_seen = [panel("None", false, false), panel("ApplyLawException", false, false), panel("ApplyLawException", true, false), panel("ApplyLawException", true, true)];
    let gaps: Vec<Vec<&str>> = steps_seen.iter().map(|p| missing(p)).collect();
    // what changed between two looks at the panel is briefed (the delta of the panel)
    let d = region_delta(&steps_seen[2], &steps_seen[3]);
    out.check(
        "missing_requirements_named_until_none_left",
        gaps[0] == ["소명 사유", "근거 첨부", "팀장 공동서명"] && gaps[1] == ["근거 첨부", "팀장 공동서명"] && gaps[2] == ["팀장 공동서명"] && gaps[3].is_empty() && d.renamed.len() == 1,
        format!("{gaps:?}; last change {:?}", d.renamed.iter().map(|j| steps_seen[3][*j].name.as_str()).collect::<Vec<_>>()),
    );
    // L4: P3 chooses the law exception in pieces; one utterance
    let said = utterances(&[(1_000, "법령 예외로..."), (2_300, "바꾸고"), (3_400, "근거 붙여 줘")]);
    out.check("p3_split_choice_one_utterance", said.len() == 1 && said[0].contains("법령 예외로"), format!("{said:?}"));
    // PM-P5: waiting for the team lead's co-signature is the single bottleneck of the exception course, for P1 and P3
    let path = [screen("G3 소명 패널"), press("법령 예외 선택"), press("근거 첨부"), press("팀장 공동서명"), commit("예외 승인")];
    let sighted_ms = [2_000, 2_500, 6_000, 1_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for who in [&p1, &p3] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let r = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        let d = step_index(W, &r, &path[3]);
        let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &r, d, &[Signal::Retried, Signal::Backtracked], &[]);
        out.check(&format!("pm_p5_{}_only_the_cosign_at_fault", who.id.to_lowercase()), only_d && cruise == 0, format!("step {d}, mask {mask:#06b}"));
    }
    out.host("G3InterceptRubberStamp 로 무근거 승인을 하드 잠그고, team_lead_cosign 없이는 예외 승인을 막는다", "louis-vision lv-agent gates.rs · apps/louis (D2 · UI-L3)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-230

pub fn bn_230(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L4: the lawful SELECT's aggregate table: 8 vendors x (누적 정산액 · 건수 · 최근 청구일); questions land on the cell asked for
    let vendors = ["가람상사", "누리기공", "다온물류", "라온테크", "마루건설", "바른설비", "사랑정밀", "아름전기"];
    let cols = ["누적 정산액", "건수", "최근 청구일"];
    let mut cells: Vec<TableCellContext> = Vec::new();
    let mut want: Vec<(String, usize)> = Vec::new();
    for (r, v) in vendors.iter().enumerate() {
        for (c, k) in cols.iter().enumerate() {
            let label = match c {
                0 => format!("{},000,000원", 12 + 7 * r),
                1 => format!("{}건", 3 + r),
                _ => format!("2026-11-{:02}", 2 + r),
            };
            want.push((format!("{v} {k}"), cells.len()));
            cells.push(TableCellContext { table_title: "거래처별 누적 정산".into(), row_header: (*v).into(), col_header: (*k).into(), cell_role: "value".into(), raw_label: label });
        }
    }
    let e = HashedNgramEmbedder::default();
    let asks: Vec<Vec<f32>> = want.iter().map(|(q, _)| e.embed(q)).collect();
    let (got, diags) = assign_table_cells_by_role(&asks, &vec!["value"; asks.len()], &cells, &e, 0.0, 0.02);
    for d in &diags {
        sink.tie(&format!("nav|{W}|거래처별 누적 정산"), d.tie, d.accepted);
    }
    let right = got.iter().zip(&want).filter(|(g, (_, w))| g.map(|x| x.0) == Some(*w)).count();
    let wrong = got.iter().zip(&want).filter(|(g, (_, w))| g.is_some_and(|x| x.0 != *w)).count();
    out.check("aggregate_cells_answered_never_wrong", wrong == 0 && right > 0, format!("{right}/{} right, {wrong} wrong", want.len()));
    // the accumulated amounts are read strictly; the split-billing suspicion (several claims just under the 50,000,000 approval line)
    let claims = ["49,800,000원", "49,900,000원", "49,700,000원", "12,000,000원"];
    let under_line = claims.iter().filter_map(|c| strict_amount(c)).filter(|v| (45_000_000..50_000_000).contains(v)).count();
    out.check("split_billing_suspicion_read", under_line == 3, format!("{under_line} claims just under the approval line"));
    // PM-P2: a look at the SQL help pane and back is a peek
    let p = BehaviorParams::default();
    let cc = app_hash("W34-sql-card");
    let mut b = pacemaker_baselines(&cc);
    let episode = peek_episode("#sql-help", 4_000);
    let dd = b.decide(&cc, "0xsql-card", None, &episode, &p);
    out.check("pm_p2_sql_help_peek_not_marked_down", dd.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", dd.screen.mark, dd.screen.z));
    sink.nav_friction(&mut b, &cc, "0xsql-card-2", &episode, 9_000, &p, "");
    out.host("5중 SQL AST 가드(화이트리스트 Arrow 뷰 5종 · 단일 SELECT · LIMIT <= 200 · 현재 vault_id 강제 바인딩)로 다중 쿼리 · 타 금고 조회를 0 ms 에 막고 사유를 낭독", "louis-vision apps/louis sql_guard.rs (UI-L2, DataFusion)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-231

pub fn bn_231(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1: a 400-line audit chain; louis-vision keeps a copy of its head (the cross-app anchor).
    // 같은 시드라도 테스트가 병렬 실행될 수 있으므로 프로세스 안에서 유일한 임시 경로를 쓴다.
    static NEXT_BN231_DIR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let unique = NEXT_BN231_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "pd-bn231-{}-{}-{unique}",
        std::process::id(),
        ctx.seed
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let head = AuditLog::open(&dir, "worm-2026", 512).ok().map(|mut log| {
        for k in 0..400 {
            log.info("worm", format!("seg {} rec {k} retention {}", k / 50, if k % 3 == 0 { "HighImpactAi5Y" } else { "Standard1Y" }));
        }
        let h = (log.path().map(std::path::Path::to_path_buf), log.last_seq(), log.last_hash().to_string());
        drop(log);
        h
    });
    let Some((Some(path), seq, hash)) = head else {
        out.check("audit_chain_written", false, "could not open the audit log");
        return finish(out, sink);
    };
    let original = std::fs::read_to_string(&path).unwrap_or_default();
    let lines: Vec<&str> = original.lines().collect();
    let anchors = std::fs::read_to_string(dir.join("anchors.json")).unwrap_or_default();
    let restore = |text: &str, anchor_file: &str| {
        let _ = std::fs::write(&path, text);
        let _ = std::fs::write(dir.join("anchors.json"), anchor_file);
    };
    // L2 · L3: four attacks, each on a fresh copy
    let flip = original.replacen("rec 212 ", "rec 213 ", 1);
    restore(&flip, &anchors);
    let a1 = verify_file(&path).err().map(|e| e.line_no);
    let mut swapped = lines.clone();
    swapped.swap(119, 120);
    restore(&(swapped.join("\n") + "\n"), &anchors);
    let a2 = verify_file(&path).err().map(|e| e.line_no);
    let cut = lines[..370].join("\n") + "\n";
    restore(&cut, &anchors);
    let a3 = verify_dir(&dir, None).first().map(|r| (r.chain_ok, r.anchor_ok));
    // the tail is cut and anchors.json rewritten to the new head: the folder alone looks clean, the cross-app anchor does not
    let cut_head = verify_file(&path).map(|o| o.last_hash).unwrap_or_default();
    let forged = anchors.replace(&format!("\"seq\": {seq}"), "\"seq\": 370").replace(&hash, &cut_head);
    restore(&cut, &forged);
    let a4_dir = verify_dir(&dir, None).first().map(|r| (r.chain_ok, r.anchor_ok));
    let a4 = verify_with_anchor(&path, seq, &hash).err().map(|e| e.line_no);
    restore(&original, &anchors);
    let clean = verify_with_anchor(&path, seq, &hash).map(|o| o.lines).ok();
    let _ = std::fs::remove_dir_all(&dir);
    let caught = [a1 == Some(213), a2 == Some(120), a3 == Some((true, Some(false))), a4_dir == Some((true, Some(true))) && a4 == Some(371)];
    let exit = if caught.iter().all(|c| *c) { GateExit::AuditError } else { GateExit::Pass };
    out.metric("attacks_caught", caught.iter().filter(|c| **c).count() as f64);
    out.check(
        "byte_flip_reorder_cut_and_forged_anchor_all_caught",
        caught.iter().all(|c| *c) && clean == Some(400) && exit.code() == 2,
        format!("flip at line {a1:?}, reorder at {a2:?}, cut: (chain, anchor) {a3:?}, forged anchor: folder {a4_dir:?} / cross-app at line {a4:?}; intact {clean:?}"),
    );
    // PM-P6: the WORM viewer was redesigned; the verification course slowed for two weeks: drift shrinks the half-life
    let mut wf = Welford::default();
    for i in 0..60 {
        wf.push(2.5 + 0.25 * ((i % 5) as f64 - 2.0) / 2.0, 14);
    }
    for _ in 0..14 {
        wf.push(5.8, 14);
    }
    let dz = wf.drift_z();
    let h = sink.drift(&format!("nav|{W}|WORM 검증"), dz, wf.n);
    out.check("pm_p6_drift_shrinks_half_life", dz >= 1.5 && h < NAV_BASE_HALF_LIFE_MS, format!("drift_z {dz:.2}, half-life {:.1} d", h / 86_400_000.0));
    out.host("보존 등급 배지(HighImpactAi5Y 1,825일 · Standard1Y 365일)와 백업 세그먼트 대조, 감사 무결성 리포트 봉인", "louis-vision lv-sds · apps/louis (Phase 15)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-232

pub fn bn_232(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    // L1: a shift's burst of 50 documents from 18 domains (10 delivered twice unchanged); each one's review screen is numbered once
    let mut s = StickyNumberer::new(StickyConfig::default());
    let mut seen: HashSet<String> = HashSet::new();
    let (mut renumbered, mut skipped, mut worst_us, mut times) = (0usize, 0usize, 0u128, Vec::new());
    for k in 0..60usize {
        let doc = if k >= 50 { k - 50 } else { k };
        let regions: Vec<Region> = (0..20)
            .map(|i| region(&format!("studio>doc[{doc}]>field[{i}]"), if i % 4 == 0 { Role::Button } else { Role::Text }, &format!("도메인 {} 항목 {i}", doc % 18), (0.05 + 0.3 * (i % 3) as f32, 0.05 + 0.045 * (i / 3) as f32, 0.28, 0.04)))
            .collect();
        let template: String = regions.iter().map(|r| format!("{}={}", r.anchor, r.name)).collect::<Vec<_>>().join("|");
        let key = screen_hash(&format!("W34-doc-{doc}"), &template).unwrap_or_default();
        if !seen.insert(key.clone()) {
            skipped += 1;
            continue;
        }
        let start = std::time::Instant::now();
        let _ = s.update(regions, &HashMap::new(), MERGE_IOU, &cx(&key, k as i64 * 40));
        let us = start.elapsed().as_micros();
        worst_us = worst_us.max(us);
        times.push(us);
        renumbered += 1;
    }
    times.sort_unstable();
    let p50 = times.get(times.len() / 2).copied().unwrap_or(0);
    out.metric("numbering_max_us", worst_us as f64);
    out.metric("numbering_p50_us", p50 as f64);
    out.check(
        "burst_numbered_once_each_within_the_hold_budget",
        renumbered == 50 && skipped == 10 && worst_us < 2_000,
        format!("{renumbered} screens numbered, {skipped} unchanged re-deliveries skipped; hold p50 {p50} us, max {worst_us} us"),
    );
    // PM-P3: every persona's review course keeps its committed disposition
    let path = [screen("교대 대기열"), press("우선순위 정렬"), press("심사 카드"), commit("처분 확정")];
    let sighted_ms = [1_500, 1_000, 5_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let keep = step_ref(W, &path[3]).hash;
    let mut kept = Vec::new();
    for id in ["P1", "P2", "P3", "P5", "P6", "P7"] {
        let who = ctx.persona(id);
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let r = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        kept.push((id, r.steps.iter().any(|s| s.hash == keep)));
        friction_trace(&mut sink, W, &r, &[], "");
    }
    out.check("pm_p3_every_persona_keeps_the_disposition", kept.iter().all(|(_, k)| *k), format!("{kept:?}"));
    out.host("교대 자동화 부하 지수 DSLI_18 <= 0.72 를 지키도록 고확신 수익적 건을 나누고 우선순위 큐로 정렬(CalmCompass 연동)", "louis-vision lv-agent · apps/louis (D7)");
    out.host("자동 종결 건의 결정론 10 % 사후감사 표집(case_id 해시) 누락 0", "louis-vision lv-agent policy.rs post_audit_sample (D8)");
    finish(out, sink)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blind_world::suite::{contract, Ctx};

    fn run_case(id: &str) -> CaseOutcome {
        let c = contract();
        let case = c["cases"].as_array().unwrap().iter().find(|x| x["id"] == id).unwrap().clone();
        let params = c["params"].clone();
        let (_, f) = RUNNERS.iter().find(|(r, _)| *r == id).unwrap();
        let out = f(&Ctx { case: &case, params: &params, seed: params["diag_world_seed"].as_u64().unwrap() });
        assert!(out.passed(), "{id}: {:#?}\n{:#?}", out.failures(), out.metrics);
        out
    }

    #[test]
    fn bn225_revision_layers() {
        assert_eq!(run_case("BN-225").metrics["current_total"], 2_217_000.0);
    }

    #[test]
    fn bn226_changed_tiles_and_two_hops() {
        assert!(run_case("BN-226").metrics["vlm_tiles_saved"] >= 0.75);
    }

    #[test]
    fn bn227_twin_pumps_abstain() {
        run_case("BN-227");
    }

    #[test]
    fn bn228_form_snap_and_amount_lock() {
        assert_eq!(run_case("BN-228").metrics["unproven_increases_passed"], 0.0);
    }

    #[test]
    fn bn229_g3_requirements() {
        run_case("BN-229");
    }

    #[test]
    fn bn230_aggregate_table() {
        run_case("BN-230");
    }

    #[test]
    fn bn231_worm_attacks() {
        assert_eq!(run_case("BN-231").metrics["attacks_caught"], 4.0);
    }

    #[test]
    fn bn232_shift_burst() {
        assert!(run_case("BN-232").metrics["numbering_max_us"] < 2_000.0);
    }

    #[test]
    fn every_wave_ac_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-225".."BN-233").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-ac");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_ac").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_ac_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
