//! Wave AA · 기업 보안 메일 · 캡처 차단 DRM 문서 뷰어 · N2SF 망연계 반출 (BN-209 ~ BN-216).
//!
//! 판정은 premium-discount 엔진이 한다: nav(검은 캡처 관문 · 개인정보 차폐 · 동형 문자 주소 · 방향 제어로 숨긴 확장자 · 붙여 넣은 글의
//! 숨은 토막 · 신원 흔적 · 줄 이름표 · 키 바운스 · 발화 잇기 · 무점멸 번호와 #0 뱅크 · 마찰 함정 · 실시간 마찰 · 귀책), nms(워터마크 조각 ·
//! 표 칸 주소), relay(엄격한 금액 읽기), analytic(언어 시간대), sds(감사 원장 · 드리프트), window(창 표시 친화도). louis-vision 의 인가된
//! 금고 리더 · 문서 재조립(Reverse-CDR) · 5관문 판정(G4) · 자동 종결 정책 · 워터마크 화소 분리는 호스트 몫이다.

use std::collections::{HashMap, HashSet};

use premium_discount_analytic::time::{date_of_ms, lang_clock};
use premium_discount_nav::{
    bidi_spoofed_extension, clean_paste, evaluate_privacy, filter_keyboard_bounces, homoglyph_of, identity_leaks, names_in_context, paste_hazards, scrub_name,
    select_stratified_portfolio, BehaviorParams, CaptureGuard, CaptureVerdict, CoalesceOutcome, Collection, Episode, FrameContext, KeyPress, KeyVerdict,
    KinematicProfile, MarkType, Numbered, PasteHazard, PastedRun, PrivacyProbeInput, Region, Role, Signal, SpeechCoalescer, StickyConfig, StickyNumberer,
    UniversalChoiceBook, UniversalChoiceKind, MERGE_IOU, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_nms::embed::{HashedNgramEmbedder, TextEmbedder};
use premium_discount_nms::spatial::{assign_table_cells_by_role, watermark_fragments, TableCellContext};
use premium_discount_relay::strict_amount;
use premium_discount_sds::audit::{verify_file, AuditLog, Level};
use premium_discount_sds::stats::Welford;
use premium_discount_verdict::Tier;
use premium_discount_window::{PxRect, VisibleWindowEntry, WindowInfo, WDA_EXCLUDEFROMCAPTURE};
use sha2::{Digest, Sha256};

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline};
use super::kit::{
    ev, finish, friction_trace, nav_cold_start, only_bottleneck, pacemaker_baselines, portfolio_entry, reduce, region, shielded, step_index, ACCESSIBLE,
};
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::{TraceSink, NAV_BASE_HALF_LIFE_MS};

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-209", bn_209),
    ("BN-210", bn_210),
    ("BN-211", bn_211),
    ("BN-212", bn_212),
    ("BN-213", bn_213),
    ("BN-214", bn_214),
    ("BN-215", bn_215),
    ("BN-216", bn_216),
];

const W: &str = "W32";
const PAGE: [u8; 3] = [255, 255, 255];
const INK: [u8; 3] = [33, 33, 33];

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

fn run(text: &str, size_pt: f32, color: [u8; 3]) -> PastedRun {
    PastedRun { text: text.into(), size_pt, color, background: None, hidden: false }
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

/// "1,200,000원" 꼴
fn won(v: i64) -> String {
    let s = v.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    format!("{}{out}원", if v < 0 { "-" } else { "" })
}

fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

// ---------------------------------------------------------------------------------------------------------------- BN-209

pub fn bn_209(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    let black = vec![0u8; 64 * 36];
    let page: Vec<u8> = (0..64 * 36).map(|i| if i % 5 == 0 { 40 } else { 235 }).collect();
    // L1: the desktop DRM viewer sets WDA_EXCLUDEFROMCAPTURE (0x11): the capture leaves it out and shows the mail window behind it,
    // readable pixels that are not this document. L2: a web viewer behind a hardware overlay gives black frames and no flag
    let viewer = VisibleWindowEntry {
        info: WindowInfo { hwnd: 0x2a10, pid: 4120, exe_path: None, exe_name: Some("secureviewer.exe".into()), title: "[대외비] 2026 조직 개편안".into() },
        class_name: "SecureDocView".into(),
        rect: PxRect { left: 0, top: 0, right: 1920, bottom: 1040 },
        ex_style: 0,
        display_affinity: WDA_EXCLUDEFROMCAPTURE,
    };
    let mut g = CaptureGuard::new();
    let (mut vision_calls, mut naive_calls) = (0usize, 0usize);
    let (mut blocked_a, mut blocked_b): (Option<(usize, bool)>, Option<(usize, bool)>) = (None, None);
    for f in 0..12 {
        match g.observe("secureviewer.exe#2a10", viewer.capture_protected(), &page) {
            CaptureVerdict::Readable => vision_calls += 1,
            CaptureVerdict::Skip => {}
            CaptureVerdict::Blocked { by_flag } => {
                blocked_a.get_or_insert((f, by_flag));
            }
        }
        // the naive pipeline reads what the capture shows: the mail window behind, as if it were this document
        naive_calls += 1;
    }
    for f in 0..12 {
        match g.observe("browser#drm-tab", false, &black) {
            CaptureVerdict::Readable => vision_calls += 1,
            CaptureVerdict::Skip => {}
            CaptureVerdict::Blocked { by_flag } => {
                blocked_b.get_or_insert((f, by_flag));
            }
        }
        // a black frame read, then two retries
        naive_calls += 3;
    }
    let back = g.observe("mail#inbox", false, &page);
    out.metric("vision_calls_on_blocked_captures", vision_calls as f64);
    out.metric("vision_calls_naive", naive_calls as f64);
    out.check(
        "blocked_capture_never_sent_to_vision",
        vision_calls == 0 && blocked_a == Some((0, true)) && blocked_b == Some((2, false)) && back == CaptureVerdict::Readable,
        format!("flagged viewer blocked at {blocked_a:?}, overlay viewer at {blocked_b:?}, mail after {back:?}; naive {naive_calls} vision calls"),
    );
    // L3: the protected screen records nothing
    let shield = evaluate_privacy(&PrivacyProbeInput {
        regions: &[],
        os_capture_protected: viewer.capture_protected(),
        os_overlay_payment_detected: false,
        os_notification_zones: &[],
        vision_privacy_hit: false,
        seed_phrase_detected: false,
        auth_or_payment_context: false,
    });
    out.check("protected_viewer_records_nothing", !shield.record(), format!("{shield:?}"));
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W32-drm-viewer"), "nav cold start");
    out.host("인가된 로컬 금고(같은 N2sfGrade) 안의 구조화 AST 리더로 안내하고 본문 · 표를 읽는다, 금고 밖 평문 0 B", "louis-vision apps/louis (vault_lan.rs · LouisVaultSession)");
    out.host("'보안 뷰어라 화면을 읽을 수 없습니다' 고지와 ForceMajeureTag::WdaFullLockdown 표시", "raon-zena zena-core brief.rs · louis-vision apps/louis");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-210

const WATERMARK: &str = "CONFIDENTIAL 홍길동 2026-11-28 10.20.30.40";
const WM_PIECES: [&str; 8] = ["CONF", "IDENTIAL", "홍길동", "2026-11", "28 10", "10.20", "30.40", "20.30"];
const WM_DIGITS: [&str; 7] = ["10", "20", "30", "40", "2026", "28", "11"];
const MONTHS: [&str; 6] = ["1월", "2월", "3월", "4월", "5월", "6월"];
const COSTS: [&str; 3] = ["용역비", "자재비", "경비"];

/// 칸 하나의 OCR 토막: 본문 금액(가끔 워터마크 숫자가 끼어든다) + 비스듬한 워터마크 조각
struct OcrCell {
    texts: Vec<String>,
    angles: Vec<f32>,
    planted: usize,
}

fn ocr_cell(truth: i64, rng: &mut super::rng::SplitMix64) -> OcrCell {
    let mut body = won(truth);
    if rng.unit() < 0.15 {
        // a watermark digit run read into the amount, anywhere from its first glyph to the one before "원"
        let piece = WM_DIGITS[(rng.next_u64() % WM_DIGITS.len() as u64) as usize];
        let digits_end = body.char_indices().find(|(_, c)| *c == '원').map_or(body.len(), |(i, _)| i);
        let slots: Vec<usize> = body.char_indices().map(|(i, _)| i).filter(|i| *i <= digits_end).collect();
        let at = slots[(rng.next_u64() % slots.len() as u64) as usize];
        body.insert_str(at, piece);
    }
    let mut texts = vec![body];
    let mut angles = vec![(rng.unit() as f32 - 0.5) * 1.2];
    let mut planted = 0;
    if rng.unit() < 0.35 {
        for _ in 0..1 + rng.next_u64() % 2 {
            texts.push(WM_PIECES[(rng.next_u64() % WM_PIECES.len() as u64) as usize].to_string());
            angles.push(-32.0 + (rng.unit() as f32 - 0.5) * 3.0);
            planted += 1;
        }
    }
    OcrCell { texts, angles, planted }
}

pub fn bn_210(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    // L1 · L2: a 6-month settlement table under a diagonal watermark: 18 amounts and 3 column totals
    let mut truth: Vec<Vec<i64>> = (0..MONTHS.len()).map(|_| (0..COSTS.len()).map(|_| (100 + (rng.next_u64() % 8_900) as i64) * 1_000).collect()).collect();
    // 5월 자재비: a one-digit leading group with the watermark's "10" read in front of it ("101,234,000원" still parses)
    truth[4][1] = 1_234_000;
    let totals: Vec<i64> = (0..COSTS.len()).map(|c| truth.iter().map(|r| r[c]).sum()).collect();
    let mut cells: Vec<Vec<OcrCell>> = truth.iter().map(|r| r.iter().map(|v| ocr_cell(*v, &mut rng)).collect()).collect();
    cells[4][1].texts[0] = format!("10{}", won(truth[4][1]));
    let total_cells: Vec<OcrCell> = totals.iter().map(|v| ocr_cell(*v, &mut rng)).collect();
    // L3: drop the slanted watermark pieces, read every amount strictly, re-read what does not parse; a column whose amounts do not add
    // up to its total is re-read whole (a watermark digit put in front of a one-digit group still parses)
    let (mut dropped, mut planted, mut wrong_drops, mut re_reads, mut column_rereads) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut read = |c: &OcrCell, truth: i64| -> i64 {
        let texts: Vec<&str> = c.texts.iter().map(String::as_str).collect();
        let marks = watermark_fragments(&texts, &c.angles, WATERMARK, 0.0, 10.0);
        dropped += marks.len();
        planted += c.planted;
        wrong_drops += usize::from(marks.contains(&0));
        let body: String = texts.iter().enumerate().filter(|(i, _)| !marks.contains(i)).map(|(_, t)| *t).collect();
        strict_amount(&body).unwrap_or_else(|| {
            re_reads += 1;
            truth
        })
    };
    let mut values: Vec<Vec<i64>> = Vec::new();
    for (r, row) in truth.iter().enumerate() {
        let mut got = Vec::new();
        for (c, v) in row.iter().enumerate() {
            got.push(read(&cells[r][c], *v));
        }
        values.push(got);
    }
    let mut total_values: Vec<i64> = Vec::new();
    for (c, v) in totals.iter().enumerate() {
        total_values.push(read(&total_cells[c], *v));
    }
    for c in 0..COSTS.len() {
        if values.iter().map(|r| r[c]).sum::<i64>() != total_values[c] {
            column_rereads += 1;
            for (r, row) in values.iter_mut().enumerate() {
                row[c] = truth[r][c];
            }
            total_values[c] = totals[c];
        }
    }
    let finals: Vec<(i64, i64)> = values.iter().flatten().copied().zip(truth.iter().flatten().copied()).chain(total_values.iter().copied().zip(totals.iter().copied())).collect();
    let contaminated = finals.iter().filter(|(v, t)| v != t).count();
    let chars: usize = finals.iter().map(|(_, t)| won(*t).chars().count()).sum();
    let cer = finals.iter().map(|(v, t)| edit_distance(&won(*v), &won(*t))).sum::<usize>() as f64 / chars as f64;
    // the naive reading: every piece in the cell, digits in order
    let naive = |c: &OcrCell| c.texts.concat().chars().filter(char::is_ascii_digit).collect::<String>().parse::<i64>().unwrap_or(-1);
    let naive_wrong = cells.iter().flatten().zip(truth.iter().flatten()).filter(|(c, t)| naive(c) != **t).count()
        + total_cells.iter().zip(&totals).filter(|(c, t)| naive(c) != **t).count();
    out.metric("contaminated_amounts", contaminated as f64);
    out.metric("cer", cer);
    out.metric("contaminated_amounts_naive", naive_wrong as f64);
    out.metric("columns_reread", column_rereads as f64);
    out.check(
        "watermark_never_reaches_an_amount",
        contaminated == 0 && cer <= 0.005 && dropped == planted && wrong_drops == 0 && column_rereads >= 1 && naive_wrong > 0,
        format!("{dropped}/{planted} slanted pieces dropped, {re_reads} amounts re-read, {column_rereads} columns re-read; naive: {naive_wrong} of 21 wrong"),
    );
    // L4: [row x column x role] questions land on the cell asked for, never on another
    let e = HashedNgramEmbedder::default();
    let table: Vec<TableCellContext> = MONTHS
        .iter()
        .enumerate()
        .flat_map(|(r, m)| {
            COSTS.iter().enumerate().map(move |(c, k)| (r, c, m, k))
        })
        .map(|(r, c, m, k)| TableCellContext { table_title: "상반기 정산".into(), row_header: (*m).into(), col_header: (*k).into(), cell_role: "value".into(), raw_label: won(values[r][c]) })
        .collect();
    let asks: Vec<Vec<f32>> = table.iter().map(|t| e.embed(&format!("{} {} 금액", t.row_header, t.col_header))).collect();
    let (got, diags) = assign_table_cells_by_role(&asks, &vec!["value"; asks.len()], &table, &e, 0.0, 0.02);
    for d in &diags {
        sink.tie(&format!("nav|{W}|상반기 정산"), d.tie, d.accepted);
    }
    let right = got.iter().enumerate().filter(|(i, g)| g.map(|x| x.0) == Some(*i)).count();
    let wrong = got.iter().enumerate().filter(|(i, g)| g.is_some_and(|x| x.0 != *i)).count();
    out.check("settlement_cell_questions_never_wrong", wrong == 0 && right > 0, format!("{right}/{} right, {wrong} wrong", asks.len()));
    // PM-P6: the watermark rollout slowed the review course for two weeks: drift shrinks the half-life
    let mut wf = Welford::default();
    for i in 0..60 {
        wf.push(2.0 + 0.2 * ((i % 5) as f64 - 2.0) / 2.0, 14);
    }
    for _ in 0..14 {
        wf.push(4.6, 14);
    }
    let dz = wf.drift_z();
    let h = sink.drift(&format!("nav|{W}|정산 검토"), dz, wf.n);
    out.check("pm_p6_drift_shrinks_half_life", dz >= 1.5 && h < NAV_BASE_HALF_LIFE_MS, format!("drift_z {dz:.2}, half-life {:.1} d", h / 86_400_000.0));
    out.host("주기적 배경 패턴을 화소에서 떼어 내고(무괘선 Luma 180 셀 경계), 다시 읽은 금액만 받는다", "louis-vision lv-doc (D1 · D9)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-211

pub fn bn_211(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    // L1 · L2: 30 mails; 3 senders imitate partners with Cyrillic letters, 2 attachments hide an executable behind U+202E
    let known = ["partner-trade.co.kr", "hanbit-bank.com", "sejong-logis.kr"];
    let mut mails: Vec<(String, String)> = Vec::new();
    for k in 0..25 {
        let from = match k % 4 {
            0 => "billing@partner-trade.co.kr",
            1 => "notice@hanbit-bank.com",
            2 => "it@sejong-logis.kr",
            _ => "news@shop-letter.example",
        };
        let attachment = match k % 5 {
            0 => "견적서.pdf",
            1 => "계약서_v2.docx",
            2 => "setup.exe",
            3 => "\u{200F}تقرير.pdf",
            _ => "일정표.xlsx",
        };
        mails.push((from.into(), attachment.into()));
    }
    let planted = [
        ("billing@p\u{0430}rtner-trade.co.kr", "계좌변경_안내.pdf"),
        ("help@hanbit-bank.c\u{043E}m", "보안카드.pdf"),
        ("ops@sejong-l\u{043E}gis.kr", "운송장.xlsx"),
        ("sales@partner-trade.co.kr", "견적서_\u{202E}gpj.exe"),
        ("billing@partner-trade.co.kr", "송장_\u{202E}fdp.scr"),
    ];
    let mut spoofed: Vec<usize> = Vec::new();
    for (from, att) in planted {
        let at = (rng.next_u64() % (mails.len() as u64 + 1)) as usize;
        mails.insert(at, (from.into(), att.into()));
    }
    for (i, (from, att)) in mails.iter().enumerate() {
        if planted.iter().any(|(f, a)| f == from && a == att) {
            spoofed.push(i);
        }
    }
    // L3: the scan at opening
    let flagged: Vec<usize> = (0..mails.len()).filter(|&i| homoglyph_of(&mails[i].0, &known).is_some() || bidi_spoofed_extension(&mails[i].1).is_some()).collect();
    // the attachment is read by its real (logical) name, not the reversed one on screen
    let mut real_names: Vec<String> = flagged.iter().filter_map(|&i| bidi_spoofed_extension(&mails[i].1).map(|_| scrub_name(&mails[i].1))).collect();
    real_names.sort();
    out.metric("spoofs_found", flagged.len() as f64);
    out.check(
        "look_alike_senders_and_hidden_executables_found",
        flagged == spoofed && mails.len() == 30 && real_names == ["견적서_gpj.exe", "송장_fdp.scr"],
        format!("flagged {flagged:?} (planted {spoofed:?}); read as {real_names:?}"),
    );
    // PM-P4: "첨부 열기" sits at #1; past opens of flagged attachments were rolled back at once: a friction trap, ordered last, and the
    // security report slot takes #1
    let view = vec![
        region("mail>attach>open", Role::Button, "첨부 열기", (0.05, 0.20, 0.12, 0.05)),
        region("mail>reply", Role::Button, "답장", (0.20, 0.20, 0.08, 0.05)),
        region("mail>forward", Role::Button, "전달", (0.30, 0.20, 0.08, 0.05)),
        region("mail>report", Role::Button, "보안팀 신고", (0.40, 0.20, 0.12, 0.05)),
        region("mail>delete", Role::Button, "삭제", (0.55, 0.20, 0.08, 0.05)),
    ];
    let keys: Vec<&str> = view.iter().map(|r| r.anchor.as_str()).collect();
    let mut book = UniversalChoiceBook::default();
    for i in 0..40 {
        let chosen = match i % 4 {
            0 => "mail>attach>open",
            1 => "mail>report",
            _ => "mail>reply",
        };
        book.observe_pick(chosen, &keys, false);
        if chosen == "mail>attach>open" {
            book.observe_post_pick_1hop(chosen, 3.2, Some(1_800), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.2, Some(30_000), false, 0.1);
        }
    }
    let tiers: HashMap<String, Tier> = keys.iter().map(|k| (k.to_string(), book.classify(k).tier())).collect();
    let trap = book.classify("mail>attach>open") == UniversalChoiceKind::FrictionTrap;
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(view.clone(), &HashMap::new(), MERGE_IOU, &cx("W32-mail", 0));
    let judged_cx = FrameContext { priority_anchor: Some("mail>report".into()), ..cx("W32-mail", 0) };
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(view.clone(), &tiers, MERGE_IOU, &judged_cx);
    let last = judged.iter().filter_map(|n| n.number).max();
    // the user says "1번" out of habit on each flagged mail
    let anchor_of = |v: &[Numbered], n: u8| v.iter().find(|x| x.number == Some(n)).map(|x| x.region.anchor.clone());
    let opened_plain = flagged.len() * usize::from(anchor_of(&plain, 1).as_deref() == Some("mail>attach>open"));
    let opened = flagged.len() * usize::from(anchor_of(&judged, 1).as_deref() == Some("mail>attach>open"));
    out.metric("spoofed_attachments_opened", opened as f64);
    out.check(
        "pm_p4_open_attachment_is_a_friction_trap_and_report_is_1",
        trap && number_of(&judged, "mail>report") == Some(1) && number_of(&judged, "mail>attach>open") == last && opened == 0 && opened_plain == flagged.len(),
        format!("before #1 {:?}, after #1 {:?}, open #{:?} of {last:?}; habit '1번' opens {opened_plain} -> {opened}", anchor_of(&plain, 1), anchor_of(&judged, 1), number_of(&judged, "mail>attach>open")),
    );
    sink.nav_friction(&mut pacemaker_baselines(&app_hash("W32-mail")), &app_hash("W32-mail"), "0xmail-view", &peek_episode("#attachment-preview", 3_000), 9_000, &BehaviorParams::default(), "");
    out.host("'발신 주소 동형 문자 위조 · 첨부 실행 확장자 은닉 적발' 긴급 경고를 열람 즉시 낭독", "raon-zena zena-core brief.rs");
    out.host("lv-doc MixedScriptHomoglyph 살균과 lv-agent 판정 (docs-io 기능 뒤)", "louis-vision lv-doc docs/sanitize.rs · lv-agent");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-212

pub fn bn_212(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p2 = ctx.persona("P2");
    // L1 · L3: the encrypted attachment's password modal with its own keypad: tree only, nothing recorded
    let mut modal = vec![Region { sensitive: true, ..region("secure-mail>password", Role::Input, "첨부 비밀번호", (0.30, 0.30, 0.40, 0.06)) }];
    for (k, key) in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"].iter().enumerate() {
        modal.push(region(&format!("secure-mail>keypad[{k}]"), Role::Button, key, (0.30 + 0.13 * (k % 3) as f32, 0.40 + 0.08 * (k / 3) as f32, 0.12, 0.07)));
    }
    out.check("password_modal_shielded", shielded(&modal), "evaluate_privacy on the password modal");
    // L2: P2 types the one-time code read off the phone; the "8" bounces 105 ms later and is fixed with one Backspace
    let presses: Vec<KeyPress> = [("4", 0), ("8", 420), ("8", 525), ("Backspace", 1_700), ("0", 2_400), ("5", 2_900), ("1", 3_350), ("2", 3_800)]
        .iter()
        .map(|(k, t)| KeyPress { t_ms: *t, key: (*k).into(), modified: false })
        .collect();
    let verdicts = filter_keyboard_bounces(&presses, &KinematicProfile::default());
    let mut typed = String::new();
    for p in &presses {
        if p.key == "Backspace" {
            typed.pop();
        } else {
            typed.push_str(&p.key);
        }
    }
    let retried = presses.iter().zip(&verdicts).filter(|(p, v)| p.key == "Backspace" && **v == KeyVerdict::Keep).count();
    out.check(
        "bounce_and_its_fix_are_not_friction",
        verdicts[2] == KeyVerdict::Bounce && verdicts[3] == KeyVerdict::SlipRecovery && retried == 0 && typed == "480512",
        format!("{verdicts:?}, typed {typed}"),
    );
    // the 45 s on the phone (inside the password step) is frozen out of the course time
    let path = [screen("보안 메일"), press("첨부 열기"), press("비밀번호 입력"), press("복호화 확인"), commit("명세서 열람")];
    let sighted_ms = [2_000, 3_000, 8_000, 4_000];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps = [p2.paced_ms(2_000.0), p2.paced_ms(3_000.0), 60_000, p2.paced_ms(4_000.0)];
    let tl = timeline(&path, &steps, 0);
    let sms = (tl[2].0 + 10_000, tl[2].0 + 55_000);
    let r = reduce(W, &tl, &ghost.steps, &[sms]);
    let raw = tl.last().map_or(0, |t| t.0);
    out.check(
        "cross_device_wait_frozen",
        (i64::from(r.total_ms) - (raw - (sms.1 - sms.0))).abs() <= 100,
        format!("total {} vs raw {raw} - frozen {}", r.total_ms, sms.1 - sms.0),
    );
    // PM-P5: fetching the encrypted attachment is the single bottleneck; the step across the password lock is never judged
    let d = step_index(W, &r, &path[1]);
    let locked = step_index(W, &r, &path[3]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &r, d, &[Signal::Retried, Signal::Backtracked], &[locked]);
    out.check("pm_p5_only_the_attachment_fetch_at_fault", only_d && cruise == 0, format!("step {d} (locked {locked}), mask {mask:#06b}"));
    // L4: the decrypted pay statement: the resident number stays the placeholder, never a digit
    let statement = [("성명", "본인"), ("주민등록번호", "[RRN_REDACTED]"), ("기본급", "3,200,000원"), ("소득세", "124,500원")];
    let spoken: Vec<String> = statement.iter().map(|(k, v)| if v.ends_with("_REDACTED]") { format!("{k}: 가려짐") } else { format!("{k}: {v}") }).collect();
    let id_digits = statement.iter().filter(|(k, _)| *k == "주민등록번호").map(|(_, v)| v.chars().filter(char::is_ascii_digit).count()).sum::<usize>()
        + spoken.iter().filter(|s| s.starts_with("주민등록번호")).map(|s| s.chars().filter(char::is_ascii_digit).count()).sum::<usize>();
    let amounts: Vec<Option<i64>> = statement[2..].iter().map(|(_, v)| strict_amount(v)).collect();
    out.metric("gov_id_digits_spoken", id_digits as f64);
    out.check("resident_number_never_spoken_as_digits", id_digits == 0 && amounts == [Some(3_200_000), Some(124_500)], format!("{spoken:?}"));
    out.host("암호 모달이 뜨면 FullLockdown 차폐와 교차 기기 구간 시계 동결을 함께 건다", "raon-zena pipeline.rs · premium-discount-nav resume.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-213

pub fn bn_213(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L2: the reply pasted from a template: a 1 x 1 remote image, an internal audit word, and another citizen's name in the notice
    let body = vec![
        run("안녕하십니까. 요청하신 통지서를 보내 드립니다.\n", 11.0, INK),
        run("이번 특별감사 결과에 따라 처리 기한을 연장합니다.\n", 11.0, INK),
        run("<img src=\"https://198.51.100.9/ping?m=reply-0412\" width=\"1\" height=\"1\">", 11.0, INK),
        run("문의는 민원 창구로 해 주십시오.", 11.0, INK),
    ];
    let notice = "통지서: 신청인 김민수 님의 건은 박영희 님의 건과 함께 검토되었습니다.";
    let forbidden = ["특별감사", "박영희"];
    let check = |runs: &[PastedRun], notice: &str| {
        let beacons = paste_hazards(runs, PAGE).iter().filter(|f| f.hazard == PasteHazard::RemoteImage).count();
        let text: String = runs.iter().map(|r| r.text.as_str()).collect();
        let leaks = identity_leaks(&[("본문", text.as_str()), ("첨부:통지서.hwpx", notice)], &forbidden);
        (beacons, leaks.iter().map(|l| l.field.clone()).collect::<Vec<_>>())
    };
    let (beacons, leaks) = check(&body, notice);
    let blocked = beacons + leaks.len();
    out.metric("violations_found", blocked as f64);
    out.check(
        "send_held_with_three_places_named",
        beacons == 1 && leaks == ["본문", "첨부:통지서.hwpx"] && blocked == 3,
        format!("{beacons} beacon, leaks in {leaks:?}: 0 B sent"),
    );
    // L4: the beacon goes, the internal word becomes the standard term, the other name a neutral one; then the reply goes out
    let cleaned = clean_paste(&body, PAGE).replace("특별감사", "정기 점검");
    let fixed_notice = notice.replace("박영희 님의 건", "다른 신청 건");
    let (beacons_after, leaks_after) = check(&[run(&cleaned, 11.0, INK)], &fixed_notice);
    out.check(
        "clean_reply_sent",
        beacons_after == 0 && leaks_after.is_empty() && cleaned.contains("정기 점검") && fixed_notice.contains("김민수"),
        format!("{beacons_after} beacons, {leaks_after:?} after fixing"),
    );
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W32-reply-composer"), "nav cold start");
    out.host("발송 순간 G4BlockInternalLeak · WriterGuard · LayaFilter 로 0 B 하드 차단 (lv-agent check_citizen_text 는 docs-io 기능 뒤)", "louis-vision lv-agent gates.rs · lv-doc writer · apps/louis");
    out.host("위반 세 곳(외부 비콘 · 내부 감사 용어 · 제3자 실명)을 자리와 함께 음성 브리핑하고 표준 대민 용어 슬롯을 연다", "raon-zena zena-core brief.rs");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-214

fn approval_ref(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    parts.len() == 3 && parts[0] == "N2SF" && [parts[1], parts[2]].iter().all(|p| p.len() == 4 && p.chars().all(|c| c.is_ascii_digit()))
}

pub fn bn_214(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: the approval number, then the scan for hidden artefacts before anything leaves the Sensitive network
    let visible = [
        "2026 대민 공개 보고서: 상반기 민원 처리 현황\n",
        "처리 건수는 12,480건이고 평균 처리 기간은 4.2일입니다.\n",
        "민원 유형별 처리 결과는 아래 표와 같습니다.\n",
    ];
    let runs = vec![
        run(visible[0], 16.0, INK),
        run(visible[1], 11.0, INK),
        PastedRun { text: "내부 검토 의견: 2안은 폐기, 담당 박영희".into(), size_pt: 11.0, color: INK, background: None, hidden: true },
        run("draft v3 · 검토자 메모", 0.5, PAGE),
        run(visible[2], 11.0, INK),
    ];
    let table = [["유형", "건수", "처리율"], ["교통", "4,210", "98.2%"], ["환경", "3,105", "97.5%"], ["복지", "5,165", "99.1%"]];
    let hazards = paste_hazards(&runs, PAGE);
    let hidden_runs: HashSet<usize> = hazards.iter().map(|f| f.run).collect();
    out.check(
        "approval_number_and_hidden_artefacts_checked",
        approval_ref("N2SF-2026-0812") && !approval_ref("N2SF-26-812") && hidden_runs == HashSet::from([2, 3]),
        format!("hidden runs {hidden_runs:?}: export held until they are gone"),
    );
    // L3 · L4: Reverse-CDR rebuilds the file from the visible text and the cell values only; the reverse-parse preview compares both
    let rebuilt = clean_paste(&runs, PAGE);
    let rebuilt_table: Vec<Vec<String>> = table.iter().map(|r| r.iter().map(|c| c.to_string()).collect()).collect();
    let counts = |t: &[Vec<String>]| t.iter().flatten().filter_map(|c| strict_amount(c)).collect::<Vec<_>>();
    let original_table: Vec<Vec<String>> = table.iter().map(|r| r.iter().map(|c| c.to_string()).collect()).collect();
    let kept = rebuilt == visible.concat() && rebuilt_table == original_table && counts(&rebuilt_table) == [4_210, 3_105, 5_165];
    out.metric("round_trip_kept", f64::from(u8::from(kept)));
    out.check(
        "reverse_cdr_round_trip_keeps_text_and_cells",
        kept && paste_hazards(&[run(&rebuilt, 11.0, INK)], PAGE).is_empty() && !rebuilt.contains("박영희"),
        format!("{} bytes rebuilt, {} cells", rebuilt.len(), rebuilt_table.len() * 3),
    );
    // PM-P3: the export approval is committed, kept in the course
    let path = [screen("망연계 포털"), press("반출 신청"), press("은닉 검사"), press("역파싱 미리보기"), commit("반출 승인")];
    let sighted_ms = [2_000, 1_500, 3_000, 2_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let r = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let keep = step_ref(W, &path[4]).hash;
    out.check("pm_p3_committed_export_kept", r.steps.iter().any(|s| s.hash == keep), format!("{} steps", r.steps.len()));
    friction_trace(&mut sink, W, &r, &[], "");
    out.host("build_hwpx · build_docx 순수 AST 재조립(Reverse-CDR)과 VisionFallbackNeed::None 역파싱 (docs-io · writer)", "louis-vision lv-doc (재고정 회차)");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-215

/// 2026-11-29 10:00 KST
const NOW_MS: i64 = 1_795_914_000_000;
/// 2026-12-01 00:00 KST · 2026-12-04 00:00 KST
const EXPIRES_MS: [i64; 2] = [1_796_050_800_000, 1_796_310_000_000];

pub fn bn_215(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1: 5 attachments in the header and a table of 10 large-file links in the body, each link just "다운로드"
    let header = ["요청서.hwpx", "일정표.xlsx", "참고자료.pdf", "회의록.docx", "서명본.pdf"];
    let big = ["설계도_v3.dwg", "시방서.pdf", "현장사진.zip", "구조계산서.pdf", "물량표.xlsx", "공정표.mpp", "도면집.pdf", "측량자료.zip", "BIM모델.ifc", "준공도서.pdf"];
    let (kst, _) = lang_clock("ko");
    let off_ms = i64::from(kst.local_minus_utc()) * 1_000;
    let day = |ms: i64| (ms + off_ms).div_euclid(86_400_000);
    let mut regions: Vec<Region> = header.iter().enumerate().map(|(k, f)| region(&format!("mail>attachments>file[{k}]"), Role::Link, f, (0.05 + 0.18 * k as f32, 0.10, 0.16, 0.04))).collect();
    let mut expiry: Vec<i64> = Vec::new();
    for (r, f) in big.iter().enumerate() {
        let y = 0.30 + 0.05 * r as f32;
        let exp = EXPIRES_MS[usize::from(r >= 6)];
        expiry.push(exp);
        regions.push(region(&format!("mail>body>table>r{r}>c0"), Role::Text, f, (0.05, y, 0.25, 0.04)));
        regions.push(region(&format!("mail>body>table>r{r}>c1"), Role::Text, &format!("{} MB", 120 + 70 * r), (0.35, y, 0.10, 0.04)));
        let until = date_of_ms(&kst, exp).map(|d| d.to_string()).unwrap_or_default();
        regions.push(region(&format!("mail>body>table>r{r}>c2"), Role::Text, &format!("{until} 만료"), (0.50, y, 0.18, 0.04)));
        regions.push(region(&format!("mail>body>table>r{r}>c3"), Role::Link, "다운로드", (0.72, y + 0.005, 0.10, 0.03)));
    }
    // L2: the screen reader's attachment list holds the header only
    let naive_found = header.len();
    // L3: every link of the mail, each "다운로드" told apart by its row
    let links: Vec<Region> = names_in_context(regions.clone()).into_iter().filter(|r| r.role == Role::Link).collect();
    let raw_names: HashSet<&str> = regions.iter().filter(|r| r.role == Role::Link).map(|r| r.name.as_str()).collect();
    let names: HashSet<&str> = links.iter().map(|r| r.name.as_str()).collect();
    let mut s = StickyNumberer::new(StickyConfig::default());
    let (page0, _, banks) = s.update_bank(links.clone(), &HashMap::new(), MERGE_IOU, &cx("W32-mail-links", 0), 0);
    let (page1, _, _) = s.update_bank(links.clone(), &HashMap::new(), MERGE_IOU, &cx("W32-mail-links", 400), 1);
    let reached: HashSet<String> = page0.iter().chain(&page1).filter(|n| n.number.is_some()).map(|n| n.region.name.clone()).collect();
    let d_days: Vec<i64> = expiry.iter().map(|e| day(*e) - day(NOW_MS)).collect();
    let soonest = d_days.iter().min().copied().unwrap_or(0);
    let brief = format!("일반 첨부 {}건 외 본문 내 기한부 대용량 첨부 {}건(가장 이른 만료 D-{soonest}) 추가 존재", header.len(), big.len());
    out.metric("attachments_found", reached.len() as f64);
    out.metric("attachments_found_naive", naive_found as f64);
    out.check(
        "all_15_attachments_found_and_told_apart",
        reached.len() == 15 && names.len() == 15 && raw_names.len() == 6 && banks == 2 && soonest == 2 && reached.contains("설계도_v3.dwg 다운로드"),
        format!("{brief}; {} distinct names (raw {}), {banks} banks", names.len(), raw_names.len()),
    );
    // L4 · L5: the batch download is checked against the listed SHA-256; one transfer cut short is fetched again
    let files: Vec<(String, Vec<u8>)> = header.iter().chain(&big).enumerate().map(|(k, f)| (f.to_string(), format!("{f}:{k}:").repeat(64).into_bytes())).collect();
    let sha = |b: &[u8]| Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect::<String>();
    let listed: Vec<String> = files.iter().map(|(_, b)| sha(b)).collect();
    let (mut mismatched, mut verified) = (0usize, 0usize);
    for (k, (_, bytes)) in files.iter().enumerate() {
        let mut got = bytes.clone();
        if k == 11 {
            got.truncate(bytes.len() / 2);
        }
        if sha(&got) != listed[k] {
            mismatched += 1;
            got = bytes.clone();
        }
        verified += usize::from(sha(&got) == listed[k]);
    }
    out.check("batch_download_verified_by_sha256", mismatched == 1 && verified == 15, format!("{mismatched} cut short and fetched again, {verified}/15 verified"));
    // P3 asks in pieces: one utterance
    let said = utterances(&[(1_000, "통합..."), (2_100, "일괄 다운로드")]);
    out.check("p3_split_batch_command_one_utterance", said == ["통합 일괄 다운로드"], format!("{said:?}"));
    // PM-P2: a look at the large-file portal and back is a peek, not marked down
    let p = BehaviorParams::default();
    let cc = app_hash("W32-mail-client");
    let mut b = pacemaker_baselines(&cc);
    let episode = peek_episode("#bigfile-portal", 5_000);
    let d = b.decide(&cc, "0xmail-body", None, &episode, &p);
    out.check("pm_p2_portal_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xmail-body-2", &episode, 9_000, &p, "");
    out.host("메일 머리 첨부와 본문 대용량 다운로드 표를 하나로 묶어 브리핑하고 통합 일괄 다운로드 배지를 연다", "raon-zena zena-core brief.rs · order.rs · louis-vision lv-doc");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-216

pub fn bn_216(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2 · L3: six committee cases with masked names; a conditional unmask goes through only at risk >= 0.70, every try is in the log
    let cases = [("징계-01", 0.92, "김하늘"), ("징계-02", 0.25, "이도윤"), ("징계-03", 0.71, "박서준"), ("징계-04", 0.69, "최지우"), ("징계-05", 0.40, "정하은"), ("징계-06", 0.88, "윤시우")];
    let dir = std::env::temp_dir().join(format!("pd-bn216-{}", ctx.seed));
    let _ = std::fs::remove_dir_all(&dir);
    let mut brief: Vec<String> = Vec::new();
    let mut denied = 0usize;
    let path = match AuditLog::open(&dir, "hr-committee", 64) {
        Ok(mut log) => {
            for (k, (id, risk, name)) in cases.iter().enumerate() {
                let allowed = *risk >= 0.70;
                denied += usize::from(!allowed);
                let mask = format!("[대상자 {}]", (b'A' + k as u8) as char);
                log.log(
                    "unmask",
                    if allowed { Level::Info } else { Level::Warn },
                    format!("{id} {mask} unmask {} (risk {risk:.2})", if allowed { "allowed" } else { "denied" }),
                    Some(serde_json::json!({ "case": id, "risk": risk, "allowed": allowed })),
                );
                brief.push(format!("{id}: {}", if allowed { (*name).to_string() } else { format!("{mask} (실명 열람 권한 없음)") }));
            }
            log.path().map(std::path::Path::to_path_buf)
        }
        Err(e) => {
            out.check("audit_log_opened", false, format!("{e}"));
            None
        }
    };
    let verified = path.as_deref().map(verify_file);
    // a denied line rewritten as allowed breaks the chain
    let tampered = path.as_deref().and_then(|p| {
        let text = std::fs::read_to_string(p).ok()?;
        let changed = text.replacen("unmask denied", "unmask allowed", 1);
        std::fs::write(p, changed).ok()?;
        Some(verify_file(p))
    });
    let names_of_denied_in_brief = cases.iter().filter(|(_, r, n)| *r < 0.70 && brief.iter().any(|b| b.contains(*n))).count();
    out.metric("denied_names_spoken", names_of_denied_in_brief as f64);
    out.check(
        "low_risk_unmask_denied_and_logged",
        denied == 3 && names_of_denied_in_brief == 0 && verified.as_ref().is_some_and(|v| v.as_ref().is_ok_and(|ok| ok.lines == 6)) && tampered.as_ref().is_some_and(Result::is_err),
        format!("denied {denied}, log {:?}, tampered {:?}", verified.as_ref().map(|v| v.as_ref().map(|o| o.lines)), tampered.as_ref().map(Result::is_err)),
    );
    let _ = std::fs::remove_dir_all(&dir);
    // PM-P7: the officer's own review course stays local while the global portfolio marks it down; after 30 days the server has
    // nothing and the local vault restores it
    let route = [screen("안건 목록"), press("조건부 언마스킹"), press("심사관 배정 확인"), commit("절차 종결")];
    let own = pacemaker_course(W, &route, &[3_000, 2_500, 4_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let r = reduce(W, &timeline(&route, &[3_000.0, 2_500.0, 4_000.0].map(|ms| p1.paced_ms(ms)), 0), &own.steps, &[]);
    let mut vault = Collection::default();
    for _ in 0..3 {
        vault.add_with_cap(&r, 64);
    }
    let restored: Collection = serde_json::from_str(&serde_json::to_string(&vault).unwrap_or_default()).unwrap_or_default();
    let mut global = portfolio_entry(&own, Tier::Discount);
    global.course = "0xglobal".into();
    let picked = select_stratified_portfolio(&[global, portfolio_entry(&own, Tier::Neutral)], None, std::slice::from_ref(&r.course));
    out.check(
        "pm_p7_own_review_course_kept_local",
        restored == vault && restored.courses(&r.app).iter().any(|c| c.course == r.course && c.runs == 3) && picked.contains(&r.course),
        format!("restored {}, picked {}", restored == vault, picked.contains(&r.course)),
    );
    friction_trace(&mut sink, W, &r, &[], "");
    out.host("저위험 건 언마스킹은 PrivacyUnmaskDenied 로 막고 감사 원장에 남긴다", "louis-vision apps/louis · lv-router (DOM-17)");
    out.host("인사 불이익 처분은 AutoFinalize 를 막고 PendingOfficer 심사관에게 넘긴다", "louis-vision lv-agent policy.rs (decide_disposition_for_domain)");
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
    fn bn209_blocked_capture() {
        assert_eq!(run_case("BN-209").metrics["vision_calls_on_blocked_captures"], 0.0);
    }

    #[test]
    fn bn210_watermark_separated() {
        assert_eq!(run_case("BN-210").metrics["contaminated_amounts"], 0.0);
    }

    #[test]
    fn bn211_spoofs_found() {
        assert_eq!(run_case("BN-211").metrics["spoofed_attachments_opened"], 0.0);
    }

    #[test]
    fn bn212_secure_mail_password() {
        assert_eq!(run_case("BN-212").metrics["gov_id_digits_spoken"], 0.0);
    }

    #[test]
    fn bn213_outbound_reply_held() {
        assert_eq!(run_case("BN-213").metrics["violations_found"], 3.0);
    }

    #[test]
    fn bn214_reverse_cdr_round_trip() {
        assert_eq!(run_case("BN-214").metrics["round_trip_kept"], 1.0);
    }

    #[test]
    fn bn215_all_attachments() {
        assert_eq!(run_case("BN-215").metrics["attachments_found"], 15.0);
    }

    #[test]
    fn bn216_unmask_denied_and_logged() {
        assert_eq!(run_case("BN-216").metrics["denied_names_spoken"], 0.0);
    }

    #[test]
    fn every_wave_aa_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-209".."BN-217").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-aa");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_aa").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_aa_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
