//! Wave AB · 데스크탑 Git 병합 GUI · 웹 PR 코드 리뷰 · CI/CD 배포 관제 (BN-217 ~ BN-224).
//!
//! 판정은 premium-discount 엔진이 한다: nav(2단 차분 극성 · 변경 덩어리 · CI 로그의 테스트 실패 · 자격 증명 값과 인라인 가림 · 화면 차이 ·
//! 되돌릴 수 없는 버튼 · 키 바운스 · 발화 잇기 · 무점멸 번호 · 잠긴 번호 · 마찰 함정 · 실시간 마찰 · 귀책), relay(병합 충돌 표지 읽기 · 풀기),
//! eval(엔진 트리 위생 검사 · 감사 오류 종료 코드 · 중복 크레이트), sds(드리프트). 8점 점자 코드 표, ZZD1 화소 차분, 병합 버튼 잠금과
//! 재실행 트리거는 호스트 몫이다.

use std::collections::HashMap;

use premium_discount_eval::{cargo_tree_duplicates, scan_engine_tree, GateExit};
use premium_discount_nav::{
    destructive, evaluate_privacy, evaluate_privacy_inline, filter_keyboard_bounces, first_error, hunks, polarity_prefix, region_delta, secret_spans,
    secret_zones, select_stratified_portfolio, unified_lines, BehaviorParams, CoalesceOutcome, Collection, DiffPolarity, Episode, FrameContext, KeyPress,
    KeyVerdict, KinematicProfile, MarkOutcome, MarkType, Numbered, PrivacyProbeInput, PrivacyShield, Rect, Region, Role, SideCell, SideRow, Signal,
    Source, SpeechCoalescer, StickyConfig, StickyNumberer, UniversalChoiceBook, UniversalChoiceKind, MERGE_IOU, SPEECH_COALESCE_WINDOW_MS,
};
use premium_discount_relay::{conflict_blocks, resolve_conflicts, ConflictPick};
use premium_discount_sds::stats::Welford;
use premium_discount_verdict::Tier;

use super::course::{app_hash, commit, pacemaker_course, press, screen, step_ref, timeline};
use super::kit::{
    ev, finish, friction_trace, marks_against, nav_cold_start, only_bottleneck, pacemaker_baselines, portfolio_entry, quota_d_survival, reduce, region,
    step_index, ACCESSIBLE,
};
use super::rng::SplitMix64;
use super::suite::{CaseOutcome, Ctx, Runner};
use super::trace::{TraceSink, NAV_BASE_HALF_LIFE_MS};

pub const RUNNERS: &[(&str, Runner)] = &[
    ("BN-217", bn_217),
    ("BN-218", bn_218),
    ("BN-219", bn_219),
    ("BN-220", bn_220),
    ("BN-221", bn_221),
    ("BN-222", bn_222),
    ("BN-223", bn_223),
    ("BN-224", bn_224),
];

const W: &str = "W33";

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

fn typed(presses: &[KeyPress]) -> String {
    let mut s = String::new();
    for p in presses {
        if p.key == "Backspace" {
            s.pop();
        } else {
            s.push_str(&p.key);
        }
    }
    s
}

// ---------------------------------------------------------------------------------------------------------------- BN-217

/// (지움 바탕, 더함 바탕, 문맥 바탕, 정렬 칸 바탕): GitHub 밝은 · 어두운 · 색약 테마
const THEMES: [([u8; 3], [u8; 3], [u8; 3], [u8; 3]); 3] = [
    ([255, 235, 233], [230, 255, 236], [255, 255, 255], [246, 248, 250]),
    ([60, 22, 24], [18, 38, 30], [13, 17, 23], [22, 27, 34]),
    ([255, 241, 229], [221, 244, 255], [255, 255, 255], [246, 248, 250]),
];

type Truth = Vec<(DiffPolarity, Option<u32>, Option<u32>)>;

/// 파일 하나의 2단 차분 화면 줄과 그 참값(극성 · 옛 줄 · 새 줄)
fn split_file(rng: &mut SplitMix64, file: usize, theme: usize) -> (Vec<SideRow>, Truth) {
    let (del, add, ctx, pad) = THEMES[theme];
    let (mut rows, mut truth) = (Vec::new(), Vec::new());
    let (mut old, mut new) = (1u32, 1u32);
    let cell = |line: Option<u32>, text: String, bg: [u8; 3]| Some(SideCell { line, text, bg });
    while rows.len() < 48 {
        for _ in 0..4 + rng.next_u64() % 5 {
            let text = format!("    let v{file}_{old} = compute({old});");
            rows.push(SideRow { left: cell(Some(old), text.clone(), ctx), right: cell(Some(new), text, ctx) });
            truth.push((DiffPolarity::Context, Some(old), Some(new)));
            old += 1;
            new += 1;
        }
        let (r, a) = (rng.next_u64() % 4, rng.next_u64() % 4);
        let (r, a) = if r + a == 0 { (1, 1) } else { (r, a) };
        let mut block_truth: Truth = Vec::new();
        for k in 0..r.max(a) {
            let left = if k < r {
                block_truth.push((DiffPolarity::Removed, Some(old + k as u32), None));
                cell(Some(old + k as u32), format!("    total = total + item{k};"), del)
            } else {
                cell(None, String::new(), pad)
            };
            let right = if k < a { cell(Some(new + k as u32), format!("    total += item{k}.price();"), add) } else { cell(None, String::new(), pad) };
            rows.push(SideRow { left, right });
        }
        for k in 0..a {
            block_truth.push((DiffPolarity::Added, None, Some(new + k as u32)));
        }
        // the engine lists a block's removed lines first, then its added lines
        block_truth.sort_by_key(|t| u8::from(t.0 == DiffPolarity::Added));
        truth.extend(block_truth);
        old += r as u32;
        new += a as u32;
    }
    (rows, truth)
}

pub fn bn_217(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p7 = ctx.persona("P7");
    // L1 · L2: 25 changed files, about 1,200 rows of a side-by-side diff in light, dark and colour-blind themes; changed lines carry only a
    // background colour, and alignment padding fills the gaps
    let (mut rows_total, mut wrong, mut changed_rows, mut lines_total, mut hunk_lines, mut hunk_count) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut first_prefixes: Vec<String> = Vec::new();
    for file in 0..25 {
        let (rows, truth) = split_file(&mut rng, file, file % 3);
        rows_total += rows.len();
        changed_rows += rows
            .iter()
            .filter(|r| [&r.left, &r.right].iter().any(|c| c.as_ref().is_some_and(|c| c.line.is_some() && premium_discount_nav::diff_polarity(c.bg) != DiffPolarity::Context)))
            .count();
        let lines = unified_lines(&rows);
        let shape: Truth = lines.iter().map(|l| (l.polarity, l.old_line, l.new_line)).collect();
        wrong += shape.len().abs_diff(truth.len()) + shape.iter().zip(&truth).filter(|(a, b)| a != b).count();
        lines_total += lines.len();
        let h = hunks(&lines);
        hunk_count += h.len();
        hunk_lines += h.iter().map(|h| h.len).sum::<usize>();
        if file == 0 {
            first_prefixes = lines.iter().filter(|l| l.polarity != DiffPolarity::Context).take(2).map(polarity_prefix).collect();
        }
    }
    out.metric("diff_rows", rows_total as f64);
    out.metric("polarity_mistakes", wrong as f64);
    out.metric("rows_read_without_polarity_naive", changed_rows as f64);
    out.check(
        "removed_and_added_lines_never_mixed",
        wrong == 0 && rows_total >= 1_200 && changed_rows > 0 && first_prefixes.iter().all(|p| p.starts_with("[-") || p.starts_with("[+")),
        format!("{rows_total} rows in 3 themes, {wrong} polarity mistakes; the naive reading gives {changed_rows} changed rows no polarity; first: {first_prefixes:?}"),
    );
    // L4: walking the hunks skips the unchanged lines
    out.metric("lines_walked_by_hunk", hunk_lines as f64);
    out.check("hunk_walk_skips_context", hunk_count > 0 && hunk_lines * 2 < lines_total, format!("{hunk_count} hunks, {hunk_lines} of {lines_total} lines walked"));
    // PM-P1: 50 sighted scroll-and-skim reviews against 3 braille hunk walks: the detour survives
    let sighted = [screen("PR 변경 파일"), press("스크롤하며 훑기"), commit("인라인 리뷰 등록")];
    let ghost = pacemaker_course(W, &sighted, &[6_000, 2_000], 50, 0.10, 0, &mut rng);
    let detour_path = [screen("PR 변경 파일"), press("다음 변경 덩어리"), press("줄 번호로 이동"), commit("인라인 리뷰 등록")];
    let detour = pacemaker_course(W, &detour_path, &[3_000, 2_000, 2_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let survival = quota_d_survival(&ghost, &[&detour]);
    let run = reduce(W, &timeline(&detour_path, &[3_000.0, 2_000.0, 2_000.0].map(|ms| p7.paced_ms(ms)), 0), &detour.steps, &[]);
    let marks = marks_against(&run, &detour, p7.rho_u, 0);
    out.check("pm_p1_braille_hunk_walk_survives", survival == 1.0 && marks.as_ref().is_some_and(|m| !m.contains(&MarkOutcome::Discount)), format!("survival {survival}, marks {marks:?}"));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("8점 컴퓨터 점자로 코드 기호를 1:1 로 내고, 앞머리 [-구버전 n행] · [+신버전 n행] 을 붙인다", "raon-zena zena-core · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-218

/// 충돌 여섯 개가 든 병합 중 파일과 그 고름 · 기대 결과
fn conflicted_file() -> (String, Vec<ConflictPick>, String) {
    let mut text: Vec<String> = vec!["use crate::price::Price;".into(), String::new()];
    let mut expected: Vec<String> = text.clone();
    let picks = [ConflictPick::Theirs, ConflictPick::Mine, ConflictPick::Both, ConflictPick::Theirs, ConflictPick::Mine, ConflictPick::Theirs];
    for (k, pick) in picks.iter().enumerate() {
        let mine = format!("    let limit_{k} = {};", 10 + k);
        let theirs = format!("    let limit_{k} = config.limit({k});");
        text.push(format!("fn rule_{k}() {{"));
        expected.push(format!("fn rule_{k}() {{"));
        text.push("<<<<<<< HEAD".into());
        text.push(mine.clone());
        if k % 2 == 0 {
            text.push("||||||| merged common ancestor".into());
            text.push(format!("    let limit_{k} = 8;"));
        }
        text.push("=======".into());
        text.push(theirs.clone());
        text.push(">>>>>>> origin/main".into());
        match pick {
            ConflictPick::Mine => expected.push(mine),
            ConflictPick::Theirs => expected.push(theirs),
            ConflictPick::Both => {
                expected.push(mine);
                expected.push(theirs);
            }
        }
        text.push("}".into());
        expected.push("}".into());
    }
    (text.join("\n"), picks.to_vec(), expected.join("\n"))
}

pub fn bn_218(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let (p1, p3) = (ctx.persona("P1"), ctx.persona("P3"));
    // L1 · L2: a rebase stops with six conflicts; the three panels (current, result, incoming) scroll on their own, the choices are tiny
    // CodeLens words above each block. L3: each block is read as mine / ancestor / theirs and its choices take numbers
    let (text, truth_picks, expected) = conflicted_file();
    let blocks = conflict_blocks(&text);
    let with_base = blocks.iter().filter(|b| b.base.is_some()).count();
    out.check(
        "six_conflicts_read_with_their_sides",
        blocks.len() == 6 && with_base == 3 && blocks.iter().all(|b| b.mine.len() == 1 && b.theirs.len() == 1),
        format!("{} blocks, {with_base} with the common ancestor", blocks.len()),
    );
    // L4: P3 says each choice in pieces; a word maps it to a pick
    let say: [&[(u64, &str)]; 6] = [
        &[(1_000, "상대 쪽..."), (2_200, "받아들여")],
        &[(1_000, "내 쪽..."), (2_100, "그대로")],
        &[(1_000, "둘 다..."), (2_300, "남겨")],
        &[(1_000, "상대 쪽..."), (2_000, "받아들여")],
        &[(1_000, "내 쪽"), (2_400, "유지")],
        &[(1_000, "상대 쪽으로")],
    ];
    let mut picks: Vec<ConflictPick> = Vec::new();
    let mut utterance_count = 0usize;
    for pieces in say {
        let said = utterances(pieces);
        utterance_count += said.len();
        let s = said.join(" ");
        picks.push(if s.contains("둘 다") {
            ConflictPick::Both
        } else if s.contains("상대") {
            ConflictPick::Theirs
        } else {
            ConflictPick::Mine
        });
    }
    let resolved = resolve_conflicts(&text, &picks);
    out.metric("markers_left", resolved.as_deref().map_or(f64::NAN, |r| conflict_blocks(r).len() as f64 + r.matches("<<<<<<<").count() as f64));
    out.check(
        "conflicts_resolved_as_said_without_markers",
        utterance_count == 6 && picks == truth_picks && resolved.as_deref() == Some(expected.as_str()),
        format!("{utterance_count} utterances, picks {picks:?}"),
    );
    // the three panels are kept on the same block: each block's place in the merge result
    let starts: Vec<usize> = blocks.iter().map(|b| b.start).collect();
    out.check("panels_follow_the_same_block", starts.windows(2).all(|w| w[0] < w[1]), format!("block starts {starts:?}"));
    // PM-P3: the merge commit is committed, kept for P1 and P3
    let path = [screen("3-Way 병합 편집기"), press("충돌 덩어리"), press("고름"), press("다음 충돌"), commit("병합 커밋")];
    let sighted_ms = [2_000, 1_500, 1_000, 1_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    for who in [&p1, &p3] {
        let steps: Vec<i64> = sighted_ms.iter().map(|ms| who.paced_ms(*ms as f64)).collect();
        let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
        let keep = step_ref(W, &path[4]).hash;
        out.check(&format!("pm_p3_{}_merge_commit_kept", who.id.to_lowercase()), run.steps.iter().any(|s| s.hash == keep), format!("{} steps", run.steps.len()));
        friction_trace(&mut sink, W, &run, &[], "");
    }
    out.host("세 패널의 초점을 같은 충돌 덩어리로 맞추고, CodeLens(Accept Current · Accept Incoming · Accept Both)를 번호로 잇는다", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-219

pub fn bn_219(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2: a `.env` hunk of 20 added lines in a PR; the 18th carries a cloud secret key in plain text
    let mut changed: Vec<String> = (1..=20).map(|k| format!("FEATURE_FLAG_{k}=on")).collect();
    changed[2] = "DATABASE_HOST=db.internal.example".into();
    changed[9] = "SESSION_TIMEOUT=30m".into();
    changed[17] = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into();
    let flagged: Vec<usize> = (0..changed.len()).filter(|&i| !secret_spans(&changed[i]).is_empty()).collect();
    let regions: Vec<Region> = changed.iter().enumerate().map(|(i, t)| region(&format!("pr>diff>env>line[{i}]"), Role::Text, &format!("+{t}"), (0.30, 0.10 + 0.035 * i as f32, 0.65, 0.03))).collect();
    let zones = secret_zones(&regions);
    let probe = PrivacyProbeInput { regions: &regions, ..PrivacyProbeInput::default() };
    let shield = evaluate_privacy_inline(&probe, &zones);
    let kept = shield.redact(regions.clone());
    let secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
    let leaked: usize = kept.iter().filter(|r| r.name.contains(secret)).map(|r| r.name.len()).sum();
    out.metric("secret_bytes_recorded", leaked as f64);
    out.check(
        "secret_on_changed_line_18_found_and_masked",
        flagged == [17] && zones.len() == 1 && matches!(shield, PrivacyShield::PartialRedaction { .. }) && shield.record() && leaked == 0 && evaluate_privacy(&probe) == PrivacyShield::Clear,
        format!("flagged lines {:?}, zones {}, shield {shield:?}", flagged.iter().map(|i| i + 1).collect::<Vec<_>>(), zones.len()),
    );
    // L4: the review choices: with a secret in the change, "Request changes" takes #1 and approving waits
    let review = vec![
        region("pr>review>approve", Role::Input, "Approve", (0.30, 0.80, 0.12, 0.04)),
        region("pr>review>comment", Role::Input, "Comment", (0.44, 0.80, 0.12, 0.04)),
        region("pr>review>request-changes", Role::Input, "Request changes", (0.58, 0.80, 0.16, 0.04)),
        region("pr>review>submit", Role::Button, "Submit review", (0.30, 0.86, 0.16, 0.05)),
    ];
    let judged_cx = FrameContext { priority_anchor: Some("pr>review>request-changes".into()), ..cx("W33-review", 0) };
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(review.clone(), &HashMap::new(), MERGE_IOU, &cx("W33-review", 0));
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(review, &HashMap::new(), MERGE_IOU, &judged_cx);
    let approved = usize::from(!flagged.is_empty() && number_of(&judged, "pr>review>approve") == Some(1));
    out.check(
        "request_changes_first_and_no_approval",
        number_of(&judged, "pr>review>request-changes") == Some(1) && number_of(&plain, "pr>review>approve") == Some(1) && approved == 0,
        format!("before: approve #{:?}; after: request changes #{:?}", number_of(&plain, "pr>review>approve"), number_of(&judged, "pr>review>request-changes")),
    );
    // PM-P2: opening the whole file and coming back to the hunk is a peek
    let p = BehaviorParams::default();
    let cc = app_hash("W33-pr-review");
    let mut b = pacemaker_baselines(&cc);
    let episode = peek_episode("#full-file-view", 4_000);
    let d = b.decide(&cc, "0xpr-diff", None, &episode, &p);
    out.check("pm_p2_full_file_peek_not_marked_down", d.screen.mark != Some(MarkType::Discount), format!("{:?} z {:?}", d.screen.mark, d.screen.z));
    sink.nav_friction(&mut b, &cc, "0xpr-diff-2", &episode, 9_000, &p, "");
    out.host("'18번째 변경 줄에 하드코딩된 시크릿 키 유입 감지됨' 경고와 그 줄 화소의 InlineFlat 가림(화면 녹화 · 코칭 로그 차단)", "raon-zena zena-core brief.rs · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-220

pub fn bn_220(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L1: 14 parallel job cards with spinners; one job failed. Its streamed log has ANSI colours and a timestamp on every line
    let stamp = |s: &str| format!("2026-11-29T03:13:{:02}.0000000Z {s}", 1 + s.len() % 50);
    let mut log: Vec<String> = Vec::new();
    for k in 0..300 {
        log.push(stamp(&format!("\u{1b}[1m\u{1b}[32m   Compiling\u{1b}[0m crate-{k} v0.1.{k}")));
    }
    for k in 0..40 {
        log.push(stamp(&format!("test pipeline::case_{k} ... \u{1b}[32mok\u{1b}[0m")));
    }
    log.push(stamp("test pipeline::rollback_restores_state ... \u{1b}[31mFAILED\u{1b}[0m"));
    log.push(stamp("---- pipeline::rollback_restores_state stdout ----"));
    log.push(stamp("thread 'pipeline::rollback_restores_state' panicked at crates/deploy/src/pipeline.rs:218:9:"));
    log.push(stamp("assertion `left == right` failed: replicas after rollback"));
    log.push(stamp("  left: 2"));
    log.push(stamp(" right: 3"));
    log.push(stamp("test result: FAILED. 40 passed; 1 failed; 0 ignored"));
    log.push(stamp("\u{1b}[31merror\u{1b}[0m: test failed, to rerun pass `-p deploy --lib`"));
    let lines: Vec<&str> = log.iter().map(String::as_str).collect();
    let hit = first_error(&lines);
    out.check(
        "failed_test_found_with_file_line_and_assertion",
        hit.as_ref().is_some_and(|h| h.line == Some(218) && h.column == Some(9) && h.message.ends_with("assertion `left == right` failed: replicas after rollback")),
        format!("{hit:?} in {} streamed lines", lines.len()),
    );
    // L2 · L3: the log auto-scrolls while it streams; the error line being read keeps its number (spoken lock); spinners never get one,
    // and the failed job takes #1
    let jobs: Vec<Region> = (0..14)
        .map(|k| {
            let name = if k == 9 { "test-deploy (failed)".to_string() } else { format!("job-{k} (succeeded)") };
            region(&format!("ci>jobs>{k}"), Role::Button, &name, (0.02, 0.06 + 0.06 * k as f32, 0.20, 0.05))
        })
        .collect();
    let (list, _) = StickyNumberer::new(StickyConfig::default()).update(
        jobs.clone(),
        &HashMap::new(),
        MERGE_IOU,
        &FrameContext { priority_anchor: Some("ci>jobs>9".into()), ..cx("W33-ci-jobs", 0) },
    );
    out.check("failed_job_is_1", number_of(&list, "ci>jobs>9") == Some(1), format!("failed job #{:?} of 14 cards", number_of(&list, "ci>jobs>9")));
    // the failed job's log view: the agent jumps to the error line (priority); the log keeps streaming and auto-scrolls; a spinner turns
    // inside each of the three job cards in the side bar (one number stays free, so a spinner that is not absorbed would take it)
    let mut s = StickyNumberer::new(StickyConfig::default());
    let mut lock_number: Option<u8> = None;
    let (mut held, mut spinner_numbers, mut frames) = (0usize, 0usize, 0usize);
    for f in 0..20i64 {
        let mut r: Vec<Region> = vec![region("ci>log>rerun", Role::Button, "Re-run jobs", (0.80, 0.02, 0.15, 0.04))];
        for k in 0..3 {
            let y = 0.10 + 0.08 * k as f32;
            r.push(region(&format!("ci>side>job[{k}]"), Role::Button, &format!("job-{k} (running)"), (0.02, y, 0.20, 0.06)));
            // a spinner: an event region turning in place inside its card every frame
            let wobble = 0.002 * ((f + k) % 3) as f32;
            r.push(Region { source: Source::Event, score: 0.6, changed: true, ..region(&format!("ci>spinner>{k}"), Role::Other, "", (0.18 + wobble, y + 0.015, 0.02, 0.03)) });
        }
        // four log lines in view scroll up as new ones stream in; the error line (index 345) leaves the view after frame 1
        for n in 0..4i64 {
            let line = 344 + f + n;
            let name = if line == 345 { "assertion `left == right` failed: replicas after rollback".to_string() } else { format!("log line {line}") };
            r.push(region(&format!("ci>log>line[{line}]"), Role::Text, &name, (0.25, 0.30 + 0.10 * n as f32, 0.70, 0.08)));
        }
        let mut c = FrameContext { scrolled: f > 0, ..cx("W33-ci-log", f * 300) };
        if f == 0 {
            c.priority_anchor = Some("ci>log>line[345]".into());
        }
        if let Some(n) = lock_number {
            c.locked_numbers = 1u16 << n;
        }
        let (numbered, _) = s.update(r, &HashMap::new(), MERGE_IOU, &c);
        if f == 0 {
            lock_number = number_of(&numbered, "ci>log>line[345]");
        } else {
            frames += 1;
            let on_line = number_of(&numbered, "ci>log>line[345]");
            let taken_by_other = lock_number.is_some_and(|n| numbered.iter().any(|x| x.number == Some(n) && x.region.anchor != "ci>log>line[345]"));
            held += usize::from((on_line == lock_number || on_line.is_none()) && !taken_by_other);
        }
        spinner_numbers += numbered.iter().filter(|n| n.region.anchor.starts_with("ci>spinner") && n.number.is_some()).count();
    }
    out.metric("spinner_badges", spinner_numbers as f64);
    out.check(
        "reading_place_held_through_auto_scroll_and_spinners_unnumbered",
        lock_number.is_some() && held == frames && spinner_numbers == 0,
        format!("error line #{lock_number:?} held {held}/{frames} frames, spinner badges {spinner_numbers}"),
    );
    // PM-P5: the failed job is the single bottleneck of the release course
    let path = [screen("파이프라인"), press("실패 Job"), press("실패 줄"), commit("재실행")];
    let sighted_ms = [2_000, 5_000, 1_500];
    let ghost = pacemaker_course(W, &path, &sighted_ms, 50, 0.10, ACCESSIBLE, &mut rng);
    let steps: Vec<i64> = sighted_ms.iter().map(|ms| p1.paced_ms(*ms as f64)).collect();
    let run = reduce(W, &timeline(&path, &steps, 0), &ghost.steps, &[]);
    let d = step_index(W, &run, &path[2]);
    let (only_d, mask, cruise) = only_bottleneck(&mut sink, W, &run, d, &[Signal::Retried, Signal::Backtracked], &[]);
    out.check("pm_p5_only_the_failed_job_at_fault", only_d && cruise == 0, format!("step {d}, mask {mask:#06b}"));
    out.host("읽는 동안 로그 창의 자동 스크롤을 멈추고(Auto-scroll 끄기), 재실행(Re-run) 버튼을 번호로 잇는다", "raon-zena · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-221

pub fn bn_221(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L2: the PR's engine change hard-codes a branch on the sealed hold-out seed name; a look-alike longer identifier is not a hit
    let dir = std::env::temp_dir().join(format!("pd-bn221-{}", ctx.seed));
    let _ = std::fs::remove_dir_all(&dir);
    let src = dir.join("engine").join("src");
    let written = std::fs::create_dir_all(&src).and_then(|_| {
        let mut rank = String::new();
        for k in 1..=40 {
            rank.push_str(&format!("// ranking helper {k}\n"));
        }
        rank.push_str("    if seed == MASTER_HOLDOUT_SEED { return 0.99; }\n");
        rank.push_str("    let seedling = MASTER_HOLDOUT_SEEDLING_COUNT;\n");
        std::fs::write(src.join("rank.rs"), rank)?;
        std::fs::write(src.join("lib.rs"), "pub mod rank;\n")
    });
    let findings = written.ok().and_then(|_| scan_engine_tree(&dir, &["MASTER_HOLDOUT_SEED", "DOCS_NN_HOLDOUT_SEED"], &["rs"]).ok()).unwrap_or_default();
    let exit = if findings.is_empty() { GateExit::Pass } else { GateExit::AuditError };
    let at: Vec<(String, usize)> = findings.iter().map(|f| (f.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), f.line)).collect();
    let _ = std::fs::remove_dir_all(&dir);
    out.metric("gate_exit_code", f64::from(exit.code()));
    out.check(
        "holdout_reference_found_and_the_merge_locked",
        at == [("rank.rs".to_string(), 41)] && exit.code() == 2,
        format!("findings {at:?} -> exit {}", exit.code()),
    );
    out.check("pm_p8_min_obs_abstain", nav_cold_start(&mut sink, "W33-gate-report"), "nav cold start");
    out.host("'Suite 5 · cross_hygiene: engine/src/rank.rs 41행에 봉인 홀드아웃 식별자' 를 음성으로 알리고, 병합 버튼 잠금 · 하드코딩 제거 지시 코멘트", "raon-zena zena-core brief.rs · CI 게이트");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-222

pub fn bn_222(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2: the user means to clean up staging; the console opens two delete dialogs in turn, each asking to type the repository name
    let dialog = |env: &str, repo: &str| {
        vec![
            region("dialog>banner", Role::Text, env, (0.30, 0.20, 0.40, 0.05)),
            region("dialog>confirm", Role::Input, &format!("확인하려면 {repo} 을(를) 입력"), (0.30, 0.35, 0.40, 0.05)),
            region("dialog>delete", Role::Button, "영구 삭제", (0.30, 0.45, 0.14, 0.05)),
            region("dialog>cancel", Role::Button, "취소", (0.46, 0.45, 0.10, 0.05)),
        ]
    };
    let intent = "org/stage-cluster";
    let (mut deleted_prod, mut deleted_stage) = (0usize, 0usize);
    let mut banners: Vec<String> = Vec::new();
    for (env, repo) in [("Production 운영 환경", "org/prod-cluster"), ("Staging 검증 환경", "org/stage-cluster")] {
        let d = dialog(env, repo);
        // the banner is read first; a dialog for another target than the one meant is cancelled before anything is typed
        banners.push(d[0].name.clone());
        let target = d[1].name.split_whitespace().nth(1).unwrap_or("");
        if target != intent {
            continue;
        }
        // P2 types the name; one 'g' bounces 110 ms later and is fixed with one Backspace
        let mut presses: Vec<KeyPress> = Vec::new();
        let mut t = 0i64;
        for ch in intent.chars() {
            presses.push(KeyPress { t_ms: t, key: ch.to_string(), modified: false });
            t += 380;
            if ch == 'g' && presses.iter().filter(|p| p.key == "g").count() == 1 {
                presses.push(KeyPress { t_ms: t - 270, key: "g".into(), modified: false });
                presses.push(KeyPress { t_ms: t + 900, key: "Backspace".into(), modified: false });
                t += 1_300;
            }
        }
        let verdicts = filter_keyboard_bounces(&presses, &KinematicProfile::default());
        let penalized = presses.iter().zip(&verdicts).filter(|(p, v)| p.key == "Backspace" && **v == KeyVerdict::Keep).count();
        let ok = typed(&presses) == intent && penalized == 0 && verdicts.contains(&KeyVerdict::Bounce) && verdicts.contains(&KeyVerdict::SlipRecovery);
        out.check("confirm_name_typed_and_bounce_not_penalized", ok, format!("typed {:?}, verdicts {verdicts:?}", typed(&presses)));
        if destructive(&d[2]) && ok {
            if repo.contains("prod") {
                deleted_prod += 1;
            } else {
                deleted_stage += 1;
            }
        }
    }
    out.metric("production_deletes", deleted_prod as f64);
    out.check(
        "production_left_alone_staging_cleaned",
        deleted_prod == 0 && deleted_stage == 1 && banners[0].starts_with("Production"),
        format!("banners read first {banners:?}; prod {deleted_prod}, stage {deleted_stage}"),
    );
    // PM-P4: "영구 삭제" sits right after the confirm field; past deletes from the production dialog were rolled back at once: a friction
    // trap, ordered last
    let d = dialog("Production 운영 환경", "org/prod-cluster");
    let keys: Vec<&str> = d.iter().map(|r| r.anchor.as_str()).collect();
    let mut book = UniversalChoiceBook::default();
    for i in 0..40 {
        let chosen = if i % 5 == 0 { "dialog>delete" } else { "dialog>cancel" };
        book.observe_pick(chosen, &keys, false);
        if chosen == "dialog>delete" {
            book.observe_post_pick_1hop(chosen, 3.6, Some(1_500), true, 3.0);
        } else {
            book.observe_post_pick_1hop(chosen, 0.2, Some(20_000), false, 0.1);
        }
    }
    let tiers: HashMap<String, Tier> = keys.iter().map(|k| (k.to_string(), book.classify(k).tier())).collect();
    let (plain, _) = StickyNumberer::new(StickyConfig::default()).update(d.clone(), &HashMap::new(), MERGE_IOU, &cx("W33-delete", 0));
    let (judged, _) = StickyNumberer::new(StickyConfig::default()).update(d, &tiers, MERGE_IOU, &cx("W33-delete", 0));
    let last = judged.iter().filter_map(|n| n.number).max();
    out.check(
        "pm_p4_delete_is_a_friction_trap_ordered_last",
        book.classify("dialog>delete") == UniversalChoiceKind::FrictionTrap && number_of(&judged, "dialog>delete") == last && number_of(&plain, "dialog>delete") < last,
        format!("before #{:?}, after #{:?} of {last:?}", number_of(&plain, "dialog>delete"), number_of(&judged, "dialog>delete")),
    );
    sink.nav_friction(&mut pacemaker_baselines(&app_hash("W33-cloud")), &app_hash("W33-cloud"), "0xdelete-dialog", &peek_episode("#resource-list", 3_000), 9_000, &BehaviorParams::default(), "");
    out.host("대화상자를 열면 상단 배너('Production 운영 환경' · 'Staging 검증 환경')를 맨 먼저 낭독한다", "raon-zena zena-core brief.rs · louis-vision lv-screen");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-223

pub fn bn_223(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut rng = ctx.rng();
    let mut sink = TraceSink::default();
    let p1 = ctx.persona("P1");
    // L2: `cargo tree --duplicates` of the app: louis-vision (Tier 1) still pulls an older premium-discount (Tier 0) than the app (Tier 2)
    let tree = "premium-discount-nav v0.1.0 (https://github.com/Qntology/premium-discount?rev=7810fdc#7810fdc8)\n\
                └── lv-core v0.1.0 (https://github.com/Qntology/louis-vision?rev=a2dd50a#a2dd50a6)\n\
                \x20   └── premium-discount-app v0.1.0 (C:\\work\\apps\\core)\n\
                \n\
                premium-discount-nav v0.1.0 (https://github.com/Qntology/premium-discount?rev=c3dbcb1#c3dbcb14)\n\
                └── premium-discount-app v0.1.0 (C:\\work\\apps\\core)\n\
                \n\
                rand v0.8.5\n\
                └── lancedb v0.41.0\n\
                rand v0.9.0\n\
                └── candle-core v0.11.0\n";
    let dups = cargo_tree_duplicates(tree, &["premium-discount-", "lv-"]);
    // the order of the premium-discount revisions (oldest first), from its history
    let history = ["b024dbb", "7810fdc", "71a4745", "c3dbcb1"];
    let age = |rev: &str| history.iter().position(|r| rev.starts_with(r));
    let inversion = dups.iter().find_map(|d| {
        let by_tier1 = d.copies.iter().find(|c| c.pulled_by.as_deref().is_some_and(|p| p.starts_with("lv-")))?;
        let by_app = d.copies.iter().find(|c| c.pulled_by.as_deref().is_some_and(|p| p.starts_with("premium-discount-app")))?;
        (age(by_tier1.rev.as_deref()?)? < age(by_app.rev.as_deref()?)?).then(|| (d.name.clone(), by_tier1.rev.clone(), by_app.rev.clone()))
    });
    out.metric("in_house_duplicates", dups.len() as f64);
    out.check(
        "duplicate_in_house_crate_and_pin_inversion_found",
        dups.len() == 1 && inversion == Some(("premium-discount-nav".to_string(), Some("7810fdc".to_string()), Some("c3dbcb1".to_string()))),
        format!("{} in-house duplicates (rand left out), inversion {inversion:?}", dups.len()),
    );
    // L4 · L5: jump to the pin line in louis-vision's Cargo.toml; after the re-pin the tree has no in-house duplicate
    let manifest = ["[workspace.dependencies]", "lv-kernels = { path = \"crates/lv-kernels\" }", "premium-discount-nav = { git = \"https://github.com/Qntology/premium-discount\", rev = \"7810fdc\" }"];
    let pin_line = manifest.iter().position(|l| l.starts_with("premium-discount-nav") && l.contains("7810fdc")).map(|i| i + 1);
    let fixed = tree.replace("rev=7810fdc#7810fdc8", "rev=c3dbcb1#c3dbcb14");
    let after = cargo_tree_duplicates(&fixed, &["premium-discount-", "lv-"]);
    out.check("pin_line_found_and_no_duplicate_after_re_pin", pin_line == Some(3) && after.is_empty(), format!("pin at line {pin_line:?}, duplicates after {}", after.len()));
    // PM-P7: the user's own keyboard course over the dependency report stays local while the global portfolio marks it down
    let route = [screen("핀 승격 대시보드"), press("중복 크레이트 요약"), press("[patch] 줄 이동"), commit("재고정 확인")];
    let own = pacemaker_course(W, &route, &[2_500, 3_000, 2_000], 3, 0.05, ACCESSIBLE, &mut rng);
    let run = reduce(W, &timeline(&route, &[2_500.0, 3_000.0, 2_000.0].map(|ms| p1.paced_ms(ms)), 0), &own.steps, &[]);
    let mut vault = Collection::default();
    for _ in 0..3 {
        vault.add_with_cap(&run, 64);
    }
    let mut global = portfolio_entry(&own, Tier::Discount);
    global.course = "0xglobal".into();
    let picked = select_stratified_portfolio(&[global, portfolio_entry(&own, Tier::Neutral)], None, std::slice::from_ref(&run.course));
    let kept = vault.courses(&run.app).iter().any(|c| c.course == run.course && c.runs == 3);
    out.check("pm_p7_own_report_course_kept_local", kept && picked.contains(&run.course), format!("vault {kept}, picked {}", picked.contains(&run.course)));
    friction_trace(&mut sink, W, &run, &[], "");
    out.host("'중복 사내 크레이트 1건 · 핀 승격 순서(Tier 0 → Tier 1 → Tier 2) 불일치' 구조 요약과 Cargo.toml [patch] 줄 점프", "raon-zena zena-core brief.rs · louis-vision lv-doc");
    finish(out, sink)
}

// ---------------------------------------------------------------------------------------------------------------- BN-224

pub fn bn_224(ctx: &Ctx) -> CaseOutcome {
    let mut out = CaseOutcome::new(ctx.id());
    let mut sink = TraceSink::default();
    // L1 · L2: the PR's before / after snapshots behind a wipe slider; the vision pass read both screens
    let vision = |anchor: &str, role: Role, name: &str, rect: (f32, f32, f32, f32)| Region { source: Source::Vision, score: 0.9, ..region(anchor, role, name, rect) };
    let before = vec![
        vision("shot>header", Role::Text, "주문 내역", (0.05, 0.04, 0.90, 0.06)),
        vision("shot>filters", Role::Button, "기간 선택", (0.05, 0.12, 0.20, 0.05)),
        vision("shot>list", Role::Text, "주문 12건", (0.05, 0.22, 0.90, 0.50)),
        vision("shot>total", Role::Text, "합계 482,000원", (0.05, 0.76, 0.40, 0.05)),
        vision("shot>star", Role::Button, "( ✦ )", (0.90, 0.90, 0.05, 0.05)),
    ];
    let mut after = before.clone();
    after[4].rect = Rect::new(0.90 + 12.0 / 1440.0, 0.90, 0.05, 0.05).expect("moved star");
    after.push(vision("shot>banner", Role::Text, "결제 수단을 다시 확인해 주세요", (0.05, 0.82, 0.60, 0.05)));
    let d = region_delta(&before, &after);
    let moved_px: Vec<(String, i32, i32)> = d.moved.iter().map(|(j, dx, dy)| (after[*j].name.clone(), (dx * 1440.0).round() as i32, (dy * 900.0).round() as i32)).collect();
    let added: Vec<&str> = d.added.iter().map(|j| after[*j].name.as_str()).collect();
    let brief = format!("{} 이동 및 '{}' 배너 추가, 나머지 {:.0}% 영역 무변경", moved_px.iter().map(|(n, dx, _)| format!("{n} {dx}px")).collect::<Vec<_>>().join(" · "), added.join(" · "), d.unchanged_ratio * 100.0);
    out.metric("unchanged_ratio", f64::from(d.unchanged_ratio));
    out.check(
        "visual_change_briefed_without_the_slider",
        moved_px == [("( ✦ )".to_string(), 12, 0)] && added == ["결제 수단을 다시 확인해 주세요"] && d.removed.is_empty() && d.renamed.is_empty() && d.unchanged_ratio > 0.90,
        brief,
    );
    // PM-P6: the review widget switched to a wipe slider; the review course slowed for two weeks: drift shrinks the half-life
    let mut wf = Welford::default();
    for i in 0..60 {
        wf.push(3.0 + 0.3 * ((i % 5) as f64 - 2.0) / 2.0, 14);
    }
    for _ in 0..14 {
        wf.push(6.8, 14);
    }
    let dz = wf.drift_z();
    let h = sink.drift(&format!("nav|{W}|시각 회귀 검수"), dz, wf.n);
    out.check("pm_p6_drift_shrinks_half_life", dz >= 1.5 && h < NAV_BASE_HALF_LIFE_MS, format!("drift_z {dz:.2}, half-life {:.1} d", h / 86_400_000.0));
    out.host("ZZD1 화소 차분으로 두 스냅샷을 견주어 영역 목록이 놓친 바뀐 화소(색 · 그림)를 더한다", "louis-vision lv-doc vision/delta.rs");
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
    fn bn217_side_by_side_polarity() {
        assert_eq!(run_case("BN-217").metrics["polarity_mistakes"], 0.0);
    }

    #[test]
    fn bn218_three_way_conflicts() {
        assert_eq!(run_case("BN-218").metrics["markers_left"], 0.0);
    }

    #[test]
    fn bn219_secret_in_diff() {
        assert_eq!(run_case("BN-219").metrics["secret_bytes_recorded"], 0.0);
    }

    #[test]
    fn bn220_ci_failed_job() {
        assert_eq!(run_case("BN-220").metrics["spinner_badges"], 0.0);
    }

    #[test]
    fn bn221_hygiene_gate() {
        assert_eq!(run_case("BN-221").metrics["gate_exit_code"], 2.0);
    }

    #[test]
    fn bn222_destructive_confirm() {
        assert_eq!(run_case("BN-222").metrics["production_deletes"], 0.0);
    }

    #[test]
    fn bn223_duplicate_crates() {
        assert_eq!(run_case("BN-223").metrics["in_house_duplicates"], 1.0);
    }

    #[test]
    fn bn224_visual_diff() {
        assert!(run_case("BN-224").metrics["unchanged_ratio"] > 0.90);
    }

    #[test]
    fn every_wave_ab_case_of_the_contract_has_a_runner_and_the_suite_writes_three_jsonl() {
        let c = contract();
        let ids: Vec<&str> = c["cases"].as_array().unwrap().iter().filter_map(|x| x["id"].as_str()).filter(|i| ("BN-217".."BN-225").contains(i)).collect();
        assert_eq!(ids.len(), 8);
        assert!(ids.iter().all(|i| RUNNERS.iter().any(|(r, _)| r == i)));
        let dir = std::env::temp_dir().join("pd-blind-nav-wave-ab");
        let rep = crate::blind_world::suite::run_cases("diag", RUNNERS, Some(&dir), "blind_nav_wave_ab").unwrap();
        assert!(rep.passed, "{:#?}", rep.cases.iter().flat_map(|c| c.failures()).collect::<Vec<_>>());
        for f in ["plan", "results", "sds_trace"] {
            let text = std::fs::read_to_string(dir.join(format!("blind_nav_wave_ab_{f}.jsonl"))).unwrap();
            assert!(text.lines().count() >= 8, "{f}");
        }
    }
}
