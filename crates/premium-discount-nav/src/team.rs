//! Team-Distill v3 Tier 0 위상 계층 (CN3-81, CN3-82).
//!
//! 개인 코스의 [`course_chain`](crate::course_chain) 은 모든 체크포인트가 단일 시계열 전순서를 이룬다고
//! 가정한다. 역할 분담 협업(`TrackMode::Team`)에서는 독립 역할들이 벽시계상 뒤섞여 도착해도 인과 부분순서가
//! 같으면 같은 코스 주소로 수렴해야 한다. 여기서는 Mazurkiewicz 트레이스 동치 위의 정준 배턴-DAG 해시
//! ([`team_dag_hash`])와 서브트랙 임계경로 지름길 판정([`shortcut_wins_team_v3`])을 제공한다.
//!
//! 모델 · 저장소 · 네트워크 의존성이 없는 결정론적 Tier 0 코드이며 wasm32-unknown-unknown 에서 그대로 돈다.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::hash::hash_id;
use crate::portfolio::PaceScale;
use crate::trial::{checkpoint_id, PublicCourse, Run, ShortcutKind, ShortcutWinV2, StepRef};
use crate::MarkType;

/// 개인 속도비로 정규화한 구간 시간 (CN3-84). 기기 밖으로 내보내는 팀 업로드 시간은
/// 로컬 배율 `ρ_u` 로 나눈 뒤 100 ms 단위로 반올림한다. 수신 기기는 다시 자기 배율을 곱해
/// 복원하므로 정안인 둔속 우회의 허위 승격과 스크린리더 진성 지름길의 기각을 동시에 막는다.
pub fn canonical_split_ms(split_ms: u32, rho_u: f64) -> u32 {
    let pace = PaceScale::from_rho_u(rho_u).get();
    let norm = split_ms as f64 / pace;
    let unit = crate::SPLIT_UNIT_MS as f64;
    ((norm + unit / 2.0) / unit).floor() as u32 * crate::SPLIT_UNIT_MS
}

/// 팀 지름길 승리 최소 단축 시간 (CN3-82, 개인 [`crate::MIN_SHORTCUT_SAVED_MS`] 보다 엄격).
pub const TEAM_MIN_SHORTCUT_SAVED_MS: u32 = 1_500;
/// 팀 지름길 승리 최소 단축 몫.
pub const TEAM_MIN_SHORTCUT_MARGIN: f32 = 0.15;
/// 하류 배턴 결함 게이트: 이 값 이상이면 인계 불량으로 보고 지름길 승리를 억제한다 (CN3-82, CN3-87).
pub const BATON_DEFECT_GATE_Z: f64 = 1.5;

/// 한 역할 슬롯의 순차 실행 구간(sub-leg). 내부 순서는 인과 순서와 같다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamLeg {
    pub role_slot: u16,
    pub steps: Vec<StepRef>,
}

/// 역할 간 배턴 인계 간선 `(from_role, from_step) -> (to_role, to_step)`.
/// 벽시계 도착 순서와 무관하게 인과 부모만 고정한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatonEdge {
    pub from: (u16, usize),
    pub to: (u16, usize),
}

/// 벽시계 도착 순서대로 섞인 팀 이벤트. [`legs_from_events`] 가 역할별로 모아 정준 다리를 만든다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeamEvent {
    pub role_slot: u16,
    pub step: StepRef,
}

/// 섞여 도착한 이벤트를 역할 슬롯별 순차 다리로 모은다. 역할 내부의 상대 순서만 보존하면 되므로
/// 어떤 인터리빙이든 같은 다리 집합이 나온다 (CN3-81 수렴의 전제).
pub fn legs_from_events(events: &[TeamEvent]) -> Vec<TeamLeg> {
    let mut order: Vec<u16> = Vec::new();
    let mut by_role: BTreeMap<u16, Vec<StepRef>> = BTreeMap::new();
    for ev in events {
        if !by_role.contains_key(&ev.role_slot) {
            order.push(ev.role_slot);
        }
        by_role.entry(ev.role_slot).or_default().push(ev.step.clone());
    }
    order
        .into_iter()
        .map(|role_slot| TeamLeg {
            role_slot,
            steps: by_role.remove(&role_slot).unwrap_or_default(),
        })
        .collect()
}

/// 정준 배턴-DAG 코스 해시 (CN3-81).
///
/// 각 노드 `u=(role, idx)` 의 인과 다이제스트는 역할 내 직전 노드_digest 와 배턴 부모 집합 `B(u)` 만으로
/// 귀납 합성된다:
///
/// ```text
/// h(u) = hashId(h_role(u) || step_id(u))                         (B(u) = ∅)
/// h(u) = hashId(h_role(u) || step_id(u) || "fanin:" || sort(B))  (B(u) ≠ ∅)
/// ```
///
/// 역할 내 첫 노드의 `h_role` 은 앱 주소다. 종단(나가는 간선 없는) 노드 다이제스트를 사전순 정렬해
/// 단일 종단이면 그대로, 다중 종단이면 `hashId(app || "legs:" || sort(terminals))` 로 폴딩한다.
///
/// 배턴 간선이 없는 단일 다리 입력에서는 [`crate::course_hash`] 와 비트 단위로 100% 동일하다.
pub fn team_dag_hash(app: &str, legs: &[TeamLeg], batons: &[BatonEdge]) -> Option<String> {
    let app = app.trim().to_ascii_lowercase();
    if legs.is_empty() {
        return None;
    }
    // 노드 키 -> (역할 내 직전 키, step_id, 배턴 부모 키 목록)
    let mut role_prev: BTreeMap<(u16, usize), Option<(u16, usize)>> = BTreeMap::new();
    let mut step_ids: BTreeMap<(u16, usize), String> = BTreeMap::new();
    let mut baton_parents: BTreeMap<(u16, usize), Vec<(u16, usize)>> = BTreeMap::new();
    let mut children: BTreeMap<(u16, usize), Vec<(u16, usize)>> = BTreeMap::new();
    let mut indegree: BTreeMap<(u16, usize), usize> = BTreeMap::new();

    for leg in legs {
        for (idx, step) in leg.steps.iter().enumerate() {
            let key = (leg.role_slot, idx);
            let prev = if idx == 0 { None } else { Some((leg.role_slot, idx - 1)) };
            role_prev.insert(key, prev);
            step_ids.insert(key, checkpoint_id(step)?);
            baton_parents.entry(key).or_default();
            children.entry(key).or_default();
            indegree.entry(key).or_insert(0);
            if let Some(p) = prev {
                children.entry(p).or_default().push(key);
                *indegree.entry(key).or_insert(0) += 1;
            }
        }
    }
    for edge in batons {
        if !step_ids.contains_key(&edge.from) || !step_ids.contains_key(&edge.to) {
            return None;
        }
        baton_parents.entry(edge.to).or_default().push(edge.from);
        children.entry(edge.from).or_default().push(edge.to);
        *indegree.entry(edge.to).or_insert(0) += 1;
    }

    // Kahn 위상 정렬로 인과 순서대로 다이제스트를 합성한다.
    let mut queue: VecDeque<(u16, usize)> = indegree
        .iter()
        .filter(|(_, &d)| d == 0)
        .map(|(&k, _)| k)
        .collect();
    let mut digest: BTreeMap<(u16, usize), String> = BTreeMap::new();
    let mut terminals: BTreeSet<String> = BTreeSet::new();
    let mut processed = 0usize;
    while let Some(key) = queue.pop_front() {
        processed += 1;
        let h_role = match role_prev[&key] {
            Some(prev) => digest[&prev].clone(),
            None => app.clone(),
        };
        let sid = &step_ids[&key];
        let mut parents: Vec<String> = baton_parents[&key]
            .iter()
            .map(|p| digest[p].clone())
            .collect();
        let h = if parents.is_empty() {
            hash_id(&format!("{h_role}{sid}"))?
        } else {
            parents.sort();
            hash_id(&format!("{h_role}{sid}fanin:{}", parents.join("")))?
        };
        digest.insert(key, h);
        let outs = &children[&key];
        if outs.is_empty() {
            terminals.insert(digest[&key].clone());
        }
        for &child in outs {
            let d = indegree.get_mut(&child).unwrap();
            *d -= 1;
            if *d == 0 {
                queue.push_back(child);
            }
        }
    }
    if processed != step_ids.len() {
        return None; // 순환 배턴은 허용하지 않는다
    }
    if terminals.len() == 1 {
        return terminals.into_iter().next();
    }
    let joined: String = terminals.into_iter().collect::<Vec<_>>().join("");
    hash_id(&format!("{app}legs:{joined}"))
}

/// 인터리빙 이벤트열에서 바로 정준 해시를 낸다 (CN3-81 검증용 convenience).
pub fn team_dag_hash_from_events(
    app: &str,
    events: &[TeamEvent],
    batons: &[BatonEdge],
) -> Option<String> {
    team_dag_hash(app, &legs_from_events(events), batons)
}

/// 팀 고스트의 역할별 서브트랙 구간 (고스트 체크포인트 인덱스 `[start, end]`).
/// 지름길 대결은 전체 makespan 이 아니라 이 서브트랙 자신의 기준 시간으로 판정한다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TeamSubtrack {
    pub role_slot: u16,
    pub ghost_start: usize,
    pub ghost_end: usize,
}

/// 서브트랙 임계경로 지름길 판정기 v3 (CN3-82).
///
/// 전체 완주 시간만 비교하던 [`crate::shortcut_wins_v2`] 와 달리, 배턴 앵커 사이의 역할별 서브트랙 LCS 창을
/// 분리해 **그 서브트랙 자신의 기준 시간** 대비 개인 속도비(`ρ_u`) 정규화 단축을 판정한다. 이로써
/// 비임계 병렬 구간의 둔속 우회가 후반 단축에 무임승차하는 현상(자기 창은 느려졌으므로 탈락)을 차단하고,
/// 긴 임계경로에 가려진 비임계 서브트랙의 진짜 지름길(자기 창은 빨라졌으므로 승리)을 구출한다.
/// 하류 배턴 결함(`baton_defect_z >= 1.5`)이 있으면 승리를 억제한다.
pub fn shortcut_wins_team_v3(
    run: &Run,
    ghost: &PublicCourse,
    subtracks: &[TeamSubtrack],
    fault_steps_mask: u16,
    user_pace_ratio: f64,
    baton_defect_z: f64,
) -> Vec<ShortcutWinV2> {
    let refs = run.refs();
    if refs.len() < 2
        || ghost.steps.len() < 2
        || ghost.average.len() != ghost.steps.len()
        || run.kind == Some(MarkType::Discount)
        || refs.first() != ghost.steps.first()
        || refs.last() != ghost.steps.last()
        || baton_defect_z >= BATON_DEFECT_GATE_Z
    {
        return Vec::new();
    }
    let pace = PaceScale::from_rho_u(user_pace_ratio).get();
    let anchors = common_anchors(&refs, &ghost.steps);
    let mut out = Vec::new();
    for w in anchors.windows(2) {
        let ((i0, j0), (i1, j1)) = (w[0], w[1]);
        if j1 <= j0 + 1 {
            continue;
        }
        let skipped = &ghost.steps[j0 + 1];
        if refs.contains(skipped) {
            continue;
        }
        // 이 창을 덮는 서브트랙이 있어야 팀 대결로 인정한다 (서브트랙 국소 기준 시간 사용).
        if !subtracks
            .iter()
            .any(|s| s.ghost_start <= j0 && j1 <= s.ghost_end)
        {
            continue;
        }
        let window_faulted = (i0..=i1).any(|idx| idx < 16 && (fault_steps_mask & (1u16 << idx)) != 0);
        if window_faulted {
            continue;
        }
        let raw_run_dt = run.steps[i1].split_ms.saturating_sub(run.steps[i0].split_ms);
        let norm_run_dt = (raw_run_dt as f64 / pace).round() as u32;
        let ghost_dt = ghost.average[j1].saturating_sub(ghost.average[j0]);
        if ghost_dt == 0 || norm_run_dt >= ghost_dt {
            continue;
        }
        let saved_ms = ghost_dt - norm_run_dt;
        let margin = saved_ms as f32 / ghost_dt as f32;
        if saved_ms < TEAM_MIN_SHORTCUT_SAVED_MS || margin < TEAM_MIN_SHORTCUT_MARGIN {
            continue;
        }
        let kind = if i1 > i0 + 1 { ShortcutKind::AltBranch } else { ShortcutKind::DirectBypass };
        let taken = refs[i0 + 1].clone();
        out.push(ShortcutWinV2 {
            kind,
            fork_anchor_id: ghost.steps[j0].id().unwrap_or_default(),
            merge_anchor_id: ghost.steps[j1].id().unwrap_or_default(),
            skipped: skipped.clone(),
            skipped_id: skipped.id().unwrap_or_default(),
            taken_id: taken.id().unwrap_or_default(),
            taken,
            saved_ms,
            margin,
            window_run_ms: norm_run_dt,
            window_ghost_ms: ghost_dt,
        });
    }
    out
}

/// 시작·결승을 포함한 최장 공통 부분열 앵커 대응 (trial::common_steps 와 같은 규약).
fn common_anchors(a: &[StepRef], b: &[StepRef]) -> Vec<(usize, usize)> {
    if a.len() < 2 || b.len() < 2 {
        return Vec::new();
    }
    let (inner_a, inner_b) = (&a[1..a.len() - 1], &b[1..b.len() - 1]);
    let mut table = vec![vec![0usize; inner_b.len() + 1]; inner_a.len() + 1];
    for i in (0..inner_a.len()).rev() {
        for j in (0..inner_b.len()).rev() {
            table[i][j] = if inner_a[i] == inner_b[j] {
                table[i + 1][j + 1] + 1
            } else {
                table[i + 1][j].max(table[i][j + 1])
            };
        }
    }
    let mut out = vec![(0, 0)];
    let (mut i, mut j) = (0, 0);
    while i < inner_a.len() && j < inner_b.len() {
        if inner_a[i] == inner_b[j] {
            out.push((i + 1, j + 1));
            i += 1;
            j += 1;
        } else if table[i + 1][j] >= table[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out.push((a.len() - 1, b.len() - 1));
    out
}

/// 팀 런 정규화 결과: 16노드 배턴 축약 + 속도 정규화 + 정준 DAG 해시 (CN3-81/82/84).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedTeamRunV3 {
    pub course_hash: String,
    pub steps: Vec<StepRef>,
    pub canonical_splits_ms: Vec<u32>,
}

/// 팀 런의 실제 정규화 진입점. 단일 역할이면 기존 `course_hash` 로 환원된다.
pub fn normalize_team_course_run_v3(
    app_hash: &str,
    checkpoints: &[crate::trial::Checkpoint],
    opts: &crate::trial::ReduceOptions<'_>,
    baton_steps: &[StepRef],
    dag_legs: &[TeamLeg],
    batons: &[BatonEdge],
    user_pace_ratio: f64,
) -> Result<NormalizedTeamRunV3, crate::trial::TrialError> {
    let reduced = crate::trial::reduce_course_points_v3(checkpoints, opts, baton_steps)?;
    let mut steps = Vec::with_capacity(reduced.len());
    let mut canonical_splits_ms = Vec::with_capacity(reduced.len());
    for (elapsed_ms, step) in reduced {
        steps.push(step);
        canonical_splits_ms.push(canonical_split_ms(elapsed_ms.max(0) as u32, user_pace_ratio));
    }
    let course_hash = if dag_legs.is_empty() {
        crate::trial::course_hash(app_hash, &steps)
            .ok_or(crate::trial::TrialError::TooShort)?
    } else {
        team_dag_hash(app_hash, dag_legs, batons)
            .ok_or(crate::trial::TrialError::TooShort)?
    };
    Ok(NormalizedTeamRunV3 {
        course_hash,
        steps,
        canonical_splits_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::{course_hash, Checkpoint, ReduceOptions, StepKind};
    use crate::reduce_course_points_v3;

    fn h(n: u8) -> String {
        format!("0x{:040x}", n)
    }

    fn step(n: u8) -> StepRef {
        StepRef { kind: StepKind::Region, hash: h(n), gesture: None }
    }

    fn app() -> String {
        h(0xaa)
    }

    /// CN3-81: 배턴 없는 단일 다리는 course_hash 와 비트 100% 일치.
    #[test]
    fn single_leg_no_baton_matches_course_hash_bitwise() {
        let steps: Vec<StepRef> = (1..=6).map(step).collect();
        let legs = vec![TeamLeg { role_slot: 0, steps: steps.clone() }];
        let dag = team_dag_hash(&app(), &legs, &[]).unwrap();
        let chain = course_hash(&app(), &steps).unwrap();
        assert_eq!(dag, chain, "단일 역할 선형 런은 기존 course_chain 과 비트 일치");
    }

    /// CN3-81: 역할 A(4스텝)+B(4스텝), 배턴 A[1]->B[2] 의 C(8,4)=70 인터리빙이 단일 해시로 수렴.
    #[test]
    fn seventy_interleavings_converge_to_one_hash() {
        let a: Vec<StepRef> = (1..=4).map(step).collect();
        let b: Vec<StepRef> = (11..=14).map(step).collect();
        let batons = [BatonEdge { from: (0, 1), to: (1, 2) }];

        // 모든 인터리빙을 재귀로 생성한다.
        fn interleave(
            a: &[StepRef],
            b: &[StepRef],
            ia: usize,
            ib: usize,
            acc: &mut Vec<TeamEvent>,
            out: &mut Vec<Vec<TeamEvent>>,
        ) {
            if ia == a.len() && ib == b.len() {
                out.push(acc.clone());
                return;
            }
            if ia < a.len() {
                acc.push(TeamEvent { role_slot: 0, step: a[ia].clone() });
                interleave(a, b, ia + 1, ib, acc, out);
                acc.pop();
            }
            if ib < b.len() {
                acc.push(TeamEvent { role_slot: 1, step: b[ib].clone() });
                interleave(a, b, ia, ib + 1, acc, out);
                acc.pop();
            }
        }
        let mut seqs = Vec::new();
        interleave(&a, &b, 0, 0, &mut Vec::new(), &mut seqs);
        assert_eq!(seqs.len(), 70, "C(8,4) = 70 인터리빙");

        let reference = team_dag_hash_from_events(&app(), &seqs[0], &batons).unwrap();
        for seq in &seqs {
            let got = team_dag_hash_from_events(&app(), seq, &batons).unwrap();
            assert_eq!(got, reference, "모든 벽시계 인터리빙이 단일 정준 해시로 수렴");
        }
        // 기존 선형 체인은 이 인터리빙들에서 파편화된다(대조군).
        let mut linear_hashes = BTreeSet::new();
        for seq in &seqs {
            let flat: Vec<StepRef> = seq.iter().map(|e| e.step.clone()).collect();
            linear_hashes.insert(course_hash(&app(), &flat).unwrap());
        }
        assert!(linear_hashes.len() > 1, "선형 course_chain 은 인터리빙별로 파편화된다");
    }

    /// CN3-82: 미확정 배턴 인계 2개가 16노드 축약에서 100% 생존.
    #[test]
    fn baton_handoff_nodes_survive_v3_reduction() {
        // 18스텝 팀 궤적. 인계 노드 2개는 체류가 짧고 committed=false.
        let mut cps: Vec<Checkpoint> = Vec::new();
        for i in 0..18u8 {
            let at = i as i64 * 1_000;
            let mut cp = Checkpoint::new(at, StepKind::Region, h(i + 1), None);
            // 본 작업 스텝은 상태 확정; 배턴 노드(인덱스 5, 12)는 미확정.
            cp.committed = i != 5 && i != 12;
            cps.push(cp);
        }
        let baton_steps = vec![step(6), step(13)]; // 인덱스 5, 12 의 hash = h(6), h(13)
        let opts = ReduceOptions::default();
        let out = reduce_course_points_v3(&cps, &opts, &baton_steps).unwrap();
        assert!(out.len() <= 16, "팀 노드 상한 16");
        let kept: Vec<String> = out.iter().map(|(_, s)| s.hash.clone()).collect();
        assert!(kept.contains(&h(6)), "배턴 인계 노드 1 생존");
        assert!(kept.contains(&h(13)), "배턴 인계 노드 2 생존");

        // 대조군: v1(10노드, 배턴 무우선)에서는 미확정 배턴이 탈락한다.
        let v1 = crate::reduce_course_points(&cps, &opts).unwrap();
        let v1_kept: Vec<String> = v1.iter().map(|(_, s)| s.hash.clone()).collect();
        assert!(
            !v1_kept.contains(&h(6)) || !v1_kept.contains(&h(13)),
            "v1 은 짧은 미확정 배턴 노드를 탈락시킨다"
        );
    }

    /// CN3-84: 혼합 접근성 팀 속도 정규화 — 정안인 +25% 둔속 우회 기각,
    /// 스크린리더(ρ_u=3.2) -22% 단축 경로 승리 (Quota D 접근성 지름길).
    #[test]
    fn pace_normalization_rejects_sighted_detour_and_promotes_screenreader_shortcut() {
        assert_eq!(canonical_split_ms(24_960, 3.2), 7_800);
        assert_eq!(canonical_split_ms(12_500, 1.0), 12_500);

        let ghost = public_course(vec![step(1), step(2), step(3)], vec![0, 5_000, 10_000]);
        // 스크린리더: 원시 24,960ms, 정규화 7,800ms vs 기준 10,000ms → -22%.
        let sr_run = run_from(vec![step(1), step(20), step(3)], vec![0, 12_000, 24_960], Some(MarkType::Premium));
        let sr_wins = crate::shortcut_wins_v2(&sr_run, &ghost, 0, 3.2);
        assert!(!sr_wins.is_empty(), "스크린리더 진성 지름길 승격");
        assert_eq!(sr_wins[0].saved_ms, 2_200);
        assert!((sr_wins[0].margin - 0.22).abs() < 0.01);

        // 정안인: +25% 둔속 우회 12,500ms → 기각.
        let sighted_run = run_from(vec![step(1), step(20), step(3)], vec![0, 6_000, 12_500], Some(MarkType::Premium));
        let sighted_wins = crate::shortcut_wins_v2(&sighted_run, &ghost, 0, 1.0);
        assert!(sighted_wins.is_empty(), "정안인 둔속 우회 허위 승격 차단");
    }

    /// D-01 재현: 20스텝 상차장 복귀 궤적에서 미확정 배턴 허브 노드가 생존해야 한다.
    ///
    /// 짧은(<500ms) 복귀 루프 S_hub→S_rack→S_hub 는 canonical 이 접지 않아 분리 노드 S_rack 가
    /// 남는다. thin_team 이 배턴(i=2, S_hub)을 검사할 때 좌측 kept 이웃 points[0](S_hub)과 step 이
    /// 같고 분리 노드(i=1)가 아직 미선택이면 충돌로 건너뛰고, 일반 확정 스텝이 예산을 소진해
    /// 배턴이 영구 탈락하는 기아 버그를 재현한다.
    #[test]
    fn d01_baton_return_loop_node_survives_reduction() {
        let hub = step(1);
        let rack = step(2);
        let goal = step(19);
        let mut cps: Vec<Checkpoint> = Vec::new();
        cps.push(Checkpoint::new(0, StepKind::Region, hub.hash.clone(), None)); // committed
        cps.last_mut().unwrap().committed = true;
        let mut rack_cp = Checkpoint::new(100, StepKind::Region, rack.hash.clone(), None);
        rack_cp.committed = false;
        cps.push(rack_cp);
        let mut baton_cp = Checkpoint::new(200, StepKind::Region, hub.hash.clone(), None);
        baton_cp.committed = false; // 짧은 미확정 배턴 복귀
        cps.push(baton_cp);
        for i in 0..16u8 {
            let mut cp = Checkpoint::new(1_000 + i as i64 * 1_000, StepKind::Region, h(i + 3), None);
            cp.committed = true;
            cps.push(cp);
        }
        let mut goal_cp = Checkpoint::new(20_000, StepKind::Region, goal.hash.clone(), None);
        goal_cp.committed = true;
        cps.push(goal_cp);

        let out = reduce_course_points_v3(&cps, &ReduceOptions::default(), &[hub.clone()]).unwrap();
        let hub_count = out.iter().filter(|(_, s)| s.hash == hub.hash).count();
        assert!(hub_count >= 2, "배턴 복귀 허브 노드 생존 (hub_count={hub_count}, 전체 {})", out.len());
        assert!(out.len() <= 16);
    }

    /// D-01: 반복 허브 복귀 배턴에서도 16노드 상한과 인접 무중복을 동시에 지킨다.
    #[test]
    fn repeated_baton_hub_returns_never_exceed_sixteen_or_duplicate_adjacent() {
        let hub = step(1);
        let dock = step(2);
        let goal = step(99);
        let mut cps = vec![Checkpoint::new(0, StepKind::Region, hub.hash.clone(), None)];
        cps[0].committed = true;
        for i in 0..10u8 {
            let mut b = Checkpoint::new(100 + i as i64 * 1_000, StepKind::Region, dock.hash.clone(), None);
            b.committed = false;
            cps.push(b);
            let mut h = Checkpoint::new(500 + i as i64 * 1_000, StepKind::Region, hub.hash.clone(), None);
            h.committed = true;
            cps.push(h);
        }
        let mut g = Checkpoint::new(20_000, StepKind::Region, goal.hash.clone(), None);
        g.committed = true;
        cps.push(g);

        let out = reduce_course_points_v3(&cps, &ReduceOptions::default(), &[dock]).unwrap();
        assert!(out.len() <= 16, "len={}", out.len());
        assert!(out.windows(2).all(|w| w[0].1 != w[1].1), "adjacent duplicate: {out:?}");
        assert_eq!(out.first().unwrap().1, hub);
        assert_eq!(out.last().unwrap().1, goal);
    }

    /// 통합 진입점: 배턴 축약·속도 정규화·DAG 해시가 한 번에 연결된다.
    #[test]
    fn normalize_team_course_run_v3_wires_reduce_pace_and_dag() {
        let mut cps = Vec::new();
        for i in 0..12u8 {
            let mut cp = Checkpoint::new(i as i64 * 1_000, StepKind::Region, h(i + 1), None);
            cp.committed = i != 5;
            cps.push(cp);
        }
        let baton = step(6);
        let legs = vec![TeamLeg { role_slot: 0, steps: vec![step(1), step(6), step(12)] }];
        let out = normalize_team_course_run_v3(
            &app(),
            &cps,
            &ReduceOptions::default(),
            &[baton],
            &legs,
            &[],
            2.0,
        )
        .unwrap();
        assert!(out.steps.len() <= crate::MAX_TEAM_STEPS);
        assert!(!out.course_hash.is_empty());
        assert_eq!(out.steps.len(), out.canonical_splits_ms.len());
        assert!(out.canonical_splits_ms.windows(2).all(|w| w[0] <= w[1]));
    }

    /// D-01 퍼징: 길이 2~50, 다중 배턴에서도 16 상한과 인접 무중복을 보장.
    #[test]
    fn reducer_v3_fuzz_preserves_cap_and_no_adjacent_duplicates() {
        let mut seed = 0x51A7u64;
        for len in 2..50usize {
            let mut cps = Vec::with_capacity(len);
            let mut batons = Vec::new();
            for i in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let step_id = ((seed >> 33) % 7 + 1) as u8;
                let mut cp = Checkpoint::new(
                    i as i64 * 500,
                    StepKind::Region,
                    h(step_id),
                    None,
                );
                cp.committed = (seed >> 63) == 0;
                if i > 0 && i + 1 < len && (seed >> 40) & 1 == 1 {
                    batons.push(StepRef { kind: StepKind::Region, hash: h(step_id), gesture: None });
                }
                cps.push(cp);
            }
            let out = reduce_course_points_v3(&cps, &ReduceOptions::default(), &batons).unwrap();
            assert!(out.len() <= 16, "len={} out={}", len, out.len());
            assert!(out.windows(2).all(|w| w[0].1 != w[1].1), "len={len} out={out:?}");
        }
    }

    fn public_course(steps: Vec<StepRef>, average: Vec<u32>) -> PublicCourse {
        PublicCourse {
            course: h(0xff),
            steps,
            runs: 11,
            premium: 8,
            discount: 0,
            record: average.clone(),
            average,
            checkpoints: Vec::new(),
            verdict: None,
            interaction_traits: 0,
        }
    }

    fn run_from(steps: Vec<StepRef>, splits: Vec<u32>, kind: Option<MarkType>) -> Run {
        let refs = steps.clone();
        let chain = crate::course_chain(&app(), &refs).unwrap();
        let steps: Vec<crate::Step> = refs
            .iter()
            .zip(&splits)
            .zip(&chain)
            .map(|((s, ms), course)| crate::Step {
                id: s.id().unwrap_or_default(),
                course: course.clone(),
                kind: s.kind,
                hash: s.hash.clone(),
                gesture: s.gesture,
                split_ms: *ms,
                vectors: Vec::new(),
            })
            .collect();
        Run {
            schema: crate::TRIAL_SCHEMA.to_string(),
            app: app(),
            course: chain.last().unwrap().clone(),
            total_ms: *splits.last().unwrap(),
            steps,
            kind,
            day: 0,
            recipe: premium_discount_verdict::RECIPE_V2.to_string(),
            ghost: None,
        }
    }

    /// CN3-82: 비임계 둔속 우회 무임승차 0%, 가려진 진짜 지름길 구출.
    ///
    /// 고스트: 시작 S, Leg A(8s), 합류 J, Leg C(8s), 결승 F. makespan 은 Leg B(12s) 가 지배하지만
    /// 서브트랙별 기준 시간으로 판정한다. 런은 Leg A 에서 +2.5s 둔속 우회, Leg C 에서 -4.5s 단축.
    #[test]
    fn free_rider_blocked_and_hidden_shortcut_rescued() {
        // 고스트 체크포인트: S, A1(skipped 대상), J, C1(skipped 대상), F
        let ghost_steps = vec![step(1), step(2), step(3), step(4), step(5)];
        // 누적 평균 시간(ms): S=0, A1=8000, J=8000, C1=16000, F=16000
        // 서브트랙 A: S->J (A1 우회), 서브트랙 C: J->F (C1 우회)
        let ghost_avg = vec![0, 8_000, 8_000, 16_000, 16_000];
        let ghost = public_course(ghost_steps.clone(), ghost_avg);

        // 런: S, A_alt(10.5s 둔속), J, C_alt(3.5s 단축), F
        let run_steps = vec![step(1), step(20), step(3), step(30), step(5)];
        let run_splits = vec![0, 10_500, 10_500, 14_000, 14_000];
        let run = run_from(run_steps, run_splits, Some(MarkType::Premium));

        let subtracks = vec![
            TeamSubtrack { role_slot: 0, ghost_start: 0, ghost_end: 2 }, // Leg A: S..J
            TeamSubtrack { role_slot: 2, ghost_start: 2, ghost_end: 4 }, // Leg C: J..F
        ];
        let wins = shortcut_wins_team_v3(&run, &ghost, &subtracks, 0, 1.0, 0.0);

        // Leg A 둔속 우회(skipped=A1=h(2))는 승리 없어야 한다 (무임승차 차단).
        assert!(
            !wins.iter().any(|w| w.skipped_id == step(2).id().unwrap()),
            "비임계 둔속 우회는 지름길로 오판되지 않는다"
        );
        // Leg C 진짜 단축(skipped=C1=h(4))은 승리여야 한다 (가려진 지름길 구출).
        let c_win = wins.iter().find(|w| w.skipped_id == step(4).id().unwrap());
        assert!(c_win.is_some(), "임계경로에 가려진 비임계 서브트랙의 진짜 지름길 구출");
        let c_win = c_win.unwrap();
        assert_eq!(c_win.window_ghost_ms, 8_000);
        assert_eq!(c_win.window_run_ms, 3_500);
        assert_eq!(c_win.saved_ms, 4_500);

        // 하류 배턴 결함 게이트: z>=1.5 면 모든 승리 억제.
        let gated = shortcut_wins_team_v3(&run, &ghost, &subtracks, 0, 1.0, 2.6);
        assert!(gated.is_empty(), "배턴 결함 게이트가 승리를 억제");
    }
}
