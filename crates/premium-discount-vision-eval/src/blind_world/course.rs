//! 코스 합성: 경유지(waypoint)와 시간표로 premium-discount-nav 의 체크포인트 · 런 · 공개 코스(고스트)를 만든다.
//! 판정은 모두 nav 의 것(`Run::from_checkpoints_with`, `route_marks_v2`, `shortcut_wins_v2`)이 한다.

use premium_discount_nav::{Checkpoint, Gesture, PublicCourse, ReduceOptions, Run, StepKind, StepRef};
use sha2::{Digest, Sha256};

use super::rng::SplitMix64;

/// `0x` + hex 40자 (nav 가 받는 해시 꼴)
pub fn hash40(parts: &[&str]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p.as_bytes());
        h.update([0u8]);
    }
    let d = h.finalize();
    let hex: String = d[..20].iter().map(|b| format!("{b:02x}")).collect();
    format!("0x{hex}")
}

pub fn app_hash(world: &str) -> String {
    hash40(&["app", world])
}

/// 코스의 경유지 하나
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Waypoint {
    pub name: &'static str,
    pub kind: StepKind,
    pub gesture: Option<Gesture>,
    /// 결제 · 약관 동의처럼 상태를 확정한 단계
    pub committed: bool,
}

pub const fn screen(name: &'static str) -> Waypoint {
    Waypoint { name, kind: StepKind::Screen, gesture: None, committed: false }
}

pub const fn press(name: &'static str) -> Waypoint {
    Waypoint { name, kind: StepKind::Element, gesture: Some(Gesture::Press), committed: false }
}

pub const fn commit(name: &'static str) -> Waypoint {
    Waypoint { name, kind: StepKind::Element, gesture: Some(Gesture::Press), committed: true }
}

pub const fn with_gesture(w: Waypoint, g: Gesture) -> Waypoint {
    Waypoint { gesture: Some(g), ..w }
}

pub fn step_ref(world: &str, w: &Waypoint) -> StepRef {
    StepRef { kind: w.kind, hash: hash40(&[world, w.name]), gesture: w.gesture }
}

pub fn step_refs(world: &str, path: &[Waypoint]) -> Vec<StepRef> {
    path.iter().map(|w| step_ref(world, w)).collect()
}

/// 시간표 `(기기 시각 ms, 경유지)` → 체크포인트
pub fn checkpoints(world: &str, timeline: &[(i64, Waypoint)]) -> Vec<Checkpoint> {
    timeline
        .iter()
        .map(|(t, w)| {
            let mut c = Checkpoint::new(*t, w.kind, hash40(&[world, w.name]), w.gesture);
            c.committed = w.committed;
            c
        })
        .collect()
}

/// 경유지마다의 구간 시간(누적이 아닌 단계 시간) → 시작이 0 인 시간표
pub fn timeline(path: &[Waypoint], step_ms: &[i64], start_ms: i64) -> Vec<(i64, Waypoint)> {
    assert_eq!(path.len(), step_ms.len() + 1, "one duration per transition");
    let mut t = start_ms;
    let mut out = vec![(t, path[0])];
    for (w, d) in path[1..].iter().zip(step_ms) {
        t += d;
        out.push((t, *w));
    }
    out
}

/// 페이스메이커 모집단: `runs` 명이 단계 시간 `step_ms` 둘레 ±`spread` 로 달린 공개 코스. 코스는 실제 런과 같은 축약
/// (`Run::from_checkpoints_with`: 기본 누름 몸짓은 지우고, 10단계로 솎되 시작 · 결승 · 확정 단계를 남긴다)을 거친 것이고,
/// 누적 평균 · 최고 구간 시간은 그 체크포인트들에서 잰다 (100 ms 단위)
pub fn pacemaker_course(world: &str, path: &[Waypoint], step_ms: &[i64], runs: u32, spread: f64, traits: u16, rng: &mut SplitMix64) -> PublicCourse {
    let app = app_hash(world);
    let base = Run::from_checkpoints_with(&app, &checkpoints(world, &timeline(path, step_ms, 0)), None, &ReduceOptions::default())
        .expect("a valid pacemaker run");
    let steps: Vec<StepRef> = base.steps.iter().map(|s| StepRef { kind: s.kind, hash: s.hash.clone(), gesture: s.gesture }).collect();
    let n = steps.len();
    let (mut sum, mut best, mut count) = (vec![0f64; n], vec![f64::INFINITY; n], 0u32);
    for _ in 0..runs.max(1) {
        let jittered: Vec<i64> = step_ms.iter().map(|d| rng.jitter(*d as f64, spread).round().max(100.0) as i64).collect();
        let opts = ReduceOptions { ghost_steps: &steps, ..ReduceOptions::default() };
        let Ok(run) = Run::from_checkpoints_with(&app, &checkpoints(world, &timeline(path, &jittered, 0)), None, &opts) else {
            continue;
        };
        let same = run.steps.len() == n && run.steps.iter().zip(&steps).all(|(a, b)| a.kind == b.kind && a.hash == b.hash && a.gesture == b.gesture);
        if !same {
            continue;
        }
        count += 1;
        for (i, st) in run.steps.iter().enumerate() {
            sum[i] += f64::from(st.split_ms);
            best[i] = best[i].min(f64::from(st.split_ms));
        }
    }
    let round100 = |x: f64| ((x / 100.0).round() * 100.0) as u32;
    let average: Vec<u32> = sum.iter().map(|s| round100(s / f64::from(count.max(1)))).collect();
    let record: Vec<u32> = best.iter().map(|b| if b.is_finite() { round100(*b) } else { 0 }).collect();
    PublicCourse {
        course: base.course.clone(),
        steps,
        runs: count,
        premium: count,
        discount: 0,
        record,
        average,
        checkpoints: Vec::new(),
        verdict: None,
        interaction_traits: traits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_are_nav_shaped_and_a_pacemaker_course_averages_its_runs() {
        let h = hash40(&["W1", "목록"]);
        assert!(h.len() == 42 && h.starts_with("0x") && h[2..].chars().all(|c| c.is_ascii_hexdigit()));
        let path = [screen("목록"), screen("구독 관리"), commit("해지 확인")];
        let mut rng = SplitMix64::new(1);
        let c = pacemaker_course("W1", &path, &[3_000, 4_000], 50, 0.1, 0, &mut rng);
        assert_eq!((c.steps.len(), c.average.len(), c.record.len(), c.runs), (3, 3, 3, 50));
        assert_eq!(c.average[0], 0);
        assert!((6_500..=7_500).contains(&c.average[2]), "{:?}", c.average);
        assert!(c.record[2] <= c.average[2]);
        let tl = timeline(&path, &[1_000, 2_000], 5_000);
        assert_eq!(tl.iter().map(|(t, _)| *t).collect::<Vec<_>>(), vec![5_000, 6_000, 8_000]);
        assert!(checkpoints("W1", &tl)[2].committed);
    }
}
