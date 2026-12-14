//! 제자리로 돌아가기 (Auto-Dock): 끌어 둔 창을 지금 자리에서 제자리([`crate::dock_position`], 작업 영역 오른쪽 아래)로
//! 0.45초 동안 옮긴다. 처음에 빠르고 끝에서 느려지는 cubic ease-out 이다.
//!
//! 부르는 쪽이 타이머(프레임)마다 지난 시간으로 [`dock_step`] 을 불러 나온 위치로 창을 옮기고, `done` 이면 멈춘다.
//! 위치는 물리 픽셀이다.
//!
//! [`dock_clear_of`] 는 제자리가 캐럿 · 확대 중인 곳을 가리면 그것을 비켜 선 다른 모서리를 고른다 (고배율 확대 · 편집 중).

use crate::stage::{dock_position, js_round, place_window, saturate, Anchor, Position, Size, WorkArea, DOCK_MARGIN};
use crate::surface::PxRect;
use std::time::Duration;

/// 돌아가는 데 걸리는 시간.
pub const DOCK_DURATION: Duration = Duration::from_millis(450);

/// cubic ease-out: `1 - (1 - t)^3`. `t` 는 0 ~ 1 로 자르고, NaN 은 0 으로 본다.
pub fn ease_out_cubic(t: f64) -> f64 {
    if t.is_nan() || t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let u = 1.0 - t;
    1.0 - u * u * u
}

/// `elapsed` 만큼 지났을 때의 위치와 끝났는지. 끝나면(또는 `duration` 이 0 이면) 정확히 `to` 를 준다.
/// 가운데 위치는 [`ease_out_cubic`] 으로 섞어 가장 가까운 정수로 반올림한다.
pub fn dock_step(
    from: Position,
    to: Position,
    elapsed: Duration,
    duration: Duration,
) -> (Position, bool) {
    if elapsed >= duration {
        return (to, true);
    }
    let k = ease_out_cubic(elapsed.as_secs_f64() / duration.as_secs_f64());
    let mix = |a: i32, b: i32| (a as f64 + (b as f64 - a as f64) * k).round() as i32;
    (Position::new(mix(from.x, to.x), mix(from.y, to.y)), false)
}

/// 가리면 안 되는 곳(캐럿 줄 · 고치는 칸 · 확대기가 따라가는 곳, 물리 픽셀)을 비켜 선 제자리. 작업 영역의 네 모서리에
/// [`DOCK_MARGIN`] 을 두고 놓아 보고, 피할 곳과 겹친 넓이의 합이 가장 작은 모서리를 고른다. 같으면 오른쪽 아래 → 왼쪽 아래 →
/// 오른쪽 위 → 왼쪽 위 순서다. 피할 곳이 없거나 제자리와 겹치지 않으면 [`crate::dock_position`] 과 같다.
/// 크기는 논리, 작업 영역 · 결과는 물리 픽셀이고 [`place_window`] 와 같은 반올림 · 자르기를 쓴다
pub fn dock_clear_of(size: Size, area: WorkArea, scale: f64, avoid: &[PxRect]) -> Position {
    let s = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let w = js_round(size.width as f64 * s) as i64;
    let h = js_round(size.height as f64 * s) as i64;
    let m = js_round(DOCK_MARGIN as f64 * s) as i64;
    let (ax, ay) = (area.x as i64, area.y as i64);
    let (far_x, far_y) = (ax + area.width as i64, ay + area.height as i64);
    let corner = |right: i64, bottom: i64| Anchor { right: saturate(right), bottom: saturate(bottom) };
    let corners = [
        corner(far_x - m, far_y - m),
        corner(ax + m + w, far_y - m),
        corner(far_x - m, ay + m + h),
        corner(ax + m + w, ay + m + h),
    ];
    let covered = |p: &Position| -> i64 {
        let overlay = PxRect::new(p.x, p.y, saturate(p.x as i64 + w), saturate(p.y as i64 + h));
        avoid.iter().filter_map(|a| overlay.intersect(*a)).map(PxRect::area).sum()
    };
    corners
        .into_iter()
        .map(|a| place_window(size, area, scale, Some(a), DOCK_MARGIN))
        .min_by_key(covered)
        .unwrap_or_else(|| dock_position(size, area, scale))
}

/// 갈림길 카드·스포트라이트 컷아웃이 대상과 겹쳐도 되는 최대 IoU (BN-D03 / BDW-13).
pub const FORK_CARD_MAX_IOU: f64 = 0.05;
/// 400% 확대 뷰포트(480×270)에서도 5% 이하로 들어가는 축소 알약 (220×28).
pub const COMPACT_MICRO_PILL: Size = Size::new(220, 28);

/// 카드 면적이 뷰포트의 5%를 넘으면 CompactMicroPill 로 축소해야 한다.
pub fn compact_micro_pill_needed(card: Size, viewport: Size) -> bool {
    let viewport_area = viewport.width as u64 * viewport.height as u64;
    if viewport_area == 0 {
        return false;
    }
    let card_area = card.width as u64 * card.height as u64;
    card_area as f64 / viewport_area as f64 > FORK_CARD_MAX_IOU
}

/// `overlay` 와 피할 사각형들 사이의 최대 IoU. 피할 곳이 없으면 0.
pub fn max_overlay_iou(overlay: PxRect, avoid: &[PxRect]) -> f64 {
    avoid
        .iter()
        .filter_map(|a| {
            let inter = overlay.intersect(*a)?;
            let union = overlay.area() + a.area() - inter.area();
            (union > 0).then_some(inter.area() as f64 / union as f64)
        })
        .fold(0.0, f64::max)
}

/// 갈림길 ForkCard 전용 6-앵커 회피 도킹: BR → TR → BL → TL → MR(우측 중앙) → ML(좌측 중앙).
///
/// 각 앵커를 작업 영역 안에 놓고(`clip_px == 0`), 피할 대상과의 최대 IoU 가 [`FORK_CARD_MAX_IOU`] 이하인
/// 첫 앵커를 고른다. 없으면 잘림이 없고 IoU 가 가장 작은 앵커를 고른다. 크기·여백은 논리, 좌표는 물리 픽셀이다.
pub fn dock_clear_of_six(size: Size, area: WorkArea, scale: f64, avoid: &[PxRect]) -> Position {
    let s = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    let w = js_round(size.width as f64 * s) as i64;
    let h = js_round(size.height as f64 * s) as i64;
    let m = js_round(DOCK_MARGIN as f64 * s) as i64;
    let (ax, ay) = (area.x as i64, area.y as i64);
    let (far_x, far_y) = (ax + area.width as i64, ay + area.height as i64);
    let mid_bottom = ay + area.height as i64 / 2 + h / 2;
    let corner = |right: i64, bottom: i64| Anchor { right: saturate(right), bottom: saturate(bottom) };
    let anchors = [
        corner(far_x - m, far_y - m),         // BR
        corner(far_x - m, ay + m + h),        // TR
        corner(ax + m + w, far_y - m),        // BL
        corner(ax + m + w, ay + m + h),       // TL
        corner(far_x - m, mid_bottom),        // MR
        corner(ax + m + w, mid_bottom),       // ML
    ];
    let mut best: Option<(Position, f64)> = None;
    for anchor in anchors {
        let p = place_window(size, area, scale, Some(anchor), DOCK_MARGIN);
        let rect = PxRect::new(p.x, p.y, saturate(p.x as i64 + w), saturate(p.y as i64 + h));
        let clip = (rect.left < area.x)
            || (rect.top < area.y)
            || (rect.right as i64 > area.x as i64 + area.width as i64)
            || (rect.bottom as i64 > area.y as i64 + area.height as i64);
        let iou = max_overlay_iou(rect, avoid);
        if !clip && iou <= FORK_CARD_MAX_IOU {
            return p;
        }
        let better = match best {
            None => true,
            Some((_, best_iou)) => !clip && iou < best_iou,
        };
        if better {
            best = Some((p, iou));
        }
    }
    best.map(|(p, _)| p).unwrap_or_else(|| dock_position(size, area, scale))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HD: WorkArea = WorkArea { x: 0, y: 0, width: 1920, height: 1040 };

    fn rect_of(p: Position, size: Size, scale: f64) -> PxRect {
        let (w, h) = ((size.width as f64 * scale).round() as i32, (size.height as f64 * scale).round() as i32);
        PxRect::new(p.x, p.y, p.x + w, p.y + h)
    }

    #[test]
    fn the_dock_steps_aside_from_the_caret_it_would_cover() {
        let pill = Size::new(360, 56);
        assert_eq!(dock_clear_of(pill, HD, 1.5, &[]), dock_position(pill, HD, 1.5), "nothing to avoid: the usual dock");
        let home = rect_of(dock_position(pill, HD, 1.5), pill, 1.5);
        // the caret line under the usual (bottom-right) dock: bottom-left
        let caret = PxRect::new(1500, 950, 1880, 990);
        assert!(home.intersects(caret));
        let p = dock_clear_of(pill, HD, 1.5, &[caret]);
        assert!(!rect_of(p, pill, 1.5).intersects(caret), "{p:?}");
        assert_eq!(p, Position::new(24, 1040 - 24 - 84));
        // both bottom corners busy (a wide edited row): top-right
        let row = PxRect::new(0, 940, 1920, 1000);
        let p = dock_clear_of(pill, HD, 1.5, &[row]);
        assert_eq!(p, Position::new(1920 - 24 - 540, 24));
        // everything busy: the least covered corner, and it stays inside the work area
        let left_column = PxRect::new(0, 0, 700, 1040);
        let p = dock_clear_of(pill, HD, 1.5, &[row, left_column, PxRect::new(1300, 0, 1920, 200)]);
        let r = rect_of(p, pill, 1.5);
        assert!(r.left >= 0 && r.top >= 0 && r.right <= 1920 && r.bottom <= 1040, "{r:?}");
        // a left monitor at negative coordinates, 250 %
        let left = WorkArea { x: -2560, y: 0, width: 2560, height: 1400 };
        let caret = PxRect::new(-1100, 1250, -10, 1330);
        let p = dock_clear_of(pill, left, 2.5, &[caret]);
        let r = rect_of(p, pill, 2.5);
        assert!(!r.intersects(caret) && r.left >= -2560 && r.right <= 0, "{r:?}");
    }

    #[test]
    fn ease_endpoints_and_shape() {
        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert_eq!(ease_out_cubic(0.5), 0.875);
        assert_eq!(ease_out_cubic(-1.0), 0.0);
        assert_eq!(ease_out_cubic(3.0), 1.0);
        assert_eq!(ease_out_cubic(f64::NAN), 0.0);
        // 처음에 빠르다: 시간의 절반이 지나기 전에 거리의 절반을 넘는다
        assert!(ease_out_cubic(0.25) > 0.5);
        let mut last = 0.0;
        for i in 1..=100 {
            let v = ease_out_cubic(i as f64 / 100.0);
            assert!(v > last, "늘 앞으로만 간다");
            last = v;
        }
    }

    #[test]
    fn steps_from_current_to_dock() {
        let from = Position::new(600, 20);
        let to = Position::new(1544, 968);
        assert_eq!(DOCK_DURATION, Duration::from_millis(450));
        assert_eq!(
            dock_step(from, to, Duration::ZERO, DOCK_DURATION),
            (from, false)
        );
        // 절반 시간: 거리의 87.5%
        let (mid, done) = dock_step(from, to, Duration::from_millis(225), DOCK_DURATION);
        assert!(!done);
        assert_eq!(mid, Position::new(600 + 826, 20 + 830)); // 944 * 0.875 = 826, 948 * 0.875 = 829.5 → 830
        assert_eq!(
            dock_step(from, to, DOCK_DURATION, DOCK_DURATION),
            (to, true)
        );
        assert_eq!(
            dock_step(from, to, Duration::from_secs(5), DOCK_DURATION),
            (to, true)
        );
    }

    #[test]
    fn steps_toward_negative_and_never_overshoot() {
        let from = Position::new(-100, 900);
        let to = Position::new(-2256, 466);
        let mut last = from;
        for ms in (0..=450).step_by(15) {
            let (p, done) = dock_step(from, to, Duration::from_millis(ms), DOCK_DURATION);
            assert!(p.x <= last.x && p.x >= to.x, "{ms}ms: {p:?}");
            assert!(p.y <= last.y && p.y >= to.y, "{ms}ms: {p:?}");
            assert_eq!(done, ms == 450);
            last = p;
        }
        assert_eq!(last, to);
    }

    #[test]
    fn zero_duration_jumps() {
        let to = Position::new(5, 6);
        assert_eq!(
            dock_step(Position::new(0, 0), to, Duration::ZERO, Duration::ZERO),
            (to, true)
        );
    }

    #[test]
    fn fork_card_six_anchor_docking_avoids_target_and_stays_in_work_area() {
        let card = Size::new(360, 260);
        // 오른쪽 아래 타깃: 기본 BR 을 피해 TR 로 간다
        let target = PxRect::new(1500, 760, 1880, 1000);
        let p = dock_clear_of_six(card, HD, 1.0, &[target]);
        let r = rect_of(p, card, 1.0);
        assert!(max_overlay_iou(r, &[target]) <= FORK_CARD_MAX_IOU, "{r:?}");
        assert!(r.left >= 0 && r.top >= 0 && r.right <= 1920 && r.bottom <= 1040, "{r:?}");

        // 오른쪽 두 모서리와 우측 중앙을 모두 막으면 왼쪽 앵커로 간다
        let right_wall = PxRect::new(1400, 0, 1920, 1040);
        let p = dock_clear_of_six(card, HD, 1.0, &[right_wall]);
        let r = rect_of(p, card, 1.0);
        assert!(max_overlay_iou(r, &[right_wall]) <= FORK_CARD_MAX_IOU, "{r:?}");
        assert!(r.right <= 1400, "{r:?}");

        // 음수 좌표 보조 모니터에서도 잘리지 않는다
        let left = WorkArea { x: -1920, y: 200, width: 1920, height: 1080 };
        let target = PxRect::new(-500, 900, -40, 1240);
        let p = dock_clear_of_six(card, left, 1.0, &[target]);
        let r = rect_of(p, card, 1.0);
        assert!(r.left >= -1920 && r.right <= 0 && r.top >= 200 && r.bottom <= 1280, "{r:?}");
        assert!(max_overlay_iou(r, &[target]) <= FORK_CARD_MAX_IOU, "{r:?}");
    }

    #[test]
    fn compact_micro_pill_fits_400_percent_viewport() {
        let viewport = Size::new(480, 270);
        assert!(compact_micro_pill_needed(Size::new(360, 260), viewport));
        assert!(compact_micro_pill_needed(Size::new(380, 240), viewport));
        assert!(!compact_micro_pill_needed(COMPACT_MICRO_PILL, viewport));
        assert!(!compact_micro_pill_needed(Size::new(360, 260), Size::new(1920, 1080)));
    }
}
