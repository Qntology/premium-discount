//! Pure Coachmark Optics, Geometric Cutout Union, Guard Fence, Plane B Rail Layout (PAVA + 2-Opt),
//! and Dual-Plane Router Policy (`v2.1` cross-verified specification).
//!
//! Model-free, zero-IO, `wasm32-unknown-unknown` clean, zero site/domain literals.

use std::collections::BTreeSet;
use std::f32::consts::PI;

use premium_discount_verdict::Tier;
use serde::{Deserialize, Serialize};

use crate::region::{contrast_ratio, relative_luminance};

pub const RING_INNER_HEX: &str = "#09090b";
pub const RING_INNER_RGB: [u8; 3] = [9, 9, 11];
pub const RING_OUTER_HEX: &str = "#f4f4f5";
pub const RING_OUTER_RGB: [u8; 3] = [244, 244, 245];

/// Minimax transition luminance between `#09090b` and `#f4f4f5` (`4.25:1` floor), plus 3-regime cuts.
pub const RING_MINIMAX_LUMA: f32 = 0.17453;
pub const REGIME_D_MAX_LUMA: f32 = 0.11;
pub const REGIME_M_MAX_LUMA: f32 = 0.268;

/// Dashed ring compensation preserving >= 2.33 px effective stroke width and >= 480 px^2 perimeter area (WCAG 2.2 SC 2.4.13).
pub const DASHED_STROKE_WIDTH_PX: f32 = 3.5;
pub const DASH_ARRAY: &str = "8 4";
pub const DASH_DUTY_RATIO: f32 = 8.0 / 12.0;
pub const MIN_WCAG_FOCUS_AREA_PX2: f32 = 480.0;
pub const FORCED_COLORS_OUTLINE: &str = "2px solid transparent";

pub const DEFAULT_STAGE_PADDING_PX: f32 = 6.0;
pub const GUARD_FENCE_WIDTH_PX: f32 = 4.0;
pub const GUARD_FENCE_RADIUS_PX: f32 = 24.0;
pub const MAX_CUTOUT_HOLES: usize = 9;

/// Soft checkpoint bridge acceptance thresholds (`soft_checkpoint_bridge` + `double_center` tail residual gate).
pub const SOFT_BRIDGE_MIN_RAW: f32 = 0.78;
pub const SOFT_BRIDGE_MIN_MARGIN: f32 = 0.08;

/// Target visibility floor required before punching Plane A spotlight directly without pre-scroll/dismissal.
pub const MIN_VISIBLE_RATIO_FOR_CUTOUT: f32 = 0.35;

/// Semantic palette constants aligned with `web/desktop/style.css` & deuteranopia-safe `ΔE >= 30.7` palette.
pub const PALETTE_BASE_DARK_PREMIUM: &str = "#62d195";
pub const PALETTE_BASE_DARK_WARN: &str = "#e8b24a";
pub const PALETTE_BASE_DARK_TRAP: &str = "#f08d84";
pub const PALETTE_BASE_DARK_ACCENT: &str = "#7b93f5";

pub const PALETTE_CVD_SAFE_PREMIUM: &str = "#56ccf2";
pub const PALETTE_CVD_SAFE_WARN: &str = "#f2c94c";
pub const PALETTE_CVD_SAFE_TRAP: &str = "#eb6b56";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpticalRegime {
    RegimeD,
    RegimeM,
    RegimeL,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingOpticsSpec {
    pub regime: OpticalRegime,
    pub bg_luminance: f32,
    pub inner_px: f32,
    pub outer_px: f32,
    pub dashed_outer_px: f32,
    pub dash_array: String,
    pub rim_px: f32,
    pub rim_alpha: f32,
    pub effective_perimeter_area_px2: f32,
    pub meets_wcag_focus_area: bool,
    pub min_ring_contrast: f32,
    pub forced_colors_outline: String,
}

/// Computes `Regime-D/M/L` luminance-adapted dual rings (`#09090b` inner + `#f4f4f5` outer),
/// dashed `3.5px (8 4)` duty compensation, and WCAG 2.2 SC 2.4.13 focus perimeter area (`A_req`).
pub fn solve_ring_optics(bg_rgb: [u8; 3], target_w_px: f32, target_h_px: f32, corner_r_px: f32, dashed: bool) -> RingOpticsSpec {
    let l_bg = relative_luminance(bg_rgb);
    let (regime, inner_px, outer_px, rim_px, rim_alpha) = if l_bg <= REGIME_D_MAX_LUMA {
        (OpticalRegime::RegimeD, 1.0, 2.5, 4.0, 0.24)
    } else if l_bg <= REGIME_M_MAX_LUMA {
        (OpticalRegime::RegimeM, 2.0, 2.0, 3.0, 0.14)
    } else {
        (OpticalRegime::RegimeL, 2.5, 1.5, 0.0, 0.0)
    };
    let c_inner = contrast_ratio(bg_rgb, RING_INNER_RGB);
    let c_outer = contrast_ratio(bg_rgb, RING_OUTER_RGB);
    let min_ring_contrast = c_inner.max(c_outer);
    let effective_band_px = if dashed {
        DASHED_STROKE_WIDTH_PX * DASH_DUTY_RATIO
    } else if c_outer >= c_inner {
        outer_px
    } else {
        inner_px
    };
    let w = target_w_px.max(0.0);
    let h = target_h_px.max(0.0);
    let r = corner_r_px.clamp(0.0, w.min(h) * 0.5);
    // Outer ring perimeter (equivalent to `4h + 4w - (16 - 4pi)r` at `thickness = 2px` -> ~612.5 px^2 on 120x40 r=8).
    let base_perim = (2.0 * w + 2.0 * h - (8.0 - 2.0 * PI) * r).max(0.0);
    let area = effective_band_px * (base_perim + 2.0 * PI * (effective_band_px * 0.5));
    RingOpticsSpec {
        regime,
        bg_luminance: l_bg,
        inner_px,
        outer_px,
        dashed_outer_px: DASHED_STROKE_WIDTH_PX,
        dash_array: DASH_ARRAY.to_string(),
        rim_px,
        rim_alpha,
        effective_perimeter_area_px2: area,
        meets_wcag_focus_area: area >= MIN_WCAG_FOCUS_AREA_PX2,
        min_ring_contrast,
        forced_colors_outline: FORCED_COLORS_OUTLINE.to_string(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BadgeShape {
    StarPremium,
    CircleNeutral,
    TriangleTrap,
    ShieldCommit,
    DashedUnavailable,
}

impl BadgeShape {
    pub const fn glyph(self) -> &'static str {
        match self {
            BadgeShape::StarPremium => "★",
            BadgeShape::CircleNeutral => "●",
            BadgeShape::TriangleTrap => "▲",
            BadgeShape::ShieldCommit => "🔒",
            BadgeShape::DashedUnavailable => "×",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PaletteMode {
    BaseDark,
    CvdSafe,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BadgePresentation {
    pub shape: BadgeShape,
    pub glyph: String,
    pub color_hex: String,
    /// Saturated recommendation badges & "추천" text are suppressed whenever `confidence_sufficient == false` (`A3`).
    pub label: String,
    pub dashed_border: bool,
}

pub fn present_badge(
    tier: Tier,
    palette: PaletteMode,
    commit_guard: bool,
    unavailable: bool,
    trap: bool,
    confidence_sufficient: bool,
) -> BadgePresentation {
    if unavailable {
        return BadgePresentation {
            shape: BadgeShape::DashedUnavailable,
            glyph: BadgeShape::DashedUnavailable.glyph().into(),
            color_hex: "#9aa1b2".into(),
            label: "일시 불가".into(),
            dashed_border: true,
        };
    }
    if trap || tier == Tier::Discount {
        return BadgePresentation {
            shape: BadgeShape::TriangleTrap,
            glyph: BadgeShape::TriangleTrap.glyph().into(),
            color_hex: match palette {
                PaletteMode::BaseDark => PALETTE_BASE_DARK_TRAP,
                PaletteMode::CvdSafe => PALETTE_CVD_SAFE_TRAP,
            }
            .into(),
            label: "주의/함정".into(),
            dashed_border: true,
        };
    }
    if commit_guard {
        return BadgePresentation {
            shape: BadgeShape::ShieldCommit,
            glyph: BadgeShape::ShieldCommit.glyph().into(),
            color_hex: match palette {
                PaletteMode::BaseDark => PALETTE_BASE_DARK_WARN,
                PaletteMode::CvdSafe => PALETTE_CVD_SAFE_WARN,
            }
            .into(),
            label: "직접 확인".into(),
            dashed_border: false,
        };
    }
    if !confidence_sufficient || tier != Tier::Premium {
        return BadgePresentation {
            shape: BadgeShape::CircleNeutral,
            glyph: BadgeShape::CircleNeutral.glyph().into(),
            color_hex: "#9aa1b2".into(),
            label: if confidence_sufficient { "중립" } else { "표본 보류" }.into(),
            dashed_border: false,
        };
    }
    BadgePresentation {
        shape: BadgeShape::StarPremium,
        glyph: BadgeShape::StarPremium.glyph().into(),
        color_hex: match palette {
            PaletteMode::BaseDark => PALETTE_BASE_DARK_PREMIUM,
            PaletteMode::CvdSafe => PALETTE_CVD_SAFE_PREMIUM,
        }
        .into(),
        label: "추천".into(),
        dashed_border: false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoachSurfaceKind {
    WebShadowTopLayer,
    DesktopTransparent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceRenderPolicy {
    pub surface: CoachSurfaceKind,
    pub apply_backdrop_blur: bool,
    pub backdrop_filter_css: Option<String>,
    pub scrim_rgba: String,
    pub body_font_weight: u16,
    pub portal_into_active_dialog: bool,
    pub popover_mode: String,
    pub exclude_from_capture: bool,
    pub no_activate_dormant: bool,
}

/// Surface-aware renderer policy resolving DWM `transparent: true` desktop constraints vs `#top-layer` `<dialog>` portaling.
pub fn surface_render_policy(surface: CoachSurfaceKind, has_open_modal_dialog: bool) -> SurfaceRenderPolicy {
    match surface {
        CoachSurfaceKind::DesktopTransparent => SurfaceRenderPolicy {
            surface,
            apply_backdrop_blur: false,
            backdrop_filter_css: None,
            scrim_rgba: "rgba(6, 7, 10, 0.78)".into(),
            body_font_weight: 400,
            portal_into_active_dialog: false,
            popover_mode: "manual".into(),
            exclude_from_capture: true,
            no_activate_dormant: true,
        },
        CoachSurfaceKind::WebShadowTopLayer => SurfaceRenderPolicy {
            surface,
            apply_backdrop_blur: true,
            backdrop_filter_css: Some("blur(2px) saturate(65%)".into()),
            scrim_rgba: "rgba(9, 9, 11, 0.52)".into(),
            body_font_weight: 400,
            portal_into_active_dialog: has_open_modal_dialog,
            popover_mode: "manual".into(),
            exclude_from_capture: false,
            no_activate_dormant: false,
        },
    }
}

/// Pixel-space rectangle used by cutout clamping, rectilinear union, and Boundary HUD solvers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PxBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl PxBox {
    pub fn right(self) -> f32 {
        self.x + self.w.max(0.0)
    }

    pub fn bottom(self) -> f32 {
        self.y + self.h.max(0.0)
    }

    pub fn cx(self) -> f32 {
        self.x + self.w * 0.5
    }

    pub fn cy(self) -> f32 {
        self.y + self.h * 0.5
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuardFenceStrip {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub hatch_pattern: String,
    pub pointer_events: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClampedCutout {
    pub hole: PxBox,
    pub guard_fences: Vec<GuardFenceStrip>,
}

/// Step 1 of the Cutout Pipeline: asymmetric padding clamping against nearby `destructive_neighbors`
/// (`min(base_pad, max(0, gap - 2))` within `radius_px = 24px`) plus 4px hatched `pointer-events: auto` Guard Fence strips.
pub fn clamp_cutout_with_guard_fence(target: PxBox, destructive: &[PxBox], base_pad: f32, radius_px: f32) -> ClampedCutout {
    let mut pad_l = base_pad.max(0.0);
    let mut pad_r = base_pad.max(0.0);
    let mut pad_t = base_pad.max(0.0);
    let mut pad_b = base_pad.max(0.0);
    let mut fences = Vec::new();

    for &d in destructive {
        let overlap_y = d.bottom() > target.y - base_pad && d.y < target.bottom() + base_pad;
        let overlap_x = d.right() > target.x - base_pad && d.x < target.right() + base_pad;

        // Right neighbor within radius
        if overlap_y && d.x >= target.right() {
            let gap = d.x - target.right();
            if gap <= radius_px {
                let c = (gap - 2.0).max(0.0).min(base_pad);
                pad_r = pad_r.min(c);
                fences.push(GuardFenceStrip {
                    x: (d.x - GUARD_FENCE_WIDTH_PX).max(target.right() + pad_r),
                    y: d.y.min(target.y),
                    w: GUARD_FENCE_WIDTH_PX,
                    h: (d.bottom().max(target.bottom()) - d.y.min(target.y)).max(GUARD_FENCE_WIDTH_PX),
                    hatch_pattern: "45deg-amber-black".into(),
                    pointer_events: "auto".into(),
                });
            }
        }
        // Left neighbor within radius
        if overlap_y && target.x >= d.right() {
            let gap = target.x - d.right();
            if gap <= radius_px {
                let c = (gap - 2.0).max(0.0).min(base_pad);
                pad_l = pad_l.min(c);
                fences.push(GuardFenceStrip {
                    x: d.right(),
                    y: d.y.min(target.y),
                    w: GUARD_FENCE_WIDTH_PX,
                    h: (d.bottom().max(target.bottom()) - d.y.min(target.y)).max(GUARD_FENCE_WIDTH_PX),
                    hatch_pattern: "45deg-amber-black".into(),
                    pointer_events: "auto".into(),
                });
            }
        }
        // Bottom neighbor within radius
        if overlap_x && d.y >= target.bottom() {
            let gap = d.y - target.bottom();
            if gap <= radius_px {
                let c = (gap - 2.0).max(0.0).min(base_pad);
                pad_b = pad_b.min(c);
                fences.push(GuardFenceStrip {
                    x: d.x.min(target.x),
                    y: (d.y - GUARD_FENCE_WIDTH_PX).max(target.bottom() + pad_b),
                    w: (d.right().max(target.right()) - d.x.min(target.x)).max(GUARD_FENCE_WIDTH_PX),
                    h: GUARD_FENCE_WIDTH_PX,
                    hatch_pattern: "45deg-amber-black".into(),
                    pointer_events: "auto".into(),
                });
            }
        }
        // Top neighbor within radius
        if overlap_x && target.y >= d.bottom() {
            let gap = target.y - d.bottom();
            if gap <= radius_px {
                let c = (gap - 2.0).max(0.0).min(base_pad);
                pad_t = pad_t.min(c);
                fences.push(GuardFenceStrip {
                    x: d.x.min(target.x),
                    y: d.bottom(),
                    w: (d.right().max(target.right()) - d.x.min(target.x)).max(GUARD_FENCE_WIDTH_PX),
                    h: GUARD_FENCE_WIDTH_PX,
                    hatch_pattern: "45deg-amber-black".into(),
                    pointer_events: "auto".into(),
                });
            }
        }
    }

    ClampedCutout {
        hole: PxBox {
            x: (target.x - pad_l).max(0.0),
            y: (target.y - pad_t).max(0.0),
            w: target.w.max(0.0) + pad_l + pad_r,
            h: target.h.max(0.0) + pad_t + pad_b,
        },
        guard_fences: fences,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RectilinearUnionResult {
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub contour_count: usize,
    pub path_data: String,
    pub covered_area_px2: f32,
}

/// Step 2 of the Cutout Pipeline: Coordinate-compressed (`<= 18x18` grid for up to 9 targets)
/// Rectilinear Polygon Union generating a winding-safe `evenodd` SVG path that never re-darkens overlapping holes.
pub fn rectilinear_union_evenodd_path(viewport_w: f32, viewport_h: f32, raw_holes: &[PxBox], corner_r: f32) -> RectilinearUnionResult {
    let vw = viewport_w.max(1.0);
    let vh = viewport_h.max(1.0);
    let holes: Vec<PxBox> = raw_holes
        .iter()
        .take(MAX_CUTOUT_HOLES)
        .filter_map(|b| {
            let x0 = b.x.max(0.0).min(vw);
            let y0 = b.y.max(0.0).min(vh);
            let x1 = b.right().max(0.0).min(vw);
            let y1 = b.bottom().max(0.0).min(vh);
            (x1 > x0 && y1 > y0).then_some(PxBox { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
        })
        .collect();

    let mut path = format!("M0 0 H{vw:.2} V{vh:.2} H0 Z");
    if holes.is_empty() {
        return RectilinearUnionResult {
            grid_cols: 0,
            grid_rows: 0,
            contour_count: 0,
            path_data: path,
            covered_area_px2: 0.0,
        };
    }

    let mut xs = Vec::with_capacity(holes.len() * 2);
    let mut ys = Vec::with_capacity(holes.len() * 2);
    for h in &holes {
        xs.push(h.x);
        xs.push(h.right());
        ys.push(h.y);
        ys.push(h.bottom());
    }
    xs.sort_by(f32::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);
    ys.sort_by(f32::total_cmp);
    ys.dedup_by(|a, b| (*a - *b).abs() <= 1e-4);

    let cols = xs.len().saturating_sub(1);
    let rows = ys.len().saturating_sub(1);
    if cols == 0 || rows == 0 {
        return RectilinearUnionResult {
            grid_cols: cols,
            grid_rows: rows,
            contour_count: 0,
            path_data: path,
            covered_area_px2: 0.0,
        };
    }

    let mut inside = vec![vec![false; cols]; rows];
    let mut area = 0.0f32;
    for r in 0..rows {
        let my = (ys[r] + ys[r + 1]) * 0.5;
        let cell_h = ys[r + 1] - ys[r];
        for c in 0..cols {
            let mx = (xs[c] + xs[c + 1]) * 0.5;
            if holes.iter().any(|b| b.x <= mx && mx <= b.right() && b.y <= my && my <= b.bottom()) {
                inside[r][c] = true;
                area += (xs[c + 1] - xs[c]) * cell_h;
            }
        }
    }

    // Build directed grid boundary edges keeping filled interior on the right of each directed segment:
    // top edge of filled cell -> (+1, 0), right edge -> (0, +1), bottom edge -> (-1, 0), left edge -> (0, -1).
    let mut edges: BTreeSet<(usize, usize, usize, usize)> = BTreeSet::new();
    for r in 0..rows {
        for c in 0..cols {
            if !inside[r][c] {
                continue;
            }
            if r == 0 || !inside[r - 1][c] {
                edges.insert((c, r, c + 1, r));
            }
            if c + 1 == cols || !inside[r][c + 1] {
                edges.insert((c + 1, r, c + 1, r + 1));
            }
            if r + 1 == rows || !inside[r + 1][c] {
                edges.insert((c + 1, r + 1, c, r + 1));
            }
            if c == 0 || !inside[r][c - 1] {
                edges.insert((c, r + 1, c, r));
            }
        }
    }

    let mut contours: Vec<Vec<(usize, usize)>> = Vec::new();
    while let Some(&first) = edges.iter().next() {
        edges.remove(&first);
        let start = (first.0, first.1);
        let mut cur = (first.2, first.3);
        let mut prev_dir = (cur.0 as isize - start.0 as isize, cur.1 as isize - start.1 as isize);
        let mut ring = vec![start];
        while cur != start {
            ring.push(cur);
            // Collect unused outgoing edges from `cur` and pick sharpest right-turn / minimal ambiguous winding.
            let cands: Vec<(usize, usize, usize, usize)> = edges
                .range((cur.0, cur.1, 0, 0)..=(cur.0, cur.1, usize::MAX, usize::MAX))
                .copied()
                .collect();
            let chosen = cands
                .into_iter()
                .min_by_key(|e| {
                    let nd = (e.2 as isize - cur.0 as isize, e.3 as isize - cur.1 as isize);
                    // Prefer turning left/straight cleanly over crossing at pinch vertices.
                    let cross = prev_dir.0 * nd.1 - prev_dir.1 * nd.0;
                    if cross < 0 { 0u8 } else if nd == prev_dir { 1 } else { 2 }
                })
                .expect("closed orthogonal boundary graph");
            edges.remove(&chosen);
            prev_dir = (chosen.2 as isize - chosen.0 as isize, chosen.3 as isize - chosen.1 as isize);
            cur = (chosen.2, chosen.3);
        }
        // Simplify collinear vertices along closed ring.
        let n = ring.len();
        let mut simplified = Vec::with_capacity(n);
        for i in 0..n {
            let p = ring[(i + n - 1) % n];
            let m = ring[i];
            let q = ring[(i + 1) % n];
            let same_x = p.0 == m.0 && m.0 == q.0;
            let same_y = p.1 == m.1 && m.1 == q.1;
            if !same_x && !same_y {
                simplified.push(m);
            }
        }
        if simplified.len() >= 4 {
            contours.push(simplified);
        }
    }

    for ring in &contours {
        let pts: Vec<(f32, f32)> = ring.iter().map(|&(cx, cy)| (xs[cx], ys[cy])).collect();
        path.push(' ');
        append_rounded_polygon_path(&mut path, &pts, corner_r);
    }

    RectilinearUnionResult {
        grid_cols: cols,
        grid_rows: rows,
        contour_count: contours.len(),
        path_data: path,
        covered_area_px2: area,
    }
}

fn append_rounded_polygon_path(out: &mut String, pts: &[(f32, f32)], corner_r: f32) {
    let n = pts.len();
    if corner_r <= 0.1 {
        out.push_str(&format!("M{:.2} {:.2}", pts[0].0, pts[0].1));
        for &(x, y) in &pts[1..] {
            out.push_str(&format!(" L{x:.2} {y:.2}"));
        }
        out.push_str(" Z");
        return;
    }
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let (dx1, dy1) = (curr.0 - prev.0, curr.1 - prev.1);
        let (dx2, dy2) = (next.0 - curr.0, next.1 - curr.1);
        let len1 = dx1.hypot(dy1);
        let len2 = dx2.hypot(dy2);
        let r = corner_r.min(len1 * 0.45).min(len2 * 0.45);
        let entry = (curr.0 - dx1 / len1.max(1e-4) * r, curr.1 - dy1 / len1.max(1e-4) * r);
        let exit = (curr.0 + dx2 / len2.max(1e-4) * r, curr.1 + dy2 / len2.max(1e-4) * r);
        if i == 0 {
            out.push_str(&format!("M{:.2} {:.2}", entry.0, entry.1));
        } else {
            out.push_str(&format!(" L{:.2} {:.2}", entry.0, entry.1));
        }
        out.push_str(&format!(" Q{:.2} {:.2} {:.2} {:.2}", curr.0, curr.1, exit.0, exit.1));
    }
    out.push_str(" Z");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RailSide {
    West,
    East,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IllusionBadgeKind {
    None,
    PeekAndReturn,
    SkillPolarized,
    SelfHealedAnchor,
    RepairWarning,
    TreePixelDivergence,
}

impl IllusionBadgeKind {
    pub const fn text(self) -> &'static str {
        match self {
            IllusionBadgeKind::None => "",
            IllusionBadgeKind::PeekAndReturn => "↩ 정상 탐색 왕복",
            IllusionBadgeKind::SkillPolarized => "⚡ 숙련도 양극화 — 코치마크 우선 배치",
            IllusionBadgeKind::SelfHealedAnchor => "🩹 앵커 자가 복구됨",
            IllusionBadgeKind::RepairWarning => "⚠ 셀렉터 수리 필요",
            IllusionBadgeKind::TreePixelDivergence => "⚠ 트리-픽셀/마크업 괴리",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RailAnchor {
    pub id: usize,
    pub cx: f32,
    pub cy: f32,
    pub badge: IllusionBadgeKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RailCardPlacement {
    pub anchor_id: usize,
    pub side: RailSide,
    pub card_x: f32,
    pub card_y: f32,
    pub card_w: f32,
    pub card_h: f32,
    pub port_x: f32,
    pub port_y: f32,
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub badge_text: String,
}

/// Plane B Non-Crossing Boundary Rail Layout:
/// 1) Splits anchors across `.ov-avoid` West/East rails;
/// 2) Solves O(k) PAVA isotonic regression for minimum-displacement non-overlapping vertical slots;
/// 3) Applies O(k^2) 2-Opt port swapping to guarantee zero leader-line crossings.
pub fn solve_boundary_rails(
    anchors: &[RailAnchor],
    viewport_w: f32,
    viewport_h: f32,
    card_w: f32,
    card_h: f32,
    gap_y: f32,
    top_pad: f32,
    bottom_pad: f32,
) -> Vec<RailCardPlacement> {
    let mid_x = viewport_w * 0.5;
    let mut west = Vec::new();
    let mut east = Vec::new();
    for a in anchors.iter().take(MAX_CUTOUT_HOLES) {
        if a.cx < mid_x {
            west.push(a.clone());
        } else {
            east.push(a.clone());
        }
    }
    let mut out = Vec::new();
    solve_single_rail(&west, RailSide::West, 12.0, 12.0 + card_w, viewport_h, card_w, card_h, gap_y, top_pad, bottom_pad, &mut out);
    let east_x = (viewport_w - 12.0 - card_w).max(0.0);
    solve_single_rail(&east, RailSide::East, east_x, east_x, viewport_h, card_w, card_h, gap_y, top_pad, bottom_pad, &mut out);
    out
}

fn solve_single_rail(
    anchors: &[RailAnchor],
    side: RailSide,
    card_x: f32,
    port_x: f32,
    viewport_h: f32,
    card_w: f32,
    card_h: f32,
    gap_y: f32,
    top_pad: f32,
    bottom_pad: f32,
    out: &mut Vec<RailCardPlacement>,
) {
    if anchors.is_empty() {
        return;
    }
    let mut sorted = anchors.to_vec();
    sorted.sort_by(|a, b| a.cy.total_cmp(&b.cy).then(a.cx.total_cmp(&b.cx)));
    let pitch = card_h + gap_y;
    let max_y = (viewport_h - bottom_pad - card_h).max(top_pad);

    // PAVA isotonic regression in transformed coordinates `u_i = desired_i - i * pitch`
    // subject to `top_pad - i * pitch <= u_i` and `u_i <= max_y - i * pitch`, monotonically non-decreasing.
    struct Block {
        sum: f32,
        len: usize,
        lo_i: usize,
        hi_i: usize,
    }
    let mut blocks: Vec<Block> = Vec::with_capacity(sorted.len());
    for (i, a) in sorted.iter().enumerate() {
        let desired = (a.cy - card_h * 0.5).clamp(top_pad, max_y);
        let u = desired - (i as f32) * pitch;
        blocks.push(Block { sum: u, len: 1, lo_i: i, hi_i: i });
        while blocks.len() >= 2 {
            let n = blocks.len();
            let prev_mean = blocks[n - 2].sum / blocks[n - 2].len as f32;
            let curr_mean = blocks[n - 1].sum / blocks[n - 1].len as f32;
            if prev_mean <= curr_mean {
                break;
            }
            let b = blocks.pop().unwrap();
            let a = blocks.last_mut().unwrap();
            a.sum += b.sum;
            a.len += b.len;
            a.hi_i = b.hi_i;
        }
    }
    let mut ys = vec![0.0f32; sorted.len()];
    for b in &blocks {
        let mut u = b.sum / b.len as f32;
        let lo_u = top_pad - (b.lo_i as f32) * pitch;
        let hi_u = max_y - (b.hi_i as f32) * pitch;
        if lo_u <= hi_u {
            u = u.clamp(lo_u, hi_u);
        }
        for i in b.lo_i..=b.hi_i {
            ys[i] = (u + (i as f32) * pitch).clamp(top_pad, max_y);
        }
    }

    // `assign[slot]` holds index into `sorted` connected to vertical card slot `ys[slot]`.
    let k = sorted.len();
    let mut assign: Vec<usize> = (0..k).collect();
    for _pass in 0..(k * k).max(1) {
        let mut swapped = false;
        for i in 0..k {
            for j in (i + 1)..k {
                let ai = &sorted[assign[i]];
                let aj = &sorted[assign[j]];
                let py_i = ys[i] + card_h * 0.5;
                let py_j = ys[j] + card_h * 0.5;
                if segments_properly_intersect((ai.cx, ai.cy), (port_x, py_i), (aj.cx, aj.cy), (port_x, py_j)) {
                    assign.swap(i, j);
                    swapped = true;
                }
            }
        }
        if !swapped {
            break;
        }
    }

    for (slot, &idx) in assign.iter().enumerate() {
        let a = &sorted[idx];
        out.push(RailCardPlacement {
            anchor_id: a.id,
            side,
            card_x,
            card_y: ys[slot],
            card_w,
            card_h,
            port_x,
            port_y: ys[slot] + card_h * 0.5,
            anchor_x: a.cx,
            anchor_y: a.cy,
            badge_text: a.badge.text().into(),
        });
    }
}

pub fn count_rail_crossings(cards: &[RailCardPlacement]) -> usize {
    let mut count = 0;
    for i in 0..cards.len() {
        for j in (i + 1)..cards.len() {
            if cards[i].side == cards[j].side
                && segments_properly_intersect(
                    (cards[i].anchor_x, cards[i].anchor_y),
                    (cards[i].port_x, cards[i].port_y),
                    (cards[j].anchor_x, cards[j].anchor_y),
                    (cards[j].port_x, cards[j].port_y),
                )
            {
                count += 1;
            }
        }
    }
    count
}

fn orient(a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn segments_properly_intersect(a: (f32, f32), b: (f32, f32), c: (f32, f32), d: (f32, f32)) -> bool {
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < -1e-4) && (o3 * o4 < -1e-4)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectorHealDecision {
    pub auto_restore_plane_a: bool,
    pub plane_b_repair_warning: bool,
    pub badge: IllusionBadgeKind,
    pub raw_score: f32,
    pub margin: f32,
}

/// Enforces `soft_checkpoint_bridge` + `double_center` margin gate (`raw >= 0.78`, `margin >= 0.08`, no flat/pair confusion)
/// before permitting Plane A auto-restore. Failed checks stay isolated in Plane B as repair warnings (`A3`).
pub fn evaluate_selector_heal(raw_score: f32, margin: f32, flat_or_pair_confusion: bool) -> SelectorHealDecision {
    let valid = !flat_or_pair_confusion
        && raw_score.is_finite()
        && margin.is_finite()
        && raw_score >= SOFT_BRIDGE_MIN_RAW
        && margin >= SOFT_BRIDGE_MIN_MARGIN;
    SelectorHealDecision {
        auto_restore_plane_a: valid,
        plane_b_repair_warning: !valid,
        badge: if valid {
            IllusionBadgeKind::SelfHealedAnchor
        } else {
            IllusionBadgeKind::RepairWarning
        },
        raw_score,
        margin,
    }
}

/// Skill polarization promotion (`A5`): when high evidence cancels around `v ≈ 0` with opposing signed outcomes,
/// elevate `[⚡ 숙련도 양극화 — 코치마크 우선 배치]` rather than treating as indifferent neutral.
pub fn skill_polarization_badge(evidence: f64, value: f64, positive_ratio: f64, negative_ratio: f64) -> IllusionBadgeKind {
    if evidence >= 5.0 && value.abs() <= 0.18 && positive_ratio >= 0.30 && negative_ratio >= 0.30 {
        IllusionBadgeKind::SkillPolarized
    } else {
        IllusionBadgeKind::None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyMode {
    Clear,
    PartialRedaction,
    FullLockdown,
    IncognitoZeroLog,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoachmarkStepCard {
    pub step_index: usize,
    pub visible_ratio: f32,
    pub badge: BadgePresentation,
    pub illusion: IllusionBadgeKind,
    pub calm_compass: bool,
    pub omit_next_on_advance: bool,
    pub require_pre_scroll: bool,
    pub allow_cutout: bool,
    pub spoken_lock_hold_ms: u32,
}

/// Combines L0 privacy gate, target visibility gate (`>= 35%`), A3 low-sample suppression,
/// and 1-step Plane A vs multi-hole Plane B card limits (`<= 4` per page, `<= 10` checkpoints).
pub fn plan_coachmark_step(
    step_index: usize,
    privacy: PrivacyMode,
    visible_ratio: f32,
    tier: Tier,
    palette: PaletteMode,
    commit_guard: bool,
    unavailable: bool,
    trap: bool,
    confidence_sufficient: bool,
    advance_on: bool,
    screen_reader_active: bool,
    illusion: IllusionBadgeKind,
) -> Option<CoachmarkStepCard> {
    if matches!(privacy, PrivacyMode::FullLockdown) {
        return None;
    }
    let ratio = if visible_ratio.is_finite() { visible_ratio.clamp(0.0, 1.0) } else { 0.0 };
    let needs_scroll = ratio < MIN_VISIBLE_RATIO_FOR_CUTOUT;
    let badge = present_badge(tier, palette, commit_guard, unavailable, trap, confidence_sufficient);
    Some(CoachmarkStepCard {
        step_index,
        visible_ratio: ratio,
        badge,
        illusion,
        calm_compass: screen_reader_active,
        omit_next_on_advance: advance_on,
        require_pre_scroll: needs_scroll,
        allow_cutout: !needs_scroll,
        spoken_lock_hold_ms: if screen_reader_active { 20_000 } else { 0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optics_regimes_and_dashed_wcag_area_hold() {
        let dark = solve_ring_optics([20, 22, 28], 120.0, 40.0, 8.0, false);
        assert_eq!(dark.regime, OpticalRegime::RegimeD);
        assert_eq!((dark.inner_px, dark.outer_px, dark.rim_px), (1.0, 2.5, 4.0));
        assert!(dark.meets_wcag_focus_area);
        assert!(dark.min_ring_contrast >= 4.25);

        let mid = solve_ring_optics([120, 125, 130], 120.0, 40.0, 8.0, true);
        assert_eq!(mid.regime, OpticalRegime::RegimeM);
        assert!(mid.dashed_outer_px >= 3.5);
        assert!(mid.meets_wcag_focus_area, "area={}", mid.effective_perimeter_area_px2);

        let light = solve_ring_optics([245, 246, 250], 120.0, 40.0, 8.0, false);
        assert_eq!(light.regime, OpticalRegime::RegimeL);
        assert_eq!((light.inner_px, light.outer_px, light.rim_px), (2.5, 1.5, 0.0));
        assert!(light.min_ring_contrast >= 4.25);
    }

    #[test]
    fn asymmetric_clamp_guard_fence_and_rectilinear_union_no_redarkening() {
        let target = PxBox { x: 100.0, y: 100.0, w: 120.0, h: 40.0 };
        let delete_btn = PxBox { x: 224.0, y: 100.0, w: 80.0, h: 40.0 };
        let clamped = clamp_cutout_with_guard_fence(target, &[delete_btn], 6.0, 24.0);
        // gap = 4px -> right pad = min(6, max(0, 4 - 2)) = 2.0px
        assert!((clamped.hole.right() - 222.0).abs() < 1e-4);
        assert_eq!(clamped.guard_fences.len(), 1);
        assert_eq!(clamped.guard_fences[0].pointer_events, "auto");

        // Three mutually overlapping holes must produce a single outer contour (never re-darkened by evenodd 1+1+1=3).
        let overlap = [
            PxBox { x: 100.0, y: 100.0, w: 80.0, h: 60.0 },
            PxBox { x: 140.0, y: 120.0, w: 80.0, h: 60.0 },
            PxBox { x: 120.0, y: 110.0, w: 70.0, h: 55.0 },
        ];
        let u = rectilinear_union_evenodd_path(1440.0, 900.0, &overlap, 0.0);
        assert_eq!(u.contour_count, 1);
        assert!(u.covered_area_px2 > 80.0 * 60.0 && u.covered_area_px2 < 10_000.0);
        assert!(u.path_data.starts_with("M0 0 H1440.00 V900.00 H0 Z "));
    }

    #[test]
    fn plane_b_pava_and_2opt_eliminate_all_crossings() {
        let anchors: Vec<RailAnchor> = (0..9)
            .map(|i| RailAnchor {
                id: i + 1,
                cx: if i % 2 == 0 { 120.0 + ((i * 73) % 190) as f32 } else { 980.0 + ((i * 59) % 210) as f32 },
                cy: 200.0 + (i as f32) * 18.0,
                badge: IllusionBadgeKind::PeekAndReturn,
            })
            .collect();
        let placed = solve_boundary_rails(&anchors, 1440.0, 900.0, 240.0, 68.0, 10.0, 58.0, 16.0);
        assert_eq!(placed.len(), 9);
        assert_eq!(count_rail_crossings(&placed), 0);
    }

    #[test]
    fn self_heal_margin_gate_low_sample_and_polarization() {
        // Doc 2 raw=0.60 must NOT auto-restore Plane A; must go to Plane B repair warning.
        let low = evaluate_selector_heal(0.60, 0.12, false);
        assert!(!low.auto_restore_plane_a && low.plane_b_repair_warning);
        let flat = evaluate_selector_heal(0.84, 0.02, true);
        assert!(!flat.auto_restore_plane_a && flat.plane_b_repair_warning);
        let good = evaluate_selector_heal(0.83, 0.11, false);
        assert!(good.auto_restore_plane_a && !good.plane_b_repair_warning);

        // Low-sample suppression (A3): never show "추천" or StarPremium when confidence is insufficient.
        let withheld = present_badge(Tier::Premium, PaletteMode::CvdSafe, false, false, false, false);
        assert_eq!(withheld.shape, BadgeShape::CircleNeutral);
        assert_ne!(withheld.label, "추천");

        // Skill polarization (A5)
        assert_eq!(skill_polarization_badge(12.0, 0.04, 0.45, 0.45), IllusionBadgeKind::SkillPolarized);
    }
}
