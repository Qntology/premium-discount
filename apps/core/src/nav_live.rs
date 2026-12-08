//! Live accessibility navigation & privacy bridge connecting `lv-screen`,
//! `premium-discount-window`, and `premium-discount-nav`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use lv_core::siglip2::EpochWatch;
use lv_planar::screen_bridge::zeroize_perspective_quad_rgb;
use lv_screen::naflex::{image_size_for_max_patches, redact_rgb_for_naflex, Preprocess};
use lv_screen::{PerforationPolicy, ScreenConfig};
use lv_screen::sensor::{extract_rois, LogLumSensor, PurgableSensor};
use lv_screen::ScreenGeometry;
use lv_spatial::frame::Rgb;
use premium_discount_nav::{
    evaluate_privacy, listening_adjusted_ms_with_pace, merge, DigitalOverloadTracker, FrameContext, Numbered,
    PrivacyProbeInput, PrivacyShield, Rect, Region, Role, Source, SpeechPaceProfile, StickyConfig, StickyNumberer, MERGE_IOU,
};
use premium_discount_verdict::Tier;
use premium_discount_window::identify::VisibleWindowEntry;
use premium_discount_window::surface::{assess_surfaces, plan_foreign_sensitive_scrim, ForeignSensitiveScrimPlan, PxRect};

#[derive(Debug, Clone)]
pub struct NavFrameOutcome {
    pub shield: PrivacyShield,
    pub record: bool,
    pub numbered: Vec<Numbered>,
    pub masked_patches: Vec<u32>,
    pub event_roi_count: usize,
    /// NaFlex patch cells the event ROIs cover (sorted, unique, none of `masked_patches`): `PassGuard::event_roi_cells`
    /// for the next vision pass, so a changed small target is read in the first perforated pass
    pub event_roi_cells: Vec<u32>,
    /// Count of stationary small busy/spinner ROIs suppressed so they receive 0 badge numbers.
    pub suppressed_spinner_rois: usize,
    /// Action plan for opaque local scrim + urgent `FactsOnly` warning when a foreign sensitive window triggers lockdown.
    pub foreign_scrim: Option<ForeignSensitiveScrimPlan>,
}

/// Emitted when keyboard caret focus moves outside the active magnifier viewport (`PD-LV-03`).
#[derive(Debug, Clone, PartialEq)]
pub struct MagnifierCaretNotice {
    pub caret_x: f32,
    pub caret_y: f32,
    pub message: String,
}

/// Checks whether normalized `(caret_x, caret_y)` lies outside `viewport` (`[x, x+w] x [y, y+h]`).
pub fn check_magnifier_caret_viewport(
    viewport: Rect,
    caret_x: f32,
    caret_y: f32,
) -> Option<MagnifierCaretNotice> {
    if !caret_x.is_finite() || !caret_y.is_finite() {
        return None;
    }
    let in_x = caret_x >= viewport.x && caret_x <= viewport.x + viewport.w;
    let in_y = caret_y >= viewport.y && caret_y <= viewport.y + viewport.h;
    if in_x && in_y {
        None
    } else {
        Some(MagnifierCaretNotice {
            caret_x,
            caret_y,
            message: format!("확대기 보기 영역 밖으로 캐럿이 이동했습니다 ({caret_x:.2}, {caret_y:.2})"),
        })
    }
}

/// How the vision pass reads a screen: the first frame of a screen runs the full pass (the NavMap's labels and anchors
/// baseline), later frames of the same screen `PerforationPolicy::Auto` (on a CPU tower a checkerboard first pass
/// united with the forced cells and one budgeted round, on a GPU the full pass). A new screen key starts over.
#[derive(Debug, Clone, Default)]
pub struct LiveNavPassPlanner {
    last_screen_key: Option<String>,
}

impl LiveNavPassPlanner {
    pub fn plan_screen_cfg(&mut self, screen_key: &str, max_patches: usize) -> ScreenConfig {
        let first_frame = self.last_screen_key.as_deref() != Some(screen_key);
        if first_frame {
            self.last_screen_key = Some(screen_key.to_string());
        }
        ScreenConfig {
            max_patches,
            perforation: if first_frame { PerforationPolicy::Off } else { PerforationPolicy::Auto },
            ..ScreenConfig::default()
        }
    }
}

/// The NaFlex patch cells (`grid_w × grid_h` of a `w × h` frame under `max_patches`) a normalised rect touches
fn rect_cells(rect: &Rect, w: usize, h: usize, max_patches: usize) -> Vec<u32> {
    let patch = lv_core::siglip2::PATCH;
    let (th, tw) = image_size_for_max_patches(h, w, patch, max_patches);
    let (gw, gh) = (tw / patch, th / patch);
    let span = |a: f32, len: f32, n: usize| -> (usize, usize) {
        let lo = ((a * n as f32).floor().max(0.0) as usize).min(n);
        let hi = (((a + len) * n as f32).ceil().max(0.0) as usize).min(n);
        (lo, hi.max(lo))
    };
    let ((c0, c1), (r0, r1)) = (span(rect.x, rect.w, gw), span(rect.y, rect.h, gh));
    (r0..r1).flat_map(|r| (c0..c1).map(move |c| (r * gw + c) as u32)).collect()
}

#[derive(Debug, Clone, Copy)]
struct SpinnerRoiSlot {
    cx: f32,
    cy: f32,
    hits: u32,
    seen: bool,
}

pub struct LiveNavFrameRouter {
    sensor: LogLumSensor,
    numberer: StickyNumberer,
    privacy_epoch: Arc<AtomicU64>,
    width: usize,
    height: usize,
    max_patches: usize,
    spinner_slots: Vec<SpinnerRoiSlot>,
    pace_profile: SpeechPaceProfile,
    overload_tracker: DigitalOverloadTracker,
}

impl LiveNavFrameRouter {
    pub fn new(width: usize, height: usize, threshold: f32, max_patches: usize) -> Self {
        Self {
            sensor: LogLumSensor::new(width.max(1), height.max(1), threshold),
            numberer: StickyNumberer::new(StickyConfig::default()),
            privacy_epoch: Arc::new(AtomicU64::new(0)),
            width: width.max(1),
            height: height.max(1),
            max_patches: max_patches.max(1),
            spinner_slots: Vec::new(),
            pace_profile: SpeechPaceProfile::default(),
            overload_tracker: DigitalOverloadTracker::default(),
        }
    }

    pub fn set_speech_pace(&mut self, pace: SpeechPaceProfile) {
        self.pace_profile = pace;
    }

    pub fn listening_adjusted_ms(&self, elapsed_ms: u64, spoken_chars: usize) -> u64 {
        listening_adjusted_ms_with_pace(elapsed_ms, spoken_chars, self.pace_profile)
    }

    pub fn record_cancel_loop_step(&mut self, folded_cancel_loop: bool) -> bool {
        self.overload_tracker.record_step(folded_cancel_loop)
    }
}

fn is_stationary_spinner_rect(slots: &mut Vec<SpinnerRoiSlot>, rect: &Rect) -> bool {
    if rect.w > 0.08 || rect.h > 0.08 {
        return false;
    }
    let (cx, cy) = (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5);
    if let Some(slot) = slots
        .iter_mut()
        .find(|s| (s.cx - cx).abs() <= 0.03 && (s.cy - cy).abs() <= 0.03)
    {
        slot.hits = slot.hits.saturating_add(1);
        slot.cx = cx;
        slot.cy = cy;
        slot.seen = true;
        slot.hits >= 3
    } else {
        slots.push(SpinnerRoiSlot { cx, cy, hits: 1, seen: true });
        false
    }
}

impl LiveNavFrameRouter {

    pub fn privacy_epoch(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.privacy_epoch)
    }

    pub fn is_sensor_primed(&self) -> bool {
        self.sensor.is_primed()
    }

    /// Zeroizes a tilted 3D perspective display quadrilateral inside `rgb_mut` via `lv_planar::screen_bridge`,
    /// increments `privacy_epoch`, and purges sensor residue (`PD-LV-03`).
    pub fn redact_tilted_3d_quad(
        &mut self,
        rgb_mut: &mut [u8],
        corners_px: &[[f32; 2]; 4],
        margin_px: f32,
    ) -> usize {
        let needed = self.width * self.height * 3;
        if rgb_mut.len() < needed || needed == 0 {
            return 0;
        }
        let mut frame = Rgb::new(self.width as u32, self.height as u32, rgb_mut[..needed].to_vec());
        let zeroed = zeroize_perspective_quad_rgb(&mut frame, corners_px, margin_px);
        rgb_mut[..needed].copy_from_slice(&frame.data);
        if zeroed > 0 {
            self.privacy_epoch.fetch_add(1, Ordering::Release);
            self.sensor.purge_privacy_residue();
            self.spinner_slots.clear();
            self.numberer.reset();
        }
        zeroed
    }

    /// Processes a capture frame with OS window signals and tree/vision candidates:
    /// - Enforces `FullLockdown` immediately (increments privacy epoch, zeroizes `LogLumSensor`, resets tracks, `record = false`).
    /// - Enforces `PartialRedaction` via `lv_screen::naflex::redact_rgb_for_naflex`.
    /// - Merges & numbers surviving candidates while pinning `ctx.priority_anchor` within slots 1..=9.
    pub fn process_frame(
        &mut self,
        bgra: &[u8],
        rgb_mut: &mut [u8],
        windows: &[VisibleWindowEntry],
        capture_rect: PxRect,
        tree_candidates: Vec<Region>,
        vision_candidates: Vec<Region>,
        vision_privacy_hit: bool,
        tiers: &HashMap<String, Tier>,
        ctx: &FrameContext,
    ) -> NavFrameOutcome {
        let surface = assess_surfaces(windows, capture_rect);
        let os_lock_hit = surface.full_lockdown();
        let mut os_rects: Vec<Rect> = surface
            .redact_zones
            .iter()
            .filter_map(|&(x, y, w, h)| Rect::new(x, y, w, h))
            .collect();
        os_rects.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));

        let mut all_candidates = tree_candidates;
        let mut event_roi_count = 0usize;
        let mut suppressed_spinner_rois = 0usize;
        let mut event_rects: Vec<Rect> = Vec::new();
        let epoch_watch = EpochWatch::capture(&self.privacy_epoch);

        if !os_lock_hit {
            for slot in &mut self.spinner_slots {
                slot.seen = false;
            }
            let stats = self.sensor.process_bgra(bgra);
            let screen = ScreenGeometry::new(self.width as u32, self.height as u32);
            let rois = extract_rois(&stats, &screen, 4);
            for roi in rois {
                let x = (roi.bbox.x0 / self.width as f32).clamp(0.0, 1.0);
                let y = (roi.bbox.y0 / self.height as f32).clamp(0.0, 1.0);
                let rw = ((roi.bbox.x1 - roi.bbox.x0) / self.width as f32).clamp(0.0, 1.0 - x);
                let rh = ((roi.bbox.y1 - roi.bbox.y0) / self.height as f32).clamp(0.0, 1.0 - y);
                if let Some(rect) = Rect::new(x, y, rw, rh) {
                    if is_stationary_spinner_rect(&mut self.spinner_slots, &rect) {
                        suppressed_spinner_rois += 1;
                        continue;
                    }
                    let idx = event_roi_count;
                    event_roi_count += 1;
                    event_rects.push(rect);
                    all_candidates.push(Region {
                        anchor: format!("event-roi:{idx}"),
                        role: Role::Other,
                        name: String::new(),
                        rect,
                        source: Source::Event,
                        score: 1.0,
                        changed: true,
                        sensitive: false,
                    });
                }
            }
            self.spinner_slots.retain(|s| s.seen);
            if epoch_watch.is_current() {
                all_candidates.extend(vision_candidates);
            }
        }

        let probe = PrivacyProbeInput {
            regions: &all_candidates,
            os_capture_protected: os_lock_hit
                && surface
                    .lockdown()
                    .is_some_and(|h| matches!(h.signal, premium_discount_window::surface::SurfaceSignal::CaptureProtected)),
            os_overlay_payment_detected: os_lock_hit
                && surface
                    .lockdown()
                    .is_some_and(|h| !matches!(h.signal, premium_discount_window::surface::SurfaceSignal::CaptureProtected)),
            os_notification_zones: &os_rects,
            vision_privacy_hit,
            seed_phrase_detected: false,
            auth_or_payment_context: false,
        };
        let shield = evaluate_privacy(&probe);
        let record = shield.record();

        let mut masked_patches = Vec::new();
        let mut foreign_scrim = None;
        let filtered = match &shield {
            PrivacyShield::FullLockdown(_) => {
                self.privacy_epoch.fetch_add(1, Ordering::Release);
                self.sensor.purge_privacy_residue();
                self.spinner_slots.clear();
                self.numberer.reset();
                event_roi_count = 0;
                if os_lock_hit {
                    foreign_scrim = Some(plan_foreign_sensitive_scrim(&surface, capture_rect));
                }
                shield.redact(all_candidates)
            }
            PrivacyShield::PartialRedaction { zones } => {
                let tuples: Vec<(f32, f32, f32, f32)> =
                    zones.iter().map(|r| (r.x, r.y, r.w, r.h)).collect();
                masked_patches = redact_rgb_for_naflex(
                    rgb_mut,
                    self.width,
                    self.height,
                    &tuples,
                    self.max_patches,
                    &Preprocess::RAON_VE,
                );
                // the numbers of the candidates under the toast wait for it to go (no newcomer takes them)
                self.numberer.redact_holding(&shield, all_candidates, ctx)
            }
            PrivacyShield::Clear => all_candidates,
        };

        let merged = merge(filtered, MERGE_IOU);
        let (numbered, _) = self.numberer.update(merged, tiers, MERGE_IOU, ctx);

        // the changed spots, as patch cells for the next pass (never a masked one; nothing while locked)
        let mut event_roi_cells: Vec<u32> = if event_roi_count == 0 {
            Vec::new()
        } else {
            event_rects
                .iter()
                .flat_map(|r| rect_cells(r, self.width, self.height, self.max_patches))
                .filter(|c| masked_patches.binary_search(c).is_err())
                .collect()
        };
        event_roi_cells.sort_unstable();
        event_roi_cells.dedup();

        NavFrameOutcome {
            shield,
            record,
            numbered,
            masked_patches,
            event_roi_count,
            event_roi_cells,
            suppressed_spinner_rois,
            foreign_scrim,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_nav::PrivacyTrigger;
    use premium_discount_window::identify::WindowInfo;
    use premium_discount_window::surface::WDA_EXCLUDEFROMCAPTURE;

    fn region(anchor: &str, role: Role, name: &str, r: (f32, f32, f32, f32), source: Source) -> Region {
        Region {
            anchor: anchor.into(),
            role,
            name: name.into(),
            rect: Rect::new(r.0, r.1, r.2, r.3).unwrap(),
            source,
            score: 1.0,
            changed: false,
            sensitive: false,
        }
    }

    #[test]
    fn the_first_frame_of_a_screen_reads_in_full_and_later_frames_in_auto() {
        let mut planner = LiveNavPassPlanner::default();
        let seq: Vec<PerforationPolicy> = ["shop/cart", "shop/cart", "shop/cart", "shop/pay", "shop/pay"]
            .iter()
            .map(|k| planner.plan_screen_cfg(k, 256).perforation)
            .collect();
        use PerforationPolicy::{Auto, Off};
        assert_eq!(seq, vec![Off, Auto, Auto, Off, Auto]);
        assert_eq!(planner.plan_screen_cfg("shop/pay", 128).max_patches, 128);
    }

    #[test]
    fn event_roi_cells_cover_the_rect_on_the_patch_grid() {
        // 128 × 96 under 64 patches -> 9 × 7 grid (the NaFlex binary search)
        let (th, tw) = image_size_for_max_patches(96, 128, lv_core::siglip2::PATCH, 64);
        let gw = (tw / lv_core::siglip2::PATCH) as u32;
        let cells = rect_cells(&Rect::new(0.0, 0.0, 0.01, 0.01).unwrap(), 128, 96, 64);
        assert_eq!(cells, vec![0], "a corner speck is the first cell");
        let all = rect_cells(&Rect::new(0.0, 0.0, 1.0, 1.0).unwrap(), 128, 96, 64);
        assert_eq!(all.len() as u32, gw * (th / lv_core::siglip2::PATCH) as u32);
        let right = rect_cells(&Rect::new(0.99, 0.5, 0.01, 0.01).unwrap(), 128, 96, 64);
        assert!(right.iter().all(|c| c % gw == gw - 1), "{right:?}");
    }

    #[test]
    fn live_nav_enforces_lockdown_zeroize_toast_redaction_and_priority_slot() {
        let (w, h) = (128usize, 96usize);
        let mut router = LiveNavFrameRouter::new(w, h, 0.25, 64);
        let bgra = vec![160u8; w * h * 4];
        let mut rgb = vec![160u8; w * h * 3];
        let cap = PxRect::new(0, 0, w as i32, h as i32);

        // Build >9 tree candidates with priority anchor at the end
        let mut tree = Vec::new();
        for i in 0..10 {
            tree.push(region(
                &format!("btn:{i}"),
                Role::Button,
                &format!("item-{i}"),
                (0.05 + (i % 5) as f32 * 0.16, 0.10 + (i / 5) as f32 * 0.25, 0.12, 0.08),
                Source::Tree,
            ));
        }
        let vision = vec![region("vis:1", Role::Button, "", (0.10, 0.70, 0.15, 0.12), Source::Vision)];
        let ctx = FrameContext {
            screen_key: Some("shop/cart".into()),
            now_ms: 1000,
            scrolled: false,
            locked_numbers: 0,
            priority_anchor: Some("btn:9".into()),
        };
        let out = router.process_frame(&bgra, &mut rgb, &[], cap, tree.clone(), vision.clone(), false, &HashMap::new(), &ctx);
        assert!(out.record);
        assert!(router.is_sensor_primed());
        assert!(out.numbered.iter().any(|n| n.region.anchor == "btn:9" && n.number.is_some()));

        // PartialRedaction notification toast masks RGB corner & drops toast overlap
        let toast = VisibleWindowEntry {
            info: WindowInfo {
                hwnd: 1,
                pid: 99999,
                exe_path: None,
                exe_name: Some("ShellExperienceHost.exe".into()),
                title: "New notification".into(),
            },
            rect: PxRect::new(96, 72, 128, 96),
            ex_style: 0,
            display_affinity: 0,
            class_name: "Windows.UI.Core.CoreWindow".into(),
        };
        let toast_out = router.process_frame(&bgra, &mut rgb, &[toast], cap, tree.clone(), vision.clone(), false, &HashMap::new(), &ctx);
        assert!(matches!(toast_out.shield, PrivacyShield::PartialRedaction { .. }));
        assert!(toast_out.record);
        assert!(!toast_out.masked_patches.is_empty());

        // FullLockdown via WDA_EXCLUDEFROMCAPTURE bumps epoch, zeroizes sensor, sets record=false
        let bank = VisibleWindowEntry {
            info: WindowInfo {
                hwnd: 2,
                pid: 99998,
                exe_path: None,
                exe_name: Some("bank.exe".into()),
                title: "MyBank".into(),
            },
            rect: cap,
            ex_style: 0,
            display_affinity: WDA_EXCLUDEFROMCAPTURE,
            class_name: "BankFrame".into(),
        };
        let epoch_before = router.privacy_epoch().load(Ordering::Acquire);
        let lock_out = router.process_frame(&bgra, &mut rgb, &[bank], cap, tree, vision, false, &HashMap::new(), &ctx);
        assert_eq!(lock_out.shield, PrivacyShield::FullLockdown(PrivacyTrigger::DisplayAffinityProtected));
        assert!(!lock_out.record);
        assert!(!router.is_sensor_primed());
        assert!(router.privacy_epoch().load(Ordering::Acquire) > epoch_before);
        assert!(lock_out.numbered.iter().all(|n| n.region.source == Source::Tree));
        assert!(lock_out.foreign_scrim.as_ref().is_some_and(|p| p.deploy_local_scrim && p.urgent_voice_facts_only));
    }

    #[test]
    fn nav_live_suppresses_repeating_small_spinner_tracks_pace_and_cancel_overload() {
        let (w, h) = (640usize, 480usize);
        let mut router = LiveNavFrameRouter::new(w, h, 0.15, 64);
        router.set_speech_pace(SpeechPaceProfile { wpm: 450.0, chars_per_word: 4.0, tau_min_ms: 100 });
        assert_eq!(router.listening_adjusted_ms(4_600, 90), 1_600);
        assert!(!router.record_cancel_loop_step(true));
        assert!(!router.record_cancel_loop_step(true));
        assert!(router.record_cancel_loop_step(true));

        let cap = PxRect::new(0, 0, w as i32, h as i32);
        let ctx = FrameContext { screen_key: Some("spin".into()), now_ms: 100, scrolled: false, locked_numbers: 0, priority_anchor: None };
        let dark = vec![20u8; w * h * 4];
        let mut bright_spin = dark.clone();
        for y in 8..24 {
            for x in 8..24 {
                let idx = (y * w + x) * 4;
                bright_spin[idx..idx + 3].copy_from_slice(&[240, 240, 240]);
            }
        }
        let mut rgb = vec![128u8; w * h * 3];
        // Prime
        let _ = router.process_frame(&dark, &mut rgb, &[], cap, vec![], vec![], false, &HashMap::new(), &ctx);
        // Toggle small 24x24 spinner for 3 oscillating transitions
        let mut suppressed = 0usize;
        for step in 0..3 {
            let buf = if step % 2 == 0 { &bright_spin } else { &dark };
            let res = router.process_frame(buf, &mut rgb, &[], cap, vec![], vec![], false, &HashMap::new(), &ctx);
            suppressed += res.suppressed_spinner_rois;
        }
        assert!(suppressed >= 1, "expected small oscillating spinner suppressed at frame 3");
    }

    #[test]
    fn nav_live_full_session_lifecycle_spinner_toast_lockdown_recovery() {
        let (w, h) = (640usize, 480usize);
        let mut router = LiveNavFrameRouter::new(w, h, 0.15, 64);
        let cap = PxRect::new(0, 0, w as i32, h as i32);
        let dark = vec![20u8; w * h * 4];
        let mut bright_spin = dark.clone();
        for y in 8..24 {
            for x in 8..24 {
                let idx = (y * w + x) * 4;
                bright_spin[idx..idx + 3].copy_from_slice(&[240, 240, 240]);
            }
        }
        let mut spin_plus_wide_btn = bright_spin.clone();
        for y in 260..340 {
            for x in 220..420 {
                let idx = (y * w + x) * 4;
                spin_plus_wide_btn[idx..idx + 3].copy_from_slice(&[235, 235, 235]);
            }
        }
        let mut rgb = vec![128u8; w * h * 3];

        let tree = vec![
            region("btn:checkout", Role::Button, "Checkout", (0.35, 0.55, 0.28, 0.12), Source::Tree),
            region("card:toast_covered", Role::Button, "Promo", (0.82, 0.82, 0.14, 0.10), Source::Tree),
        ];
        let vision = vec![region("vis:promo", Role::Button, "", (0.10, 0.20, 0.15, 0.10), Source::Vision)];
        let ctx_cart = FrameContext {
            screen_key: Some("shop/checkout".into()),
            now_ms: 1000,
            scrolled: false,
            locked_numbers: 0,
            priority_anchor: Some("btn:checkout".into()),
        };

        // 1) Frame 0 primes the event sensor cleanly
        let out0 = router.process_frame(
            &dark,
            &mut rgb,
            &[],
            cap,
            tree.clone(),
            vision.clone(),
            false,
            &HashMap::new(),
            &ctx_cart,
        );
        assert!(out0.record);
        assert!(router.is_sensor_primed());
        assert_eq!(out0.suppressed_spinner_rois, 0);

        // 2) Oscillate 16x16 spinner 3 times; on frame 3 a wide button appears and survives filter
        let mut last_spin_out = out0;
        for step in 0..3 {
            let buf = match step {
                0 => &bright_spin,
                1 => &dark,
                _ => &spin_plus_wide_btn,
            };
            last_spin_out = router.process_frame(
                buf,
                &mut rgb,
                &[],
                cap,
                tree.clone(),
                vision.clone(),
                false,
                &HashMap::new(),
                &ctx_cart,
            );
        }
        assert!(last_spin_out.suppressed_spinner_rois >= 1);
        assert!(last_spin_out.event_roi_count >= 1);
        assert!(!last_spin_out.event_roi_cells.is_empty());

        // 3) PartialRedaction notification toast masks RGB patches and hides covered tree region
        let toast = VisibleWindowEntry {
            info: WindowInfo {
                hwnd: 11,
                pid: 99001,
                exe_path: None,
                exe_name: Some("ShellExperienceHost.exe".into()),
                title: "New notification".into(),
            },
            rect: PxRect::new(480, 360, 640, 480),
            ex_style: 0,
            display_affinity: 0,
            class_name: "Windows.UI.Core.CoreWindow".into(),
        };
        let toast_out = router.process_frame(
            &dark,
            &mut rgb,
            &[toast],
            cap,
            tree.clone(),
            vision.clone(),
            false,
            &HashMap::new(),
            &ctx_cart,
        );
        assert!(matches!(toast_out.shield, PrivacyShield::PartialRedaction { .. }));
        assert!(toast_out.record);
        assert!(!toast_out.masked_patches.is_empty());
        assert!(toast_out.numbered.iter().any(|n| n.region.anchor == "btn:checkout"));
        assert!(!toast_out.numbered.iter().any(|n| n.region.anchor == "card:toast_covered"));

        // 4) FullLockdown bumps epoch, zeroizes sensor, emits foreign_scrim, drops event cells
        let bank = VisibleWindowEntry {
            info: WindowInfo {
                hwnd: 12,
                pid: 99002,
                exe_path: None,
                exe_name: Some("bank.exe".into()),
                title: "MyBank".into(),
            },
            rect: cap,
            ex_style: 0,
            display_affinity: WDA_EXCLUDEFROMCAPTURE,
            class_name: "BankFrame".into(),
        };
        let epoch_before = router.privacy_epoch().load(Ordering::Acquire);
        let lock_out = router.process_frame(
            &dark,
            &mut rgb,
            &[bank],
            cap,
            tree.clone(),
            vision.clone(),
            false,
            &HashMap::new(),
            &ctx_cart,
        );
        assert!(!lock_out.record);
        assert!(!router.is_sensor_primed());
        assert!(router.privacy_epoch().load(Ordering::Acquire) > epoch_before);
        assert!(lock_out.event_roi_cells.is_empty());
        assert!(lock_out.foreign_scrim.as_ref().is_some_and(|p| p.deploy_local_scrim && p.urgent_voice_facts_only));

        // 5) Recovery on new clean screen re-primes sensor and tracks pace + 3-cancel-loop overload
        let ctx_done = FrameContext {
            screen_key: Some("shop/done".into()),
            now_ms: 4000,
            scrolled: false,
            locked_numbers: 0,
            priority_anchor: Some("btn:checkout".into()),
        };
        let recover_out = router.process_frame(
            &dark,
            &mut rgb,
            &[],
            cap,
            tree,
            vision,
            false,
            &HashMap::new(),
            &ctx_done,
        );
        assert!(recover_out.record);
        assert!(matches!(recover_out.shield, PrivacyShield::Clear));
        assert!(router.is_sensor_primed());
        router.set_speech_pace(SpeechPaceProfile { wpm: 450.0, chars_per_word: 4.0, tau_min_ms: 100 });
        assert_eq!(router.listening_adjusted_ms(4_600, 90), 1_600);
        assert!(!router.record_cancel_loop_step(true));
        assert!(!router.record_cancel_loop_step(true));
        assert!(router.record_cancel_loop_step(true));
    }

    #[test]
    fn tilted_3d_quad_redaction_zeroizes_interior_and_caret_viewport_notice_fires_outside() {
        let (w, h) = (128usize, 96usize);
        let mut router = LiveNavFrameRouter::new(w, h, 0.15, 64);
        let bgra = vec![150u8; w * h * 4];
        let mut rgb = vec![200u8; w * h * 3];
        let cap = PxRect::new(0, 0, w as i32, h as i32);
        let ctx = FrameContext {
            screen_key: Some("vr/deck".into()),
            now_ms: 100,
            scrolled: false,
            locked_numbers: 0,
            priority_anchor: None,
        };
        let _ = router.process_frame(&bgra, &mut rgb, &[], cap, vec![], vec![], false, &HashMap::new(), &ctx);
        assert!(router.is_sensor_primed());
        let epoch_before = router.privacy_epoch().load(Ordering::Acquire);

        let quad = [[32.0, 20.0], [96.0, 24.0], [90.0, 74.0], [28.0, 68.0]];
        let zeroed = router.redact_tilted_3d_quad(&mut rgb, &quad, 4.0);
        assert!(zeroed > 1_000, "expected full tilted quad interior zeroized");
        assert!(router.privacy_epoch().load(Ordering::Acquire) > epoch_before);
        assert!(!router.is_sensor_primed());
        // Interior center pixel (60, 46) must be strictly [0, 0, 0]; far corner (2, 2) stays [200, 200, 200].
        let center_idx = (46 * w + 60) * 3;
        assert_eq!(&rgb[center_idx..center_idx + 3], &[0, 0, 0]);
        let corner_idx = (2 * w + 2) * 3;
        assert_eq!(&rgb[corner_idx..corner_idx + 3], &[200, 200, 200]);

        let viewport = Rect::new(0.2, 0.2, 0.4, 0.4).unwrap();
        assert!(check_magnifier_caret_viewport(viewport, 0.35, 0.35).is_none());
        let notice = check_magnifier_caret_viewport(viewport, 0.80, 0.35).unwrap();
        assert!(notice.message.contains("0.80"));
    }
}
