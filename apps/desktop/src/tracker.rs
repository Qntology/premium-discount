//! Cross-platform background focused-window tracker (`pd-standalone-tracker`).
//!
//! Fixes verified in cross-checking design docs against actual crate contracts:
//! 1. Delegates surface signals directly to `assess_surfaces()` (no duplicate dormant game overlay filter).
//! 2. Checks `PrivacyStateMachine::capture_allowed()` (NOT `is_normal()`, which does not exist).
//! 3. Preserves real `LatchedTarget` (`SurfaceSignature`, `in_payment_flow`, `receipt_hash`) across
//!    overlay focus (`fg == None` or own process), never injecting dummy blank signatures.
//! 4. Integrates macOS `is_os_secure_input_active()` and Linux `platform_window_probe_supported()` fail-closed guard.
//! 5. Appends synthetic `VisibleWindowEntry` for `fg` when `visible` is empty (Linux X11) so `assess_surfaces`
//!    still catches `polkit-*` / `gcr-prompter` / `sensitive_title` windows.
//! 6. Records focused program/tab action logs as checkpoints & courses into `NavTrialStore` (100% login-free)
//!    and purges the last 5 seconds on privacy lockdown.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use premium_discount_app::commands::CloudSyncPolicy;
use premium_discount_app::nav::{
    payment_route, receipt_finish_page, scrub_name, structure_template, url_template, PrivacyStateMachine,
    PrivacyTrigger, StepKind, SurfaceSignature, ZeroPixelProbe,
};
use premium_discount_app::nav_trials::NavTrialStore;
use premium_discount_app::staging::StagingJournal;
use premium_discount_app::schema::{canonical_app_cc, normalize_cc};
use premium_discount_app::window::{
    assess_surfaces, foreground_window, is_os_secure_input_active, platform_window_probe_supported,
    visible_windows_intersecting, PxRect, VisibleWindowEntry, WindowInfo,
};
use serde::Serialize;
use tauri::{AppHandle, Emitter};

use crate::browser_min::{is_browser_exe, is_incognito_title, FocusProbeWorker};
use crate::companion::{detect_companion, CompanionStatus};
use crate::live_bind::ProbeTarget;

const TICK: Duration = Duration::from_millis(500);
const DESKTOP_BOUNDS: PxRect = PxRect {
    left: -32_768,
    top: -32_768,
    right: 32_767,
    bottom: 32_767,
};
const SCREEN_DEBOUNCE_MS: i64 = 600;
const CONTROL_DEBOUNCE_MS: i64 = 1_500;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct ActiveContextPayload {
    pub cc: String,
    pub display_title: String,
    pub is_browser: bool,
    pub browser_url_template: Option<String>,
    pub locked: bool,
    pub lock_reason: Option<String>,
    pub incognito: bool,
    pub model_ready: bool,
    pub tracking_active: bool,
    pub companion: CompanionStatus,
}

#[derive(Debug, Clone)]
struct LatchedTarget {
    cc: String,
    raw_exe: String,
    display_title: String,
    surface_sig: SurfaceSignature,
    in_payment_flow: bool,
    receipt_hash: Option<String>,
    is_browser: bool,
    last_url_template: Option<String>,
    incognito: bool,
}

#[derive(Debug, Default)]
struct ActionRecorderState {
    last_cc: Option<String>,
    last_surface_key: Option<String>,
    last_surface_ms: i64,
    last_control_key: Option<String>,
    last_control_ms: i64,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn sanitize_trigger(t: PrivacyTrigger) -> &'static str {
    match t {
        PrivacyTrigger::DisplayAffinityProtected => "display_affinity",
        PrivacyTrigger::OverlayPaymentWindow => "payment_overlay",
        PrivacyTrigger::TreeSensitiveField => "sensitive_field",
        PrivacyTrigger::VirtualSecurityKeypad => "virtual_keypad",
        PrivacyTrigger::SeedPhraseExposure => "seed_phrase",
        PrivacyTrigger::CredentialExposure => "credentials",
        PrivacyTrigger::VisionPrivacyDomain => "vision_privacy",
    }
}

/// Ensures `assess_surfaces` still inspects `fg` even on platforms (e.g. Linux X11) where
/// `visible_windows_intersecting` returns empty.
fn with_fg_fallback(mut visible: Vec<VisibleWindowEntry>, fg: Option<&WindowInfo>) -> Vec<VisibleWindowEntry> {
    if let Some(w) = fg {
        if !w.is_current_process() && !visible.iter().any(|v| v.info.hwnd == w.hwnd && w.hwnd != 0) {
            visible.insert(
                0,
                VisibleWindowEntry {
                    info: w.clone(),
                    class_name: String::new(),
                    rect: PxRect::new(0, 0, 1280, 720),
                    ex_style: 0,
                    display_affinity: 0,
                },
            );
        }
    }
    visible
}

struct PureEvalInput<'a> {
    fg: Option<&'a WindowInfo>,
    visible: &'a [VisibleWindowEntry],
    browser_url: Option<&'a str>,
    title_incognito: bool,
    os_secure_input: bool,
    probe_supported: bool,
    now_ms: i64,
}

fn eval_tick(
    psm: &mut PrivacyStateMachine,
    latched: &mut Option<LatchedTarget>,
    input: &PureEvalInput<'_>,
) -> (ActiveContextPayload, bool) {
    let companion = detect_companion(input.visible);

    if !input.probe_supported {
        psm.step(&ZeroPixelProbe {
            now_ms: input.now_ms,
            active_cc: latched.as_ref().map(|l| l.cc.clone()).unwrap_or_default(),
            surface: latched.as_ref().map(|l| l.surface_sig).unwrap_or_default(),
            unoccluded_trigger: Some(PrivacyTrigger::DisplayAffinityProtected),
            in_payment_flow: false,
            receipt_finish_page_hash: None,
        });
        return (
            ActiveContextPayload {
                cc: latched.as_ref().map(|l| l.cc.clone()).unwrap_or_default(),
                display_title: "Wayland 격리 · 창 추적 비활성".into(),
                locked: true,
                lock_reason: Some("wayland_isolation".into()),
                companion,
                ..Default::default()
            },
            true,
        );
    }

    let visible_with_fg = with_fg_fallback(input.visible.to_vec(), input.fg);
    let surface_verdict = assess_surfaces(&visible_with_fg, DESKTOP_BOUNDS);
    let os_trigger = if input.os_secure_input {
        Some(PrivacyTrigger::OverlayPaymentWindow)
    } else if surface_verdict.capture_protected() {
        Some(PrivacyTrigger::DisplayAffinityProtected)
    } else if surface_verdict.overlay_payment() {
        Some(PrivacyTrigger::OverlayPaymentWindow)
    } else {
        None
    };

    let fg_is_external = input.fg.filter(|w| !w.is_current_process());
    let mut should_purge = input.os_secure_input || os_trigger.is_some();

    if let Some(win) = fg_is_external {
        let raw_exe = win.exe_name.as_deref().unwrap_or("unknown").trim().to_string();
        let is_browser = is_browser_exe(&raw_exe);
        let app_cc = canonical_app_cc(&raw_exe).unwrap_or_else(|| "unknown.exe".into());
        let incognito = is_browser && (input.title_incognito || is_incognito_title(&win.title));
        if incognito {
            should_purge = true;
        }

        let mut resolved_cc = app_cc.clone();
        let mut resolved_tpl = None;
        let mut in_pay = payment_route(&win.title);
        let mut receipt_hash = None;

        if is_browser && !incognito {
            if let Some(raw_url) = input.browser_url {
                let candidate = if raw_url.contains("://") {
                    raw_url.to_string()
                } else {
                    format!("https://{raw_url}")
                };
                if let Ok(parsed) = normalize_cc(&candidate) {
                    resolved_cc = parsed.cc;
                    resolved_tpl = url_template(&candidate);
                }
                if payment_route(&candidate) {
                    in_pay = true;
                }
                receipt_hash = receipt_finish_page(&candidate);
            }
        }

        let sig_source = resolved_tpl.as_deref().unwrap_or(win.title.as_str());
        let sig = SurfaceSignature::new(win.hwnd, sig_source);
        let display_title = if incognito {
            "시크릿 창 보호 중".into()
        } else if !resolved_cc.is_empty() && resolved_cc != app_cc {
            resolved_cc.clone()
        } else {
            let scrubbed = scrub_name(&win.title);
            if scrubbed.is_empty() { app_cc.clone() } else { format!("{app_cc} · {scrubbed}") }
        };

        *latched = Some(LatchedTarget {
            cc: resolved_cc,
            raw_exe,
            display_title,
            surface_sig: sig,
            in_payment_flow: in_pay,
            receipt_hash,
            is_browser,
            last_url_template: resolved_tpl,
            incognito,
        });
    }

    // Preserve REAL LatchedTarget fields across own overlay focus (never inject dummy SurfaceSignature!)
    let (cc, display_title, sig, in_pay, receipt_hash, is_browser, last_url_tpl, incognito) = match latched.as_ref() {
        Some(l) => (
            l.cc.clone(),
            l.display_title.clone(),
            l.surface_sig,
            l.in_payment_flow,
            l.receipt_hash.clone(),
            l.is_browser,
            l.last_url_template.clone(),
            l.incognito,
        ),
        None => (
            String::new(),
            "활성 창 대기 중".into(),
            SurfaceSignature::default(),
            false,
            None,
            false,
            None,
            false,
        ),
    };

    let outcome = psm.step(&ZeroPixelProbe {
        now_ms: input.now_ms,
        active_cc: cc.clone(),
        surface: sig,
        unoccluded_trigger: os_trigger,
        in_payment_flow: in_pay,
        receipt_finish_page_hash: receipt_hash,
    });
    if outcome.privacy_epoch_started || !psm.capture_allowed() {
        should_purge = true;
    }

    let lock_reason = if input.os_secure_input {
        Some("os_secure_input".into())
    } else if let Some(trig) = os_trigger {
        Some(sanitize_trigger(trig).into())
    } else if incognito {
        Some("incognito".into())
    } else if !psm.capture_allowed() {
        Some("privacy_grace".into())
    } else {
        None
    };

    let locked = !psm.capture_allowed() || os_trigger.is_some() || input.os_secure_input || incognito;

    (
        ActiveContextPayload {
            cc,
            display_title,
            is_browser,
            browser_url_template: if incognito || locked { None } else { last_url_tpl },
            locked,
            lock_reason,
            incognito,
            model_ready: false,
            tracking_active: false,
            companion,
        },
        should_purge,
    )
}

/// 모델 준비(`m_ready`) 여부와 무관하게 로컬 네비게이션 기록 활성 여부를 결정한다.
pub fn compute_tracking_active(auto_track: bool, locked: bool, incognito: bool, cc: &str) -> bool {
    auto_track && !locked && !incognito && !cc.is_empty()
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_tracker(
    app: AppHandle,
    stop: Arc<AtomicBool>,
    model_ready: Arc<AtomicBool>,
    auto_track: bool,
    nav_store: Arc<Mutex<NavTrialStore>>,
    staging: Arc<Mutex<StagingJournal>>,
    privacy_epoch: Arc<AtomicU64>,
    active_cc_slot: Arc<Mutex<Option<String>>>,
    last_context_slot: Arc<Mutex<ActiveContextPayload>>,
    probe_target_slot: Arc<Mutex<Option<ProbeTarget>>>,
    sync_notify: Arc<tokio::sync::Notify>,
    vectorize_notify: Arc<tokio::sync::Notify>,
    sync_policy: Arc<RwLock<CloudSyncPolicy>>,
) {
    std::thread::Builder::new()
        .name("pd-standalone-tracker".into())
        .spawn(move || {
            let probe_worker = FocusProbeWorker::spawn();
            let mut psm = PrivacyStateMachine::new();
            let mut latched: Option<LatchedTarget> = None;
            let mut recorder = ActionRecorderState::default();
            let mut last_emitted: Option<ActiveContextPayload> = None;
            let mut last_checkpoint_count: Option<usize> = None;

            while !stop.load(Ordering::Relaxed) {
                let t_ms = now_ms();
                let probe_ok = platform_window_probe_supported();
                let os_sec = is_os_secure_input_active();
                let fg = if probe_ok { foreground_window() } else { None };
                if let Some(w) = fg.as_ref().filter(|w| !w.is_current_process()) {
                    if let Ok(mut slot) = probe_target_slot.lock() {
                        *slot = Some(ProbeTarget {
                            hwnd: w.hwnd,
                            raw_exe: w.exe_name.clone().unwrap_or_default(),
                            title: w.title.clone(),
                        });
                    }
                }
                let visible = if probe_ok { visible_windows_intersecting(DESKTOP_BOUNDS) } else { Vec::new() };

                let probe_res = match fg.as_ref().filter(|w| !w.is_current_process()) {
                    Some(w) => {
                        let raw_exe = w.exe_name.as_deref().unwrap_or("");
                        probe_worker.probe(w.hwnd, raw_exe, &w.title)
                    }
                    None => Default::default(),
                };

                let (mut payload, should_purge) = eval_tick(
                    &mut psm,
                    &mut latched,
                    &PureEvalInput {
                        fg: fg.as_ref(),
                        visible: &visible,
                        browser_url: probe_res.browser_url.as_deref(),
                        title_incognito: probe_res.incognito,
                        os_secure_input: os_sec,
                        probe_supported: probe_ok,
                        now_ms: t_ms,
                    },
                );

                let m_ready = model_ready.load(Ordering::Acquire);
                payload.model_ready = m_ready;
                payload.tracking_active =
                    compute_tracking_active(auto_track, payload.locked, payload.incognito, &payload.cc);

                if !payload.cc.is_empty() && !payload.incognito && !payload.locked {
                    if let Ok(mut slot) = active_cc_slot.lock() {
                        *slot = Some(payload.cc.clone());
                    }
                }
                if let Ok(mut ctx_slot) = last_context_slot.lock() {
                    *ctx_slot = payload.clone();
                }

                let mut nav_changed = false;
                if should_purge {
                    // Bump privacy_epoch FIRST so any in-flight vectorization pass aborts before commit.
                    privacy_epoch.fetch_add(1, Ordering::Release);
                    if let Ok(mut store) = nav_store.lock() {
                        store.purge_recent_on_privacy_lock(t_ms, 5_000);
                    }
                    if let Ok(mut st) = staging.lock() {
                        let _ = st.purge_recent_on_privacy_lock(t_ms, 5_000);
                    }
                    recorder.last_surface_key = None;
                    recorder.last_control_key = None;
                } else if payload.tracking_active && fg.as_ref().is_some_and(|w| !w.is_current_process()) {
                    let spans = psm.active_frozen_spans(t_ms);
                    let current_cc = payload.cc.clone();

                    // Auto-finish previous app's course on app switch
                    if let Some(prev) = recorder.last_cc.as_deref() {
                        if prev != current_cc {
                            if let Ok(mut store) = nav_store.lock() {
                                if store.auto_finish_on_app_switch(prev, t_ms).is_some() {
                                    nav_changed = true;
                                    vectorize_notify.notify_one();
                                    let allow_sync = sync_policy
                                        .read()
                                        .map(|p| p.auto_cloud_sync)
                                        .unwrap_or(false);
                                    if allow_sync {
                                        sync_notify.notify_one();
                                    }
                                }
                            }
                            recorder.last_surface_key = None;
                            recorder.last_control_key = None;
                        }
                    }
                    recorder.last_cc = Some(current_cc.clone());

                    // 1. Page / Screen transition checkpoint (debounced)
                    let (step_kind, tpl, local_label) = if payload.is_browser {
                        let page_tpl = payload
                            .browser_url_template
                            .clone()
                            .unwrap_or_else(|| format!("https://{current_cc}"));
                        (StepKind::Page, page_tpl.clone(), page_tpl)
                    } else {
                        let raw_exe = latched.as_ref().map(|l| l.raw_exe.as_str()).unwrap_or(&current_cc);
                        let node_refs: Vec<(u8, &str, &str)> = probe_res
                            .structure_nodes
                            .iter()
                            .map(|(d, c, a)| (*d, c.as_str(), a.as_str()))
                            .collect();
                        let stpl = structure_template(raw_exe, &node_refs);
                        let label = payload.display_title.clone();
                        (StepKind::Screen, stpl, label)
                    };

                    if recorder.last_surface_key.as_deref() != Some(&tpl)
                        && (t_ms - recorder.last_surface_ms >= SCREEN_DEBOUNCE_MS || recorder.last_surface_key.is_none())
                    {
                        if let Ok(mut store) = nav_store.lock() {
                            if let Some(out) = store.record_action(&current_cc, step_kind, &tpl, &local_label, None, false, t_ms, &spans) {
                                recorder.last_surface_key = Some(tpl);
                                recorder.last_surface_ms = t_ms;
                                nav_changed = true;
                                last_checkpoint_count = Some(out.checkpoint_count);
                            }
                        }
                    } else if let (Some(role), Some(label)) = (probe_res.focused_role.as_deref(), probe_res.focused_label.as_deref()) {
                        // 2. Interactive control focus checkpoint within the same screen/page
                        let aid = probe_res.focused_id.as_deref().unwrap_or("");
                        let anchor = if !aid.is_empty() {
                            format!("{role}:{aid}")
                        } else {
                            format!("{role}:{}", scrub_name(label))
                        };
                        if recorder.last_control_key.as_deref() != Some(&anchor)
                            && t_ms - recorder.last_control_ms >= CONTROL_DEBOUNCE_MS
                        {
                            let ckind = if payload.is_browser { StepKind::Element } else { StepKind::Region };
                            if let Ok(mut store) = nav_store.lock() {
                                if let Some(out) = store.record_action(&current_cc, ckind, &anchor, label, None, false, t_ms, &spans) {
                                    recorder.last_control_key = Some(anchor);
                                    recorder.last_control_ms = t_ms;
                                    nav_changed = true;
                                    last_checkpoint_count = Some(out.checkpoint_count);
                                }
                            }
                        }
                    }
                }

                if last_emitted.as_ref() != Some(&payload) {
                    last_emitted = Some(payload.clone());
                    let _ = app.emit("pd://active-context", &payload);
                }

                if nav_changed && !payload.cc.is_empty() {
                    if let Ok(store) = nav_store.lock() {
                        let snap = store.snapshot(&payload.cc, t_ms);
                        let _ = app.emit("pd://nav-state", &snap);
                    }
                } else {
                    let _ = last_checkpoint_count;
                }

                std::thread::sleep(TICK);
            }
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext_win(hwnd: isize, exe: &str, title: &str) -> WindowInfo {
        WindowInfo {
            hwnd,
            pid: std::process::id().wrapping_add(100),
            exe_path: None,
            exe_name: Some(exe.into()),
            title: title.into(),
        }
    }

    fn own_win(hwnd: isize) -> WindowInfo {
        WindowInfo {
            hwnd,
            pid: std::process::id(),
            exe_path: None,
            exe_name: Some("premium-discount-desktop.exe".into()),
            title: "premium.discount".into(),
        }
    }

    #[test]
    fn latched_target_preserves_signature_and_payment_state_across_own_overlay_focus() {
        let mut psm = PrivacyStateMachine::new();
        let mut latched = None;
        let bank = ext_win(101, "chrome.exe", "Checkout OTP Confirm - Chrome");
        let (p1, purge1) = eval_tick(
            &mut psm,
            &mut latched,
            &PureEvalInput {
                fg: Some(&bank),
                visible: &[],
                browser_url: Some("https://shop.example/checkout/pay"),
                title_incognito: false,
                os_secure_input: false,
                probe_supported: true,
                now_ms: 1_000,
            },
        );
        assert!(p1.locked && purge1);
        assert_eq!(p1.cc, "shop.example");
        let real_sig = latched.as_ref().unwrap().surface_sig;
        assert_ne!(real_sig.hwnd_id, 0);

        // User clicks our overlay -> own process is foreground, must preserve LatchedTarget signature & stay locked!
        let self_w = own_win(999);
        let (p2, _) = eval_tick(
            &mut psm,
            &mut latched,
            &PureEvalInput {
                fg: Some(&self_w),
                visible: &[],
                browser_url: None,
                title_incognito: false,
                os_secure_input: false,
                probe_supported: true,
                now_ms: 1_500,
            },
        );
        assert_eq!(latched.as_ref().unwrap().surface_sig, real_sig, "must not overwrite SurfaceSignature with dummy");
        assert!(p2.locked, "must not clear lock immediately when own overlay is focused");
    }

    #[test]
    fn os_secure_input_and_wayland_unsupported_fail_closed() {
        let mut psm = PrivacyStateMachine::new();
        let mut latched = None;
        let code = ext_win(202, "Code.exe", "main.rs - VS Code");
        let (p_sec, purge) = eval_tick(
            &mut psm,
            &mut latched,
            &PureEvalInput {
                fg: Some(&code),
                visible: &[],
                browser_url: None,
                title_incognito: false,
                os_secure_input: true,
                probe_supported: true,
                now_ms: 2_000,
            },
        );
        assert!(p_sec.locked && purge);
        assert_eq!(p_sec.lock_reason.as_deref(), Some("os_secure_input"));

        let mut psm2 = PrivacyStateMachine::new();
        let mut latched2 = None;
        let (p_way, purge_way) = eval_tick(
            &mut psm2,
            &mut latched2,
            &PureEvalInput {
                fg: None,
                visible: &[],
                browser_url: None,
                title_incognito: false,
                os_secure_input: false,
                probe_supported: false,
                now_ms: 3_000,
            },
        );
        assert!(p_way.locked && purge_way);
        assert_eq!(p_way.lock_reason.as_deref(), Some("wayland_isolation"));
    }

    #[test]
    fn model_free_tracking_active_independent_of_model_ready() {
        assert!(compute_tracking_active(true, false, false, "shop.example"));
        assert!(!compute_tracking_active(false, false, false, "shop.example"));
        assert!(!compute_tracking_active(true, true, false, "shop.example"));
        assert!(!compute_tracking_active(true, false, true, "shop.example"));
        assert!(!compute_tracking_active(true, false, false, ""));
    }
}
