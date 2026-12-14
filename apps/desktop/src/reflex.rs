//! 반사 암전 게이트: 포그라운드/제목 변경을 WinEvent 훅으로 받아 민감 화면이면 spotlight 를 즉시 숨긴다.
//! 동시에 Alt+Space / Alt+1..4 글로벌 핫키와 클릭 통과 직접 클릭 귀속을 처리한다.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use premium_discount_app::nav_trials::NavTrialStore;
use tauri::{AppHandle, Emitter};

struct ReflexCtx {
    app: AppHandle,
    spotlight_hwnd: Arc<AtomicIsize>,
    spotlight_state: Arc<Mutex<Option<crate::SpotlightPayload>>>,
    nav_store: Option<Arc<Mutex<NavTrialStore>>>,
    privacy_epoch: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    last_lock_ms: AtomicI64,
}

static CTX: OnceLock<ReflexCtx> = OnceLock::new();

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

pub fn spawn_reflex(
    app: AppHandle,
    spotlight_hwnd: Arc<AtomicIsize>,
    spotlight_state: Arc<Mutex<Option<crate::SpotlightPayload>>>,
    nav_store: Option<Arc<Mutex<NavTrialStore>>>,
    privacy_epoch: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
) {
    let ctx = ReflexCtx {
        app,
        spotlight_hwnd,
        spotlight_state,
        nav_store,
        privacy_epoch,
        stop,
        last_lock_ms: AtomicI64::new(0),
    };
    if CTX.set(ctx).is_err() {
        return;
    }
    std::thread::Builder::new()
        .name("pd-reflex-gate".into())
        .spawn(reflex_thread)
        .ok();
}

#[cfg(target_os = "windows")]
fn hide_spotlight(hwnd: isize) {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{ShowWindowAsync, SW_HIDE};
    if hwnd != 0 {
        unsafe {
            let _ = ShowWindowAsync(HWND(hwnd as *mut _), SW_HIDE);
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn hide_spotlight(_hwnd: isize) {}

fn reflex_lock(reason: &str) {
    let Some(ctx) = CTX.get() else {
        return;
    };
    if ctx.stop.load(Ordering::Relaxed) {
        return;
    }
    let now = now_ms();
    let last = ctx.last_lock_ms.load(Ordering::Relaxed);
    if now - last < 500 {
        return;
    }
    ctx.last_lock_ms.store(now, Ordering::Relaxed);
    hide_spotlight(ctx.spotlight_hwnd.load(Ordering::Acquire));
    if let Ok(mut slot) = ctx.spotlight_state.lock() {
        *slot = None;
    }
    ctx.privacy_epoch.fetch_add(1, Ordering::Release);
    if let Some(store) = &ctx.nav_store {
        if let Ok(mut g) = store.lock() {
            g.purge_recent_on_privacy_lock(now, 5_000);
            let _ = g.cancel_arm();
        }
    }
    let _ = ctx.app.emit("pd://reflex-lock", serde_json::json!({ "reason": reason }));
}

#[cfg(target_os = "windows")]
fn reflex_thread() {
    use windows::Win32::UI::Accessibility::{SetWinEventHook, UnhookWinEvent};
    use windows::Win32::UI::Input::KeyboardAndMouse::{RegisterHotKey, UnregisterHotKey, MOD_ALT, VK_1, VK_SPACE};
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx,
        EVENT_OBJECT_NAMECHANGE, EVENT_SYSTEM_FOREGROUND, MSG, WH_MOUSE_LL, WINEVENT_OUTOFCONTEXT,
        WINEVENT_SKIPOWNPROCESS,
    };

    let mouse_hook = unsafe { SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), None, 0) }.ok();
    let hook = unsafe {
        SetWinEventHook(
            EVENT_SYSTEM_FOREGROUND,
            EVENT_OBJECT_NAMECHANGE,
            None,
            Some(win_event_proc),
            0,
            0,
            WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
        )
    };
    let _ = unsafe { RegisterHotKey(None, 1, MOD_ALT, VK_SPACE.0 as u32) };
    for i in 0..4u32 {
        let _ = unsafe { RegisterHotKey(None, 2 + i as i32, MOD_ALT, VK_1.0 as u32 + i) };
    }
    let mut msg = MSG::default();
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            if msg.message == windows::Win32::UI::WindowsAndMessaging::WM_HOTKEY {
                let id = msg.wParam.0 as i32;
                let slot = if id == 1 { 0 } else { id - 1 };
                if let Some(ctx) = CTX.get() {
                    let _ = ctx.app.emit("pd://fork-hotkey", serde_json::json!({ "slot": slot }));
                }
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        let _ = UnhookWinEvent(hook);
        if let Some(h) = mouse_hook {
            let _ = UnhookWindowsHookEx(h);
        }
        for id in 1..=5 {
            let _ = UnregisterHotKey(None, id);
        }
    }
}

#[cfg(target_os = "windows")]
unsafe extern "system" fn win_event_proc(
    _hook: windows::Win32::UI::Accessibility::HWINEVENTHOOK,
    _event: u32,
    _hwnd: windows::Win32::Foundation::HWND,
    _idobject: i32,
    _idchild: i32,
    _ideventthread: u32,
    _dwmseventtime: u32,
) {
    check_foreground();
}

#[cfg(target_os = "windows")]
unsafe extern "system" fn mouse_proc(
    code: i32,
    wparam: windows::Win32::Foundation::WPARAM,
    lparam: windows::Win32::Foundation::LPARAM,
) -> windows::Win32::Foundation::LRESULT {
    use windows::Win32::UI::WindowsAndMessaging::{CallNextHookEx, MSLLHOOKSTRUCT, WM_LBUTTONUP};
    if code >= 0 && wparam.0 as u32 == WM_LBUTTONUP {
        let info = &*(lparam.0 as *const MSLLHOOKSTRUCT);
        if let Some(ctx) = CTX.get() {
            if let Some(store) = &ctx.nav_store {
                if let Ok(mut g) = store.try_lock() {
                    if let Some(lease) = g.consume_pass_through(info.pt.x, info.pt.y, now_ms()) {
                        let _ = ctx.app.emit("pd://pass-through-executed", &lease);
                    }
                }
            }
        }
    }
    CallNextHookEx(None, code, wparam, lparam)
}

#[cfg(target_os = "windows")]
fn check_foreground() {
    use premium_discount_app::window::{
        assess_surfaces, foreground_window, is_os_secure_input_active, visible_windows_intersecting,
        PxRect, VisibleWindowEntry,
    };
    let Some(ctx) = CTX.get() else {
        return;
    };
    if ctx.stop.load(Ordering::Relaxed) {
        return;
    }
    let fg = foreground_window();
    if fg.as_ref().is_some_and(|w| w.is_current_process()) {
        return;
    }
    let secure = is_os_secure_input_active();
    let title = fg.as_ref().map(|w| w.title.as_str()).unwrap_or("");
    let incognito = crate::browser_min::is_incognito_title(title);
    let bounds = PxRect::new(-32_768, -32_768, 32_767, 32_767);
    let mut visible = visible_windows_intersecting(bounds);
    if let Some(w) = fg.as_ref() {
        if !visible.iter().any(|v| v.info.hwnd == w.hwnd && w.hwnd != 0) {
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
    let verdict = assess_surfaces(&visible, bounds);
    if secure || incognito || verdict.full_lockdown() {
        let reason = if incognito {
            "incognito"
        } else if secure {
            "secure_input"
        } else {
            "sensitive_surface"
        };
        reflex_lock(reason);
    }
}

#[cfg(not(target_os = "windows"))]
fn reflex_thread() {
    while let Some(ctx) = CTX.get() {
        if ctx.stop.load(Ordering::Relaxed) {
            break;
        }
        if premium_discount_app::window::is_os_secure_input_active() {
            reflex_lock("secure_input");
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}