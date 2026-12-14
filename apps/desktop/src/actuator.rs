//! 격리 COM STA 시맨틱 액추에이터 (Realize → ScrollIntoView → 히트 테스트 → UIA 패턴 실행).

use std::sync::mpsc;
use std::time::Duration;

use serde::Serialize;

use crate::browser_min::ProbeElement;

const ACTUATE_TIMEOUT: Duration = Duration::from_millis(400);

#[derive(Debug, Clone)]
pub struct ActuateTarget {
    pub hwnd: isize,
    pub element: ProbeElement,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActuateResult {
    pub ok: bool,
    pub dispatch_kind: String,
    pub screen_rect: Option<[i32; 4]>,
    pub error: Option<String>,
}

impl ActuateResult {
    fn error(code: &str) -> Self {
        Self {
            ok: false,
            dispatch_kind: "none".into(),
            screen_rect: None,
            error: Some(code.into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobKind {
    PreScroll,
    Execute,
}

struct Job {
    kind: JobKind,
    target: ActuateTarget,
    reply: mpsc::SyncSender<ActuateResult>,
}

#[derive(Clone)]
pub struct ActuatorWorker {
    tx: mpsc::SyncSender<Job>,
}

impl ActuatorWorker {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::sync_channel::<Job>(4);
        std::thread::Builder::new()
            .name("pd-actuator-uia".into())
            .spawn(move || worker_loop(rx))
            .ok();
        Self { tx }
    }

    fn call(&self, kind: JobKind, target: ActuateTarget) -> ActuateResult {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let job = Job {
            kind,
            target,
            reply: reply_tx,
        };
        if self.tx.try_send(job).is_err() {
            return ActuateResult::error("actuator_busy");
        }
        reply_rx
            .recv_timeout(ACTUATE_TIMEOUT)
            .unwrap_or_else(|_| ActuateResult::error("actuation_timeout"))
    }

    pub fn pre_scroll(&self, target: ActuateTarget) -> ActuateResult {
        self.call(JobKind::PreScroll, target)
    }

    pub fn execute(&self, target: ActuateTarget) -> ActuateResult {
        self.call(JobKind::Execute, target)
    }
}

#[cfg(target_os = "windows")]
fn worker_loop(rx: mpsc::Receiver<Job>) {
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
    use windows::Win32::UI::Accessibility::{CUIAutomation, IUIAutomation};

    let com_ok = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
    let uia: Option<IUIAutomation> = unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok() };
    while let Ok(job) = rx.recv() {
        let res = match &uia {
            Some(u) => match job.kind {
                JobKind::PreScroll => pre_scroll_win32(u, &job.target),
                JobKind::Execute => execute_win32(u, &job.target),
            },
            None => ActuateResult::error("uia_unavailable"),
        };
        let _ = job.reply.try_send(res);
    }
    drop(uia);
    if com_ok {
        unsafe { CoUninitialize() };
    }
}

#[cfg(not(target_os = "windows"))]
fn worker_loop(rx: mpsc::Receiver<Job>) {
    while let Ok(job) = rx.recv() {
        let _ = job.reply.try_send(ActuateResult::error("platform_unsupported"));
    }
}

#[cfg(target_os = "windows")]
fn rect_of(el: &windows::Win32::UI::Accessibility::IUIAutomationElement) -> Option<[i32; 4]> {
    let r = unsafe { el.CurrentBoundingRectangle().ok() }?;
    let w = (r.right - r.left).max(0);
    let h = (r.bottom - r.top).max(0);
    (w > 0 && h > 0).then_some([r.left, r.top, w, h])
}

#[cfg(target_os = "windows")]
fn role_of(el: &windows::Win32::UI::Accessibility::IUIAutomationElement) -> String {
    use windows::Win32::UI::Accessibility::{
        UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId,
        UIA_DocumentControlTypeId, UIA_EditControlTypeId, UIA_HyperlinkControlTypeId,
        UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId, UIA_RadioButtonControlTypeId,
        UIA_TabItemControlTypeId, UIA_TreeItemControlTypeId,
    };
    let Ok(ct) = (unsafe { el.CurrentControlType() }) else {
        return String::new();
    };
    match ct {
        x if x == UIA_ButtonControlTypeId => "button",
        x if x == UIA_TabItemControlTypeId => "tab",
        x if x == UIA_MenuItemControlTypeId => "menuitem",
        x if x == UIA_HyperlinkControlTypeId => "link",
        x if x == UIA_ListItemControlTypeId => "listitem",
        x if x == UIA_CheckBoxControlTypeId => "checkbox",
        x if x == UIA_RadioButtonControlTypeId => "radio",
        x if x == UIA_ComboBoxControlTypeId => "combobox",
        x if x == UIA_TreeItemControlTypeId => "treeitem",
        x if x == UIA_EditControlTypeId => "edit",
        x if x == UIA_DocumentControlTypeId => "document",
        _ => "",
    }
    .to_string()
}

#[cfg(target_os = "windows")]
fn find_by_identity(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    target: &ActuateTarget,
) -> Option<windows::Win32::UI::Accessibility::IUIAutomationElement> {
    use windows::Win32::UI::Accessibility::TreeScope_Descendants;
    let root = unsafe { uia.ElementFromHandle(windows::Win32::Foundation::HWND(target.hwnd as *mut _)) }.ok()?;
    let cond = unsafe { uia.CreateTrueCondition() }.ok()?;
    let all = unsafe { root.FindAll(TreeScope_Descendants, &cond) }.ok()?;
    let len = unsafe { all.Length().unwrap_or(0) }.min(512);
    let want_id = target.element.automation_id.trim();
    let want_label = target.element.label.trim();
    for i in 0..len {
        let Ok(el) = (unsafe { all.GetElement(i) }) else { continue };
        let role = role_of(&el);
        if role != target.element.role {
            continue;
        }
        let aid = unsafe { el.CurrentAutomationId().map(|b| b.to_string()).unwrap_or_default() };
        let name = unsafe { el.CurrentName().map(|b| b.to_string()).unwrap_or_default() };
        if !want_id.is_empty() {
            if aid.trim() == want_id {
                return Some(el);
            }
        } else if !want_label.is_empty() && name.trim() == want_label {
            return Some(el);
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn rect_overlap_at_least_half(a: [i32; 4], b: [i32; 4]) -> bool {
    let inter_w = (a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0]);
    let inter_h = (a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1]);
    let inter = (inter_w.max(0) as i64) * (inter_h.max(0) as i64);
    let area = (a[2].max(0) as i64) * (a[3].max(0) as i64);
    area > 0 && inter * 2 >= area
}

#[cfg(target_os = "windows")]
fn find_element(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    target: &ActuateTarget,
) -> Option<windows::Win32::UI::Accessibility::IUIAutomationElement> {
    use windows::Win32::Foundation::POINT;
    let [x, y, w, h] = target.element.rect;
    if w > 0 && h > 0 && !target.element.offscreen {
        let pt = POINT {
            x: x + w / 2,
            y: y + h / 2,
        };
        if let Ok(el) = unsafe { uia.ElementFromPoint(pt) } {
            if rect_of(&el).is_some_and(|r| rect_overlap_at_least_half(r, target.element.rect)) {
                return Some(el);
            }
        }
    }
    find_by_identity(uia, target)
}

#[cfg(target_os = "windows")]
fn realize_and_scroll(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    el: &windows::Win32::UI::Accessibility::IUIAutomationElement,
) {
    use windows::core::Interface;
    use windows::Win32::UI::Accessibility::{
        IUIAutomationScrollItemPattern, IUIAutomationScrollPattern, IUIAutomationVirtualizedItemPattern,
        UIA_ScrollItemPatternId, UIA_ScrollPatternId, UIA_VirtualizedItemPatternId,
    };
    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_VirtualizedItemPatternId) } {
        if let Ok(vp) = pat.cast::<IUIAutomationVirtualizedItemPattern>() {
            let _ = unsafe { vp.Realize() };
        }
    }
    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_ScrollItemPatternId) } {
        if let Ok(sp) = pat.cast::<IUIAutomationScrollItemPattern>() {
            let _ = unsafe { sp.ScrollIntoView() };
        }
    }

    // BN-148: 상하단 고정 배너 뒤에 걸리면 부모 ScrollPattern 으로 안전 대역 중앙으로 보정한다.
    let (Some(el_rect), Ok(walker)) = (rect_of(el), unsafe { uia.ControlViewWalker() }) else {
        return;
    };
    let Ok(parent) = (unsafe { walker.GetParentElement(el) }) else {
        return;
    };
    let Some(parent_rect) = rect_of(&parent) else {
        return;
    };
    let safe_top = parent_rect[1] + 8;
    let safe_bottom = parent_rect[1] + parent_rect[3] - 8;
    let el_bottom = el_rect[1] + el_rect[3];
    let delta = if el_rect[1] < safe_top {
        safe_top - el_rect[1]
    } else if el_bottom > safe_bottom {
        safe_bottom - el_bottom
    } else {
        0
    };
    if delta == 0 || parent_rect[3] <= 0 {
        return;
    }
    if let Ok(pat) = unsafe { parent.GetCurrentPattern(UIA_ScrollPatternId) } {
        if let Ok(sp) = pat.cast::<IUIAutomationScrollPattern>() {
            let scrollable = unsafe { sp.CurrentVerticallyScrollable().map(|b| b.as_bool()).unwrap_or(false) };
            if scrollable {
                let cur = unsafe { sp.CurrentVerticalScrollPercent().unwrap_or(0.0) };
                let pct = delta as f64 / parent_rect[3] as f64 * 100.0;
                let _ = unsafe { sp.SetScrollPercent(-1.0, (cur - pct).clamp(0.0, 100.0)) };
            }
        }
    }
}

#[cfg(target_os = "windows")]
fn pre_scroll_win32(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    target: &ActuateTarget,
) -> ActuateResult {
    let Some(el) = find_element(uia, target) else {
        return ActuateResult::error("element_not_found");
    };
    realize_and_scroll(uia, &el);
    let el = find_by_identity(uia, target).unwrap_or(el);
    let rect = rect_of(&el);
    ActuateResult {
        ok: rect.is_some(),
        dispatch_kind: "scroll".into(),
        screen_rect: rect,
        error: rect.is_none().then(|| "element_not_found".into()),
    }
}

#[cfg(target_os = "windows")]
fn hit_test_ok(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    target: &ActuateTarget,
) -> bool {
    use windows::Win32::Foundation::POINT;
    let rect = target.element.rect;
    if rect[2] <= 0 || rect[3] <= 0 {
        return false;
    }
    let pt = POINT {
        x: rect[0] + rect[2] / 2,
        y: rect[1] + rect[3] / 2,
    };
    let Ok(hit) = (unsafe { uia.ElementFromPoint(pt) }) else {
        return false;
    };
    let same_id = !target.element.automation_id.trim().is_empty()
        && unsafe { hit.CurrentAutomationId().map(|b| b.to_string()).unwrap_or_default() }.trim()
            == target.element.automation_id.trim();
    if same_id {
        return true;
    }
    rect_of(&hit).is_some_and(|hr| rect_overlap_at_least_half(hr, rect))
}

#[cfg(target_os = "windows")]
fn execute_win32(
    uia: &windows::Win32::UI::Accessibility::IUIAutomation,
    target: &ActuateTarget,
) -> ActuateResult {
    use windows::core::Interface;
    use windows::Win32::UI::Accessibility::{
        IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern, IUIAutomationLegacyIAccessiblePattern,
        IUIAutomationSelectionItemPattern, IUIAutomationTogglePattern, UIA_EditControlTypeId,
        UIA_ExpandCollapsePatternId, UIA_InvokePatternId, UIA_LegacyIAccessiblePatternId,
        UIA_SelectionItemPatternId, UIA_TogglePatternId,
    };

    let Some(el) = find_element(uia, target) else {
        return ActuateResult::error("element_not_found");
    };
    realize_and_scroll(uia, &el);
    let el = find_by_identity(uia, target).unwrap_or(el);
    let Some(rect) = rect_of(&el) else {
        return ActuateResult::error("element_not_found");
    };
    let mut hit_target = target.clone();
    hit_target.element.rect = rect;
    hit_target.element.offscreen = false;
    if !hit_test_ok(uia, &hit_target) {
        return ActuateResult {
            ok: false,
            dispatch_kind: "none".into(),
            screen_rect: Some(rect),
            error: Some("modal_occluded".into()),
        };
    }

    let ct = unsafe { el.CurrentControlType().unwrap_or_default() };
    if ct == UIA_EditControlTypeId {
        return match unsafe { el.SetFocus() } {
            Ok(()) => ActuateResult {
                ok: true,
                dispatch_kind: "set_focus".into(),
                screen_rect: Some(rect),
                error: None,
            },
            Err(_) => ActuateResult::error("actuation_failed"),
        };
    }

    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_InvokePatternId) } {
        if let Ok(p) = pat.cast::<IUIAutomationInvokePattern>() {
            if unsafe { p.Invoke() }.is_ok() {
                return ActuateResult {
                    ok: true,
                    dispatch_kind: "invoke".into(),
                    screen_rect: Some(rect),
                    error: None,
                };
            }
        }
    }
    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_SelectionItemPatternId) } {
        if let Ok(p) = pat.cast::<IUIAutomationSelectionItemPattern>() {
            if unsafe { p.Select() }.is_ok() {
                return ActuateResult {
                    ok: true,
                    dispatch_kind: "select".into(),
                    screen_rect: Some(rect),
                    error: None,
                };
            }
        }
    }
    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_TogglePatternId) } {
        if let Ok(p) = pat.cast::<IUIAutomationTogglePattern>() {
            if unsafe { p.Toggle() }.is_ok() {
                return ActuateResult {
                    ok: true,
                    dispatch_kind: "toggle".into(),
                    screen_rect: Some(rect),
                    error: None,
                };
            }
        }
    }
    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_ExpandCollapsePatternId) } {
        if let Ok(p) = pat.cast::<IUIAutomationExpandCollapsePattern>() {
            if unsafe { p.Expand() }.is_ok() {
                return ActuateResult {
                    ok: true,
                    dispatch_kind: "expand".into(),
                    screen_rect: Some(rect),
                    error: None,
                };
            }
        }
    }
    if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_LegacyIAccessiblePatternId) } {
        if let Ok(p) = pat.cast::<IUIAutomationLegacyIAccessiblePattern>() {
            if unsafe { p.DoDefaultAction() }.is_ok() {
                return ActuateResult {
                    ok: true,
                    dispatch_kind: "legacy".into(),
                    screen_rect: Some(rect),
                    error: None,
                };
            }
        }
    }
    ActuateResult::error("no_supported_pattern")
}