//! Non-blocking cross-platform focused window / browser tab & control probe.
//!
//! * Title-based `INCOGNITO_MARKERS` are ALWAYS checked BEFORE any UIA / Accessibility probe.
//! * On Windows, `IUIAutomation` runs strictly inside a dedicated COM STA worker thread behind a
//!   bounded `200ms` wait so frozen third-party windows never stall the tracker or UI (1-tick fallback to browser `cc`).
//! * Extracts lightweight focused interactive control (`role`, `id`, `label`) + shallow structure summary
//!   so checkpoints can be logged automatically without external browser extensions.

use std::sync::mpsc;
use std::time::Duration;

const BROWSER_EXES: &[&str] = &[
    "chrome",
    "msedge",
    "firefox",
    "brave",
    "arc",
    "vivaldi",
    "opera",
    "whale",
    "safari",
    "chromium",
    "zen",
    "waterfox",
];

const INCOGNITO_MARKERS: &[&str] = &[
    "incognito",
    "inprivate",
    "private browsing",
    "시크릿",
    "프라이빗",
    "사생활 보호",
    "시크릿 모드",
    "シークレット",
    "プライベート",
    "无痕",
    "無痕",
    "inkognito",
    "navigation privée",
    "navegación privada",
    "приватный",
];

const PROBE_TIMEOUT: Duration = Duration::from_millis(200);

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProbeElement {
    pub role: String,
    pub automation_id: String,
    pub label: String,
    /// 물리 픽셀 [x, y, w, h]
    pub rect: [i32; 4],
    pub offscreen: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FocusProbeResult {
    pub browser_url: Option<String>,
    pub incognito: bool,
    pub focused_role: Option<String>,
    pub focused_id: Option<String>,
    pub focused_label: Option<String>,
    pub structure_nodes: Vec<(u8, String, String)>,
    /// 실시간 해시 역매칭용 인터랙티브 요소 (최대 64개)
    pub elements: Vec<ProbeElement>,
}

pub fn is_browser_exe(raw_exe_or_cc: &str) -> bool {
    let lower = raw_exe_or_cc.trim().to_ascii_lowercase();
    let tail = lower.rsplit(['\\', '/']).next().unwrap_or(&lower).trim();
    let stem = tail
        .strip_suffix(".exe")
        .or_else(|| tail.strip_suffix(".app"))
        .unwrap_or(tail);
    if BROWSER_EXES.iter().any(|b| stem == *b || stem.starts_with(&format!("{b}-"))) {
        return true;
    }
    if let Some(canon) = premium_discount_app::schema::canonical_app_cc(raw_exe_or_cc) {
        let cstem = canon.strip_suffix(".exe").unwrap_or(&canon);
        if BROWSER_EXES.contains(&cstem) {
            return true;
        }
    }
    matches!(
        stem,
        "google chrome" | "microsoft edge" | "brave browser" | "naver whale" | "mozilla firefox"
    )
}

pub fn is_incognito_title(title: &str) -> bool {
    let lower = title.to_lowercase();
    INCOGNITO_MARKERS.iter().any(|m| lower.contains(m))
}

/// Extracts a domain-like candidate from a browser window title as a zero-TCC fallback on macOS/Linux.
pub fn title_url_hint(title: &str) -> Option<String> {
    for tok in title.split(|c: char| c.is_whitespace() || matches!(c, '|' | '·' | '(' | ')' | '[' | ']' | '<' | '>')) {
        let t = tok.trim_matches(|c: char| matches!(c, ',' | ';' | '"' | '\''));
        if let Some(rest) = t.strip_prefix("https://").or_else(|| t.strip_prefix("http://")) {
            let host = rest.split('/').next().unwrap_or("");
            if host.contains('.') && !host.contains("..") {
                return Some(t.to_string());
            }
        }
    }
    None
}

struct ProbeJob {
    hwnd: isize,
    is_browser: bool,
    title: String,
    reply: mpsc::SyncSender<FocusProbeResult>,
}

#[derive(Clone)]
pub struct FocusProbeWorker {
    tx: mpsc::SyncSender<ProbeJob>,
}

impl FocusProbeWorker {
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::sync_channel::<ProbeJob>(2);
        std::thread::Builder::new()
            .name("pd-focus-uia".into())
            .spawn(move || worker_loop(rx))
            .ok();
        Self { tx }
    }

    /// Probes the focused window with a hard `200ms` timeout (never blocks longer than 1 tick).
    pub fn probe(&self, hwnd: isize, raw_exe: &str, title: &str) -> FocusProbeResult {
        if is_incognito_title(title) {
            return FocusProbeResult { incognito: true, ..Default::default() };
        }
        let is_browser = is_browser_exe(raw_exe);
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let job = ProbeJob {
            hwnd,
            is_browser,
            title: title.to_string(),
            reply: reply_tx,
        };
        if self.tx.try_send(job).is_err() {
            return FocusProbeResult::default();
        }
        reply_rx.recv_timeout(PROBE_TIMEOUT).unwrap_or_default()
    }
}

#[cfg(target_os = "windows")]
fn worker_loop(rx: mpsc::Receiver<ProbeJob>) {
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
    use windows::Win32::UI::Accessibility::{CUIAutomation, IUIAutomation};

    let com_ok = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
    let uia: Option<IUIAutomation> = unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok() };

    while let Ok(job) = rx.recv() {
        let mut latest = job;
        while let Ok(newer) = rx.try_recv() {
            let _ = latest.reply.try_send(FocusProbeResult::default());
            latest = newer;
        }
        let res = match &uia {
            Some(u) => probe_win32(u, &latest),
            None => FocusProbeResult::default(),
        };
        let _ = latest.reply.try_send(res);
    }

    drop(uia);
    if com_ok {
        unsafe { CoUninitialize() };
    }
}

#[cfg(target_os = "windows")]
fn interactive_role(ct: windows::Win32::UI::Accessibility::UIA_CONTROLTYPE_ID) -> Option<&'static str> {
    use windows::Win32::UI::Accessibility::{
        UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId,
        UIA_HyperlinkControlTypeId, UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId,
        UIA_RadioButtonControlTypeId, UIA_TabItemControlTypeId, UIA_TreeItemControlTypeId,
    };
    match ct {
        x if x == UIA_ButtonControlTypeId => Some("button"),
        x if x == UIA_TabItemControlTypeId => Some("tab"),
        x if x == UIA_MenuItemControlTypeId => Some("menuitem"),
        x if x == UIA_HyperlinkControlTypeId => Some("link"),
        x if x == UIA_ListItemControlTypeId => Some("listitem"),
        x if x == UIA_CheckBoxControlTypeId => Some("checkbox"),
        x if x == UIA_RadioButtonControlTypeId => Some("radio"),
        x if x == UIA_ComboBoxControlTypeId => Some("combobox"),
        x if x == UIA_TreeItemControlTypeId => Some("treeitem"),
        _ => None,
    }
}

#[cfg(target_os = "windows")]
fn probe_win32(uia: &windows::Win32::UI::Accessibility::IUIAutomation, job: &ProbeJob) -> FocusProbeResult {
    use std::ffi::c_void;
    use std::time::Instant;
    use windows::core::Interface;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::Accessibility::{
        IUIAutomationValuePattern, TreeScope_Descendants, UIA_ButtonControlTypeId, UIA_DocumentControlTypeId,
        UIA_EditControlTypeId, UIA_HyperlinkControlTypeId, UIA_MenuItemControlTypeId, UIA_TabItemControlTypeId,
        UIA_ValuePatternId,
    };

    const INTERNAL_BUDGET: Duration = Duration::from_millis(160);

    if is_incognito_title(&job.title) {
        return FocusProbeResult { incognito: true, ..Default::default() };
    }

    let started = Instant::now();
    let mut out = FocusProbeResult::default();

    // 1. Focused element FIRST (O(1) IPC query; skip password inputs) before deep tree traversal.
    if let Ok(focused) = unsafe { uia.GetFocusedElement() } {
        let is_pw = unsafe { focused.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(false) };
        if !is_pw {
            if let Ok(ct) = unsafe { focused.CurrentControlType() } {
                if let Some(role) = interactive_role(ct) {
                    let aid = unsafe { focused.CurrentAutomationId().map(|b| b.to_string()).unwrap_or_default() };
                    let name = unsafe { focused.CurrentName().map(|b| b.to_string()).unwrap_or_default() };
                    out.focused_role = Some(role.into());
                    if !aid.trim().is_empty() {
                        out.focused_id = Some(aid.trim().to_string());
                    }
                    if !name.trim().is_empty() {
                        out.focused_label = Some(name.trim().to_string());
                    }
                }
            }
        }
    }

    // 2. Bounded shallow tree traversal within 160 ms internal budget.
    if started.elapsed() < INTERNAL_BUDGET {
        let hwnd = HWND(job.hwnd as *mut c_void);
        if let Ok(root) = unsafe { uia.ElementFromHandle(hwnd) } {
            if let Ok(true_cond) = unsafe { uia.CreateTrueCondition() } {
                if let Ok(all) = unsafe { root.FindAll(TreeScope_Descendants, &true_cond) } {
                    let len = unsafe { all.Length().unwrap_or(0) }.min(96);
                    for i in 0..len {
                        if started.elapsed() >= INTERNAL_BUDGET {
                            break;
                        }
                        let Ok(el) = (unsafe { all.GetElement(i) }) else { continue };
                        let Ok(ct) = (unsafe { el.CurrentControlType() }) else { continue };

                        if job.is_browser && out.browser_url.is_none() && (ct == UIA_DocumentControlTypeId || ct == UIA_EditControlTypeId) {
                            if let Ok(pat) = unsafe { el.GetCurrentPattern(UIA_ValuePatternId) } {
                                if let Ok(vp) = pat.cast::<IUIAutomationValuePattern>() {
                                    if let Ok(val) = unsafe { vp.CurrentValue() } {
                                        let raw = val.to_string();
                                        let s = raw.trim();
                                        if s.starts_with("http://")
                                            || s.starts_with("https://")
                                            || (ct == UIA_EditControlTypeId && s.contains('.') && !s.contains(' ') && s.len() <= 512)
                                        {
                                            out.browser_url = Some(s.to_string());
                                        }
                                    }
                                }
                            }
                        }

                        if out.structure_nodes.len() < 24 {
                            let role = match ct {
                                x if x == UIA_ButtonControlTypeId => "button",
                                x if x == UIA_TabItemControlTypeId => "tab",
                                x if x == UIA_MenuItemControlTypeId => "menuitem",
                                x if x == UIA_HyperlinkControlTypeId => "link",
                                x if x == UIA_EditControlTypeId => "edit",
                                x if x == UIA_DocumentControlTypeId => "document",
                                _ => "",
                            };
                            if !role.is_empty() {
                                let aid = unsafe { el.CurrentAutomationId().map(|b| b.to_string()).unwrap_or_default() };
                                out.structure_nodes.push((1, role.into(), aid));
                            }
                        }

                        if out.elements.len() < 64 {
                            if let Some(role) = interactive_role(ct) {
                                let is_pw = unsafe { el.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(false) };
                                let offscreen = unsafe { el.CurrentIsOffscreen().map(|b| b.as_bool()).unwrap_or(false) };
                                if !is_pw {
                                    let rect = unsafe { el.CurrentBoundingRectangle().ok() };
                                    let (x, y, w, h) = rect.map_or((0, 0, 0, 0), |r| {
                                        (r.left, r.top, (r.right - r.left).max(0), (r.bottom - r.top).max(0))
                                    });
                                    if (w > 0 && h > 0) || offscreen {
                                        let aid = unsafe { el.CurrentAutomationId().map(|b| b.to_string()).unwrap_or_default() };
                                        let name = unsafe { el.CurrentName().map(|b| b.to_string()).unwrap_or_default() };
                                        out.elements.push(ProbeElement {
                                            role: role.into(),
                                            automation_id: aid.trim().to_string(),
                                            label: name.trim().to_string(),
                                            rect: [x, y, w, h],
                                            offscreen,
                                        });
                                    }
                                }
                            }
                        }
                        if job.is_browser && out.browser_url.is_some() && out.structure_nodes.len() >= 12 {
                            break;
                        }
                    }
                }
            }
        }
    }

    if out.browser_url.is_none() && job.is_browser {
        out.browser_url = title_url_hint(&job.title);
    }

    out
}

#[cfg(any(not(target_os = "windows"), test))]
pub(crate) fn fallback_structure_and_focus_from_title(
    title: &str,
    is_browser: bool,
    browser_url: Option<&str>,
) -> (Vec<(u8, String, String)>, Option<String>, Option<String>) {
    let clean = title.trim();
    if clean.is_empty() {
        return (Vec::new(), None, None);
    }
    let role = if is_browser || browser_url.is_some() {
        "document"
    } else {
        "window"
    };
    let nodes = vec![(1u8, role.to_string(), String::new())];
    (nodes, Some(role.to_string()), Some(clean.chars().take(80).collect()))
}

#[cfg(not(target_os = "windows"))]
fn worker_loop(rx: mpsc::Receiver<ProbeJob>) {
    while let Ok(job) = rx.recv() {
        let incognito = is_incognito_title(&job.title);
        let browser_url = if !incognito && job.is_browser {
            title_url_hint(&job.title)
        } else {
            None
        };
        let (structure_nodes, focused_role, focused_label) = if incognito {
            (Vec::new(), None, None)
        } else {
            fallback_structure_and_focus_from_title(&job.title, job.is_browser, browser_url.as_deref())
        };
        let _ = job.reply.try_send(FocusProbeResult {
            browser_url,
            incognito,
            structure_nodes,
            focused_role,
            focused_id: None,
            focused_label,
            elements: Vec::new(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_browsers_and_incognito_titles_first() {
        assert!(is_browser_exe("chrome.exe"));
        assert!(is_browser_exe("msedge.exe"));
        assert!(is_browser_exe("Google Chrome.app"));
        assert!(!is_browser_exe("code.exe"));

        assert!(is_incognito_title("New Tab - Google Chrome (Incognito)"));
        assert!(is_incognito_title("새 시크릿 창 - Chrome"));
        assert!(is_incognito_title("InPrivate - Microsoft Edge"));
        assert!(is_incognito_title("Private Browsing - Firefox"));
        assert!(!is_incognito_title("GitHub - Google Chrome"));
    }

    #[test]
    fn worker_never_blocks_past_timeout_and_respects_incognito() {
        let w = FocusProbeWorker::spawn();
        let res = w.probe(0, "chrome.exe", "Secret - Incognito");
        assert!(res.incognito);
        assert!(res.browser_url.is_none());

        // Non-existent HWND cleanly falls back without blocking
        let normal = w.probe(0, "notepad.exe", "notes.txt");
        assert!(!normal.incognito);

        let (nodes, role, label) = fallback_structure_and_focus_from_title("Checkout Page", true, Some("https://shop.example/pay"));
        assert_eq!(nodes.len(), 1);
        assert_eq!(role.as_deref(), Some("document"));
        assert_eq!(label.as_deref(), Some("Checkout Page"));
    }
}
