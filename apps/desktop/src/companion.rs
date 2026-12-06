//! Companion process integration (`raon-zena`, `louis-vision`) with cross-platform
//! EXE_SUFFIX sidecar validation and Linux AppImage `pd-app.json` safety guard.

use premium_discount_app::window::VisibleWindowEntry;
use serde::Serialize;

const COMPANION_EXES: &[(&str, &str)] = &[
    ("raon-zena", "Raon Zena"),
    ("louis-vision", "Louis Vision"),
];

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct CompanionStatus {
    pub detected: bool,
    pub name: Option<String>,
    pub yielded: bool,
}

/// Detects an active companion overlay window without spawning external enumeration processes.
pub fn detect_companion(visible: &[VisibleWindowEntry]) -> CompanionStatus {
    for w in visible {
        let Some(exe) = w.info.exe_name.as_deref() else { continue };
        let lower = exe.trim().to_ascii_lowercase();
        let stem = lower.strip_suffix(".exe").unwrap_or(&lower);
        if let Some((_, display)) = COMPANION_EXES.iter().find(|(k, _)| stem.starts_with(k)) {
            return CompanionStatus {
                detected: true,
                name: Some((*display).to_string()),
                yielded: false,
            };
        }
    }
    CompanionStatus::default()
}

/// Returns `false` inside ephemeral Linux AppImage mounts (`$APPIMAGE` set), preventing stale
/// `/tmp/.mount_*` paths from being written into persistent `pd-app.json` companion manifests.
pub fn pd_app_manifest_allowed_env(appimage: Option<&std::ffi::OsStr>) -> bool {
    appimage.is_none_or(|v| v.is_empty())
}

pub fn pd_app_manifest_allowed() -> bool {
    pd_app_manifest_allowed_env(std::env::var_os("APPIMAGE").as_deref())
}

/// Resolves the sidecar binary path next to the current executable using `std::env::consts::EXE_SUFFIX`.
pub fn expected_sidecar_name(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_app::window::{PxRect, WindowInfo};

    #[test]
    fn detects_companion_and_guards_appimage() {
        let entry = VisibleWindowEntry {
            info: WindowInfo {
                hwnd: 1,
                pid: 42,
                exe_path: None,
                exe_name: Some("raon-zena.exe".into()),
                title: "Raon Zena".into(),
            },
            class_name: "winit".into(),
            rect: PxRect::new(0, 0, 200, 100),
            ex_style: 0,
            display_affinity: 0,
        };
        let st = detect_companion(&[entry]);
        assert!(st.detected);
        assert_eq!(st.name.as_deref(), Some("Raon Zena"));

        assert!(pd_app_manifest_allowed_env(None));
        assert!(!pd_app_manifest_allowed_env(Some(std::ffi::OsStr::new("/tmp/AppRun.AppImage"))));
        let expected = format!("premium-discount-mcp{}", std::env::consts::EXE_SUFFIX);
        assert_eq!(expected_sidecar_name("premium-discount-mcp"), expected);
    }
}
