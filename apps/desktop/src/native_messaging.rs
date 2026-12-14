//! 브라우저 Native Messaging(stdio) 호스트.
//! Chrome/Edge 가 `--native-messaging` 인자로 이 실행 파일을 띄우면, 길이 접두 JSON 프레임을 읽어
//! query_candidates / realize_and_scroll / invoke_selector 를 UIA 로 처리한다.

use std::io::{Read, Write};

use serde_json::{json, Value};

use crate::actuator::{ActuateTarget, ActuatorWorker};
use crate::browser_min::{is_browser_exe, FocusProbeWorker};
use crate::live_bind::anchor_for;

/// 로컬 하네스 루프백 연결 검증 (V-07): 공인 WAN IP 바인딩·연결을 허용하지 않는다.
#[allow(dead_code)]
pub fn validate_local_socket(addr: &std::net::SocketAddr) -> bool {
    addr.ip().is_loopback()
}

fn read_frame() -> Option<Value> {
    let mut len_buf = [0u8; 4];
    std::io::stdin().read_exact(&mut len_buf).ok()?;
    let len = u32::from_ne_bytes(len_buf) as usize;
    if len == 0 || len > 1024 * 1024 {
        return None;
    }
    let mut buf = vec![0u8; len];
    std::io::stdin().read_exact(&mut buf).ok()?;
    serde_json::from_slice(&buf).ok()
}

fn write_frame(value: &Value) {
    let Ok(bytes) = serde_json::to_vec(value) else {
        return;
    };
    let len = (bytes.len() as u32).to_ne_bytes();
    let mut out = std::io::stdout();
    let _ = out.write_all(&len);
    let _ = out.write_all(&bytes);
    let _ = out.flush();
}

fn current_probe(probe: &FocusProbeWorker) -> Option<(isize, String, crate::browser_min::FocusProbeResult)> {
    let fg = premium_discount_app::window::foreground_window()?;
    if fg.is_current_process() {
        return None;
    }
    let raw_exe = fg.exe_name.clone().unwrap_or_default();
    let res = probe.probe(fg.hwnd, &raw_exe, &fg.title);
    Some((fg.hwnd, raw_exe, res))
}

pub fn native_messaging_main() {
    let probe = FocusProbeWorker::spawn();
    let actuator = ActuatorWorker::spawn();
    while let Some(msg) = read_frame() {
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let kind = msg.get("type").and_then(Value::as_str).unwrap_or("");
        let payload = msg.get("payload").cloned().unwrap_or(Value::Null);
        let response = match kind {
            "query_candidates" => match current_probe(&probe) {
                Some((_hwnd, raw_exe, res)) => {
                    let is_browser = is_browser_exe(&raw_exe);
                    let items: Vec<Value> = res
                        .elements
                        .iter()
                        .map(|el| {
                            json!({
                                "anchor": anchor_for(el),
                                "role": el.role,
                                "label": el.label,
                                "rect": el.rect,
                                "offscreen": el.offscreen,
                                "is_browser": is_browser,
                            })
                        })
                        .collect();
                    json!({ "id": id, "ok": true, "result": items })
                }
                None => json!({ "id": id, "ok": false, "error": "no_target" }),
            },
            "realize_and_scroll" | "invoke_selector" => {
                let anchor = payload.get("anchor").and_then(Value::as_str).unwrap_or("");
                let action = payload.get("action").and_then(Value::as_str).unwrap_or("click");
                match current_probe(&probe) {
                    Some((hwnd, _raw_exe, res)) => {
                        let found = res.elements.iter().find(|el| anchor_for(el) == anchor).cloned();
                        match found {
                            Some(element) => {
                                let target = ActuateTarget { hwnd, element };
                                let result = if kind == "realize_and_scroll" {
                                    actuator.pre_scroll(target)
                                } else {
                                    let _ = action;
                                    actuator.execute(target)
                                };
                                json!({ "id": id, "ok": result.ok, "result": result })
                            }
                            None => json!({ "id": id, "ok": false, "error": "element_not_found" }),
                        }
                    }
                    None => json!({ "id": id, "ok": false, "error": "no_target" }),
                }
            }
            _ => json!({ "id": id, "ok": false, "error": "unknown_type" }),
        };
        write_frame(&response);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_only_socket_is_allowed() {
        assert!(validate_local_socket(&"127.0.0.1:8787".parse().unwrap()));
        assert!(validate_local_socket(&"[::1]:8787".parse().unwrap()));
        assert!(!validate_local_socket(&"0.0.0.0:8787".parse().unwrap()));
        assert!(!validate_local_socket(&"8.8.8.8:8787".parse().unwrap()));
    }
}
