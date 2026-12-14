//! 실시간 UIA 프로브 요소를 StepRef 해시에 역매칭해 갈림길 바인딩을 만든다.
//! 트래커가 기록할 때와 동일한 anchor 규칙(`role:automation_id` 또는 `role:scrub_name(label)`)을 쓴다.

use std::collections::BTreeMap;

use premium_discount_app::nav::{destructive, scrub_name, Rect, Region, Role, Source, StepKind};
use premium_discount_app::{LiveForkBinding, NavTrialStore};

use crate::browser_min::ProbeElement;

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> NavTrialStore {
        let path = std::env::temp_dir().join(format!("pd-live-bind-{tag}-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        NavTrialStore::open(path)
    }

    #[test]
    fn anchor_prefers_automation_id_and_scrubs_label() {
        let el = ProbeElement {
            role: "button".into(),
            automation_id: "pay".into(),
            label: "  결제  ".into(),
            rect: [0, 0, 10, 10],
            offscreen: false,
        };
        assert_eq!(anchor_for(&el), "button:pay");
        let no_id = ProbeElement {
            automation_id: String::new(),
            ..el
        };
        assert_eq!(anchor_for(&no_id), "button:결제");
    }

    #[test]
    fn explore_and_binding_use_the_same_seed_and_match() {
        let mut store = temp_store("match");
        let t0 = 1_000;
        store
            .record_action("shop.example", StepKind::Screen, "screen-template", "Shop", None, false, t0, &[])
            .unwrap();
        let elements = vec![
            ProbeElement {
                role: "button".into(),
                automation_id: "pay".into(),
                label: "결제".into(),
                rect: [100, 200, 80, 30],
                offscreen: false,
            },
            ProbeElement {
                role: "link".into(),
                automation_id: String::new(),
                label: "장바구니".into(),
                rect: [10, 20, 60, 20],
                offscreen: false,
            },
        ];
        let explore = explore_from_elements(&store, "shop.example", false, &elements);
        assert_eq!(explore.len(), 2);
        let bindings = bind_elements(&store, "shop.example", false, &elements);
        for candidate in &explore {
            let id = premium_discount_app::nav::checkpoint_id(&candidate.step).unwrap();
            assert!(bindings.contains_key(&id), "탐색 후보가 실시간 바인딩과 같은 해시여야 한다");
        }
        let pay = bindings.values().find(|b| b.label == "결제").unwrap();
        assert_eq!(pay.screen_rect, Some([100, 200, 80, 30]));
        assert!(!pay.needs_pre_scroll);
    }

    #[test]
    fn destructive_neighbor_marks_adjacent_binding() {
        let mut store = temp_store("destructive");
        store
            .record_action("shop.example", StepKind::Screen, "screen-template", "Shop", None, false, 1_000, &[])
            .unwrap();
        let elements = vec![
            ProbeElement {
                role: "button".into(),
                automation_id: "save".into(),
                label: "저장".into(),
                rect: [100, 100, 80, 30],
                offscreen: false,
            },
            ProbeElement {
                role: "button".into(),
                automation_id: "delete".into(),
                label: "영구 삭제".into(),
                rect: [185, 100, 80, 30],
                offscreen: false,
            },
        ];
        let bindings = bind_elements(&store, "shop.example", false, &elements);
        let save = bindings.values().find(|b| b.label == "저장").unwrap();
        assert!(save.adjacent_destructive);
        let delete = bindings.values().find(|b| b.label == "영구 삭제").unwrap();
        assert!(!delete.adjacent_destructive);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeTarget {
    pub hwnd: isize,
    pub raw_exe: String,
    pub title: String,
}

pub fn anchor_for(el: &ProbeElement) -> String {
    if !el.automation_id.trim().is_empty() {
        format!("{}:{}", el.role, el.automation_id.trim())
    } else {
        format!("{}:{}", el.role, scrub_name(&el.label))
    }
}

fn region_role(role: &str) -> Role {
    match role {
        "edit" | "combobox" => Role::Input,
        "button" | "checkbox" | "radio" => Role::Button,
        "link" => Role::Link,
        "menuitem" | "tab" | "listitem" | "treeitem" => Role::Menu,
        _ => Role::Other,
    }
}

fn is_destructive(el: &ProbeElement) -> bool {
    let rect = Rect::new(0.0, 0.0, 1.0, 1.0).unwrap();
    let region = Region {
        anchor: anchor_for(el),
        role: region_role(&el.role),
        name: el.label.clone(),
        rect,
        source: Source::Tree,
        score: 1.0,
        changed: false,
        sensitive: false,
    };
    destructive(&region)
}

fn center_distance(a: &[i32; 4], b: &[i32; 4]) -> f64 {
    let ax = a[0] as f64 + a[2] as f64 / 2.0;
    let ay = a[1] as f64 + a[3] as f64 / 2.0;
    let bx = b[0] as f64 + b[2] as f64 / 2.0;
    let by = b[1] as f64 + b[3] as f64 / 2.0;
    (ax - bx).hypot(ay - by)
}

/// 프로브 요소를 현재 활성 주행의 직전 해시에 묶어 `step_id -> LiveForkBinding` 으로 만든다.
pub fn bind_elements(
    store: &NavTrialStore,
    cc: &str,
    is_browser: bool,
    elements: &[ProbeElement],
) -> BTreeMap<String, LiveForkBinding> {
    let Some((_app, prev_hash)) = store.binding_seed(cc) else {
        return BTreeMap::new();
    };
    let kind = if is_browser { StepKind::Element } else { StepKind::Region };
    let destructive_flags: Vec<bool> = elements.iter().map(is_destructive).collect();
    let mut out = BTreeMap::new();
    for (idx, el) in elements.iter().enumerate() {
        let anchor = anchor_for(el);
        let Some(step_id) = NavTrialStore::probe_step_id(kind, &prev_hash, &anchor) else {
            continue;
        };
        let adjacent_destructive = destructive_flags
            .iter()
            .enumerate()
            .any(|(j, &d)| j != idx && d && !elements[j].offscreen && center_distance(&el.rect, &elements[j].rect) <= 96.0);
        let label = scrub_name(&el.label);
        out.insert(
            step_id.clone(),
            LiveForkBinding {
                step_id,
                label: if label.trim().is_empty() { format!("{} {}", el.role, idx + 1) } else { label },
                role: el.role.clone(),
                screen_rect: (!el.offscreen).then_some(el.rect),
                needs_pre_scroll: el.offscreen,
                anchor_healed: false,
                adjacent_destructive,
            },
        );
    }
    out
}

/// 현재 프로브 요소로 콜드스타트 탐색 후보를 만든다 (기록이 없는 화면).
pub fn explore_from_elements(
    store: &NavTrialStore,
    cc: &str,
    is_browser: bool,
    elements: &[ProbeElement],
) -> Vec<premium_discount_app::nav::ExploreCandidate> {
    let Some((_app, prev_hash)) = store.binding_seed(cc) else {
        return Vec::new();
    };
    let kind = if is_browser { StepKind::Element } else { StepKind::Region };
    let mut visible: Vec<&ProbeElement> = elements
        .iter()
        .filter(|e| !e.offscreen && e.rect[2] > 0 && e.rect[3] > 0)
        .collect();
    visible.sort_by_key(|e| (e.rect[1], e.rect[0]));
    let mut out = Vec::new();
    for (idx, el) in visible.into_iter().take(4).enumerate() {
        let anchor = anchor_for(el);
        let Some(hash) = (match kind {
            StepKind::Element => premium_discount_app::nav::element_hash(&prev_hash, &anchor),
            _ => premium_discount_app::nav::region_hash(&prev_hash, &anchor),
        }) else {
            continue;
        };
        out.push(premium_discount_app::nav::ExploreCandidate {
            step: premium_discount_app::nav::StepRef {
                kind,
                hash,
                gesture: None,
            },
            score: 1.0 - idx as f32 * 0.1,
            placeholder_name: el.label.trim().is_empty(),
        });
    }
    out
}

