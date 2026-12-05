//! 후보 영역과 합치기

use serde::{Deserialize, Serialize};

/// 겹친 후보를 하나로 보는 IoU (noto-sandbox 의 타일 스캔 NMS 와 같은 값)
pub const MERGE_IOU: f32 = 0.4;
/// 이벤트 후보의 넓이 중 이만큼 이상이 트리 · 비전 영역 안에 들었으면 따로 남기지 않고 그 영역이 바뀐 것으로 본다
/// (큰 카드 안의 작은 숫자만 바뀐 경우, [`merge_absorbing`])
pub const CONTAIN_ABSORB: f32 = 0.70;

/// 영역의 종류
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Input,
    Button,
    Link,
    Menu,
    Text,
    Image,
    Other,
}

impl Role {
    /// 같은 등급 안에서 앞 번호를 받는 순서 (입력 → 버튼 → 링크 → 메뉴 → 본문 → 그림 → 기타)
    pub(crate) fn priority(self) -> u8 {
        match self {
            Role::Input => 0,
            Role::Button => 1,
            Role::Link => 2,
            Role::Menu => 3,
            Role::Text => 4,
            Role::Image => 5,
            Role::Other => 6,
        }
    }

    /// 화면에 보이는 종류 이름
    pub fn label(self) -> &'static str {
        match self {
            Role::Input => "입력창",
            Role::Button => "버튼",
            Role::Link => "링크",
            Role::Menu => "메뉴",
            Role::Text => "본문",
            Role::Image => "그림",
            Role::Other => "영역",
        }
    }
}

/// 후보를 낸 곳. 겹치면 트리 > 비전 > 이벤트 순으로 남긴다
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// 접근성 트리 (웹 DOM · ARIA, 앱 UIA): 역할과 이름을 안다
    Tree,
    /// 비전 (SigLIP2 앵커 + 잉크): 종류와 경계만 안다
    Vision,
    /// 이벤트 카메라 · form change: 바뀐 곳만 안다
    Event,
}

impl Source {
    fn rank(self) -> u8 {
        match self {
            Source::Tree => 0,
            Source::Vision => 1,
            Source::Event => 2,
        }
    }
}

/// 창 기준 상대 좌표 (0 ~ 1)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    /// 창 밖으로 나간 부분은 잘라 낸다. 넓이가 없으면 None
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Option<Rect> {
        if ![x, y, w, h].iter().all(|v| v.is_finite()) {
            return None;
        }
        let (x0, y0) = (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0));
        let (x1, y1) = ((x + w).clamp(0.0, 1.0), (y + h).clamp(0.0, 1.0));
        (x1 > x0 && y1 > y0).then(|| Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        })
    }

    pub fn area(&self) -> f32 {
        self.w * self.h
    }

    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w / 2.0, self.y + self.h / 2.0)
    }

    fn overlap(&self, other: &Rect) -> f32 {
        let ix = ((self.x + self.w).min(other.x + other.w) - self.x.max(other.x)).max(0.0);
        let iy = ((self.y + self.h).min(other.y + other.h) - self.y.max(other.y)).max(0.0);
        ix * iy
    }

    pub fn iou(&self, other: &Rect) -> f32 {
        let inter = self.overlap(other);
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }

    /// 이 사각형의 넓이 중 `outer` 안에 든 몫 (0 ~ 1). IoU 와 달리 작은 사각형이 큰 사각형 안에 들면 1 이다
    pub fn containment(&self, outer: &Rect) -> f32 {
        let area = self.area();
        if area <= 0.0 {
            0.0
        } else {
            self.overlap(outer) / area
        }
    }

    /// 두 중심 사이의 거리 (창 기준)
    pub fn center_distance(&self, other: &Rect) -> f32 {
        let ((ax, ay), (bx, by)) = (self.center(), other.center());
        (ax - bx).hypot(ay - by)
    }

    /// `frame`(창 기준) 안쪽 화면에서 0 ~ 1 로 잰 사각형을 창 기준으로 옮긴다: iframe · 기기 에뮬레이터 · 원격 화면처럼 줄이거나
    /// 옮겨 그린 안쪽 화면의 트리 좌표를 배지 · 클릭 자리로. 창 밖은 잘라 낸다
    pub fn within(&self, frame: &Rect) -> Option<Rect> {
        Rect::new(frame.x + self.x * frame.w, frame.y + self.y * frame.h, self.w * frame.w, self.h * frame.h)
    }
}

/// `target` 의 넓이 중 `covers`(고정 머리 · 바닥 띠, 떠 있는 배너) 아래 든 몫 (0 ~ 1). 덮개끼리 겹쳐도 한 번만 센다 (좌표 압축).
/// WCAG 2.2 SC 2.4.11 (초점이 가려지지 않음): 초점 받은 영역이 1.0 이면 남김없이 가려졌다
pub fn obscured_ratio(target: &Rect, covers: &[Rect]) -> f32 {
    let area = target.area();
    if area <= 0.0 {
        return 0.0;
    }
    let clip = |c: &Rect| -> Option<(f32, f32, f32, f32)> {
        let (x0, y0) = (c.x.max(target.x), c.y.max(target.y));
        let (x1, y1) = ((c.x + c.w).min(target.x + target.w), (c.y + c.h).min(target.y + target.h));
        (x1 > x0 && y1 > y0).then_some((x0, y0, x1, y1))
    };
    let clipped: Vec<(f32, f32, f32, f32)> = covers.iter().filter_map(clip).collect();
    if clipped.is_empty() {
        return 0.0;
    }
    let mut xs: Vec<f32> = clipped.iter().flat_map(|c| [c.0, c.2]).collect();
    let mut ys: Vec<f32> = clipped.iter().flat_map(|c| [c.1, c.3]).collect();
    xs.sort_by(f32::total_cmp);
    xs.dedup();
    ys.sort_by(f32::total_cmp);
    ys.dedup();
    let mut covered = 0.0f32;
    for x in xs.windows(2) {
        for y in ys.windows(2) {
            let (mx, my) = ((x[0] + x[1]) / 2.0, (y[0] + y[1]) / 2.0);
            if clipped.iter().any(|c| c.0 <= mx && mx <= c.2 && c.1 <= my && my <= c.3) {
                covered += (x[1] - x[0]) * (y[1] - y[0]);
            }
        }
    }
    (covered / area).clamp(0.0, 1.0)
}

/// 가려진 `target` 이 덮개 사이로 보이게 할 세로 이동 (창 높이 비율). 내용을 내리면 +, 올리면 − 다: 위쪽 띠(가운데가 창 위 절반)
/// 밑이면 그 띠의 아래 끝까지 내리고, 아래쪽 띠 밑이면 그 띠의 위 끝까지 올린다. 가리지 않았으면 `Some(0.0)`, 띠 사이 틈이
/// `target` 보다 좁아 어느 쪽으로도 다 보이게 할 수 없으면 `None`
pub fn unobscure_scroll(target: &Rect, covers: &[Rect]) -> Option<f32> {
    let hit: Vec<&Rect> = covers.iter().filter(|c| c.overlap(target) > 0.0).collect();
    if hit.is_empty() {
        return Some(0.0);
    }
    let top_edge = covers.iter().filter(|c| c.center().1 < 0.5).map(|c| c.y + c.h).fold(0.0f32, f32::max);
    let bottom_edge = covers.iter().filter(|c| c.center().1 >= 0.5).map(|c| c.y).fold(1.0f32, f32::min);
    if bottom_edge - top_edge < target.h {
        return None;
    }
    let (t0, t1) = (target.y, target.y + target.h);
    Some(if t0 < top_edge {
        top_edge - t0
    } else if t1 > bottom_edge {
        bottom_edge - t1
    } else {
        0.0
    })
}

/// 가려진 `target` 이 왼쪽 · 오른쪽 고정 열(`position: sticky` 첫 열 · 끝 열) 사이로 보이게 할 가로 이동 (창 너비 비율).
/// 내용을 오른쪽으로 밀면 +(가로 스크롤을 왼쪽으로), 왼쪽으로 밀면 − 다: 왼쪽 열(가운데가 창 왼쪽 절반) 밑이면 그 열의 오른쪽 끝까지
/// 밀고, 오른쪽 열 밑이면 그 열의 왼쪽 끝까지 당긴다. 가리지 않았으면 `Some(0.0)`, 열 사이 틈이 `target` 보다 좁으면 `None`
/// ([`unobscure_scroll`] 의 가로 판)
pub fn unobscure_scroll_x(target: &Rect, covers: &[Rect]) -> Option<f32> {
    let hit: Vec<&Rect> = covers.iter().filter(|c| c.overlap(target) > 0.0).collect();
    if hit.is_empty() {
        return Some(0.0);
    }
    let left_edge = covers.iter().filter(|c| c.center().0 < 0.5).map(|c| c.x + c.w).fold(0.0f32, f32::max);
    let right_edge = covers.iter().filter(|c| c.center().0 >= 0.5).map(|c| c.x).fold(1.0f32, f32::min);
    if right_edge - left_edge < target.w {
        return None;
    }
    let (t0, t1) = (target.x, target.x + target.w);
    Some(if t0 < left_edge {
        left_edge - t0
    } else if t1 > right_edge {
        right_edge - t1
    } else {
        0.0
    })
}

/// Monotonically non-increasing visual/sensory trust upper bound under local `PartialRedaction`
/// and `position: sticky` first-column occlusion (`BN-165`): redacting pixels or hiding target area
/// behind sticky headers reduces trusted signal ceiling cleanly without abrupt inversion.
pub fn sensory_trust_bound(base_trust: f32, redacted_fraction: f32, sticky_occluded_ratio: f32) -> f32 {
    let base = if base_trust.is_finite() { base_trust.clamp(0.0, 1.0) } else { 0.0 };
    let red = if redacted_fraction.is_finite() { redacted_fraction.clamp(0.0, 1.0) } else { 1.0 };
    let occ = if sticky_occluded_ratio.is_finite() { sticky_occluded_ratio.clamp(0.0, 1.0) } else { 1.0 };
    let visible_fraction = ((1.0 - red) * (1.0 - occ)).clamp(0.0, 1.0);
    base * visible_fraction
}

/// 들여쓰기 나무의 마디 하나 ([`indent_tree`])
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndentNode {
    /// 1 부터의 깊이 (맨 바깥 글이 1)
    pub depth: u8,
    /// 부모 글의 번호 (`regions` 안, 맨 바깥이면 None)
    pub parent: Option<usize>,
}

/// 같은 들여쓰기 단계로 보는 왼쪽 끝의 차이 (창 너비 비율, 1920 px 창에서 약 8 px)
const INDENT_TOLERANCE: f32 = 0.004;

/// 들여쓰기로만 나타낸 답글 나무를 되살린다. 이슈 트래커 · 포럼의 대댓글이 모두 같은 `<div>` 평면 마크업이고 왼쪽 여백(24 px 의 배수)으로만
/// 누구에 대한 답인지 보일 때, 읽는 순서로 놓인 글 영역의 왼쪽 끝에서 깊이와 부모를 낸다. 왼쪽 끝을 [`INDENT_TOLERANCE`] 안에서 묶은
/// 무리의 평균이 단계이고, 들여쓰기 한 칸은 단계 사이 간격에서 어림한다([`indent_unit`]). 깊이는 가장 바깥 단계에서 몇 칸인가 + 1
/// 이다(중간 단계가 화면에 없어도 칸 수로 센다). 부모는 거슬러 올라가며 처음 만나는 더 얕은 글이다(그보다 앞의 글은 다른 줄기다)
pub fn indent_tree(regions: &[Region]) -> Vec<IndentNode> {
    let mut lefts: Vec<f32> = regions.iter().map(|r| r.rect.x).collect();
    lefts.sort_by(f32::total_cmp);
    // (합, 수): 무리의 평균에서 허용 오차 안이면 같은 단계
    let mut levels: Vec<(f32, f32)> = Vec::new();
    for x in lefts {
        match levels.last_mut() {
            Some((sum, n)) if x - *sum / *n <= INDENT_TOLERANCE => {
                *sum += x;
                *n += 1.0;
            }
            _ => levels.push((x, 1.0)),
        }
    }
    let centers: Vec<f32> = levels.iter().map(|(sum, n)| sum / n).collect();
    let base = centers.first().copied().unwrap_or(0.0);
    let unit = indent_unit(&centers);
    let mut out: Vec<IndentNode> = Vec::with_capacity(regions.len());
    for r in regions {
        let steps = unit.map_or(0.0, |u| ((r.rect.x - base) / u).round().max(0.0));
        let depth = (steps as u32 + 1).min(u32::from(u8::MAX)) as u8;
        let parent = (0..out.len()).rev().find(|&j| out[j].depth < depth);
        out.push(IndentNode { depth, parent });
    }
    out
}

/// 들여쓰기 한 칸 (단계 평균 `centers`, 오름차순): 가장 작은 간격의 1.5배 안인 간격들의 가운데 값으로 어림하고, 단계마다 칸 수를 정한 뒤
/// 최소제곱으로 다듬는다 (픽셀 반올림 흔들림이 한 간격을 줄여도 먼 단계의 칸 수가 밀리지 않게). 단계가 하나면 None
fn indent_unit(centers: &[f32]) -> Option<f32> {
    let gaps: Vec<f32> = centers.windows(2).map(|w| w[1] - w[0]).collect();
    let min = gaps.iter().copied().fold(f32::INFINITY, f32::min);
    if !min.is_finite() || min <= 0.0 {
        return None;
    }
    let mut near: Vec<f32> = gaps.iter().copied().filter(|g| *g <= 1.5 * min).collect();
    near.sort_by(f32::total_cmp);
    let rough = near[near.len() / 2];
    let base = centers[0];
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for c in centers {
        let k = ((c - base) / rough).round();
        num += k * (c - base);
        den += k * k;
    }
    Some(if den > 0.0 { num / den } else { rough })
}

/// 열린 모달 밖의 후보를 뺀다. `inert` · native `<dialog>` 없이 뜬 모달에서도 배지가 바닥 페이지(뒤의 꼬리말 링크 …)로 새지
/// 않게, 넓이의 [`CONTAIN_ABSORB`] 이상이 모달 사각형 안에 든 후보만 남긴다. 모달이 어디인지(dialog 역할 · 스크림 · 비전)는 부르는
/// 쪽이 정한다
pub fn inside_modal(regions: Vec<Region>, modal: &Rect) -> Vec<Region> {
    regions.into_iter().filter(|r| r.rect.containment(modal) >= CONTAIN_ABSORB).collect()
}

/// 바닥 후보의 넓이 중 이만큼 이상이 덮개 층 밑에 들면 층에 갇힌 것이다 ([`above_layer`])
pub const LAYER_BLOCKS: f32 = 0.70;

/// 위치 단서 `anchor` 가 `layer` 의 자손인가 (웹 ARIA 경로 · 앱 경로의 `>` · `/` 경계)
fn descends_from(anchor: &str, layer: &str) -> bool {
    !layer.is_empty() && anchor.strip_prefix(layer).is_some_and(|rest| rest.starts_with(['>', '/']))
}

/// 맨 위 덮개 층(`role="dialog"` · `inert` 없이 화면을 덮은 스크림 · 가림막 div) 밑에 갇힌 후보를 뺀다. 층에 그려진 컨트롤(닫기 ·
/// 계속 읽기: 위치 단서가 `layer_anchor` 의 자손인 트리 후보)은 남기고, 층 자신(덮개 바탕)은 뺀다. 그 밖의 후보는 넓이의
/// [`LAYER_BLOCKS`] 이상이 `layer` 밑에 들면 뺀다(화면 읽기의 가상 커서는 읽어도 누를 수 없다). 비전 · 이벤트 후보는 화면에 그려진
/// 것을 읽었으므로 남긴 층 컨트롤과 같은 자리면(IoU [`MERGE_IOU`] 이상이거나 넓이의 [`CONTAIN_ABSORB`] 이상이 그 안) 남긴다.
/// 사각형만 보는 [`inside_modal`] 과 달리 덮개 사각형 안의 바닥 본문을 남기지 않고, 덮개 상자 밖(화면 구석)의 닫기도 놓치지 않는다.
/// 층이 어디인지(맨 위 Z 순서 · 적중 시험)는 부르는 쪽이 정한다
pub fn above_layer(regions: Vec<Region>, layer_anchor: &str, layer: &Rect) -> Vec<Region> {
    let member = |r: &Region| r.source == Source::Tree && descends_from(&r.anchor, layer_anchor);
    let controls: Vec<Rect> = regions.iter().filter(|r| member(r)).map(|r| r.rect).collect();
    regions
        .into_iter()
        .filter(|r| {
            if member(r) {
                return true;
            }
            if r.source == Source::Tree && r.anchor == layer_anchor {
                return false;
            }
            let drawn_on_layer = r.source != Source::Tree && controls.iter().any(|c| r.rect.iou(c) >= MERGE_IOU || r.rect.containment(c) >= CONTAIN_ABSORB);
            drawn_on_layer || obscured_ratio(&r.rect, std::slice::from_ref(layer)) < LAYER_BLOCKS
        })
        .collect()
}

/// 후보 영역 하나
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Region {
    /// 위치 단서: 웹은 ARIA 경로, 앱은 UIA AutomationId, 비전은 격자 칸. 같은 화면에서 같은 영역이면 같은 값
    pub anchor: String,
    pub role: Role,
    /// 트리가 준 이름. 비전 · 이벤트 후보는 비어 있다
    pub name: String,
    pub rect: Rect,
    pub source: Source,
    /// 비전 · 이벤트 후보의 확신 (트리는 1)
    pub score: f32,
    /// 이벤트 카메라 · form change 가 이 영역이 바뀌었다고 알렸다
    #[serde(default)]
    pub changed: bool,
    /// 개인정보 칸: 비밀번호 입력, 결제 정보 칸 등 (트리가 알려 준다. 예: `type=password`, `autocomplete="cc-*"`)
    #[serde(default)]
    pub sensitive: bool,
}

/// 개인정보 화면인가: 비밀번호 · 결제 정보 칸이 하나라도 있으면 그렇다. 이런 화면은 접근성 트리로만 번호를 매기고,
/// 비전 · 클라우드 결정 · 행동 기록 · 지도 올리기를 하지 않는다([`merge`] 와 [`crate::NavMap::from_regions`] 가 지킨다)
pub fn sensitive_screen(regions: &[Region]) -> bool {
    regions.iter().any(|r| r.sensitive)
}

impl Region {
    /// 번호 목록에 보일 이름. 트리가 이름을 주지 않았으면 "오른쪽 위 버튼"처럼 위치와 종류로 붙인다
    pub fn display_name(&self) -> String {
        let name = self.name.trim();
        if !name.is_empty() {
            return name.to_string();
        }
        format!("{} {}", position_words(&self.rect), self.role.label())
    }
}

/// 영역 중심이 창의 어느 쪽인지 (가로 · 세로를 셋으로 나눔)
fn position_words(rect: &Rect) -> &'static str {
    let (cx, cy) = rect.center();
    let col = if cx < 1.0 / 3.0 { 0 } else if cx > 2.0 / 3.0 { 2 } else { 1 };
    let row = if cy < 1.0 / 3.0 { 0 } else if cy > 2.0 / 3.0 { 2 } else { 1 };
    match (row, col) {
        (0, 0) => "왼쪽 위",
        (0, 1) => "위",
        (0, _) => "오른쪽 위",
        (1, 0) => "왼쪽",
        (1, 1) => "가운데",
        (1, _) => "오른쪽",
        (_, 0) => "왼쪽 아래",
        (_, 1) => "아래",
        _ => "오른쪽 아래",
    }
}

/// 그림 · 영상 파일의 확장자 (소문자)
const MEDIA_EXTENSIONS: [&str; 17] = ["jpg", "jpeg", "png", "gif", "webp", "heic", "heif", "bmp", "tif", "tiff", "svg", "avif", "mp4", "mov", "avi", "webm", "mkv"];
/// 대체 글이 아닌 자리표시 낱말 (뒤에 번호 · 날짜가 붙어도 같다)
const PLACEHOLDER_WORDS: [&str; 18] = [
    "image", "img", "photo", "picture", "pic", "untitled", "graphic", "figure", "thumbnail", "thumb", "screenshot", "screen shot", "그림", "사진", "이미지", "썸네일",
    "제목 없음", "스크린샷",
];

/// 카메라 · 메신저가 붙인 일련번호: 글자 2 ~ 10개 + (`_` · `-`) + 숫자 4개 이상, 그 뒤 (`_` · `-`) + 글자 3개 이하 + 숫자 묶음
/// (`dsc01234` · `pxl_20240102_103000123` · `kakaotalk_20240102_103000123` · `img-20240102-wa0003`)
fn camera_serial(n: &str) -> bool {
    let b = n.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_lowercase() {
        i += 1;
    }
    if !(2..=10).contains(&i) {
        return false;
    }
    if i < b.len() && matches!(b[i], b'_' | b'-') {
        i += 1;
    }
    let d0 = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i - d0 < 4 {
        return false;
    }
    while i < b.len() {
        if !matches!(b[i], b'_' | b'-') {
            return false;
        }
        i += 1;
        let l0 = i;
        while i < b.len() && b[i].is_ascii_lowercase() {
            i += 1;
        }
        let g0 = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if g0 - l0 > 3 || i == g0 {
            return false;
        }
    }
    true
}

/// 이름이 대체 글이 아니라 자리표시인가 (WCAG 실패 사례 F30: 파일 이름이나 'image' 같은 자리표시를 그림의 대체 글로 쓴 것). 그림 · 영상
/// 파일 이름(`IMG_8841.jpg` · `봄 신상.png`), 카메라 · 메신저 일련번호(`DSC01234` · `KakaoTalk_20240102_103000123`), 자리표시 낱말과 그
/// 번호 · 날짜(`image (3)` · `그림 1` · `Screenshot 2024-03-02 at 10.15.32`), 16진 · UUID 문자열이 그렇다. "Room 101" · "iPhone 15" ·
/// "보고서.pdf" · "그림자 효과" 같은 보통 이름은 아니다
pub fn placeholder_name(name: &str) -> bool {
    let n = name.trim().to_lowercase();
    if n.is_empty() {
        return false;
    }
    if n.rsplit_once('.').is_some_and(|(stem, ext)| !stem.is_empty() && MEDIA_EXTENSIONS.contains(&ext)) {
        return true;
    }
    if camera_serial(&n) {
        return true;
    }
    let numbering = |rest: &str| {
        let rest = rest.replace(" at ", " ").replace("오전", "").replace("오후", "");
        rest.chars().all(|c| c.is_ascii_digit() || " _-()[].:#".contains(c))
    };
    if PLACEHOLDER_WORDS.iter().any(|w| n.strip_prefix(w).is_some_and(numbering)) {
        return true;
    }
    let hex = n.chars().filter(char::is_ascii_hexdigit).count();
    hex >= 16 && n.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
}

/// 후보를 하나로 합친다. 겹친(IoU ≥ `iou`) 후보는 트리 > 비전 > 이벤트, 같은 출처면 확신이 높은 것 하나만 남긴다.
/// 이벤트 후보는 남은 영역과 겹치면 그 영역에 `changed` 만 표시하고, 겹치는 영역이 없을 때만 "바뀐 영역"으로 남는다.
/// 개인정보 화면([`sensitive_screen`])이면 트리 후보만 남긴다. 결과는 입력 순서를 따른다.
pub fn merge(candidates: Vec<Region>, iou: f32) -> Vec<Region> {
    merge_with(candidates, iou, None)
}

/// [`merge`] 에 포함률 흡수를 더한 것: 어떤 영역과도 IoU 로 겹치지 않는 이벤트 후보라도 넓이의 `contain` 몫 이상이 남은 트리 · 비전
/// 영역 안에 들었으면 "바뀐 영역"으로 따로 남기지 않고 그 영역(여럿이면 가장 작은 것)에 `changed` 만 표시한다. 큰 카드 안의 작은
/// 숫자만 바뀌어도 카드가 바뀐 것으로 보이고, 번호가 조각나지 않는다. 무점멸 번호([`crate::StickyNumberer`])가 쓴다
pub fn merge_absorbing(candidates: Vec<Region>, iou: f32, contain: f32) -> Vec<Region> {
    merge_with(candidates, iou, Some(contain))
}

fn merge_with(candidates: Vec<Region>, iou: f32, contain: Option<f32>) -> Vec<Region> {
    let candidates = if sensitive_screen(&candidates) {
        candidates.into_iter().filter(|c| c.source == Source::Tree).collect()
    } else {
        candidates
    };
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        let (ra, rb) = (&candidates[a], &candidates[b]);
        ra.source
            .rank()
            .cmp(&rb.source.rank())
            .then(rb.score.total_cmp(&ra.score))
            .then(a.cmp(&b))
    });
    let mut kept: Vec<usize> = Vec::new();
    let mut changed = vec![false; candidates.len()];
    // 이름 없는 트리 영역이 물려받은 비전 후보 (owner-drawn 트리 · 직접 그린 목록: UIA 가 역할만 주고 이름은 비운다). 파일 이름 같은
    // 자리표시 이름([`placeholder_name`]: 대체 글 없는 그림에 화면 읽기가 읽어 주는 IMG_8841.jpg)도 이름이 없는 것으로 본다
    let mut named_by: Vec<Option<usize>> = vec![None; candidates.len()];
    // 역할 없는 트리 영역(클릭 처리기만 단 div: UIA 가 Group · Custom 으로 준다)이 물려받은 비전 후보
    let mut typed_by: Vec<Option<usize>> = vec![None; candidates.len()];
    for i in order {
        let c = &candidates[i];
        let overlap: Vec<usize> = kept.iter().copied().filter(|&k| candidates[k].rect.iou(&c.rect) >= iou).collect();
        // 같은 자리를 비전이 읽은 이름이 있으면, 이름 없는(자리표시 이름의) 트리 영역이 그 이름을 받는다 (비전은 점수 높은 것부터 온다)
        if c.source == Source::Vision && !c.name.trim().is_empty() {
            for &k in &overlap {
                let unnamed = candidates[k].name.trim().is_empty() || placeholder_name(&candidates[k].name);
                if candidates[k].source == Source::Tree && unnamed && named_by[k].is_none() {
                    named_by[k] = Some(i);
                }
            }
        }
        // 같은 자리를 비전이 버튼 · 입력 칸 · 링크 … 로 알아보았으면, 역할 없는 트리 영역이 그 역할을 받는다 (끌어다 놓기 상자)
        if c.source == Source::Vision && c.role != Role::Other {
            for &k in &overlap {
                if candidates[k].source == Source::Tree && candidates[k].role == Role::Other && typed_by[k].is_none() {
                    typed_by[k] = Some(i);
                }
            }
        }
        // 이벤트는 트리 · 비전 다음에 오므로 이때 남은 영역은 모두 정해져 있다
        let parent = contain.filter(|_| overlap.is_empty() && c.source == Source::Event).and_then(|contain| {
            kept.iter()
                .copied()
                .filter(|&k| candidates[k].source != Source::Event && c.rect.containment(&candidates[k].rect) >= contain)
                .min_by(|&a, &b| candidates[a].rect.area().total_cmp(&candidates[b].rect.area()))
        });
        if let Some(k) = parent {
            changed[k] = true;
        } else if overlap.is_empty() {
            kept.push(i);
            changed[i] |= c.changed || c.source == Source::Event;
        } else if c.source == Source::Event || c.changed {
            for k in overlap {
                changed[k] = true;
            }
        }
    }
    kept.sort_unstable();
    kept.into_iter()
        .map(|i| {
            let mut r = candidates[i].clone();
            r.changed = changed[i];
            if let Some(v) = named_by[i] {
                r.name = candidates[v].name.clone();
            }
            if let Some(v) = typed_by[i] {
                r.role = candidates[v].role;
            }
            if r.source == Source::Event {
                r.role = Role::Other;
            }
            r
        })
        .collect()
}

/// 틀(단 · 칸 · 본문 상자) 밖으로 넘친 상자: (상자 번호, 넘친 가로 길이, 창 · 쪽 기준). 상자는 왼쪽 끝이 든 틀(세로로도 겹치는 것)에
/// 속하고, 그 틀의 오른쪽 끝을 `tolerance` 넘게 넘으면 넘침이다. 텍스트만 읽는 스크린리더로는 알 수 없는 조판 결함(Overfull \hbox 로
/// 단 경계를 넘은 수식)을 비전 상자로 찾는다. 어느 틀에도 들지 않는 상자는 건너뛴다
pub fn overflowing(boxes: &[Rect], frames: &[Rect], tolerance: f32) -> Vec<(usize, f32)> {
    boxes
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let (cy0, cy1) = (b.y, b.y + b.h);
            let frame = frames.iter().find(|f| b.x >= f.x && b.x < f.x + f.w && cy1 > f.y && cy0 < f.y + f.h)?;
            let over = (b.x + b.w) - (frame.x + frame.w);
            (over > tolerance).then_some((i, over))
        })
        .collect()
}

/// 두 화면(바뀌기 전 · 뒤)의 영역 차이 ([`region_delta`])
#[derive(Debug, Clone, PartialEq)]
pub struct RegionDelta {
    /// (뒤 화면 영역 번호, 가로 이동, 세로 이동: 창 기준)
    pub moved: Vec<(usize, f32, f32)>,
    /// 뒤 화면에만 있는 영역 번호
    pub added: Vec<usize>,
    /// 앞 화면에만 있는 영역 번호
    pub removed: Vec<usize>,
    /// 자리 · 역할은 같고 이름(글)이 바뀐 영역 (뒤 화면 번호)
    pub renamed: Vec<usize>,
    /// 바뀐 영역의 앞 · 뒤 사각형이 덮지 않은 창 넓이의 몫
    pub unchanged_ratio: f32,
}

/// 중심이 이보다 적게 움직였으면 제자리다 (창 기준, 1440 px 화면의 약 3 px)
pub const DELTA_MOVE_TOL: f32 = 0.002;

/// 두 화면의 영역 목록을 견주어 옮겨진 · 생긴 · 없어진 · 글이 바뀐 영역과 바뀌지 않은 넓이의 몫을 낸다. 역할과 이름이 같은 영역끼리
/// 먼저 짝짓고(가까운 것부터), 남은 것은 역할이 같고 자리가 겹치면(IoU 0.5 이상) 글이 바뀐 것으로 본다. 와이프 슬라이더를 문지르지 않고
/// 시각 회귀를 검수한다. 영역은 부르는 쪽(비전 · 트리)이 두 화면에서 넘긴다
pub fn region_delta(before: &[Region], after: &[Region]) -> RegionDelta {
    let mut used_b = vec![false; before.len()];
    let mut used_a = vec![false; after.len()];
    let (mut moved, mut renamed) = (Vec::new(), Vec::new());
    let mut changed: Vec<Rect> = Vec::new();
    for (j, a) in after.iter().enumerate() {
        let best = (0..before.len())
            .filter(|&i| !used_b[i] && before[i].role == a.role && !a.name.trim().is_empty() && before[i].name.trim() == a.name.trim())
            .min_by(|&x, &y| before[x].rect.center_distance(&a.rect).total_cmp(&before[y].rect.center_distance(&a.rect)));
        if let Some(i) = best {
            used_b[i] = true;
            used_a[j] = true;
            let ((bx, by), (ax, ay)) = (before[i].rect.center(), a.rect.center());
            if before[i].rect.center_distance(&a.rect) > DELTA_MOVE_TOL {
                moved.push((j, ax - bx, ay - by));
                changed.push(before[i].rect);
                changed.push(a.rect);
            }
        }
    }
    let pending: Vec<usize> = (0..after.len()).filter(|&j| !used_a[j]).collect();
    for j in pending {
        let a = &after[j];
        let best = (0..before.len()).filter(|&i| !used_b[i] && before[i].role == a.role && before[i].rect.iou(&a.rect) >= 0.5).max_by(|&x, &y| {
            before[x].rect.iou(&a.rect).total_cmp(&before[y].rect.iou(&a.rect))
        });
        if let Some(i) = best {
            used_b[i] = true;
            used_a[j] = true;
            renamed.push(j);
            changed.push(a.rect);
        }
    }
    let added: Vec<usize> = (0..after.len()).filter(|&j| !used_a[j]).collect();
    let removed: Vec<usize> = (0..before.len()).filter(|&i| !used_b[i]).collect();
    changed.extend(added.iter().map(|&j| after[j].rect));
    changed.extend(removed.iter().map(|&i| before[i].rect));
    // 겹친 넓이를 두 번 세지 않게 격자(200 × 200)로 덮인 칸을 센다
    const GRID: usize = 200;
    let mut covered = vec![false; GRID * GRID];
    for r in &changed {
        let (x0, x1) = (((r.x * GRID as f32).floor() as usize).min(GRID), (((r.x + r.w) * GRID as f32).ceil() as usize).min(GRID));
        let (y0, y1) = (((r.y * GRID as f32).floor() as usize).min(GRID), (((r.y + r.h) * GRID as f32).ceil() as usize).min(GRID));
        for y in y0..y1 {
            for x in x0..x1 {
                covered[y * GRID + x] = true;
            }
        }
    }
    let unchanged_ratio = 1.0 - covered.iter().filter(|c| **c).count() as f32 / (GRID * GRID) as f32;
    RegionDelta { moved, added, removed, renamed, unchanged_ratio }
}

/// 같은 역할 · 같은 이름의 영역이 둘 이상이면(표 줄마다 붙은 '다운로드' · '삭제') 그 줄의 이름표를 앞에 붙인다: 같은 줄(세로로 절반
/// 넘게 겹침)에서 그 영역 왼쪽에 있는 가장 왼쪽 글 영역의 이름이다(WCAG 2.4.4 문맥 속 링크 목적). 번호 목록 · 낭독에서 열 개의 '다운로드'
/// 가 서로 갈린다. 이름이 하나뿐이거나 줄 이름표가 없으면 그대로 둔다. 순서는 그대로다
pub fn names_in_context(regions: Vec<Region>) -> Vec<Region> {
    let key = |r: &Region| (r.role, r.name.trim().to_string());
    let mut count: std::collections::HashMap<(Role, String), usize> = std::collections::HashMap::new();
    for r in regions.iter().filter(|r| r.role != Role::Text && !r.name.trim().is_empty()) {
        *count.entry(key(r)).or_default() += 1;
    }
    let same_row = |a: &Rect, b: &Rect| {
        let overlap = (a.y + a.h).min(b.y + b.h) - a.y.max(b.y);
        overlap > 0.5 * a.h.min(b.h)
    };
    let labels: Vec<Option<String>> = regions
        .iter()
        .map(|r| {
            if r.role == Role::Text || count.get(&key(r)).copied().unwrap_or(0) < 2 {
                return None;
            }
            regions
                .iter()
                .filter(|t| t.role == Role::Text && !t.name.trim().is_empty() && t.rect.x + t.rect.w <= r.rect.x + 1e-4 && same_row(&t.rect, &r.rect))
                .min_by(|a, b| a.rect.x.total_cmp(&b.rect.x))
                .map(|t| t.name.trim().to_string())
        })
        .collect();
    regions
        .into_iter()
        .zip(labels)
        .map(|(mut r, label)| {
            if let Some(l) = label {
                r.name = format!("{l} {}", r.name.trim());
            }
            r
        })
        .collect()
}

/// 되돌릴 수 없는 동작의 이름에 드는 말 (소문자로 견준다)
const DESTRUCTIVE_WORDS: [&str; 16] = [
    "삭제", "즉시", "전체 배포", "배포", "초기화", "탈퇴", "영구", "덮어쓰기", "delete", "remove", "publish now", "deploy", "reset", "erase", "overwrite", "drop",
];

/// 되돌릴 수 없는 동작(삭제 · 즉시 배포 · 초기화 …)의 버튼 · 링크인가
pub fn destructive(region: &Region) -> bool {
    let name = region.name.to_lowercase();
    matches!(region.role, Role::Button | Role::Link | Role::Menu) && DESTRUCTIVE_WORDS.iter().any(|w| name.contains(w))
}

/// 누르려는 영역(`target`) 바로 곁(중심 거리 `radius` 안, 창 기준)의 되돌릴 수 없는 버튼들 (후보 번호): 하나라도 있으면 그 누름은 확인을
/// 한 번 거친다. 손떨림 · 좌표 오차로 옆 버튼을 누르는 사고(예약 저장 옆의 즉시 전체 배포)를 막는다
pub fn destructive_neighbors(regions: &[Region], target: usize, radius: f32) -> Vec<usize> {
    let Some(t) = regions.get(target) else {
        return Vec::new();
    };
    (0..regions.len()).filter(|&i| i != target && destructive(&regions[i]) && regions[i].rect.center_distance(&t.rect) <= radius).collect()
}

/// WCAG 2 의 AA 기준 명도비 (보통 글자 4.5:1, 큰 글자 3:1)
pub const WCAG_AA_NORMAL: f32 = 4.5;
pub const WCAG_AA_LARGE: f32 = 3.0;

/// sRGB 색의 상대 휘도 (WCAG 2)
pub fn relative_luminance(c: [u8; 3]) -> f32 {
    let lin = |v: u8| {
        let s = f32::from(v) / 255.0;
        if s <= 0.040_45 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2])
}

/// 두 색의 명도비 (1 ~ 21): `(밝은 쪽 + 0.05) / (어두운 쪽 + 0.05)`
pub fn contrast_ratio(a: [u8; 3], b: [u8; 3]) -> f32 {
    let (la, lb) = (relative_luminance(a), relative_luminance(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

/// 색 틈이 이만큼 이상 벌어지면 켜짐 · 꺼짐 두 무리로 나눈다 ([`lit_states`])
pub const LIT_GAP: f32 = 0.12;
/// 틈이 없을 때 점수가 모두 이 아래면 모두 꺼짐, [`LIT_ALL_ON`] 위면 모두 켜짐
pub const LIT_ALL_OFF: f32 = 0.25;
pub const LIT_ALL_ON: f32 = 0.55;

/// 켜짐을 색으로만 보이는 토글(가상 오디오 믹서의 버스 A1 · A2 · B1, 커스텀 스킨의 점등 버튼)의 상태. 버튼마다 비전이 고른 평균색을
/// 넘긴다. 점수는 밝기 × (1 + 채도) / 2 (HSV) 이고, 같은 무리 안에서 가장 크게 벌어진 틈이 [`LIT_GAP`] 이상이면 그 틈 위가 켜짐이다.
/// 틈이 없으면 모두 같은 상태로 보되, 점수가 [`LIT_ALL_OFF`] · [`LIT_ALL_ON`] 사이면 판정하지 않는다(None: 되묻는다)
pub fn lit_states(colors: &[[u8; 3]]) -> Option<Vec<bool>> {
    let score = |c: &[u8; 3]| {
        let mx = f32::from(*c.iter().max().unwrap_or(&0));
        let mn = f32::from(*c.iter().min().unwrap_or(&0));
        let sat = if mx > 0.0 { (mx - mn) / mx } else { 0.0 };
        mx / 255.0 * (1.0 + sat) / 2.0
    };
    let s: Vec<f32> = colors.iter().map(score).collect();
    let mut sorted = s.clone();
    sorted.sort_by(f32::total_cmp);
    let (Some(&lo), Some(&hi)) = (sorted.first(), sorted.last()) else {
        return Some(Vec::new());
    };
    let (gap, at) = sorted.windows(2).map(|w| w[1] - w[0]).enumerate().fold((0.0f32, 0usize), |(g, a), (i, d)| if d > g { (d, i) } else { (g, a) });
    if gap >= LIT_GAP {
        let cut = (sorted[at] + sorted[at + 1]) / 2.0;
        return Some(s.iter().map(|v| *v > cut).collect());
    }
    if hi < LIT_ALL_OFF {
        Some(vec![false; s.len()])
    } else if lo > LIT_ALL_ON {
        Some(vec![true; s.len()])
    } else {
        None
    }
}

/// 트리와 화면 픽셀이 어긋난 후보 ([`tree_pixel_divergence`], 후보 목록의 번호)
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Divergence {
    /// 트리에는 있으나 그 자리에 보이는 것이 없는 조작 영역 (opacity 0 · 뒤에 숨은 유령 버튼)
    pub tree_only: Vec<usize>,
    /// 화면에는 보이나 트리에 없는 비전 영역 (트리가 알리지 않는 덮개 · 배너)
    pub pixels_only: Vec<usize>,
}

/// 트리 후보와 비전 후보를 견준다. 정적 트리 검사로는 못 잡는 어긋남이다:
///
/// * 조작 역할(입력 · 버튼 · 링크 · 메뉴)의 트리 영역이 비전이 훑은 범위(`scanned`) 안에 있는데 IoU `iou` 이상인 비전 영역이
///   없으면 `tree_only`. 본문 · 그림 · 기타는 비전이 따로 잡지 않을 수 있어 보지 않는다.
/// * 비전 영역이 어떤 트리 영역과도 IoU `iou` 미만이고, 넓이 두 배 안의 트리 영역에도 들지 않으면(포함률 [`CONTAIN_ABSORB`] 미만)
///   `pixels_only`. 화면 전체를 감싼 큰 트리 영역(본문 · 창)은 품었다고 보지 않는다
pub fn tree_pixel_divergence(regions: &[Region], scanned: &Rect, iou: f32) -> Divergence {
    let of = |s: Source| (0..regions.len()).filter(move |&i| regions[i].source == s);
    let (tree, vision): (Vec<usize>, Vec<usize>) = (of(Source::Tree).collect(), of(Source::Vision).collect());
    let tree_only = tree
        .iter()
        .copied()
        .filter(|&i| {
            let r = &regions[i];
            matches!(r.role, Role::Input | Role::Button | Role::Link | Role::Menu)
                && r.rect.containment(scanned) >= CONTAIN_ABSORB
                && !vision.iter().any(|&v| regions[v].rect.iou(&r.rect) >= iou)
        })
        .collect();
    let pixels_only = vision
        .iter()
        .copied()
        .filter(|&v| {
            let r = &regions[v].rect;
            !tree.iter().any(|&t| {
                let tr = &regions[t].rect;
                tr.iou(r) >= iou || (r.containment(tr) >= CONTAIN_ABSORB && tr.area() <= 2.0 * r.area())
            })
        })
        .collect();
    Divergence { tree_only, pixels_only }
}

/// Virtualized list scroll guard: returns `true` when `scroll_percent` has not yet reached the
/// bottom (`100 - bottom_tol_pct`), preventing premature end-of-list declarations on UIA virtualized grids.
pub fn virtualized_scroll_has_more(scroll_percent: f32, bottom_tol_pct: f32) -> bool {
    let tol = if bottom_tol_pct.is_finite() {
        bottom_tol_pct.clamp(0.0, 10.0)
    } else {
        0.5
    };
    scroll_percent.is_finite() && scroll_percent < (100.0 - tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::region;

    #[test]
    fn a_box_spilling_past_its_column_is_found() {
        // a two-column page: the 14th line of the right column runs 0.0857 of the page width (18 mm of 210 mm) past it
        let cols = [Rect::new(0.10, 0.08, 0.37, 0.84).unwrap(), Rect::new(0.53, 0.08, 0.35, 0.84).unwrap()];
        let lines = [Rect::new(0.10, 0.20, 0.37, 0.02).unwrap(), Rect::new(0.53, 0.40, 0.4357, 0.02).unwrap(), Rect::new(0.53, 0.45, 0.34, 0.02).unwrap()];
        let over = overflowing(&lines, &cols, 0.002);
        assert_eq!(over.len(), 1);
        assert_eq!(over[0].0, 1);
        assert!((over[0].1 * 210.0 - 18.0).abs() < 0.1, "{over:?}");
        assert!(overflowing(&lines[..1], &cols, 0.002).is_empty());
    }

    #[test]
    fn file_names_and_placeholder_words_are_not_names() {
        for n in [
            "IMG_8841.jpg", "DSC01234.JPG", "PXL_20240102_103000123.jpg", "KakaoTalk_20240102_103000123", "IMG-20240102-WA0003", "image (3)", "그림 1", "사진",
            "Screenshot 2024-03-02 at 10.15.32", "스크린샷 2024-03-02 오후 3.15.32", "봄 신상 백팩.png", "3f2504e0-4f89-11d3-9a0c-0305e82c3301",
        ] {
            assert!(placeholder_name(n), "{n}");
        }
        for n in ["네이비 백팩 정면", "Room 101", "iPhone 15", "Q3 매출 보고서", "그림자 효과", "사진첩 열기", "photograph of a dog", "보고서.pdf", "Order 10234", ""] {
            assert!(!placeholder_name(n), "{n}");
        }
    }

    #[test]
    fn a_file_name_takes_the_name_read_at_its_place() {
        // a media library tile named by its file (WCAG F30) and one with a real caption
        let regions = vec![
            region("media>tile[0]", Role::Button, "IMG_8841.jpg", (0.10, 0.10, 0.20, 0.20), Source::Tree),
            region("ink:tile0", Role::Image, "네이비 백팩 정면", (0.10, 0.10, 0.20, 0.20), Source::Vision),
            region("media>tile[1]", Role::Button, "가을 화보", (0.40, 0.10, 0.20, 0.20), Source::Tree),
            region("ink:tile1", Role::Image, "베이지 코트", (0.40, 0.10, 0.20, 0.20), Source::Vision),
        ];
        let names: Vec<String> = merge(regions, MERGE_IOU).into_iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["네이비 백팩 정면", "가을 화보"]);
    }

    #[test]
    fn a_moved_button_and_an_added_banner_are_the_whole_difference() {
        let before = vec![
            region("app>header", Role::Text, "주문 내역", (0.05, 0.05, 0.90, 0.06), Source::Vision),
            region("app>card", Role::Text, "배송 중 2건", (0.05, 0.20, 0.90, 0.20), Source::Vision),
            region("app>star", Role::Button, "( ✦ )", (0.90, 0.90, 0.05, 0.05), Source::Vision),
            region("app>status", Role::Text, "오늘 도착", (0.05, 0.50, 0.40, 0.05), Source::Vision),
        ];
        let mut after = before.clone();
        after[2].rect = Rect::new(0.90 + 12.0 / 1440.0, 0.90, 0.05, 0.05).unwrap();
        after[3].name = "내일 도착".into();
        after.push(region("app>banner", Role::Text, "점검 안내: 03:00 ~ 04:00", (0.05, 0.12, 0.90, 0.05), Source::Vision));
        let d = region_delta(&before, &after);
        assert_eq!(d.moved.len(), 1);
        assert_eq!(d.moved[0].0, 2);
        assert!((d.moved[0].1 * 1440.0 - 12.0).abs() < 0.5 && d.moved[0].2.abs() < 1e-6, "{:?}", d.moved);
        assert_eq!((d.added.clone(), d.removed.clone(), d.renamed.clone()), (vec![4], vec![], vec![3]));
        assert!(d.unchanged_ratio > 0.85 && d.unchanged_ratio < 0.95, "{}", d.unchanged_ratio);
        // nothing changed: all unchanged
        let same = region_delta(&before, &before);
        assert!(same.moved.is_empty() && same.added.is_empty() && same.removed.is_empty() && same.renamed.is_empty() && same.unchanged_ratio == 1.0);
    }

    #[test]
    fn same_named_links_take_their_row_label() {
        let mut regions = Vec::new();
        for (k, file) in ["설계도_v3.dwg", "시방서.pdf", "현장사진.zip"].iter().enumerate() {
            let y = 0.30 + 0.06 * k as f32;
            regions.push(region(&format!("t>r{k}>c0"), Role::Text, file, (0.10, y, 0.25, 0.04), Source::Tree));
            regions.push(region(&format!("t>r{k}>c1"), Role::Text, "820 MB", (0.40, y, 0.10, 0.04), Source::Tree));
            regions.push(region(&format!("t>r{k}>c2"), Role::Link, "다운로드", (0.60, y + 0.005, 0.10, 0.03), Source::Tree));
        }
        regions.push(region("t>all", Role::Button, "모두 받기", (0.60, 0.50, 0.12, 0.04), Source::Tree));
        // two "더 보기" cards with no row label stay as they are
        regions.push(region("cards>0", Role::Link, "더 보기", (0.10, 0.70, 0.10, 0.04), Source::Tree));
        regions.push(region("cards>1", Role::Link, "더 보기", (0.10, 0.80, 0.10, 0.04), Source::Tree));
        let named: Vec<String> = names_in_context(regions).into_iter().map(|r| r.name).collect();
        assert_eq!(&named[2], "설계도_v3.dwg 다운로드");
        assert_eq!(&named[5], "시방서.pdf 다운로드");
        assert_eq!(&named[8], "현장사진.zip 다운로드");
        assert_eq!(&named[1], "820 MB", "labels themselves are not renamed");
        assert_eq!(&named[9..], ["모두 받기", "더 보기", "더 보기"]);
    }

    #[test]
    fn a_destructive_button_next_to_the_target_is_flagged() {
        let regions = vec![
            region("modal>save", Role::Button, "예약 저장", (0.55, 0.80, 0.12, 0.05), Source::Tree),
            region("modal>publish", Role::Button, "즉시 전체 배포", (0.69, 0.80, 0.14, 0.05), Source::Tree),
            region("modal>cancel", Role::Button, "취소", (0.40, 0.80, 0.10, 0.05), Source::Tree),
            region("page>delete", Role::Button, "게시물 삭제", (0.05, 0.10, 0.10, 0.05), Source::Tree),
        ];
        assert_eq!(destructive_neighbors(&regions, 0, 0.18), vec![1]);
        assert!(destructive_neighbors(&regions, 2, 0.12).is_empty());
        assert!(destructive(&regions[3]) && !destructive(&regions[0]));
    }

    #[test]
    fn contrast_ratio_follows_wcag() {
        assert!((contrast_ratio([255, 255, 255], [0, 0, 0]) - 21.0).abs() < 0.01);
        assert!((contrast_ratio([119, 119, 119], [255, 255, 255]) - 4.48).abs() < 0.02);
        assert!(contrast_ratio([255, 255, 255], [255, 235, 59]) < 1.5);
        assert!(contrast_ratio([255, 255, 255], [26, 35, 126]) > 7.0);
        assert_eq!(contrast_ratio([10, 20, 30], [200, 210, 220]), contrast_ratio([200, 210, 220], [10, 20, 30]));
    }

    #[test]
    fn colour_only_toggles_are_read_per_skin() {
        // three skins: green on dark gray, orange on dull orange, white on dark gray (no saturation at all)
        let skins: [([u8; 3], [u8; 3]); 3] = [([60, 200, 90], [60, 60, 64]), ([230, 140, 30], [90, 70, 50]), ([240, 240, 240], [70, 70, 70])];
        let states = [true, false, true, false, false, true, true, false, true];
        for (on, off) in skins {
            let colors: Vec<[u8; 3]> = states.iter().map(|&s| if s { on } else { off }).collect();
            assert_eq!(lit_states(&colors), Some(states.to_vec()), "{on:?} / {off:?}");
        }
        // one state only: all dark is all off, all bright is all on, a muddle in between is not judged
        assert_eq!(lit_states(&[[50, 50, 55]; 3]), Some(vec![false; 3]));
        assert_eq!(lit_states(&[[60, 210, 90]; 3]), Some(vec![true; 3]));
        assert_eq!(lit_states(&[[110, 100, 90], [120, 110, 100], [115, 105, 95]]), None);
    }

    #[test]
    fn a_nested_frame_maps_out_and_tree_pixel_divergence_finds_ghosts_and_silent_overlays() {
        // a 390 x 844 emulator drawn at 50 % inside the page: its own 0..1 coordinates map into the window
        let frame = Rect::new(0.30, 0.10, 0.20, 0.78).unwrap();
        let inner = Rect::new(0.80, 0.02, 0.15, 0.05).unwrap();
        let out = inner.within(&frame).unwrap();
        assert!((out.x - 0.46).abs() < 1e-6 && (out.y - 0.1156).abs() < 1e-6 && (out.w - 0.03).abs() < 1e-6, "{out:?}");
        // the tree has a pay button the pixels do not show, the pixels show a banner the tree does not have
        let scanned = Rect::new(0.0, 0.0, 1.0, 1.0).unwrap();
        let regions = vec![
            region("main", Role::Text, "본문", (0.0, 0.0, 1.0, 1.0), Source::Tree),
            region("cart>buy", Role::Button, "구매", (0.70, 0.80, 0.12, 0.05), Source::Tree),
            region("cart>pay", Role::Button, "결제하기", (0.70, 0.88, 0.12, 0.05), Source::Tree),
            region("cart>note", Role::Text, "배송 안내", (0.10, 0.80, 0.30, 0.05), Source::Tree),
            Region { score: 0.8, ..region("v:buy", Role::Button, "", (0.705, 0.80, 0.115, 0.05), Source::Vision) },
            Region { score: 0.8, ..region("v:banner", Role::Other, "", (0.35, 0.02, 0.30, 0.05), Source::Vision) },
        ];
        let d = tree_pixel_divergence(&regions, &scanned, 0.5);
        assert_eq!(d, Divergence { tree_only: vec![2], pixels_only: vec![5] });
        // outside what the vision pass scanned nothing is judged
        let left = Rect::new(0.0, 0.0, 0.5, 1.0).unwrap();
        assert!(tree_pixel_divergence(&regions, &left, 0.5).tree_only.is_empty());
    }

    #[test]
    fn rects_are_clipped_to_the_window() {
        let r = Rect::new(0.9, -0.1, 0.3, 0.3).unwrap();
        assert_eq!((r.x, r.y), (0.9, 0.0));
        assert!((r.w - 0.1).abs() < 1e-6 && (r.h - 0.2).abs() < 1e-6);
        assert!(Rect::new(1.2, 0.0, 0.1, 0.1).is_none());
        assert!(Rect::new(0.0, 0.0, 0.0, 0.5).is_none());
        assert!(Rect::new(f32::NAN, 0.0, 0.1, 0.1).is_none());
        let a = Rect::new(0.0, 0.0, 0.2, 0.2).unwrap();
        let b = Rect::new(0.1, 0.0, 0.2, 0.2).unwrap();
        assert!((a.iou(&b) - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(a.iou(&Rect::new(0.5, 0.5, 0.1, 0.1).unwrap()), 0.0);
    }

    #[test]
    fn the_tree_wins_and_events_only_mark_changes() {
        let tree = region("form>input#q", Role::Input, "검색어", (0.1, 0.1, 0.4, 0.05), Source::Tree);
        let mut vision = region("cell:3,1", Role::Button, "", (0.12, 0.1, 0.38, 0.05), Source::Vision);
        vision.score = 0.9;
        let event_on_tree = region("roi:0", Role::Other, "", (0.1, 0.1, 0.4, 0.05), Source::Event);
        let lone_vision = region("cell:8,8", Role::Image, "", (0.7, 0.7, 0.2, 0.2), Source::Vision);
        let lone_event = region("roi:1", Role::Button, "", (0.1, 0.8, 0.1, 0.1), Source::Event);
        let out = merge(vec![vision, tree.clone(), event_on_tree, lone_vision.clone(), lone_event], MERGE_IOU);
        assert_eq!(out.len(), 3, "{out:#?}");
        assert_eq!(out[0].anchor, tree.anchor);
        assert!(out[0].changed, "트리 영역 위의 이벤트는 바뀜 표시만 남긴다");
        assert_eq!(out[1].anchor, lone_vision.anchor);
        assert!(!out[1].changed);
        assert_eq!((out[2].anchor.as_str(), out[2].role, out[2].changed), ("roi:1", Role::Other, true));
    }

    #[test]
    fn a_nameless_tree_item_takes_the_name_vision_read_at_the_same_place() {
        // owner-drawn tree: UIA gives the item and its role, but no Name
        let item = region("tree>item[3]", Role::Menu, " ", (0.02, 0.30, 0.25, 0.04), Source::Tree);
        let mut read = region("cell:2,9", Role::Text, "▶ 둘째 묶음 (접힘)", (0.03, 0.30, 0.24, 0.04), Source::Vision);
        read.score = 0.7;
        let mut weaker = region("cell:2,10", Role::Text, "둘째 묶", (0.02, 0.30, 0.24, 0.04), Source::Vision);
        weaker.score = 0.3;
        let named = region("tree>item[4]", Role::Menu, "셋째 묶음", (0.02, 0.36, 0.25, 0.04), Source::Tree);
        let over_named = region("cell:2,11", Role::Text, "셋째 묶음 (펼침)", (0.02, 0.36, 0.25, 0.04), Source::Vision);
        let out = merge(vec![weaker, item, read, named, over_named], MERGE_IOU);
        assert_eq!(out.len(), 2, "{out:#?}");
        assert_eq!((out[0].anchor.as_str(), out[0].role, out[0].source), ("tree>item[3]", Role::Menu, Source::Tree));
        assert_eq!(out[0].name, "▶ 둘째 묶음 (접힘)", "the surer reading");
        assert_eq!(out[1].name, "셋째 묶음", "a name the tree gave stays");
        // on a privacy screen vision is dropped first: nothing to take
        let mut pw = region("form>input#pw", Role::Input, "", (0.3, 0.4, 0.4, 0.05), Source::Tree);
        pw.sensitive = true;
        let ink = region("cell:5,5", Role::Text, "읽은 글자", (0.3, 0.4, 0.4, 0.05), Source::Vision);
        assert_eq!(merge(vec![pw, ink], MERGE_IOU)[0].name, "");
    }

    #[test]
    fn a_cell_under_a_sticky_first_column_is_scrolled_clear_sideways() {
        let first_col = Rect::new(0.0, 0.10, 0.22, 0.80).unwrap();
        let last_col = Rect::new(0.90, 0.10, 0.10, 0.80).unwrap();
        let half_under = Rect::new(0.15, 0.40, 0.15, 0.05).unwrap();
        let right_under = Rect::new(0.85, 0.40, 0.10, 0.05).unwrap();
        let clear = Rect::new(0.40, 0.40, 0.15, 0.05).unwrap();
        assert!((obscured_ratio(&half_under, &[first_col, last_col]) - 7.0 / 15.0).abs() < 1e-4);
        let right = unobscure_scroll_x(&half_under, &[first_col, last_col]).unwrap();
        assert!((right - 0.07).abs() < 1e-5, "{right}");
        let left = unobscure_scroll_x(&right_under, &[first_col, last_col]).unwrap();
        assert!((left + 0.05).abs() < 1e-5, "{left}");
        assert_eq!(unobscure_scroll_x(&clear, &[first_col, last_col]), Some(0.0));
        let wide = Rect::new(0.10, 0.40, 0.75, 0.05).unwrap();
        assert_eq!(unobscure_scroll_x(&wide, &[first_col, last_col]), None);
    }

    #[test]
    fn flat_replies_get_their_depth_and_parent_back_from_the_indent() {
        // 24 px steps on a 1920 px window: 0.0125 of the width per level, a little jitter, depth 3 skipped once
        let step = 24.0 / 1920.0;
        let at = |level: f32, jitter: f32| region("thread>div", Role::Text, "", (0.10 + step * level + jitter, 0.1, 0.5, 0.05), Source::Tree);
        let comments = vec![at(0.0, 0.0), at(1.0, 0.001), at(2.0, -0.001), at(1.0, 0.0), at(0.0, 0.0005), at(1.0, 0.0), at(3.0, 0.0), at(7.0, 0.0)];
        let tree = indent_tree(&comments);
        let depths: Vec<u8> = tree.iter().map(|n| n.depth).collect();
        assert_eq!(depths, [1, 2, 3, 2, 1, 2, 4, 8]);
        let parents: Vec<Option<usize>> = tree.iter().map(|n| n.parent).collect();
        assert_eq!(parents, [None, Some(0), Some(1), Some(0), None, Some(4), Some(5), Some(6)], "a skipped level hangs on the nearest shallower reply");
        assert!(indent_tree(&[]).is_empty());
        assert_eq!(indent_tree(&[at(0.0, 0.0)]), [IndentNode { depth: 1, parent: None }]);
    }

    #[test]
    fn a_roleless_tree_div_takes_the_role_vision_saw_at_the_same_place() {
        // a drop zone drawn as a dashed box: the tree gives a nameless group, vision reads a button-like box with its words
        let zone = region("main>div.dropzone", Role::Other, "", (0.20, 0.30, 0.60, 0.25), Source::Tree);
        let mut seen = region("cell:4,4", Role::Button, "여기로 파일을 끌어다 놓으세요", (0.21, 0.31, 0.58, 0.23), Source::Vision);
        seen.score = 0.8;
        let out = merge(vec![zone, seen], MERGE_IOU);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].anchor.as_str(), out[0].role, out[0].name.as_str()), ("main>div.dropzone", Role::Button, "여기로 파일을 끌어다 놓으세요"));
        // a role the tree gave stays; a vision reading that is only text or 'other' gives no role
        let item = region("tree>item[1]", Role::Menu, "", (0.0, 0.0, 0.3, 0.05), Source::Tree);
        let text = region("cell:0,0", Role::Button, "열기", (0.0, 0.0, 0.3, 0.05), Source::Vision);
        assert_eq!(merge(vec![item, text], MERGE_IOU)[0].role, Role::Menu);
        let blob = region("main>div.card", Role::Other, "", (0.5, 0.5, 0.3, 0.2), Source::Tree);
        let other = region("cell:7,7", Role::Other, "", (0.5, 0.5, 0.3, 0.2), Source::Vision);
        assert_eq!(merge(vec![blob, other], MERGE_IOU)[0].role, Role::Other);
    }

    #[test]
    fn a_scrim_without_a_dialog_role_keeps_only_its_own_controls() {
        // a full-screen paywall scrim over an article: its box in the middle, a low-contrast close at the screen's top right
        let scrim = Rect::new(0.0, 0.0, 1.0, 1.0).unwrap();
        let regions = vec![
            region("body>div.scrim", Role::Other, "", (0.0, 0.0, 1.0, 1.0), Source::Tree),
            region("body>div.scrim>div.x", Role::Other, "", (0.94, 0.02, 0.04, 0.04), Source::Tree),
            region("body>div.scrim>div.box>a.free", Role::Link, "무료로 계속 읽기", (0.62, 0.36, 0.14, 0.03), Source::Tree),
            region("body>div.scrim>div.box>button", Role::Button, "구독하고 계속 읽기", (0.35, 0.60, 0.30, 0.06), Source::Tree),
            region("body>main>article>p[3]", Role::Text, "본문 셋째 문단", (0.10, 0.40, 0.80, 0.08), Source::Tree),
            region("body>header>nav>a[1]", Role::Link, "홈", (0.02, 0.01, 0.06, 0.03), Source::Tree),
            region("body>div.scrimmer", Role::Button, "이름만 비슷한 형제", (0.40, 0.90, 0.20, 0.05), Source::Tree),
            region("cell:9,0", Role::Button, "닫기", (0.94, 0.02, 0.04, 0.04), Source::Vision),
            region("cell:4,4", Role::Text, "흐릿한 본문", (0.10, 0.50, 0.80, 0.08), Source::Vision),
        ];
        let kept = above_layer(regions.clone(), "body>div.scrim", &scrim);
        let anchors: Vec<&str> = kept.iter().map(|r| r.anchor.as_str()).collect();
        assert_eq!(anchors, ["body>div.scrim>div.x", "body>div.scrim>div.box>a.free", "body>div.scrim>div.box>button", "cell:9,0"]);
        // merged, the close takes vision's name and role
        let merged = merge(kept, MERGE_IOU);
        assert!(merged.iter().any(|r| r.anchor == "body>div.scrim>div.x" && r.name == "닫기" && r.role == Role::Button), "{merged:#?}");
        // a layer over part of the page only takes what it covers
        let banner = Rect::new(0.0, 0.85, 1.0, 0.15).unwrap();
        let kept = above_layer(regions, "body>div.cookie", &banner);
        assert!(kept.iter().any(|r| r.anchor == "body>main>article>p[3]") && !kept.iter().any(|r| r.anchor == "body>div.scrimmer"));
    }

    #[test]
    fn a_focus_under_a_sticky_banner_is_measured_and_scrolled_clear() {
        // a fixed 120 px top bar and a 140 px floating bottom banner on a 1,000 px tall window
        let top = Rect::new(0.0, 0.0, 1.0, 0.12).unwrap();
        let bottom = Rect::new(0.0, 0.86, 1.0, 0.14).unwrap();
        let under_top = Rect::new(0.1, 0.04, 0.5, 0.05).unwrap();
        let half_under_bottom = Rect::new(0.1, 0.84, 0.5, 0.04).unwrap();
        let clear = Rect::new(0.1, 0.40, 0.5, 0.05).unwrap();
        assert!((obscured_ratio(&under_top, &[top, bottom]) - 1.0).abs() < 1e-5);
        assert!((obscured_ratio(&half_under_bottom, &[top, bottom]) - 0.5).abs() < 1e-5);
        assert_eq!(obscured_ratio(&clear, &[top, bottom]), 0.0);
        // overlapping covers count once
        let banner = Rect::new(0.0, 0.0, 0.6, 0.12).unwrap();
        assert!((obscured_ratio(&under_top, &[top, banner]) - 1.0).abs() < 1e-5);
        // scroll: content down past the top bar, up past the bottom banner, nothing when clear
        let down = unobscure_scroll(&under_top, &[top, bottom]).unwrap();
        assert!((down - 0.08).abs() < 1e-5, "{down}");
        let up = unobscure_scroll(&half_under_bottom, &[top, bottom]).unwrap();
        assert!((up + 0.02).abs() < 1e-5, "{up}");
        assert_eq!(unobscure_scroll(&clear, &[top, bottom]), Some(0.0));
        // a target taller than the gap between the bars cannot be shown whole
        let tall = Rect::new(0.1, 0.05, 0.5, 0.80).unwrap();
        assert_eq!(unobscure_scroll(&tall, &[top, bottom]), None);
    }

    #[test]
    fn only_the_open_modal_keeps_candidates() {
        let modal = Rect::new(0.25, 0.20, 0.50, 0.50).unwrap();
        let regions = vec![
            region("dlg>addr1", Role::Button, "주소 1", (0.30, 0.30, 0.40, 0.05), Source::Tree),
            region("dlg>ok", Role::Button, "확인", (0.55, 0.62, 0.15, 0.05), Source::Tree),
            region("footer>terms", Role::Link, "이용약관", (0.05, 0.92, 0.10, 0.03), Source::Tree),
            region("nav>home", Role::Link, "홈", (0.05, 0.02, 0.10, 0.03), Source::Tree),
            region("edge", Role::Button, "반쯤 걸친 것", (0.70, 0.40, 0.20, 0.05), Source::Tree),
        ];
        let kept = inside_modal(regions, &modal);
        assert_eq!(kept.iter().map(|r| r.anchor.as_str()).collect::<Vec<_>>(), ["dlg>addr1", "dlg>ok"]);
    }

    #[test]
    fn privacy_screens_keep_tree_candidates_only() {
        let mut password = region("form>input#pw", Role::Input, "비밀번호", (0.3, 0.4, 0.4, 0.05), Source::Tree);
        password.sensitive = true;
        let login = region("form>button", Role::Button, "로그인", (0.3, 0.5, 0.2, 0.05), Source::Tree);
        let vision = region("cell:2,7", Role::Image, "", (0.0, 0.0, 0.2, 0.2), Source::Vision);
        let event = region("roi:0", Role::Other, "", (0.8, 0.8, 0.1, 0.1), Source::Event);
        let all = vec![password, login, vision, event];
        assert!(sensitive_screen(&all));
        let out = merge(all, MERGE_IOU);
        assert_eq!(out.iter().map(|r| r.anchor.as_str()).collect::<Vec<_>>(), ["form>input#pw", "form>button"]);
        assert!(!sensitive_screen(&[region("a", Role::Link, "", (0.0, 0.0, 0.1, 0.1), Source::Tree)]));
    }

    #[test]
    fn among_vision_candidates_the_surer_one_stays() {
        let mut a = region("cell:1,1", Role::Button, "", (0.1, 0.1, 0.2, 0.1), Source::Vision);
        let mut b = region("cell:1,2", Role::Link, "", (0.11, 0.1, 0.2, 0.1), Source::Vision);
        a.score = 0.4;
        b.score = 0.8;
        let out = merge(vec![a, b], MERGE_IOU);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].role, Role::Link);
    }

    #[test]
    fn containment_is_the_share_of_the_inner_rect() {
        let card = Rect::new(0.1, 0.1, 0.4, 0.3).unwrap();
        let digit = Rect::new(0.2, 0.2, 0.05, 0.03).unwrap();
        assert!((digit.containment(&card) - 1.0).abs() < 1e-5);
        assert!(digit.iou(&card) < MERGE_IOU, "IoU 로는 겹친 것으로 보지 않는다");
        let edge = Rect::new(0.45, 0.2, 0.1, 0.05).unwrap();
        assert!((edge.containment(&card) - 0.5).abs() < 1e-5);
        assert_eq!(card.containment(&Rect::new(0.8, 0.8, 0.1, 0.1).unwrap()), 0.0);
        assert!((digit.center_distance(&Rect::new(0.25, 0.2, 0.05, 0.03).unwrap()) - 0.05).abs() < 1e-6);
    }

    #[test]
    fn contained_events_mark_the_smallest_parent_changed() {
        let card = region("main>section.card", Role::Text, "주문 요약", (0.1, 0.1, 0.5, 0.4), Source::Tree);
        let button = region("main>section.card>button", Role::Button, "결제", (0.15, 0.35, 0.2, 0.1), Source::Tree);
        let vision = region("cell:7,1", Role::Image, "", (0.7, 0.1, 0.2, 0.2), Source::Vision);
        // 카드 안 버튼의 숫자만 바뀌었다 · 비전 그림 안에서 바뀌었다 · 빈 배경에서 바뀌었다
        let in_button = region("roi:0", Role::Other, "", (0.16, 0.36, 0.05, 0.04), Source::Event);
        let in_vision = region("roi:1", Role::Other, "", (0.75, 0.15, 0.05, 0.05), Source::Event);
        let lone = region("roi:2", Role::Other, "", (0.1, 0.8, 0.05, 0.05), Source::Event);
        let all = vec![card.clone(), button.clone(), vision.clone(), in_button.clone(), in_vision.clone(), lone.clone()];
        let out = merge_absorbing(all.clone(), MERGE_IOU, CONTAIN_ABSORB);
        let anchors: Vec<&str> = out.iter().map(|r| r.anchor.as_str()).collect();
        assert_eq!(anchors, [card.anchor.as_str(), button.anchor.as_str(), vision.anchor.as_str(), "roi:2"]);
        assert_eq!(out.iter().map(|r| r.changed).collect::<Vec<_>>(), [false, true, true, true], "가장 작은 부모(버튼)만 바뀜 표시");
        // 포함률 흡수가 없는 merge 는 예전처럼 작은 이벤트를 따로 남긴다
        assert_eq!(merge(all, MERGE_IOU).len(), 6);
    }

    #[test]
    fn unnamed_regions_are_named_by_place_and_role() {
        let r = region("cell:9,0", Role::Button, "  ", (0.8, 0.02, 0.1, 0.05), Source::Vision);
        assert_eq!(r.display_name(), "오른쪽 위 버튼");
        let r = region("cell:4,4", Role::Image, "", (0.4, 0.4, 0.2, 0.2), Source::Vision);
        assert_eq!(r.display_name(), "가운데 그림");
        let r = region("nav>a", Role::Link, "로그인", (0.0, 0.9, 0.1, 0.05), Source::Tree);
        assert_eq!(r.display_name(), "로그인");
    }

    #[test]
    fn virtualized_scroll_guard_prevents_false_end_of_list() {
        assert!(virtualized_scroll_has_more(42.0, 0.5));
        assert!(virtualized_scroll_has_more(99.0, 0.5));
        assert!(!virtualized_scroll_has_more(99.6, 0.5));
        assert!(!virtualized_scroll_has_more(100.0, 0.5));
        assert!((sensory_trust_bound(0.9, 0.0, 0.0) - 0.9).abs() < 1e-6);
        assert!(sensory_trust_bound(0.9, 0.4, 0.2) < sensory_trust_bound(0.9, 0.2, 0.0));
        assert_eq!(sensory_trust_bound(0.9, 1.0, 0.0), 0.0);
    }
}
