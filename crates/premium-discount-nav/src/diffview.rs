//! 좌우 2단(Side-by-Side) 차분 화면을 극성이 붙은 줄로 읽기. 웹 PR · Git GUI 는 지운 줄을 붉은 바탕, 더한 줄을 푸른(녹색) 바탕으로만
//! 그리고 기호(- · +)를 빼거나 정렬용 빈 칸을 끼운다. 줄을 차례로 읽으면 옛 줄과 새 줄이 뒤엉킨다. 바탕색이 그 화면의 문맥 색과
//! 다른 줄인지만 보고(색약 테마의 주황 · 파랑, 푸른 기가 도는 어두운 바탕도 같다), 극성은 칸의 쪽(왼쪽 옛 판 · 오른쪽 새 판)이 정한다.
//! 정렬용 빈 칸은 건너뛰고, 옛 · 새 줄 번호가 붙은 차례 줄과 변경 덩어리(hunk)로 낸다. 화면 칸(줄 번호 · 글 · 바탕색)은 부르는 쪽이
//! 넘긴다. 순수 산술이다

/// 줄의 극성
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffPolarity {
    Removed,
    Added,
    Context,
}

/// 바탕색 채도(가장 큰 채널 − 가장 작은 채널)가 이보다 낮으면 바뀐 줄이 아니다 (흰 · 회색 · 어두운 바탕)
pub const DIFF_SATURATION_MIN: i16 = 10;

/// 색상(hue, 0 ~ 360°)
fn hue(c: [u8; 3]) -> f32 {
    let (r, g, b) = (f32::from(c[0]), f32::from(c[1]), f32::from(c[2]));
    let (max, min) = (r.max(g).max(b), r.min(g).min(b));
    let d = (max - min).max(1e-6);
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    60.0 * h
}

/// 한 줄 차분(unified) 바탕색의 극성: 따뜻한 색(붉은 · 분홍 · 색약 테마의 주황)은 지움, 차가운 색(녹색 · 청록 · 색약 테마의 파랑)은
/// 더함, 채도가 없거나 줄 선택 표시의 노랑(40 ~ 70°) · 보라는 문맥이다. 밝은 · 어두운 테마 모두 같다
pub fn diff_polarity(bg: [u8; 3]) -> DiffPolarity {
    let (r, g, b) = (i16::from(bg[0]), i16::from(bg[1]), i16::from(bg[2]));
    if r.max(g).max(b) - r.min(g).min(b) < DIFF_SATURATION_MIN {
        return DiffPolarity::Context;
    }
    let h = hue(bg);
    if !(40.0..300.0).contains(&h) {
        DiffPolarity::Removed
    } else if (90.0..=260.0).contains(&h) {
        DiffPolarity::Added
    } else {
        DiffPolarity::Context
    }
}

/// 2단 차분의 한 칸. 정렬용 빈 칸은 줄 번호가 없다
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SideCell {
    pub line: Option<u32>,
    pub text: String,
    pub bg: [u8; 3],
}

/// 2단 차분의 한 화면 줄: 왼쪽(옛 판) · 오른쪽(새 판)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SideRow {
    pub left: Option<SideCell>,
    pub right: Option<SideCell>,
}

/// 극성이 붙은 차례 줄
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffLine {
    pub polarity: DiffPolarity,
    pub old_line: Option<u32>,
    pub new_line: Option<u32>,
    pub text: String,
}

/// 바탕색이 문맥 색과 이만큼(가장 큰 채널 차) 다르면 바뀐 줄이다
pub const DIFF_CONTEXT_DISTANCE: u8 = 8;

/// 그 화면의 문맥 색: 양쪽 칸의 글과 바탕이 같은 줄(바뀌지 않은 줄)에서 가장 흔한 바탕색. 그런 줄이 없으면(새 파일 · 지운 파일) None
fn context_background(rows: &[SideRow]) -> Option<[u8; 3]> {
    let mut counts: Vec<([u8; 3], usize)> = Vec::new();
    for r in rows {
        if let (Some(l), Some(rt)) = (&r.left, &r.right) {
            if l.line.is_some() && rt.line.is_some() && l.text == rt.text && l.bg == rt.bg {
                match counts.iter_mut().find(|(c, _)| *c == l.bg) {
                    Some(e) => e.1 += 1,
                    None => counts.push((l.bg, 1)),
                }
            }
        }
    }
    counts.into_iter().max_by_key(|(_, n)| *n).map(|(c, _)| c)
}

/// 줄 선택 표시의 노랑(채도가 있고 색상 40 ~ 70°): 바뀐 줄이 아니다
fn selection_highlight(bg: [u8; 3]) -> bool {
    let (max, min) = (bg[0].max(bg[1]).max(bg[2]), bg[0].min(bg[1]).min(bg[2]));
    i16::from(max) - i16::from(min) >= DIFF_SATURATION_MIN && (40.0..70.0).contains(&hue(bg))
}

/// 2단 차분 → 차례 줄. 이어진 바뀐 줄 묶음마다 지운 줄(왼쪽)을 모두 먼저, 더한 줄(오른쪽)을 다음에 낸다. 양쪽이 문맥이면 한 줄이다.
/// 줄 번호 없는 칸(정렬 패딩)은 뺀다. 바뀐 줄은 그 화면의 문맥 색([`DIFF_CONTEXT_DISTANCE`] 넘게 다름)으로 가르고, 문맥 줄이 하나도 없는
/// 화면(새 파일 · 지운 파일)만 바탕색 자체의 극성([`diff_polarity`])으로 가른다
pub fn unified_lines(rows: &[SideRow]) -> Vec<DiffLine> {
    let mut out: Vec<DiffLine> = Vec::new();
    let (mut removed, mut added): (Vec<DiffLine>, Vec<DiffLine>) = (Vec::new(), Vec::new());
    let context_bg = context_background(rows);
    let changed = |c: &SideCell| match context_bg {
        Some(bg) => {
            let far = c.bg.iter().zip(bg).any(|(a, b)| a.abs_diff(b) >= DIFF_CONTEXT_DISTANCE);
            far && !selection_highlight(c.bg)
        }
        None => diff_polarity(c.bg) != DiffPolarity::Context,
    };
    for row in rows {
        let left = row.left.as_ref().filter(|c| c.line.is_some());
        let right = row.right.as_ref().filter(|c| c.line.is_some());
        let context_left = left.filter(|c| !changed(c));
        let context_right = right.filter(|c| !changed(c));
        if context_left.is_some() || context_right.is_some() {
            out.append(&mut removed);
            out.append(&mut added);
            let text = context_right.or(context_left).map(|c| c.text.clone()).unwrap_or_default();
            out.push(DiffLine { polarity: DiffPolarity::Context, old_line: context_left.and_then(|c| c.line), new_line: context_right.and_then(|c| c.line), text });
        }
        if let Some(c) = left.filter(|c| changed(c)) {
            removed.push(DiffLine { polarity: DiffPolarity::Removed, old_line: c.line, new_line: None, text: c.text.clone() });
        }
        if let Some(c) = right.filter(|c| changed(c)) {
            added.push(DiffLine { polarity: DiffPolarity::Added, old_line: None, new_line: c.line, text: c.text.clone() });
        }
    }
    out.append(&mut removed);
    out.append(&mut added);
    out
}

/// 변경 덩어리: 이어진 지움 · 더함 줄 (`first` 부터 `len` 줄)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hunk {
    pub first: usize,
    pub len: usize,
    pub old_start: Option<u32>,
    pub new_start: Option<u32>,
    pub removed: usize,
    pub added: usize,
}

/// 차례 줄의 변경 덩어리 (문맥 줄은 건너뛴다)
pub fn hunks(lines: &[DiffLine]) -> Vec<Hunk> {
    let mut out: Vec<Hunk> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].polarity == DiffPolarity::Context {
            i += 1;
            continue;
        }
        let first = i;
        while i < lines.len() && lines[i].polarity != DiffPolarity::Context {
            i += 1;
        }
        let part = &lines[first..i];
        out.push(Hunk {
            first,
            len: i - first,
            old_start: part.iter().find_map(|l| l.old_line),
            new_start: part.iter().find_map(|l| l.new_line),
            removed: part.iter().filter(|l| l.polarity == DiffPolarity::Removed).count(),
            added: part.iter().filter(|l| l.polarity == DiffPolarity::Added).count(),
        });
    }
    out
}

/// 낭독 · 점자 앞머리: "[-구버전 42행]" · "[+신버전 42행]" · "[ 42행]"
pub fn polarity_prefix(line: &DiffLine) -> String {
    match line.polarity {
        DiffPolarity::Removed => format!("[-구버전 {}행]", line.old_line.unwrap_or(0)),
        DiffPolarity::Added => format!("[+신버전 {}행]", line.new_line.unwrap_or(0)),
        DiffPolarity::Context => format!("[ {}행]", line.new_line.or(line.old_line).unwrap_or(0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHITE: [u8; 3] = [255, 255, 255];
    const PAD: [u8; 3] = [246, 248, 250];

    fn cell(line: Option<u32>, text: &str, bg: [u8; 3]) -> Option<SideCell> {
        Some(SideCell { line, text: text.into(), bg })
    }

    fn split(del: [u8; 3], add: [u8; 3]) -> Vec<SideRow> {
        vec![
            SideRow { left: cell(Some(10), "fn total(v: &[i64]) -> i64 {", WHITE), right: cell(Some(10), "fn total(v: &[i64]) -> i64 {", WHITE) },
            SideRow { left: cell(Some(11), "    let mut s = 0;", del), right: cell(Some(11), "    v.iter().sum()", add) },
            SideRow { left: cell(Some(12), "    for x in v { s += x }", del), right: cell(None, "", PAD) },
            SideRow { left: cell(Some(13), "    s", del), right: cell(None, "", PAD) },
            SideRow { left: cell(Some(14), "}", WHITE), right: cell(Some(12), "}", WHITE) },
            SideRow { left: cell(None, "", PAD), right: cell(Some(13), "// sum of all", add) },
        ]
    }

    #[test]
    fn background_colours_give_the_polarity_in_every_theme() {
        // GitHub light, dark, colour-blind, GitLab; the yellow line-selection highlight is no change
        for (del, add) in [([255, 235, 233], [230, 255, 236]), ([60, 22, 24], [18, 38, 30]), ([255, 241, 229], [221, 244, 255]), ([251, 233, 235], [236, 253, 240])] {
            assert_eq!((diff_polarity(del), diff_polarity(add)), (DiffPolarity::Removed, DiffPolarity::Added), "{del:?} {add:?}");
            let lines = unified_lines(&split(del, add));
            let shape: Vec<(DiffPolarity, Option<u32>, Option<u32>)> = lines.iter().map(|l| (l.polarity, l.old_line, l.new_line)).collect();
            assert_eq!(
                shape,
                vec![
                    (DiffPolarity::Context, Some(10), Some(10)),
                    (DiffPolarity::Removed, Some(11), None),
                    (DiffPolarity::Removed, Some(12), None),
                    (DiffPolarity::Removed, Some(13), None),
                    (DiffPolarity::Added, None, Some(11)),
                    (DiffPolarity::Context, Some(14), Some(12)),
                    (DiffPolarity::Added, None, Some(13)),
                ]
            );
            let h = hunks(&lines);
            assert_eq!(h.iter().map(|h| (h.removed, h.added, h.old_start, h.new_start)).collect::<Vec<_>>(), vec![(3, 1, Some(11), Some(11)), (0, 1, None, Some(13))]);
            assert_eq!(polarity_prefix(&lines[1]), "[-구버전 11행]");
            assert_eq!(polarity_prefix(&lines[4]), "[+신버전 11행]");
        }
        assert_eq!(diff_polarity([255, 248, 197]), DiffPolarity::Context);
        assert_eq!(diff_polarity(WHITE), DiffPolarity::Context);
    }

    #[test]
    fn a_bluish_dark_canvas_is_context_and_a_new_file_falls_back_to_the_colours() {
        // GitHub dark: the canvas (13, 17, 23) has a bluish tint; on its own it would read as an added line
        let canvas = [13, 17, 23];
        assert_eq!(diff_polarity(canvas), DiffPolarity::Added, "the absolute colour alone is fooled");
        let mut rows = split([72, 27, 31], [18, 38, 30]);
        for r in rows.iter_mut() {
            for c in [&mut r.left, &mut r.right].into_iter().flatten() {
                if c.bg == WHITE {
                    c.bg = canvas;
                }
            }
        }
        let shape: Vec<DiffPolarity> = unified_lines(&rows).iter().map(|l| l.polarity).collect();
        use DiffPolarity::*;
        assert_eq!(shape, vec![Context, Removed, Removed, Removed, Added, Context, Added]);
        // a yellow line-selection highlight on an unchanged line stays context
        let mut lit = split([255, 235, 233], [230, 255, 236]);
        lit[4].right.as_mut().unwrap().bg = [255, 248, 197];
        assert_eq!(unified_lines(&lit)[5].polarity, Context);
        // a new file has no unchanged line: every line on the right is added by its colour
        let new_file: Vec<SideRow> = (1..=3).map(|k| SideRow { left: cell(None, "", PAD), right: cell(Some(k), "line", [230, 255, 236]) }).collect();
        assert!(unified_lines(&new_file).iter().all(|l| l.polarity == Added));
    }
}
