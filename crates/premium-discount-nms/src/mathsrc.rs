//! 수식 원문(LaTeX) 다루기: 괄호 짝(`{ }` · `[ ]` · `( )`)이 어긋난 첫 자리, 행렬 환경(`matrix` · `pmatrix` · `bmatrix` · `vmatrix`)의
//! 칸 자리. 1차원 원문에서 중괄호 짝을 잃은 점자 · 음성 사용자가 `(행, 열)` 로 칸을 찾아가게 한다. 순수 문자열 처리다.

/// 짝이 어긋난 첫 괄호의 바이트 자리. `\{` · `\}` 처럼 백슬래시 뒤의 괄호는 글자라 세지 않는다. 다 맞으면 None,
/// 닫히지 않은 괄호가 남으면 그 여는 괄호 자리
pub fn bracket_mismatch(src: &str) -> Option<usize> {
    let mut stack: Vec<(char, usize)> = Vec::new();
    let mut escaped = false;
    for (i, c) in src.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '{' | '[' | '(' => stack.push((c, i)),
            '}' | ']' | ')' => {
                let want = match c {
                    '}' => '{',
                    ']' => '[',
                    _ => '(',
                };
                match stack.pop() {
                    Some((open, _)) if open == want => {}
                    _ => return Some(i),
                }
            }
            _ => {}
        }
    }
    stack.first().map(|(_, i)| *i)
}

/// 첫 행렬 환경의 칸마다 원문 바이트 범위 `[start, end)` (앞뒤 빈칸 뺌), 행은 `\\`, 열은 `&` 로 나눈다. 괄호 안의 `&` · `\\` 는 칸을
/// 나누지 않는다. 행렬이 없으면 None
pub fn matrix_cells(src: &str) -> Option<Vec<Vec<(usize, usize)>>> {
    let envs = ["pmatrix", "bmatrix", "vmatrix", "Bmatrix", "Vmatrix", "matrix"];
    let (begin, env) = envs.iter().filter_map(|e| src.find(&format!("\\begin{{{e}}}")).map(|i| (i, *e))).min_by_key(|(i, _)| *i)?;
    let body_start = begin + format!("\\begin{{{env}}}").len();
    let end = src[body_start..].find(&format!("\\end{{{env}}}"))? + body_start;
    let body = &src[body_start..end];
    let mut rows: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
    let (mut depth, mut cell_start) = (0i32, 0usize);
    let bytes = body.as_bytes();
    let mut k = 0;
    let trim = |a: usize, b: usize| {
        let s = &body[a..b];
        let lead = s.len() - s.trim_start().len();
        let tail = s.len() - s.trim_end().len();
        (body_start + a + lead, body_start + b - tail)
    };
    while k < bytes.len() {
        match bytes[k] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            b'&' if depth == 0 && (k == 0 || bytes[k - 1] != b'\\') => {
                let cell = trim(cell_start, k);
                rows.last_mut().expect("a row").push(cell);
                cell_start = k + 1;
            }
            b'\\' if depth == 0 && bytes.get(k + 1) == Some(&b'\\') => {
                let cell = trim(cell_start, k);
                rows.last_mut().expect("a row").push(cell);
                rows.push(Vec::new());
                k += 2;
                cell_start = k;
                continue;
            }
            _ => {}
        }
        k += 1;
    }
    let last = trim(cell_start, body.len());
    if last.0 < last.1 || !rows.last().is_some_and(Vec::is_empty) {
        rows.last_mut().expect("a row").push(last);
    }
    rows.retain(|r| !(r.len() == 1 && r[0].0 >= r[0].1));
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jacobian_is_addressed_by_row_and_column_and_a_lost_brace_is_found() {
        let src = r"J = \begin{pmatrix} \frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} \\ \frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} \end{pmatrix}";
        let cells = matrix_cells(src).unwrap();
        assert_eq!(cells.len(), 2);
        assert!(cells.iter().all(|r| r.len() == 2));
        let (s, e) = cells[1][0];
        assert_eq!(&src[s..e], r"\frac{\partial f_2}{\partial x_1}");
        assert_eq!(bracket_mismatch(src), None);
        // one closing brace lost in the (2, 1) fraction: the mismatch is the first unclosed brace's place
        let broken = src.replacen(r"{\partial x_1} &", r"{\partial x_1 &", 1);
        assert!(bracket_mismatch(&broken).is_some());
        assert_eq!(bracket_mismatch(r"\{ a \} + (b]"), Some(12));
        assert!(matrix_cells("x + y").is_none());
    }
}
