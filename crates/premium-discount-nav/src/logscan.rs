//! 빌드 · 컴파일 로그에서 멈추게 한 오류 찾기: 정보 · 경고 줄(패키지 정보, Overfull · Underfull, warning)은 건너뛰고, 오류 줄과 그
//! 자리(줄 · 칸)를 낸다. 형식 규칙만 본다(모델 없음): TeX(`! …` + `l.<줄>`), gcc · clang(`파일:줄:칸: error:`), rustc(`error[E…]:` +
//! `--> 파일:줄:칸`), Python(마지막 `File "…", line <줄>` + `…Error:`), 그 밖의 `error:` · `fatal:` 줄.

/// 오류 하나
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogHit {
    /// 오류 글이 있는 로그 줄 번호 (0부터)
    pub index: usize,
    /// 원본 소스의 줄 · 칸 (1부터, 알 수 있을 때)
    pub line: Option<u32>,
    pub column: Option<u32>,
    pub message: String,
}

/// `l.342 …` · `342:7` 처럼 앞에 붙은 숫자
fn leading_number(s: &str) -> Option<u32> {
    let digits: String = s.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// `파일:줄:칸` 에서 (줄, 칸) — 파일 이름의 드라이브 글자(`C:`)는 건너뛴다
fn file_line_col(s: &str) -> Option<(u32, Option<u32>)> {
    let parts: Vec<&str> = s.split(':').collect();
    (1..parts.len()).find_map(|i| {
        let line = leading_number(parts[i]).filter(|_| parts[i].chars().all(|c| c.is_ascii_digit()))?;
        let col = parts.get(i + 1).and_then(|p| leading_number(p).filter(|_| p.chars().all(|c| c.is_ascii_digit())));
        Some((line, col))
    })
}

fn is_noise(line: &str) -> bool {
    let l = line.trim_start().to_ascii_lowercase();
    l.starts_with("warning") || l.contains(" warning:") || l.contains("latex warning") || l.contains("package warning") || l.starts_with("overfull") || l.starts_with("underfull") || l.contains(" info:") || l.starts_with("note:")
}

/// 로그의 오류를 차례대로
pub fn log_errors(lines: &[&str]) -> Vec<LogHit> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let raw = lines[i];
        let t = raw.trim();
        if is_noise(t) || t.is_empty() {
            i += 1;
            continue;
        }
        // TeX: "! Undefined control sequence." then "l.342 <text up to the error>"
        if let Some(msg) = t.strip_prefix("! ") {
            let loc = lines.iter().enumerate().skip(i + 1).take(8).find_map(|(_, l)| {
                let l = l.trim_start();
                let rest = l.strip_prefix("l.")?;
                let n = leading_number(rest)?;
                let before = rest.trim_start_matches(|c: char| c.is_ascii_digit()).strip_prefix(' ').unwrap_or("");
                Some((n, before.chars().count() as u32 + 1))
            });
            out.push(LogHit { index: i, line: loc.map(|l| l.0), column: loc.map(|l| l.1), message: msg.trim().to_string() });
            i += 1;
            continue;
        }
        let lower = t.to_ascii_lowercase();
        // rustc: "error[E0425]: …" then "--> src/main.rs:342:7"
        if lower.starts_with("error[") || lower.starts_with("error:") {
            let loc = lines.iter().skip(i + 1).take(4).find_map(|l| l.trim_start().strip_prefix("--> ").and_then(file_line_col));
            let msg = t.split_once(':').map_or(t, |(_, m)| m).trim().to_string();
            out.push(LogHit { index: i, line: loc.map(|l| l.0), column: loc.and_then(|l| l.1), message: msg });
            i += 1;
            continue;
        }
        // gcc · clang: "src/a.c:342:7: error: …" / "fatal error:"
        if let Some(at) = lower.find(": error:").or_else(|| lower.find(": fatal error:")) {
            let loc = file_line_col(&t[..at]);
            let msg = t[at..].splitn(3, ':').nth(2).unwrap_or("").trim().to_string();
            out.push(LogHit { index: i, line: loc.map(|l| l.0), column: loc.and_then(|l| l.1), message: msg });
            i += 1;
            continue;
        }
        // Python: the exception line ends a traceback; its place is the last "File …, line N" above it
        if let Some((name, msg)) = t.split_once(": ") {
            if !name.contains(' ') && (name.ends_with("Error") || name.ends_with("Exception")) {
                let line = lines[..i].iter().rev().take(40).find_map(|l| {
                    let l = l.trim_start();
                    l.strip_prefix("File ").and_then(|r| r.split(", line ").nth(1)).and_then(leading_number)
                });
                out.push(LogHit { index: i, line, column: None, message: format!("{name}: {msg}") });
            }
        }
        i += 1;
    }
    out
}

/// 멈추게 한 첫 오류
pub fn first_error(lines: &[&str]) -> Option<LogHit> {
    log_errors(lines).into_iter().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stopping_error_is_found_under_hundreds_of_info_lines() {
        let mut log: Vec<String> = (0..400).map(|i| format!("Package xcolor Info: Model `cmy' substituted by `cmy0' on input line {i}.")).collect();
        log.push("Overfull \\hbox (18.2pt too wide) in paragraph at lines 120--124".into());
        log.push("LaTeX Warning: Reference `fig:3' on page 2 undefined on input line 210.".into());
        log.push("! Undefined control sequence.".into());
        log.push("l.342 ...the error is \\textcolr".into());
        log.push("                       {red}{x}".into());
        log.extend((0..400).map(|i| format!("(./sec{i}.tex)")));
        let lines: Vec<&str> = log.iter().map(String::as_str).collect();
        let hit = first_error(&lines).unwrap();
        assert_eq!((hit.line, hit.column, hit.message.as_str()), (Some(342), Some(26), "Undefined control sequence."), "{hit:?}");
        // other compilers
        let gcc = ["In file included from main.c:3:", "src/net.c:342:7: error: 'sock' undeclared (first use in this function)"];
        assert_eq!(first_error(&gcc).map(|h| (h.line, h.column)), Some((Some(342), Some(7))));
        let rust = ["   Compiling demo v0.1.0", "error[E0425]: cannot find value `x` in this scope", "  --> src/main.rs:12:9"];
        assert_eq!(first_error(&rust).map(|h| (h.line, h.column, h.message)), Some((Some(12), Some(9), "cannot find value `x` in this scope".into())));
        let py = ["Traceback (most recent call last):", "  File \"run.py\", line 8, in <module>", "    main()", "  File \"run.py\", line 4, in main", "ZeroDivisionError: division by zero"];
        assert_eq!(first_error(&py).map(|h| h.line), Some(Some(4)));
        // warnings and info alone are no error
        assert!(first_error(&["warning: unused variable `y`", "Package hyperref Info: Option `colorlinks' set `true'."]).is_none());
    }
}
