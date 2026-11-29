//! 빌드 · 컴파일 로그에서 멈추게 한 오류 찾기: 정보 · 경고 줄(패키지 정보, Overfull · Underfull, warning)은 건너뛰고, 오류 줄과 그
//! 자리(줄 · 칸)를 낸다. 형식 규칙만 본다(모델 없음): TeX(`! …` + `l.<줄>`), gcc · clang(`파일:줄:칸: error:`), rustc(`error[E…]:` +
//! `--> 파일:줄:칸`), Rust 시험 패닉(`thread '…' panicked at 파일:줄:칸:` + 다음 줄의 단언), Python(마지막 `File "…", line <줄>` +
//! `…Error:`), 그 밖의 `error:` · `fatal:` 줄. CI 콘솔 로그의 ANSI 색 코드와 줄 앞 시각(`2026-11-29T03:13:01.1234567Z`)은 먼저 뺀다.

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

/// ANSI 제어 순서(`ESC [ … 끝 글자`, `ESC ] … BEL`)를 뺀다
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('[') => {
                for d in chars.by_ref() {
                    if ('@'..='~').contains(&d) {
                        break;
                    }
                }
            }
            Some(']') => {
                for d in chars.by_ref() {
                    if d == '\u{7}' {
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// CI 로그 줄: ANSI 색 코드와 줄 앞의 시각(RFC 3339, `Z` 로 끝나는 첫 낱말)을 뺀다
fn clean_line(raw: &str) -> String {
    let s = strip_ansi(raw);
    let trimmed = s.trim_start();
    let stamp = trimmed.split_whitespace().next().filter(|w| w.len() >= 20 && w.ends_with('Z') && w.as_bytes()[4] == b'-' && w.as_bytes()[10] == b'T');
    match stamp {
        Some(w) => trimmed[w.len()..].to_string(),
        None => s,
    }
}

/// Rust 패닉 줄: `thread '이름' panicked at 파일:줄:칸:` (1.73 부터, 메시지는 다음 줄) · `thread '이름' panicked at '메시지', 파일:줄:칸`
fn rust_panic(t: &str, next: Option<&str>) -> Option<(Option<(u32, Option<u32>)>, String)> {
    let rest = t.strip_prefix("thread '")?;
    let (name, after) = rest.split_once("' panicked at ")?;
    if let Some(quoted) = after.strip_prefix('\'') {
        let (msg, loc) = quoted.rsplit_once("', ")?;
        return Some((file_line_col(loc), format!("{name}: {msg}")));
    }
    let msg = next.map(str::trim).filter(|m| !m.is_empty()).unwrap_or("panicked");
    Some((file_line_col(after.trim_end_matches(':')), format!("{name}: {msg}")))
}

/// 로그의 오류를 차례대로
pub fn log_errors(lines: &[&str]) -> Vec<LogHit> {
    let cleaned: Vec<String> = lines.iter().map(|l| clean_line(l)).collect();
    let lines: Vec<&str> = cleaned.iter().map(String::as_str).collect();
    let lines = lines.as_slice();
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
        // Rust test: "thread 'tests::x' panicked at src/lib.rs:42:9:" then the assertion on the next line
        if let Some((loc, message)) = rust_panic(t, lines.get(i + 1).copied()) {
            out.push(LogHit { index: i, line: loc.map(|l| l.0), column: loc.and_then(|l| l.1), message });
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

    #[test]
    fn a_failed_rust_test_in_a_ci_console_log_is_found_with_its_place() {
        let stamp = |s: &str| format!("2026-11-29T03:13:01.1234567Z {s}");
        let log = [
            stamp("\u{1b}[1m\u{1b}[32m   Compiling\u{1b}[0m demo v0.1.0"),
            stamp("test math::tests::sum_works ... \u{1b}[31mFAILED\u{1b}[0m"),
            stamp("---- math::tests::sum_works stdout ----"),
            stamp("thread 'math::tests::sum_works' panicked at src/math.rs:42:9:"),
            stamp("assertion `left == right` failed"),
            stamp("  left: 3"),
            stamp(" right: 4"),
            stamp("note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace"),
            stamp("test result: FAILED. 12 passed; 1 failed; 0 ignored"),
            stamp("\u{1b}[31merror\u{1b}[0m: test failed, to rerun pass `-p demo --lib`"),
        ];
        let lines: Vec<&str> = log.iter().map(String::as_str).collect();
        let hit = first_error(&lines).unwrap();
        assert_eq!((hit.index, hit.line, hit.column, hit.message.as_str()), (3, Some(42), Some(9), "math::tests::sum_works: assertion `left == right` failed"));
        assert_eq!(log_errors(&lines).len(), 2, "the panic and cargo's summary line");
        // the older form keeps the message in quotes
        let old = ["thread 'main' panicked at 'index out of bounds', src/main.rs:7:5"];
        assert_eq!(first_error(&old).map(|h| (h.line, h.column, h.message)), Some((Some(7), Some(5), "main: index out of bounds".into())));
    }
}
