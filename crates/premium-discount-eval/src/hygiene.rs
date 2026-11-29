//! Source tree identifier hygiene scan and LF-normalized contract SHA-256 verification.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HygieneFinding {
    pub path: PathBuf,
    pub line: usize,
    pub ident: String,
}

fn is_ident_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Checks whether `needle` appears in `haystack` bounded on both sides by non-identifier characters.
///
/// Prevents false-positive substring hits such as `"Johanson"` matching `"Hanson"`.
pub fn contains_ident_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    for (idx, _) in haystack.match_indices(needle) {
        let left_ok = haystack[..idx].chars().next_back().is_none_or(|c| !is_ident_char(c));
        let right_idx = idx + needle.len();
        let right_ok = haystack[right_idx..].chars().next().is_none_or(|c| !is_ident_char(c));
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

/// Recursively scans files matching `exts` under `root` for bounded identifier hits in `forbidden`.
pub fn scan_engine_tree(root: &Path, forbidden: &[&str], exts: &[&str]) -> Result<Vec<HygieneFinding>> {
    let mut out = Vec::new();
    scan_dir(root, forbidden, exts, &mut out)?;
    Ok(out)
}

fn scan_dir(dir: &Path, forbidden: &[&str], exts: &[&str], out: &mut Vec<HygieneFinding>) -> Result<()> {
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, "target" | ".git" | "node_modules") {
                continue;
            }
            scan_dir(&path, forbidden, exts, out)?;
        } else if path.is_file() {
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if !exts.is_empty() && !exts.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
                continue;
            }
            let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
            for (idx, line) in text.lines().enumerate() {
                for &ident in forbidden {
                    if contains_ident_bounded(line, ident) {
                        out.push(HygieneFinding {
                            path: path.clone(),
                            line: idx + 1,
                            ident: ident.to_string(),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Computes lowercase hex SHA-256 after normalizing CRLF (`\r\n`) line endings to LF (`\n`).
pub fn sha256_lf_normalized(bytes: &[u8]) -> String {
    let mut normalized = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            normalized.push(b'\n');
            i += 2;
        } else {
            normalized.push(bytes[i]);
            i += 1;
        }
    }
    let mut h = Sha256::new();
    h.update(&normalized);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Verifies `primary` (and optional `mirror`) SHA-256 after LF normalization against `expected_hex`.
pub fn verify_contract_sha256(primary: &Path, mirror: Option<&Path>, expected_hex: &str) -> Result<()> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    let p_bytes = std::fs::read(primary).with_context(|| format!("reading {}", primary.display()))?;
    let p_hash = sha256_lf_normalized(&p_bytes);
    if p_hash != expected {
        bail!("contract sha256 mismatch at {}: got {p_hash}, expected {expected}", primary.display());
    }
    if let Some(m_path) = mirror {
        let m_bytes = std::fs::read(m_path).with_context(|| format!("reading mirror {}", m_path.display()))?;
        let m_hash = sha256_lf_normalized(&m_bytes);
        if m_hash != expected {
            bail!("mirror sha256 mismatch at {}: got {m_hash}, expected {expected}", m_path.display());
        }
    }
    Ok(())
}

/// One copy of a crate in `cargo tree --duplicates` output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrateCopy {
    pub version: String,
    /// The source in parentheses (`https://...?rev=...#...`, a path); empty for crates.io.
    pub source: String,
    /// The `rev=` of a git source, when given.
    pub rev: Option<String>,
    /// The crate that pulls this copy in (the first child line).
    pub pulled_by: Option<String>,
}

/// A crate that appears in more than one copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuplicateCrate {
    pub name: String,
    pub copies: Vec<CrateCopy>,
}

fn tree_entry(line: &str) -> Option<(String, String, String)> {
    let t = line.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '├' | '└' | '│' | '─'));
    let mut it = t.split_whitespace();
    let name = it.next()?.to_string();
    let version = it.next().filter(|v| v.starts_with('v'))?.to_string();
    let source = t
        .find(" (")
        .and_then(|p| t[p + 2..].find(')').map(|e| t[p + 2..p + 2 + e].to_string()))
        .filter(|s| s != "*" && s != "proc-macro")
        .unwrap_or_default();
    Some((name, version, source))
}

/// Parses `cargo tree --duplicates` output: the crates whose name starts with one of the `in_house` prefixes and that appear in more
/// than one copy (version or source). A second copy of an in-house crate means two `TypeId`s for the same types (a pin left behind);
/// third-party duplicates are left out.
pub fn cargo_tree_duplicates(text: &str, in_house: &[&str]) -> Vec<DuplicateCrate> {
    let lines: Vec<&str> = text.lines().collect();
    let mut found: Vec<DuplicateCrate> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if line.is_empty() || line.starts_with(|c: char| c.is_whitespace() || matches!(c, '├' | '└' | '│')) {
            continue;
        }
        let Some((name, version, source)) = tree_entry(line) else {
            continue;
        };
        if !in_house.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let rev = source.split_once("rev=").map(|(_, r)| r.split(['#', '&']).next().unwrap_or(r).to_string());
        let pulled_by = lines.get(i + 1).filter(|l| l.trim_start().starts_with(['├', '└'])).and_then(|l| tree_entry(l)).map(|e| e.0);
        let copy = CrateCopy { version, source, rev, pulled_by };
        match found.iter_mut().find(|d| d.name == name) {
            Some(d) => {
                if !d.copies.iter().any(|c| c.version == copy.version && c.source == copy.source) {
                    d.copies.push(copy);
                }
            }
            None => found.push(DuplicateCrate { name, copies: vec![copy] }),
        }
    }
    found.retain(|d| d.copies.len() > 1);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_in_house_crate_pinned_twice_is_reported_with_who_pulls_each_copy() {
        let out = "premium-discount-nav v0.1.0 (https://github.com/Qntology/premium-discount?rev=7810fdc#7810fdc8)\n\
                   └── lv-core v0.1.0 (https://github.com/Qntology/louis-vision?rev=a2dd50a#a2dd50a6)\n\
                   \x20   └── premium-discount-app v0.1.0 (C:\\work\\apps\\core)\n\
                   \n\
                   premium-discount-nav v0.1.0 (https://github.com/Qntology/premium-discount?rev=71a4745#71a47452)\n\
                   └── premium-discount-app v0.1.0 (C:\\work\\apps\\core)\n\
                   \n\
                   rand v0.8.5\n\
                   └── lancedb v0.41.0\n\
                   rand v0.9.0\n\
                   └── candle-core v0.11.0\n";
        let d = cargo_tree_duplicates(out, &["premium-discount-", "lv-"]);
        assert_eq!(d.len(), 1, "{d:?}");
        assert_eq!(d[0].name, "premium-discount-nav");
        let revs: Vec<Option<&str>> = d[0].copies.iter().map(|c| c.rev.as_deref()).collect();
        assert_eq!(revs, vec![Some("7810fdc"), Some("71a4745")]);
        let by: Vec<Option<&str>> = d[0].copies.iter().map(|c| c.pulled_by.as_deref()).collect();
        assert_eq!(by, vec![Some("lv-core"), Some("premium-discount-app")]);
        assert!(cargo_tree_duplicates("rand v0.8.5\nrand v0.9.0\n", &["premium-discount-"]).is_empty());
    }

    #[test]
    fn ident_boundary_ignores_substrings_and_catches_exact_tokens() {
        assert!(!contains_ident_bounded("customer Johanson submitted form", "Hanson"));
        assert!(!contains_ident_bounded("Johanson_id = 42", "Hanson"));
        assert!(contains_ident_bounded("let client = Hanson;", "Hanson"));
        assert!(contains_ident_bounded("Hanson company", "Hanson"));
        assert!(contains_ident_bounded("name=\"Hanson\"", "Hanson"));
    }

    #[test]
    fn crlf_and_lf_hash_identically() {
        let tmp = std::env::temp_dir().join(format!("pd-eval-hygiene-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let lf = tmp.join("primary.json");
        let crlf = tmp.join("mirror.json");
        std::fs::write(&lf, b"{\n  \"k\": 1\n}\n").unwrap();
        std::fs::write(&crlf, b"{\r\n  \"k\": 1\r\n}\r\n").unwrap();
        let hex = sha256_lf_normalized(b"{\n  \"k\": 1\n}\n");
        verify_contract_sha256(&lf, Some(&crlf), &hex).unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
