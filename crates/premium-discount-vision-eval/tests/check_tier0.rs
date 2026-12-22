//! Tier 0 air-gap regression test.
//!
//! The root premium-discount workspace must stay free of Tier 1 vision/DB/HTTP
//! dependencies.  Cross-ecosystem work belongs to the excluded apps workspace
//! (this crate) and the louis-vision crates.

use std::fs;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn non_comment_manifest(path: &PathBuf) -> String {
    fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn tier0_directories_stay_absent() {
    let root = repo_root();
    for relative in [
        "crates/premium-discount-sensor",
        "crates/premium-discount-vision",
    ] {
        assert!(
            !root.join(relative).exists(),
            "Tier 0 forbidden directory exists: {relative}"
        );
    }
}

#[test]
fn root_workspace_has_no_tier1_dependencies() {
    let root = repo_root();
    let manifest = non_comment_manifest(&root.join("Cargo.toml"));
    for forbidden in ["lv-core", "lv-doc", "lv-spatial", "lancedb", "reqwest"] {
        let needle = format!("{forbidden} =");
        assert!(
            !manifest.lines().any(|line| line.trim_start().starts_with(&needle)),
            "root workspace must not depend on {forbidden}"
        );
    }
    assert!(
        manifest.contains("crates/premium-discount-vision-eval"),
        "vision-eval must remain excluded from the Tier 0 root workspace"
    );
}

#[test]
fn tier0_crates_have_no_tier1_dependencies() {
    let root = repo_root();
    let crates = root.join("crates");
    let mut violations = Vec::new();
    for entry in fs::read_dir(&crates).expect("crates dir") {
        let entry = entry.expect("entry");
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("premium-discount-") || name == "premium-discount-vision-eval" {
            continue;
        }
        let manifest = non_comment_manifest(&entry.path().join("Cargo.toml"));
        for forbidden in ["lv-core", "lv-doc", "lv-spatial", "lancedb", "reqwest"] {
            let needle = format!("{forbidden} =");
            if manifest.lines().any(|line| line.trim_start().starts_with(&needle)) {
                violations.push(format!("{name}: {forbidden}"));
            }
        }
    }
    assert!(violations.is_empty(), "Tier 0 dependency leaks: {violations:?}");
}