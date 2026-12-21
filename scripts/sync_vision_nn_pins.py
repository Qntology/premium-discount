#!/usr/bin/env python3
"""premium-discount/scripts/sync_vision_nn_pins.py

Synchronizes exact git revision pins across the one-way Tier 0 -> Tier 1 -> Tier 2-A DAG:
  Step A (--pd-rev <40-hex>): updates Qntology/premium-discount rev in louis-vision/Cargo.toml
         and EXPECTED_PD_REV in premium-discount/.github/scripts/verify-pins.py.
  Step B (--lv-rev <40-hex>): updates Qntology/louis-vision rev in premium-discount/apps/Cargo.toml
         (and sibling consumer manifests if requested) plus EXPECTED_LV_REV in verify-pins.py.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _replace_repo_rev_in_toml(manifest: Path, repo_slug: str, new_rev: str) -> int:
    if not manifest.is_file():
        return 0
    lines = manifest.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = 0
    pattern = re.compile(r'(\brev\s*=\s*")([0-9a-f]{7,40})(")')
    for idx, line in enumerate(lines):
        stripped = line.split("#", 1)[0]
        if f"Qntology/{repo_slug}" in stripped and "rev" in stripped:
            new_line, n = pattern.subn(rf"\g<1>{new_rev}\g<3>", line, count=1)
            if n > 0 and new_line != line:
                lines[idx] = new_line
                changed += 1
    if changed:
        manifest.write_text("".join(lines), encoding="utf-8")
    return changed


def _replace_repo_rev_in_all_manifests(root: Path, repo_slug: str, new_rev: str) -> tuple[int, int]:
    """Apply the same exact pin to every workspace manifest (apps/* included)."""
    total = 0
    manifests = 0
    for manifest in sorted(root.rglob("Cargo.toml")):
        if any(part in ("target", ".git", "node_modules", "vendor") for part in manifest.parts):
            continue
        changed = _replace_repo_rev_in_toml(manifest, repo_slug, new_rev)
        if changed:
            manifests += 1
            total += changed
    return total, manifests


def _update_verify_pins_const(verify_pins: Path, const_name: str, new_rev: str) -> None:
    text = verify_pins.read_text(encoding="utf-8")
    updated, n = re.subn(
        rf'^({re.escape(const_name)}\s*=\s*")[0-9a-f]{{7,40}}(")',
        rf"\g<1>{new_rev}\g<2>",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise SystemExit(f"[FAIL] Could not locate {const_name} in {verify_pins}")
    verify_pins.write_text(updated, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pd-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    ap.add_argument(
        "--lv-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "louis-vision",
    )
    ap.add_argument("--pd-rev", default="", help="40-char git SHA of Tier 0 premium-discount")
    ap.add_argument("--lv-rev", default="", help="40-char git SHA of Tier 1 louis-vision")
    args = ap.parse_args()

    pd_root = args.pd_root.resolve()
    lv_root = args.lv_root.resolve()
    verify_pins = pd_root / ".github" / "scripts" / "verify-pins.py"
    if not verify_pins.is_file():
        raise SystemExit(f"[FAIL] verify-pins.py not found at {verify_pins}")

    if args.pd_rev:
        if not HEX40_RE.match(args.pd_rev):
            raise SystemExit("[FAIL] --pd-rev requires a 40-hex commit SHA")
        n_lv, m_lv = _replace_repo_rev_in_all_manifests(lv_root, "premium-discount", args.pd_rev)
        _update_verify_pins_const(verify_pins, "EXPECTED_PD_REV", args.pd_rev)
        print(f"[SYNC] Updated Qntology/premium-discount -> {args.pd_rev[:12]} ({n_lv} lines in {m_lv} louis-vision manifests)")

    if args.lv_rev:
        if not HEX40_RE.match(args.lv_rev):
            raise SystemExit("[FAIL] --lv-rev requires a 40-hex commit SHA")
        n_apps, m_apps = _replace_repo_rev_in_all_manifests(pd_root, "louis-vision", args.lv_rev)
        _update_verify_pins_const(verify_pins, "EXPECTED_LV_REV", args.lv_rev)
        print(f"[SYNC] Updated Qntology/louis-vision -> {args.lv_rev[:12]} ({n_apps} lines in {m_apps} premium-discount manifests)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

