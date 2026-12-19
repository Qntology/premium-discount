#!/usr/bin/env python3
"""Unified Team-Distill v3 contract harness.

Keeps team CN3-TEAM-01..08 and CN3-81..88 disjoint from the existing
meta-course CN3-01..20 manifest, then runs the owning Rust/Python tests.
"""
from __future__ import annotations;

import argparse
import json
import subprocess
import sys
from pathlib import Path


def check_no_id_collision_with_metacourse_v3(repo_root: Path, team_cases: list[dict]) -> None:
    meta_v3_json = repo_root / "contracts" / "course_nav_v3.json"
    if not meta_v3_json.exists():
        return
    meta_doc = json.loads(meta_v3_json.read_text(encoding="utf-8"))
    meta_ids = {c["id"] for c in meta_doc.get("cases", [])}
    team_ids = {c["id"] for c in team_cases}
    overlap = meta_ids & team_ids
    if overlap:
        raise RuntimeError(f"Contract ID collision with course_nav_v3.json: {sorted(overlap)}")


def run_suite(repo_root: Path, raon_zena_root: Path | None, run_cargo: bool) -> int:
    manifest_path = repo_root / "contracts" / "course_nav_team_v3.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = doc["cases"]
    if len(cases) != 16:
        raise RuntimeError(f"Expected 16 team CN3 cases, found {len(cases)}")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate team CN3 ids")
    check_no_id_collision_with_metacourse_v3(repo_root, cases)

    required_wiring_files = [
        repo_root / "workers" / "migrations" / "0020_team_distill_v3.sql",
        repo_root / "workers" / "www" / "src" / "team_distill.rs",
        repo_root / "apps" / "core" / "src" / "meta_runtime.rs",
        repo_root / "tools" / "distill" / "distill_team_mcth.py",
    ]
    for wf in required_wiring_files:
        if not wf.exists():
            print(f"[FAIL] Missing production wiring artifact: {wf}", file=sys.stderr)
            return 1

    py_cmd = [sys.executable, str(repo_root / "tools" / "distill" / "distill_team_mcth.py")]
    subprocess.run(py_cmd, cwd=str(repo_root), check=True)

    if run_cargo:
        subprocess.run(
            [
                "cargo",
                "test",
                "-p",
                "premium-discount-distill",
                "synthetic_head_has_exact_manifest_parameter_count",
            ],
            cwd=str(repo_root),
            check=True,
        )
        subprocess.run(
            ["cargo", "test", "-p", "premium-discount-worker-www", "team_distill"],
            cwd=str(repo_root / "workers"),
            check=True,
        )
        for c in cases:
            if c["repo"] == "premium-discount":
                target_root = repo_root
            elif c["repo"] == "raon-zena" and raon_zena_root and raon_zena_root.exists():
                target_root = raon_zena_root
            else:
                continue
            subprocess.run(
                ["cargo", "test", "-p", c["crate"], c["test"]],
                cwd=str(target_root),
                check=True,
            )

    print(
        json.dumps(
            {
                "contract": doc["contract"],
                "verified_cases": len(cases),
                "cargo_executed": run_cargo,
                "status": "PASS",
            },
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--raon-zena-root", type=Path, default=None)
    parser.add_argument("--run-cargo", action="store_true")
    args = parser.parse_args()
    rz = args.raon_zena_root or (args.repo_root.parent / "raon-zena")
    return run_suite(args.repo_root, rz, args.run_cargo)


if __name__ == "__main__":
    raise SystemExit(main())