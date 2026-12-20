#!/usr/bin/env python3
"""Validate and run the CL-SD-01..10 closed-loop scenario chain.

Each scenario owns the concrete Rust tests that exercise its mechanism.  The
chain order is the causal order from cold-start OOV capture through solo/team
synthetic distillation to high-impact export and self-healing rollback.  The
CL-SD-10 owners also include the stateful Gen 0 -> Gen 1 -> Gen 2 -> Gen 2b
closed-loop E2E harness.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SEALED_SEED_TOKENS = ("20261126", "2026_1126")
EXPECTED_CHAIN = [f"CL-SD-{i:02d}" for i in range(1, 11)]


def _target_root(repo_root: Path, raon_zena_root: Path | None, owner: dict) -> Path | None:
    if owner["repo"] == "raon-zena":
        return raon_zena_root if raon_zena_root and raon_zena_root.exists() else None
    crate = owner["crate"]
    if crate in {"premium-discount-vision-eval", "premium-discount-app"}:
        return repo_root / "apps"
    if crate.startswith("premium-discount-worker"):
        return repo_root / "workers"
    return repo_root


def check_no_id_collisions(repo_root: Path, closed_ids: set[str]) -> None:
    for name in (
        "course_nav_team_v3.json",
        "course_overfit_isolation_v1.json",
        "course_nav_v3.json",
        "org_xsd_v1.json",
    ):
        path = repo_root / "contracts" / name
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        other = {c["id"] for c in doc.get("cases", [])}
        overlap = closed_ids & other
        if overlap:
            raise RuntimeError(f"Contract ID collision with {name}: {sorted(overlap)}")


def verify_manifest(repo_root: Path, raon_zena_root: Path | None) -> tuple[list[dict], int]:
    path = repo_root / "contracts" / "course_closed_loop_v1.json"
    raw = path.read_text(encoding="utf-8")
    for token in SEALED_SEED_TOKENS:
        if token in raw:
            raise RuntimeError(f"Sealed holdout seed literal ({token}) is forbidden in {path.name}")

    doc = json.loads(raw)
    if doc.get("contract") != "course_closed_loop_v1":
        raise RuntimeError("Unexpected closed-loop contract id")
    if doc.get("params", {}).get("holdout_policy") != "sealed_external_release_only":
        raise RuntimeError("Closed-loop contract must use sealed_external_release_only")
    if doc.get("chain") != EXPECTED_CHAIN:
        raise RuntimeError(f"Closed-loop chain must be {EXPECTED_CHAIN}")

    cases = doc.get("cases", [])
    if [c.get("id") for c in cases] != EXPECTED_CHAIN:
        raise RuntimeError("CL-SD cases must appear exactly once in causal chain order")
    check_no_id_collisions(repo_root, set(EXPECTED_CHAIN))

    skipped_external = 0
    for case in cases:
        owners = case.get("owners", [])
        if not owners:
            raise RuntimeError(f"{case['id']} has no owning tests")
        for owner in owners:
            target_root = _target_root(repo_root, raon_zena_root, owner)
            if target_root is None:
                skipped_external += 1
                continue
            owner_file = (
                target_root / owner["path"]
                if owner["repo"] == "raon-zena"
                else repo_root / owner["path"]
            )
            if not owner_file.exists():
                raise RuntimeError(f"Missing owning test file for {case['id']}: {owner_file}")
            source = owner_file.read_text(encoding="utf-8")
            pattern = rf"\bfn\s+{re.escape(owner['test'])}\s*\("
            if not re.search(pattern, source):
                raise RuntimeError(
                    f"Owning test fn '{owner['test']}' not found in {owner_file}"
                )
    return cases, skipped_external


def run_suite(
    repo_root: Path,
    raon_zena_root: Path | None,
    run_cargo: bool,
) -> int:
    cases, skipped_external = verify_manifest(repo_root, raon_zena_root)
    executed: set[tuple[str, str, str]] = set()

    if run_cargo:
        for case in cases:
            for owner in case["owners"]:
                target_root = _target_root(repo_root, raon_zena_root, owner)
                if target_root is None:
                    continue
                key = (str(target_root), owner["crate"], owner["test"])
                if key in executed:
                    continue
                executed.add(key)
                print(
                    f"[CL-SD] {case['id']} :: {owner['crate']} :: {owner['test']}",
                    flush=True,
                )
                subprocess.run(
                    ["cargo", "test", "-p", owner["crate"], "--lib", owner["test"]],
                    cwd=str(target_root),
                    check=True,
                )

    print(
        json.dumps(
            {
                "contract": "course_closed_loop_v1",
                "verified_cases": len(cases),
                "cargo_tests_executed": len(executed),
                "skipped_external_owners": skipped_external,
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