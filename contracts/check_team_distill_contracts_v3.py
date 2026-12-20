#!/usr/bin/env python3
"""Unified Team-Distill v3 + Overfit Isolation v1 contract harness.

Keeps team CN3-TEAM-01..08 and CN3-81..88 disjoint from the existing
meta-course CN3-01..20 manifest and the CL-OVF-01..08 overfitting
isolation manifest, then runs the owning Rust/Python tests.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SEALED_SEED_TOKENS = ("20261126", "2026_1126")


def check_no_id_collisions(
    repo_root: Path,
    team_cases: list[dict],
    overfit_cases: list[dict],
) -> None:
    buckets: dict[str, set[str]] = {
        "course_nav_team_v3.json": {c["id"] for c in team_cases},
        "course_overfit_isolation_v1.json": {c["id"] for c in overfit_cases},
    }
    for extra in ("course_nav_v3.json", "org_xsd_v1.json"):
        p = repo_root / "contracts" / extra
        if p.exists():
            doc = json.loads(p.read_text(encoding="utf-8"))
            buckets[extra] = {c["id"] for c in doc.get("cases", [])}

    names = list(buckets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = buckets[names[i]] & buckets[names[j]]
            if overlap:
                raise RuntimeError(
                    f"Contract ID collision between {names[i]} and {names[j]}: {sorted(overlap)}"
                )


def verify_overfit_manifest(repo_root: Path) -> list[dict]:
    overfit_path = repo_root / "contracts" / "course_overfit_isolation_v1.json"
    raw = overfit_path.read_text(encoding="utf-8")
    for tok in SEALED_SEED_TOKENS:
        if tok in raw:
            raise RuntimeError(
                f"Sealed holdout seed literal ({tok}) is forbidden in {overfit_path.name}"
            )

    doc = json.loads(raw)
    if doc.get("contract") != "course_overfit_isolation_v1":
        raise RuntimeError("Unexpected overfit contract id")
    if doc.get("params", {}).get("holdout_policy") != "sealed_external_release_only":
        raise RuntimeError("Overfit contract must use sealed_external_release_only")

    cases = doc.get("cases", [])
    if len(cases) != 8:
        raise RuntimeError(f"Expected 8 CL-OVF cases, found {len(cases)}")
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise RuntimeError("Duplicate CL-OVF case ids")

    covered_cn4: set[int] = set()
    covered_domains: set[str] = set()
    for c in cases:
        indices = c.get("cn4_gate_indices", [])
        if not indices or any(not (0 <= idx < 12) for idx in indices):
            raise RuntimeError(f"Invalid cn4_gate_indices in {c['id']}: {indices}")
        covered_cn4.update(indices)
        covered_domains.update(c.get("domain_packs", []))

        owner_file = repo_root / c["path"]
        if not owner_file.exists():
            raise RuntimeError(f"Missing owning Rust harness file: {owner_file}")
        rs_src = owner_file.read_text(encoding="utf-8")
        pattern = rf"\bfn\s+{re.escape(c['test'])}\w*\s*\("
        if not re.search(pattern, rs_src):
            raise RuntimeError(f"Owning test fn '{c['test']}' not found in {owner_file}")

    if covered_cn4 != set(range(12)):
        missing = sorted(set(range(12)) - covered_cn4)
        raise RuntimeError(
            f"CL-OVF cases do not cover all 12 OrgXdGateInput slots; missing {missing}"
        )
    expected_domains = {f"DOM-{i:02d}" for i in range(1, 19)}
    if covered_domains != expected_domains:
        missing = sorted(expected_domains - covered_domains)
        raise RuntimeError(f"CL-OVF cases do not cover all DOM-01..18 packs; missing {missing}")

    return cases


def _case_target_root(repo_root: Path, raon_zena_root: Path | None, case: dict) -> Path | None:
    if case.get("crate") == "premium-discount-vision-eval":
        return repo_root / "apps"
    if case.get("repo") == "premium-discount":
        return repo_root
    if case.get("repo") == "raon-zena" and raon_zena_root and raon_zena_root.exists():
        return raon_zena_root
    return None


def run_suite(
    repo_root: Path,
    raon_zena_root: Path | None,
    run_cargo: bool,
    skip_overfit: bool = False,
) -> int:
    manifest_path = repo_root / "contracts" / "course_nav_team_v3.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    team_cases = doc["cases"]
    if len(team_cases) != 16:
        raise RuntimeError(f"Expected 16 team CN3 cases, found {len(team_cases)}")
    team_ids = [c["id"] for c in team_cases]
    if len(set(team_ids)) != len(team_ids):
        raise RuntimeError("Duplicate team CN3 ids")

    overfit_cases = [] if skip_overfit else verify_overfit_manifest(repo_root)
    check_no_id_collisions(repo_root, team_cases, overfit_cases)

    required_wiring_files = [
        repo_root / "workers" / "migrations" / "0020_team_distill_v3.sql",
        repo_root / "workers" / "www" / "src" / "team_distill.rs",
        repo_root / "apps" / "core" / "src" / "meta_runtime.rs",
        repo_root / "tools" / "distill" / "distill_team_mcth.py",
        repo_root / "crates" / "premium-discount-vision-eval" / "src" / "org_xsd_gate.rs",
    ]
    if not skip_overfit:
        required_wiring_files.append(
            repo_root
            / "crates"
            / "premium-discount-vision-eval"
            / "src"
            / "overfit_isolation.rs"
        )

    for wf in required_wiring_files:
        if not wf.exists():
            print(f"[FAIL] Missing production wiring artifact: {wf}", file=sys.stderr)
            return 1

    py_cmd = [sys.executable, str(repo_root / "tools" / "distill" / "distill_team_mcth.py")]
    subprocess.run(py_cmd, cwd=str(repo_root), check=True)

    all_cases = list(team_cases) + list(overfit_cases)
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
        for c in all_cases:
            target_root = _case_target_root(repo_root, raon_zena_root, c)
            if target_root is None:
                continue
            subprocess.run(
                ["cargo", "test", "-p", c["crate"], c["test"]],
                cwd=str(target_root),
                check=True,
            )
        if not skip_overfit:
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "-p",
                    "premium-discount-vision-eval",
                    "overfit_isolation_feeds_org_xsd_gate",
                ],
                cwd=str(repo_root / "apps"),
                check=True,
            )

    print(
        json.dumps(
            {
                "contract": doc["contract"],
                "overfit_contract": None
                if skip_overfit
                else "course_overfit_isolation_v1",
                "verified_team_cases": len(team_cases),
                "verified_overfit_cases": len(overfit_cases),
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
    parser.add_argument("--skip-overfit", action="store_true")
    args = parser.parse_args()
    rz = args.raon_zena_root or (args.repo_root.parent / "raon-zena")
    return run_suite(args.repo_root, rz, args.run_cargo, args.skip_overfit)


if __name__ == "__main__":
    raise SystemExit(main())
