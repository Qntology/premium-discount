#!/usr/bin/env python3
"""Verify the executable first slice of the N:N course plan.

This checker deliberately covers only the four cases that have real owner
tests in this repository.  The full 48-case manifest described by the design
draft is not claimed here.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


ROOT_CRATES = {"premium-discount-eval", "premium-discount-distill"}
APP_CRATES = {"premium-discount-app"}


def _cargo_command(repo_root: Path, owner: dict) -> list[str]:
    crate = owner["crate"]
    if crate in APP_CRATES:
        return [
            "cargo",
            "test",
            "--manifest-path",
            str(repo_root / "apps" / "Cargo.toml"),
            "-p",
            crate,
            "--lib",
            owner["test"],
        ]
    if crate in ROOT_CRATES:
        return ["cargo", "test", "-p", crate, "--lib", owner["test"]]
    raise SystemExit(f"[FAIL] Unknown crate in contract: {crate}")


def verify(repo_root: Path, run_cargo: bool) -> int:
    manifest_path = repo_root / "contracts" / "course_nn_guard_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("contract") != "course_nn_guard_v1":
        raise SystemExit("[FAIL] unexpected contract id")
    if manifest.get("holdout_policy") != "sealed_external_release_only":
        raise SystemExit("[FAIL] holdout policy must be sealed_external_release_only")

    seen: set[str] = set()
    executed: set[tuple[str, str]] = set()
    owner_count = 0
    for case in manifest.get("cases", []):
        cid = case["id"]
        if cid in seen:
            raise SystemExit(f"[FAIL] duplicate case id: {cid}")
        seen.add(cid)
        owners = case.get("owners", [])
        if not owners:
            raise SystemExit(f"[FAIL] {cid} has no owner tests")
        for owner in owners:
            if owner.get("repo") != "premium-discount":
                raise SystemExit(f"[FAIL] unsupported owner repo in {cid}: {owner}")
            path = repo_root / owner["path"]
            if not path.is_file():
                raise SystemExit(f"[FAIL] missing owner file for {cid}: {path}")
            source = path.read_text(encoding="utf-8")
            if not re.search(rf"\bfn\s+{re.escape(owner['test'])}\s*\(", source):
                raise SystemExit(
                    f"[FAIL] owner test not found for {cid}: {owner['test']} in {path}"
                )
            owner_count += 1
            if run_cargo:
                key = (owner["crate"], owner["test"])
                if key in executed:
                    continue
                executed.add(key)
                cmd = _cargo_command(repo_root, owner)
                print(f"[RUN {cid}] {' '.join(cmd)}", flush=True)
                subprocess.run(cmd, cwd=repo_root, check=True)

    print(
        json.dumps(
            {
                "contract": "course_nn_guard_v1",
                "verified_cases": len(seen),
                "owner_tests": owner_count,
                "cargo_tests_executed": len(executed),
                "status": "PASS",
            },
            ensure_ascii=False,
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-cargo", action="store_true")
    args = parser.parse_args()
    return verify(args.repo_root, args.run_cargo)


if __name__ == "__main__":
    raise SystemExit(main())
