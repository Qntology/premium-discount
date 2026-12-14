#!/usr/bin/env python3
"""Generate the six cross-repo host receipts and run the Tier 0 host gate.

Set PD_HOST_RECEIPTS per repository and PD_LIB_PIN_REV to the current premium-discount
revision, run the owning tests, then call `verify_host_obligations` on the JSONL files.

Usage:
  python scripts/host_receipts.py [--verify-only]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PD = Path(__file__).resolve().parents[1]
WORKSPACE = PD.parent
OUT = PD / "target" / "host-receipts"


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="skip tests; only verify existing JSONL")
    args = ap.parse_args()

    contract_path = PD / "contracts" / "host_obligations_v1.json"
    contract_rev = json.loads(contract_path.read_text(encoding="utf-8")).get("pinned_pd_rev", "")
    pd_rev = os.environ.get("PD_LIB_PIN_REV") or contract_rev
    if not pd_rev:
        pd_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PD, text=True).strip()
    OUT.mkdir(parents=True, exist_ok=True)
    files = {
        "premium-discount": OUT / "premium-discount.jsonl",
        "raon-zena": OUT / "raon-zena.jsonl",
        "louis-vision": OUT / "louis-vision.jsonl",
    }
    if not args.verify_only:
        for path in files.values():
            path.unlink(missing_ok=True)
        env = dict(os.environ, PD_LIB_PIN_REV=pd_rev)
        env["PD_HOST_RECEIPTS"] = str(files["premium-discount"])
        run(
            [
                "cargo",
                "test",
                "--manifest-path",
                "workers/Cargo.toml",
                "-p",
                "premium-discount-worker-www",
                "navtrials_v2::tests::cn261_stratified_4quota_portfolio_delivers_elite_entry_and_accessible_courses",
            ],
            PD,
            env,
        )

        env["PD_HOST_RECEIPTS"] = str(files["raon-zena"])
        zena = WORKSPACE / "raon-zena"
        run(
            [
                "cargo",
                "test",
                "-p",
                "zena-core",
                "bn_d03_high_magnification_course_brief_overlay_iou_stays_clear",
            ],
            zena,
            env,
        )
        run(
            [
                "cargo",
                "test",
                "-p",
                "zena-core",
                "ac04_screen_reader_lock_sonify_polar_and_magnifier_docking",
            ],
            zena,
            env,
        )
        run(
            [
                "cargo",
                "test",
                "-p",
                "raon-zena",
                "wnn01_modal_without_inert_does_not_leak_background_badges",
            ],
            zena,
            env,
        )

        env["PD_HOST_RECEIPTS"] = str(files["louis-vision"])
        lv = WORKSPACE / "louis-vision"
        run(
            [
                "cargo",
                "test",
                "-p",
                "lv-screen",
                "pointercancel_rolls_back_atomically_without_friction",
            ],
            lv,
            env,
        )
        run(
            [
                "cargo",
                "test",
                "-p",
                "lv-doc",
                "reverse_cdr_ast_has_zero_hidden_bytes",
            ],
            lv,
            env,
        )

    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        print("missing receipts: " + ", ".join(missing), file=sys.stderr)
        return 2
    verifier = [
        "cargo",
        "run",
        "-q",
        "-p",
        "premium-discount-eval",
        "--bin",
        "verify_host_obligations",
        "--",
        "--contract",
        str(PD / "contracts" / "host_obligations_v1.json"),
    ]
    for path in files.values():
        verifier += ["--receipts", str(path)]
    run(verifier, PD, dict(os.environ))
    print(f"host receipts green at PD_LIB_PIN_REV={pd_rev}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())