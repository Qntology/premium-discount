#!/usr/bin/env python3
"""Validate course_nav_v3.json against the generator and owner test symbols."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from gen_scenario_contracts_v3 import CASES, OUT  # noqa: E402


def main() -> int:
    expected = {
        "schema": "course-nav/3",
        "split": "diag",
        "seed": 20260501,
        "cases": [
            {"id": cid, "title": title, "owner": owner, "test": test, "criterion": criterion}
            for cid, title, owner, test, criterion in CASES
        ],
    }
    actual = json.loads(OUT.read_text(encoding="utf-8"))
    problems: list[str] = []
    if actual != expected:
        problems.append("course_nav_v3.json differs from gen_scenario_contracts_v3.py")
    ids = [c[0] for c in CASES]
    if len(ids) != len(set(ids)):
        problems.append("duplicate CN3 ids")
    if ids != [f"CN3-{i:02d}" for i in range(1, 21)]:
        problems.append("CN3 IDs must be contiguous CN3-01..CN3-20")
    for cid, _title, owner, test, _criterion in CASES:
        path = ROOT / owner
        if not path.is_file():
            problems.append(f"{cid}: missing owner {owner}")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if test not in text:
            problems.append(f"{cid}: owner test symbol {test!r} not found in {owner}")
    spec_path = ROOT / "tools" / "distill" / "meta_heads_v1.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec["mcdh"]["params"] != 5_916_672 or spec["mcth"]["params"] != 2_777_088:
        problems.append("meta_heads_v1.json parameter counts differ from the CN3 manifest")
    if len(spec["neg_kinds"]) != 16:
        problems.append("meta_heads_v1.json must define 16 NegKind entries")
    for forbidden in ("20261126", "BNH-"):
        if forbidden in OUT.read_text(encoding="utf-8"):
            problems.append(f"sealed holdout marker {forbidden!r} must not be in CN3")
    if problems:
        for p in problems:
            print(f"[CN3] FAIL: {p}", file=sys.stderr)
        return 1
    print(f"[CN3] PASS: {len(CASES)} cases, owners and generator are consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())