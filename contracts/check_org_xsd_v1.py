#!/usr/bin/env python3
"""Validate org_xsd_v1.json against its generator and owner test symbols."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from gen_org_xsd_v1 import CASES, OUT, build  # noqa: E402


def main() -> int:
    problems: list[str] = []
    actual = json.loads(OUT.read_text(encoding="utf-8"))
    if actual != build():
        problems.append("org_xsd_v1.json differs from gen_org_xsd_v1.py")
    cases = actual.get("cases", [])
    ids = [c.get("id") for c in cases]
    if ids != [f"CN4-{i:02d}" for i in range(1, 13)]:
        problems.append("CN4 IDs must be contiguous CN4-01..CN4-12")
    vector_count = 0
    for cid, _title, test, _criterion in CASES:
        case = next((c for c in cases if c.get("id") == cid), None)
        if case is None:
            continue
        if case.get("parts") != ["A", "B"]:
            problems.append(f"{cid}: parts must be [A, B]")
        vectors = case.get("vectors", [])
        vector_count += len(vectors)
        if len(vectors) != 6:
            problems.append(f"{cid}: expected 6 vectors, got {len(vectors)}")
        if {v.get("part") for v in vectors} != {"A", "B"}:
            problems.append(f"{cid}: vectors must cover both parts")
        owner = ROOT / case["owner"]
        if not owner.is_file():
            problems.append(f"{cid}: missing owner {case['owner']}")
        else:
            text = owner.read_text(encoding="utf-8", errors="replace")
            if f"fn {test}(" not in text:
                problems.append(f"{cid}: owner test symbol {test!r} not found")
    if vector_count != 72:
        problems.append(f"expected 72 vectors, got {vector_count}")
    raw = OUT.read_text(encoding="utf-8")
    for forbidden in ("20261126", "BNH-"):
        if forbidden in raw:
            problems.append(f"sealed holdout marker {forbidden!r} must not be in diag contract")
    if problems:
        for problem in problems:
            print(f"[ORG-XSD] FAIL: {problem}", file=sys.stderr)
        return 1
    print(f"[ORG-XSD] PASS: {len(cases)} cases, 24 parts, {vector_count} vectors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())