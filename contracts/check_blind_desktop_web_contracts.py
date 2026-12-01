#!/usr/bin/env python3
"""Contract checker for `contracts/blind_desktop_web_sds_v2.json`."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PD_ROOT = HERE.parent
CONTRACT_PATH = HERE / "blind_desktop_web_sds_v2.json"
GEN_PATH = HERE / "gen_blind_desktop_web_v2.py"
HARNESS_RS = PD_ROOT / "crates" / "premium-discount-vision-eval" / "src" / "blind_desktop_web.rs"

NON_CANONICAL_ID = re.compile(r"\[(RRN|MyNumber|MYNUMBER|Aadhaar|AADHAAR)[ _](Omitted|Redacted|Masked|omitted|redacted)\]")
CANONICAL = {"[RRN_REDACTED]", "[MYNUMBER_REDACTED]", "[AADHAAR_REDACTED]"}


def main() -> int:
    before = CONTRACT_PATH.read_text(encoding="utf-8")
    subprocess.check_call([sys.executable, str(GEN_PATH)])
    after = CONTRACT_PATH.read_text(encoding="utf-8")

    problems: list[str] = []
    if json.loads(before) != json.loads(after):
        problems.append("blind_desktop_web_sds_v2.json was out of sync with gen_blind_desktop_web_v2.py")

    if "20261126" in after or "2026_1126" in after:
        problems.append("sealed holdout seed found in contract JSON")

    for m in NON_CANONICAL_ID.finditer(after):
        problems.append(f"non-canonical placeholder {m.group(0)}")
    for tok in re.findall(r"\[[A-Z]+_REDACTED\]", after):
        if tok not in CANONICAL:
            problems.append(f"unknown redacted token {tok}")

    doc = json.loads(after)
    if len(doc["positives"]) != 18 or len(doc["negatives"]) != 18:
        problems.append(f"expected 18 positives and 18 negatives, got {len(doc['positives'])}/{len(doc['negatives'])}")
    phys = doc["physical_scenarios"]
    if len(phys["positives"]) != 6 or len(phys["negatives"]) != 6:
        problems.append(f"expected 6 physical positives and 6 negatives, got {len(phys['positives'])}/{len(phys['negatives'])}")
    if len(doc["focus_divergence_scenarios"]) != 4 or len(doc["hazard_scenarios"]) != 3:
        problems.append("unexpected focus/hazard scenario counts")

    rs_text = HARNESS_RS.read_text(encoding="utf-8")
    for forbidden in ('"BDW-', '"PHYS-'):
        if forbidden in rs_text:
            problems.append(f"blind_desktop_web.rs hardcodes case id literal {forbidden}")

    if problems:
        for p in problems:
            print("FAIL:", p, file=sys.stderr)
        return 1

    print(
        f"blind_desktop_web_sds_v2 OK: {len(doc['positives'])}+{len(doc['negatives'])} BDW, "
        f"{len(phys['positives'])}+{len(phys['negatives'])} PHYS, "
        f"{len(doc['focus_divergence_scenarios'])} focus, {len(doc['hazard_scenarios'])} hazard"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
