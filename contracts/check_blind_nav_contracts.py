#!/usr/bin/env python3
# 시각장애인 헤드리스 브라우징 계약(blind_nav_v1.json) 검증기.
#
#   1. 생성기 출력과 디스크의 JSON 이 같다
#   2. 사례마다 소유 시험(`fn bnd01_...`)이 소유 경로에 있다
#   3. 신분번호 자리표시는 "[RRN_REDACTED]" · "[MYNUMBER_REDACTED]" · "[AADHAAR_REDACTED]" 뿐이다 (다른 꼴 · 숫자 가림 금지)
#   4. 봉인 보류 시드(20261126)와 보류 과제 id(BNH-)는 계약에 없다 (최종 봉인에서 따로 한 번)
#   5. 페이스메이커 패턴 PM-P1 ~ PM-P8 이 모두 어딘가에 심겨 있다
#
# 실행: python contracts/check_blind_nav_contracts.py   (premium-discount 폴더에서)
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PD_ROOT = HERE.parent

NON_CANONICAL_ID = re.compile(r"\[(RRN|MyNumber|MYNUMBER|Aadhaar|AADHAAR)[ _](Omitted|Redacted|Masked|omitted|redacted)\]")
CANONICAL = {"[RRN_REDACTED]", "[MYNUMBER_REDACTED]", "[AADHAAR_REDACTED]"}


def sources(path: Path):
    if path.is_file():
        yield path
    elif path.is_dir():
        for p in sorted(path.rglob("*.rs")):
            if "target" not in p.parts:
                yield p


def has_test(path: Path, prefix: str) -> bool:
    rust = re.compile(r"\bfn\s+" + re.escape(prefix) + r"\w*\s*\(")
    return any(rust.search(p.read_text(encoding="utf-8", errors="replace")) for p in sources(path))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(HERE))
    import gen_blind_nav_contracts as gen  # noqa: E402

    problems, checked = [], 0
    for build in gen.ALL:
        body = build()
        name = body["contract"]
        text = (HERE / f"{name}.json").read_text(encoding="utf-8")
        if json.loads(text) != body:
            problems.append(f"{name}.json is stale: run python contracts/gen_blind_nav_contracts.py")
        for m in NON_CANONICAL_ID.finditer(text):
            problems.append(f"{name}.json: non-canonical gov-ID placeholder {m.group(0)}")
        for tok in re.findall(r"\[[A-Z]+_REDACTED\]", text):
            if tok not in CANONICAL:
                problems.append(f"{name}.json: unknown placeholder {tok}")
        if "20261126" in text or "2026_1126" in text or "BNH-" in text:
            problems.append(f"{name}.json: the sealed holdout (seed or BNH task) must not be in the contract")
        for pm in body["params"]["pacemaker_patterns"]:
            if not any(pm in c["pacemaker"] for c in body["cases"]):
                problems.append(f"{name}.json: {pm} is planted in no case")
        for c in body["cases"]:
            for o in c["owners"]:
                checked += 1
                target = PD_ROOT / o["path"]
                if not target.exists():
                    problems.append(f"{c['id']}: {o['path']} does not exist")
                elif not has_test(target, o["test"]):
                    problems.append(f"{c['id']}: no test starting with {o['test']} in {o['path']}")
    for p in problems:
        print("FAIL", p)
    print(f"{checked} blind_nav owner tests checked")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
