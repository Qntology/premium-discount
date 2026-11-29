#!/usr/bin/env python3
# 체화형 공리 시나리오 계약(blind_functional_tactile_sds_v1.json) 검증기.
#
#   1. 생성기 출력과 디스크의 JSON 이 같다
#   2. 하나의 해석기: 소유 시험(`fn embodied_suite_...`)이 하네스에 있고, 해석기 · 자기 검증 소스에 사례 id 리터럴이 없다 (T4)
#   3. 신분번호 자리표시는 "[RRN_REDACTED]" · "[MYNUMBER_REDACTED]" · "[AADHAAR_REDACTED]" 뿐이다
#   4. 봉인 보류 시드는 계약에 없다 (최종 봉인에서 따로 한 번)
#   5. 대화 원문의 시나리오 → 구도 대응표의 모든 행이 그 구도를 기대하는 사례를 가리킨다
#   6. 사례의 출처는 알려진 정본 문서 키다 (cane_slam · blind_robot · louisvision · xr · conversation · plan)
#   7. 모든 오라클에 음성 대조가 있거나, 변성 관계 · 자기 검증으로 지키는 오라클로 적혀 있다
#
# 실행: python contracts/check_embodied_sds_contracts.py   (premium-discount 폴더에서)
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PD_ROOT = HERE.parent

NON_CANONICAL_ID = re.compile(r"\[(RRN|MyNumber|MYNUMBER|Aadhaar|AADHAAR)[ _](Omitted|Redacted|Masked|omitted|redacted)\]")
CANONICAL = {"[RRN_REDACTED]", "[MYNUMBER_REDACTED]", "[AADHAAR_REDACTED]"}
CASE_ID_LITERALS = ["LV-SDS", "LV-FM", "LV-BN", "DRV-", "GEN-"]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(HERE))
    import gen_embodied_sds_contracts as gen  # noqa: E402

    problems = []
    for build in gen.ALL:
        body = build()
        name = body["contract"]
        text = (HERE / f"{name}.json").read_text(encoding="utf-8")
        if json.loads(text) != body:
            problems.append(f"{name}.json is stale: run python contracts/gen_embodied_sds_contracts.py")
        for m in NON_CANONICAL_ID.finditer(text):
            problems.append(f"{name}.json: non-canonical gov-ID placeholder {m.group(0)}")
        for tok in re.findall(r"\[[A-Z]+_REDACTED\]", text):
            if tok not in CANONICAL:
                problems.append(f"{name}.json: unknown placeholder {tok}")
        if "20261126" in text or "2026_1126" in text:
            problems.append(f"{name}.json: the sealed holdout seed must not be in the contract")
        cases = {c["id"]: c for c in body["cases"]}
        for row in body["params"]["routing_table"]:
            c = cases.get(row["case"])
            if c is None or row["doc"] not in c["doc_scenarios"] or c["expect"].get("topology_at_entry") != row["topology"]:
                problems.append(f"routing row {row['doc']} → {row['topology']} has no matching case")
        for c in body["cases"]:
            for src in c["sources"]:
                if src.split(":")[0] not in body["params"]["sources"]:
                    problems.append(f"{c['id']}: unknown source {src}")
            for o in c["owners"]:
                harness = PD_ROOT / o["path"]
                if not harness.is_dir():
                    problems.append(f"{c['id']}: {o['path']} does not exist")
        harness = PD_ROOT / gen.HARNESS
        sources = {p.name: p.read_text(encoding="utf-8") for p in harness.glob("*.rs")}
        if not any(re.search(r"\bfn\s+" + re.escape(gen.INTERPRETER_TEST) + r"\w*\s*\(", t) for t in sources.values()):
            problems.append(f"no test starting with {gen.INTERPRETER_TEST} in {gen.HARNESS}")
        for fname in ["interp.rs", "meta.rs"]:
            for pat in CASE_ID_LITERALS:
                if pat in sources.get(fname, ""):
                    problems.append(f"{gen.HARNESS}/{fname} names case ids ({pat}): cases must stay data")
        negatives = {o for c in body["cases"] for o in (c["negative_control"] or {}).get("violates", [])}
        for oracle in body["params"]["oracles"]:
            if oracle not in negatives and oracle not in gen.NON_NEGATIVE_ORACLES:
                problems.append(f"oracle {oracle} has no negative control")
        print(f"{name}: {len(body['cases'])} cases, {len(body['params']['routing_table'])} routing rows, {len(negatives)} oracles with negative controls")
    for p in problems:
        print("FAIL", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
