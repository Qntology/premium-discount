#!/usr/bin/env python3
# PD-Verdict v3 참조 구현. contracts/verdict_v3.json(매개변수 + 사례 + 기대값)을 만든다.
#
# 실행: python contracts/gen_verdict_v3.py   (premium-discount 폴더에서. 파일을 다시 쓴다)
#
# v3 는 v2 의 매개변수 · 규칙에 순위 기준선만 바꾼다: 3번의 기준선을 **동료 풀에서만** 만든다.
#   r = tanh((v − mean_without(v)) / (sd_without(v) + eps))
# 판정 대상 자신의 값이 평균에 섞여 있으면 |v − μ| 가 그 만큼 줄어든다 (n 표 중 자기 한 표 → (n−1)/n).
# 소표본 스코프(secondary 5 · primary 3 등)에서는 등급 진입 장벽이 실제로 왜곡된다
# (교차 감사 취약점 E). 로컬 원장 crates/premium-discount-sds 의 CovariateMoments 는 이미
# Moments::without 로 같은 규칙을 쓴다 — v3 는 서버 스코프 기준선을 그 규칙에 맞춘다.
#
# 자기 제외 후 남는 표가 min_obs 보다 적으면 그 단계는 쓰지 않는다(더 엄격하다).
# v1 · v2 판정은 자기 코드가 self_exclusive = false 로 지나가므로 그대로 재현된다 (main()이 확인한다).
#
# 구현: 서버 workers/cron/src/verdict.ts (SELF_EXCLUSIVE 분기) · crates/premium-discount-verdict (Params::v3)

import copy
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # contracts/ 에 __pycache__ 를 남기지 않는다
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_verdict_v1 as v1  # noqa: E402
import gen_verdict_v2 as v2  # noqa: E402

RECIPE = "pd-verdict/3"

PARAMS = copy.deepcopy(v2.PARAMS)
PARAMS["self_exclusive"] = True

ob = v2.ob
bl = v1.bl
case = v1.case
LEVELS = v1.LEVELS


def without(b, v):
    """(n, mean, sd) 에서 값 하나를 뺀 기준선. 모집단 표준편차이므로 (n, sum, sum²) 로 되감는다."""
    n = b["n"]
    if n == 0:
        return dict(b)
    rest = n - 1
    if rest == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0}
    mean = (n * b["mean"] - v) / rest
    sum_sq = n * (b["sd"] * b["sd"] + b["mean"] * b["mean"]) - v * v
    var = max(0.0, sum_sq / rest - mean * mean)
    return {"n": rest, "mean": mean, "sd": math.sqrt(var)}


def judge(e, v, c, p=PARAMS):
    track = p["tracks"][c["track"]]
    level = base = None
    for lv in LEVELS:
        b = c.get("baseline", {}).get(lv)
        if b is None:
            continue
        peer = without(b, v) if p.get("self_exclusive", False) else b
        if peer["n"] >= track["min_obs"][lv]:
            level, base = lv, peer
            break
    r = math.tanh((v - base["mean"]) / (base["sd"] + p["eps"])) if base is not None else None
    win = loss = None
    duel = c.get("duel")
    if duel is not None and duel["wins"] + duel["losses"] >= p["duel_min"]:
        meetings = duel["wins"] + duel["losses"]
        win, loss = duel["wins"] / meetings, duel["losses"] / meetings
    prev = c["prev"]["tier"]
    superseded = c.get("superseded", False)

    reasons = []
    if superseded:
        tier = "discount"
        reasons.append("superseded")
    elif e < p["min_evidence"]:
        tier = "unrated"
        reasons.append("low_evidence")
    else:
        rank_high = r is not None and r >= p["enter"]
        rank_low = r is not None and r <= -p["enter"]
        duel_win = win is not None and win >= p["duel_rate"]
        duel_loss = loss is not None and loss >= p["duel_rate"]
        if v >= p["floor"] and (rank_high or duel_win):
            tier = "premium"
            reasons.append("rank_high" if rank_high else "duel_win")
        elif v <= -p["floor"] and (rank_low or duel_loss):
            tier = "discount"
            reasons.append("rank_low" if rank_low else "duel_loss")
        elif prev == "premium" and v > 0 and ((r is not None and r >= p["exit"]) or (r is None and duel_win)):
            tier = "premium"
            reasons.append("held")
        elif prev == "discount" and v < 0 and ((r is not None and r <= -p["exit"]) or (r is None and duel_loss)):
            tier = "discount"
            reasons.append("held")
        else:
            tier = "neutral"
            if rank_high or rank_low or duel_win or duel_loss:
                reasons.append("floor")
    reasons.append(f"level:{level}" if level else "no_baseline")

    if tier == "premium":
        grade = 2 if r is not None and r >= p["strong"] else 1
    elif tier == "discount":
        grade = -2 if superseded or (r is not None and r <= -p["strong"]) else -1
    elif tier == "neutral":
        grade = 0
    else:
        grade = None
    since = c["prev"]["since_ms"] if tier == prev else c["now_ms"]
    return {"evidence": e, "value": v, "level": level, "rank": r, "tier": tier, "grade": grade, "since_ms": since, "reasons": reasons}


def verdict(c, p=PARAMS):
    track = p["tracks"][c["track"]]
    e, s = v1.evidence(c["obs"], c["now_ms"], track["half_life_ms"])
    v = s / (e + p["k"])
    return judge(e, v, c, p)


# v2 의 사례를 v3 규칙으로 다시 판정한다 (결과는 recipe 마다 다르다 — 그래서 recipe 를 남긴다)
CASES = list(v2.CASES) + [
    case(
        "self_excluded_rank_leads_further_in_a_small_scope",
        "drop",
        [ob(1, 0, "vote")] * 4,
        {"secondary": bl(8, 0.05, 0.2)},
        note="v = 0.667 을 자기 포함 평균 0.05 와 비교하면 r = 0.986, 자기 제외 평균 −0.104 와 비교하면 r = 1.000 으로 갈린다",
    ),
    case(
        "tight_peer_spread_after_removing_self",
        "chat",
        [ob(1, 0, "vote")] * 3,
        {"secondary": bl(8, 0.42, 0.1)},
        note="제외 후 동료의 흩어짐(sd ≈ 0.133 → 0.089)을 쓰므로 r 가 갈린다. 자기 한 표가 분모를 부풀리고 있었다",
    ),
    case(
        "scope_of_exactly_min_obs_needs_one_peer_more",
        "web",
        [ob(1, 0)] * 10,
        {"secondary": bl(8, -0.2, 0.3)},
        note="secondary min_obs 8: 자기를 빼면 동료 7명이라 그 단계를 쓰지 않는다 → 기준선 없음 → neutral (v2 는 premium)",
    ),
    case(
        "peer_of_one_self_alone_has_no_baseline",
        "web",
        [ob(1, 0)] * 8,
        {"secondary": bl(1, 0.9, 0.0)},
        note="스코프에 자기 한 표뿐이면 기준선이 없다. 등급은 근거만으로 매긴다 (duel 없음 → neutral)",
    ),
    case(
        "duel_still_decides_without_a_peer_pool",
        "pd",
        [ob(1, 0, "vote")] * 3,
        {"secondary": bl(1, 0.0, 0.1)},
        duel=(7, 1),
        note="자기 제외로 기준선이 사라져도 duel 승률이 있으면 premium (r 없이도 판단된다)",
    ),
]


def main():
    # v1 · v2 는 자기 제외가 꺼져 있어 옛 결과 그대로여야 한다
    legacy_off = copy.deepcopy(PARAMS)
    legacy_off["self_exclusive"] = False
    for c in v2.CASES:
        if verdict(c, legacy_off) != v2.verdict(c):
            raise SystemExit(f"self_exclusive = false 인데 {c['name']} 의 결과가 v2 와 달라졌다")
    changed = [c["name"] for c in v2.CASES if verdict(c) != v2.verdict(c)]
    out = {
        "recipe": RECIPE,
        "generated_by": "contracts/gen_verdict_v3.py",
        "tolerance": 1e-9,
        "params": PARAMS,
        "cases": [dict(c, expect=verdict(c)) for c in CASES],
    }
    path = Path(__file__).with_name("verdict_v3.json")
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    for c in out["cases"][-5:]:
        x = c["expect"]
        rank = "null" if x["rank"] is None else f"{x['rank']:+.4f}"
        print(f"{c['name']:<46} E={x['evidence']:.4f} v={x['value']:+.4f} r={rank:>7} {x['tier']:<8} grade={x['grade']} {x['reasons']}")
    print(f"사례 {len(CASES)}개 (v2 {len(v2.CASES)}개 + v3 {len(CASES) - len(v2.CASES)}개), 자기 제외로 결과가 움직인 v2 사례 {len(changed)}개")


if __name__ == "__main__":
    main()
