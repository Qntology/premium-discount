#!/usr/bin/env python3
# PD-Verdict v4 참조 구현. contracts/verdict_v4.json(매개변수 + 사례 + 기대값)을 만든다.
#
# 실행: python contracts/gen_verdict_v4.py   (premium-discount 폴더에서. 파일을 다시 쓴다)
#
# v4 는 v1 에 사람마다의 기준선만 더한다. 뭐든 좋다는 사람의 추천은 글보다 그 사람을 말한다.
#   버릇   lean = Σ(표 − 같은 평가에 표를 준 다른 사람들의 평균(−1..1)) / (표의 수 + prior)
#   무게   u    = weight × credit × 2^(−age / H) × (1 − share × min(|lean|, 1)²)
#   값     v    = Σ(u × (sign − lean)) / (Σu + k)      (−1..1 로 자른다)
# 순위 · 등급은 v1 과 같다. 표를 준 사람을 모르면(lean 0) v1 과 같은 결과다 (main()이 확인한다).
#
# 매개변수를 정한 근거: benchmark 의 표의 세계(scripts/run_vote_world.py). 버릇이 다른 40명이 석 달 동안 누른 표에서, 모든 사람을
# 아는 판정자가 뚜렷하다고 보는 평결과 같은 비율이 88 % → 91 % (고를 때 본 40 세계와 보지 않은 40 세계 모두).
#
# 구현: 서버 workers/cron/src/verdicts.rs · crates/premium-discount-verdict (Params::v4, Habit, evidence_by_person)

import copy
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # contracts/ 에 __pycache__ 를 남기지 않는다
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_verdict_v1 as v1  # noqa: E402

RECIPE = "pd-verdict/4"
PARAMS = {**copy.deepcopy(v1.PARAMS), "habit": {"prior": 4.0, "share": 0.5}}
DAY = 86_400_000


def lean(votes, p=PARAMS):
    """votes: (표, 그 평가의 추천 수, 비추천 수). 수에는 이 표도 들어 있다"""
    total = seen = 0.0
    for sign, up, down in votes:
        others = up + down - 1
        if sign == 0 or others < 1:
            continue
        total += sign - max(-1.0, min(1.0, (up - down - sign) / others))
        seen += 1
    return total / (seen + p["habit"]["prior"])


def evidence(obs, leans, now, half_life, p=PARAMS):
    e = s = 0.0
    for o, lean_ in zip(obs, list(leans) + [0.0] * (len(obs) - len(leans))):
        if o["sign"] == 0:
            continue
        u = o["weight"] * o["credit"] * 2 ** (-max(now - o["at_ms"], 0) / half_life)
        u *= 1 - p["habit"]["share"] * min(abs(lean_), 1.0) ** 2
        e += u
        s += u * (o["sign"] - lean_)
    return e, max(-1.0, min(1.0, s / (e + p["k"])))


HABITS = [
    ("nobody_is_known_without_votes", []),
    ("a_single_vote_alone_says_nothing", [(1, 1, 0), (-1, 0, 1)]),
    ("one_vote_against_the_others_is_not_yet_a_habit", [(1, 1, 4)]),
    ("praises_what_others_blame", [(1, 1, 4), (1, 2, 5), (1, 1, 6), (1, 3, 3), (1, 2, 4)]),
    ("blames_what_others_praise", [(-1, 6, 1), (-1, 5, 2), (-1, 4, 1)]),
    ("votes_like_everybody", [(1, 5, 0), (-1, 0, 4), (1, 3, 1), (-1, 1, 3)]),
    ("a_withdrawn_vote_is_no_vote", [(0, 4, 4), (1, 5, 0)]),
    ("a_vote_just_changed_is_not_in_the_numbers_yet", [(-1, 5, 0)]),
]


def by_person(name, signs, leans, ages=()):
    now = v1.CASES[0]["now_ms"]
    obs = [{"kind": "vote", "sign": sign, "weight": 1.0, "credit": 1.0, "at_ms": now - (ages[i] if i < len(ages) else 0) * DAY} for i, sign in enumerate(signs)]
    e, v = evidence(obs, leans, now, PARAMS["tracks"]["pd"]["half_life_ms"])
    return {"name": name, "now_ms": now, "obs": obs, "leans": list(leans), "evidence": e, "value": v}


BY_PERSON = [
    by_person("three_who_praise_everything_say_less_than_three_others", [1, 1, 1], [0.8, 0.9, 1.1]),
    by_person("praise_of_somebody_who_blames_everything_counts_more", [1, 1, -1], [-0.7, 0.0, 0.1]),
    by_person("old_votes_with_habits_fade_too", [1, -1, 1, 1], [0.4, -0.3, 0.0, 0.6], [80, 20, 5, 0]),
    by_person("those_without_a_lean_are_taken_as_they_are", [1, 1, -1, 0], [0.5]),
    by_person("the_value_stays_in_its_range", [1] * 40, [-1.9] * 40),
]


def main():
    for c in v1.CASES:
        e, v = evidence(c["obs"], [], c["now_ms"], PARAMS["tracks"][c["track"]]["half_life_ms"])
        old = v1.verdict(c)
        if abs(e - old["evidence"]) > 1e-12 or abs(v - old["value"]) > 1e-12:
            raise SystemExit(f"버릇을 모르는데 {c['name']} 의 결과가 v1 과 다르다")
    out = {
        "recipe": RECIPE,
        "generated_by": "contracts/gen_verdict_v4.py",
        "tolerance": 1e-9,
        "params": PARAMS,
        "cases": [dict(c, expect=v1.verdict(c)) for c in v1.CASES],
        "habits": [{"name": name, "votes": [list(vote) for vote in votes], "lean": lean(votes)} for name, votes in HABITS],
        "by_person": BY_PERSON,
    }
    Path(__file__).with_name("verdict_v4.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for h in out["habits"]:
        print(f"{h['name']:<48} lean={h['lean']:+.4f}")
    for c in out["by_person"]:
        print(f"{c['name']:<56} E={c['evidence']:.4f} v={c['value']:+.4f}")
    print(f"사례 {len(out['cases'])}개(v1 그대로) + 버릇 {len(HABITS)}개 + 사람을 아는 사례 {len(BY_PERSON)}개")


if __name__ == "__main__":
    main()
