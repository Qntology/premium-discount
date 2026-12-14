-- 스코프 기준선의 충분통계량 (교차 감사 취약점 E, PD-Verdict v3).
--
-- verdict_scopes · nav_verdict_scopes 는 (n, mean, sd) 만 두고 그 풀로 r = tanh((v − μ)/(sd + ε)) 를 만든다.
-- 판정 대상 자신이 평균에 섞여 있으면 |v − μ| 가 (n−1)/n 만큼 줄어 소표본(secondary 5 · primary 3)에서 등급
-- 진입 장벽이 왜곡된다. v3 는 자기를 뺀 동료 풀로 순위를 매긴다 (contracts/gen_verdict_v3.py).
--
-- 자기 차감은 (n, mean, sd) 만으로도 정확하지만, D1 이 합계 · 제곱합을 함께 두면
--  ① 크론이 값을 다시 읽지 않고 O(1) 로 되감을 수 있고, ② 로컬 원장(premium-discount-sds 의 Moments::without)
-- 이 같은 충분통계량을 쓰므로 서버와 로컬의 판정이 같은 수로 대조된다.
ALTER TABLE verdict_scopes ADD COLUMN "sum_v" REAL NOT NULL DEFAULT 0;
ALTER TABLE verdict_scopes ADD COLUMN "sum_v2" REAL NOT NULL DEFAULT 0;
ALTER TABLE nav_verdict_scopes ADD COLUMN "sum_v" REAL NOT NULL DEFAULT 0;
ALTER TABLE nav_verdict_scopes ADD COLUMN "sum_v2" REAL NOT NULL DEFAULT 0;
