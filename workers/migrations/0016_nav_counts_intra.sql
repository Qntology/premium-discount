-- PD-Verdict v2 nav 스윕의 정오 양자화 오차 제거 (교차 감사 취약점 D).
--
-- nav_counts 는 (해시, 날짜, 종류, 규칙)의 정수 개수만 두고 관측 시각을 버린다. 압축 스윕(compressed_nav_evidence)는
-- 그래서 그날의 모든 관측을 정오(day * DAY_MS + 0.5 * DAY_MS)에 일렬로 세운다. 14일 반감기에서 ±12시간은
-- 2^(±0.5/14) − 1 ≈ ±2.51 % 의 근거량 오차이고, E = 2.0(min_evidence) 경계에서 unrated ↔ premium 역전을 낳는다.
--
-- 쓰기 시각(nowMs)은 이미 알고 있으므로, 그 순간의 일내 보정 계수 credit · 2^((t − day_start) / H) 를 버킷에 누적해 두면
-- 스윕은 day_start 기준으로 감쇠시켜 개별 관측을 전개한 것과 같은 값을 O(일) 로 얻는다(지수함수의 반군 성질).
-- 기준 반감기 H는 nav 트랙의 고정값 14일(NAV_INTRA_HALF_LIFE_MS)이고, 누적치는 0이면 "일내 보정 없음"으로
-- 옛 정오 계산으로 돌아간다(마이그레이션 이전 행).
ALTER TABLE nav_counts ADD COLUMN "intra_up" REAL NOT NULL DEFAULT 0;
ALTER TABLE nav_counts ADD COLUMN "intra_down" REAL NOT NULL DEFAULT 0;
