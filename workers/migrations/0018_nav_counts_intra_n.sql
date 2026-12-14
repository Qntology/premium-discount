-- 일내 보정 계수의 적용 범위 표시 (P0-3 완결).
--
-- 0016 의 intra_up · intra_down 은 "그 버킷의 모든 관측"을 대표할 때만 정오 양자화 대신 쓸 수 있다.
-- 마이그레이션 이전 행이나 표 뒤집기(n 감소)로 일부 관측의 계수를 알 수 없게 된 버킷은
-- intra_n < n 이 되므로, 스윕은 안전하게 옛 정오 계산으로 폴백한다.
ALTER TABLE nav_counts ADD COLUMN "intra_n" INTEGER NOT NULL DEFAULT 0;