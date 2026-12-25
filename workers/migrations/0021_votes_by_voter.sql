-- 사람마다의 버릇(pd-verdict/4)을 보려면 한 사람의 최근 표를 찾아야 한다. 지금까지의 색인은 평가에서 시작한다
CREATE INDEX IF NOT EXISTS idx_eval_votes_voter ON eval_votes ("voter", "created_at");
