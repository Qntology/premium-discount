-- Cross-domain recursive-distillation cohort hygiene.
-- Raw cross-site graph edges remain on-device. The cloud stores only single-cc
-- vector lineage, HMAC account keys, and DP-ready timing aggregates.
CREATE TABLE IF NOT EXISTS nav_vector_lineage (
    "vector_hash" TEXT NOT NULL,
    "space" TEXT NOT NULL,
    "checkpoint_id" TEXT NOT NULL,
    "course_id" TEXT NOT NULL,
    "app" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "day" INTEGER NOT NULL,
    "account" TEXT NOT NULL,
    "stored" INTEGER NOT NULL DEFAULT 0,
    "verdict_recipe" TEXT NOT NULL DEFAULT '',
    "updated_at" INTEGER NOT NULL,
    PRIMARY KEY ("vector_hash", "space", "checkpoint_id", "course_id", "account")
);
CREATE INDEX IF NOT EXISTS idx_nav_vector_lineage_cohort
    ON nav_vector_lineage ("app", "course_id", "checkpoint_id", "day");

CREATE TABLE IF NOT EXISTS nav_cohort_daily (
    "lineage_key" TEXT NOT NULL,
    "day" INTEGER NOT NULL,
    "account" TEXT NOT NULL,
    "timing_sum_ms" REAL NOT NULL,
    "timing_n" INTEGER NOT NULL,
    "updated_at" INTEGER NOT NULL,
    PRIMARY KEY ("lineage_key", "day", "account")
);