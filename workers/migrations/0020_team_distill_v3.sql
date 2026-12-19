-- Team-Distill v3: team scope, monotone epoch pulses, quota lanes, vector slots.
-- CN3-01/03/04/83/84/85/88. Never stores raw account ids, only caller-provided hashes.

CREATE TABLE IF NOT EXISTS nav_team_courses (
    app_hash TEXT NOT NULL,
    course_hash TEXT NOT NULL,
    team_scope_hash TEXT NOT NULL DEFAULT '',
    trait_lane TEXT NOT NULL DEFAULT 'quota_b' CHECK (trait_lane IN ('quota_b', 'quota_d')),
    steps_json TEXT NOT NULL,
    runs INTEGER NOT NULL DEFAULT 0,
    total_ms_sum INTEGER NOT NULL DEFAULT 0,
    record_ms INTEGER NOT NULL DEFAULT 0,
    ess_quorum REAL NOT NULL DEFAULT 0.0,
    declared_team_n INTEGER NOT NULL DEFAULT 1,
    is_public INTEGER NOT NULL DEFAULT 0 CHECK (is_public IN (0, 1)),
    grade INTEGER NOT NULL DEFAULT 0,
    conflict_bitmap_hex TEXT NOT NULL DEFAULT '0000000000000000',
    redline INTEGER NOT NULL DEFAULT 0 CHECK (redline IN (0, 1)),
    half_life_days REAL NOT NULL DEFAULT 14.0,
    PRIMARY KEY (app_hash, course_hash, team_scope_hash, trait_lane)
);

CREATE TABLE IF NOT EXISTS nav_team_epoch_pulses (
    epoch_id INTEGER NOT NULL,
    app_hash TEXT NOT NULL,
    course_hash TEXT NOT NULL,
    team_scope_hash TEXT NOT NULL DEFAULT '',
    account_hash TEXT NOT NULL,
    polarity INTEGER NOT NULL CHECK (polarity IN (-1, 1)),
    override_used INTEGER NOT NULL DEFAULT 0 CHECK (override_used IN (0, 1)),
    updated_day INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (epoch_id, app_hash, course_hash, team_scope_hash, account_hash)
);

CREATE TABLE IF NOT EXISTS nav_team_shortcut_duels (
    app_hash TEXT NOT NULL,
    from_cp TEXT NOT NULL,
    to_cp TEXT NOT NULL,
    shortcut_hash TEXT NOT NULL,
    team_scope_hash TEXT NOT NULL DEFAULT '',
    trait_lane TEXT NOT NULL DEFAULT 'quota_b' CHECK (trait_lane IN ('quota_b', 'quota_d')),
    win_runs INTEGER NOT NULL DEFAULT 0,
    ess_wins REAL NOT NULL DEFAULT 0.0,
    canonical_saved_ms_avg REAL NOT NULL DEFAULT 0.0,
    promoted INTEGER NOT NULL DEFAULT 0 CHECK (promoted IN (0, 1)),
    PRIMARY KEY (app_hash, from_cp, to_cp, shortcut_hash, team_scope_hash, trait_lane)
);

CREATE TABLE IF NOT EXISTS nav_team_vector_slots (
    app_hash TEXT NOT NULL,
    cp_hash TEXT NOT NULL,
    team_scope_hash TEXT NOT NULL,
    slot_idx INTEGER NOT NULL CHECK (slot_idx BETWEEN 0 AND 3),
    proto_q8_blob BLOB NOT NULL,
    kappa REAL NOT NULL DEFAULT 0.0,
    weight REAL NOT NULL DEFAULT 0.0,
    hits INTEGER NOT NULL DEFAULT 0,
    trait_mask INTEGER NOT NULL DEFAULT 0,
    cohort_commits INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (app_hash, cp_hash, team_scope_hash, slot_idx)
);

CREATE INDEX IF NOT EXISTS idx_nav_team_courses_public
    ON nav_team_courses(app_hash, team_scope_hash, trait_lane, is_public, grade);
CREATE INDEX IF NOT EXISTS idx_nav_team_pulses_epoch
    ON nav_team_epoch_pulses(epoch_id, app_hash, course_hash, team_scope_hash);

-- D-04: an account can move Absent -> First(p) -> Overridden(-p) exactly once.
-- The caller binds: epoch_id, app_hash, course_hash, team_scope_hash,
-- account_hash, polarity, updated_day.
-- This SQL is also exported by workers/www/src/team_distill.rs for tests.
