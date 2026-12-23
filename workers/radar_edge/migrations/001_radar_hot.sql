-- Cloudflare D1 Hot Plane Schema (`RADAR_DB`) for Audio-swarm 5-Minute Silent-Release Radar
-- All read routes (`GET /api/radar/health`, `/leaderboard`, `/diffs`) read exclusively from D1.

CREATE TABLE IF NOT EXISTS source_cursors (
    source_name TEXT PRIMARY KEY,
    cursor_value TEXT NOT NULL DEFAULT '',
    etag TEXT NOT NULL DEFAULT '',
    last_modified TEXT NOT NULL DEFAULT '',
    last_polled_utc TEXT NOT NULL DEFAULT '',
    last_success_utc TEXT NOT NULL DEFAULT '',
    consecutive_errors INTEGER NOT NULL DEFAULT 0,
    backoff_until_utc TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS seen_entities (
    entity_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    category_hint TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    triage_tier TEXT NOT NULL DEFAULT 'P2_WATCHLIST',
    is_silent_weight INTEGER NOT NULL DEFAULT 0,
    is_muted INTEGER NOT NULL DEFAULT 0,
    first_seen_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL,
    last_deep_dive_utc TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_seen_entities_source
    ON seen_entities (source_name, last_seen_utc DESC);

CREATE TABLE IF NOT EXISTS leaderboard_live (
    entity_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    rank_current INTEGER NOT NULL,
    rank_prev INTEGER NOT NULL DEFAULT 0,
    rank_delta INTEGER NOT NULL DEFAULT 0,
    model_name TEXT NOT NULL,
    org_or_author TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL,
    repo_url TEXT NOT NULL DEFAULT '',
    license TEXT NOT NULL,
    is_noncommercial INTEGER NOT NULL DEFAULT 0,
    commercial_allowed INTEGER NOT NULL DEFAULT 1,
    upgrade_triggered INTEGER NOT NULL DEFAULT 0,
    is_incumbent INTEGER NOT NULL DEFAULT 0,
    is_silent_weight INTEGER NOT NULL DEFAULT 0,
    status_badge TEXT NOT NULL DEFAULT 'TRACKED',
    quality_score REAL NOT NULL DEFAULT 0.0,
    l4_fit_score REAL NOT NULL DEFAULT 0.0,
    license_score REAL NOT NULL DEFAULT 0.0,
    velocity_score REAL NOT NULL DEFAULT 0.0,
    composite_score REAL NOT NULL DEFAULT 0.0,
    delta_vs_incumbent REAL NOT NULL DEFAULT 0.0,
    vram_gb REAL NOT NULL DEFAULT 0.0,
    sample_rate_hz INTEGER NOT NULL DEFAULT 48000,
    dataset_license_notice TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    updated_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_leaderboard_live_category_rank
    ON leaderboard_live (category, rank_current);

CREATE TABLE IF NOT EXISTS diff_events_5m (
    event_id TEXT PRIMARY KEY,
    tick_utc TEXT NOT NULL,
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    model_name TEXT NOT NULL DEFAULT '',
    source_name TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL,
    delta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_diff_events_5m_tick_desc
    ON diff_events_5m (tick_utc DESC);

CREATE TABLE IF NOT EXISTS daily_spend_ledger (
    day_utc TEXT PRIMARY KEY,
    spent_usd REAL NOT NULL DEFAULT 0.0,
    reserved_usd REAL NOT NULL DEFAULT 0.0,
    hard_cap_usd REAL NOT NULL DEFAULT 2.00,
    deep_dive_count INTEGER NOT NULL DEFAULT 0,
    deferred_count INTEGER NOT NULL DEFAULT 0,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS telegram_updates_seen (
    update_id INTEGER PRIMARY KEY,
    chat_id TEXT NOT NULL DEFAULT '',
    received_utc TEXT NOT NULL
);
