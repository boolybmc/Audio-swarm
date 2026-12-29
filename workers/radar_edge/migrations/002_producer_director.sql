-- Cloudflare D1 Schema Extension (`RADAR_DB`) for Autonomous Producer Director
-- Enables $0/month continuous scheduled studio sessions from Cloudflare Workers 5-min cron
-- without EVER adding a `schedule:` trigger to GitHub Actions.

CREATE TABLE IF NOT EXISTS producer_director_config (
    id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 0,
    mode TEXT NOT NULL DEFAULT 'originals_only',
    cadence_hours REAL NOT NULL DEFAULT 6.0,
    genres_json TEXT NOT NULL DEFAULT '["uk_garage","tech_house"]',
    favorite_artists_json TEXT NOT NULL DEFAULT '["sammy_virji","interplanetary_criminal","overmono","silva_bumpa","chris_lake","pawsa"]',
    custom_artists_json TEXT NOT NULL DEFAULT '[]',
    preferred_engine TEXT NOT NULL DEFAULT 'auto',
    target_tracks INTEGER NOT NULL DEFAULT 2,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    pass_score_threshold REAL NOT NULL DEFAULT 8.5,
    session_budget_cap_usd REAL NOT NULL DEFAULT 1.25,
    daily_budget_cap_usd REAL NOT NULL DEFAULT 2.00,
    club_humanize_stems INTEGER NOT NULL DEFAULT 1,
    dj_extended_mix INTEGER NOT NULL DEFAULT 1,
    rights_attestation_confirmed INTEGER NOT NULL DEFAULT 0,
    is_private_unreleased INTEGER NOT NULL DEFAULT 0,
    custom_vibe_note TEXT NOT NULL DEFAULT '',
    last_dispatched_utc TEXT NOT NULL DEFAULT '',
    last_brief_json TEXT NOT NULL DEFAULT '{}',
    today_utc TEXT NOT NULL DEFAULT '',
    today_spent_usd REAL NOT NULL DEFAULT 0.0,
    total_sessions_dispatched INTEGER NOT NULL DEFAULT 0,
    updated_utc TEXT NOT NULL DEFAULT ''
);
