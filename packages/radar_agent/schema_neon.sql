-- Dedicated Cold Neon Free Postgres Schema for `audio-swarm-radar`
-- Strictly separated from the Audio-swarm audio production Neon project so radar deep-dives
-- and research chat sessions never wake or consume CU-hours on the studio database.
-- Read endpoints on the Cloudflare Worker NEVER query Neon (they read D1 hot cache exclusively).

CREATE EXTENSION IF NOT EXISTS vector;

-- Durable Gemini 4 Neon Extra High research dossiers with pgvector semantic search
CREATE TABLE IF NOT EXISTS research_dossiers (
    entity_id TEXT PRIMARY KEY,
    category TEXT NOT NULL CHECK (
        category IN (
            'Full-Song Gen',
            'Stem Sep',
            'Live / Layer',
            'Inpaint / Edit',
            'Mix / Master',
            'MIR / Critic',
            'Symbolic / MIDI'
        )
    ),
    model_name TEXT NOT NULL,
    org_or_author TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL,
    repo_url TEXT NOT NULL DEFAULT '',
    license TEXT NOT NULL,
    is_noncommercial BOOLEAN NOT NULL DEFAULT FALSE,
    dataset_license_notice TEXT NOT NULL DEFAULT '',
    quality_score DOUBLE PRECISION NOT NULL CHECK (quality_score >= 0.0 AND quality_score <= 100.0),
    l4_fit_score DOUBLE PRECISION NOT NULL CHECK (l4_fit_score >= 0.0 AND l4_fit_score <= 100.0),
    license_score DOUBLE PRECISION NOT NULL CHECK (license_score >= 0.0 AND license_score <= 100.0),
    velocity_score DOUBLE PRECISION NOT NULL CHECK (velocity_score >= 0.0 AND velocity_score <= 100.0),
    composite_score DOUBLE PRECISION NOT NULL CHECK (composite_score >= 0.0 AND composite_score <= 100.0),
    status_badge TEXT NOT NULL DEFAULT 'TRACKED',
    commercial_allowed BOOLEAN NOT NULL DEFAULT TRUE,
    upgrade_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    is_silent_weight BOOLEAN NOT NULL DEFAULT FALSE,
    vram_gb DOUBLE PRECISION,
    sample_rate_hz INTEGER,
    summary TEXT NOT NULL DEFAULT '',
    dossier_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    interaction_id TEXT,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    embedding VECTOR(768),
    created_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_research_dossiers_category_composite
    ON research_dossiers (category, composite_score DESC);

CREATE INDEX IF NOT EXISTS idx_research_dossiers_updated
    ON research_dossiers (updated_utc DESC);

CREATE INDEX IF NOT EXISTS idx_research_dossiers_embedding_hnsw
    ON research_dossiers
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Stateful multi-turn research chat continuity (Studio SSE & Telegram /ask)
-- Stores Gemini Interactions API `previous_interaction_id` for low-latency server-side threading.
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    channel TEXT NOT NULL CHECK (channel IN ('telegram', 'studio')),
    chat_key TEXT NOT NULL,
    previous_interaction_id TEXT,
    last_model TEXT NOT NULL DEFAULT 'gemini-4-neon',
    last_thinking_level TEXT NOT NULL DEFAULT 'high',
    turn_count INTEGER NOT NULL DEFAULT 0,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (channel, chat_key)
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_updated
    ON chat_sessions (updated_utc DESC);
