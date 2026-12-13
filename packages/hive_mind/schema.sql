-- Neon Serverless Postgres + pgvector schema for the Audio-swarm Hive Mind.
-- Replaces Google Drive `.lock` files with atomic row leases on `job_tickets`.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS job_tickets (
    job_id UUID PRIMARY KEY,
    track_id UUID NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN (
            'queued',
            'analyzing',
            'synthesizing',
            'critiquing',
            'mastering',
            'tagging',
            'completed',
            'failed',
            'pending_manual_colab'
        )
    ),
    compute_tier TEXT NOT NULL CHECK (
        compute_tier IN (
            'modal_l4',
            'modal_a10g',
            'modal_a100',
            'kaggle_t4x2',
            'hf_zerogpu',
            'manual_colab'
        )
    ),
    lease_owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (estimated_cost_usd >= 0.0),
    output_artifacts JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_job_tickets_lease_state
    ON job_tickets (status, lease_expires_at);

CREATE TABLE IF NOT EXISTS genre_recipes (
    recipe_id UUID PRIMARY KEY,
    genre TEXT NOT NULL CHECK (
        genre IN ('uk_garage', 'speed_garage', 'bassline', 'tech_house')
    ),
    source_url TEXT NOT NULL,
    bpm_min DOUBLE PRECISION NOT NULL CHECK (bpm_min > 0.0),
    bpm_max DOUBLE PRECISION NOT NULL CHECK (bpm_max >= bpm_min),
    swing_pct_min DOUBLE PRECISION NOT NULL CHECK (swing_pct_min >= 45.0 AND swing_pct_min <= 75.0),
    swing_pct_max DOUBLE PRECISION NOT NULL CHECK (
        swing_pct_max >= swing_pct_min AND swing_pct_max <= 75.0
    ),
    target_lufs DOUBLE PRECISION NOT NULL,
    drum_pattern_notes TEXT NOT NULL,
    bass_synth_patch JSONB NOT NULL,
    mixing_chain JSONB NOT NULL,
    arrangement_bars JSONB NOT NULL,
    embedding vector,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_genre_recipes_genre
    ON genre_recipes (genre);

CREATE TABLE IF NOT EXISTS critic_rewards (
    reward_id UUID PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES job_tickets(job_id) ON DELETE CASCADE,
    recipe_id UUID REFERENCES genre_recipes(recipe_id) ON DELETE SET NULL,
    dsp_hard_pass BOOLEAN NOT NULL,
    dsp_failures JSONB NOT NULL DEFAULT '[]'::jsonb,
    clap2_anchor_sim DOUBLE PRECISION NOT NULL,
    clap2_text_sim DOUBLE PRECISION NOT NULL,
    gemini_structure_score DOUBLE PRECISION,
    composite_score DOUBLE PRECISION NOT NULL,
    accepted BOOLEAN NOT NULL,
    actionable_feedback TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_critic_rewards_job_id
    ON critic_rewards (job_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_critic_rewards_recipe_id
    ON critic_rewards (recipe_id, created_at DESC);
