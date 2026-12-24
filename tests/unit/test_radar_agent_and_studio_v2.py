"""Deterministic offline unit tests for Milestone 3 (Radar Agent, Edge Config & Studio V2 UI)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from packages.radar_agent import (
    RADAR_CATEGORIES,
    build_baseline_payload,
    compute_composite_score,
    evaluate_upgrade_status,
    render_d1_seed_sql,
    render_neon_seed_sql,
)
from packages.radar_agent.seed_baseline import main as seed_main

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_radar_neon_schema_and_d1_migration_and_wrangler_guardrails() -> None:
    """Verify cold Neon HNSW schema, D1 hot migration indexes, and zero-KV wrangler.toml."""
    neon_sql = (REPO_ROOT / "packages" / "radar_agent" / "schema_neon.sql").read_text(
        encoding="utf-8"
    )
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in neon_sql
    assert "research_dossiers" in neon_sql
    assert "VECTOR(768)" in neon_sql
    assert "USING hnsw (embedding vector_cosine_ops)" in neon_sql
    assert "chat_sessions" in neon_sql
    assert "previous_interaction_id" in neon_sql

    d1_sql = (REPO_ROOT / "workers" / "radar_edge" / "migrations" / "001_radar_hot.sql").read_text(
        encoding="utf-8"
    )
    for table in (
        "source_cursors",
        "seen_entities",
        "leaderboard_live",
        "diff_events_5m",
        "daily_spend_ledger",
        "telegram_updates_seen",
    ):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in d1_sql
    assert "(category, rank_current)" in d1_sql
    assert "(tick_utc DESC)" in d1_sql

    wrangler = (REPO_ROOT / "workers" / "radar_edge" / "wrangler.toml").read_text(encoding="utf-8")
    assert 'crons = ["*/5 * * * *"]' in wrangler
    assert 'binding = "RADAR_DB"' in wrangler
    assert 'binding = "DEEP_DIVE_WORKFLOW"' in wrangler
    assert 'class_name = "RadarDeepDiveWorkflow"' in wrangler
    assert "limit = 30, period = 60" in wrangler
    assert "kv_namespaces" not in wrangler.lower()


def test_radar_baseline_seed_7_categories_composite_math_and_cc_by_nc_quarantine(
    tmp_path: Path,
) -> None:
    """Verify 7-category seed scores, commercial UPGRADE_TRIGGERs, and CC-BY-NC blocking."""
    assert len(RADAR_CATEGORIES) == 7
    assert compute_composite_score(
        quality_score=94.5, l4_fit_score=93.0, license_score=84.0, velocity_score=92.0
    ) == pytest.approx(91.65)

    # CC-BY-NC can NEVER trigger commercial UPGRADE_TRIGGER even with huge score delta
    badge, commercial, triggered = evaluate_upgrade_status(
        composite_score=99.0,
        incumbent_composite=80.0,
        license_str="CC-BY-NC-4.0",
        license_score=95.0,
        l4_fit_score=95.0,
    )
    assert badge == "PRIVATE_DJ_PREP_ONLY"
    assert commercial is False
    assert triggered is False

    payload = build_baseline_payload()
    assert payload["categories"] == list(RADAR_CATEGORIES)
    by_name = {m["model_name"]: m for m in payload["models"]}

    # Verified commercial UPGRADE_TRIGGER candidates
    for winner in ("SubRoformer 48k", "StemFX + MultiAFx", "CLAP2-L"):
        assert by_name[winner]["status_badge"] == "UPGRADE_TRIGGER"
        assert by_name[winner]["commercial_allowed"] is True
        assert by_name[winner]["upgrade_triggered"] is True

    # Verified ACE-Music V1 Flash upstream repo URL, Community License notice, & WildSongBench score
    flash_row = by_name["ACE-Music V1 Flash"]
    assert flash_row["repo_url"] == "https://github.com/ACE-Music/ACE-Music-V1-Flash"
    assert "ACE-Music-Community-500K" in flash_row["license"]
    assert "$500,000" in flash_row["dataset_license_notice"]
    assert flash_row["commercial_allowed"] is True
    assert flash_row["composite_score"] == pytest.approx(93.2)

    # Verified CC-BY-NC PRIVATE_DJ_PREP_ONLY quarantined candidates
    for nc_model in ("Meta DeFormer-M", "MuScriptor", "YuE2"):
        assert by_name[nc_model]["is_noncommercial"] is True
        assert by_name[nc_model]["commercial_allowed"] is False
        assert by_name[nc_model]["upgrade_triggered"] is False
        assert by_name[nc_model]["status_badge"] == "PRIVATE_DJ_PREP_ONLY"
        assert "cc-by-nc" in by_name[nc_model]["license"].lower()

    # Deterministic SQL outputs & CLI
    d1_sql = render_d1_seed_sql()
    assert "INSERT OR REPLACE INTO leaderboard_live" in d1_sql
    assert "archimickey/SubRoformer" in d1_sql

    neon_sql = render_neon_seed_sql()
    assert "INSERT INTO research_dossiers" in neon_sql
    assert "ON CONFLICT (entity_id) DO UPDATE" in neon_sql

    out_json = tmp_path / "seed.json"
    assert seed_main(["--format", "json", "--output", str(out_json)]) == 0
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded["models"]) == len(payload["models"])


def test_studio_html_v2_autopilot_pass7_silent_radar_and_automation_prompt() -> None:
    """Verify docs/index.html Milestone 3 controls, 1-key payloads, zero banned tokens, and docs."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    lower = html.lower()

    # Strict forbidden APIs & secret prefixes
    for forbidden in (
        "audiocontext",
        "webkitaudiocontext",
        "<audio",
        "<canvas",
        "webgl",
        "ghp_",
        "github_pat_",
        "aizasy",
        "sk-",
    ):
        assert forbidden not in lower, f"Forbidden token '{forbidden}' found in docs/index.html"

    # Every repository_dispatch payload MUST wrap fields inside client_payload: { job ... } (1 key)
    dispatch_blocks = re.findall(
        r"event_type:\s*\"(?P<ev>[^\"]+)\"\s*,\s*client_payload:\s*\{(?P<keys>[^}]*)\}",
        html,
        flags=re.DOTALL,
    )
    event_types = {ev for ev, _ in dispatch_blocks}
    assert {
        "new_track_ingest",
        "audio-swarm-autopilot",
        "audio-swarm-taste-feedback",
    }.issubset(event_types)
    for ev, keys_raw in dispatch_blocks:
        top_keys = [
            tok.strip().split(":", 1)[0].strip().strip("\"'")
            for tok in keys_raw.split(",")
            if tok.strip()
        ]
        assert top_keys == ["job"], (
            f"event_type '{ev}' must have strictly 1 top-level key 'job', got {top_keys}"
        )

    # Required Milestone 3 Studio tokens: Autopilot + Digest + Keep/Kill + Pass 7 + Silent Radar
    for token in (
        "Autopilot Session",
        "Morning A&amp;R Digest",
        "docs/autopilot_digest.json",
        "docs/taste_memory.json",
        "audio-swarm-taste-feedback",
        "👍 Keep",
        "👎 Kill",
        "subroformer_4stem_48k",
        "SubRoformer 48k",
        "stemfx_transfer",
        "lavasr_vocal_restore",
        "allow_noncommercial_private_prep",
        "PRIVATE DJ PREP ONLY",
        "Silent Radar &amp; Research",
        "radarUrlInput",
        "radarPassInput",
        "UPGRADE TRIGGER",
        "NEW SILENT",
        "CC-BY-NC",
        "GET /api/radar/diffs",
        "POST /api/radar/chat/stream",
        "POST /api/radar/dive",
        "Extra High",
        "Paste-URL-to-Audit",
    ):
        assert token in html, f"Missing Milestone 3 UI token '{token}' in docs/index.html"

    # Antigravity automation prompt doc
    auto_doc = (REPO_ROOT / "docs" / "ANTIGRAVITY_AUTOMATION_PROMPT.md").read_text(encoding="utf-8")
    assert "AI Credit Overages" in auto_doc
    assert "DEFERRED_TO_ANTIGRAVITY" in auto_doc
    assert "P2_WATCHLIST" in auto_doc
    assert "CC-BY-NC" in auto_doc

    # Global workflow guardrail check across ALL workflows: zero schedule:, <= 25 inputs
    for wf_path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        triggers = parsed.get("on", parsed.get(True, {}))
        assert "schedule" not in triggers, f"Forbidden schedule: trigger in {wf_path.name}"
        if "workflow_dispatch" in triggers and isinstance(triggers["workflow_dispatch"], dict):
            inputs = triggers["workflow_dispatch"].get("inputs") or {}
            assert len(inputs) <= 25, f"{wf_path.name} exceeds 25 workflow_dispatch inputs"
