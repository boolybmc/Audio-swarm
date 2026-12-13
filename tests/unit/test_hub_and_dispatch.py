"""Deterministic offline tests for OCI Hub gateway, dispatch workflow, UI, and SUMMARY.md."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import yaml  # type: ignore[import-untyped]
from fastapi.testclient import TestClient

from packages.contracts import CriticVerdict, DSPAnalysisReport, JobTicket, TrackManifest
from packages.orchestrator import (
    ComputeQuotaState,
    ZeroDollarComputeRouter,
    create_hub_app,
    render_summary_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_hub_gateway_health_cf_access_auth_route_and_mcp_tools() -> None:
    app = create_hub_app(
        cf_client_id="cf-id-test",
        cf_client_secret="cf-secret-test",
    )
    client = TestClient(app)

    # /health is open and returns policy version
    health = client.get("/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["policy_version"] == "2026.12"
    assert health_data["monthly_hard_spend_cap_usd"] == 0.0

    # Protected endpoints reject missing or wrong Cloudflare Zero Trust headers
    assert client.post("/jobs/route", json={"workload": "drop_preview_16bar"}).status_code == 401
    bad_headers = {
        "CF-Access-Client-Id": "wrong-id",
        "CF-Access-Client-Secret": "wrong-secret",
    }
    assert (
        client.post(
            "/jobs/route", json={"workload": "drop_preview_16bar"}, headers=bad_headers
        ).status_code
        == 401
    )

    good_headers = {
        "CF-Access-Client-Id": "cf-id-test",
        "CF-Access-Client-Secret": "cf-secret-test",
    }

    # /jobs/route returns deterministic $0 compute decision
    route_resp = client.post(
        "/jobs/route",
        headers=good_headers,
        json={
            "workload": "drop_preview_16bar",
            "quota": {
                "modal_spend_usd": 29.0,
                "kaggle_remaining_weekly_hours": 0.5,
                "hf_remaining_daily_minutes": 4.0,
            },
        },
    )
    assert route_resp.status_code == 200
    assert route_resp.json()["compute_tier"] == "hf_zerogpu"
    assert route_resp.json()["estimated_cost_usd"] == 0.0

    # /mcp tools/list exposes tools across all 5 MCP packages
    list_resp = client.post(
        "/mcp",
        headers=good_headers,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
    )
    assert list_resp.status_code == 200
    tool_names = {t["name"] for t in list_resp.json()["result"]["tools"]}
    assert "gdrive_list_input_tracks" in tool_names
    assert "dsp_analyze_track" in tool_names
    assert "dj_sanitize_and_tag_audio" in tool_names
    assert "tutorial_extract_genre_recipe" in tool_names
    assert "synth_list_engines" in tool_names

    # /mcp tools/call works for synth_list_engines and tutorial_validate_youtube_url
    engines_resp = client.post(
        "/mcp",
        headers=good_headers,
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "synth_list_engines", "arguments": {}},
        },
    )
    assert engines_resp.status_code == 200
    assert len(engines_resp.json()["result"]["engines"]) == 4

    yt_resp = client.post(
        "/mcp",
        headers=good_headers,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "tutorial_validate_youtube_url",
                "arguments": {"youtube_url": "https://youtu.be/dQw4w9WgXcQ"},
            },
        },
    )
    assert yt_resp.status_code == 200
    assert (
        yt_resp.json()["result"]["canonical_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    )


def test_swarm_dispatch_workflow_has_zero_schedule_cron_and_uses_ubuntu_2404() -> None:
    workflow_path = REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml"
    assert workflow_path.is_file()
    raw_text = workflow_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)

    # PyYAML parses top-level YAML key `on:` as boolean True
    triggers = parsed.get("on", parsed.get(True, {}))
    assert "repository_dispatch" in triggers
    assert "new_track_ingest" in triggers["repository_dispatch"]["types"]
    assert "workflow_dispatch" in triggers
    assert "schedule" not in triggers

    job = parsed["jobs"]["run-swarm-orchestrator"]
    assert job["runs-on"] == "ubuntu-24.04"


def test_mobile_control_panel_html_obeys_zero_load_and_no_secret_guardrails() -> None:
    html_path = REPO_ROOT / "docs" / "index.html"
    html = html_path.read_text(encoding="utf-8")
    lower = html.lower()

    # Strictly forbidden browser APIs & hardcoded secrets per AGENTS.md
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

    # Required live bindings aligned with swarm_dispatch.yml
    assert "new_track_ingest" in html
    assert "is_private_unreleased" in html
    assert "tutorial_youtube_url" in html
    assert "actions/workflows/swarm_dispatch.yml/runs?per_page=5" in html
    assert "BUILD_LOG.md" in html
    assert "SUMMARY.md" in html


def test_render_summary_markdown_includes_all_telemetry() -> None:
    track_id = uuid4()
    manifest = TrackManifest(
        track_id=track_id,
        source_drive_file_id="drive-1",
        source_sha256="d" * 64,
        original_filename="ukg_test.wav",
        staging_b2_key="staging/ukg_test.wav",
        duration_sec=180.0,
        rights_attestation_confirmed=True,
        target_genre="uk_garage",
    )
    ticket = JobTicket(
        job_id=uuid4(),
        track_id=track_id,
        status="completed",
        compute_tier="modal_l4",
        output_artifacts={"dj_tagged_wav": "out/ukg_test.wav"},
    )
    dsp = DSPAnalysisReport(
        bpm=132.0,
        bpm_confidence=0.98,
        downbeat_sec=0.01,
        beat_grid_sec=[0.01, 0.4645],
        swing_ratio_pct=60.0,
        key_camelot="8A",
        key_musical="A minor",
        sub_mono_correlation_120hz=0.97,
        integrated_lufs=-8.4,
        true_peak_dbtp=-1.05,
        crest_factor_db=7.6,
    )
    verdict = CriticVerdict(
        dsp_hard_pass=True,
        dsp_failures=[],
        clap2_anchor_sim=0.88,
        clap2_text_sim=0.54,
        gemini_structure_score=None,
        composite_score=0.84,
        accepted=True,
        actionable_feedback="Cleared for club master.",
    )
    decision = ZeroDollarComputeRouter().route("drop_preview_16bar", ComputeQuotaState())

    md = render_summary_markdown(
        ticket,
        manifest=manifest,
        verdict=verdict,
        dsp_report=dsp,
        route_decision=decision,
        timestamp_utc="2026-12-13T22:45:00Z",
    )

    assert "# SUMMARY.md" in md
    assert "`completed`" in md
    assert "`modal_l4`" in md
    assert "`ukg_test.wav`" in md
    assert "`0.8400`" in md
    assert "`out/ukg_test.wav`" in md
