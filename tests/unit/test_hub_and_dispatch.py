"""Deterministic offline tests for OCI Hub gateway, dispatch workflow, UI, and SUMMARY.md."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import httpx
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from fastapi.testclient import TestClient
from google.oauth2.credentials import Credentials

from packages.agents import GoogleGenAIAudioCritic
from packages.contracts import CriticVerdict, DSPAnalysisReport, JobTicket, TrackManifest
from packages.hive_mind import HiveMindStore, resolve_neon_dsn
from packages.mcp_gdrive_byos import (
    B2Config,
    B2StagingClient,
    GoogleDriveBYOSClient,
    RightsAttestationError,
    load_oauth_credentials_from_env,
)
from packages.mcp_tutorial_vision import TutorialVisionExtractor, resolve_gemini_api_key
from packages.orchestrator import (
    ComputeQuotaState,
    LiveConfigurationError,
    ZeroDollarComputeRouter,
    create_hub_app,
    has_live_cloud_env,
    inspect_live_readiness,
    render_summary_markdown,
    run_cli_orchestration,
    sanitize_error_message,
)
from packages.orchestrator.runner import main as runner_main
from packages.workers import execute_modal_synthesis, load_modal_credentials_from_env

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
    assert "schedule:" not in raw_text.lower().split("\n", maxsplit=3)[-1] or (
        "schedule" not in triggers
    )

    assert parsed["permissions"]["contents"] == "write"
    job = parsed["jobs"]["run-swarm-orchestrator"]
    assert job["runs-on"] == "ubuntu-24.04"

    steps = job["steps"]
    runner_step = next(s for s in steps if "orchestrator CLI" in s.get("name", ""))
    step_env: dict[str, str] = runner_step["env"]

    expected_secrets = (
        "NEON_DATABASE_URL",
        "B2_BUCKET_NAME",
        "B2_ENDPOINT_URL",
        "B2_KEY_ID",
        "B2_APP_KEY",
        "GEMINI_API_KEY",
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
    )
    for secret_name in expected_secrets:
        assert secret_name in step_env, f"Missing secret mapping for {secret_name}"
        assert step_env[secret_name] == f"${{{{ secrets.{secret_name} }}}}"

    # Ensure explicit false for is_private_unreleased is preserved (not clobbered by `|| 'true'`)
    private_expr = step_env["SWARM_IS_PRIVATE_UNRELEASED"]
    assert "format('{0}', inputs.is_private_unreleased)" in private_expr
    assert "format('{0}', github.event.client_payload.job.is_private_unreleased)" in private_expr
    assert "format('{0}', github.event.client_payload.is_private_unreleased)" in private_expr
    assert "github.event.client_payload.is_private_unreleased ||" not in private_expr
    assert "github.event.client_payload.job.is_private_unreleased ||" not in private_expr

    # Strictly enforce GitHub Actions <= 25 workflow_dispatch.inputs limit (14 core + catch-all)
    inputs_cfg = triggers["workflow_dispatch"]["inputs"]
    assert len(inputs_cfg) <= 25, (
        f"GitHub Actions allows at most 25 workflow_dispatch.inputs; got {len(inputs_cfg)}"
    )
    assert len(inputs_cfg) <= 15
    expected_core_inputs = {
        "original_filename",
        "target_genre",
        "engine",
        "creative_prompt",
        "strict_neural",
        "remix_strength",
        "separation_mode",
        "pre_clean_vocals",
        "auto_serato_hotcues",
        "load_palette_id",
        "save_palette_name",
        "reference_cluster_json",
        "rights_attestation_confirmed",
        "is_private_unreleased",
        "extra_options_json",
    }
    assert set(inputs_cfg.keys()) == expected_core_inputs
    assert inputs_cfg["engine"]["default"] == "ace_music_v1_flash"
    assert inputs_cfg["engine"]["options"] == [
        "ace_music_v1_flash",
        "lyria_4",
        "lyria_35",
        "magenta_rt3_layer",
        "symbolic_music_skill",
        "ace_step_15_xl",
        "ace_step_15_xl_sft",
        "humaneness_jukebox_12",
        "dsp_master_only",
        "stem_lab_roformer",
        "stable_audio_3_inpaint",
    ]
    assert inputs_cfg["pre_clean_vocals"]["default"] is False
    assert inputs_cfg["separation_mode"]["default"] == "four_stem"
    assert inputs_cfg["auto_serato_hotcues"]["default"] is True
    assert inputs_cfg["strict_neural"]["default"] is True
    assert inputs_cfg["remix_strength"]["default"] == "0.65"
    assert inputs_cfg["extra_options_json"]["default"] == "{}"

    # Verify all step env vars wire both core inputs and advanced repository_dispatch fields
    for env_key in (
        "SWARM_ENGINE",
        "SWARM_FLOW_MUSIC_SOURCE_URL",
        "SWARM_MAIN_DRIVE_FILE_ID",
        "SWARM_REFERENCE_CLUSTER_JSON",
        "SWARM_CLUSTER_MATCHERING_ENABLED",
        "SWARM_RETAKE_AT_SEC",
        "SWARM_INPAINT_START_SEC",
        "SWARM_INPAINT_END_SEC",
        "SWARM_LORA_ADAPTER_NAME",
        "SWARM_LORA_SCALE",
        "SWARM_BATCH_ID",
        "SWARM_EXTRA_OPTIONS_JSON",
    ):
        assert env_key in step_env, f"Missing step env mapping '{env_key}'"
    assert (
        "format('{0}', github.event.client_payload.job.cluster_matchering_enabled)"
        in step_env["SWARM_CLUSTER_MATCHERING_ENABLED"]
    )
    assert (
        "format('{0}', github.event.client_payload.cluster_matchering_enabled)"
        in step_env["SWARM_CLUSTER_MATCHERING_ENABLED"]
    )

    # Every `inputs.<name>` referenced in step env MUST exist in workflow_dispatch.inputs
    import re

    for env_key, expr in step_env.items():
        for referenced_input in re.findall(r"\binputs\.([A-Za-z0-9_]+)", str(expr)):
            assert referenced_input in inputs_cfg, (
                f"{env_key} references undeclared workflow_dispatch input "
                f"'inputs.{referenced_input}'"
            )

    run_cmd = runner_step["run"]
    assert '--filename "$SWARM_ORIGINAL_FILENAME"' in run_cmd
    assert '--genre "$SWARM_TARGET_GENRE"' in run_cmd
    assert '--rights-confirmed "$SWARM_RIGHTS_ATTESTATION_CONFIRMED"' in run_cmd
    assert '--private-unreleased "$SWARM_IS_PRIVATE_UNRELEASED"' in run_cmd
    assert '--tutorial-youtube-url "$SWARM_TUTORIAL_YOUTUBE_URL"' in run_cmd
    assert '--engine "$SWARM_ENGINE"' in run_cmd
    assert '--flow-music-url "$SWARM_FLOW_MUSIC_SOURCE_URL"' in run_cmd
    assert '--main-drive-file-id "$SWARM_MAIN_DRIVE_FILE_ID"' in run_cmd
    assert '--reference-cluster-json "$SWARM_REFERENCE_CLUSTER_JSON"' in run_cmd
    assert '--cluster-matchering-enabled "$SWARM_CLUSTER_MATCHERING_ENABLED"' in run_cmd
    assert '--retake-at-sec "$SWARM_RETAKE_AT_SEC"' in run_cmd
    assert '--creative-prompt "$SWARM_CREATIVE_PROMPT"' in run_cmd

    push_step = next(s for s in steps if "Commit and push" in s.get("name", ""))
    assert "git pull --rebase --autostash" in push_step["run"]
    assert "git push origin HEAD:main" in push_step["run"]
    warmup_raw = (REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml").read_text(
        encoding="utf-8"
    )
    assert "git pull --rebase --autostash" in warmup_raw
    assert '--pre-clean-vocals "$SWARM_PRE_CLEAN_VOCALS"' in run_cmd
    assert '--separation-mode "$SWARM_SEPARATION_MODE"' in run_cmd
    assert '--inpaint-start-sec "$SWARM_INPAINT_START_SEC"' in run_cmd
    assert '--inpaint-end-sec "$SWARM_INPAINT_END_SEC"' in run_cmd
    assert '--save-palette-name "$SWARM_SAVE_PALETTE_NAME"' in run_cmd
    assert '--load-palette-id "$SWARM_LOAD_PALETTE_ID"' in run_cmd
    assert '--auto-serato-hotcues "$SWARM_AUTO_SERATO_HOTCUES"' in run_cmd
    assert '--strict-neural "$SWARM_STRICT_NEURAL"' in run_cmd
    assert '--remix-strength "$SWARM_REMIX_STRENGTH"' in run_cmd
    assert '--lora-adapter-name "$SWARM_LORA_ADAPTER_NAME"' in run_cmd
    assert '--lora-scale "$SWARM_LORA_SCALE"' in run_cmd
    assert '--batch-id "$SWARM_BATCH_ID"' in run_cmd
    assert '--extra-options-json "$SWARM_EXTRA_OPTIONS_JSON"' in run_cmd
    assert "--require-live" in run_cmd

    # Ensure step summary & SUMMARY.md + JSON telemetry + palettes commit always run with [skip ci]
    summary_step = next(s for s in steps if "GitHub Step Summary" in s.get("name", ""))
    assert summary_step.get("if") == "always()"

    commit_step = steps[-1]
    assert commit_step.get("if") == "always()"
    commit_run = commit_step["run"]
    assert "SUMMARY.md" in commit_run
    assert "docs/latest_status.json" in commit_run
    assert "docs/run_history.json" in commit_run
    assert "docs/sound_palettes.json" in commit_run
    assert "[skip ci]" in commit_run
    assert "git commit" in commit_run
    assert "git push" in commit_run


def test_dispatch_payload_10_prop_limit_and_shell_quoting_regression() -> None:
    """Regression guard for GitHub 422 (<=10 client_payload keys) and shell-safe env quoting."""
    import re
    import shutil
    import subprocess
    import sys

    # 1. Verify docs/index.html wraps all job fields inside `client_payload: { job }` (<= 10 keys)
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "https://api.github.com/repos/${repo}/dispatches" in html

    dispatch_match = re.search(
        r"event_type:\s*\"new_track_ingest\"\s*,\s*client_payload:\s*\{(?P<keys>[^}]*)\}",
        html,
        flags=re.DOTALL,
    )
    assert dispatch_match is not None, (
        "docs/index.html must dispatch nested `client_payload: { job }` object"
    )
    top_level_tokens = [
        tok.strip().split(":", 1)[0].strip().strip("\"'")
        for tok in dispatch_match.group("keys").split(",")
        if tok.strip()
    ]
    assert top_level_tokens == ["job"], (
        f"Expected single top-level key 'job', got {top_level_tokens}"
    )
    assert len(top_level_tokens) <= 10

    job_block_match = re.search(
        r"const\s+job\s*=\s*\{(?P<body>.*?)\};",
        html,
        flags=re.DOTALL,
    )
    assert job_block_match is not None, (
        "Missing `const job = { ... };` payload block in docs/index.html"
    )
    job_body = job_block_match.group("body")
    for expected_job_field in (
        "original_filename",
        "main_drive_file_id",
        "target_genre",
        "engine",
        "mrt3_role",
        "mrt3_mirror",
        "creative_prompt",
        "flow_music_source_url",
        "tutorial_youtube_url",
        "export_stems_and_midi",
        "reference_cluster_json",
        "cluster_matchering_enabled",
        "retake_at_sec",
        "pre_clean_vocals",
        "separation_mode",
        "inpaint_start_sec",
        "inpaint_end_sec",
        "save_palette_name",
        "load_palette_id",
        "auto_serato_hotcues",
        "strict_neural",
        "remix_strength",
        "lora_adapter_name",
        "lora_scale",
        "batch_id",
        "rights_attestation_confirmed",
        "is_private_unreleased",
        "studio_mode",
        "source",
    ):
        assert re.search(rf"\b{re.escape(expected_job_field)}\s*:", job_body), (
            f"Field '{expected_job_field}' missing inside `const job` in docs/index.html"
        )

    # 2. Verify swarm_dispatch.yml parses cleanly, has zero schedule:, reads client_payload.job.*,
    #    enforces precedence (inputs -> client_payload.job -> client_payload), and avoids raw
    #    `${{ ... }}` interpolation inside any `run:` block.
    workflow_raw = (REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml").read_text(
        encoding="utf-8"
    )
    parsed = yaml.safe_load(workflow_raw)
    triggers = parsed.get("on", parsed.get(True, {}))
    assert "schedule" not in triggers

    steps = parsed["jobs"]["run-swarm-orchestrator"]["steps"]
    for step in steps:
        run_script = step.get("run", "")
        assert "${{" not in run_script, (
            f"Step '{step.get('name')}' must not interpolate raw `${{{{ ... }}}}` inside `run:`"
        )

    runner_step = next(s for s in steps if "orchestrator CLI" in s.get("name", ""))
    step_env: dict[str, str] = runner_step["env"]

    field_to_env = {
        "original_filename": "SWARM_ORIGINAL_FILENAME",
        "main_drive_file_id": "SWARM_MAIN_DRIVE_FILE_ID",
        "target_genre": "SWARM_TARGET_GENRE",
        "engine": "SWARM_ENGINE",
        "mrt3_role": "SWARM_MRT3_ROLE",
        "mrt3_mirror": "SWARM_MRT3_MIRROR",
        "creative_prompt": "SWARM_CREATIVE_PROMPT",
        "flow_music_source_url": "SWARM_FLOW_MUSIC_SOURCE_URL",
        "tutorial_youtube_url": "SWARM_TUTORIAL_YOUTUBE_URL",
        "export_stems_and_midi": "SWARM_EXPORT_STEMS_AND_MIDI",
        "reference_cluster_json": "SWARM_REFERENCE_CLUSTER_JSON",
        "cluster_matchering_enabled": "SWARM_CLUSTER_MATCHERING_ENABLED",
        "retake_at_sec": "SWARM_RETAKE_AT_SEC",
        "pre_clean_vocals": "SWARM_PRE_CLEAN_VOCALS",
        "separation_mode": "SWARM_SEPARATION_MODE",
        "inpaint_start_sec": "SWARM_INPAINT_START_SEC",
        "inpaint_end_sec": "SWARM_INPAINT_END_SEC",
        "save_palette_name": "SWARM_SAVE_PALETTE_NAME",
        "load_palette_id": "SWARM_LOAD_PALETTE_ID",
        "auto_serato_hotcues": "SWARM_AUTO_SERATO_HOTCUES",
        "strict_neural": "SWARM_STRICT_NEURAL",
        "remix_strength": "SWARM_REMIX_STRENGTH",
        "lora_adapter_name": "SWARM_LORA_ADAPTER_NAME",
        "lora_scale": "SWARM_LORA_SCALE",
        "batch_id": "SWARM_BATCH_ID",
        "rights_attestation_confirmed": "SWARM_RIGHTS_ATTESTATION_CONFIRMED",
        "is_private_unreleased": "SWARM_IS_PRIVATE_UNRELEASED",
    }
    bool_fields = {
        "export_stems_and_midi",
        "cluster_matchering_enabled",
        "pre_clean_vocals",
        "auto_serato_hotcues",
        "strict_neural",
        "rights_attestation_confirmed",
        "is_private_unreleased",
    }

    workflow_inputs = triggers["workflow_dispatch"]["inputs"]
    assert len(workflow_inputs) <= 25

    for field_name, env_key in field_to_env.items():
        assert env_key in step_env, f"Missing env mapping {env_key} for field '{field_name}'"
        expr = step_env[env_key]
        idx_input = expr.find(f"inputs.{field_name}")
        idx_job = expr.find(f"github.event.client_payload.job.{field_name}")
        idx_flat = expr.find(f"github.event.client_payload.{field_name}")
        assert idx_job != -1, f"{env_key} must check github.event.client_payload.job.{field_name}"
        assert idx_flat != -1, (
            f"{env_key} must check legacy github.event.client_payload.{field_name}"
        )
        if field_name in workflow_inputs:
            assert idx_input != -1, f"{env_key} must check inputs.{field_name}"
            assert idx_input < idx_job < idx_flat, (
                f"{env_key} precedence must be inputs -> client_payload.job -> "
                f"client_payload: {expr}"
            )
        else:
            assert idx_input == -1, (
                f"{env_key} must NOT reference removed workflow_dispatch input "
                f"'inputs.{field_name}'"
            )
            assert idx_job < idx_flat, (
                f"{env_key} precedence must be client_payload.job -> client_payload: {expr}"
            )
        if field_name in bool_fields:
            if field_name in workflow_inputs:
                assert f"format('{{0}}', inputs.{field_name})" in expr
            assert f"format('{{0}}', github.event.client_payload.job.{field_name})" in expr
            assert f"format('{{0}}', github.event.client_payload.{field_name})" in expr

    # 3. Verify bash double-quoted "$SWARM_ORIGINAL_FILENAME" preserves special characters safely
    if shutil.which("bash") is not None:
        tricky_name = "Chase & Status (VIP Remix) [2026] 'Dub' $0.mp3"
        bash_cmd = (
            f'"{sys.executable}" -c "import sys; print(sys.argv[1])" "$SWARM_ORIGINAL_FILENAME"'
        )
        proc = subprocess.run(
            ["bash", "-c", bash_cmd],
            env={"SWARM_ORIGINAL_FILENAME": tricky_name},
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == tricky_name


def test_env_var_loaders_accept_all_eleven_github_secrets() -> None:
    env = {
        "NEON_DATABASE_URL": "postgresql://user:super-secret-db@ep-demo.neon.tech/neondb?sslmode=require",
        "B2_BUCKET_NAME": "audio-swarm-live",
        "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
        "B2_KEY_ID": "004keyid123",
        "B2_APP_KEY": "K004supersecretappkey",
        "GEMINI_API_KEY": "gemini-test-secret-key",
        "GDRIVE_CLIENT_ID": "12345.apps.googleusercontent.com",
        "GDRIVE_CLIENT_SECRET": "GOCSPX-super-secret",
        "GDRIVE_REFRESH_TOKEN": "1//refresh-token-secret",
        "MODAL_TOKEN_ID": "ak-modal-id-123",
        "MODAL_TOKEN_SECRET": "as-modal-secret-456",
    }

    assert has_live_cloud_env(env) is True
    assert has_live_cloud_env({}) is False

    b2_cfg = B2Config.from_env(env)
    assert b2_cfg.bucket_name == "audio-swarm-live"
    assert b2_cfg.endpoint_url == "https://s3.us-west-004.backblazeb2.com"
    assert b2_cfg.access_key_id == "004keyid123"
    assert b2_cfg.secret_access_key == "K004supersecretappkey"
    assert b2_cfg.region_name == "us-west-004"
    # Secret must not appear in repr()
    assert "K004supersecretappkey" not in repr(b2_cfg)

    # Backwards-compatible fallback names also work
    b2_legacy = B2Config.from_env(
        {
            "B2_BUCKET_NAME": "legacy-bucket",
            "B2_ENDPOINT_URL": "s3.eu-central-003.backblazeb2.com",
            "B2_ACCESS_KEY_ID": "legacy-id",
            "B2_APPLICATION_KEY": "legacy-secret",
        }
    )
    assert b2_legacy.endpoint_url == "https://s3.eu-central-003.backblazeb2.com"
    assert b2_legacy.region_name == "eu-central-003"
    assert b2_legacy.access_key_id == "legacy-id"
    assert b2_legacy.secret_access_key == "legacy-secret"

    creds = load_oauth_credentials_from_env(env)
    assert isinstance(creds, Credentials)
    assert creds.client_id == "12345.apps.googleusercontent.com"
    assert creds.client_secret == "GOCSPX-super-secret"
    assert creds.refresh_token == "1//refresh-token-secret"

    assert resolve_neon_dsn(env) == env["NEON_DATABASE_URL"]
    assert resolve_neon_dsn({"DATABASE_URL": "postgresql://fallback/db"}) == (
        "postgresql://fallback/db"
    )
    assert resolve_gemini_api_key(env) == "gemini-test-secret-key"

    modal_creds = load_modal_credentials_from_env(env)
    assert modal_creds.token_id == "ak-modal-id-123"
    assert modal_creds.token_secret == "as-modal-secret-456"
    assert "as-modal-secret-456" not in repr(modal_creds)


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

    # Required Audio-Swarm Studio bindings aligned with swarm_dispatch.yml & telemetry JSON
    assert "apple-mobile-web-app-capable" in html
    assert "new_track_ingest" in html
    assert "actions/workflows/swarm_dispatch.yml/runs?per_page=10" in html
    assert "flowmusic.app/ShowSolar70" in html
    assert "strudel.cc" in html
    assert "docs/latest_status.json" in html
    assert "docs/run_history.json" in html
    assert "docs/sound_palettes.json" in html
    assert "BUILD_LOG.md" in html
    assert "SUMMARY.md" in html

    # All 7 selectable engines and their mode-specific controls
    for engine_id in (
        "ace_music_v1_flash",
        "magenta_rt3_layer",
        "symbolic_music_skill",
        "ace_step_15_xl",
        "dsp_master_only",
        "stem_lab_roformer",
        "stable_audio_3_inpaint",
    ):
        assert engine_id in html, f"Missing engine '{engine_id}' in docs/index.html"

    for studio_field in (
        "mrt3_role",
        "mrt3_mirror",
        "export_stems_and_midi",
        "creative_prompt",
        "accounts.google.com/gsi/client",
        "uploadType=resumable",
        "reference_cluster_json",
        "cluster_matchering_enabled",
        "retake_at_sec",
        "main_drive_file_id",
        "pre_clean_vocals",
        "separation_mode",
        "inpaint_start_sec",
        "inpaint_end_sec",
        "save_palette_name",
        "load_palette_id",
        "auto_serato_hotcues",
        "SERATO HOTCUES",
        "Lyria 4",
    ):
        assert studio_field in html, f"Missing Studio control '{studio_field}' in docs/index.html"

    # Confirm every core workflow_dispatch input in swarm_dispatch.yml matches docs/index.html
    # (`extra_options_json` is a manual workflow_dispatch-only catch-all; Studio uses native fields)
    workflow_raw = (REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml").read_text(
        encoding="utf-8"
    )
    workflow_parsed = yaml.safe_load(workflow_raw)
    triggers = workflow_parsed.get("on", workflow_parsed.get(True, {}))
    workflow_inputs = triggers["workflow_dispatch"]["inputs"]
    assert len(workflow_inputs) <= 25
    for input_name in workflow_inputs:
        if input_name == "extra_options_json":
            continue
        assert input_name in html, (
            f"Workflow input '{input_name}' from swarm_dispatch.yml missing in docs/index.html"
        )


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


def _make_synthetic_club_wav_bytes(bpm: float = 132.0, duration_sec: float = 6.0) -> bytes:
    """Create a deterministic stereo 132 BPM club kick + mono sub + chord WAV in memory."""
    import io

    sr = 48000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr

    # Pure mono sub-bass at 55 Hz + punchy 132 BPM kick transients + stereo upper synth
    sub = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
    beat_period = 60.0 / bpm
    kick = np.zeros(n, dtype=np.float64)
    beat_t = 0.0
    while beat_t < duration_sec:
        start = int(beat_t * sr)
        length = min(int(0.08 * sr), n - start)
        if length > 0:
            env = np.exp(-np.linspace(0.0, 12.0, length))
            local_t = np.arange(length, dtype=np.float64) / sr
            kick[start : start + length] += 0.55 * env * np.sin(2.0 * np.pi * 90.0 * local_t)
        beat_t += beat_period

    mid_l = 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
    mid_r = 0.12 * np.sin(2.0 * np.pi * 523.25 * t)
    stereo = np.column_stack([sub + kick + mid_l, sub + kick + mid_r]).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, stereo, sr, subtype="PCM_24", format="WAV")
    return buf.getvalue()


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(
        self,
        filename: str,
        bucket: str,
        key: str,
        ExtraArgs: dict[str, Any] | None = None,
    ) -> None:
        _ = ExtraArgs
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def list_objects_v2(self, Bucket: str, Prefix: str = "") -> dict[str, Any]:
        return {
            "Contents": [
                {"Key": key}
                for (bucket, key) in sorted(self.objects)
                if bucket == Bucket and key.startswith(Prefix)
            ]
        }

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.objects.pop((Bucket, Key), None)


class _InMemoryNeonPool:
    """Minimal mock pool supporting HiveMindStore calls in runner live-mode tests."""

    def __init__(self) -> None:
        self.tickets: dict[UUID, dict[str, Any]] = {}
        self.status_history: list[str] = []
        self.recipes: dict[UUID, dict[str, Any]] = {}
        self.rewards: list[dict[str, Any]] = []
        self.schema_applied = False

    @contextmanager
    def connection(self) -> Iterator[Any]:
        pool = self

        class _Cursor:
            def __init__(self) -> None:
                self._rows: list[Any] = []

            def execute(self, sql: str, params: Any = None) -> None:
                norm = " ".join(sql.split()).upper()
                if "CREATE TABLE" in norm:
                    pool.schema_applied = True
                    self._rows = []
                elif norm.startswith("INSERT INTO JOB_TICKETS"):
                    (
                        job_id,
                        track_id,
                        status,
                        compute_tier,
                        lease_owner,
                        lease_expires_at,
                        retry_count,
                        estimated_cost_usd,
                        output_artifacts,
                    ) = params
                    rec = {
                        "job_id": job_id,
                        "track_id": track_id,
                        "status": status,
                        "compute_tier": compute_tier,
                        "lease_owner": lease_owner,
                        "lease_expires_at": lease_expires_at,
                        "retry_count": retry_count,
                        "estimated_cost_usd": estimated_cost_usd,
                        "output_artifacts": output_artifacts.obj,
                    }
                    pool.tickets[job_id] = rec
                    pool.status_history.append(str(status))
                    self._rows = [dict(rec)]
                elif "SET LEASE_OWNER = %S" in norm:
                    owner, expires_at, job_id, _now, _same = params
                    rec = pool.tickets[job_id]
                    rec["lease_owner"] = owner
                    rec["lease_expires_at"] = expires_at
                    self._rows = [dict(rec)]
                elif "SET LEASE_OWNER = NULL" in norm:
                    job_id, _owner = params
                    rec = pool.tickets[job_id]
                    rec["lease_owner"] = None
                    rec["lease_expires_at"] = None
                    self._rows = [(job_id,)]
                elif norm.startswith("INSERT INTO GENRE_RECIPES"):
                    (
                        recipe_id,
                        genre,
                        source_url,
                        bpm_min,
                        bpm_max,
                        swing_min,
                        swing_max,
                        target_lufs,
                        notes,
                        bass,
                        mix,
                        arr,
                        emb,
                    ) = params
                    rec = {
                        "recipe_id": recipe_id,
                        "genre": genre,
                        "source_url": source_url,
                        "bpm_min": bpm_min,
                        "bpm_max": bpm_max,
                        "swing_pct_min": swing_min,
                        "swing_pct_max": swing_max,
                        "target_lufs": target_lufs,
                        "drum_pattern_notes": notes,
                        "bass_synth_patch": bass.obj,
                        "mixing_chain": mix.obj,
                        "arrangement_bars": arr.obj,
                        "embedding": emb,
                    }
                    pool.recipes[recipe_id] = rec
                    self._rows = [dict(rec)]
                elif "FROM GENRE_RECIPES" in norm:
                    self._rows = []
                elif norm.startswith("INSERT INTO CRITIC_REWARDS"):
                    pool.rewards.append({"reward_id": params[0], "job_id": params[1]})
                    self._rows = [{"reward_id": params[0]}]
                else:
                    self._rows = []

            def fetchone(self) -> Any:
                return self._rows[0] if self._rows else None

            def fetchall(self) -> list[Any]:
                return list(self._rows)

            def __enter__(self) -> _Cursor:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        class _Conn:
            def cursor(self) -> _Cursor:
                return _Cursor()

            def commit(self) -> None:
                return None

        yield _Conn()


def test_runner_live_cloud_pipeline_end_to_end_and_offline_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import shutil
    import subprocess

    wav_bytes = _make_synthetic_club_wav_bytes(bpm=132.0, duration_sec=6.0)
    # Encode synthetic club audio to .mp3 using ffmpeg so MP3 -> 48kHz PCM WAV decode is tested
    input_wav_file = tmp_path / "source_132.wav"
    input_wav_file.write_bytes(wav_bytes)
    input_mp3_file = tmp_path / "test_track.mp3"
    if shutil.which("ffmpeg") is not None:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(input_wav_file),
                "-b:a",
                "192k",
                str(input_mp3_file),
            ],
            check=True,
        )
        source_payload = input_mp3_file.read_bytes()
        source_filename = "test_track.mp3"
        source_mime = "audio/mpeg"
    else:
        source_payload = wav_bytes
        source_filename = "test_track.wav"
        source_mime = "audio/wav"

    uploaded_to_drive: list[tuple[str, bytes]] = []
    upload_counter = 0

    def drive_handler(request: httpx.Request) -> httpx.Response:
        nonlocal upload_counter
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(
                    200,
                    json={"files": [{"id": "root-folder-1", "name": "Audio-Swarm"}]},
                )
            if "'root-folder-1' in parents" in q and "folder" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "in-folder-1", "name": "Input"},
                            {"id": "out-folder-1", "name": "Output"},
                        ]
                    },
                )
            if "'in-folder-1' in parents" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {
                                "id": "drive-in-101",
                                "name": source_filename,
                                "mimeType": source_mime,
                                "size": str(len(source_payload)),
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={"files": []})

        if request.method == "GET" and request.url.path.endswith("/files/drive-in-101"):
            return httpx.Response(200, content=source_payload)

        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            upload_counter += 1
            file_id = f"drive-out-{900 + upload_counter}"
            # Extract uploaded name from multipart JSON header
            raw_body = request.content.decode("latin-1")
            if ".mp3" in raw_body:
                remote_name = "test_track_uk_garage_master.mp3"
                mime = "audio/mpeg"
            else:
                remote_name = "test_track_uk_garage_master.aiff"
                mime = "audio/aiff"
            uploaded_to_drive.append((remote_name, request.content))
            return httpx.Response(
                200,
                json={
                    "id": file_id,
                    "name": remote_name,
                    "mimeType": mime,
                    "size": str(len(request.content)),
                    "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
                },
            )
        return httpx.Response(404)

    # Simulate fresh OAuth creds from env (token=None, expired=False, refresh_token set)
    creds = MagicMock(spec=Credentials)
    creds.valid = False
    creds.expired = False
    creds.token = None
    creds.refresh_token = "1//secret-refresh-token"

    def _do_refresh(_req: Any) -> None:
        creds.valid = True
        creds.token = "live-access-token"

    creds.refresh.side_effect = _do_refresh

    # No input_folder_id / output_folder_id provided — must auto-resolve Audio-Swarm -> Input/Output
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )
    fake_s3 = _FakeS3()
    b2_cfg = B2Config.from_env(
        {
            "B2_BUCKET_NAME": "audio-swarm-test",
            "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
            "B2_KEY_ID": "key-id-secret",
            "B2_APP_KEY": "app-key-secret",
        }
    )
    b2_client = B2StagingClient(b2_cfg, s3_client=fake_s3)
    neon_pool = _InMemoryNeonPool()
    store = HiveMindStore(pool=neon_pool)

    class _FakeGeminiClient:
        def generate_recipe_json(
            self,
            *,
            youtube_url: str,
            target_genre: str,
            prompt: str,
            model: str,
        ) -> dict[str, Any]:
            _ = (youtube_url, prompt, model)
            return {
                "genre": target_genre,
                "bpm_range": [130.0, 134.0],
                "swing_pct_range": [58.0, 62.0],
                "target_lufs": -8.5,
                "drum_pattern_notes": "2-step UKG tutorial swing",
                "bass_synth_patch": {"architecture": "fm_organ_sub"},
                "mixing_chain": [{"stage": "hpf", "hz": 28.0}],
                "arrangement_bars": {"intro": 8, "drop_1": 16},
            }

    extractor = TutorialVisionExtractor(
        gemini_client=_FakeGeminiClient(),  # type: ignore[arg-type]
        hive_mind_store=store,
    )

    # 1. Rights attestation gate must reject unconfirmed tracks before any download
    blocked_summary = tmp_path / "blocked.md"
    with pytest.raises(RightsAttestationError):
        run_cli_orchestration(
            filename=source_filename,
            genre="uk_garage",
            rights_confirmed=False,
            private_unreleased=True,
            summary_path=blocked_summary,
            drive_client=drive_client,
            b2_client=b2_client,
            hive_mind_store=store,
            scratch_base_dir=tmp_path / "scratch_blocked",
        )
    assert len(fake_s3.objects) == 0
    assert "Status:** `failed`" in blocked_summary.read_text(encoding="utf-8")

    # 2. Full live-wired orchestration run with MP3 decode, auto-resolved folders, and tutorial URL
    summary_path = tmp_path / "SUMMARY.md"
    scratch_root = tmp_path / "scratch_live"
    result = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=False,
        summary_path=summary_path,
        tutorial_youtube_url="https://youtu.be/dQw4w9WgXcQ",
        drive_client=drive_client,
        b2_client=b2_client,
        hive_mind_store=store,
        tutorial_extractor=extractor,
        scratch_base_dir=scratch_root,
    )

    assert creds.refresh.call_count == 1
    assert neon_pool.schema_applied is True
    assert len(neon_pool.recipes) == 5  # 4 seed recipes + 1 tutorial recipe
    assert len(neon_pool.rewards) >= 1
    assert len(fake_s3.objects) == 1
    assert len(uploaded_to_drive) >= 1
    assert result.ticket.status == "completed"
    # Verify Neon JobTicket lifecycle: queued -> analyzing -> mastering -> tagging -> completed
    assert neon_pool.status_history == [
        "queued",
        "analyzing",
        "mastering",
        "tagging",
        "completed",
    ]
    assert result.ticket.output_artifacts["drive_output_filename"] == (
        "test_track_uk_garage_master.aiff"
    )
    assert result.ticket.output_artifacts["drive_output_file_id"] == "drive-out-901"
    assert result.ticket.output_artifacts["drive_output_link"] == (
        "https://drive.google.com/file/d/drive-out-901/view"
    )
    assert result.ticket.output_artifacts["drive_output_status"] == "uploaded"
    assert result.ticket.output_artifacts["staging_b2_key"].endswith(f"/{source_filename}")
    assert "dsp_bpm" in result.ticket.output_artifacts
    assert "dsp_integrated_lufs" in result.ticket.output_artifacts
    # Lease must be released in Neon and scratch workspace wiped
    assert neon_pool.tickets[result.ticket.job_id]["lease_owner"] is None
    assert list(scratch_root.iterdir()) == []

    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Execution Mode:** `live`" in summary_text
    assert "Status:** `completed`" in summary_text
    assert "Live Readiness:** `" in summary_text
    assert "Neural Synthesis:** deferred" in summary_text
    assert "## DSP Physics" in summary_text
    assert "## Calibrated 3-Gate Critic" in summary_text
    assert "## Output Artifacts" in summary_text
    assert "test_track_uk_garage_master.aiff" in summary_text
    assert "https://drive.google.com/file/d/drive-out-901/view" in summary_text
    assert "https://www.youtube.com/watch?v=dQw4w9WgXcQ" in summary_text
    assert "Private / Unreleased:** `False`" in summary_text
    # Ensure zero secrets leaked into SUMMARY.md
    for secret_val in ("1//secret-refresh-token", "key-id-secret", "app-key-secret"):
        assert secret_val not in summary_text

    # 3. Offline CLI fallback still works cleanly when --require-live is NOT passed
    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "B2_ENDPOINT_URL",
        "B2_BUCKET_NAME",
        "B2_KEY_ID",
        "B2_APP_KEY",
        "NEON_DATABASE_URL",
        "DATABASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    offline_summary = tmp_path / "SUMMARY_offline.md"
    exit_code = runner_main(
        [
            "--filename",
            "offline_demo.wav",
            "--genre",
            "tech_house",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "false",
            "--tutorial-youtube-url",
            "https://youtu.be/dQw4w9WgXcQ",
            "--summary-path",
            str(offline_summary),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "Orchestrated job" in captured
    offline_text = offline_summary.read_text(encoding="utf-8")
    assert "`offline_dry_run`" in offline_text
    assert "Live Readiness:** `" in offline_text
    assert "Private / Unreleased:** `False`" in offline_text
    assert "https://www.youtube.com/watch?v=dQw4w9WgXcQ" in offline_text


def test_require_live_refuses_silent_offline_fallback_and_sanitizes_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "B2_ENDPOINT_URL",
        "B2_BUCKET_NAME",
        "B2_KEY_ID",
        "B2_ACCESS_KEY_ID",
        "B2_APP_KEY",
        "B2_APPLICATION_KEY",
        "NEON_DATABASE_URL",
        "DATABASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
    ):
        monkeypatch.delenv(key, raising=False)

    # Set only one secret to verify partial readiness reporting & zero value leakage
    monkeypatch.setenv("B2_APP_KEY", "SUPER_SECRET_B2_KEY_VALUE")
    readiness = inspect_live_readiness()
    assert readiness.core_live_ready is False
    assert readiness.drive_ready is False
    assert "GDRIVE_REFRESH_TOKEN" in readiness.missing_drive_vars

    summary_path = tmp_path / "SUMMARY_require_live_fail.md"
    with pytest.raises(LiveConfigurationError, match="require-live"):
        run_cli_orchestration(
            filename="test_track.mp3",
            genre="uk_garage",
            rights_confirmed=True,
            private_unreleased=False,
            summary_path=summary_path,
            require_live=True,
        )

    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Execution Mode:** `live`" in summary_text
    assert "Status:** `failed`" in summary_text
    assert "offline_dry_run" not in summary_text
    assert "Live Readiness:** `" in summary_text
    assert "drive=missing" in summary_text
    assert "neon=missing" in summary_text
    assert "## Failure Diagnostics" in summary_text
    assert "SUPER_SECRET_B2_KEY_VALUE" not in summary_text

    # CLI entrypoint with --require-live exits non-zero and writes SUMMARY.md
    cli_summary = tmp_path / "SUMMARY_cli_fail.md"
    exit_code = runner_main(
        [
            "--filename",
            "test_track.mp3",
            "--genre",
            "uk_garage",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "false",
            "--require-live",
            "--summary-path",
            str(cli_summary),
        ]
    )
    assert exit_code == 1
    err_out = capsys.readouterr().err
    assert "Audio-swarm orchestration failed" in err_out
    assert "SUPER_SECRET_B2_KEY_VALUE" not in err_out
    assert "Status:** `failed`" in cli_summary.read_text(encoding="utf-8")

    # Verify sanitize_error_message redacts embedded secret values, Bearer tokens, and DB passwords
    leaky_exc = RuntimeError(
        "Auth failed for Bearer ya29.secret_tok with postgresql://u:pw123@ep.neon.tech/db "
        "and key SUPER_SECRET_B2_KEY_VALUE"
    )
    sanitized = sanitize_error_message(leaky_exc)
    assert "ya29.secret_tok" not in sanitized
    assert "pw123" not in sanitized
    assert "SUPER_SECRET_B2_KEY_VALUE" not in sanitized
    assert "<redacted:B2_APP_KEY>" in sanitized


def test_deploy_modal_workflow_is_manual_only_and_uses_ubuntu_2404() -> None:
    workflow_path = REPO_ROOT / ".github" / "workflows" / "deploy_modal.yml"
    assert workflow_path.is_file()
    raw_text = workflow_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)

    triggers = parsed.get("on", parsed.get(True, {}))
    assert set(triggers.keys()) == {"workflow_dispatch", "push"}
    assert "schedule" not in triggers
    assert "pull_request" not in triggers
    push_cfg = triggers["push"]
    assert push_cfg["branches"] == ["main"]
    assert set(push_cfg["paths"]) == {
        "packages/workers/modal_worker.py",
        "packages/workers/lora_trainer.py",
        "packages/workers/music_skill_bridge.py",
        "packages/workers/clap2_scorer.py",
        "packages/mcp_gdrive_byos/b2_staging.py",
    }
    assert parsed["concurrency"]["cancel-in-progress"] is False

    job = parsed["jobs"]["deploy-modal-synth"]
    assert job["runs-on"] == "ubuntu-24.04"
    steps = job["steps"]

    sync_step = next(s for s in steps if "sync" in s.get("name", "").lower())
    assert "uv sync --frozen --group dev --group hub" in sync_step["run"]

    deploy_step = next(s for s in steps if "deploy" in s.get("name", "").lower())
    step_env: dict[str, str] = deploy_step["env"]
    assert step_env["MODAL_TOKEN_ID"] == "${{ secrets.MODAL_TOKEN_ID }}"
    assert step_env["MODAL_TOKEN_SECRET"] == "${{ secrets.MODAL_TOKEN_SECRET }}"
    assert "uv run modal deploy packages/workers/modal_worker.py" in deploy_step["run"]


def test_runner_live_modal_synth_and_gemini_critic_privacy_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import modal

    wav_bytes = _make_synthetic_club_wav_bytes(bpm=132.0, duration_sec=6.0)
    source_filename = "ukg_modal_test.wav"

    def _build_live_harness() -> tuple[
        GoogleDriveBYOSClient,
        B2StagingClient,
        _FakeS3,
        HiveMindStore,
        _InMemoryNeonPool,
    ]:
        upload_counter = 0

        def drive_handler(request: httpx.Request) -> httpx.Response:
            nonlocal upload_counter
            if request.method == "GET" and request.url.path.endswith("/files"):
                q = request.url.params.get("q", "")
                if "Audio-swarm" in q or "Audio-Swarm" in q:
                    return httpx.Response(
                        200, json={"files": [{"id": "root-folder-m", "name": "Audio-Swarm"}]}
                    )
                if "'root-folder-m' in parents" in q and "folder" in q:
                    return httpx.Response(
                        200,
                        json={
                            "files": [
                                {"id": "in-folder-m", "name": "Input"},
                                {"id": "out-folder-m", "name": "Output"},
                            ]
                        },
                    )
                if "'in-folder-m' in parents" in q:
                    return httpx.Response(
                        200,
                        json={
                            "files": [
                                {
                                    "id": "drive-in-m1",
                                    "name": source_filename,
                                    "mimeType": "audio/wav",
                                    "size": str(len(wav_bytes)),
                                }
                            ]
                        },
                    )
                return httpx.Response(200, json={"files": []})

            if request.method == "GET" and request.url.path.endswith("/files/drive-in-m1"):
                return httpx.Response(200, content=wav_bytes)

            if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
                upload_counter += 1
                file_id = f"drive-out-m{upload_counter}"
                raw_body = request.content.decode("latin-1")
                is_mp3 = ".mp3" in raw_body
                name = (
                    "ukg_modal_test_uk_garage_master.mp3"
                    if is_mp3
                    else "ukg_modal_test_uk_garage_master.aiff"
                )
                return httpx.Response(
                    200,
                    json={
                        "id": file_id,
                        "name": name,
                        "mimeType": "audio/mpeg" if is_mp3 else "audio/aiff",
                        "size": str(len(request.content)),
                        "webViewLink": f"https://drive.google.com/file/d/{file_id}/view",
                    },
                )
            return httpx.Response(404)

        creds = MagicMock(spec=Credentials)
        creds.valid = True
        creds.expired = False
        creds.token = "live-token"
        drive_client = GoogleDriveBYOSClient(
            creds,
            http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
        )
        fake_s3 = _FakeS3()
        b2_cfg = B2Config.from_env(
            {
                "B2_BUCKET_NAME": "audio-swarm-test",
                "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
                "B2_KEY_ID": "key-id-secret",
                "B2_APP_KEY": "app-key-secret",
            }
        )
        b2_client = B2StagingClient(b2_cfg, s3_client=fake_s3)
        neon_pool = _InMemoryNeonPool()
        store = HiveMindStore(pool=neon_pool)
        return drive_client, b2_client, fake_s3, store, neon_pool

    live_env = {
        "GDRIVE_CLIENT_ID": "12345.apps.googleusercontent.com",
        "GDRIVE_CLIENT_SECRET": "GOCSPX-secret",
        "GDRIVE_REFRESH_TOKEN": "1//refresh-secret",
        "B2_BUCKET_NAME": "audio-swarm-test",
        "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
        "B2_KEY_ID": "key-id-secret",
        "B2_APP_KEY": "app-key-secret",
        "NEON_DATABASE_URL": "postgresql://u:pw@ep.neon.tech/db",
        "GEMINI_API_KEY": "gemini-live-secret-key",
        "MODAL_TOKEN_ID": "ak-modal-id-123",
        "MODAL_TOKEN_SECRET": "as-modal-secret-456",
    }

    # --- Case A: is_private_unreleased=False -> live Modal + live Gemini Gate 3 ---
    drive_a, b2_a, fake_s3_a, store_a, pool_a = _build_live_harness()
    modal_calls: list[tuple[str, str]] = []

    class _FakeModalRemoteFn:
        def __init__(self, fn_name: str) -> None:
            self._fn_name = fn_name

        def remote(self, **kwargs: Any) -> dict[str, Any]:
            if self._fn_name == "score_clap2_similarity":
                return {
                    "anchor_sim": 0.84,
                    "text_sim": 0.78,
                    "model_mode": "clap2_l_open_clip",
                }
            meta = execute_modal_synthesis(
                kwargs["synthesis_request"],
                b2_source_key=kwargs["b2_source_key"],
                b2_output_key=kwargs["b2_output_key"],
                b2_config=kwargs["b2_config"],
                conditioning=kwargs["conditioning"],
                strict_neural=False,
                s3_client=fake_s3_a,
            )
            meta["gpu_type"] = "L4"
            meta["compute_tier"] = "modal_l4"
            return meta

    def _fake_from_name(app_name: str, fn_name: str) -> _FakeModalRemoteFn:
        modal_calls.append((app_name, fn_name))
        return _FakeModalRemoteFn(fn_name)

    monkeypatch.setattr(modal.Function, "from_name", staticmethod(_fake_from_name))

    gemini_call_count = 0
    gemini_models_seen: list[str] = []

    class _FakeGenAIModels:
        def generate_content(self, **kwargs: Any) -> Any:
            nonlocal gemini_call_count
            gemini_call_count += 1
            gemini_models_seen.append(str(kwargs.get("model", "")))
            return type(
                "_Resp",
                (),
                {
                    "text": (
                        '{"structure_score": 0.88, '
                        '"feedback": "Tight 2-step flow with clean drop energy."}'
                    )
                },
            )()

    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    fake_genai_client = type("_FakeGenAIClient", (), {"models": _FakeGenAIModels()})()
    live_gemini_critic = GoogleGenAIAudioCritic(client=fake_genai_client)

    summary_public = tmp_path / "SUMMARY_public.md"
    result_public = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=False,
        strict_neural=False,
        summary_path=summary_public,
        env=live_env,
        drive_client=drive_a,
        b2_client=b2_a,
        hive_mind_store=store_a,
        gemini_critic=live_gemini_critic,
        scratch_base_dir=tmp_path / "scratch_public",
    )

    assert modal_calls == [
        ("audio-swarm-synth", "synthesize_remix"),
        ("audio-swarm-synth", "score_clap2_similarity"),
    ]
    assert gemini_call_count == 1
    assert gemini_models_seen == ["gemini-3.5-flash-lite"]
    assert result_public.ticket.status == "completed"
    assert pool_a.status_history == [
        "queued",
        "analyzing",
        "synthesizing",
        "mastering",
        "tagging",
        "completed",
    ]
    assert result_public.verdict is not None
    assert result_public.verdict.clap2_anchor_sim == pytest.approx(0.84)
    assert result_public.verdict.clap2_text_sim == pytest.approx(0.78)
    assert result_public.verdict.gemini_structure_score == pytest.approx(0.88)
    assert "synth_b2_key" in result_public.ticket.output_artifacts
    assert result_public.ticket.output_artifacts["synth_gpu_type"] == "L4"

    public_text = summary_public.read_text(encoding="utf-8")
    assert "Neural Synthesis:** completed (modal_l4)" in public_text
    assert "Gemini Structure Score:** `0.88`" in public_text
    assert "as-modal-secret-456" not in public_text
    assert "gemini-live-secret-key" not in public_text

    # --- Case B: is_private_unreleased=True -> Modal runs, Gemini NEVER called ---
    drive_b, b2_b, fake_s3_b, store_b, _pool_b = _build_live_harness()
    gemini_private_calls = 0

    class _PrivateFailGenAIModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            nonlocal gemini_private_calls
            gemini_private_calls += 1
            raise AssertionError("Gemini Gate 3 MUST NEVER be called on private unreleased audio")

    private_gemini_critic = GoogleGenAIAudioCritic(
        client=type("_FakePrivateGenAIClient", (), {"models": _PrivateFailGenAIModels()})()
    )

    class _FakeModalRemoteFnB:
        def __init__(self, fn_name: str) -> None:
            self._fn_name = fn_name

        def remote(self, **kwargs: Any) -> dict[str, Any]:
            if self._fn_name == "score_clap2_similarity":
                return {
                    "anchor_sim": 0.84,
                    "text_sim": 0.78,
                    "model_mode": "clap2_l_open_clip",
                }
            meta = execute_modal_synthesis(
                kwargs["synthesis_request"],
                b2_source_key=kwargs["b2_source_key"],
                b2_output_key=kwargs["b2_output_key"],
                b2_config=kwargs["b2_config"],
                conditioning=kwargs["conditioning"],
                strict_neural=False,
                s3_client=fake_s3_b,
            )
            meta["gpu_type"] = "L4"
            meta["compute_tier"] = "modal_l4"
            return meta

    monkeypatch.setattr(
        modal.Function,
        "from_name",
        staticmethod(lambda _a, fn_name: _FakeModalRemoteFnB(fn_name)),
    )

    summary_private = tmp_path / "SUMMARY_private.md"
    result_private = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        strict_neural=False,
        summary_path=summary_private,
        env=live_env,
        drive_client=drive_b,
        b2_client=b2_b,
        hive_mind_store=store_b,
        gemini_critic=private_gemini_critic,
        scratch_base_dir=tmp_path / "scratch_private",
    )

    assert gemini_private_calls == 0
    assert result_private.ticket.status == "completed"
    assert result_private.verdict is not None
    assert result_private.verdict.gemini_structure_score is None
    private_text = summary_private.read_text(encoding="utf-8")
    assert "Neural Synthesis:** completed (modal_l4)" in private_text
    assert "Gemini Structure Score:** `None`" in private_text

    # --- Case C: Modal unreachable fallback records sanitized error & completes mastering ---
    drive_c, b2_c, _fake_s3_c, store_c, _pool_c = _build_live_harness()

    def _failing_modal(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("Modal endpoint unreachable for secret as-modal-secret-456")

    monkeypatch.setattr(modal.Function, "from_name", staticmethod(_failing_modal))

    summary_fallback = tmp_path / "SUMMARY_fallback.md"
    result_fallback = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        strict_neural=False,
        summary_path=summary_fallback,
        env=live_env,
        drive_client=drive_c,
        b2_client=b2_c,
        hive_mind_store=store_c,
        scratch_base_dir=tmp_path / "scratch_fallback",
    )
    assert result_fallback.ticket.status == "completed"
    fallback_text = summary_fallback.read_text(encoding="utf-8")
    assert "Neural Synthesis:** fallback (Modal unreachable:" in fallback_text
    assert "as-modal-secret-456" not in fallback_text
    assert "<redacted:MODAL_TOKEN_SECRET>" in fallback_text

    # --- Case D: Modal $28 soft cap skips remote invocation cleanly ---
    drive_d, b2_d, _fake_s3_d, store_d, _pool_d = _build_live_harness()
    summary_cap = tmp_path / "SUMMARY_cap.md"
    result_cap = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        summary_path=summary_cap,
        env=live_env,
        drive_client=drive_d,
        b2_client=b2_d,
        hive_mind_store=store_d,
        modal_monthly_spend_usd=28.0,
        scratch_base_dir=tmp_path / "scratch_cap",
    )
    assert result_cap.ticket.status == "completed"
    assert "Neural Synthesis:** skipped (" in summary_cap.read_text(encoding="utf-8")

    # --- Case E: Modal startup hang times out promptly, records sanitized note, and completes ---
    import threading

    drive_e, b2_e, _fake_s3_e, store_e, _pool_e = _build_live_harness()
    unblock_hung_modal = threading.Event()
    cancelled_modal = threading.Event()

    class _HungModalCall:
        def get(self, timeout: float | None = None) -> dict[str, Any]:
            _ = timeout
            unblock_hung_modal.wait(timeout=5.0)
            raise TimeoutError("stuck with secret as-modal-secret-456")

        def cancel(self, terminate_containers: bool = False) -> None:
            if terminate_containers:
                cancelled_modal.set()

    class _HungModalFn:
        def spawn(self, **_kwargs: Any) -> _HungModalCall:
            return _HungModalCall()

    monkeypatch.setattr(modal.Function, "from_name", staticmethod(lambda _a, _f: _HungModalFn()))

    summary_timeout = tmp_path / "SUMMARY_timeout.md"
    try:
        result_timeout = run_cli_orchestration(
            filename=source_filename,
            genre="uk_garage",
            rights_confirmed=True,
            private_unreleased=True,
            strict_neural=False,
            summary_path=summary_timeout,
            env=live_env,
            drive_client=drive_e,
            b2_client=b2_e,
            hive_mind_store=store_e,
            modal_timeout_sec=0.05,
            scratch_base_dir=tmp_path / "scratch_timeout",
        )
    finally:
        unblock_hung_modal.set()

    assert result_timeout.ticket.status == "completed"
    assert cancelled_modal.wait(timeout=1.0)
    timeout_text = summary_timeout.read_text(encoding="utf-8")
    assert "Neural Synthesis:** fallback (Modal timed out:" in timeout_text
    assert "as-modal-secret-456" not in timeout_text

    # --- Case F: Gemini ClientError fails soft, completes job, uploads to Drive /Output ---
    from google.genai.errors import ClientError

    drive_f, b2_f, fake_s3_f, store_f, _pool_f = _build_live_harness()

    class _FakeModalRemoteFnF:
        def remote(self, **kwargs: Any) -> dict[str, Any]:
            meta = execute_modal_synthesis(
                kwargs["synthesis_request"],
                b2_source_key=kwargs["b2_source_key"],
                b2_output_key=kwargs["b2_output_key"],
                b2_config=kwargs["b2_config"],
                conditioning=kwargs["conditioning"],
                strict_neural=False,
                s3_client=fake_s3_f,
            )
            meta["gpu_type"] = "L4"
            meta["compute_tier"] = "modal_l4"
            return meta

    monkeypatch.setattr(
        modal.Function,
        "from_name",
        staticmethod(lambda _a, _f: _FakeModalRemoteFnF()),
    )

    class _ClientErrorGenAIModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise ClientError(
                404,
                {
                    "error": {
                        "code": 404,
                        "message": (
                            "Model not found for key gemini-live-secret-key; "
                            "use models/gemini-3.5-flash-lite"
                        ),
                        "status": "NOT_FOUND",
                    }
                },
            )

    failing_gemini_critic = GoogleGenAIAudioCritic(
        client=type("_FakeFailGenAIClient", (), {"models": _ClientErrorGenAIModels()})()
    )

    summary_gemini_fallback = tmp_path / "SUMMARY_gemini_fallback.md"
    result_gemini_fallback = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=False,
        strict_neural=False,
        summary_path=summary_gemini_fallback,
        env=live_env,
        drive_client=drive_f,
        b2_client=b2_f,
        hive_mind_store=store_f,
        gemini_critic=failing_gemini_critic,
        scratch_base_dir=tmp_path / "scratch_gemini_fallback",
    )

    assert result_gemini_fallback.ticket.status == "completed"
    assert result_gemini_fallback.ticket.output_artifacts["drive_output_status"] == "uploaded"
    assert result_gemini_fallback.ticket.output_artifacts["drive_output_file_id"] == "drive-out-m1"
    assert result_gemini_fallback.verdict is not None
    assert result_gemini_fallback.verdict.gemini_structure_score is None
    assert result_gemini_fallback.verdict.dsp_hard_pass is True
    gemini_fb_text = summary_gemini_fallback.read_text(encoding="utf-8")
    assert "Gemini Structure Score:** None (fallback: ClientError:" in gemini_fb_text
    assert "gemini-live-secret-key" not in gemini_fb_text
    assert "<redacted:GEMINI_API_KEY>" in gemini_fb_text

    # --- Case G: engine='dsp_master_only' skips Modal, masters <= -1.0 dBTP, emits JSON ---
    from packages.orchestrator import MAX_RUN_HISTORY_ENTRIES, write_telemetry_json

    drive_g, b2_g, _fake_s3_g, store_g, pool_g = _build_live_harness()
    modal_invoked_on_dsp_only = False

    def _forbid_modal(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal modal_invoked_on_dsp_only
        modal_invoked_on_dsp_only = True
        raise AssertionError("Modal MUST NOT be invoked when engine='dsp_master_only'")

    monkeypatch.setattr(modal.Function, "from_name", staticmethod(_forbid_modal))

    summary_dsp = tmp_path / "SUMMARY_dsp_only.md"
    latest_json_path = tmp_path / "docs" / "latest_status.json"
    history_json_path = tmp_path / "docs" / "run_history.json"
    flow_url = "https://flowmusic.ai/renders/ukg-club-cut-01"

    result_dsp = run_cli_orchestration(
        filename=source_filename,
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="dsp_master_only",
        flow_music_source_url=flow_url,
        summary_path=summary_dsp,
        latest_status_path=latest_json_path,
        run_history_path=history_json_path,
        env=live_env,
        drive_client=drive_g,
        b2_client=b2_g,
        hive_mind_store=store_g,
        scratch_base_dir=tmp_path / "scratch_dsp_only",
    )

    assert modal_invoked_on_dsp_only is False
    assert result_dsp.ticket.status == "completed"
    assert "synthesizing" not in pool_g.status_history
    assert pool_g.status_history == ["queued", "analyzing", "mastering", "tagging", "completed"]
    assert result_dsp.ticket.output_artifacts["drive_output_status"] == "uploaded"
    assert result_dsp.ticket.output_artifacts["engine_used"] == "dsp_master_only"

    dsp_summary_text = summary_dsp.read_text(encoding="utf-8")
    assert "Engine:** `dsp_master_only`" in dsp_summary_text
    assert f"Flow Music Source URL:** `{flow_url}`" in dsp_summary_text
    assert "Neural Synthesis:** skipped (engine=dsp_master_only" in dsp_summary_text

    # Verify latest_status.json and run_history.json structure, -1.0 dBTP master, and zero secrets
    assert latest_json_path.is_file()
    assert history_json_path.is_file()
    latest_raw = latest_json_path.read_text(encoding="utf-8")
    history_raw = history_json_path.read_text(encoding="utf-8")
    for secret_val in (
        "GOCSPX-secret",
        "1//refresh-secret",
        "app-key-secret",
        "gemini-live-secret-key",
        "as-modal-secret-456",
        "postgresql://u:pw@ep.neon.tech/db",
    ):
        assert secret_val not in latest_raw
        assert secret_val not in history_raw

    latest_doc = json.loads(latest_raw)
    assert latest_doc["status"] == "completed"
    assert latest_doc["engine_requested"] == "dsp_master_only"
    assert latest_doc["engine_used"] == "dsp_master_only"
    assert latest_doc["target_genre"] == "uk_garage"
    assert latest_doc["flow_music_source_url"] == flow_url
    assert latest_doc["live_readiness"]["drive"] is True
    assert latest_doc["live_readiness"]["b2"] is True
    assert latest_doc["live_readiness"]["neon"] is True
    assert latest_doc["neural_synthesis"]["status"] == "skipped"
    assert latest_doc["neural_synthesis"]["model_mode"] == "dsp_master_only"
    assert latest_doc["dsp_physics"]["true_peak_dbtp"] <= -1.0
    assert latest_doc["dsp_physics"]["sub_mono_correlation_120hz"] >= 0.85
    assert latest_doc["critic_gates"]["dsp_hard_pass"] is True
    assert latest_doc["output_artifacts"]["drive_output_status"] == "uploaded"
    assert latest_doc["output_artifacts"]["drive_output_link"] is not None
    assert latest_doc["error"] is None

    history_doc = json.loads(history_raw)
    assert history_doc["max_entries"] == MAX_RUN_HISTORY_ENTRIES == 15
    assert len(history_doc["runs"]) == 7  # Cases A..G accumulated newest-first
    assert history_doc["runs"][0]["job_id"] == latest_doc["job_id"]

    # Verify run_history.json retains at most the 15 most recent runs & scrubs secrets
    for idx in range(18):
        write_telemetry_json(
            {
                **latest_doc,
                "job_id": f"00000000-0000-4000-8000-{idx:012d}",
                "error": f"synthetic err leaking {live_env['GEMINI_API_KEY']}",
            },
            latest_status_path=latest_json_path,
            run_history_path=history_json_path,
            env=live_env,
        )
    trimmed_raw = history_json_path.read_text(encoding="utf-8")
    assert "gemini-live-secret-key" not in trimmed_raw
    assert "<redacted:GEMINI_API_KEY>" in trimmed_raw
    trimmed_doc = json.loads(trimmed_raw)
    assert len(trimmed_doc["runs"]) == 15
    assert trimmed_doc["runs"][0]["job_id"] == "00000000-0000-4000-8000-000000000017"


def test_runner_sound_cluster_matchering_retake_and_b2_egress_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runner accepts cluster/retake CLI flags and emits sound_cluster + b2_egress_guard."""
    main_wav = _make_synthetic_club_wav_bytes(bpm=132.0, duration_sec=4.0)
    ref1_wav = _make_synthetic_club_wav_bytes(bpm=134.0, duration_sec=4.0)
    ref2_wav = _make_synthetic_club_wav_bytes(bpm=130.0, duration_sec=4.0)

    upload_counter = 0

    def drive_handler(request: httpx.Request) -> httpx.Response:
        nonlocal upload_counter
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(
                    200, json={"files": [{"id": "root-sc", "name": "Audio-swarm"}]}
                )
            if "'root-sc' in parents" in q and "folder" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "in-sc", "name": "Input"},
                            {"id": "out-sc", "name": "Output"},
                            {"id": "refs-sc", "name": "References"},
                        ]
                    },
                )
            if "'refs-sc' in parents" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "ref-sc-2", "name": "palette_b.wav", "mimeType": "audio/wav"},
                        ]
                    },
                )
            return httpx.Response(200, json={"files": []})

        if request.method == "GET" and request.url.path.endswith("/files/main-id-77"):
            if request.url.params.get("alt") == "media":
                return httpx.Response(200, content=main_wav)
            return httpx.Response(
                200,
                json={"id": "main-id-77", "name": "direct_uploaded.wav", "mimeType": "audio/wav"},
            )
        if request.method == "GET" and request.url.path.endswith("/files/ref-sc-1"):
            return httpx.Response(200, content=ref1_wav)
        if request.method == "GET" and request.url.path.endswith("/files/ref-sc-2"):
            return httpx.Response(200, content=ref2_wav)

        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            upload_counter += 1
            fid = f"drive-out-sc-{upload_counter}"
            raw_body = request.content.decode("latin-1")
            name = (
                "direct_uploaded_uk_garage_master.mp3"
                if ".mp3" in raw_body
                else "direct_uploaded_uk_garage_master.aiff"
            )
            return httpx.Response(
                200,
                json={
                    "id": fid,
                    "name": name,
                    "mimeType": "audio/aiff",
                    "size": str(len(request.content)),
                    "webViewLink": f"https://drive.google.com/file/d/{fid}/view",
                },
            )
        return httpx.Response(404)

    creds = MagicMock(spec=Credentials)
    creds.valid = True
    creds.expired = False
    creds.token = "tok-sc"
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )
    fake_s3 = _FakeS3()
    b2_cfg = B2Config.from_env(
        {
            "B2_BUCKET_NAME": "audio-swarm-sc",
            "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
            "B2_KEY_ID": "key-sc",
            "B2_APP_KEY": "secret-sc",
        }
    )
    b2_client = B2StagingClient(b2_cfg, s3_client=fake_s3)
    neon_pool = _InMemoryNeonPool()
    store = HiveMindStore(pool=neon_pool)

    seen_modal_kwargs: list[dict[str, Any]] = []

    def _custom_modal_invoker(**kwargs: Any) -> dict[str, Any]:
        seen_modal_kwargs.append(dict(kwargs))
        meta = execute_modal_synthesis(
            kwargs["synthesis_request"],
            b2_source_key=kwargs["b2_source_key"],
            b2_output_key=kwargs["b2_output_key"],
            b2_config=kwargs["b2_config"],
            conditioning=kwargs["conditioning"],
            engine=kwargs.get("engine"),
            retake_at_sec=kwargs.get("retake_at_sec"),
            strict_neural=False,
            s3_client=fake_s3,
        )
        meta["gpu_type"] = "L4"
        meta["compute_tier"] = "modal_l4"
        return meta

    cluster_json = json.dumps(
        [
            {"filename": "palette_a.wav", "drive_file_id": "ref-sc-1", "weight": 60},
            {"filename": "palette_b.wav", "drive_file_id": None, "weight": 40},
        ]
    )

    summary_path = tmp_path / "SUMMARY_cluster.md"
    latest_path = tmp_path / "docs" / "latest_status.json"
    history_path = tmp_path / "docs" / "run_history.json"

    res = run_cli_orchestration(
        filename="direct_uploaded.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="ace_music_v1_flash",
        main_drive_file_id="main-id-77",
        reference_cluster_json=cluster_json,
        cluster_matchering_enabled=True,
        retake_at_sec=1.5,
        creative_prompt="Skippy London garage dub",
        strict_neural=False,
        summary_path=summary_path,
        latest_status_path=latest_path,
        run_history_path=history_path,
        drive_client=drive_client,
        b2_client=b2_client,
        hive_mind_store=store,
        modal_synth_invoker=_custom_modal_invoker,
        scratch_base_dir=tmp_path / "scratch_sc",
    )

    assert res.ticket.status == "completed"
    assert len(seen_modal_kwargs) == 1
    assert seen_modal_kwargs[0]["retake_at_sec"] == pytest.approx(1.5)
    assert "Cluster Blueprint:" in seen_modal_kwargs[0]["conditioning"]["scaps_prompt"]
    assert "lufs" not in seen_modal_kwargs[0]["conditioning"]["text_prompt"].lower()

    summary_md = summary_path.read_text(encoding="utf-8")
    assert "## Sound Cluster (Mimic Palette)" in summary_md
    assert "Retake At (sec):** `1.5s`" in summary_md
    assert "Matchering 2.0 Applied:** `True`" in summary_md

    latest_doc = json.loads(latest_path.read_text(encoding="utf-8"))
    assert latest_doc["retake_at_sec"] == pytest.approx(1.5)
    assert latest_doc["sound_cluster"] is not None
    assert latest_doc["sound_cluster"]["matchering_applied"] is True
    assert 0.0 <= latest_doc["sound_cluster"]["cluster_match_score"] <= 1.0
    assert len(latest_doc["sound_cluster"]["references"]) == 2
    assert latest_doc["dsp_physics"]["true_peak_dbtp"] <= -1.0
    assert latest_doc["dsp_physics"]["sub_mono_correlation_120hz"] >= 0.85
    assert latest_doc["b2_egress_guard"]["staged_bytes_this_run"] > 0
    assert latest_doc["b2_egress_guard"]["free_tier_rule"] == "3x_stored_data_daily_egress"

    # CLI flags work cleanly in offline mode too
    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "B2_ENDPOINT_URL",
        "B2_BUCKET_NAME",
        "B2_KEY_ID",
        "B2_APP_KEY",
        "NEON_DATABASE_URL",
        "DATABASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    cli_summary = tmp_path / "SUMMARY_cli_cluster.md"
    cli_latest = tmp_path / "docs_cli" / "latest_status.json"
    cli_history = tmp_path / "docs_cli" / "run_history.json"
    rc = runner_main(
        [
            "--filename",
            "offline_track.wav",
            "--genre",
            "uk_garage",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "true",
            "--main-drive-file-id",
            "drive-main-999",
            "--reference-cluster-json",
            cluster_json,
            "--cluster-matchering-enabled",
            "true",
            "--retake-at-sec",
            "12.5",
            "--summary-path",
            str(cli_summary),
            "--latest-status-path",
            str(cli_latest),
            "--run-history-path",
            str(cli_history),
        ]
    )
    assert rc == 0
    cli_doc = json.loads(cli_latest.read_text(encoding="utf-8"))
    assert cli_doc["retake_at_sec"] == pytest.approx(12.5)
    assert cli_doc["sound_cluster"] is not None
    assert len(cli_doc["sound_cluster"]["references"]) == 2


def test_runner_extra_options_json_overrides_and_explicit_flag_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `--extra-options-json` overrides unset flags while explicit flags keep precedence."""
    for key in (
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "B2_ENDPOINT_URL",
        "B2_BUCKET_NAME",
        "B2_KEY_ID",
        "B2_APP_KEY",
        "R2_ENDPOINT_URL",
        "R2_BUCKET_NAME",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "NEON_DATABASE_URL",
        "DATABASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)

    extra_payload = json.dumps(
        {
            "tutorial_youtube_url": "https://youtu.be/dQw4w9WgXcQ",
            "flow_music_source_url": "https://www.flowmusic.app/ShowSolar70/demo",
            "main_drive_file_id": "drive-extra-123",
            "cluster_matchering_enabled": False,
            "retake_at_sec": 18.5,
            "inpaint_start_sec": 8.0,
            "inpaint_end_sec": 16.0,
            "lora_adapter_name": "ukg_extra_lora",
            "lora_scale": 0.9,
            "batch_id": "batch-extra-99",
        }
    )

    # 1. Unset advanced CLI flags fall back to `--extra-options-json`
    s1 = tmp_path / "SUMMARY_extra.md"
    l1 = tmp_path / "docs_extra" / "latest_status.json"
    h1 = tmp_path / "docs_extra" / "run_history.json"
    rc1 = runner_main(
        [
            "--filename",
            "extra_test.wav",
            "--genre",
            "uk_garage",
            "--engine",
            "stable_audio_3_inpaint",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "true",
            "--reference-cluster-json",
            json.dumps([{"filename": "ref.wav", "weight": 100}]),
            "--extra-options-json",
            extra_payload,
            "--summary-path",
            str(s1),
            "--latest-status-path",
            str(l1),
            "--run-history-path",
            str(h1),
        ]
    )
    assert rc1 == 0
    doc1 = json.loads(l1.read_text(encoding="utf-8"))
    assert doc1["tutorial_youtube_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert doc1["flow_music_source_url"] == "https://www.flowmusic.app/ShowSolar70/demo"
    assert doc1["retake_at_sec"] == pytest.approx(18.5)
    assert doc1["inpaint_window"]["start_sec"] == pytest.approx(8.0)
    assert doc1["inpaint_window"]["end_sec"] == pytest.approx(16.0)
    assert doc1["neural_execution"]["lora_adapter_name"] == "ukg_extra_lora"
    assert doc1["batch_id"] == "batch-extra-99"
    assert doc1["sound_cluster"]["matchering_note"] == "disabled"

    # 2. Explicit flags override `--extra-options-json`, and malformed JSON is safely ignored
    s2 = tmp_path / "SUMMARY_explicit.md"
    l2 = tmp_path / "docs_explicit" / "latest_status.json"
    h2 = tmp_path / "docs_explicit" / "run_history.json"
    rc2 = runner_main(
        [
            "--filename",
            "explicit_test.wav",
            "--genre",
            "speed_garage",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "true",
            "--lora-adapter-name",
            "explicit_lora",
            "--batch-id",
            "batch-explicit-01",
            "--extra-options-json",
            extra_payload,
            "--summary-path",
            str(s2),
            "--latest-status-path",
            str(l2),
            "--run-history-path",
            str(h2),
        ]
    )
    assert rc2 == 0
    doc2 = json.loads(l2.read_text(encoding="utf-8"))
    assert doc2["neural_execution"]["lora_adapter_name"] == "explicit_lora"
    assert doc2["batch_id"] == "batch-explicit-01"

    s3 = tmp_path / "SUMMARY_badjson.md"
    l3 = tmp_path / "docs_badjson" / "latest_status.json"
    h3 = tmp_path / "docs_badjson" / "run_history.json"
    rc3 = runner_main(
        [
            "--filename",
            "badjson_test.wav",
            "--genre",
            "bassline",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "true",
            "--extra-options-json",
            "{not valid json",
            "--summary-path",
            str(s3),
            "--latest-status-path",
            str(l3),
            "--run-history-path",
            str(h3),
        ]
    )
    assert rc3 == 0
