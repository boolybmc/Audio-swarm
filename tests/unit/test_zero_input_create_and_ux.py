"""Unit tests for true zero-input Create Original pipeline and Desktop/Mobile Studio UX."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import yaml

from packages.contracts import SynthesisRequest
from packages.mcp_gdrive_byos.b2_staging import B2Config
from packages.mcp_gdrive_byos.drive_client import DriveFileEntry
from packages.orchestrator.runner import (
    _build_zero_input_dsp_report,
    _is_zero_input_create_request,
    run_cli_orchestration,
)
from packages.workers.modal_worker import execute_modal_synthesis

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeHiveMindStore:
    """In-memory HiveMindStore stub for offline live-pipeline unit tests."""

    def __init__(self) -> None:
        self._tickets: dict[Any, Any] = {}

    def apply_schema(self) -> None:
        return None

    def seed_genre_recipes(self, recipes: Any = None) -> int:
        _ = recipes
        return 0

    def upsert_job_ticket(self, ticket: Any) -> Any:
        self._tickets[ticket.job_id] = ticket
        return ticket

    def acquire_lease(self, job_id: Any, owner_id: str, ttl_seconds: int = 120) -> Any:
        _ = (owner_id, ttl_seconds)
        return self._tickets.get(job_id)

    def release_lease(self, resource_key: str, owner_id: str) -> None:
        _ = (resource_key, owner_id)

    def log_critic_reward(self, *args: Any, **kwargs: Any) -> None:
        _ = (args, kwargs)

    def close(self) -> None:
        return None


def _write_synthetic_club_wav(path: Path, sr: int = 48000, duration_sec: float = 4.0) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    kick = 0.45 * np.sin(2.0 * np.pi * 58.0 * t) * (np.sin(2.0 * np.pi * 2.13 * t) > 0)
    chord = 0.16 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 330.0 * t)
    stereo = np.column_stack([kick + chord, kick + chord * 0.96]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")
    return path


class _MockDriveZeroInput:
    """Fake Drive client that tracks input lookups and captures uploaded deliverables."""

    def __init__(self, *, input_files: list[DriveFileEntry] | None = None) -> None:
        self.input_files = input_files or []
        self.list_calls = 0
        self.download_calls = 0
        self.uploaded_files: list[str] = []

    def list_input_tracks(
        self,
        *,
        folder_id: str | None = None,
        max_results: int = 100,
    ) -> list[DriveFileEntry]:
        _ = (folder_id, max_results)
        self.list_calls += 1
        return list(self.input_files)

    def download_track(self, file_id: str, destination: Path) -> Path:
        _ = file_id
        self.download_calls += 1
        return _write_synthetic_club_wav(destination)

    def upload_output_file(
        self,
        local_path: Path,
        filename: str | None = None,
        mime_type: str | None = None,
        folder_id: str | None = None,
    ) -> DriveFileEntry:
        _ = (mime_type, folder_id)
        out_name = filename or local_path.name
        self.uploaded_files.append(out_name)
        return DriveFileEntry(
            file_id=f"out-{len(self.uploaded_files)}",
            name=out_name,
            mime_type="audio/aiff" if out_name.endswith(".aiff") else "audio/mpeg",
            size_bytes=local_path.stat().st_size if local_path.is_file() else 1024,
            web_view_link=f"https://drive.google.com/file/d/out-{len(self.uploaded_files)}/view",
        )

    def upload_output(
        self,
        local_path: Path,
        *,
        output_folder_id: str | None = None,
        remote_name: str | None = None,
        manifest: Any = None,
    ) -> DriveFileEntry:
        _ = (output_folder_id, manifest)
        return self.upload_output_file(local_path, filename=remote_name)

    def upload_output_master(
        self,
        local_path: Path,
        filename: str | None = None,
        folder_id: str | None = None,
        mime_type: str | None = None,
    ) -> DriveFileEntry:
        return self.upload_output_file(
            local_path, filename=filename, mime_type=mime_type, folder_id=folder_id
        )


class _MockB2Client:
    """In-memory B2 staging fake that records downloads/uploads."""

    provider: str = "backblaze_b2"

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.download_keys: list[str] = []
        self.upload_keys: list[str] = []
        self.config = B2Config(
            endpoint_url="https://s3.us-west-004.backblazeb2.com",
            bucket_name="mock-bucket",
            access_key_id="mock-key",
            secret_access_key="mock-secret",
            region_name="us-west-004",
            provider="backblaze_b2",
        )

    def upload_file(self, local_path: Path, object_key: str, **kwargs: Any) -> str:
        _ = kwargs
        self.upload_keys.append(object_key)
        dest = self.store_dir / object_key.replace("/", "__")
        dest.write_bytes(local_path.read_bytes())
        return f"s3://mock-bucket/{object_key}"

    def download_file(self, object_key: str, destination: Path) -> Path:
        self.download_keys.append(object_key)
        src = self.store_dir / object_key.replace("/", "__")
        if src.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(src.read_bytes())
            return destination
        return _write_synthetic_club_wav(destination)

    def delete_object(self, object_key: str) -> None:
        _ = object_key

    def delete_file(self, object_key: str) -> None:
        _ = object_key


class _MockS3Client:
    """Minimal boto3-compatible S3 stub for execute_modal_synthesis."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.download_keys: list[str] = []
        self.upload_keys: list[str] = []

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        _ = bucket
        self.download_keys.append(key)
        _write_synthetic_club_wav(Path(filename))

    def upload_file(
        self,
        filename: str,
        bucket: str,
        key: str,
        ExtraArgs: Any = None,
    ) -> None:
        _ = (bucket, ExtraArgs)
        self.upload_keys.append(key)
        dest = self.store_dir / key.replace("/", "__")
        dest.write_bytes(Path(filename).read_bytes())


def test_zero_input_create_helper_rules() -> None:
    """Verify helper detects create mode & empty filename without catching remixes."""
    assert (
        _is_zero_input_create_request(
            engine="ace_music_v1_flash",
            filename="",
            main_drive_file_id="",
            studio_mode="create",
        )
        is True
    )
    assert (
        _is_zero_input_create_request(
            engine="ace_step_15_xl",
            filename="",
            main_drive_file_id="",
            studio_mode="remix",
        )
        is True
    )
    assert (
        _is_zero_input_create_request(
            engine="ace_music_v1_flash",
            filename="original_tech_house.wav",
            main_drive_file_id="",
            studio_mode="create",
        )
        is True
    )
    # Explicit remix tracks, pinned Drive IDs, or master-only runs must NOT skip Drive lookup
    assert (
        _is_zero_input_create_request(
            engine="ace_music_v1_flash",
            filename="my_demo.mp3",
            main_drive_file_id="",
            studio_mode="remix",
        )
        is False
    )
    assert (
        _is_zero_input_create_request(
            engine="ace_music_v1_flash",
            filename="",
            main_drive_file_id="drive-id-123",
            studio_mode="create",
        )
        is False
    )
    assert (
        _is_zero_input_create_request(
            engine="dsp_master_only",
            filename="",
            main_drive_file_id="",
            studio_mode="create",
        )
        is False
    )

    dsp = _build_zero_input_dsp_report("tech_house")
    assert dsp.bpm == pytest.approx(128.0)
    assert dsp.key_camelot == "8A"
    assert dsp.swing_ratio_pct == pytest.approx(52.0)


def test_runner_zero_input_create_skips_drive_input_and_outputs_masters(
    tmp_path: Path,
) -> None:
    """Create Original with empty filename skips Drive /Input completely and publishes masters."""
    drive = _MockDriveZeroInput()
    b2 = _MockB2Client(tmp_path / "b2_store")
    captured_modal_call: dict[str, Any] = {}

    def _fake_modal_invoker(
        *,
        synthesis_request: Any,
        b2_source_key: str,
        b2_output_key: str,
        b2_config: Any = None,
        conditioning: dict[str, Any] | None = None,
        engine: str = "",
        strict_neural: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        _ = (synthesis_request, b2_config, kwargs)
        captured_modal_call.update(
            {
                "b2_source_key": b2_source_key,
                "b2_output_key": b2_output_key,
                "engine": engine,
                "conditioning": dict(conditioning or {}),
                "strict_neural": strict_neural,
            }
        )
        synth_wav = _write_synthetic_club_wav(tmp_path / "modal_out.wav", duration_sec=4.0)
        b2.upload_file(synth_wav, b2_output_key)
        return {
            "status": "completed",
            "engine_used": engine or "ace_music_v1_flash",
            "b2_output_key": b2_output_key,
            "model_mode": "ace_music_v1_flash_gpu",
            "execution_mode": "neural",
            "is_fallback": False,
            "checkpoint": "ACE-Music/ACE-Music-V1-Flash",
            "estimated_cost_usd": 0.015,
            "gpu_seconds": 18.0,
        }

    result = run_cli_orchestration(
        filename="",
        genre="tech_house",
        engine="ace_music_v1_flash",
        studio_mode="create",
        creative_prompt="Punchy 128 BPM tech house club roller with rolling sub",
        rights_confirmed=True,
        private_unreleased=True,
        quality_mode="fast",
        drive_client=drive,  # type: ignore[arg-type]
        b2_client=b2,  # type: ignore[arg-type]
        hive_mind_store=_FakeHiveMindStore(),  # type: ignore[arg-type]
        modal_synth_invoker=_fake_modal_invoker,
        env={"MODAL_TOKEN_ID": "tok-id", "MODAL_TOKEN_SECRET": "tok-secret"},
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
    )

    assert result.ticket.status == "completed"
    assert drive.list_calls == 0
    assert drive.download_calls == 0
    assert captured_modal_call["b2_source_key"] == ""
    assert captured_modal_call["conditioning"]["create_from_scratch"] is True
    assert any(name.endswith(".aiff") for name in drive.uploaded_files)
    assert (tmp_path / "latest_status.json").is_file()


def test_runner_legacy_original_placeholder_falls_back_while_missing_remix_raises(
    tmp_path: Path,
) -> None:
    """Legacy `original_tech_house.wav` falls back to create; missing remix still raises."""
    drive_legacy = _MockDriveZeroInput(input_files=[])
    b2_legacy = _MockB2Client(tmp_path / "b2_legacy")

    legacy_res = run_cli_orchestration(
        filename="original_tech_house.wav",
        genre="tech_house",
        engine="ace_music_v1_flash",
        studio_mode="",
        rights_confirmed=True,
        private_unreleased=True,
        strict_neural=False,
        quality_mode="fast",
        drive_client=drive_legacy,  # type: ignore[arg-type]
        b2_client=b2_legacy,  # type: ignore[arg-type]
        hive_mind_store=_FakeHiveMindStore(),  # type: ignore[arg-type]
        env={},
        summary_path=tmp_path / "LEGACY_SUMMARY.md",
        latest_status_path=tmp_path / "legacy_status.json",
        run_history_path=tmp_path / "legacy_history.json",
    )
    assert legacy_res.ticket.status == "completed"
    assert drive_legacy.download_calls == 0

    drive_remix = _MockDriveZeroInput(
        input_files=[
            DriveFileEntry(
                file_id="f1",
                name="existing_demo.wav",
                mime_type="audio/wav",
                size_bytes=1234,
                web_view_link="",
            )
        ]
    )
    with pytest.raises(FileNotFoundError, match=r"missing_remix_track\.mp3"):
        run_cli_orchestration(
            filename="missing_remix_track.mp3",
            genre="uk_garage",
            engine="ace_music_v1_flash",
            studio_mode="remix",
            rights_confirmed=True,
            private_unreleased=True,
            quality_mode="fast",
            drive_client=drive_remix,  # type: ignore[arg-type]
            b2_client=b2_legacy,  # type: ignore[arg-type]
            hive_mind_store=_FakeHiveMindStore(),  # type: ignore[arg-type]
            env={},
            summary_path=tmp_path / "ERR_SUMMARY.md",
            latest_status_path=tmp_path / "err_status.json",
            run_history_path=tmp_path / "err_history.json",
        )


def test_modal_worker_execute_modal_synthesis_zero_input_skips_b2_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty b2_source_key skips B2 download and omits source_audio_path for text2music."""
    s3_stub = _MockS3Client(tmp_path / "modal_s3")
    seen_source_exists: list[bool] = []

    def _fake_try_ace(
        req: Any,
        *,
        source_wav_path: Path,
        output_wav_path: Path,
        conditioning: dict[str, Any],
        cache_dir: Path,
        resolved_engine: str,
        **kwargs: Any,
    ) -> tuple[bool, str | None, str, str]:
        _ = (req, conditioning, cache_dir, resolved_engine, kwargs)
        seen_source_exists.append(source_wav_path.is_file())
        _write_synthetic_club_wav(output_wav_path, duration_sec=4.0)
        return (True, None, "ace_music_v1_flash_gpu", "ACE-Music/ACE-Music-V1-Flash")

    monkeypatch.setattr("packages.workers.modal_worker._try_run_ace_step_15_xl_gpu", _fake_try_ace)

    synth_req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        duration_sec=8.0,
        stage="drop_preview_16bar",
    )
    res = execute_modal_synthesis(
        synth_req.model_dump(mode="json"),
        b2_source_key="",
        b2_output_key="staging/out_zero_input.wav",
        b2_config={
            "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
            "B2_BUCKET_NAME": "mock-bucket",
            "B2_KEY_ID": "mock-key",
            "B2_APP_KEY": "mock-secret",
        },
        conditioning={"create_from_scratch": True, "creative_prompt": "2-step UKG roller"},
        engine="ace_music_v1_flash",
        strict_neural=True,
        cache_dir=tmp_path / "models_cache",
        s3_client=s3_stub,
    )

    assert s3_stub.download_keys == []
    assert seen_source_exists == [False]
    assert res["model_mode"] == "ace_music_v1_flash_gpu"
    assert res["is_fallback"] is False
    assert res["b2_output_key"] == "staging/out_zero_input.wav"
    assert "staging/out_zero_input.wav" in s3_stub.upload_keys


def test_desktop_and_mobile_studio_ux_and_workflow_guardrails() -> None:
    """Verify producer-first desktop + mobile UX, zero-input default, and workflow guardrails."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    css = (REPO_ROOT / "docs" / "studio.css").read_text(encoding="utf-8")
    workflow_text = (REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml").read_text(
        encoding="utf-8"
    )
    workflow_cfg = yaml.safe_load(workflow_text)

    # 1. Studio UX + dedicated mobile app navigation & anti-clutter defaults
    required_html = [
        'id="mobileTabbar"',
        'class="mobile-tabbar"',
        'id="setupConnectStrip"',
        'id="createZeroInputHint"',
        'id="engineRackDrawer"',
        "data-prompt-starter=",
        "Contents: Read &amp; Write + Actions: Read &amp; Write",
        "https://github.com/settings/personal-access-tokens/new",
        'setMode("create")',
        'const target = VALID_PAGES.includes(raw) ? raw : "studio";',
    ]
    for token in required_html:
        assert token in html, f"Missing redesigned UX token in docs/index.html: {token}"

    # Ensure Create Original no longer fabricates a dummy Drive filename
    assert "original_${state.genre}.wav" not in html

    # Strict browser security / zero-WebAudio guardrails preserved
    lower_html = html.lower()
    banned_tokens = (
        "audiocontext",
        "webkitaudiocontext",
        "<audio",
        "<canvas",
        "webgl",
        "ghp_",
        "github_pat_",
    )
    for banned in banned_tokens:
        assert banned not in lower_html, f"Banned token found in docs/index.html: {banned}"

    # Every dispatch keeps strictly 1-key client_payload: { job }
    assert re.search(r"client_payload:\s*\{\s*job(?:\s*:\s*\w+)?\s*\}", html)

    # 2. Dedicated desktop + mobile CSS rules
    required_css = [
        ".mobile-tabbar",
        "@media (max-width: 960px)",
        "env(safe-area-inset-bottom)",
        "font-size: max(1rem, 1em);",
        ".rack-drawer::details-content",
        "scroll-snap-type: x proximity;",
    ]
    for token in required_css:
        assert token in css, f"Missing desktop/mobile CSS rule in docs/studio.css: {token}"

    # 3. Workflow guardrails: --studio-mode wired, zero schedule:, <= 25 workflow_dispatch inputs
    assert "SWARM_STUDIO_MODE" in workflow_text
    assert '--studio-mode "$SWARM_STUDIO_MODE"' in workflow_text
    on_block = workflow_cfg.get(True) or workflow_cfg.get("on") or {}
    assert "schedule" not in on_block
    dispatch_inputs = (on_block.get("workflow_dispatch") or {}).get("inputs") or {}
    assert len(dispatch_inputs) <= 25


def test_one_login_studio_backend_ui_wiring() -> None:
    """Verify normal-website 1-login Studio UI and server-side proxy routes."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    css = (REPO_ROOT / "docs" / "studio.css").read_text(encoding="utf-8")

    required_tokens = [
        'id="studioSignInHeaderBtn"',
        'id="studioSignInModal"',
        'id="studioSignInForm"',
        'id="studioAccountCard"',
        'id="legacyManualCredsDrawer"',
        "/api/studio/status",
        "/api/studio/auth",
        "/api/studio/dispatch",
        "/api/studio/runs",
        "/api/studio/file",
        "/api/studio/drive/files",
        "/api/studio/drive/upload",
        "cas_studio_jwt",
    ]
    for token in required_tokens:
        assert token in html, f"Missing 1-login Studio token in docs/index.html: {token}"

    assert ".studio-signin-dialog" in css
    assert ".account-status-grid" in css
