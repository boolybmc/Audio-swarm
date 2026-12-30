"""Deterministic offline unit tests for Pass 5: Real Neural Weights, Warmup, R2 & LoRA."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from google.oauth2.credentials import Credentials

import packages.workers.modal_worker as modal_worker_module
from packages.contracts import SynthesisRequest
from packages.hive_mind import HiveMindStore
from packages.mcp_gdrive_byos import B2Config, B2StagingClient, GoogleDriveBYOSClient
from packages.orchestrator import (
    compute_free_tier_telemetry,
    inspect_live_readiness,
    run_cli_orchestration,
)
from packages.orchestrator.runner import main as runner_main
from packages.workers import (
    MODAL_ACE_MUSIC_FLASH_REPO,
    MODAL_ACE_STEP_XL_TURBO_REPO,
    MODAL_HTDEMUCS_FT_CKPT,
    MODAL_ROFORMER_VOCAL_CKPT,
    MODAL_SURGERY_PIP_PACKAGES,
    MODAL_WARMUP_FUNCTION_NAME,
    execute_modal_stem_separation,
    execute_modal_synthesis,
    execute_modal_warmup_weights,
    inspect_model_cache_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_wav_bytes(duration_sec: float = 2.0, bpm: float = 132.0) -> bytes:
    sr = 48000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sub = 0.28 * np.sin(2.0 * np.pi * 55.0 * t)
    beat_period = 60.0 / bpm
    kick = np.zeros(n, dtype=np.float64)
    bt = 0.0
    while bt < duration_sec:
        s_idx = int(bt * sr)
        length = min(int(0.07 * sr), n - s_idx)
        if length > 0:
            env = np.exp(-np.linspace(0.0, 12.0, length))
            lt = np.arange(length, dtype=np.float64) / float(sr)
            kick[s_idx : s_idx + length] += 0.50 * env * np.sin(2.0 * np.pi * 88.0 * lt)
        bt += beat_period
    stereo = np.column_stack(
        [
            sub + kick + 0.14 * np.sin(2.0 * np.pi * 440.0 * t),
            sub + kick + 0.14 * np.sin(2.0 * np.pi * 523.25 * t),
        ]
    ).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, subtype="PCM_24", format="WAV")
    return buf.getvalue()


class _FakeS3:
    def __init__(self, initial: dict[tuple[str, str], bytes] | None = None) -> None:
        self.objects: dict[tuple[str, str], bytes] = dict(initial or {})

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def upload_file(
        self,
        filename: str,
        bucket: str,
        key: str,
        ExtraArgs: dict[str, Any] | None = None,
    ) -> None:
        _ = ExtraArgs
        self.objects[(bucket, key)] = Path(filename).read_bytes()


def test_modal_worker_real_checkpoints_strict_neural_mode_and_warmup_inventory(
    tmp_path: Path,
) -> None:
    """Verify real checkpoint constants, strict_neural raising cleanly, and warmup_model_weights."""
    src_text = (REPO_ROOT / "packages" / "workers" / "modal_worker.py").read_text(encoding="utf-8")
    assert MODAL_ROFORMER_VOCAL_CKPT == "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    assert MODAL_HTDEMUCS_FT_CKPT == "htdemucs_ft.yaml"
    assert MODAL_ACE_STEP_XL_TURBO_REPO == "ACE-Music/acestep-v15-xl-turbo"
    assert MODAL_ACE_MUSIC_FLASH_REPO == "ACE-Music/ACE-Music-V1-Flash"
    assert MODAL_WARMUP_FUNCTION_NAME == "warmup_model_weights"
    assert "model_bs_roformer_ep_317_sdr_12.9755.ckpt" in src_text
    assert "htdemucs_ft.yaml" in src_text
    assert "ACE-Music/acestep-v15-xl-turbo" in src_text
    assert "warmup_model_weights" in src_text
    assert any(p.startswith("audio-separator[gpu]") for p in MODAL_SURGERY_PIP_PACKAGES)
    assert any(p.startswith("onnxruntime-gpu") for p in MODAL_SURGERY_PIP_PACKAGES)
    assert any(p.startswith("torch") for p in MODAL_SURGERY_PIP_PACKAGES)
    assert modal_worker_module.warmup_model_weights is not None

    wav_bytes = _make_wav_bytes(duration_sec=2.0)
    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-p5",
        "access_key_id": "key-p5",
        "secret_access_key": "secret-p5",
    }
    fake_s3 = _FakeS3({("audio-swarm-p5", "staging/p5/src.wav"): wav_bytes})

    # 1. strict_neural=True (default) MUST raise StrictNeuralExecutionError on missing RoFormer
    with pytest.raises(
        modal_worker_module.StrictNeuralExecutionError, match="Warmup Modal Model Weights"
    ):
        execute_modal_stem_separation(
            b2_source_key="staging/p5/src.wav",
            b2_output_prefix="stems/p5/strict",
            separation_mode="four_stem",
            b2_config=b2_cfg,
            cache_dir=tmp_path / "empty_cache",
            s3_client=fake_s3,
        )

    # 2. strict_neural=True (default) MUST raise StrictNeuralExecutionError on missing synth cache
    req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        duration_sec=2.0,
        stage="drop_preview_16bar",
    )
    with pytest.raises(
        modal_worker_module.StrictNeuralExecutionError, match="acestep-v15-xl-turbo"
    ):
        execute_modal_synthesis(
            req.model_dump(mode="json"),
            b2_source_key="staging/p5/src.wav",
            b2_output_key="synth/p5/strict.wav",
            b2_config=b2_cfg,
            conditioning={"bpm": 132.0},
            engine="ace_step_15_xl",
            remix_strength=0.80,
            lora_adapter_name="dark_ukg",
            lora_scale=0.70,
            cache_dir=tmp_path / "empty_cache",
            s3_client=fake_s3,
        )

    # 3. strict_neural=False reports honest is_fallback=True + fallback_reason + remix/lora meta
    fb_meta = execute_modal_synthesis(
        req.model_dump(mode="json"),
        b2_source_key="staging/p5/src.wav",
        b2_output_key="synth/p5/fallback.wav",
        b2_config=b2_cfg,
        conditioning={"bpm": 132.0},
        engine="ace_step_15_xl",
        strict_neural=False,
        remix_strength=0.80,
        lora_adapter_name="dark_ukg",
        lora_scale=0.70,
        cache_dir=tmp_path / "empty_cache",
        s3_client=fake_s3,
    )
    assert fb_meta["is_fallback"] is True
    assert fb_meta["fallback_reason"] is not None
    assert fb_meta["remix_strength"] == pytest.approx(0.80)
    assert fb_meta["lora_adapter_name"] == "dark_ukg"
    assert fb_meta["lora_scale"] == pytest.approx(0.70)

    # 4. execute_modal_warmup_weights downloads checkpoints, commits volume, and lists LoRAs
    cache_root = tmp_path / "models_cache"
    loras_dir = cache_root / "loras"
    loras_dir.mkdir(parents=True, exist_ok=True)
    (loras_dir / "dark_ukg_signature.safetensors").write_bytes(b"0" * 2048)

    commit_calls = 0

    class _SpyVol:
        def commit(self) -> None:
            nonlocal commit_calls
            commit_calls += 1

    def _fake_hf_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "model.safetensors").write_bytes(f"weights:{repo_id}".encode())

    def _fake_rof_load(model_dir: Path, ckpt: str) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / ckpt).write_bytes(b"ckpt-bytes")

    inv = execute_modal_warmup_weights(
        target="all_core",
        cache_dir=cache_root,
        volume=_SpyVol(),
        hf_downloader=_fake_hf_dl,
        roformer_loader=_fake_rof_load,
    )
    assert commit_calls == 1
    assert inv["volume_committed"] is True
    assert inv["last_warmup_target"] == "all_core"
    assert inv["models"]["roformer"]["cached"] is True
    assert inv["models"]["ace_step_xl_turbo"]["cached"] is True
    assert inv["models"]["ace_music_v1_flash"]["cached"] is True
    assert inv["models"]["mrt3"]["cached"] is True
    assert len(inv["loras"]) == 1
    assert inv["loras"][0]["name"] == "dark_ukg_signature"

    # Inventory helper works cleanly on an empty path too
    empty_inv = inspect_model_cache_inventory(tmp_path / "missing_cache")
    assert empty_inv["models"]["roformer"]["cached"] is False
    assert empty_inv["loras"] == []


def test_cloudflare_r2_drop_in_override_and_free_tier_telemetry() -> None:
    """Verify optional Cloudflare R2 env vars override Backblaze B2 cleanly & zero egress warn."""
    r2_env = {
        "GDRIVE_CLIENT_ID": "cid",
        "GDRIVE_CLIENT_SECRET": "csec",
        "GDRIVE_REFRESH_TOKEN": "rtok",
        "NEON_DATABASE_URL": "postgresql://u:p@ep.neon.tech/db",
        "R2_ENDPOINT_URL": "https://acct123.r2.cloudflarestorage.com",
        "R2_ACCESS_KEY_ID": "r2-key-id",
        "R2_SECRET_ACCESS_KEY": "r2-secret-key",
        "R2_BUCKET_NAME": "audio-swarm-r2",
    }
    cfg = B2Config.from_env(r2_env)
    assert cfg.provider == "cloudflare_r2"
    assert cfg.bucket_name == "audio-swarm-r2"
    assert cfg.region_name == "auto"
    assert "r2-secret-key" not in repr(cfg)

    readiness = inspect_live_readiness(r2_env)
    assert readiness.b2_ready is True
    assert readiness.core_live_ready is True
    assert readiness.staging_provider == "cloudflare_r2"

    # MTD free-tier aggregation checks B2 3x egress warning vs Cloudflare R2 ($0 egress)
    runs = [
        {
            "updated_utc": "2026-12-16T01:00:00Z",
            "compute_tier": "modal_l4",
            "estimated_cost_usd": 0.0,
            "neural_synthesis": {"status": "completed", "elapsed_sec": 180.0},
            "b2_egress_guard": {
                "staged_mb_this_run": 10.0,
                "egress_mb_this_run": 32.0,
                "status": "warn",
            },
        },
        {
            "updated_utc": "2026-11-28T01:00:00Z",  # Prior month — excluded from Dec MTD
            "compute_tier": "modal_l4",
            "estimated_cost_usd": 5.0,
            "b2_egress_guard": {"staged_mb_this_run": 99.0, "egress_mb_this_run": 99.0},
        },
    ]
    b2_mtd = compute_free_tier_telemetry(
        runs, staging_provider="backblaze_b2", reference_utc="2026-12-17T04:00:00Z"
    )
    assert b2_mtd["github_actions_runs_mtd"] == 1
    assert b2_mtd["modal_soft_cap_usd"] == 28.0
    assert b2_mtd["modal_est_spend_usd"] > 0.0
    assert b2_mtd["b2_staged_mb_mtd"] == pytest.approx(10.0)
    assert b2_mtd["b2_egress_warning"] is True
    assert b2_mtd["staging_provider"] == "backblaze_b2"

    r2_mtd = compute_free_tier_telemetry(
        runs, staging_provider="cloudflare_r2", reference_utc="2026-12-17T04:00:00Z"
    )
    assert r2_mtd["b2_egress_warning"] is False
    assert r2_mtd["staging_provider"] == "cloudflare_r2"


def test_pass5_workflows_notebook_and_studio_html_guardrails() -> None:
    """Verify warmup_modal_weights.yml, swarm_dispatch.yml, Kaggle LoRA ipynb & docs/index.html."""
    # 1. warmup_modal_weights.yml
    warmup_wf_path = REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml"
    assert warmup_wf_path.is_file()
    warmup_raw = warmup_wf_path.read_text(encoding="utf-8")
    warmup_parsed = yaml.safe_load(warmup_raw)
    warmup_triggers = warmup_parsed.get("on", warmup_parsed.get(True, {}))
    assert list(warmup_triggers.keys()) == ["workflow_dispatch"]
    assert "schedule" not in warmup_triggers
    target_cfg = warmup_triggers["workflow_dispatch"]["inputs"]["target"]
    assert target_cfg["default"] == "roformer"
    assert target_cfg["options"] == [
        "roformer",
        "subroformer",
        "stem_fission",
        "ace_step_xl_turbo",
        "ace_step_xl_sft",
        "scragvae",
        "humaneness_jukebox_12",
        "ace_music_v1_flash",
        "mrt3",
        "sheetsage2",
        "clap2_l",
        "laion_497_aesthetics",
        "universr_48k",
        "dettato_midi",
        "lavasr_v2",
        "all_core",
    ]
    warmup_job = warmup_parsed["jobs"]["warmup-modal-weights"]
    assert warmup_job["runs-on"] == "ubuntu-24.04"
    for step in warmup_job["steps"]:
        assert "${{" not in step.get("run", "")
    invoke_step = next(s for s in warmup_job["steps"] if "warmup_model_weights" in s["name"])
    assert invoke_step["env"]["MODAL_TOKEN_ID"] == "${{ secrets.MODAL_TOKEN_ID }}"
    assert invoke_step["env"]["MODAL_TOKEN_SECRET"] == "${{ secrets.MODAL_TOKEN_SECRET }}"
    assert invoke_step["env"]["HF_TOKEN"] == "${{ secrets.HF_TOKEN }}"
    assert "docs/model_cache_status.json" in warmup_raw
    assert "[skip ci]" in warmup_raw

    # 2. swarm_dispatch.yml Pass 5 inputs & env quoting
    dispatch_wf_path = REPO_ROOT / ".github" / "workflows" / "swarm_dispatch.yml"
    dispatch_parsed = yaml.safe_load(dispatch_wf_path.read_text(encoding="utf-8"))
    dispatch_triggers = dispatch_parsed.get("on", dispatch_parsed.get(True, {}))
    assert "schedule" not in dispatch_triggers
    wf_inputs = dispatch_triggers["workflow_dispatch"]["inputs"]
    assert len(wf_inputs) <= 25
    assert wf_inputs["strict_neural"]["default"] is True
    assert wf_inputs["remix_strength"]["default"] == "0.65"
    assert wf_inputs["extra_options_json"]["default"] == "{}"
    steps = dispatch_parsed["jobs"]["run-swarm-orchestrator"]["steps"]
    for step in steps:
        assert "${{" not in step.get("run", "")
    cli_step = next(s for s in steps if "orchestrator CLI" in s.get("name", ""))
    assert "SWARM_LORA_ADAPTER_NAME" in cli_step["env"]
    assert "SWARM_LORA_SCALE" in cli_step["env"]
    assert "SWARM_BATCH_ID" in cli_step["env"]
    assert "SWARM_EXTRA_OPTIONS_JSON" in cli_step["env"]
    for flag in (
        '--strict-neural "$SWARM_STRICT_NEURAL"',
        '--remix-strength "$SWARM_REMIX_STRENGTH"',
        '--lora-adapter-name "$SWARM_LORA_ADAPTER_NAME"',
        '--lora-scale "$SWARM_LORA_SCALE"',
        '--batch-id "$SWARM_BATCH_ID"',
        '--extra-options-json "$SWARM_EXTRA_OPTIONS_JSON"',
    ):
        assert flag in cli_step["run"]

    # 3. Kaggle T4x2 LoRA Trainer Notebook valid nbformat JSON & zero secrets
    nb_path = REPO_ROOT / "notebooks" / "train_ace_step_lora_kaggle.ipynb"
    assert nb_path.is_file()
    assert (REPO_ROOT / "notebooks" / "README.md").is_file()
    nb_raw = nb_path.read_text(encoding="utf-8")
    nb_doc = json.loads(nb_raw)
    assert nb_doc["nbformat"] == 4
    code_cells = [c for c in nb_doc["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4
    joined_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    assert "ACE-Music/acestep-v15-xl-turbo" in joined_code
    assert "LoraConfig" in joined_code
    assert "modal" in joined_code and "volume" in joined_code and "put" in joined_code
    assert "UserSecretsClient" in joined_code
    for forbidden_secret in ("ghp_", "github_pat_", "ak-", "as-", "aizasy", "sk-"):
        assert forbidden_secret not in nb_raw.lower()

    # 4. docs/index.html Pass 5 controls, nested client_payload.job, zero forbidden APIs
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    lower = html.lower()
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
        assert forbidden not in lower

    dispatch_match = re.search(
        r"event_type:\s*\"new_track_ingest\"\s*,\s*client_payload:\s*\{(?P<keys>[^}]*)\}",
        html,
        flags=re.DOTALL,
    )
    assert dispatch_match is not None
    top_keys = [
        tok.strip().split(":", 1)[0].strip().strip("\"'")
        for tok in dispatch_match.group("keys").split(",")
        if tok.strip()
    ]
    assert top_keys == ["job"]
    assert len(top_keys) <= 10

    for expected_token in (
        "strict_neural",
        "remix_strength",
        "lora_adapter_name",
        "lora_scale",
        "batch_id",
        "Batch Queue",
        "docs/model_cache_status.json",
        "REAL NEURAL RENDER",
        "WARNING: DSP FALLBACK (RUN WARMUP)",
        "Free-Tier Telemetry Gauge",
        "notebooks/train_ace_step_lora_kaggle.ipynb",
        "warmup_modal_weights.yml",
    ):
        assert expected_token in html, (
            f"Missing Pass 5 UI token '{expected_token}' in docs/index.html"
        )


def test_runner_strict_neural_enforcement_and_pass5_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runner enforces strict_neural=True loudly and emits neural_execution + free_tier."""
    wav_bytes = _make_wav_bytes(duration_sec=3.0)

    def drive_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(200, json={"files": [{"id": "r5", "name": "Audio-swarm"}]})
            if "'r5' in parents" in q and "folder" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "in5", "name": "Input"},
                            {"id": "out5", "name": "Output"},
                        ]
                    },
                )
            if "'in5' in parents" in q:
                return httpx.Response(
                    200,
                    json={"files": [{"id": "f5", "name": "club.wav", "mimeType": "audio/wav"}]},
                )
        if request.method == "GET" and request.url.path.endswith("/files/f5"):
            return httpx.Response(200, content=wav_bytes)
        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "id": "out-f5",
                    "name": "club_uk_garage_master.aiff",
                    "mimeType": "audio/aiff",
                    "size": str(len(request.content)),
                    "webViewLink": "https://drive.google.com/file/d/out-f5/view",
                },
            )
        return httpx.Response(404)

    creds = MagicMock(spec=Credentials)
    creds.valid = True
    creds.expired = False
    creds.token = "tok-p5"
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )
    fake_s3 = _FakeS3()
    r2_cfg = B2Config.from_env(
        {
            "R2_ENDPOINT_URL": "https://acct.r2.cloudflarestorage.com",
            "R2_ACCESS_KEY_ID": "r2-id",
            "R2_SECRET_ACCESS_KEY": "r2-secret",
            "R2_BUCKET_NAME": "audio-swarm-r2",
        }
    )
    b2_client = B2StagingClient(r2_cfg, s3_client=fake_s3)

    class _MiniNeonPool:
        def __init__(self) -> None:
            self.tickets: dict[UUID, dict[str, Any]] = {}

        @contextmanager
        def connection(self) -> Iterator[Any]:
            pool = self

            class _Cur:
                def __init__(self) -> None:
                    self._rows: list[Any] = []

                def execute(self, sql: str, params: Any = None) -> None:
                    norm = " ".join(sql.split()).upper()
                    if norm.startswith("INSERT INTO JOB_TICKETS"):
                        rec = {
                            "job_id": params[0],
                            "track_id": params[1],
                            "status": params[2],
                            "compute_tier": params[3],
                            "lease_owner": params[4],
                            "lease_expires_at": params[5],
                            "retry_count": params[6],
                            "estimated_cost_usd": params[7],
                            "output_artifacts": params[8].obj,
                        }
                        pool.tickets[params[0]] = rec
                        self._rows = [dict(rec)]
                    elif "SET LEASE_OWNER = %S" in norm:
                        rec = pool.tickets[params[2]]
                        rec["lease_owner"] = params[0]
                        self._rows = [dict(rec)]
                    elif "SET LEASE_OWNER = NULL" in norm:
                        pool.tickets[params[0]]["lease_owner"] = None
                        self._rows = [(params[0],)]
                    elif norm.startswith("INSERT INTO GENRE_RECIPES"):
                        self._rows = [
                            {
                                "recipe_id": params[0],
                                "genre": params[1],
                                "source_url": params[2],
                                "bpm_min": params[3],
                                "bpm_max": params[4],
                                "swing_pct_min": params[5],
                                "swing_pct_max": params[6],
                                "target_lufs": params[7],
                                "drum_pattern_notes": params[8],
                                "bass_synth_patch": params[9].obj,
                                "mixing_chain": params[10].obj,
                                "arrangement_bars": params[11].obj,
                                "embedding": params[12],
                            }
                        ]
                    elif norm.startswith("INSERT INTO CRITIC_REWARDS"):
                        self._rows = [{"reward_id": params[0]}]
                    else:
                        self._rows = []

                def fetchone(self) -> Any:
                    return self._rows[0] if self._rows else None

                def fetchall(self) -> list[Any]:
                    return list(self._rows)

                def __enter__(self) -> _Cur:
                    return self

                def __exit__(self, *_args: object) -> None:
                    return None

            class _Conn:
                def cursor(self) -> _Cur:
                    return _Cur()

                def commit(self) -> None:
                    return None

            yield _Conn()

    store = HiveMindStore(pool=_MiniNeonPool())

    # 1. strict_neural=True fails loudly when Modal weights are missing
    s_strict = tmp_path / "SUMMARY_strict.md"
    l_strict = tmp_path / "docs" / "latest_strict.json"
    h_strict = tmp_path / "docs" / "history_strict.json"

    def _strict_modal_invoker(**kwargs: Any) -> dict[str, Any]:
        return execute_modal_synthesis(
            kwargs["synthesis_request"],
            b2_source_key=kwargs["b2_source_key"],
            b2_output_key=kwargs["b2_output_key"],
            b2_config=kwargs["b2_config"],
            conditioning=kwargs["conditioning"],
            engine=kwargs.get("engine"),
            strict_neural=bool(kwargs.get("strict_neural", True)),
            remix_strength=float(kwargs.get("remix_strength", 0.65)),
            lora_adapter_name=str(kwargs.get("lora_adapter_name", "")),
            lora_scale=float(kwargs.get("lora_scale", 0.75)),
            cache_dir=tmp_path / "empty_cache",
            s3_client=fake_s3,
        )

    with pytest.raises(
        modal_worker_module.StrictNeuralExecutionError, match="Warmup Modal Model Weights"
    ):
        run_cli_orchestration(
            filename="club.wav",
            genre="uk_garage",
            rights_confirmed=True,
            private_unreleased=True,
            engine="ace_step_15_xl",
            strict_neural=True,
            remix_strength=0.75,
            lora_adapter_name="dark_ukg",
            lora_scale=0.80,
            batch_id="batch-20261217",
            summary_path=s_strict,
            latest_status_path=l_strict,
            run_history_path=h_strict,
            drive_client=drive_client,
            b2_client=b2_client,
            hive_mind_store=store,
            modal_synth_invoker=_strict_modal_invoker,
            scratch_base_dir=tmp_path / "scratch_strict",
        )

    strict_doc = json.loads(l_strict.read_text(encoding="utf-8"))
    assert strict_doc["status"] == "failed"
    assert strict_doc["neural_execution"]["mode"] == "fallback"
    assert strict_doc["neural_execution"]["is_fallback"] is True
    assert strict_doc["neural_execution"]["remix_strength"] == pytest.approx(0.75)
    assert strict_doc["neural_execution"]["lora_adapter_name"] == "dark_ukg"
    assert strict_doc["batch_id"] == "batch-20261217"
    assert strict_doc["free_tier_telemetry"]["staging_provider"] == "cloudflare_r2"
    assert strict_doc["free_tier_telemetry"]["b2_egress_warning"] is False

    # 2. Offline CLI passes Pass 5 flags cleanly and writes free_tier_telemetry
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

    cli_summary = tmp_path / "SUMMARY_p5_cli.md"
    cli_latest = tmp_path / "docs_p5" / "latest_status.json"
    cli_hist = tmp_path / "docs_p5" / "run_history.json"
    rc = runner_main(
        [
            "--filename",
            "offline_p5.wav",
            "--genre",
            "speed_garage",
            "--rights-confirmed",
            "true",
            "--private-unreleased",
            "true",
            "--strict-neural",
            "true",
            "--remix-strength",
            "0.80",
            "--lora-adapter-name",
            "dark_ukg",
            "--lora-scale",
            "0.70",
            "--batch-id",
            "batch-cli-01",
            "--summary-path",
            str(cli_summary),
            "--latest-status-path",
            str(cli_latest),
            "--run-history-path",
            str(cli_hist),
        ]
    )
    assert rc == 0
    cli_doc = json.loads(cli_latest.read_text(encoding="utf-8"))
    assert cli_doc["batch_id"] == "batch-cli-01"
    assert cli_doc["neural_execution"]["mode"] == "dsp_only"
    assert cli_doc["neural_execution"]["remix_strength"] == pytest.approx(0.80)
    assert cli_doc["neural_execution"]["lora_adapter_name"] == "dark_ukg"
    assert cli_doc["free_tier_telemetry"]["modal_soft_cap_usd"] == 28.0
    assert cli_doc["free_tier_telemetry"]["github_actions_runs_mtd"] >= 1
