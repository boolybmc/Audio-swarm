"""Deterministic offline unit tests for `packages/workers` ($0 cloud GPU guardrails)."""

from __future__ import annotations

import ast
import importlib
import io
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]

import packages.workers.modal_worker as modal_worker_module
from packages.contracts import JobTicket, SynthesisRequest, TrackManifest
from packages.workers import (
    MODAL_APP_NAME,
    MODAL_MODELS_CACHE_MOUNT,
    MODAL_MODELS_VOLUME_NAME,
    MODAL_SYNTH_FUNCTION_NAME,
    ColabPolicyViolationError,
    HFZeroGPUClient,
    KaggleBatchSpec,
    KagglePolicyViolationError,
    ModalPolicyViolationError,
    ModalWorkerConfig,
    ZeroGPUPolicyViolationError,
    build_kernel_metadata,
    build_manual_colab_bundle,
    build_modal_deploy_spec,
    build_modal_function_kwargs,
    execute_modal_synthesis,
    validate_modal_config,
    write_kaggle_bundle,
)


def test_modal_worker_enforces_zero_dollar_policy_guardrails() -> None:
    kwargs = build_modal_function_kwargs()
    assert kwargs["gpu"] == "L4"
    assert kwargs["scaledown_window"] == 15
    assert kwargs["max_containers"] == 2
    assert "/models_cache" in kwargs["volumes"]

    fallback_kwargs = build_modal_function_kwargs(use_fallback_gpu=True)
    assert fallback_kwargs["gpu"] == "A10G"

    with pytest.raises(ModalPolicyViolationError, match="region pinning"):
        validate_modal_config(ModalWorkerConfig(region="us-east-1"))

    with pytest.raises(ModalPolicyViolationError, match="Shared Endpoints"):
        validate_modal_config(ModalWorkerConfig(shared_endpoint=True))

    with pytest.raises(ModalPolicyViolationError, match="Sandboxes"):
        validate_modal_config(ModalWorkerConfig(use_sandbox=True))

    with pytest.raises(ModalPolicyViolationError, match="scaledown_window_sec"):
        validate_modal_config(ModalWorkerConfig(scaledown_window_sec=60))

    with pytest.raises(ModalPolicyViolationError, match="soft cap"):
        validate_modal_config(ModalWorkerConfig(monthly_spend_usd=28.50))


def test_modal_deployable_app_imports_cleanly_without_creds_and_executes_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    reloaded = importlib.reload(modal_worker_module)
    assert reloaded.MODAL_APP_NAME == "audio-swarm-synth"
    assert reloaded.MODAL_SYNTH_FUNCTION_NAME == "synthesize_remix"
    assert reloaded.MODAL_MODELS_VOLUME_NAME == "audio-swarm-models-cache"
    assert reloaded.MODAL_MODELS_CACHE_MOUNT == "/models_cache"
    assert reloaded.MODAL_DEFAULT_TIMEOUT_SEC == 600
    assert reloaded.MODAL_STARTUP_TIMEOUT_SEC == 300

    spec = build_modal_deploy_spec()
    assert spec["app_name"] == MODAL_APP_NAME
    assert spec["function_name"] == MODAL_SYNTH_FUNCTION_NAME
    assert spec["default_gpu"] == "L4"
    assert spec["fallback_gpu"] == "A10G"
    assert spec["gpu_preference"] == ["L4", "A10G"]
    assert spec["scaledown_window"] == 15
    assert spec["max_containers"] == 2
    assert spec["volume_name"] == MODAL_MODELS_VOLUME_NAME
    assert spec["volume_mount"] == MODAL_MODELS_CACHE_MOUNT
    assert spec["volume_version"] == 2
    assert spec["timeout"] == 600
    assert spec["startup_timeout"] == 300
    assert spec["region"] is None
    assert spec["shared_endpoint"] is False
    assert spec["use_sandbox"] is False

    # Verify deployable Modal objects construct cleanly without credentials when SDK is installed
    if reloaded.modal is not None:
        assert reloaded.app is not None
        assert reloaded.app.name == "audio-swarm-synth"
        assert reloaded.models_volume is not None
        assert reloaded.synthesize_remix is not None

    # Verify guarded import path when `modal` SDK is absent in minimal CPU envs
    monkeypatch.setattr(reloaded, "modal", None)
    assert reloaded._build_modal_runtime_objects() == (None, None, None)

    # Restore reloaded module state
    importlib.reload(modal_worker_module)

    # Verify offline B2 -> DSP warmup conditioning -> B2 synthesis execution
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    stereo = np.column_stack(
        [
            0.3 * np.sin(2.0 * np.pi * 55.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t),
            0.3 * np.sin(2.0 * np.pi * 55.0 * t) + 0.15 * np.sin(2.0 * np.pi * 523.25 * t),
        ]
    ).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, subtype="PCM_24", format="WAV")

    class _FakeS3:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {
                ("audio-swarm-test", "staging/job1/source.wav"): buf.getvalue()
            }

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

    fake_s3 = _FakeS3()
    req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        duration_sec=2.0,
        stage="drop_preview_16bar",
    )
    meta = execute_modal_synthesis(
        req.model_dump(mode="json"),
        b2_source_key="staging/job1/source.wav",
        b2_output_key="synth/job1/remix.wav",
        b2_config={
            "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
            "bucket_name": "audio-swarm-test",
            "access_key_id": "test-key",
            "secret_access_key": "test-secret",
        },
        conditioning={"bpm": 132.0, "swing_ratio_pct": 60.0},
        strict_neural=False,
        s3_client=fake_s3,
    )
    assert meta["engine_used"] == "ace_step_15_xl_sft"
    assert meta["b2_output_key"] == "synth/job1/remix.wav"
    assert meta["model_mode"] == "dsp_club_conditioning_warmup_fallback"
    assert meta["is_fallback"] is True
    assert meta["cache_mount"] == "/models_cache"
    assert meta["duration_sec"] == pytest.approx(2.0, abs=0.05)
    assert ("audio-swarm-test", "synth/job1/remix.wav") in fake_s3.objects


def test_kaggle_batch_metadata_and_policy_guardrails(tmp_path: Path) -> None:
    spec = KaggleBatchSpec(
        kernel_slug="boolybmc/audio-swarm-ukg-batch",
        title="Audio Swarm UKG Batch",
        session_seconds=3600,
        remaining_weekly_hours=12.5,
    )
    meta = build_kernel_metadata(spec)
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_gpu"] == "true"

    meta_path = write_kaggle_bundle(spec, tmp_path / "kaggle", job_payload={"job_id": "job-1"})
    assert meta_path.is_file()
    assert (tmp_path / "kaggle" / "run_batch.py").is_file()
    assert json.loads(meta_path.read_text(encoding="utf-8"))["id"] == spec.kernel_slug

    with pytest.raises(KagglePolicyViolationError, match="SSH and tunnels"):
        build_kernel_metadata(
            KaggleBatchSpec(
                kernel_slug="boolybmc/bad-ssh",
                title="Bad SSH",
                enable_ssh_or_tunnels=True,
            )
        )

    with pytest.raises(KagglePolicyViolationError, match="session_seconds"):
        build_kernel_metadata(
            KaggleBatchSpec(
                kernel_slug="boolybmc/too-long",
                title="Too Long",
                session_seconds=9000,
            )
        )

    with pytest.raises(KagglePolicyViolationError, match="remaining_weekly_hours"):
        build_kernel_metadata(
            KaggleBatchSpec(
                kernel_slug="boolybmc/low-quota",
                title="Low Quota",
                remaining_weekly_hours=0.5,
            )
        )


def test_hf_zerogpu_enforces_drop_preview_and_daily_minute_cap() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stage"] == "drop_preview_16bar"
        return httpx.Response(200, json={"status": "ok", "audio_url": "https://hf.co/out.wav"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = HFZeroGPUClient(
        "https://huggingface.co/spaces/audio-swarm/preview",
        used_daily_minutes=4.0,
        http_client=http_client,
    )

    drop_req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        duration_sec=29.0,
        stage="drop_preview_16bar",
    )
    res = client.run_drop_preview(drop_req, text_prompt="UKG 2-step drop", estimated_minutes=0.75)
    assert res["status"] == "ok"
    assert client.used_daily_minutes == pytest.approx(4.75)
    assert client.remaining_minutes == pytest.approx(0.25)

    # Next call exceeds 5.0 min/day cap
    with pytest.raises(ZeroGPUPolicyViolationError, match="daily budget exceeded"):
        client.run_drop_preview(drop_req, text_prompt="UKG 2-step drop", estimated_minutes=0.5)

    # Full render rejected on ZeroGPU
    full_req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        duration_sec=180.0,
        stage="full_render",
    )
    with pytest.raises(ZeroGPUPolicyViolationError, match="drop_preview_16bar"):
        client.run_drop_preview(full_req, text_prompt="Full render", estimated_minutes=0.1)


def test_manual_colab_bundle_sets_pending_status_and_blocks_headless(tmp_path: Path) -> None:
    track_id = uuid4()
    manifest = TrackManifest(
        track_id=track_id,
        source_drive_file_id="drive-9",
        source_sha256="b" * 64,
        original_filename="speed_garage_vip.wav",
        staging_b2_key="staging/speed_garage_vip.wav",
        duration_sec=210.0,
        rights_attestation_confirmed=True,
        target_genre="speed_garage",
    )
    ticket = JobTicket(
        job_id=uuid4(),
        track_id=track_id,
        status="queued",
        compute_tier="modal_l4",
    )

    bundle = build_manual_colab_bundle(ticket, manifest, tmp_path / "colab")
    assert bundle.updated_ticket.status == "pending_manual_colab"
    assert bundle.updated_ticket.compute_tier == "manual_colab"
    assert bundle.notebook_path.is_file()

    nb_text = bundle.notebook_path.read_text(encoding="utf-8")
    assert "runtime.unassign()" in nb_text

    with pytest.raises(ColabPolicyViolationError, match="Headless Colab automation"):
        build_manual_colab_bundle(ticket, manifest, tmp_path / "colab", headless_automation=True)

    with pytest.raises(ColabPolicyViolationError, match="auto_unassign_on_finish"):
        build_manual_colab_bundle(
            ticket,
            manifest,
            tmp_path / "colab",
            auto_unassign_on_finish=False,
        )


def test_b2_staging_import_does_not_eagerly_import_drive_client_or_httpx() -> None:
    """Importing `b2_staging` must NOT eagerly import `drive_client`, `httpx`, or Google auth."""
    repo_root = Path(__file__).resolve().parents[2]
    probe_code = """
import sys

# Block httpx and google auth packages completely to simulate a minimal container
sys.modules["httpx"] = None
sys.modules["google"] = None
sys.modules["google.auth"] = None
sys.modules["google_auth_oauthlib"] = None

from packages.mcp_gdrive_byos.b2_staging import B2Config, B2StagingClient
from packages.mcp_gdrive_byos import B2Config as LazyB2Config, ScratchWorkspace

assert B2Config is LazyB2Config
assert B2StagingClient is not None
assert ScratchWorkspace is not None
assert "packages.mcp_gdrive_byos.drive_client" not in sys.modules
assert "packages.mcp_gdrive_byos.server" not in sys.modules
print("OK_LAZY_B2_IMPORT")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "OK_LAZY_B2_IMPORT" in proc.stdout

    # Backwards-compatible lazy exports and unknown-attribute error on package root
    import packages.mcp_gdrive_byos as gdrive_pkg

    assert "GoogleDriveBYOSClient" in dir(gdrive_pkg)
    assert gdrive_pkg.B2Config.__name__ == "B2Config"
    assert gdrive_pkg.GoogleDriveBYOSClient.__name__ == "GoogleDriveBYOSClient"
    with pytest.raises(AttributeError, match="no attribute"):
        _ = gdrive_pkg.nonexistent_symbol_xyz  # type: ignore[attr-defined]


def _collect_top_level_imports_excluding_type_checking(file_path: Path) -> set[str]:
    """Parse runtime imports from a Python file, skipping `if TYPE_CHECKING:` blocks."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imports: set[str] = set()

    def _is_type_checking_guard(node: ast.If) -> bool:
        test = node.test
        return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )

    def _visit(statements: list[ast.stmt]) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.If) and _is_type_checking_guard(stmt):
                _visit(stmt.orelse)
                continue
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    imports.add(alias.name)
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.module:
                    imports.add(stmt.module)
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.stmt):
                        _visit([child])

    _visit(tree.body)
    return imports


def _resolve_local_module_file(repo_root: Path, module_name: str) -> Path | None:
    rel = Path(*module_name.split("."))
    pkg_init = repo_root / rel / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    mod_file = (repo_root / rel).with_suffix(".py")
    if mod_file.is_file():
        return mod_file
    return None


def test_modal_worker_image_installs_httpx_and_all_transitive_third_party_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit modal_worker.py image layers, caching order, local mounts, and transitive imports."""
    repo_root = Path(__file__).resolve().parents[2]
    recorded_ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _RecordingImage:
        def apt_install(self, *args: Any, **kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("apt_install", args, kwargs))
            return self

        def pip_install(self, *args: Any, **kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("pip_install", args, kwargs))
            return self

        def run_commands(self, *args: Any, **kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("run_commands", args, kwargs))
            return self

        def add_local_python_source(self, *args: Any, **kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("add_local_python_source", args, kwargs))
            return self

        def add_local_file(self, *args: Any, **kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("add_local_file", args, kwargs))
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("add_local_dir", args, kwargs))
            return self

    class _FakeImageClass:
        @staticmethod
        def debian_slim(**kwargs: Any) -> _RecordingImage:
            recorded_ops.append(("debian_slim", (), kwargs))
            return _RecordingImage()

    class _FakeVolumeClass:
        @staticmethod
        def from_name(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"args": args, "kwargs": kwargs}

    class _FakeModalSDK:
        Image = _FakeImageClass
        Volume = _FakeVolumeClass

        @staticmethod
        def App(name: str) -> dict[str, str]:
            return {"name": name}

    monkeypatch.setattr(modal_worker_module, "modal", _FakeModalSDK)
    _app, _vol, _img = modal_worker_module._build_modal_runtime_objects()

    pip_layers = [args for op, args, _ in recorded_ops if op == "pip_install"]
    assert len(pip_layers) >= 2, "Expected base PyTorch pip layer plus chained lightweight layer"

    # Base PyTorch pip layer must remain exact to preserve Modal's cached heavy image layer
    assert pip_layers[0] == (
        "boto3>=1.35",
        "numpy>=1.26",
        "scipy>=1.14",
        "soundfile>=0.12",
        "pydantic>=2.9",
        "pyyaml>=6.0",
        "torch>=2.4",
        "torchaudio>=2.4",
        "huggingface_hub>=0.26",
    )
    # Lightweight chained layer after PyTorch must include httpx
    extra_specs = [spec for layer in pip_layers[1:] for spec in layer]
    assert any(spec.lower().startswith("httpx") for spec in extra_specs)

    # Local python source mount for `packages` must come after all pip_install layers
    op_names = [op for op, _, _ in recorded_ops]
    last_pip_idx = max(i for i, name in enumerate(op_names) if name == "pip_install")
    mount_indices = [
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "add_local_python_source" and "packages" in args
    ]
    assert mount_indices, "Modal image must mount local python source 'packages'"
    assert mount_indices[0] > last_pip_idx
    config_mount_indices = [
        i
        for i, (op, _args, kwargs) in enumerate(recorded_ops)
        if op in ("add_local_dir", "add_local_file")
        and str(kwargs.get("remote_path", "")).startswith("/root/config")
    ]
    assert config_mount_indices, "Modal image must mount config/ at /root/config"
    assert config_mount_indices[0] > last_pip_idx

    # Normalize installed distribution names -> importable top-level package names
    dist_to_import = {"pyyaml": "yaml"}
    installed_imports: set[str] = {"modal"}  # pre-installed in Modal container runtime
    for layer in pip_layers:
        for spec in layer:
            dist_name = re.split(r"[<>=!~;\[\s]", str(spec).strip(), maxsplit=1)[0].lower()
            installed_imports.add(dist_to_import.get(dist_name, dist_name.replace("-", "_")))

    # Walk modal_worker.py and every transitive local import (including parent __init__.py files)
    visited_modules: set[str] = set()
    queue: list[str] = ["packages.workers.modal_worker"]
    third_party_imports: set[str] = set()

    while queue:
        mod_name = queue.pop(0)
        if mod_name in visited_modules:
            continue
        visited_modules.add(mod_name)

        # Importing a submodule executes all ancestor __init__.py files first
        parts = mod_name.split(".")
        for depth in range(1, len(parts)):
            parent_mod = ".".join(parts[:depth])
            if parent_mod not in visited_modules:
                queue.append(parent_mod)

        mod_file = _resolve_local_module_file(repo_root, mod_name)
        if mod_file is None:
            continue

        for imported in _collect_top_level_imports_excluding_type_checking(mod_file):
            top = imported.split(".", maxsplit=1)[0]
            if top == "packages":
                if imported not in visited_modules:
                    queue.append(imported)
            elif top not in sys.stdlib_module_names and top != "__future__":
                third_party_imports.add(top)

    missing = sorted(third_party_imports - installed_imports)
    assert not missing, (
        f"Modal container image is missing third-party imports required by modal_worker.py "
        f"or its transitive local imports: {missing}"
    )
    assert "httpx" in installed_imports
    assert "packages.mcp_gdrive_byos.drive_client" not in visited_modules


def test_modal_remote_invocation_enforces_bounded_timeout_and_cancels_stuck_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Modal remote calls must fail promptly on timeout without hanging ThreadPoolExecutor."""
    import modal

    from packages.orchestrator.runner import _invoke_modal_synthesize_remix

    cancel_called = threading.Event()
    unblock_worker = threading.Event()

    class _HungFunctionCall:
        def get(self, timeout: float | None = None) -> dict[str, Any]:
            _ = timeout
            unblock_worker.wait(timeout=5.0)
            raise TimeoutError("Modal container startup hung")

        def cancel(self, terminate_containers: bool = False) -> None:
            if terminate_containers:
                cancel_called.set()

    class _HungModalFn:
        def spawn(self, **_kwargs: Any) -> _HungFunctionCall:
            return _HungFunctionCall()

    monkeypatch.setattr(modal.Function, "from_name", staticmethod(lambda _a, _f: _HungModalFn()))

    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            _invoke_modal_synthesize_remix(
                synthesis_request={"engine": "ace_step_15_xl_sft"},
                b2_source_key="staging/job/src.wav",
                b2_output_key="synth/job/out.wav",
                b2_config={},
                conditioning={},
                timeout_sec=0.05,
            )
        elapsed = time.monotonic() - start
        assert elapsed < 1.0, f"Modal timeout hung for {elapsed:.2f}s"
        assert cancel_called.wait(timeout=1.0), "Expected stuck Modal FunctionCall to be cancelled"
    finally:
        unblock_worker.set()

    # Also verify a hung `.remote()`-only object times out promptly without blocking
    unblock_remote = threading.Event()

    class _HungRemoteOnlyFn:
        def remote(self, **_kwargs: Any) -> dict[str, Any]:
            unblock_remote.wait(timeout=5.0)
            return {}

    monkeypatch.setattr(
        modal.Function, "from_name", staticmethod(lambda _a, _f: _HungRemoteOnlyFn())
    )

    start_remote = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="timed out"):
            _invoke_modal_synthesize_remix(
                synthesis_request={"engine": "ace_step_15_xl_sft"},
                b2_source_key="staging/job/src.wav",
                b2_output_key="synth/job/out.wav",
                b2_config={},
                conditioning={},
                timeout_sec=0.05,
            )
        elapsed_remote = time.monotonic() - start_remote
        assert elapsed_remote < 1.0, f"Modal .remote() timeout hung for {elapsed_remote:.2f}s"
    finally:
        unblock_remote.set()


def test_modal_worker_timeouts_progress_markers_volume_commit_and_runner_default_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify Modal worker timeout=600, startup_timeout=300, progress logs, volume commit & 480s."""
    from packages.orchestrator import (
        DEFAULT_MODAL_REMOTE_TIMEOUT_SEC,
        MODAL_REMOTE_CALL_TIMEOUT_SEC,
        resolve_modal_remote_timeout_sec,
    )

    spec = build_modal_deploy_spec()
    assert spec["timeout"] == 600
    assert spec["startup_timeout"] == 300
    assert spec["scaledown_window"] == 15
    assert spec["max_containers"] == 2
    assert spec["volume_mount"] == "/models_cache"
    assert spec["volume_version"] == 2

    # Runner defaults to 480s remote Modal timeout and supports MODAL_REMOTE_TIMEOUT_SEC override
    monkeypatch.delenv("MODAL_REMOTE_TIMEOUT_SEC", raising=False)
    assert DEFAULT_MODAL_REMOTE_TIMEOUT_SEC == 480.0
    assert MODAL_REMOTE_CALL_TIMEOUT_SEC == 480.0
    assert resolve_modal_remote_timeout_sec({}) == 480.0
    assert resolve_modal_remote_timeout_sec({"MODAL_REMOTE_TIMEOUT_SEC": "360"}) == 360.0
    assert resolve_modal_remote_timeout_sec({"MODAL_REMOTE_TIMEOUT_SEC": "invalid"}) == 480.0

    # Verify volume.commit() is called when cache changes and skipped when unchanged
    commit_calls = 0

    class _SpyVolume:
        def commit(self) -> None:
            nonlocal commit_calls
            commit_calls += 1

    spy_vol = _SpyVolume()
    assert modal_worker_module._commit_volume_if_updated(spy_vol, (0, 0), (0, 0)) is False
    assert commit_calls == 0
    assert modal_worker_module._commit_volume_if_updated(spy_vol, (0, 0), (2, 1024)) is True
    assert commit_calls == 1

    # Verify timestamped progress markers during execute_modal_synthesis
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    stereo = np.column_stack([0.25 * np.sin(2.0 * np.pi * 60.0 * t)] * 2).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, subtype="PCM_24", format="WAV")

    class _FakeS3:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {
                ("audio-swarm-test", "staging/job2/src.wav"): buf.getvalue()
            }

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

    req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.6,
        duration_sec=1.0,
        stage="drop_preview_16bar",
    )
    meta = execute_modal_synthesis(
        req.model_dump(mode="json"),
        b2_source_key="staging/job2/src.wav",
        b2_output_key="synth/job2/out.wav",
        b2_config={
            "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
            "bucket_name": "audio-swarm-test",
            "access_key_id": "test-key",
            "secret_access_key": "test-secret",
        },
        conditioning={"bpm": 132.0, "swing_ratio_pct": 58.0},
        strict_neural=False,
        cache_dir=tmp_path / "empty_cache",
        s3_client=_FakeS3(),
        volume=spy_vol,
    )
    assert meta["volume_committed"] is False
    out = capsys.readouterr().out
    assert "[modal_worker:b2_download]" in out
    assert "[modal_worker:model_cache]" in out
    assert "[modal_worker:synthesis]" in out
    assert "[modal_worker:b2_upload]" in out
    assert "test-secret" not in out


def test_modal_worker_selectable_engines_and_bounded_cold_init_budget(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ace_music_v1_flash/ace_step_15_xl engine routing & bounded cold-weight init."""
    assert modal_worker_module.MODAL_COLD_WEIGHT_INIT_BUDGET_SEC == 90.0

    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    stereo = np.column_stack([0.25 * np.sin(2.0 * np.pi * 60.0 * t)] * 2).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, subtype="PCM_24", format="WAV")

    class _FakeS3:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {
                ("audio-swarm-test", "staging/job3/src.wav"): buf.getvalue()
            }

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

    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-test",
        "access_key_id": "test-key",
        "secret_access_key": "test-secret",
    }
    req = SynthesisRequest(
        engine="ace_step_15_xl_base",
        mode="cover",
        cover_strength=0.6,
        duration_sec=1.0,
        stage="drop_preview_16bar",
    )

    # 1. ace_music_v1_flash fast fallback when weights are not cached (strict_neural=False)
    meta_flash = execute_modal_synthesis(
        req.model_dump(mode="json"),
        b2_source_key="staging/job3/src.wav",
        b2_output_key="synth/job3/flash.wav",
        b2_config=b2_cfg,
        conditioning={"bpm": 132.0, "swing_ratio_pct": 58.0},
        engine="ace_music_v1_flash",
        strict_neural=False,
        cache_dir=tmp_path / "cache_flash",
        s3_client=_FakeS3(),
    )
    assert meta_flash["engine_used"] == "ace_music_v1_flash"
    assert meta_flash["model_mode"] == "dsp_ace_music_v1_flash_fallback"
    assert meta_flash["is_fallback"] is True
    assert str(meta_flash["fallback_reason"]).startswith("weights_not_cached:") or meta_flash[
        "fallback_reason"
    ] in ("cuda_unavailable", "torch_unavailable")
    assert meta_flash["elapsed_sec"] >= 0.0

    # 2. Simulated hung cold weight fetch is cut off at budget and completes cleanly via fallback
    release_hung = threading.Event()

    def _hung_weight_fetch() -> tuple[bool, str | None]:
        release_hung.wait(timeout=5.0)
        return True, None

    start = time.monotonic()
    try:
        meta_bounded = execute_modal_synthesis(
            req.model_dump(mode="json"),
            b2_source_key="staging/job3/src.wav",
            b2_output_key="synth/job3/xl.wav",
            b2_config=b2_cfg,
            conditioning={"bpm": 132.0, "swing_ratio_pct": 58.0},
            engine="ace_step_15_xl",
            strict_neural=False,
            cache_dir=tmp_path / "cache_xl",
            s3_client=_FakeS3(),
            weight_init_budget_sec=0.05,
            neural_runner=_hung_weight_fetch,
        )
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, f"Cold weight init guard hung for {elapsed:.2f}s"
    finally:
        release_hung.set()

    assert meta_bounded["engine_used"] == "ace_step_15_xl"
    assert meta_bounded["model_mode"] == "dsp_club_conditioning_warmup_fallback"
    assert meta_bounded["fallback_reason"] == "cold_init_budget_exceeded_0.05s"
    logs = capsys.readouterr().out
    assert "exceeded 0.05s budget" in logs

    # 3. ACE Music V1 Flash partial-song retake preserves audio before retake_at_sec and reports it
    sr_r = 48000
    t_r = np.arange(sr_r * 2, dtype=np.float64) / sr_r
    stereo_r = np.column_stack(
        [
            0.35 * np.sin(2.0 * np.pi * 60.0 * t_r) + 0.18 * np.sin(2.0 * np.pi * 440.0 * t_r),
            0.35 * np.sin(2.0 * np.pi * 60.0 * t_r) + 0.18 * np.sin(2.0 * np.pi * 523.25 * t_r),
        ]
    ).astype(np.float32)
    buf_r = io.BytesIO()
    sf.write(buf_r, stereo_r, sr_r, subtype="PCM_24", format="WAV")
    fake_s3_retake = _FakeS3()
    fake_s3_retake.objects[("audio-swarm-test", "staging/job3/retake_src.wav")] = buf_r.getvalue()
    req_retake = SynthesisRequest(
        engine="ace_step_15_xl_base",
        mode="cover",
        cover_strength=0.7,
        duration_sec=2.0,
        stage="full_render",
    )
    meta_retake = execute_modal_synthesis(
        req_retake.model_dump(mode="json"),
        b2_source_key="staging/job3/retake_src.wav",
        b2_output_key="synth/job3/retake_out.wav",
        b2_config=b2_cfg,
        conditioning={"bpm": 132.0, "swing_ratio_pct": 60.0},
        engine="ace_music_v1_flash",
        retake_at_sec=1.0,
        strict_neural=False,
        cache_dir=tmp_path / "cache_retake",
        s3_client=fake_s3_retake,
    )
    assert meta_retake["retake_at_sec"] == pytest.approx(1.0)
    out_bytes = fake_s3_retake.objects[("audio-swarm-test", "synth/job3/retake_out.wav")]
    out_audio, _ = sf.read(io.BytesIO(out_bytes), dtype="float64", always_2d=True)
    orig_audio, _ = sf.read(io.BytesIO(buf_r.getvalue()), dtype="float64", always_2d=True)
    # First 0.9s before retake_at_sec=1.0 must match original audio closely
    assert np.allclose(out_audio[: int(0.9 * sr_r)], orig_audio[: int(0.9 * sr_r)], atol=1e-3)
    # Region after 1.1s must be transformed (not identical to original)
    assert not np.allclose(out_audio[int(1.1 * sr_r) :], orig_audio[int(1.1 * sr_r) :], atol=1e-4)


def test_modal_worker_safe_config_path_resolution_from_shallow_container_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Modal workers never crash with IndexError when mounted at `/root/modal_worker.py`."""
    import packages.workers.colab_manual as colab_mod
    import packages.workers.hf_zerogpu as hf_mod
    import packages.workers.kaggle_batch as kaggle_mod

    # 1. Shallow container paths (len(parents) <= 2) must never raise IndexError
    shallow_root = modal_worker_module._resolve_config_path(
        "compute_policy.yaml",
        anchor_file="/root/modal_worker.py",
    )
    assert shallow_root == Path("/root/config/compute_policy.yaml")

    shallow_top = modal_worker_module._resolve_config_path(
        "compute_policy.yaml",
        anchor_file="/modal_worker.py",
    )
    assert shallow_top == Path("/root/config/compute_policy.yaml")

    # 2. Finds config/compute_policy.yaml next to anchor when present (e.g., /root/config/)
    fake_root = tmp_path / "container_root"
    (fake_root / "config").mkdir(parents=True)
    cfg_file = fake_root / "config" / "compute_policy.yaml"
    cfg_file.write_text("providers:\n  modal_starter:\n    default_gpu: L4\n", encoding="utf-8")
    found = modal_worker_module._resolve_config_path(
        "compute_policy.yaml",
        anchor_file=fake_root / "modal_worker.py",
    )
    assert found == cfg_file

    # 3. Missing config file inside container gracefully falls back to safe $0/month defaults
    missing_path = tmp_path / "nonexistent" / "compute_policy.yaml"
    monkeypatch.setattr(modal_worker_module, "DEFAULT_COMPUTE_POLICY_PATH", missing_path)
    monkeypatch.setattr(hf_mod, "DEFAULT_COMPUTE_POLICY_PATH", missing_path)
    monkeypatch.setattr(colab_mod, "DEFAULT_COMPUTE_POLICY_PATH", missing_path)
    monkeypatch.setattr(kaggle_mod, "DEFAULT_COMPUTE_POLICY_PATH", missing_path)

    modal_pol = modal_worker_module.load_modal_policy()
    assert modal_pol.default_gpu == "L4"
    assert modal_pol.scaledown_window_sec == 15
    assert modal_pol.max_concurrent_jobs == 2
    assert modal_pol.soft_cap_usd == 28.0
    assert hf_mod.load_hf_zerogpu_policy().daily_free_minutes == 5.0
    assert colab_mod.load_colab_policy().headless_automation is False
    assert kaggle_mod.load_kaggle_policy().max_session_seconds == 7200

    # 4. Static scan: zero unsafe `parents[2]` (or fixed `parents[N]`) indexing in packages/workers/
    workers_dir = Path(__file__).resolve().parents[2] / "packages" / "workers"
    for py_file in workers_dir.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "parents[2]" not in source, f"Found unsafe parents[2] in {py_file}"
        assert not re.search(r"parents\[\d+\]", source), (
            f"Found unsafe fixed parents[N] indexing in {py_file}"
        )


def test_modal_audio_surgery_isolated_image_snapshots_and_offline_exec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Pass 4 surgery_image isolation, memory snapshots, RoFormer & Stable Audio Inpaint."""
    import zipfile

    spec = modal_worker_module.build_modal_surgery_deploy_spec()
    assert spec["app_name"] == MODAL_APP_NAME
    assert spec["roformer_function_name"] == "separate_stems_roformer"
    assert spec["inpaint_function_name"] == "inpaint_stable_audio"
    assert spec["gpu"] == "L4"
    assert spec["scaledown_window"] == 15
    assert spec["max_containers"] == 2
    assert spec["volume_mount"] == "/models_cache"
    assert spec["volume_version"] == 2
    assert spec["timeout"] == 600
    assert spec["startup_timeout"] == 300
    assert spec["enable_memory_snapshot"] is True
    assert spec["region"] is None
    assert spec["shared_endpoint"] is False
    assert spec["use_sandbox"] is False

    assert modal_worker_module.separate_stems_roformer is not None
    assert modal_worker_module.inpaint_stable_audio is not None
    assert modal_worker_module.AudioSurgeryWorker is not None

    # Verify isolated surgery_image mounts packages + /root/config AFTER pip layers
    recorded_ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _RecImg:
        def apt_install(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("apt_install", args, kwargs))
            return self

        def pip_install(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("pip_install", args, kwargs))
            return self

        def run_commands(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("run_commands", args, kwargs))
            return self

        def add_local_python_source(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_python_source", args, kwargs))
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_dir", args, kwargs))
            return self

        def add_local_file(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_file", args, kwargs))
            return self

    class _FakeImgCls:
        @staticmethod
        def debian_slim(**kwargs: Any) -> _RecImg:
            recorded_ops.append(("debian_slim", (), kwargs))
            return _RecImg()

    class _FakeModal:
        Image = _FakeImgCls

    monkeypatch.setattr(modal_worker_module, "modal", _FakeModal)
    _ = modal_worker_module._build_modal_surgery_image()

    pip_layers = [args for op, args, _ in recorded_ops if op == "pip_install"]
    assert len(pip_layers) >= 2, (
        "Expected cached base surgery pip layer plus additive audioread/librosa layer"
    )
    assert pip_layers[0] == modal_worker_module.MODAL_SURGERY_PIP_PACKAGES
    for additive_pkg in (
        "audioread",
        "pydub",
        "resampy",
        "librosa",
        "einops",
        "rotary-embedding-torch",
        "ml-collections",
    ):
        assert additive_pkg in pip_layers[1], (
            f"surgery_image additive pip layer missing '{additive_pkg}'"
        )

    pip_pkgs = [p for layer in pip_layers for p in layer]
    for required_pkg in (
        "audio-separator",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "audioread",
    ):
        assert any(str(p).lower().startswith(required_pkg) for p in pip_pkgs), (
            f"surgery_image missing required package '{required_pkg}'"
        )

    op_names = [op for op, _, _ in recorded_ops]
    last_pip = max(i for i, n in enumerate(op_names) if n == "pip_install")
    run_cmd_indices = [
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "run_commands"
        and any("from audio_separator.separator import Separator" in str(a) for a in args)
    ]
    assert run_cmd_indices, (
        "surgery_image must verify `from audio_separator.separator import Separator` at build time"
    )
    assert run_cmd_indices[0] > last_pip
    local_src_idx = op_names.index("add_local_python_source")
    assert run_cmd_indices[0] < local_src_idx
    sub_cmd_indices = [
        i
        for i, (op, args, _) in enumerate(recorded_ops)
        if op == "run_commands" and any("archimickey/SubRoformer.git" in str(a) for a in args)
    ]
    assert sub_cmd_indices, "surgery_image must chain additive SubRoformer runtime layer"
    assert run_cmd_indices[0] < sub_cmd_indices[0] < local_src_idx
    sub_joined = " ".join(str(a) for a in recorded_ops[sub_cmd_indices[0]][1])
    assert "--no-deps" in sub_joined
    assert "omegaconf" in sub_joined
    assert "from subroformer.inference.engine import separate_file" in sub_joined
    cfg_mounts = [
        i
        for i, (op, _a, kw) in enumerate(recorded_ops)
        if op in ("add_local_dir", "add_local_file")
        and str(kw.get("remote_path", "")).startswith("/root/config")
    ]
    assert cfg_mounts and cfg_mounts[0] > sub_cmd_indices[0]

    # Confirm both separate_stems_roformer and warmup_model_weights bind surgery_image
    worker_src = (
        Path(__file__).resolve().parents[2] / "packages" / "workers" / "modal_worker.py"
    ).read_text(encoding="utf-8")
    assert re.search(
        r"separate_stems_roformer\s*=\s*app\.function\([^)]*image=surgery_image",
        worker_src,
        flags=re.DOTALL,
    )
    assert re.search(
        r"warmup_model_weights\s*=\s*app\.function\([^)]*image=surgery_image",
        worker_src,
        flags=re.DOTALL,
    )

    # Offline execution of execute_modal_stem_separation and execute_modal_inpaint
    sr = 48000
    t = np.arange(sr * 3, dtype=np.float64) / float(sr)
    stereo = np.column_stack(
        [
            0.25 * np.sin(2.0 * np.pi * 55.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t),
            0.25 * np.sin(2.0 * np.pi * 55.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t),
        ]
    ).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, subtype="PCM_24", format="WAV")

    class _FakeS3:
        def __init__(self) -> None:
            self.objects: dict[tuple[str, str], bytes] = {
                ("audio-swarm-test", "staging/p4/src.wav"): buf.getvalue()
            }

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

    b2_cfg = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "bucket_name": "audio-swarm-test",
        "access_key_id": "test-key",
        "secret_access_key": "test-secret",
    }
    fake_s3 = _FakeS3()

    sep_meta = modal_worker_module.execute_modal_stem_separation(
        b2_source_key="staging/p4/src.wav",
        b2_output_prefix="stems/p4/run1",
        separation_mode="four_stem",
        strict_neural=False,
        b2_config=b2_cfg,
        s3_client=fake_s3,
    )
    assert sep_meta["engine_used"] == "stem_lab_roformer"
    assert sep_meta["separation_mode"] == "four_stem"
    assert sep_meta["model_mode"] == "dsp_midside_roformer_fallback"
    assert sep_meta["is_fallback"] is True
    assert set(sep_meta["stems_b2_keys"].keys()) == {
        "vocals",
        "instrumental",
        "drums",
        "bass",
        "other",
    }
    zip_bytes = fake_s3.objects[("audio-swarm-test", sep_meta["stems_zip_b2_key"])]
    with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as zf:
        assert "vocals.wav" in zf.namelist()
        assert "instrumental.wav" in zf.namelist()

    # Inpaint validates 0 <= start < end
    with pytest.raises(ValueError, match="Invalid inpaint window"):
        modal_worker_module.execute_modal_inpaint(
            b2_source_key="staging/p4/src.wav",
            b2_output_key="synth/p4/bad.wav",
            inpaint_start_sec=2.0,
            inpaint_end_sec=1.0,
            b2_config=b2_cfg,
            s3_client=fake_s3,
        )

    inp_meta = modal_worker_module.execute_modal_inpaint(
        b2_source_key="staging/p4/src.wav",
        b2_output_key="synth/p4/inpainted.wav",
        inpaint_start_sec=1.0,
        inpaint_end_sec=2.0,
        creative_prompt="Skippy garage drum fill",
        target_genre="uk_garage",
        b2_config=b2_cfg,
        s3_client=fake_s3,
    )
    assert inp_meta["engine_used"] == "stable_audio_3_inpaint"
    assert inp_meta["inpaint_start_sec"] == pytest.approx(1.0)
    assert inp_meta["inpaint_end_sec"] == pytest.approx(2.0)
    assert inp_meta["model_mode"] == "dsp_spectral_bridge_inpaint_fallback"
    assert ("audio-swarm-test", "synth/p4/inpainted.wav") in fake_s3.objects


def test_modal_synth_image_acemusic_layer_and_cli_workflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify synth_image additive acemusic v0.4.0 layer & upstream CLI run/retake lifecycle."""
    import types

    recorded_ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    class _RecImg:
        def apt_install(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("apt_install", args, kwargs))
            return self

        def pip_install(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("pip_install", args, kwargs))
            return self

        def run_commands(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("run_commands", args, kwargs))
            return self

        def add_local_python_source(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_python_source", args, kwargs))
            return self

        def add_local_dir(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_dir", args, kwargs))
            return self

        def add_local_file(self, *args: Any, **kwargs: Any) -> _RecImg:
            recorded_ops.append(("add_local_file", args, kwargs))
            return self

    class _FakeImgCls:
        @staticmethod
        def debian_slim(**kwargs: Any) -> _RecImg:
            recorded_ops.append(("debian_slim", (), kwargs))
            return _RecImg()

    class _FakeVolume:
        @staticmethod
        def from_name(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"args": args, "kwargs": kwargs}

    class _FakeModal:
        App = staticmethod(lambda name: {"app_name": name})
        Volume = _FakeVolume
        Image = _FakeImgCls

    monkeypatch.setattr(modal_worker_module, "modal", _FakeModal)
    _app, _vol, _img = modal_worker_module._build_modal_runtime_objects()

    # 1. Existing 4 cached layers preserved verbatim in exact order
    apt_layers = [args for op, args, _ in recorded_ops if op == "apt_install"]
    assert apt_layers[0] == ("ffmpeg", "rubberband-cli", "libsndfile1")
    pip_layers = [args for op, args, _ in recorded_ops if op == "pip_install"]
    assert pip_layers == [
        modal_worker_module.MODAL_BASE_PIP_PACKAGES,
        modal_worker_module.MODAL_EXTRA_PIP_PACKAGES,
        modal_worker_module.MODAL_NEURAL_PIP_PACKAGES,
    ]
    op_names = [op for op, _, _ in recorded_ops]
    last_pip = max(i for i, n in enumerate(op_names) if n == "pip_install")
    run_idx = op_names.index("run_commands")
    local_src_idx = op_names.index("add_local_python_source")
    assert last_pip < run_idx < local_src_idx

    run_cmds_joined = " ".join(str(a) for a in recorded_ops[run_idx][1])
    assert "acemusic-linux-x86_64.tar.gz" in run_cmds_joined
    assert "ACE-Music-V1-Flash.git@v0.4.3" in run_cmds_joined
    assert "acemusic --version" in run_cmds_joined
    assert "--sheetsage2" not in run_cmds_joined
    assert "--audio-encoder" not in run_cmds_joined

    # 2. Model cache inventory surfaces ACE-Music V1 Flash Community License notice
    cache_root = tmp_path / "models_cache"
    flash_dir = cache_root / "ace-music-v1-flash"
    flash_dir.mkdir(parents=True)
    (flash_dir / "config.json").write_text("{}", encoding="utf-8")
    inv = modal_worker_module.inspect_model_cache_inventory(cache_root)
    assert "$500,000" in inv["models"]["ace_music_v1_flash"]["license_notice"]

    # 3. _try_run_ace_step_15_xl_gpu calls real `acemusic` CLI commands & stops service in finally
    monkeypatch.setattr(modal_worker_module.shutil, "which", lambda name: "/usr/local/bin/acemusic")
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    orig_import = modal_worker_module.importlib.import_module
    monkeypatch.setattr(
        modal_worker_module.importlib,
        "import_module",
        lambda name, package=None: fake_torch if name == "torch" else orig_import(name, package),
    )

    recorded_cmds: list[list[str]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("env", {}).get("ACEMUSIC_PYTHON") == sys.executable
        recorded_cmds.append(list(cmd))
        sub = cmd[1]
        if sub == "upload":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"id": "song-abc123"}), stderr=""
            )
        if sub in ("run", "retake"):
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"RIFF....WAVEfmt ")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr(modal_worker_module.subprocess, "run", _fake_subprocess_run)

    req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        duration_sec=24.0,
        stage="drop_preview_16bar",
    )

    # 3a. Prompt + ABC score generation path (`service start` -> `run` -> `service stop`)
    missing_src = tmp_path / "no_source.wav"
    out_run = tmp_path / "out_run" / "flash.wav"
    out_run.parent.mkdir(parents=True)
    ok, reason, mode, ckpt = modal_worker_module._try_run_ace_step_15_xl_gpu(
        req,
        source_wav_path=missing_src,
        output_wav_path=out_run,
        conditioning={"text_prompt": "UK garage 132 BPM", "abc_score": "X:1\nK:Fm\nF G A B|"},
        cache_dir=cache_root,
        resolved_engine="ace_music_v1_flash",
    )
    assert ok is True
    assert reason is None
    assert mode == "ace_music_v1_flash_gpu"
    assert ckpt == modal_worker_module.MODAL_ACE_MUSIC_FLASH_REPO
    assert [c[1] for c in recorded_cmds] == ["service", "run", "service"]
    assert recorded_cmds[0][2] == "start"
    assert "--backend" in recorded_cmds[0] and "pytorch" in recorded_cmds[0]
    assert "--lm-backend" in recorded_cmds[0] and "nanovllm" in recorded_cmds[0]
    assert "--bits" in recorded_cmds[0] and "8" in recorded_cmds[0]
    assert "--model" in recorded_cmds[0] and "flash" in recorded_cmds[0]
    assert "--score" in recorded_cmds[1]
    assert "--format" in recorded_cmds[1] and "wav" in recorded_cmds[1]
    assert recorded_cmds[2][2] == "stop"
    assert not (out_run.parent / "acemusic_lib").exists()

    # 3b. Retake path (service start -> upload -> edit -> encode -> retake -> service stop)
    recorded_cmds.clear()
    src_wav = tmp_path / "input.wav"
    src_wav.write_bytes(b"RIFF....WAVEfmt ")
    out_retake = tmp_path / "out_retake" / "flash_retake.wav"
    out_retake.parent.mkdir(parents=True)
    ok_r, reason_r, mode_r, _ = modal_worker_module._try_run_ace_step_15_xl_gpu(
        req,
        source_wav_path=src_wav,
        output_wav_path=out_retake,
        conditioning={"text_prompt": "Speed garage drop switch-up"},
        cache_dir=cache_root,
        resolved_engine="ace_music_v1_flash",
        retake_at_sec=16.0,
    )
    assert ok_r is True
    assert reason_r is None
    assert mode_r == "ace_music_v1_flash_gpu"
    assert [c[1] for c in recorded_cmds] == [
        "service",
        "upload",
        "edit",
        "encode",
        "retake",
        "service",
    ]
    retake_cmd = recorded_cmds[4]
    assert retake_cmd[2] == "song-abc123"
    assert "--at" in retake_cmd and "16" in retake_cmd
    assert recorded_cmds[-1][2] == "stop"
    for cmd in recorded_cmds:
        joined = " ".join(cmd)
        assert "--sheetsage2" not in joined
        assert "--audio-encoder" not in joined


def test_acestep_v15_handler_additive_layer_rpc_error_and_traceback_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ACE-Step 1.5 handler, additive synth layer, RPC RuntimeError wrap, and error tail."""
    import sys
    import types

    from packages.orchestrator.runner import sanitize_error_message

    # 1. Additive ACE-Step 1.5 layer sits AFTER acemusic in synth_image without changing base layers
    source_text = Path(modal_worker_module.__file__).read_text(encoding="utf-8")
    acemusic_idx = source_text.index("acemusic --version")
    acestep_idx = source_text.index(
        "pip install --no-deps 'git+https://github.com/ACE-Music/ACE-Step-1.5.git'"
    )
    assert acestep_idx > acemusic_idx
    assert modal_worker_module.MODAL_COLD_WEIGHT_INIT_BUDGET_SEC == 90.0
    assert modal_worker_module.MODAL_NEURAL_INFERENCE_BUDGET_SEC == 540.0

    # 2. _run_acestep_v15_handler stages checkpoints/ symlinks and invokes generate_music
    cache_root = tmp_path / "models_cache"
    xl_dir = cache_root / "acestep-v15-xl-turbo"
    vae_dir = cache_root / "acestep-v15-core" / "vae"
    text_dir = cache_root / "acestep-v15-core" / "Qwen3-Embedding-0.6B"
    for d in (xl_dir, vae_dir, text_dir):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")

    src_wav = tmp_path / "source.wav"
    sf.write(str(src_wav), np.zeros((4800, 2), dtype=np.float32), 48000, subtype="PCM_24")
    out_wav = tmp_path / "out" / "remixed.wav"

    captured: dict[str, Any] = {}

    class _FakeHandler:
        def initialize_service(
            self,
            *,
            project_root: str,
            config_path: str,
            device: str,
            use_flash_attention: bool,
            compile_model: bool,
            offload_to_cpu: bool,
            use_mlx_dit: bool,
        ) -> tuple[str, bool]:
            ckpts = Path(project_root) / "checkpoints"
            captured["project_root"] = project_root
            captured["config_path"] = config_path
            captured["device"] = device
            captured["has_symlinks"] = (
                (ckpts / config_path).is_dir()
                and (ckpts / "vae").is_dir()
                and (ckpts / "Qwen3-Embedding-0.6B").is_dir()
            )
            fake_vqp_mod.ResidualFSQ(dim=64, levels=[8, 5, 5])
            return "ok", True

    active_devices: list[str] = []

    class _FakeDeviceCtx:
        def __init__(self, dev: str) -> None:
            self._dev = dev

        def __enter__(self) -> None:
            active_devices.append(self._dev)

        def __exit__(self, *_exc: Any) -> None:
            active_devices.pop()

    class _FakeResidualFSQ:
        def __init__(self, **kwargs: Any) -> None:
            captured["fsq_init_device"] = active_devices[-1] if active_devices else None
            captured["fsq_kwargs"] = kwargs

    orig_fsq_init = _FakeResidualFSQ.__dict__["__init__"]
    fake_torch_mod = types.ModuleType("torch")
    fake_torch_mod.device = _FakeDeviceCtx  # type: ignore[attr-defined]
    fake_vqp_mod = types.ModuleType("vector_quantize_pytorch")
    fake_vqp_mod.ResidualFSQ = _FakeResidualFSQ  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setitem(sys.modules, "vector_quantize_pytorch", fake_vqp_mod)

    class _FakeParams:
        def __init__(self, **kwargs: Any) -> None:
            captured["params"] = kwargs

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured["config"] = kwargs

    def _fake_generate(
        handler: Any,
        llm_handler: Any,
        params: Any,
        config: Any,
        save_dir: str | None = None,
    ) -> Any:
        assert llm_handler is None
        assert save_dir is not None
        gen_path = Path(save_dir) / "gen_0.wav"
        t_axis = np.arange(4800, dtype=np.float32) / 48000.0
        tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        sf.write(str(gen_path), np.column_stack([tone, tone]), 48000, subtype="PCM_24")
        return types.SimpleNamespace(success=True, error=None, audios=[{"path": str(gen_path)}])

    fake_pkg = types.ModuleType("acestep")
    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acestep", fake_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    outcome = modal_worker_module._run_acestep_v15_handler(
        model_dir=xl_dir,
        cache_dir=cache_root,
        source_wav_path=src_wav,
        output_wav_path=out_wav,
        prompt="UK garage 132 BPM club flip",
        duration_sec=30.0,
        checkpoint_id=modal_worker_module.MODAL_ACE_STEP_XL_TURBO_REPO,
        routed_flash_to_xl_turbo=False,
        has_source_audio=True,
        retake_at_sec=None,
        remix_strength=0.65,
        lora_path=None,
        lora_scale=0.75,
    )
    assert outcome is not None
    used, fb_reason, mode_label, ckpt_id = outcome
    assert used is True
    assert fb_reason is None
    assert mode_label == "ace_step_15_xl_turbo_gpu"
    assert ckpt_id == modal_worker_module.MODAL_ACE_STEP_XL_TURBO_REPO
    assert captured["has_symlinks"] is True
    assert captured["fsq_init_device"] == "cpu"
    assert _FakeResidualFSQ.__dict__["__init__"] is orig_fsq_init
    assert captured["params"]["task_type"] == "cover"
    assert captured["params"]["inference_steps"] == 8
    assert captured["params"]["thinking"] is False
    assert out_wav.is_file() and out_wav.stat().st_size > 0
    assert not Path(captured["project_root"]).exists()

    # 3. _synthesize_remix_entrypoint wraps StrictNeuralExecutionError as builtin RuntimeError
    def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise modal_worker_module.StrictNeuralExecutionError("missing cached vae")

    monkeypatch.setattr(modal_worker_module, "execute_modal_synthesis", _boom)
    with pytest.raises(RuntimeError) as exc_info:
        modal_worker_module._synthesize_remix_entrypoint(
            {"engine": "ace_step_15_xl"},
            b2_source_key="in.wav",
            b2_output_key="out.wav",
        )
    assert type(exc_info.value) is RuntimeError
    assert "StrictNeuralExecutionError: missing cached vae" in str(exc_info.value)

    # 4. sanitize_error_message preserves the tail of long remote Modal tracebacks
    long_tb = ("File '/pkg/modal/_runtime/container_io_manager.py' " * 30) + "ROOT_CAUSE_TOKEN_XYZ"
    sanitized = sanitize_error_message(RuntimeError(long_tb))
    assert len(sanitized) <= 605
    assert "RuntimeError:" in sanitized
    assert "ROOT_CAUSE_TOKEN_XYZ" in sanitized

    # 5. _reinitialize_acestep_v15_nonpersistent_buffers rebuilds RotaryEmbedding & ResidualFSQ
    class _FakeTensor:
        def __init__(self, values: list[float], device: str = "cuda:0") -> None:
            self.values = list(values)
            self.device = device
            self.dtype = "float32"

        def to(self, device: Any, dtype: Any) -> _FakeTensor:
            return _FakeTensor(self.values, device=str(device))

        def copy_(self, other: _FakeTensor) -> None:
            self.values = list(other.values)

    class _FakeRotaryEmbedding:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(rope_theta=10000.0)
            self.inv_freq = _FakeTensor([float("nan"), float("nan")])
            self.original_inv_freq = _FakeTensor([float("nan"), float("nan")])
            self.attention_scaling = 0.0

        @staticmethod
        def compute_default_rope_parameters(
            cfg: Any, device: Any = None
        ) -> tuple[_FakeTensor, float]:
            return _FakeTensor([1.0, 0.5], device="cpu"), 1.0

    class _FakeFSQWithBuffers:
        def __init__(self, *, dim: int, levels: list[int], num_quantizers: int) -> None:
            self._levels = _FakeTensor([float(x) for x in levels], device="cpu")

        def named_buffers(self) -> list[tuple[str, _FakeTensor]]:
            return [("_levels", self._levels)]

    rotary_mod = _FakeRotaryEmbedding()
    dirty_fsq = _FakeFSQWithBuffers(dim=64, levels=[8, 5, 5], num_quantizers=2)
    dirty_fsq._levels = _FakeTensor([float("nan"), float("nan"), float("nan")])

    fake_torch_buf = types.ModuleType("torch")
    fake_torch_buf.device = _FakeDeviceCtx  # type: ignore[attr-defined]
    fake_torch_buf.no_grad = lambda: _FakeDeviceCtx("no_grad")  # type: ignore[attr-defined]
    fake_torch_buf.is_tensor = lambda obj: isinstance(obj, _FakeTensor)  # type: ignore[attr-defined]
    fake_vqp_buf = types.ModuleType("vector_quantize_pytorch")
    fake_vqp_buf.ResidualFSQ = _FakeFSQWithBuffers  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch_buf)
    monkeypatch.setitem(sys.modules, "vector_quantize_pytorch", fake_vqp_buf)

    fake_model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            fsq_dim=64, fsq_input_levels=[8, 5, 5], fsq_input_num_quantizers=2
        ),
        modules=lambda: [rotary_mod, dirty_fsq],
    )
    fake_handler_obj = types.SimpleNamespace(model=fake_model, text_encoder=None)
    rebuilt = modal_worker_module._reinitialize_acestep_v15_nonpersistent_buffers(fake_handler_obj)
    assert rebuilt == {"rotary": 1, "fsq": 1}
    assert rotary_mod.inv_freq.values == [1.0, 0.5]
    assert rotary_mod.original_inv_freq.values == [1.0, 0.5]
    assert rotary_mod.attention_scaling == 1.0
    assert dirty_fsq._levels.values == [8.0, 5.0, 5.0]
