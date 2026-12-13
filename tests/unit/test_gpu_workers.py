"""Deterministic offline unit tests for `packages/workers` ($0 cloud GPU guardrails)."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from packages.contracts import JobTicket, SynthesisRequest, TrackManifest
from packages.workers import (
    ColabPolicyViolationError,
    HFZeroGPUClient,
    KaggleBatchSpec,
    KagglePolicyViolationError,
    ModalPolicyViolationError,
    ModalWorkerConfig,
    ZeroGPUPolicyViolationError,
    build_kernel_metadata,
    build_manual_colab_bundle,
    build_modal_function_kwargs,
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
