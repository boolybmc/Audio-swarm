"""Unit tests for Producer Labels, Modal Engine Fixes, Neural CLAP2, and Cloudflare Auto-Deploy."""

from __future__ import annotations

import math
import re
import wave
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import yaml

from packages.mcp_gdrive_byos.b2_staging import B2Config, B2StagingClient
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.orchestrator.runner import ModalCLAP2Scorer
from packages.workers.modal_worker import (
    _remap_diffusers_dit_state_dict_to_native,
    execute_modal_inpaint,
    rank_synthesis_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _write_test_wav(path: Path, *, duration_sec: float = 1.0, freq_hz: float = 220.0) -> Path:
    sr = 48000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    stereo = np.stack([pcm, pcm], axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(stereo.tobytes())
    return path


def _test_b2_cfg() -> dict[str, str]:
    return {
        "B2_BUCKET_NAME": "audio-swarm-test",
        "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
        "B2_KEY_ID": "key-id-test",
        "B2_APP_KEY": "app-key-test",
    }


def test_remap_diffusers_dit_state_dict_to_native_maps_jukebox_keys() -> None:
    diffusers_sd = {
        "model.proj_in_conv.weight": "w_in",
        "proj_out_conv.bias": "b_out",
        "layers.0.self_attn.to_q.weight": "w_q",
        "layers.0.self_attn.to_k.weight": "w_k",
        "layers.0.self_attn.to_v.weight": "w_v",
        "layers.0.self_attn.to_out.0.weight": "w_o",
        "layers.0.self_attn.norm_q.weight": "w_nq",
        "layers.0.self_attn.norm_k.weight": "w_nk",
        "layers.0.mlp.gate_proj.weight": "w_mlp",
    }
    remapped = _remap_diffusers_dit_state_dict_to_native(diffusers_sd)
    assert remapped["proj_in.1.weight"] == "w_in"
    assert remapped["proj_out.1.bias"] == "b_out"
    assert remapped["layers.0.self_attn.q_proj.weight"] == "w_q"
    assert remapped["layers.0.self_attn.k_proj.weight"] == "w_k"
    assert remapped["layers.0.self_attn.v_proj.weight"] == "w_v"
    assert remapped["layers.0.self_attn.o_proj.weight"] == "w_o"
    assert remapped["layers.0.self_attn.q_norm.weight"] == "w_nq"
    assert remapped["layers.0.self_attn.k_norm.weight"] == "w_nk"
    assert remapped["layers.0.mlp.gate_proj.weight"] == "w_mlp"


def test_execute_modal_inpaint_uses_acestep_repaint_gpu_when_sa3_missing(tmp_path: Path) -> None:
    src = _write_test_wav(tmp_path / "src.wav", duration_sec=2.0)
    fake_s3 = _FakeS3()
    fake_s3.objects[("audio-swarm-test", "staging/src.wav")] = src.read_bytes()

    def _fake_repaint_gpu(
        _in_wav: Path,
        out_wav: Path,
        **_kwargs: Any,
    ) -> tuple[bool, str | None, str, str]:
        _write_test_wav(out_wav, duration_sec=2.0, freq_hz=440.0)
        return (
            True,
            None,
            "ace_step_15_xl_repaint_gpu",
            "ACE-Music/acestep-v15-xl-turbo",
        )

    with (
        patch(
            "packages.workers.modal_worker._try_run_stable_audio_inpaint_gpu",
            return_value=(False, "sa3_missing"),
        ),
        patch(
            "packages.workers.modal_worker._try_run_acestep_v15_repaint_gpu",
            side_effect=_fake_repaint_gpu,
        ),
    ):
        res = execute_modal_inpaint(
            b2_source_key="staging/src.wav",
            b2_output_key="inpaint/out.wav",
            inpaint_start_sec=0.4,
            inpaint_end_sec=1.2,
            creative_prompt="UK garage bridge repaint",
            target_genre="uk_garage",
            b2_config=_test_b2_cfg(),
            cache_dir=tmp_path / "cache",
            s3_client=fake_s3,
        )

    assert res["b2_output_key"] == "inpaint/out.wav"
    assert res["is_fallback"] is False
    assert res["model_mode"] == "ace_step_15_xl_repaint_gpu"
    assert ("audio-swarm-test", "inpaint/out.wav") in fake_s3.objects


def test_rank_synthesis_candidates_forwards_cache_dir_to_reward(tmp_path: Path) -> None:
    from packages.orchestrator import reward_engine

    wav_a = _write_test_wav(tmp_path / "cand_a.wav", duration_sec=1.0, freq_hz=220.0)
    wav_b = _write_test_wav(tmp_path / "cand_b.wav", duration_sec=1.0, freq_hz=330.0)
    cache_dir = tmp_path / "models_cache"
    cache_dir.mkdir()
    seen_cache_dirs: list[Path | None] = []
    real_eval = reward_engine.evaluate_three_pillar_reward

    def _spy_reward(audio_path: Path, **kwargs: Any) -> Any:
        seen_cache_dirs.append(kwargs.get("cache_dir"))
        return real_eval(audio_path, **kwargs)

    with patch(
        "packages.orchestrator.reward_engine.evaluate_three_pillar_reward",
        side_effect=_spy_reward,
    ):
        best_idx, best_path, summary = rank_synthesis_candidates(
            [wav_a, wav_b],
            target_genre="uk_garage",
            cache_dir=cache_dir,
        )

    assert best_idx in (0, 1)
    assert best_path in (wav_a, wav_b)
    assert summary["selected_index"] == best_idx
    assert seen_cache_dirs == [cache_dir, cache_dir]


def test_modal_clap2_scorer_uses_invoker_handles_zero_anchor_and_falls_back(
    tmp_path: Path,
) -> None:
    anchor = _write_test_wav(tmp_path / "anchor.wav", duration_sec=0.5, freq_hz=200.0)
    cand = _write_test_wav(tmp_path / "cand.wav", duration_sec=0.5, freq_hz=250.0)
    fake_s3 = _FakeS3()
    b2_cfg_dict = _test_b2_cfg()
    b2_client = B2StagingClient(B2Config.from_env(b2_cfg_dict), s3_client=fake_s3)

    called: list[str] = []

    def _ok_invoker(**kwargs: Any) -> dict[str, Any]:
        called.append(str(kwargs.get("text_prompt", "")))
        assert kwargs["b2_candidate_key"] == "critic/t-1/candidate_clap2.wav"
        return {
            "anchor_sim": 0.8123,
            "text_sim": 0.7456,
            "model_mode": "clap2_l_open_clip",
        }

    scorer = ModalCLAP2Scorer(
        b2_client=b2_client,
        b2_worker_cfg=b2_cfg_dict,
        track_id="t-1",
        b2_anchor_key="staging/a.wav",
        invoker=_ok_invoker,
    )
    anchor_sim, text_sim = scorer.score(
        cand,
        anchor_audio_path=anchor,
        text_prompt="uk garage 2-step",
        model_id="laion/clap2-large-audioxl-s1B",
    )
    assert called == ["uk garage 2-step"]
    assert scorer.last_mode == "clap2_l_open_clip"
    assert math.isclose(anchor_sim, 0.8123, rel_tol=1e-4)
    assert math.isclose(text_sim, 0.7456, rel_tol=1e-4)

    # Zero-anchor (Create Original) returns anchor_sim=None -> defaults to 0.85 while keeping text
    zero_anchor_scorer = ModalCLAP2Scorer(
        b2_client=b2_client,
        b2_worker_cfg=b2_cfg_dict,
        track_id="t-2",
        b2_anchor_key="",
        invoker=lambda **_kw: {"anchor_sim": None, "text_sim": 0.77, "model_mode": "clap2_l"},
    )
    za_anchor, za_text = zero_anchor_scorer.score(
        cand,
        anchor_audio_path=None,
        text_prompt="uk garage original",
        model_id="laion/clap2-large-audioxl-s1B",
    )
    assert math.isclose(za_anchor, 0.85, rel_tol=1e-4)
    assert math.isclose(za_text, 0.77, rel_tol=1e-4)

    # Fail-soft fallback to CPU spectral scorer on Modal exception
    def _failing_invoker(**_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Modal offline")

    fallback_scorer = ModalCLAP2Scorer(
        b2_client=b2_client,
        b2_worker_cfg=b2_cfg_dict,
        track_id="t-3",
        b2_anchor_key="staging/a.wav",
        invoker=_failing_invoker,
    )
    fb_anchor, fb_text = fallback_scorer.score(
        cand,
        anchor_audio_path=anchor,
        text_prompt="uk garage 2-step",
        model_id="laion/clap2-large-audioxl-s1B",
    )
    assert fallback_scorer.last_mode == "spectral_anchor_fallback"
    assert 0.0 <= fb_anchor <= 1.0
    assert 0.0 <= fb_text <= 1.0


def test_autopilot_supports_zero_input_create_original(tmp_path: Path) -> None:
    wav_out = _write_test_wav(tmp_path / "gen_orig.wav", duration_sec=1.0)
    seen_filenames: list[str] = []
    seen_display: list[str] = []

    def _fake_exec(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_filenames.append(str(params.get("filename", "")))
        seen_display.append(str(params.get("display_filename", "")))
        return AttemptRunOutcome(
            job_id="ap-orig-1",
            audio_path=wav_out,
            aiff_path=None,
            mp3_path=None,
            engine_used="ace_step_15_xl",
            model_mode="ace_step_15_xl_gpu",
            is_fallback=False,
            estimated_cost_usd=0.05,
        )

    cfg = AutopilotSessionConfig(
        filenames=(),
        target_genre="uk_garage",
        engine="ace_step_15_xl",
        target_tracks=1,
        max_attempts=1,
        pass_score_threshold=0.1,
        rights_attestation_confirmed=True,
        is_private_unreleased=True,
        digest_path=tmp_path / "autopilot_digest.json",
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        taste_memory_path=tmp_path / "taste_memory.json",
    )
    res = run_autopilot_session(cfg, attempt_executor=_fake_exec)
    assert res.status == "completed"
    assert seen_filenames == [""]
    assert seen_display == ["original_uk_garage_1.wav"]
    assert res.digest["tracks"][0]["filename"] == "original_uk_garage_1.wav"


def test_workflows_autopilot_and_cloudflare_boundaries() -> None:
    ap_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "autopilot_session.yml").read_text(encoding="utf-8")
    )
    ap_on = ap_wf.get("on", ap_wf.get(True, {}))
    assert "schedule" not in ap_on
    ap_inputs = ap_on["workflow_dispatch"]["inputs"]
    assert len(ap_inputs) <= 12
    assert ap_inputs["original_filename"]["required"] is False
    assert "humaneness_jukebox_12" in ap_inputs["engine"]["options"]

    cf_wf_path = REPO_ROOT / ".github" / "workflows" / "deploy_cloudflare.yml"
    assert cf_wf_path.is_file()
    cf_wf = yaml.safe_load(cf_wf_path.read_text(encoding="utf-8"))
    cf_on = cf_wf.get("on", cf_wf.get(True, {}))
    assert "schedule" not in cf_on
    assert "push" in cf_on and "workflow_dispatch" in cf_on
    cf_inputs = cf_on["workflow_dispatch"]["inputs"]
    assert len(cf_inputs) <= 25
    for job in (cf_wf.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            run_block = str(step.get("run") or "")
            assert "${{" not in run_block, f"Unquoted GitHub expression in run: {run_block}"


def test_studio_html_plain_labels_toggletips_and_listen_room_boundaries() -> None:
    index_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    lower = index_html.lower()
    for forbidden in ("audiocontext", "webkitaudiocontext", "<audio", "<canvas", "webgl"):
        assert forbidden not in lower, f"Forbidden token {forbidden!r} found in docs/index.html"

    for required in (
        'id="modeExplainerLine"',
        "#1 Open-Weight",
        "Organic Pocket",
        "Google Lyria 4",
        "Experimental",
        'popover="hint"',
        'interestfor="tip-lufs"',
        'id="btnListenInApp"',
        'id="studioDeliverableRateBox"',
        'id="studioQuickKeepBtn"',
        'id="studioQuickKillBtn"',
        "cas_rights_confirmed",
        'defaultEngine: "ace_music_v1_flash"',
    ):
        assert required in index_html, f"Expected UI upgrade token {required!r} in docs/index.html"

    listen_html = (REPO_ROOT / "docs" / "listen" / "index.html").read_text(encoding="utf-8")
    assert "<audio" in listen_html
    assert 'preload="metadata"' in listen_html
    assert "/api/studio/drive/stream" in listen_html
    assert "audio-swarm-taste-feedback" in listen_html
    assert re.search(r"client_payload:\s*\{\s*job\s*\}", listen_html)
