"""Wave 8 Unit Tests — Neural Best-of-N, Flash R=3, Long-Horizon Drift & Studio Signal Chain."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
import yaml

from packages.club_midside_master import (
    compensate_long_horizon_drift,
    humanize_club_mix_2bus,
    measure_long_horizon_drift,
)
from packages.orchestrator.cluster_analyzer import apply_cluster_matchering
from packages.orchestrator.crate_dna import (
    calibrate_crate_dna_from_drive,
    calibrate_genre_crate_dna,
)
from packages.orchestrator.producer_director import (
    _select_genre_matching_references,
    plan_director_brief,
)
from packages.orchestrator.taste_learner import GenreLearnedPriors, LearnedProducerProfile
from packages.workers.clap2_scorer import (
    extract_clap2_pooled_embeddings,
    score_clap2_candidate_batch,
)
from packages.workers.modal_worker import (
    _run_acemusic_flash_cli,
    _try_run_ace_step_15_xl_gpu,
    execute_modal_clap2_batch_rank,
    execute_modal_clap2_embeddings,
    rank_synthesis_candidates,
)
from packages.workers.stemfx_bridge import apply_stemfx_transfer


def _write_stereo_wav(
    path: Path,
    stereo: np.ndarray,
    sr: int = 48000,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(stereo, dtype=np.float32), sr, subtype="PCM_16")
    return path


def _make_club_wav(
    path: Path,
    *,
    duration_sec: float = 16.0,
    sr: int = 48000,
    amp: float = 0.35,
    hf_decay: bool = False,
    width_collapse: bool = False,
) -> Path:
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # 132 BPM pulsing kick + mono sub + mid chords + bright stereo hi-hat/air
    beat_env = np.power(np.maximum(0.0, np.sin(2.0 * np.pi * (132.0 / 60.0) * t)), 4.0)
    sub = 0.42 * np.sin(2.0 * np.pi * 55.0 * t) * (0.5 + 0.5 * beat_env)
    mid = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    hf_l = 0.22 * np.sin(2.0 * np.pi * 6500.0 * t) + 0.14 * np.sin(2.0 * np.pi * 9200.0 * t)
    hf_r = 0.22 * np.cos(2.0 * np.pi * 6500.0 * t) - 0.14 * np.cos(2.0 * np.pi * 9200.0 * t)

    if hf_decay:
        # Attenuate >4 kHz heavily in the final 45% to simulate long-horizon diffusion dulling
        env_hf = np.ones(n, dtype=np.float64)
        mid_pt = int(n * 0.52)
        env_hf[mid_pt:] = np.linspace(1.0, 0.22, n - mid_pt)
        hf_l *= env_hf
        hf_r *= env_hf

    side_scale = np.ones(n, dtype=np.float64)
    if width_collapse:
        mid_pt = int(n * 0.52)
        side_scale[mid_pt:] = np.linspace(1.0, 0.18, n - mid_pt)

    side = 0.5 * (hf_l - hf_r) * side_scale
    center = sub + mid + 0.5 * (hf_l + hf_r)
    left = np.clip((center + side) * amp, -0.95, 0.95)
    right = np.clip((center - side) * amp, -0.95, 0.95)
    stereo = np.stack([left, right], axis=1)
    return _write_stereo_wav(path, stereo, sr=sr)


class _MockOpenClip:
    """Deterministic lightweight mock of `open_clip` for offline GPU-logic unit tests."""

    def __init__(self, audio_vecs: list[list[float]], text_vec: list[float]) -> None:
        self._audio_vecs = [np.asarray(v, dtype=np.float64) for v in audio_vecs]
        self._text_vec = np.asarray(text_vec, dtype=np.float64)
        self._call_idx = 0

    def create_model_from_pretrained(self, _ref: str) -> tuple[Any, Any]:
        parent = self

        class _Model:
            def to(self, _dev: str) -> _Model:
                return self

            def eval(self) -> _Model:
                return self

            def encode_audio(self, _feat: Any, normalize: bool = True) -> np.ndarray:
                idx = min(parent._call_idx, len(parent._audio_vecs) - 1)
                parent._call_idx += 1
                vec = parent._audio_vecs[idx].copy()
                if normalize and np.linalg.norm(vec) > 0:
                    vec = vec / np.linalg.norm(vec)
                return vec

            def encode_text(self, _tokens: Any, normalize: bool = True) -> np.ndarray:
                vec = parent._text_vec.copy()
                if normalize and np.linalg.norm(vec) > 0:
                    vec = vec / np.linalg.norm(vec)
                return vec

        def _preprocess(inp: Any) -> Any:
            return inp

        return _Model(), _preprocess

    def get_tokenizer(self, _ref: str) -> Any:
        return lambda texts: texts


class _MockTorch:
    """Minimal CPU mock for `torch` in offline hub unit tests without PyTorch installed."""

    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

    @staticmethod
    def no_grad() -> Any:
        import contextlib

        return contextlib.nullcontext()


def test_wave8_reference_filtering_drops_rips_and_dedupes_stems(tmp_path: Path) -> None:
    """Director & Crate DNA must drop [RIP]/copy duplicates and prefer lossless/MASTER."""
    drive_refs = [
        "Sammy Virji - Hackney Pigeon [RIP] copy.mp3",
        "Sammy Virji - Hackney Pigeon MASTER.mp3",
        "03_juiced 2 (new flavours) - conducta & sammy virji_whippet (jeftuz remix).flac",
        "Sammy Virji - If U Need It (Clean) 3A 130.mp3",
        "Versatile (Gorgon City Remix).mp3",
        "test_track.mp3",
    ]
    ukg_picked = _select_genre_matching_references(drive_refs, genre="uk_garage")
    assert len(ukg_picked) == 2
    assert not any("[rip]" in r.lower() or "copy" in r.lower() for r in ukg_picked)
    assert not any(r.lower().startswith("test_track") for r in ukg_picked)
    # Lossless FLAC and MASTER rank ahead of generic lossy files & rips
    assert any(r.endswith(".flac") for r in ukg_picked)
    assert any("MASTER" in r for r in ukg_picked)

    # Crate DNA Drive calibrator also drops [RIP] copy duplicate when MASTER exists
    clean_wav = _make_club_wav(tmp_path / "clean_master.wav", duration_sec=6.0)
    downloaded_ids: list[str] = []

    class _FakeDrive:
        def list_reference_tracks(self, create_if_missing: bool = False) -> list[dict[str, Any]]:
            return [
                {"id": "rip-id", "name": "Hackney Pigeon [RIP] copy.mp3", "size_bytes": 1000},
                {"id": "master-id", "name": "Hackney Pigeon MASTER.mp3", "size_bytes": 1000},
                {"id": "flac-id", "name": "Whippet Remix.flac", "size_bytes": 1000},
            ]

        def download_track(
            self,
            file_id: str,
            dest: Path,
            rights_attestation_confirmed: bool = True,
        ) -> Path:
            downloaded_ids.append(file_id)
            dest.write_bytes(clean_wav.read_bytes())
            return dest

    dna = calibrate_crate_dna_from_drive(
        _FakeDrive(),
        genre="uk_garage",
        max_tracks=4,
        clap2_embeddings_extractor=lambda paths: [0.6, 0.8, 0.0],
    )
    assert "rip-id" not in downloaded_ids
    assert set(downloaded_ids) == {"master-id", "flac-id"}
    assert len(dna.clap2_centroid) == 3
    assert abs(float(np.linalg.norm(dna.clap2_centroid)) - 1.0) < 1e-4


def test_wave8_matchering_skips_quiet_rips_and_blends_dry_wet(tmp_path: Path) -> None:
    """Quiet rips (< -13 LUFS) are skipped when clean refs exist; 38% wet blend works cleanly."""
    target = _make_club_wav(tmp_path / "target.wav", duration_sec=4.0, amp=0.35)
    quiet_rip = _make_club_wav(tmp_path / "quiet_rip.wav", duration_sec=4.0, amp=0.04)
    clean_ref = _make_club_wav(tmp_path / "clean_ref.wav", duration_sec=4.0, amp=0.55)
    out_wav = tmp_path / "matchered.wav"

    seen_refs: list[str] = []

    class _FakeMatchering:
        @staticmethod
        def pcm24(path: str) -> str:
            return path

        @staticmethod
        def process(
            *,
            target: str,
            reference: str,
            results: list[str],
        ) -> None:
            seen_refs.append(reference)
            arr, sr = sf.read(target, dtype="float64", always_2d=True)
            sf.write(results[0], np.clip(arr * 1.4, -0.98, 0.98), sr, subtype="PCM_16")

    res = apply_cluster_matchering(
        target,
        [quiet_rip, clean_ref],
        [0.8, 0.2],  # quiet rip has higher weight, yet must be skipped!
        out_wav,
        matchering_module=_FakeMatchering(),
        dry_wet_blend=0.38,
        min_ref_lufs=-13.0,
    )
    assert res.applied is True
    assert seen_refs == [str(clean_ref)]
    assert "dry/wet=38%" in res.note
    assert "filtered 1 quiet ref" in res.note
    assert out_wav.is_file() and out_wav.stat().st_size > 0


def test_wave8_long_horizon_drift_detection_and_compensation(tmp_path: Path) -> None:
    """Synthetic late-track HF dulling + stereo narrowing is detected and restored cleanly."""
    drifted = _make_club_wav(
        tmp_path / "drifted.wav",
        duration_sec=26.0,
        hf_decay=True,
        width_collapse=True,
    )
    arr, sr = sf.read(str(drifted), dtype="float64", always_2d=True)
    before = measure_long_horizon_drift(arr, sr)
    assert before.hf_air_drift_db < -2.0
    assert before.stereo_width_drift_pct < -20.0
    assert before.needs_compensation is True

    fixed, comp_rep = compensate_long_horizon_drift(arr, sr)
    assert comp_rep.air_boost_applied_db > 0.5
    assert comp_rep.width_boost_applied > 1.02

    after = measure_long_horizon_drift(fixed, sr)
    # HF air and stereo width drift both recover meaningfully
    assert after.hf_air_drift_db > before.hf_air_drift_db + 0.25
    assert after.stereo_width_drift_pct > before.stereo_width_drift_pct + 3.0

    # Also verify humanize_club_mix_2bus records drift telemetry cleanly
    hum_out = tmp_path / "hum_fixed.wav"
    hum_res = humanize_club_mix_2bus(drifted, hum_out, target_genre="uk_garage")
    assert hum_res.long_horizon_compensated is True
    assert hum_res.long_horizon_hf_drift_db < -2.0


def test_wave8_clap2_batch_scorer_and_neural_best_of_n_ranking(tmp_path: Path) -> None:
    """Batch CLAP2-L + TuneJury scorer and rank_synthesis_candidates Neural BoN + drift penalty."""
    cand_a = _make_club_wav(tmp_path / "cand_a.wav", duration_sec=16.0, hf_decay=True)
    cand_b = _make_club_wav(tmp_path / "cand_b.wav", duration_sec=16.0, hf_decay=False)

    mock_clip = _MockOpenClip(
        audio_vecs=[[0.2, 0.98, 0.0], [0.99, 0.14, 0.0]],
        text_vec=[1.0, 0.0, 0.0],
    )
    items = score_clap2_candidate_batch(
        [cand_a, cand_b],
        text_prompt="UK garage 132 BPM rolling sub",
        crate_centroid=[1.0, 0.0, 0.0],
        kept_centroid=[1.0, 0.0, 0.0],
        killed_centroid=[0.0, 1.0, 0.0],
        open_clip_module=mock_clip,
        torch_module=_MockTorch(),
        max_segments=1,
    )
    assert len(items) == 2
    assert items[0].source == "clap2_l_open_clip"
    assert (items[1].crate_sim or 0.0) > (items[0].crate_sim or 0.0)
    assert (items[1].taste_margin or 0.0) > (items[0].taste_margin or 0.0)

    # Pooled reference embedding extractor
    mock_clip_emb = _MockOpenClip(
        audio_vecs=[[1.0, 0.0, 0.0], [0.8, 0.6, 0.0]],
        text_vec=[1.0, 0.0, 0.0],
    )
    emb_res = extract_clap2_pooled_embeddings(
        [cand_a, cand_b],
        open_clip_module=mock_clip_emb,
        torch_module=_MockTorch(),
        max_segments=1,
    )
    assert emb_res["source"] == "clap2_l_open_clip"
    assert emb_res["track_count"] == 2
    assert len(emb_res["centroid"]) == 3
    assert abs(float(np.linalg.norm(emb_res["centroid"])) - 1.0) < 1e-4

    # Modal worker wrappers (local path mode)
    worker_rank = execute_modal_clap2_batch_rank(
        candidate_audio_paths=[cand_a, cand_b],
        text_prompt="UKG club",
        cache_dir=tmp_path / "empty_cache",
    )
    assert worker_rank["num_candidates"] == 2
    assert worker_rank["is_fallback"] is True

    worker_emb = execute_modal_clap2_embeddings(
        audio_paths=[cand_a],
        cache_dir=tmp_path / "empty_cache",
    )
    assert worker_emb["centroid"] == []

    # rank_synthesis_candidates uses Neural BoN when neural_candidate_scores are supplied
    neural_scores = [
        {
            "index": 0,
            "source": "clap2_l_open_clip",
            "tunejury_score": 5.4,
            "text_sim": 0.45,
            "crate_sim": 0.40,
            "taste_margin": -0.20,
        },
        {
            "index": 1,
            "source": "clap2_l_open_clip",
            "tunejury_score": 8.9,
            "text_sim": 0.88,
            "crate_sim": 0.91,
            "taste_margin": 0.35,
        },
    ]
    best_idx, best_path, report = rank_synthesis_candidates(
        [cand_a, cand_b],
        target_genre="uk_garage",
        target_bpm=132.0,
        neural_candidate_scores=neural_scores,
    )
    assert best_idx == 1
    assert best_path == cand_b
    assert report["ranking_mode"] == "clap2_l_tunejury_gpu"
    assert "long_horizon_drift" in report["candidates"][0]["penalties"]
    assert report["candidates"][1]["tunejury_score"] == 8.9


def test_wave8_flash_loop_depth3_best_of_4_and_xl_sft_remix_routing(tmp_path: Path) -> None:
    """Flash uses --loop-depth 3, retries cleanly, runs Best-of-4, & remixes route to XL-SFT."""
    model_dir = tmp_path / "ace-music-flash"
    (model_dir / "lm-int8").mkdir(parents=True)
    (model_dir / "lm-int8" / "config.json").write_text("{}", encoding="utf-8")

    seen_cmds: list[list[str]] = []

    def _fake_run_cmd(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        if cmd[1:3] == ["service", "start"]:
            return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")
        if cmd[1] == "run" and "-o" in cmd:
            out_idx = cmd.index("-o") + 1
            _make_club_wav(Path(cmd[out_idx]), duration_sec=6.0)
            return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    out_wav = tmp_path / "flash_out.wav"
    ranking_out: dict[str, Any] = {}
    ok, err, mode, _ckpt = _run_acemusic_flash_cli(
        acemusic_bin="acemusic",
        model_dir=model_dir,
        source_wav_path=tmp_path / "missing_src.wav",
        output_wav_path=out_wav,
        prompt="UK garage 132 BPM club roller",
        duration_sec=60.0,
        checkpoint_id="ACE-Music/ACE-Music-V1-Flash",
        conditioning={
            "quality_mode": "master",
            "num_candidates": 4,
            "flash_loop_depth": 3,
            "target_genre": "uk_garage",
            "seed": 100,
        },
        ranking_out=ranking_out,
        run_cmd=_fake_run_cmd,
    )
    assert ok is True and err is None
    assert mode == "ace_music_v1_flash_gpu"
    start_cmd = seen_cmds[0]
    assert "--loop-depth" in start_cmd and start_cmd[start_cmd.index("--loop-depth") + 1] == "3"
    run_cmds = [c for c in seen_cmds if len(c) > 1 and c[1] == "run"]
    assert len(run_cmds) == 4
    assert ranking_out["num_candidates"] == 4
    assert ranking_out["flash_loop_depth"] == 3

    # Verify automatic retry without --loop-depth if an older CLI rejects the flag
    retry_cmds: list[list[str]] = []

    def _reject_loop_depth(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        retry_cmds.append(list(cmd))
        if cmd[1:3] == ["service", "start"] and "--loop-depth" in cmd:
            return subprocess.CompletedProcess(
                cmd, 2, stdout="", stderr="error: unrecognized arguments: --loop-depth 3"
            )
        if cmd[1] == "run" and "-o" in cmd:
            _make_club_wav(Path(cmd[cmd.index("-o") + 1]), duration_sec=6.0)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    retry_ranking: dict[str, Any] = {}
    ok_r, _, _, _ = _run_acemusic_flash_cli(
        acemusic_bin="acemusic",
        model_dir=model_dir,
        source_wav_path=tmp_path / "missing_src.wav",
        output_wav_path=tmp_path / "flash_retry.wav",
        prompt="UKG roller",
        duration_sec=60.0,
        checkpoint_id="ACE-Music/ACE-Music-V1-Flash",
        conditioning={"quality_mode": "studio", "num_candidates": 1},
        ranking_out=retry_ranking,
        run_cmd=_reject_loop_depth,
    )
    assert ok_r is True
    assert retry_ranking["flash_loop_depth"] is None
    assert "--loop-depth" not in retry_cmds[1]

    # Verify Flash audio-to-audio remix auto-routes to ace_step_15_xl_sft when XL-SFT is cached
    cache_dir = tmp_path / "cache"
    sft_dir = cache_dir / "acestep-v15-xl-sft"
    sft_dir.mkdir(parents=True)
    (sft_dir / "config.json").write_text("{}", encoding="utf-8")
    src_audio = _make_club_wav(tmp_path / "remix_src.wav", duration_sec=4.0)

    from packages.contracts import SynthesisRequest

    req = SynthesisRequest(
        engine="ace_step_15_xl_sft",
        mode="cover",
        cover_strength=0.65,
        stage="full_render",
        duration_sec=30.0,
    )
    # Without CUDA, returns early with checkpoint_id pointing to XL-SFT (proving routing!)
    ok_sft, _reason, _mode, ckpt_id = _try_run_ace_step_15_xl_gpu(
        req,
        source_wav_path=src_audio,
        output_wav_path=tmp_path / "out_sft.wav",
        conditioning={"text_prompt": "UK garage remix"},
        cache_dir=cache_dir,
        resolved_engine="ace_music_v1_flash",
    )
    assert ok_sft is False
    assert "xl-sft" in ckpt_id.lower()


def test_wave8_stemfx_4stem_outputs_director_quality_mode_and_workflow(tmp_path: Path) -> None:
    """StemFX writes real 4-stem outputs, Director honors quality_mode, & workflow stays safe."""
    stems = {
        role: _make_club_wav(tmp_path / f"in_{role}.wav", duration_sec=4.0)
        for role in ("drums", "bass", "vocals", "other")
    }
    ref = _make_club_wav(tmp_path / "ref.wav", duration_sec=4.0)
    out_stems_dir = tmp_path / "stemfx_stems"
    res = apply_stemfx_transfer(
        stems,
        [ref],
        [1.0],
        tmp_path / "stemfx_mix.wav",
        target_genre="uk_garage",
        output_stems_dir=out_stems_dir,
    )
    assert res.applied is True
    assert set(res.output_stem_paths.keys()) == {"drums", "bass", "vocals", "other"}
    for role, p_str in res.output_stem_paths.items():
        assert Path(p_str).is_file(), f"Missing StemFX stem output for {role}"

    # Taste learner backward-compatible CLAP2 centroid serialization
    prior = GenreLearnedPriors(
        genre="uk_garage",
        kept_count=3,
        clap2_kept_centroid=[0.6, 0.8],
        clap2_killed_centroid=[0.0, 1.0],
    )
    prof = LearnedProducerProfile(
        total_ratings=3,
        total_keeps=3,
        global_clap2_kept_centroid=(0.6, 0.8),
        genres={"uk_garage": prior},
    )
    rehydrated = LearnedProducerProfile.from_dict(prof.to_dict())
    assert rehydrated.genres["uk_garage"].clap2_kept_centroid == [0.6, 0.8]
    assert rehydrated.global_clap2_kept_centroid == (0.6, 0.8)

    # Crate DNA local calibration with clap2_embeddings_extractor
    dna = calibrate_genre_crate_dna(
        [ref],
        genre="uk_garage",
        clap2_embeddings_extractor=lambda _paths: [3.0, 4.0],
    )
    assert dna.clap2_centroid == [0.6, 0.8]

    # Director plan honors explicit quality_mode="master"
    brief = plan_director_brief(
        target_genre="uk_garage",
        quality_mode="master",
        use_gemini=False,
    )
    assert brief.quality_mode == "master"

    # Workflow guardrails: DIR_QUALITY_MODE + docs/crate_dna.json + zero schedule + inputs <= 25
    wf_path = Path(".github/workflows/autopilot_session.yml")
    wf_text = wf_path.read_text(encoding="utf-8")
    wf_doc = yaml.safe_load(wf_text)
    on_block = wf_doc.get("on", wf_doc.get(True, {}))
    assert "schedule" not in on_block
    wd_inputs = on_block.get("workflow_dispatch", {}).get("inputs", {})
    assert len(wd_inputs) <= 25
    assert "DIR_QUALITY_MODE" in wf_text
    assert "--quality-mode" in wf_text
    assert "docs/crate_dna.json" in wf_text
    assert "MODAL_REMOTE_TIMEOUT_SEC" in wf_text
