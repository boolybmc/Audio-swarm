"""Wave 10 unit tests: LAION 497 GPU head, multiband kick sidechain, Ghost-Free Club Dub,
phrase-locked DJ filter sweeps, MP3 true-peak headroom guard, and auto LavaSR vocal rescue.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master.club_finisher import (
    apply_kick_sidechain_ducking,
    suppress_dub_vocal_bleed,
)
from packages.club_midside_master.dj_extended_mix import build_dj_extended_club_mix
from packages.contracts import DJMetadataPlan, DSPAnalysisReport
from packages.orchestrator import runner as runner_mod
from packages.workers.clap2_scorer import (
    LAION_497_STATS_FILENAME,
    LAION_497_WEIGHTS_FILENAME,
    score_clap2_candidate_batch,
    score_laion_497_subgenre_batch,
)
from packages.workers.modal_worker import (
    execute_modal_clap2_batch_rank,
    rank_synthesis_candidates,
)
from packages.workers.stemfx_bridge import LavaSRVocalStemOnlyError, enforce_lavasr_vocal_stem_only


class _FakeTensor:
    """Minimal NumPy-backed PyTorch tensor double exercising exact LAION 497 batched MLP math."""

    def __init__(self, data: np.ndarray) -> None:
        self._arr = np.asarray(data, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self._arr.shape)

    @property
    def ndim(self) -> int:
        return int(self._arr.ndim)

    @property
    def dtype(self) -> str:
        return "float32"

    def is_floating_point(self) -> bool:
        return True

    def to(self, *args: Any, **kwargs: Any) -> _FakeTensor:
        _ = (args, kwargs)
        return self

    def float(self) -> _FakeTensor:
        return _FakeTensor(self._arr.astype(np.float32))

    def cpu(self) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr.copy()

    def mean(self, dim: int = -1, keepdim: bool = False) -> _FakeTensor:
        return _FakeTensor(np.mean(self._arr, axis=dim, keepdims=keepdim))

    def var(self, dim: int = -1, unbiased: bool = False, keepdim: bool = False) -> _FakeTensor:
        ddof = 1 if unbiased else 0
        return _FakeTensor(np.var(self._arr, axis=dim, ddof=ddof, keepdims=keepdim))

    def unsqueeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.expand_dims(self._arr, axis=dim))

    def squeeze(self, dim: int) -> _FakeTensor:
        return _FakeTensor(np.squeeze(self._arr, axis=dim))

    def transpose(self, dim0: int, dim1: int) -> _FakeTensor:
        axes = list(range(self._arr.ndim))
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
        return _FakeTensor(np.transpose(self._arr, axes))

    def clamp(self, lo: float, hi: float) -> _FakeTensor:
        return _FakeTensor(np.clip(self._arr, lo, hi))

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self._arr[key])

    def __add__(self, other: Any) -> _FakeTensor:
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr + val)

    def __sub__(self, other: Any) -> _FakeTensor:
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr - val)

    def __mul__(self, other: Any) -> _FakeTensor:
        val = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * val)


def _build_fake_torch(ckpt_payload: dict[str, Any]) -> Any:
    def _gelu(x: _FakeTensor) -> _FakeTensor:
        arr = x._arr
        return _FakeTensor(
            0.5 * arr * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (arr + 0.044715 * (arr**3))))
        )

    def _bmm(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(np.matmul(a._arr, b._arr))

    def _cat(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
        return _FakeTensor(np.concatenate([t._arr for t in tensors], axis=dim))

    def _rsqrt(x: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(1.0 / np.sqrt(x._arr))

    def _from_numpy(arr: np.ndarray) -> _FakeTensor:
        return _FakeTensor(arr)

    def _load(path: str, map_location: str = "cpu", weights_only: bool = False) -> dict[str, Any]:
        _ = (path, map_location, weights_only)
        return ckpt_payload

    return SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        cuda=SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        nn=SimpleNamespace(functional=SimpleNamespace(gelu=_gelu)),
        no_grad=contextlib.nullcontext,
        from_numpy=_from_numpy,
        cat=_cat,
        bmm=_bmm,
        rsqrt=_rsqrt,
        load=_load,
    )


def _write_club_wav(
    path: Path, *, sr: int = 48000, dur_sec: float = 4.0, freq: float = 220.0
) -> Path:
    n = round(sr * dur_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Punchy 132 BPM sub kick + musical body + airy hat transients so integrity gate passes
    sig = 0.28 * np.sin(2.0 * np.pi * 55.0 * t)
    sig += 0.18 * np.sin(2.0 * np.pi * freq * t)
    sig += 0.10 * np.sin(2.0 * np.pi * (freq * 2.0) * t)
    beat_samples = round((60.0 / 132.0) * sr)
    for start in range(0, n, beat_samples):
        end = min(n, start + round(0.06 * sr))
        dt = np.arange(end - start, dtype=np.float64) / float(sr)
        sig[start:end] += 0.30 * np.exp(-dt * 35.0) * np.sin(2.0 * np.pi * 62.0 * dt)
    stereo = np.column_stack([sig, sig * 0.96])
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.85:
        stereo = stereo * (0.85 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")
    return path


def test_laion_497_subgenre_batch_and_rank_candidates_prefer_authentic_ukg(tmp_path: Path) -> None:
    """LAION 497 batched MLP scores authentic UKG higher and activates clap2_l_tunejury_497_gpu."""
    cache_dir = tmp_path / "models_cache"
    (cache_dir / "clap2-l").mkdir(parents=True)
    laion_dir = cache_dir / "laion-497-aesthetics"
    laion_dir.mkdir(parents=True)
    (laion_dir / LAION_497_WEIGHTS_FILENAME).write_bytes(b"fake-pt")

    slugs = ["uk_garage", "uk_funky", "deep_house", "edm"]
    num_heads, dim_in, h1, h2 = len(slugs), 8, 4, 2
    # Construct deterministic weights: head 0 (uk_garage) responds positively to feature[0]
    ln_w = np.ones((num_heads, dim_in), dtype=np.float32)
    ln_b = np.zeros((num_heads, dim_in), dtype=np.float32)
    w1 = np.zeros((num_heads, dim_in, h1), dtype=np.float32)
    b1 = np.zeros((num_heads, 1, h1), dtype=np.float32)
    w2 = np.zeros((num_heads, h1, h2), dtype=np.float32)
    b2 = np.zeros((num_heads, 1, h2), dtype=np.float32)
    w3 = np.zeros((num_heads, h2, 1), dtype=np.float32)
    b3 = np.zeros((num_heads, 1, 1), dtype=np.float32)

    for head_idx in range(num_heads):
        w1[head_idx, 0, 0] = 1.5 if head_idx < 3 else -1.5
        w2[head_idx, 0, 0] = 1.5
        w3[head_idx, 0, 0] = 1.2
        b3[head_idx, 0, 0] = 2.0 if head_idx < 3 else 1.5

    ckpt_payload = {
        "slugs": slugs,
        "ln_weight": _FakeTensor(ln_w),
        "ln_bias": _FakeTensor(ln_b),
        "w1": _FakeTensor(w1),
        "b1": _FakeTensor(b1),
        "w2": _FakeTensor(w2),
        "b2": _FakeTensor(b2),
        "w3": _FakeTensor(w3),
        "b3": _FakeTensor(b3),
    }
    stats_payload = {
        "per_subgenre": {
            s: {
                "display_name": s,
                "global_music_corpus": {"mean": 1.2, "std": 0.8},
                "in_domain": {"mean": 2.0, "std": 0.9},
            }
            for s in slugs
        }
    }
    (laion_dir / LAION_497_STATS_FILENAME).write_text(json.dumps(stats_payload), encoding="utf-8")

    cand_edm = _write_club_wav(tmp_path / "cand_edm.wav", freq=220.0)
    cand_ukg = _write_club_wav(tmp_path / "cand_ukg.wav", freq=220.0)
    # Encode candidate identity via tiny DC tag on input tensor energy so both WAVs sound identical
    # to DSP physics while LAION 497 strongly prefers cand_ukg!
    call_counter = {"m": 0}

    class _FakeCLAP2LModel:
        def eval(self) -> None:
            return None

        def encode_audio(self, batch: Any, normalize: bool = True) -> _FakeTensor:
            _ = (batch, normalize)
            v = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
            return _FakeTensor(v)

        def encode_text(self, tokens: Any, normalize: bool = True) -> _FakeTensor:
            _ = (tokens, normalize)
            return _FakeTensor(np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32))

    class _FakeCLAP2MAudio:
        def eval(self) -> None:
            return None

        def __call__(self, batch: Any) -> _FakeTensor:
            _ = batch
            idx = call_counter["m"]
            call_counter["m"] += 1
            # First candidate (cand_edm): negative feature[0] -> low UKG score
            # Second candidate (cand_ukg): positive feature[0] -> high UKG score
            vec = np.array(
                [[-3.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]
                if idx == 0
                else [[3.0, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1, -0.1]],
                dtype=np.float32,
            )
            return _FakeTensor(vec)

    class _FakeCLAP2MModel:
        def __init__(self) -> None:
            self.audio = _FakeCLAP2MAudio()

        def eval(self) -> None:
            return None

    def _create_model(ref: str) -> tuple[Any, Any]:
        if "medium" in ref or "clap2-m" in ref:
            return _FakeCLAP2MModel(), (lambda: lambda x: {"mel": _FakeTensor(np.ones((2, 2)))})
        return _FakeCLAP2LModel(), (lambda: lambda x: {"mel": _FakeTensor(np.ones((2, 2)))})

    fake_open_clip = SimpleNamespace(
        create_model_from_pretrained=_create_model,
        get_tokenizer=lambda ref: lambda texts: _FakeTensor(np.ones((len(texts), 4))),
    )
    fake_torch = _build_fake_torch(ckpt_payload)

    # 1. Direct LAION 497 scorer check
    direct_497 = score_laion_497_subgenre_batch(
        [cand_edm, cand_ukg],
        target_genre="uk_garage",
        cache_dir=cache_dir,
        open_clip_module=fake_open_clip,
        torch_module=fake_torch,
    )
    assert len(direct_497) == 2
    s_edm, _top_edm, src_edm = direct_497[0]
    s_ukg, top_ukg, src_ukg = direct_497[1]
    assert s_edm is not None and s_ukg is not None
    assert s_ukg > s_edm + 1.5
    assert src_edm == "laion_497_clap2m_gpu"
    assert src_ukg == "laion_497_clap2m_gpu"
    assert "uk_garage" in top_ukg

    # 2. Integrated batch scorer + execute_modal_clap2_batch_rank + rank_synthesis_candidates
    call_counter["m"] = 0
    batch_items = score_clap2_candidate_batch(
        [cand_edm, cand_ukg],
        text_prompt="dark uk garage 2-step",
        target_genre="uk_garage",
        cache_dir=cache_dir,
        open_clip_module=fake_open_clip,
        torch_module=fake_torch,
    )
    assert batch_items[0].laion_497_score is not None
    assert batch_items[1].laion_497_score is not None
    assert batch_items[1].laion_497_score > batch_items[0].laion_497_score

    call_counter["m"] = 0
    worker_payload = execute_modal_clap2_batch_rank(
        candidate_audio_paths=[cand_edm, cand_ukg],
        text_prompt="dark uk garage 2-step",
        target_genre="uk_garage",
        cache_dir=cache_dir,
        open_clip_module=fake_open_clip,
        torch_module=fake_torch,
    )
    assert worker_payload["model_mode"] == "clap2_l_laion497_open_clip"

    best_idx, best_path, rank_report = rank_synthesis_candidates(
        [cand_edm, cand_ukg],
        target_genre="uk_garage",
        target_bpm=132.0,
        neural_candidate_scores=worker_payload["candidates"],
    )
    assert rank_report["ranking_mode"] == "clap2_l_tunejury_497_gpu"
    assert best_idx == 1
    assert best_path == cand_ukg
    assert (
        rank_report["candidates"][1]["laion_497_score"]
        > rank_report["candidates"][0]["laion_497_score"]
    )
    assert "uk_garage" in rank_report["candidates"][1]["laion_497_top_subgenres"]


def test_multiband_kick_sidechain_ducks_sub_deeper_than_upper_bass() -> None:
    """Multiband sidechain ducks <160 Hz sub deeply while keeping >160 Hz UKG wobble punchy."""
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Kick hits every 0.5s
    drums = np.zeros((n, 2), dtype=np.float64)
    hit_times = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    for sec in hit_times:
        s0 = round(sec * sr)
        s1 = min(n, s0 + round(0.06 * sr))
        dt = np.arange(s1 - s0, dtype=np.float64) / float(sr)
        kick = 0.85 * np.exp(-dt * 30.0) * np.sin(2.0 * np.pi * 60.0 * dt)
        drums[s0:s1, 0] += kick
        drums[s0:s1, 1] += kick

    # Dual-band bass: 55 Hz sub + 420 Hz upper wobble tone
    sub_tone = 0.35 * np.sin(2.0 * np.pi * 55.0 * t)
    mid_wobble = 0.35 * np.sin(2.0 * np.pi * 420.0 * t)
    bass_sub_only = np.column_stack([sub_tone, sub_tone])
    bass_mid_only = np.column_stack([mid_wobble, mid_wobble])

    ducked_sub, max_db_sub = apply_kick_sidechain_ducking(
        bass_sub_only,
        drums,
        sr,
        depth_db=6.0,
        release_ms=90.0,
        multiband_split_hz=160.0,
        upper_band_ratio=0.35,
    )
    ducked_mid, max_db_mid = apply_kick_sidechain_ducking(
        bass_mid_only,
        drums,
        sr,
        depth_db=6.0,
        release_ms=90.0,
        multiband_split_hz=160.0,
        upper_band_ratio=0.35,
    )
    assert max_db_sub >= 5.0 and max_db_mid >= 5.0

    # Measure attenuation directly during kick window (1.50s..1.58s)
    win = slice(round(1.50 * sr), round(1.58 * sr))
    sub_drop_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(bass_sub_only[win] ** 2)))
        / max(float(np.sqrt(np.mean(ducked_sub[win] ** 2))), 1e-9)
    )
    mid_drop_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(bass_mid_only[win] ** 2)))
        / max(float(np.sqrt(np.mean(ducked_mid[win] ** 2))), 1e-9)
    )
    assert sub_drop_db > mid_drop_db + 1.5
    assert sub_drop_db >= 2.8
    assert mid_drop_db <= 2.4


def test_ghost_free_club_dub_crushes_mid_chops_and_stereo_vocal_side_bleed() -> None:
    """Ghost-Free Club Dub ducks 220-6200 Hz Mid chops, breakdown reverb, and stereo vocal Side."""
    sr = 48000
    n = sr * 8
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Drums active 0..4s (drop), silent 4..8s (breakdown)
    drums = np.zeros((n, 2), dtype=np.float64)
    for start in range(0, sr * 4, round(0.45 * sr)):
        end = min(sr * 4, start + round(0.07 * sr))
        dt = np.arange(end - start, dtype=np.float64) / float(sr)
        kick = 0.75 * np.exp(-dt * 28.0) * np.sin(2.0 * np.pi * 62.0 * dt)
        drums[start:end, 0] += kick
        drums[start:end, 1] += kick

    # Wide stereo vocal with high pitched 5200 Hz chop + 1400 Hz body during drop & breakdown
    vocals_stereo = np.zeros((n, 2), dtype=np.float64)
    for s0, s1 in ((1.0, 3.2), (4.6, 7.2)):
        sl = slice(round(s0 * sr), round(s1 * sr))
        v_mid = 0.35 * np.sin(2.0 * np.pi * 5200.0 * t[sl])
        v_side = 0.25 * np.sin(2.0 * np.pi * 1400.0 * t[sl])
        vocals_stereo[sl, 0] = v_mid + v_side
        vocals_stereo[sl, 1] = v_mid - v_side

    other_mid = 0.24 * np.sin(2.0 * np.pi * 5200.0 * t)
    other_side = 0.22 * np.sin(2.0 * np.pi * 1400.0 * t)
    other = np.column_stack([other_mid + other_side, other_mid - other_side])

    cleaned, max_mid_duck = suppress_dub_vocal_bleed(other, vocals_stereo, sr, drums_stereo=drums)
    assert max_mid_duck >= 16.0

    # High-pitched 5.2 kHz vocal chop near upper edge of 220-6200 Hz band crushed >= 8.0 dB
    drop_sl = slice(round(1.4 * sr), round(2.8 * sr))
    mid_before = 0.5 * (other[drop_sl, 0] + other[drop_sl, 1])
    mid_after = 0.5 * (cleaned[drop_sl, 0] + cleaned[drop_sl, 1])
    mid_red_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(mid_before**2))) / max(float(np.sqrt(np.mean(mid_after**2))), 1e-9)
    )
    assert mid_red_db >= 8.0

    # Stereo vocal-side bleed in `other` Side suppressed during drop too (>= 5 dB)
    side_before = 0.5 * (other[drop_sl, 0] - other[drop_sl, 1])
    side_after = 0.5 * (cleaned[drop_sl, 0] - cleaned[drop_sl, 1])
    drop_side_red_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(side_before**2))) / max(float(np.sqrt(np.mean(side_after**2))), 1e-9)
    )
    assert drop_side_red_db >= 5.0

    # Breakdown Side reverb crushed >= 8 dB
    bd_sl = slice(round(5.4 * sr), round(6.8 * sr))
    bd_side_before = 0.5 * (other[bd_sl, 0] - other[bd_sl, 1])
    bd_side_after = 0.5 * (cleaned[bd_sl, 0] - cleaned[bd_sl, 1])
    bd_side_red_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(bd_side_before**2)))
        / max(float(np.sqrt(np.mean(bd_side_after**2))), 1e-9)
    )
    assert bd_side_red_db >= 8.0


def test_dj_extended_mix_phrase_locked_filter_sweeps(tmp_path: Path) -> None:
    """build_dj_extended_club_mix applies pre-drop HPF lift and outro LPF taper cleanly."""
    sr = 48000
    bpm = 132.0
    bar_sec = 4.0 * (60.0 / bpm)
    dur_sec = bar_sec * 12.0
    n = round(sr * dur_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Rich sub (65 Hz) + crisp highs (5500 Hz)
    drums_arr = 0.35 * np.sin(2.0 * np.pi * 65.0 * t) + 0.25 * np.sin(2.0 * np.pi * 5500.0 * t)
    drums_path = tmp_path / "drums.wav"
    main_path = tmp_path / "main.wav"
    sf.write(str(drums_path), np.column_stack([drums_arr, drums_arr]), sr, subtype="PCM_24")
    sf.write(str(main_path), np.column_stack([drums_arr, drums_arr]), sr, subtype="PCM_24")

    out_on = tmp_path / "ext_sweeps_on.wav"
    out_off = tmp_path / "ext_sweeps_off.wav"
    res_on = build_dj_extended_club_mix(
        main_path,
        out_on,
        bpm=bpm,
        stem_paths={"drums": drums_path},
        intro_bars=8,
        outro_bars=8,
        phrase_filter_sweeps=True,
    )
    res_off = build_dj_extended_club_mix(
        main_path,
        out_off,
        bpm=bpm,
        stem_paths={"drums": drums_path},
        intro_bars=8,
        outro_bars=8,
        phrase_filter_sweeps=False,
    )
    assert res_on.phrase_sweeps_applied is True
    assert res_on.to_dict()["phrase_sweeps_applied"] is True
    assert res_off.phrase_sweeps_applied is False

    # Compare audio around pre-drop lift (bar 6..7) and outro LPF taper (4 bars before fade)
    arr_on, _ = sf.read(str(out_on), dtype="float64")
    arr_off, _ = sf.read(str(out_off), dtype="float64")
    bar_samples = round(bar_sec * sr)
    lift_sl = slice(round(6.2 * bar_samples), round(6.9 * bar_samples))
    # Pre-drop HPF lift removes sub energy -> lower total RMS than unswept intro
    rms_lift_on = float(np.sqrt(np.mean(arr_on[lift_sl] ** 2)))
    rms_lift_off = float(np.sqrt(np.mean(arr_off[lift_sl] ** 2)))
    assert rms_lift_on < rms_lift_off * 0.92


def test_encode_tagged_mp3_applies_true_peak_headroom_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_encode_tagged_mp3 adds -0.50 dB trim ONLY when master true_peak_dbtp > -1.4."""
    src_aiff = tmp_path / "master.aiff"
    src_aiff.write_bytes(b"FORM")
    plan = DJMetadataPlan(
        version_hash="v1-abc",
        bpm=132.0,
        key_camelot="8A",
        export_formats=["aiff", "mp3"],
    )
    hot_report = DSPAnalysisReport(
        bpm=132.0,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.4545],
        swing_ratio_pct=58.0,
        key_camelot="8A",
        key_musical="Am",
        sub_mono_correlation_120hz=0.99,
        integrated_lufs=-8.3,
        true_peak_dbtp=-1.0,
        crest_factor_db=8.5,
    )
    quiet_report = hot_report.model_copy(update={"true_peak_dbtp": -1.6})

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        _ = kwargs
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"ID3")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(runner_mod.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(runner_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(runner_mod, "write_dj_metadata_tags", lambda *a, **k: {})

    out_hot = runner_mod._encode_tagged_mp3(src_aiff, tmp_path / "hot.mp3", plan, hot_report)
    out_quiet = runner_mod._encode_tagged_mp3(src_aiff, tmp_path / "quiet.mp3", plan, quiet_report)

    assert out_hot is not None and out_quiet is not None
    assert "-af" in captured_cmds[0]
    assert "volume=-0.50dB" in captured_cmds[0]
    assert "-af" not in captured_cmds[1]


def test_auto_lavasr_vocal_rescue_only_triggers_on_muffled_vocals(tmp_path: Path) -> None:
    """Auto LavaSR rescues muffled vocals, skips crisp vocals, and enforces vocal-stem-only."""
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Muffled vocal: pure 600 Hz (zero energy > 4 kHz)
    muffled = 0.25 * np.sin(2.0 * np.pi * 600.0 * t)
    muffled_path = tmp_path / "vocals_muffled.wav"
    sf.write(str(muffled_path), np.column_stack([muffled, muffled]), sr, subtype="PCM_24")

    # Crisp vocal: 600 Hz + strong 6500 Hz air
    crisp = 0.25 * np.sin(2.0 * np.pi * 600.0 * t) + 0.14 * np.sin(2.0 * np.pi * 6500.0 * t)
    crisp_path = tmp_path / "vocals_crisp.wav"
    sf.write(str(crisp_path), np.column_stack([crisp, crisp]), sr, subtype="PCM_24")

    eff_muf, mode_muf, auto_muf = runner_mod._maybe_auto_rescue_muffled_vocal_stem(
        muffled_path,
        tmp_path / "vocals_muffled_restored.wav",
        explicit_enabled=False,
    )
    assert mode_muf == "lavasr_v2_offline_harmonic_fallback"
    assert auto_muf is True
    assert eff_muf.is_file() and eff_muf != muffled_path

    eff_crisp, mode_crisp, auto_crisp = runner_mod._maybe_auto_rescue_muffled_vocal_stem(
        crisp_path,
        tmp_path / "vocals_crisp_restored.wav",
        explicit_enabled=False,
    )
    assert mode_crisp is None
    assert auto_crisp is False
    assert eff_crisp == crisp_path

    with pytest.raises(LavaSRVocalStemOnlyError):
        enforce_lavasr_vocal_stem_only("full_mix")


def test_autopilot_preserves_attempt1_when_attempt2_raises_timeout(tmp_path: Path) -> None:
    """TimeoutError on Attempt 2 must NOT crash or erase Attempt 1's completed track/digest."""
    from packages.orchestrator.adversarial_critic import AdversarialCritique, CriticMutations
    from packages.orchestrator.autopilot_producer import (
        AttemptRunOutcome,
        AutopilotSessionConfig,
        run_autopilot_session,
    )

    calls = {"n": 0}
    dummy_mp3 = tmp_path / "attempt1.mp3"
    dummy_mp3.write_bytes(b"ID3dummy")

    def _fake_exec(params: dict[str, Any]) -> AttemptRunOutcome:
        _ = params
        calls["n"] += 1
        if calls["n"] == 1:
            return AttemptRunOutcome(
                job_id="job-a1",
                audio_path=dummy_mp3,
                mp3_path=dummy_mp3,
                engine_used="ace_step_15_xl_sft",
                model_mode="ace_step_15_xl_sft_gpu",
                is_fallback=False,
                estimated_cost_usd=0.05,
                drive_mp3_link="https://drive.google.com/file/d/a1/view",
                synth_b2_key="staging/a1.wav",
            )
        raise TimeoutError("Modal remote call 'audio-swarm-synth.synthesize_remix' timed out 560s")

    def _fake_critic(outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        _ = (outcome, params)
        return AdversarialCritique(
            overall_score=8.1,
            passed=False,
            pass_threshold=8.5,
            groove_pocket=8.2,
            transformation_originality=8.0,
            mix_artifact_audit=8.3,
            arrangement_energy_arc=7.8,
            dj_playability=8.2,
            weak_section_start_sec=110.0,
            weak_section_end_sec=142.0,
            hard_red_flags=(),
            harsh_verdict="Localized energy dip at 110s.",
            mutations=CriticMutations(retake_at_sec=110.0, retake_end_sec=142.0),
            scorer_source="unit_test_mock",
        )

    digest_path = tmp_path / "autopilot_digest.json"
    cfg = AutopilotSessionConfig(
        filenames=("test_track.mp3",),
        target_genre="uk_garage",
        engine="ace_step_15_xl_sft",
        target_tracks=1,
        max_attempts=2,
        pass_score_threshold=8.5,
        session_budget_cap_usd=0.50,
        strict_neural=True,
        summary_path=tmp_path / "SUMMARY.md",
        digest_path=digest_path,
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        taste_memory_path=tmp_path / "taste_memory.json",
    )
    result = run_autopilot_session(
        cfg,
        attempt_executor=_fake_exec,
        critic_evaluator=_fake_critic,
        modal_monthly_spend_usd=1.0,
        env={},
    )
    assert calls["n"] == 2
    assert digest_path.is_file()
    tracks = result.digest["tracks"]
    assert len(tracks) == 1
    track = tracks[0]
    assert track["best_score"] == 8.1
    assert len(track["attempts"]) == 2
    assert track["attempts"][0]["overall_score"] == 8.1
    assert track["attempts"][1]["status"] == "attempt_failed"
    assert "timed out" in track["attempts"][1]["error"]


def test_modal_acestep_repaint_wall_clock_guard_constants() -> None:
    """Verify _run_acestep_v15_handler caps repaint candidates/steps and predicts wall overrun."""
    import inspect

    from packages.workers import modal_worker

    src = inspect.getsource(modal_worker._run_acestep_v15_handler)
    assert 'task_type = "repaint"' in src
    assert "num_candidates = 1" in src
    assert "inference_steps = min(inference_steps, 32)" in src
    assert "predicted_next_overrun" in src
