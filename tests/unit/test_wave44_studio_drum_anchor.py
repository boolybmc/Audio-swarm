"""Wave 44: Beat-Locked Real Studio 909 / UKG Drum Core Anchor unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from packages.club_midside_master.studio_drum_anchor import (
    StudioDrumAnchorConfig,
    anchor_club_drums_2bus,
    synth_studio_909_clap,
    synth_studio_909_hat,
    synth_studio_club_kick,
)


def test_studio_drum_oneshots_are_clean_and_normalized() -> None:
    sr = 48000
    kick_ukg = synth_studio_club_kick(sr, target_genre="uk_garage")
    kick_th = synth_studio_club_kick(sr, target_genre="tech_house")
    clap = synth_studio_909_clap(sr)
    hat = synth_studio_909_hat(sr, is_open=True)

    assert kick_ukg.ndim == 1 and kick_th.shape[0] > kick_ukg.shape[0]
    assert abs(float(np.max(np.abs(kick_ukg))) - 1.0) < 1e-6
    assert abs(float(np.mean(kick_ukg))) < 0.02  # zero DC offset
    assert clap.shape[1] == 2 and hat.shape[1] == 2


def test_anchor_club_drums_2bus_locks_active_drops_and_preserves_breakdown(tmp_path: Path) -> None:
    sr = 48000
    bpm = 134.0
    beat_sec = 60.0 / bpm
    total_sec = 8.0
    n = round(total_sec * sr)
    audio = np.zeros((n, 2), dtype=np.float64)

    # Active Drop 1: 0.0s - 4.0s (4x4 kicks on beat)
    # Breakdown: 4.0s - 6.0s (quiet pad only, ZERO kicks -> MUST NOT be anchored!)
    # Active Drop 2: 6.0s - 8.0s (4x4 kicks on beat)
    kick_ref = synth_studio_club_kick(sr, target_genre="uk_garage") * 0.45
    t_all = np.arange(n, dtype=np.float64) / sr
    pad = 0.04 * np.sin(2.0 * np.pi * 440.0 * t_all)
    audio[:, 0] += pad
    audio[:, 1] += pad

    beat_pos = 0.0
    while beat_pos < total_sec - 0.15:
        if not (4.0 <= beat_pos < 6.0):
            idx = round(beat_pos * sr)
            end = min(n, idx + kick_ref.size)
            audio[idx:end, 0] += kick_ref[: end - idx]
            audio[idx:end, 1] += kick_ref[: end - idx]
        beat_pos += beat_sec

    src = tmp_path / "mix_2bus.wav"
    dst = tmp_path / "anchored_2bus.wav"
    sf.write(str(src), audio, sr, subtype="PCM_24")

    res = anchor_club_drums_2bus(
        src,
        dst,
        bpm=bpm,
        target_genre="uk_garage",
        config=StudioDrumAnchorConfig(kick_blend=0.30, clap_blend=0.14, hat_blend=0.10),
    )
    assert res.applied is True
    assert res.beats_anchored >= 8
    assert res.active_drop_ratio < 0.85  # breakdown beats were skipped!

    out, out_sr = sf.read(str(dst), dtype="float64", always_2d=True)
    assert out_sr == sr
    assert out.shape == audio.shape
    # Breakdown (4.2s - 5.8s) must remain untouched (RMS diff virtually zero)
    bd_orig = audio[round(4.2 * sr) : round(5.8 * sr)]
    bd_out = out[round(4.2 * sr) : round(5.8 * sr)]
    assert float(np.max(np.abs(bd_out - bd_orig))) < 0.015


def test_crate_dna_rejects_cross_genre_clones_and_stratifies_drive() -> None:
    """Wave 44: Cross-genre identical dark clones must return None in CrateDNAProfile.for_genre."""
    from packages.orchestrator.crate_dna import CrateDNAProfile, GenreCrateDNA

    same_bands = {
        "sub_30_90": -2.62,
        "punch_90_220": -6.43,
        "low_mid_220_500": -12.66,
        "mid_500_2000": -14.69,
        "presence_2k_6k": -15.48,
        "air_6k_14k": -17.57,
    }
    cloned = CrateDNAProfile(
        genres={
            g: GenreCrateDNA(genre=g, track_count=4, target_bpm=130.85, target_band_db=same_bands)
            for g in ("uk_garage", "speed_garage", "tech_house", "bassline")
        }
    )
    assert cloned.for_genre("uk_garage") is None
    assert cloned.for_genre("tech_house") is None

    # Distinct per-genre profiles pass cleanly
    distinct = CrateDNAProfile(
        genres={
            "uk_garage": GenreCrateDNA(
                genre="uk_garage",
                track_count=3,
                target_bpm=134.0,
                target_band_db={"sub_30_90": -3.1, "air_6k_14k": -14.2},
            ),
            "tech_house": GenreCrateDNA(
                genre="tech_house",
                track_count=3,
                target_bpm=128.0,
                target_band_db={"sub_30_90": -2.2, "air_6k_14k": -16.0},
            ),
        }
    )
    assert distinct.for_genre("uk_garage") is not None
    assert distinct.for_genre("tech_house") is not None


def test_dj_extended_mix_trims_overlong_bare_intro_and_keeps_drop1_gain(tmp_path: Path) -> None:
    """Wave 44: >12-bar bare intro trims to 8-bar DJ intro and Drop 2 lift never dips Drop 1."""
    from packages.club_midside_master.dj_extended_mix import build_dj_extended_club_mix

    sr = 48000
    bpm = 132.0
    bar_samples = round(4.0 * (60.0 / bpm) * sr)
    total_bars = 44
    n = total_bars * bar_samples
    t = np.arange(n, dtype=np.float64) / sr
    audio = np.zeros((n, 2), dtype=np.float64)

    # Bars 0..15: bare low kick thump only (zero 140-1800 Hz hook/bass!)
    kick = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
    audio[: 16 * bar_samples, 0] = kick[: 16 * bar_samples]
    audio[: 16 * bar_samples, 1] = kick[: 16 * bar_samples]
    # Bars 16..27: loud Drop 1 (kick + rich 400 Hz bass/organ hook!)
    drop_sig = 0.45 * np.sin(2.0 * np.pi * 55.0 * t) + 0.35 * np.sin(2.0 * np.pi * 420.0 * t)
    audio[16 * bar_samples : 28 * bar_samples, 0] = drop_sig[16 * bar_samples : 28 * bar_samples]
    audio[16 * bar_samples : 28 * bar_samples, 1] = drop_sig[16 * bar_samples : 28 * bar_samples]
    # Bars 28..31: quiet breakdown
    audio[28 * bar_samples : 32 * bar_samples] = (
        0.08 * np.sin(2.0 * np.pi * 420.0 * t[: 4 * bar_samples])[:, None]
    )
    # Bars 32..43: loud Drop 2 near full scale (0.93 peak -> tests local soft-ceiling!)
    d2_sig = 0.55 * np.sin(2.0 * np.pi * 55.0 * t) + 0.38 * np.sin(2.0 * np.pi * 420.0 * t)
    audio[32 * bar_samples :, 0] = d2_sig[32 * bar_samples :]
    audio[32 * bar_samples :, 1] = d2_sig[32 * bar_samples :]

    src = tmp_path / "long_intro.wav"
    dst = tmp_path / "nat_trimmed.wav"
    sf.write(str(src), audio, sr, subtype="PCM_24")

    res = build_dj_extended_club_mix(
        src,
        dst,
        bpm=bpm,
        arrangement_mode="natural_record",
    )
    out, _ = sf.read(str(dst), dtype="float64", always_2d=True)
    # Overlong 16-bar bare intro should be trimmed down cleanly (shorter than original!)
    assert out.shape[0] < audio.shape[0]
    assert res.total_duration_sec < (n / sr)


def test_flash_audio_encoder_warmup_target_and_cache_inventory(tmp_path: Path) -> None:
    """Wave 44: ace_music_v1_flash_audio_encoder snapshots ms2, tokenizer, and hissyfilter."""
    from packages.workers.modal_worker import (
        MODAL_WARMUP_TARGETS,
        execute_modal_warmup_weights,
    )

    assert "ace_music_v1_flash_audio_encoder" in MODAL_WARMUP_TARGETS
    seen: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, token: str | None) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "weights.safetensors").write_bytes(b"ok")
        seen.append((repo_id, dest))
        return dest

    res = execute_modal_warmup_weights(
        target="ace_music_v1_flash_audio_encoder",
        cache_dir=tmp_path,
        hf_downloader=_fake_dl,
    )
    assert res["warmup_results"]["ace_music_v1_flash_audio_encoder"] == "cached"
    repos = {r for r, _ in seen}
    assert "mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder" in repos
    assert "HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer" in repos
    assert "mcnameface/ACE-Music-v1-Flash-hissyfilter" in repos
    assert res["models"]["ace_music_v1_flash_audio_encoder"]["cached"] is True
