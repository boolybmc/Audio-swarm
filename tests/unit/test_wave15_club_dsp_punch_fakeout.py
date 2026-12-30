"""Wave 15 tests: sub-harmonic projection, anti-AI vocal warmth, and pre-drop sub fakeout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master import (
    apply_bass_harmonic_warmth,
    apply_pre_drop_sub_fakeout,
    build_dj_extended_club_mix,
    humanize_club_stems_mixdown,
    polish_vocal_stem,
)


def _band_rms(stereo: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    nyq = 0.5 * float(sr)
    sos = signal.butter(2, [lo_hz / nyq, hi_hz / nyq], btype="bandpass", output="sos")
    filt = np.column_stack(
        [signal.sosfiltfilt(sos, stereo[:, 0]), signal.sosfiltfilt(sos, stereo[:, 1])]
    )
    return float(np.sqrt(np.mean(np.square(filt))) + 1e-12)


def _low_rms(stereo: np.ndarray, sr: int, cutoff_hz: float) -> float:
    nyq = 0.5 * float(sr)
    sos = signal.butter(2, cutoff_hz / nyq, btype="lowpass", output="sos")
    filt = np.column_stack(
        [signal.sosfiltfilt(sos, stereo[:, 0]), signal.sosfiltfilt(sos, stereo[:, 1])]
    )
    return float(np.sqrt(np.mean(np.square(filt))) + 1e-12)


def test_bass_sub_harmonic_projection_translates_pure_sub_while_keeping_sub_mono() -> None:
    """Pure 60 Hz sub gains 110-340 Hz upper-bass harmonics while <85 Hz stays pure mono."""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    # Slightly stereo-imbalanced 60 Hz pure sub (zero energy in 110-340 Hz originally)
    left = 0.55 * np.sin(2.0 * np.pi * 60.0 * t)
    right = 0.40 * np.sin(2.0 * np.pi * 60.0 * t + 0.15)
    bass_in = np.column_stack([left, right])

    no_proj = apply_bass_harmonic_warmth(bass_in, sr, drive=0.28, sub_harmonic_projection=0.0)
    with_proj = apply_bass_harmonic_warmth(bass_in, sr, drive=0.28, sub_harmonic_projection=0.35)

    ub_no_proj = _band_rms(no_proj, sr, 110.0, 340.0)
    ub_with_proj = _band_rms(with_proj, sr, 110.0, 340.0)
    assert ub_with_proj > ub_no_proj * 1.8
    assert ub_with_proj < 0.08

    # Verify <85 Hz sub remains strictly mono (zero L-R side difference)
    nyq = 0.5 * float(sr)
    sos_sub = signal.butter(2, 80.0 / nyq, btype="lowpass", output="sos")
    sub_l = signal.sosfiltfilt(sos_sub, with_proj[:, 0])
    sub_r = signal.sosfiltfilt(sos_sub, with_proj[:, 1])
    side_ratio = float(np.sqrt(np.mean(np.square(sub_l - sub_r)))) / max(
        float(np.sqrt(np.mean(np.square(0.5 * (sub_l + sub_r))))), 1e-9
    )
    assert side_ratio < 0.03
    assert np.all(np.isfinite(with_proj))


def test_polish_vocal_stem_tames_harsh_nasal_formant_and_adds_warm_chest() -> None:
    """Harsh 2 kHz AI-nasal vocal gets dynamically trimmed while warm chest stays rich."""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / float(sr)
    # Harsh AI-nasal vocal: strong 2000 Hz buzz relative to weak 320 Hz chest body
    harsh_mono = 0.08 * np.sin(2.0 * np.pi * 320.0 * t) + 0.35 * np.sin(2.0 * np.pi * 2000.0 * t)
    harsh_in = np.column_stack([harsh_mono, harsh_mono])
    harsh_out = polish_vocal_stem(harsh_in, sr)

    nasal_before = _band_rms(harsh_in, sr, 1600.0, 2500.0)
    nasal_after = _band_rms(harsh_out, sr, 1600.0, 2500.0)
    assert nasal_after < nasal_before * 0.94

    # Warm balanced vocal: strong 320 Hz chest body, minimal 2000 Hz nasal -> chest boosted cleanly
    warm_mono = 0.35 * np.sin(2.0 * np.pi * 320.0 * t) + 0.06 * np.sin(2.0 * np.pi * 2000.0 * t)
    warm_in = np.column_stack([warm_mono, warm_mono])
    warm_out = polish_vocal_stem(warm_in, sr)
    chest_before = _band_rms(warm_in, sr, 230.0, 420.0)
    chest_after = _band_rms(warm_out, sr, 230.0, 420.0)
    assert chest_after > chest_before * 1.03
    assert np.all(np.isfinite(warm_out))


def test_pre_drop_sub_fakeout_carves_sub_but_preserves_vocals_and_drop_impact() -> None:
    """2-beat pre-drop carve ducks <135 Hz sub cleanly while leaving 2.5 kHz hook intact."""
    sr = 48000
    bpm = 132.0
    beat_samples = round((60.0 / bpm) * sr)
    total_samples = 8 * beat_samples
    t = np.arange(total_samples, dtype=np.float64) / float(sr)
    sub = 0.45 * np.sin(2.0 * np.pi * 55.0 * t)
    hook = 0.20 * np.sin(2.0 * np.pi * 2500.0 * t)
    stereo = np.column_stack([sub + hook, sub + hook])

    drop_idx = 4 * beat_samples
    carved, applied = apply_pre_drop_sub_fakeout(
        stereo, sr, drop_sample_idx=drop_idx, bpm=bpm, carve_beats=2.0, depth_db=11.0
    )
    assert applied is True

    # Measure <135 Hz sub inside the last beat right before drop vs beat 1 of the drop
    pre_win = slice(drop_idx - beat_samples, drop_idx - round(0.02 * sr))
    drop_win = slice(drop_idx + round(0.02 * sr), drop_idx + beat_samples)
    pre_sub_before = _low_rms(stereo[pre_win], sr, 135.0)
    pre_sub_after = _low_rms(carved[pre_win], sr, 135.0)
    drop_sub_after = _low_rms(carved[drop_win], sr, 135.0)

    assert pre_sub_after < pre_sub_before * 0.55
    assert drop_sub_after > pre_sub_after * 1.8

    # High-frequency vocal/hat hook (>1000 Hz) during the fakeout stays completely intact
    pre_hook_before = _band_rms(stereo[pre_win], sr, 1800.0, 3200.0)
    pre_hook_after = _band_rms(carved[pre_win], sr, 1800.0, 3200.0)
    assert abs(pre_hook_after - pre_hook_before) / pre_hook_before < 0.05

    # Silence returns applied=False cleanly
    silent = np.zeros_like(stereo)
    _, silent_applied = apply_pre_drop_sub_fakeout(silent, sr, drop_sample_idx=drop_idx, bpm=bpm)
    assert silent_applied is False


def test_build_dj_extended_mix_and_stem_mixdown_wire_wave15_telemetry(tmp_path: Path) -> None:
    """build_dj_extended_club_mix and humanize_club_stems_mixdown record Wave 15 flags."""
    sr = 48000
    bpm = 132.0
    bar_sec = 4.0 * (60.0 / bpm)
    n_bars = 12
    n_samples = round(n_bars * bar_sec * sr)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    # Create a build (bars 0..3 quiet sub) -> full drop (bars 4..11 heavy sub + drums)
    bar_len = round(bar_sec * sr)
    env = np.ones(n_samples, dtype=np.float64)
    env[: 4 * bar_len] = 0.25
    drums = np.column_stack(
        [0.30 * np.sin(2.0 * np.pi * 110.0 * t) * env, 0.30 * np.sin(2.0 * np.pi * 110.0 * t) * env]
    )
    bass = np.column_stack(
        [0.40 * np.sin(2.0 * np.pi * 55.0 * t) * env, 0.40 * np.sin(2.0 * np.pi * 55.0 * t) * env]
    )
    main = drums + bass

    drums_wav = tmp_path / "drums.wav"
    bass_wav = tmp_path / "bass.wav"
    main_wav = tmp_path / "main.wav"
    sf.write(str(drums_wav), drums, sr, subtype="PCM_24")
    sf.write(str(bass_wav), bass, sr, subtype="PCM_24")
    sf.write(str(main_wav), main, sr, subtype="PCM_24")

    mix_out = tmp_path / "mixdown.wav"
    hum = humanize_club_stems_mixdown(
        {"drums": drums_wav, "bass": bass_wav},
        mix_out,
        target_genre="speed_garage",
    )
    assert hum.bass_harmonic_projected is True
    assert hum.to_dict()["bass_harmonic_projected"] is True

    ext_on = build_dj_extended_club_mix(
        main_wav,
        tmp_path / "ext_on.wav",
        bpm=bpm,
        stem_paths={"drums": drums_wav, "bass": bass_wav},
        intro_bars=8,
        outro_bars=8,
        pre_drop_sub_fakeout=True,
    )
    ext_off = build_dj_extended_club_mix(
        main_wav,
        tmp_path / "ext_off.wav",
        bpm=bpm,
        stem_paths={"drums": drums_wav, "bass": bass_wav},
        intro_bars=8,
        outro_bars=8,
        pre_drop_sub_fakeout=False,
    )
    assert ext_on.pre_drop_fakeout_applied is True
    assert ext_on.to_dict()["pre_drop_fakeout_applied"] is True
    assert ext_off.pre_drop_fakeout_applied is False


def test_build_dj_extended_mix_trims_trailing_silence_preventing_outro_gap(
    tmp_path: Path,
) -> None:
    """Early-ending neural render with 2.8s trailing silence blends into DJ Outro without a gap."""
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * (60.0 / bpm)
    bar_samples = round(bar_sec * sr)
    active_samples = 8 * bar_samples
    trail_silence_samples = round(2.8 * sr)

    t = np.arange(active_samples, dtype=np.float64) / float(sr)
    active_mono = 0.32 * np.sin(2.0 * np.pi * 65.0 * t) + 0.18 * np.sin(2.0 * np.pi * 180.0 * t)
    active_stereo = np.column_stack([active_mono, active_mono])
    silent_tail = np.zeros((trail_silence_samples, 2), dtype=np.float64)
    main_with_tail = np.vstack([active_stereo, silent_tail])

    main_wav = tmp_path / "main_tail.wav"
    drums_wav = tmp_path / "drums.wav"
    sf.write(str(main_wav), main_with_tail, sr, subtype="PCM_24")
    sf.write(str(drums_wav), active_stereo, sr, subtype="PCM_24")

    out_wav = tmp_path / "ext_trimmed.wav"
    res = build_dj_extended_club_mix(
        main_wav,
        out_wav,
        bpm=bpm,
        stem_paths={"drums": drums_wav},
        intro_bars=4,
        outro_bars=4,
    )

    assert res.edge_silence_trimmed_sec >= 2.0
    assert res.to_dict()["edge_silence_trimmed_sec"] == res.edge_silence_trimmed_sec

    rendered, r_sr = sf.read(str(out_wav), dtype="float64")
    assert r_sr == sr
    outro_cue = next(c for c in res.hotcues if c.name == "Outro")
    outro_idx = round((outro_cue.position_ms / 1000.0) * sr)

    # Check every 0.4s window across +/- 2.0s around the Outro handoff: zero dead-silence pocket!
    win = round(0.4 * sr)
    scan_start = max(0, outro_idx - round(2.0 * sr))
    scan_end = min(rendered.shape[0] - win, outro_idx + round(1.6 * sr))
    min_rms_dbfs = 0.0
    for pos in range(scan_start, scan_end, win // 2):
        rms = float(np.sqrt(np.mean(np.square(rendered[pos : pos + win])) + 1e-18))
        dbfs = 20.0 * float(np.log10(rms))
        if dbfs < min_rms_dbfs:
            min_rms_dbfs = dbfs
    assert min_rms_dbfs > -26.0


def test_strip_artist_names_preserves_zero_negations_while_redacting_zero_uk() -> None:
    """'Zero (UK)' must be redacted without inverting 'zero chord progressions' in prompts."""
    from packages.orchestrator.producer_director import _strip_artist_names

    raw = (
        "Inspired by Zero (UK) and Sammy Virji: stripped-back raw percussive groove, "
        "zero chord progressions, zero verses or pop choruses."
    )
    cleaned = _strip_artist_names(raw, ["Zero (UK)", "Sammy Virji"])
    assert "Zero (UK)" not in cleaned
    assert "Sammy Virji" not in cleaned
    assert "zero chord progressions" in cleaned
    assert "zero verses or pop choruses" in cleaned
