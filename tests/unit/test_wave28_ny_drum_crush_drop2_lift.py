"""Unit tests for Wave 28: Parallel NY Drum Smash Bus, Drop 2 Lift & 1-Click Remix Presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master import (
    apply_parallel_ny_drum_crush,
    build_dj_extended_club_mix,
)


def test_apply_parallel_ny_drum_crush_adds_body_without_peak_clip() -> None:
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Punchy 909 kick + 220 Hz snare body + 1.8 kHz rimshot transients
    env = np.exp(-((t % 0.45) * 30.0))
    mono = (
        0.35 * env * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.25 * env * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.18 * env * np.sin(2.0 * np.pi * 1800.0 * t)
    )
    drums = np.column_stack([mono, mono])

    out, applied = apply_parallel_ny_drum_crush(drums, sr, blend_db=-11.5, drive=1.75)
    assert applied is True
    assert out.shape == drums.shape
    assert np.all(np.isfinite(out))
    # Parallel smash bus increases mid/body RMS while capping peak near input peak
    in_rms = float(np.sqrt(np.mean(np.square(drums))))
    out_rms = float(np.sqrt(np.mean(np.square(out))))
    assert out_rms > in_rms * 1.015
    assert float(np.max(np.abs(out))) <= float(np.max(np.abs(drums))) * 1.05 + 1e-6


def test_natural_record_applies_drop2_master_payoff_lift(tmp_path: Path) -> None:
    sr = 48000
    bpm = 132.0
    bar_sec = 4.0 * (60.0 / bpm)
    # 64-bar track: Intro (0-8 low), Drop 1 (8-28 strong 0.35), Breakdown (28-36 low),
    # Drop 2 (36-56 slightly softer 0.31 -> triggers +0.55 dB lift!), Outro (56-64 low)
    n = round(64.0 * bar_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    bars = t / bar_sec
    amp = np.full(n, 0.10, dtype=np.float64)
    amp[(bars >= 8.0) & (bars < 28.0)] = 0.35
    amp[(bars >= 36.0) & (bars < 56.0)] = 0.31
    wave = amp * (0.65 * np.sin(2.0 * np.pi * 60.0 * t) + 0.35 * np.sin(2.0 * np.pi * 320.0 * t))
    stereo = np.column_stack([wave, wave])

    src_wav = tmp_path / "record.wav"
    out_wav = tmp_path / "record_nat.wav"
    sf.write(str(src_wav), stereo, sr, subtype="PCM_24")

    res = build_dj_extended_club_mix(
        src_wav,
        out_wav,
        bpm=bpm,
        arrangement_mode="natural_record",
    )
    assert res.output_path.is_file()
    out_arr, out_sr = sf.read(str(out_wav), always_2d=True)
    assert out_sr == sr
    assert np.all(np.isfinite(out_arr))
    d2_cue = next(c for c in res.hotcues if c.name == "Drop 2")
    d2_s = round(((d2_cue.position_ms / 1000.0) + 0.5) * sr)
    d2_e = min(out_arr.shape[0], d2_s + round(3.0 * bar_sec * sr))
    raw_d2_rms = float(np.sqrt(np.mean(np.square(stereo[d2_s:d2_e]))))
    out_d2_rms = float(np.sqrt(np.mean(np.square(out_arr[d2_s:d2_e]))))
    assert out_d2_rms > raw_d2_rms * 1.04


def test_studio_html_has_one_click_scratch_remix_presets_and_stays_clean() -> None:
    html = Path("docs/index.html").read_text(encoding="utf-8")
    assert 'id="scratchRemixPresetChips"' in html
    assert 'data-scratch-preset="rap_speed_garage"' in html
    assert 'data-scratch-preset="any_ukg_2step"' in html
    assert 'data-scratch-preset="any_tech_house"' in html
    for forbidden in ("AudioContext", "webkitAudioContext", "<canvas", "webgl"):
        assert forbidden not in html
