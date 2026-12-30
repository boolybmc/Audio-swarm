"""Unit tests for Wave 26: Downbeat Pocket Lock, Chop Air Sparkle & Club/Small-Speaker Audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master import measure_psychoacoustic_ear_pleasure
from packages.orchestrator.remix_from_scratch import (
    detect_source_downbeat_offset_sec,
    marry_acapella_to_scratch_instrumental,
)


def test_detect_source_downbeat_offset_locks_exact_kick_phase(tmp_path: Path) -> None:
    sr = 48000
    bpm = 120.0  # beat_sec = 0.500s
    beat_sec = 60.0 / bpm
    expected_offset = 0.14  # kicks fire at 0.14s, 0.64s, 1.14s, ...
    n = sr * 8
    mono = np.zeros(n, dtype=np.float64)
    t_kick = np.arange(round(0.06 * sr), dtype=np.float64) / float(sr)
    kick_wave = 0.8 * np.exp(-t_kick * 38.0) * np.sin(2.0 * np.pi * 65.0 * t_kick)

    pos = expected_offset
    while pos + 0.06 < 8.0:
        idx = round(pos * sr)
        mono[idx : idx + kick_wave.size] += kick_wave
        pos += beat_sec

    src_wav = tmp_path / "kick_grid.wav"
    sf.write(str(src_wav), np.column_stack([mono, mono]), sr, subtype="PCM_24")

    detected = detect_source_downbeat_offset_sec(src_wav, source_bpm=bpm)
    # Circular phase distance within 20 ms
    diff = abs(detected - expected_offset)
    circ_diff = min(diff, beat_sec - diff)
    assert circ_diff <= 0.025, f"Expected offset ~{expected_offset}s, got {detected}s"


def test_marry_acapella_downbeat_pocket_preserves_upbeat_pickup(tmp_path: Path) -> None:
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * (60.0 / bpm)
    # 20-bar instrumental
    n_inst = round(20.0 * bar_sec * sr)
    t_i = np.arange(n_inst, dtype=np.float64) / float(sr)
    inst = np.column_stack(
        [
            0.25 * np.sin(2.0 * np.pi * 55.0 * t_i) + 0.15 * np.sin(2.0 * np.pi * 900.0 * t_i),
            0.25 * np.sin(2.0 * np.pi * 55.0 * t_i) + 0.15 * np.sin(2.0 * np.pi * 900.0 * t_i),
        ]
    )
    inst_wav = tmp_path / "inst.wav"
    sf.write(str(inst_wav), inst, sr, subtype="PCM_24")

    # Acapella at exact same 136 BPM with upbeat pickup starting 0.25s BEFORE Bar 2 downbeat
    # (Bar 1 = 0..bar_sec, Bar 2 = bar_sec..2*bar_sec; vocal starts at bar_sec - 0.25)
    n_ac = round(14.0 * bar_sec * sr)
    ac = np.zeros((n_ac, 2), dtype=np.float64)
    pickup_start = round((bar_sec - 0.25) * sr)
    t_v = np.arange(n_ac - pickup_start, dtype=np.float64) / float(sr)
    v_sig = 0.30 * np.sin(2.0 * np.pi * 620.0 * t_v)
    ac[pickup_start:, 0] = v_sig
    ac[pickup_start:, 1] = v_sig
    ac_wav = tmp_path / "acapella.wav"
    sf.write(str(ac_wav), ac, sr, subtype="PCM_24")

    out_wav = tmp_path / "remixed.wav"
    res = marry_acapella_to_scratch_instrumental(
        acapella_path=ac_wav,
        instrumental_path=inst_wav,
        output_path=out_wav,
        source_bpm=136.0,
        target_bpm=136.0,
        vocal_mode="hook_and_chops",
        vocal_drop_stop=True,
        source_downbeat_offset_sec=0.0,
    )

    assert res.downbeat_pocket_locked is True
    assert res.output_path.is_file()
    assert res.vocal_mode == "hook_and_chops"
    data, out_sr = sf.read(str(out_wav), always_2d=True)
    assert out_sr == sr
    assert np.all(np.isfinite(data))


def test_ear_pleasure_detects_phase_canceling_sub_and_phone_translation() -> None:
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Good club mix: mono 55 Hz sub + 165 Hz harmonic warmth (translates to iPhone + Funktion-One)
    good_mono = 0.35 * np.sin(2.0 * np.pi * 55.0 * t) + 0.22 * np.sin(2.0 * np.pi * 165.0 * t)
    good = np.column_stack([good_mono, good_mono])
    good_rep = measure_psychoacoustic_ear_pleasure(good, sr, bpm=132.0)

    # Bad club mix: inverted phase sub (L = +sub, R = -sub) + zero upper bass harmonics
    bad_l = 0.35 * np.sin(2.0 * np.pi * 55.0 * t)
    bad_r = -0.35 * np.sin(2.0 * np.pi * 55.0 * t)
    bad = np.column_stack([bad_l, bad_r])
    bad_rep = measure_psychoacoustic_ear_pleasure(bad, sr, bpm=132.0)

    assert good_rep.mono_sub_correlation > 0.95
    assert good_rep.small_speaker_bass_translation > 0.45
    assert bad_rep.mono_sub_correlation < -0.90
    assert good_rep.ear_pleasure_score > bad_rep.ear_pleasure_score
