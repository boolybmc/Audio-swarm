"""Wave 31 offline unit tests: Zero-mean loop monotony calibration & auto bass translation punch."""

from __future__ import annotations

import numpy as np

from packages.club_midside_master.club_finisher import (
    measure_psychoacoustic_ear_pleasure,
    rebalance_club_stems_like_pro_engineer,
)


def test_loop_monotony_catches_static_loop_but_passes_evolving_club_track() -> None:
    sr = 48000
    bpm = 134.0
    # 4 phrases (~57s): build 1-phrase motif and compare identical copy-paste vs evolving track
    bar_sec = 4.0 * (60.0 / bpm)
    phrase_n = round(8.0 * bar_sec * sr)
    t_p = np.arange(phrase_n, dtype=np.float64) / float(sr)

    motif = (
        0.22 * np.sin(2.0 * np.pi * 65.0 * t_p)
        + 0.14 * np.sin(2.0 * np.pi * 220.0 * t_p)
        + 0.08 * np.sin(2.0 * np.pi * 1200.0 * t_p) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.2 * t_p))
    )
    # 1. Exact copy-pasted identical loop -> must STILL exceed 0.975 monotony backstop
    static_loop = np.tile(motif, 4)
    rep_static = measure_psychoacoustic_ear_pleasure(
        np.column_stack([static_loop, static_loop]), sr, bpm=bpm
    )
    assert rep_static.loop_monotony_index >= 0.98

    # 2. Evolving club arrangement: intro -> drop 1 -> breakdown -> bright drop 2 bass switch-up
    p_intro = 0.10 * np.sin(2.0 * np.pi * 80.0 * t_p) + 0.06 * np.sin(2.0 * np.pi * 3200.0 * t_p)
    p_drop1 = (
        0.30 * np.sin(2.0 * np.pi * 55.0 * t_p)
        + 0.20 * np.sin(2.0 * np.pi * 165.0 * t_p)
        + 0.12 * np.sin(2.0 * np.pi * 900.0 * t_p) * (np.sin(2.0 * np.pi * 1.1 * t_p) > 0)
    )
    p_break = 0.09 * np.sin(2.0 * np.pi * 440.0 * t_p) + 0.07 * np.sin(2.0 * np.pi * 1800.0 * t_p)
    p_drop2 = (
        0.34 * np.sin(2.0 * np.pi * 62.0 * t_p)
        + 0.26 * np.sin(2.0 * np.pi * 240.0 * t_p)
        + 0.18 * np.sin(2.0 * np.pi * 2600.0 * t_p) * (np.cos(2.0 * np.pi * 3.3 * t_p) > 0)
    )
    evolving = np.concatenate([p_intro, p_drop1, p_break, p_drop2])
    rep_evol = measure_psychoacoustic_ear_pleasure(
        np.column_stack([evolving, evolving]), sr, bpm=bpm
    )
    assert rep_evol.loop_monotony_index < 0.88


def test_rebalance_auto_boosts_polite_pure_sub_bass_for_small_speaker_translation() -> None:
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Polite pure 55 Hz sine sub (almost zero 110-280 Hz upper-bass harmonics)
    pure_sub = 0.28 * np.sin(2.0 * np.pi * 55.0 * t)
    drums = 0.22 * np.sin(2.0 * np.pi * 100.0 * t) * (np.sin(2.0 * np.pi * 2.2 * t) > 0.7)
    other = 0.12 * np.sin(2.0 * np.pi * 660.0 * t)

    stems = {
        "drums": np.column_stack([drums, drums]),
        "bass": np.column_stack([pure_sub, pure_sub]),
        "other": np.column_stack([other, other]),
    }

    before_rep = measure_psychoacoustic_ear_pleasure(stems["bass"], sr, bpm=134.0)
    rebalanced, _, _, _ = rebalance_club_stems_like_pro_engineer(
        stems, sr, bpm=134.0, target_genre="uk_garage", extra_bass_punch=False
    )
    after_rep = measure_psychoacoustic_ear_pleasure(rebalanced["bass"], sr, bpm=134.0)

    assert before_rep.small_speaker_bass_translation < 0.15
    assert after_rep.small_speaker_bass_translation > before_rep.small_speaker_bass_translation
    assert after_rep.mono_sub_correlation >= 0.99
