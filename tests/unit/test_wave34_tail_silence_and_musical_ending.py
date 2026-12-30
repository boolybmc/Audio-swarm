"""Wave 34 offline unit tests: Body-relative tail hiss trim & musical ending dub-fade polish."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master.dj_extended_mix import (
    _trim_main_edge_silence,
    apply_musical_ending_polish,
    build_dj_extended_club_mix,
)


def test_body_relative_edge_trim_removes_low_level_neural_tape_hiss_tail() -> None:
    sr = 48000
    bpm = 132.0
    bar_samples = round(4.0 * (60.0 / bpm) * sr)
    # 10s loud club body (~-10 dBFS) followed by 5s of -34 dBFS low-level neural tape hiss
    n_body = sr * 10
    n_hiss = sr * 5
    rng = np.random.default_rng(42)
    t = np.arange(n_body, dtype=np.float64) / float(sr)
    body = np.column_stack(
        [0.32 * np.sin(2.0 * np.pi * 110.0 * t), 0.32 * np.sin(2.0 * np.pi * 110.0 * t)]
    )
    # -34 dBFS hiss (above legacy -42 dBFS floor, but >24 dB below loud body!)
    hiss = rng.normal(0.0, 10.0 ** (-34.0 / 20.0), size=(n_hiss, 2))
    audio = np.vstack([body, hiss])

    trimmed, trimmed_sec = _trim_main_edge_silence(audio, sample_rate=sr, bar_samples=bar_samples)
    assert trimmed_sec >= 3.5
    assert trimmed.shape[0] < audio.shape[0] - sr * 3


def test_musical_ending_polish_fades_abrupt_cliff_but_leaves_natural_fade_untouched() -> None:
    sr = 48000
    n = sr * 6
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.28 * np.sin(2.0 * np.pi * 330.0 * t) + 0.14 * np.sin(2.0 * np.pi * 880.0 * t)
    abrupt = np.column_stack([sig, sig])

    polished, applied = apply_musical_ending_polish(abrupt, sr, bpm=132.0)
    assert applied is True
    assert polished.shape[0] > abrupt.shape[0]
    # Final 100 ms decays cleanly toward pure zero (zero abrupt cliff)
    end_rms = float(np.sqrt(np.mean(np.square(polished[-int(sr * 0.10) :]))))
    body_rms = float(np.sqrt(np.mean(np.square(polished[sr : sr * 3]))))
    assert end_rms < body_rms * 0.10

    # Already-faded track must NOT be modified
    natural = abrupt.copy()
    fade = np.linspace(1.0, 0.0, sr * 2)[:, np.newaxis]
    natural[-sr * 2 :] *= fade
    untouched, applied_nat = apply_musical_ending_polish(natural, sr, bpm=132.0)
    assert applied_nat is False
    assert untouched.shape == natural.shape


def test_natural_record_mode_trims_hiss_tail_and_polishes_abrupt_ending(tmp_path: Path) -> None:
    sr = 48000
    n_body = sr * 12
    n_hiss = sr * 4
    rng = np.random.default_rng(7)
    t = np.arange(n_body, dtype=np.float64) / float(sr)
    body = np.column_stack(
        [0.30 * np.sin(2.0 * np.pi * 130.0 * t), 0.30 * np.sin(2.0 * np.pi * 260.0 * t)]
    )
    hiss = rng.normal(0.0, 10.0 ** (-35.0 / 20.0), size=(n_hiss, 2))
    in_wav = tmp_path / "abrupt_with_hiss.wav"
    out_wav = tmp_path / "polished.wav"
    sf.write(str(in_wav), np.vstack([body, hiss]), sr, subtype="PCM_24")

    res = build_dj_extended_club_mix(
        in_wav,
        out_wav,
        bpm=132.0,
        arrangement_mode="natural_record",
    )
    assert res.output_path.is_file()
    assert res.edge_silence_trimmed_sec >= 2.5
    out_audio, _ = sf.read(str(out_wav), always_2d=True)
    # Tail ends smoothly without dead hiss or hard cliff
    tail_rms = float(np.sqrt(np.mean(np.square(out_audio[-int(sr * 0.08) :]))))
    assert tail_rms < 0.015
