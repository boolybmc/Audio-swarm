"""Wave 35 offline unit tests: Rap/Vocal Opto-Leveler, Articulation Presence & Intro Dub Tease."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.orchestrator.remix_from_scratch import (
    _clean_studio_acapella,
    marry_acapella_to_scratch_instrumental,
)


def test_clean_studio_acapella_levels_quiet_and_loud_rap_bars_without_boosting_silence() -> None:
    sr = 48000
    n = sr * 6
    t = np.arange(n, dtype=np.float64) / float(sr)
    mono = np.zeros(n, dtype=np.float64)
    # 0..1s silence, 1..3s quiet whispered bar (0.08 amp), 3..5s loud shouted bar (0.40 amp)
    mono[sr : sr * 3] = 0.08 * np.sin(2.0 * np.pi * 650.0 * t[sr : sr * 3])
    mono[sr * 3 : sr * 5] = 0.40 * np.sin(2.0 * np.pi * 650.0 * t[sr * 3 : sr * 5])

    raw = np.column_stack([mono, mono])
    cleaned = _clean_studio_acapella(raw, sr)

    sil_rms = float(np.sqrt(np.mean(np.square(cleaned[: int(sr * 0.7)]))))
    quiet_rms = float(np.sqrt(np.mean(np.square(cleaned[int(sr * 1.2) : int(sr * 2.8)]))))
    loud_rms = float(np.sqrt(np.mean(np.square(cleaned[int(sr * 3.2) : int(sr * 4.8)]))))

    # Silence stays dead quiet while loud-to-quiet dynamic spread tightens (< 3.6x vs 5x)
    assert sil_rms < 1e-4
    assert loud_rms / max(quiet_rms, 1e-9) < 3.6


def test_marry_applies_filtered_intro_vocal_dub_tease_before_bar4_entry(tmp_path: Path) -> None:
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * (60.0 / bpm)
    n_inst = round(20 * bar_sec * sr)
    t_inst = np.arange(n_inst, dtype=np.float64) / float(sr)
    inst_mono = 0.22 * np.sin(2.0 * np.pi * 164.81 * t_inst)
    inst_wav = tmp_path / "inst.wav"
    sf.write(str(inst_wav), np.column_stack([inst_mono, inst_mono]), sr, subtype="PCM_24")

    n_ac = round(14 * bar_sec * sr)
    t_ac = np.arange(n_ac, dtype=np.float64) / float(sr)
    ac_mono = 0.26 * np.sin(2.0 * np.pi * 980.0 * t_ac)
    ac_wav = tmp_path / "rap_acapella.wav"
    sf.write(str(ac_wav), np.column_stack([ac_mono, ac_mono]), sr, subtype="PCM_24")

    out_wav = tmp_path / "speed_garage_bootleg.wav"
    res = marry_acapella_to_scratch_instrumental(
        acapella_path=ac_wav,
        instrumental_path=inst_wav,
        output_path=out_wav,
        source_bpm=bpm,
        target_bpm=bpm,
        save_split_stems=True,
    )
    assert res.vocal_intro_tease_applied is True
    assert res.aligned_vocal_path is not None and res.aligned_vocal_path.is_file()
    aligned_voc, _ = sf.read(str(res.aligned_vocal_path), always_2d=True)
    entry_idx = round(res.vocal_entry_sec * sr)
    # Filtered tease energy must appear in the 1.5 beats immediately preceding Bar-4 vocal entry!
    beat_s = round((60.0 / bpm) * sr)
    tease_rms = float(
        np.sqrt(np.mean(np.square(aligned_voc[entry_idx - round(1.5 * beat_s) : entry_idx])))
    )
    early_intro_rms = float(np.sqrt(np.mean(np.square(aligned_voc[: beat_s * 4]))))
    assert tease_rms > 0.005
    assert early_intro_rms < 1e-4
