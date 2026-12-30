"""Unit tests for Wave 27: Zero-Double-Separation Pristine Vocal Stem Routing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.orchestrator.remix_from_scratch import marry_acapella_to_scratch_instrumental


def test_marry_acapella_save_split_stems_preserves_exact_sum(tmp_path: Path) -> None:
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * (60.0 / bpm)
    n_inst = round(10.0 * bar_sec * sr)
    t = np.arange(n_inst, dtype=np.float64) / float(sr)

    inst = np.column_stack(
        [
            0.28 * np.sin(2.0 * np.pi * 55.0 * t) + 0.14 * np.sin(2.0 * np.pi * 780.0 * t),
            0.28 * np.sin(2.0 * np.pi * 55.0 * t) + 0.14 * np.sin(2.0 * np.pi * 780.0 * t),
        ]
    )
    ac = np.column_stack(
        [
            0.26 * np.sin(2.0 * np.pi * 540.0 * t),
            0.26 * np.sin(2.0 * np.pi * 540.0 * t),
        ]
    )

    inst_wav = tmp_path / "inst.wav"
    ac_wav = tmp_path / "ac.wav"
    out_wav = tmp_path / "married.wav"
    sf.write(str(inst_wav), inst, sr, subtype="PCM_24")
    sf.write(str(ac_wav), ac, sr, subtype="PCM_24")

    res = marry_acapella_to_scratch_instrumental(
        acapella_path=ac_wav,
        instrumental_path=inst_wav,
        output_path=out_wav,
        source_bpm=136.0,
        target_bpm=136.0,
        vocal_mode="full_acapella",
        vocal_drop_stop=False,
        save_split_stems=True,
    )

    assert res.aligned_vocal_path is not None and res.aligned_vocal_path.is_file()
    assert res.carved_instrumental_path is not None and res.carved_instrumental_path.is_file()
    married_arr, sr_m = sf.read(str(out_wav), always_2d=True)
    voc_arr, sr_v = sf.read(str(res.aligned_vocal_path), always_2d=True)
    inst_arr, sr_i = sf.read(str(res.carved_instrumental_path), always_2d=True)

    assert sr_m == sr_v == sr_i == sr
    assert married_arr.shape == voc_arr.shape == inst_arr.shape
    # Sum of split stems equals exact married mix within 24-bit PCM quantization
    max_err = float(np.max(np.abs((voc_arr + inst_arr) - married_arr)))
    assert max_err < 1e-4, f"Expected exact sum match, got max_err={max_err}"
    assert res.to_dict()["aligned_vocal_path"] is not None
    assert res.to_dict()["carved_instrumental_path"] is not None
