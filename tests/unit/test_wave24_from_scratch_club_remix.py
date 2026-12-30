"""Wave 24 unit tests: From-Scratch Club Remix Engine (Rap -> Speed Garage / Any Genre)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from packages.orchestrator.remix_from_scratch import (
    marry_acapella_to_scratch_instrumental,
    select_optimal_vocal_tempo_fold,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_tempo_fold_locks_rap_bpms_to_speed_garage_without_chipmunking() -> None:
    """70 BPM trap, 92 BPM hip-hop, and 140 BPM drill all fold cleanly near 1.0x onto 136 BPM."""
    # 70 BPM trap -> 136 BPM Speed Garage uses double_time_2x (eff=140 -> 0.971x)
    p70 = select_optimal_vocal_tempo_fold(70.0, 136.0)
    assert p70.fold_mode == "double_time_2x"
    assert 0.94 <= p70.stretch_ratio <= 1.02

    # 140 BPM drill/trap -> 136 BPM Speed Garage uses direct_1x (0.971x)
    p140 = select_optimal_vocal_tempo_fold(140.0, 136.0)
    assert p140.fold_mode == "direct_1x"
    assert 0.94 <= p140.stretch_ratio <= 1.02

    # Wave 40: 92 BPM boom-bap defaults to bar-preserving 2x fold (no 3:4 trainwreck);
    # opt-in allow_triplet_fold=True still selects triplet_pocket_1_5x when requested.
    p92_default = select_optimal_vocal_tempo_fold(92.0, 136.0)
    assert p92_default.fold_mode == "double_time_2x"
    p92_triplet = select_optimal_vocal_tempo_fold(92.0, 136.0, allow_triplet_fold=True)
    assert p92_triplet.fold_mode == "triplet_pocket_1_5x"
    assert 0.94 <= p92_triplet.stretch_ratio <= 1.04


def test_marry_acapella_to_scratch_instrumental_carves_pocket_and_applies_drop_stop(
    tmp_path: Path,
) -> None:
    """From-scratch marriage carves vocal pocket, applies 1.5-beat drop-stop & exports valid WAV."""
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * (60.0 / bpm)
    dur_sec = bar_sec * 24.0  # 24 bars -> covers intro + Drop 1 at bar 16
    n = round(dur_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Synthetic Speed Garage pure instrumental (55 Hz sub + 900 Hz chord stab)
    inst_mono = 0.35 * np.sin(2.0 * np.pi * 55.0 * t) + 0.20 * np.sin(2.0 * np.pi * 900.0 * t)
    inst_stereo = np.column_stack([inst_mono, inst_mono])
    inst_wav = tmp_path / "scratch_inst.wav"
    sf.write(str(inst_wav), inst_stereo, sr, subtype="PCM_24")

    # Synthetic dry rap acapella (midrange cadence bursts at 220-1800 Hz)
    cadence = (np.sin(2.0 * np.pi * 4.5 * t) > -0.2).astype(np.float64)
    voc_mono = cadence * (
        0.25 * np.sin(2.0 * np.pi * 320.0 * t) + 0.18 * np.sin(2.0 * np.pi * 1250.0 * t)
    )
    voc_stereo = np.column_stack([voc_mono, voc_mono])
    voc_wav = tmp_path / "dry_rap_acapella.wav"
    sf.write(str(voc_wav), voc_stereo, sr, subtype="PCM_24")

    out_wav = tmp_path / "speed_garage_bootleg.wav"
    res = marry_acapella_to_scratch_instrumental(
        acapella_path=voc_wav,
        instrumental_path=inst_wav,
        output_path=out_wav,
        source_bpm=68.0,
        target_bpm=136.0,
        vocal_mode="full_acapella",
        vocal_gain_db=0.5,
        vocal_drop_stop=True,
    )
    assert res.output_path.is_file()
    assert res.tempo_fold.fold_mode == "double_time_2x"
    assert res.vocal_pocket_carve_db > 1.0
    assert res.vocal_drop_stops_applied >= 1
    assert res.active_vocal_coverage_pct > 15.0

    # Also verify hook_and_chops mode works cleanly
    out_chops = tmp_path / "speed_garage_chops.wav"
    res_chops = marry_acapella_to_scratch_instrumental(
        acapella_path=voc_wav,
        instrumental_path=inst_wav,
        output_path=out_chops,
        source_bpm=92.0,
        target_bpm=136.0,
        vocal_mode="hook_and_chops",
        vocal_drop_stop=True,
    )
    assert res_chops.output_path.is_file()
    assert res_chops.vocal_mode == "hook_and_chops"


def test_studio_html_exposes_from_scratch_club_rebuild_without_forbidden_apis() -> None:
    """docs/index.html renders From-Scratch Rebuild controls while keeping zero AudioContext."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'id="remixFromScratchCheck"' in html
    assert 'id="remixVocalModeSelect"' in html
    assert 'id="remixVocalDropStopCheck"' in html
    assert "remix_from_scratch:" in html
    assert "remix_vocal_mode:" in html
    assert "remix_vocal_drop_stop:" in html
    assert "AudioContext" not in html
    assert "webkitAudioContext" not in html
    assert "<canvas" not in html.lower()
    assert "webgl" not in html.lower()
