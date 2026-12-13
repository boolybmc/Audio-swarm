"""Deterministic offline unit tests for `packages/club_midside_master`."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.club_midside_master import (
    apply_lr4_highpass,
    apply_midside_sub_mono,
    grid_lock_stem,
    master_for_club,
)
from packages.mcp_dsp_analyzer import compute_sub_mono_correlation

PACKAGE_DIR = Path(__file__).resolve().parents[2] / "packages" / "club_midside_master"


def _band_rms(stereo: NDArray[np.float64], sr: int, *, low_hz: float, high_hz: float) -> float:
    nyq = sr / 2.0
    sos = signal.butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    filtered = np.asarray(signal.sosfiltfilt(sos, stereo, axis=0), dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(filtered))))


def _synthesize_problematic_club_mix(
    *,
    sample_rate: int = 48000,
    duration_sec: float = 6.0,
    bpm: float = 132.0,
) -> NDArray[np.float64]:
    """Stereo mix with 15 Hz DC/rumble, wide out-of-phase 60 Hz sub, and crisp 4x4 clicks."""
    n_samples = int(sample_rate * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    # Strong DC offset + 15 Hz subsonic rumble that must be removed by 28 Hz LR4 HPF
    rumble = 0.08 + 0.20 * np.sin(2.0 * np.pi * 15.0 * t)

    # Wide out-of-phase 60 Hz sub-bass (135 deg phase shift -> raw correlation ~ -0.707)
    sub_l = 0.22 * np.sin(2.0 * np.pi * 60.0 * t)
    sub_r = 0.22 * np.sin(2.0 * np.pi * 60.0 * t + (3.0 * np.pi / 4.0))

    # Wide stereo upper-mid synth pad (above 130 Hz crossover)
    pad_l = 0.08 * np.sin(2.0 * np.pi * 330.0 * t)
    pad_r = 0.08 * np.sin(2.0 * np.pi * 330.0 * t + 0.9)

    # High-crest-factor 4x4 transient clicks
    clicks = np.zeros(n_samples, dtype=np.float64)
    beat_period = 60.0 / bpm
    click_len = int(0.012 * sample_rate)
    click_t = np.arange(click_len, dtype=np.float64) / float(sample_rate)
    click_wave = 0.70 * np.exp(-click_t / 0.0025) * np.sin(2.0 * np.pi * 1500.0 * click_t)

    idx = 0
    while True:
        start = round(idx * beat_period * sample_rate)
        if start + click_len >= n_samples:
            break
        clicks[start : start + click_len] += click_wave
        idx += 1

    left = rumble + sub_l + pad_l + clicks
    right = rumble + sub_r + pad_r + clicks
    return np.column_stack([left, right])


def test_no_forbidden_pedalboard_hpf_or_limiter_usage() -> None:
    for py_file in PACKAGE_DIR.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "import pedalboard" not in source
        assert "from pedalboard" not in source


def test_lr4_highpass_removes_subsonic_rumble_and_dc() -> None:
    sr = 48000
    raw = _synthesize_problematic_club_mix(sample_rate=sr, duration_sec=4.0)

    before_15hz = _band_rms(raw, sr, low_hz=10.0, high_hz=20.0)
    before_60hz = _band_rms(raw, sr, low_hz=50.0, high_hz=70.0)

    filtered = apply_lr4_highpass(raw, sr, cutoff_hz=28.0)

    after_15hz = _band_rms(filtered, sr, low_hz=10.0, high_hz=20.0)
    after_60hz = _band_rms(filtered, sr, low_hz=50.0, high_hz=70.0)

    # 10-20 Hz rumble drops > 16.5 dB (exact 28 Hz LR4 slope) and DC mean collapses near 0
    assert after_15hz < before_15hz * 0.15
    assert abs(float(np.mean(filtered))) < 1e-3
    # 60 Hz musical sub must remain largely intact
    assert after_60hz > before_60hz * 0.85


def test_midside_sub_mono_fixes_out_of_phase_sub_correlation() -> None:
    sr = 48000
    raw = _synthesize_problematic_club_mix(sample_rate=sr, duration_sec=4.0)
    raw_hpf = apply_lr4_highpass(raw, sr, cutoff_hz=28.0)

    corr_before = compute_sub_mono_correlation(raw_hpf, sr, cutoff_hz=120.0)
    assert corr_before < -0.5

    mono_sub = apply_midside_sub_mono(raw_hpf, sr, crossover_hz=130.0)
    corr_after = compute_sub_mono_correlation(mono_sub, sr, cutoff_hz=120.0)
    assert corr_after > 0.95


def test_master_for_club_passes_hard_gates_and_invokes_r3_runner(tmp_path: Path) -> None:
    sr = 48000
    input_wav = tmp_path / "raw_problem_mix.wav"
    output_wav = tmp_path / "club_master.wav"
    sf.write(str(input_wav), _synthesize_problematic_club_mix(sample_rate=sr), sr, subtype="PCM_24")

    recorded_cmds: list[list[str]] = []

    def _mock_runner(
        cmd: Sequence[str],
        *,
        check: bool = True,
        capture_output: bool = True,
        text: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        _ = (check, capture_output, text)
        cmd_list = list(cmd)
        recorded_cmds.append(cmd_list)
        # Copy input audio to output path to simulate R3 stretch without external delay
        src = Path(cmd_list[-2])
        dst = Path(cmd_list[-1])
        dst.write_bytes(src.read_bytes())
        return subprocess.CompletedProcess(args=cmd_list, returncode=0, stdout="", stderr="")

    result = master_for_club(
        input_wav,
        output_wav,
        target_lufs=-8.5,
        ceiling_dbtp=-1.0,
        source_bpm=131.5,
        target_bpm=132.0,
        beat_grid_sec=[0.0, 0.4563, 0.9125, 1.3688],
        grid_lock_runner=_mock_runner,
    )

    assert result.output_path == output_wav
    assert output_wav.is_file()
    assert result.dsp_report.sub_mono_correlation_120hz > 0.90
    assert result.dsp_report.true_peak_dbtp <= -1.0
    assert result.dsp_report.crest_factor_db >= 6.0
    assert result.gate_check.passed is True
    assert result.gate_check.failures == []

    # Verify R3 runner flags and timemap temp cleanup
    assert result.grid_lock_result is not None
    assert result.grid_lock_result.used_timemap is True
    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert "--fine" in cmd
    assert "--centre-focus" in cmd
    assert "--tempo" in cmd
    assert "131.5000:132.0000" in cmd
    assert "--timemap" in cmd
    timemap_path = Path(cmd[cmd.index("--timemap") + 1])
    assert not timemap_path.exists()


def test_grid_lock_stem_direct_flag_verification(tmp_path: Path) -> None:
    stem_in = tmp_path / "drums_in.wav"
    stem_out = tmp_path / "drums_locked.wav"
    t = np.arange(48000, dtype=np.float64) / 48000.0
    sf.write(str(stem_in), np.column_stack([0.2 * np.sin(2 * np.pi * 100 * t)] * 2), 48000)

    seen: list[list[str]] = []

    def _fake_runner(
        cmd: Sequence[str],
        *,
        check: bool = True,
        capture_output: bool = True,
        text: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        _ = (check, capture_output, text)
        seen.append(list(cmd))
        Path(cmd[-1]).write_bytes(Path(cmd[-2]).read_bytes())
        return subprocess.CompletedProcess(args=list(cmd), returncode=0, stdout="", stderr="")

    res = grid_lock_stem(
        stem_in,
        stem_out,
        source_bpm=128.0,
        target_bpm=132.0,
        preserve_formants=True,
        runner=_fake_runner,
    )

    assert res.used_timemap is False
    assert "--fine" in seen[0]
    assert "--formant" in seen[0]
    assert "--tempo" in seen[0]
    assert "128.0000:132.0000" in seen[0]
