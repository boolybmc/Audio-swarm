"""Unit tests for Wave 21: Mid-Track Genre Whiplash Guard, Exact BPM Lock & Kill-Filtered LoRA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from packages.contracts import DSPAnalysisReport
from packages.mcp_gdrive_byos.drive_client import DriveFileEntry
from packages.orchestrator.adversarial_critic import evaluate_adversarial_critic
from packages.orchestrator.groove_analyzer import diagnose_club_groove
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt
from packages.orchestrator.train_taste_lora import (
    extract_killed_job_ids,
    select_shortlist_master_entries,
)


def _write_synthetic_club_track(
    path: Path,
    *,
    inject_cheesy_breakdown: bool,
    sr: int = 24000,
    bpm: float = 136.0,
    duration_sec: float = 64.0,
) -> Path:
    """Synthesize a 64s club track with punchy drops and optional mid-track chord/guitar wall."""
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = np.zeros(n, dtype=np.float64)
    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0

    # 4-on-the-floor kick + punchy breathing sub + crisp offbeat hats across the track
    step = 0
    while True:
        t0 = step * step_sec
        if t0 >= duration_sec:
            break
        i0 = int(t0 * sr)
        is_breakdown = 24.0 <= t0 < 40.0
        if not is_breakdown:
            if step % 4 == 0:
                k_len = min(int(0.11 * sr), n - i0)
                if k_len > 0:
                    tk = np.arange(k_len) / float(sr)
                    f_inst = 135.0 * np.exp(-tk * 26.0) + 48.0
                    env = np.exp(-tk * 18.0)
                    sig[i0 : i0 + k_len] += 0.65 * np.sin(2.0 * np.pi * f_inst * tk) * env
            if step % 2 == 1:
                h_len = min(int(0.035 * sr), n - i0)
                if h_len > 0:
                    th = np.arange(h_len) / float(sr)
                    rng = np.random.default_rng(step + 13)
                    sig[i0 : i0 + h_len] += 0.14 * rng.normal(0.0, 1.0, h_len) * np.exp(-th * 90.0)
            if step % 4 in (2, 3):
                b_len = min(int(0.08 * sr), n - i0)
                if b_len > 0:
                    tb = np.arange(b_len) / float(sr)
                    sig[i0 : i0 + b_len] += (
                        0.32 * np.sin(2.0 * np.pi * 65.0 * tb) * np.exp(-tb * 14.0)
                    )
        else:
            # Clean dark percussive breakdown (just soft sparse rim/hat clicks, low sub)
            if step % 4 == 2:
                c_len = min(int(0.025 * sr), n - i0)
                if c_len > 0:
                    tc = np.arange(c_len) / float(sr)
                    rng = np.random.default_rng(step + 99)
                    sig[i0 : i0 + c_len] += 0.08 * rng.normal(0.0, 1.0, c_len) * np.exp(-tc * 110.0)
        step += 1

    if inject_cheesy_breakdown:
        # Inject loud sustained stadium-EDM / rock-guitar chord wall between 24s and 40s!
        b0 = int(24.0 * sr)
        b1 = int(40.0 * sr)
        tb = t[b0:b1] - 24.0
        chord_wall = (
            0.16 * np.sin(2.0 * np.pi * 523.25 * tb)
            + 0.16 * np.sin(2.0 * np.pi * 659.25 * tb)
            + 0.16 * np.sin(2.0 * np.pi * 783.99 * tb)
            + 0.14 * np.sin(2.0 * np.pi * 1046.5 * tb)
            + 0.12 * np.sin(2.0 * np.pi * 1567.98 * tb)
        )
        sig[b0:b1] += chord_wall

    peak = float(np.max(np.abs(sig))) + 1e-9
    sig = 0.85 * sig / peak
    stereo = np.column_stack([sig, sig]).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def test_whiplash_detector_catches_cheesy_breakdown_and_passes_clean_club_track(
    tmp_path: Path,
) -> None:
    clean_wav = _write_synthetic_club_track(tmp_path / "clean.wav", inject_cheesy_breakdown=False)
    cheesy_wav = _write_synthetic_club_track(tmp_path / "cheesy.wav", inject_cheesy_breakdown=True)

    clean_report = diagnose_club_groove(clean_wav, target_genre="bassline")
    assert clean_report.physics.whiplash_start_sec is None
    assert "mid_track_genre_whiplash" not in [g.symptom for g in clean_report.diagnosed_gaps]

    cheesy_report = diagnose_club_groove(cheesy_wav, target_genre="bassline")
    assert cheesy_report.physics.whiplash_start_sec is not None
    assert cheesy_report.physics.whiplash_end_sec is not None
    assert 20.0 <= cheesy_report.physics.whiplash_start_sec <= 28.0
    assert 36.0 <= cheesy_report.physics.whiplash_end_sec <= 44.0
    assert "mid_track_genre_whiplash" in [g.symptom for g in cheesy_report.diagnosed_gaps]
    assert cheesy_report.is_on_target is False
    fix = cheesy_report.recommended_auto_fix
    assert fix.retake_at_sec == cheesy_report.physics.whiplash_start_sec
    assert fix.retake_end_sec == cheesy_report.physics.whiplash_end_sec


def test_adversarial_critic_blocks_whiplash_with_red_flag_and_surgical_retake(
    tmp_path: Path,
) -> None:
    cheesy_wav = _write_synthetic_club_track(tmp_path / "cheesy.wav", inject_cheesy_breakdown=True)
    fake_dsp = DSPAnalysisReport(
        bpm=136.0,
        bpm_confidence=0.96,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.441, 0.882, 1.324],
        key_camelot="1A",
        key_musical="Ab minor",
        swing_ratio_pct=56.0,
        sub_mono_correlation_120hz=0.99,
        integrated_lufs=-8.5,
        true_peak_dbtp=-1.05,
        crest_factor_db=9.5,
    )
    critique = evaluate_adversarial_critic(
        cheesy_wav,
        dsp_report=fake_dsp,
        target_genre="bassline",
        is_private_unreleased=True,
    )
    assert critique.passed is False
    assert "mid_track_genre_whiplash" in critique.hard_red_flags
    assert critique.mutations.retake_at_sec is not None
    assert critique.mutations.retake_end_sec is not None
    assert critique.mutations.retake_end_sec > critique.mutations.retake_at_sec


def test_explicit_target_bpm_overrides_genre_default_in_scaps_compiler() -> None:
    res = compile_taste_scaps_prompt(
        target_genre="bassline",
        creative_prompt="Dark Sheffield bass house club roller",
        explicit_target_bpm=136.0,
    )
    assert res.resolved_bpm == 136.0
    assert "136.0 BPM" in res.scaps_prompt


def test_train_taste_lora_kill_filter_excludes_killed_shortlist_jobs() -> None:
    taste_mem = {
        "entries": [
            # Newest verdict for bdf1c8ee is KILL (overriding an earlier auto-keep!)
            {"job_id": "bdf1c8ee-3da1-4a94-bbf9-85900e821a46", "verdict": "kill"},
            {"job_id": "bdf1c8ee-3da1-4a94-bbf9-85900e821a46", "verdict": "keep"},
            {"job_id": "7de8e29c-3d4a-4c8a-a645-8d2690602c1d", "verdict": "keep"},
        ]
    }
    killed = extract_killed_job_ids(taste_mem)
    assert "bdf1c8ee-3da1-4a94-bbf9-85900e821a46" in killed
    assert "bdf1c8ee" in killed
    assert "7de8e29c" not in killed

    entries = [
        DriveFileEntry(
            file_id="f1",
            name="booly_bassline_bdf1c8ee_master.aiff",
            mime_type="audio/aiff",
        ),
        DriveFileEntry(
            file_id="f2",
            name="booly_uk_garage_7de8e29c_master.aiff",
            mime_type="audio/aiff",
        ),
    ]
    selected = select_shortlist_master_entries(entries, max_tracks=12, exclude_job_ids=killed)
    assert [e.file_id for e in selected] == ["f2"]
