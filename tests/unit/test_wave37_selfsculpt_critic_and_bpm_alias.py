"""Wave 37 unit tests: self-sculpt critic, BPM alias, intro trim, breath cut & Studio UI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import soundfile as sf

from packages.agents.critic import CalibratedThreeGateCritic, CriticPolicy
from packages.club_midside_master.dj_extended_mix import _trim_main_edge_silence
from packages.contracts import DSPAnalysisReport, TrackManifest
from packages.orchestrator.adversarial_critic import evaluate_adversarial_critic
from packages.orchestrator.groove_analyzer import diagnose_club_groove
from packages.orchestrator.remix_from_scratch import _find_breath_gap_cut_sample

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_club_wav(path: Path, *, sr: int = 24000, duration_sec: float = 8.0) -> Path:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = 0.28 * np.sin(2.0 * np.pi * 55.0 * t) + 0.14 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.column_stack([sig, sig])
    sf.write(path, stereo, sr, subtype="PCM_16")
    return path


def test_self_sculpt_polish_suppresses_timid_remix_and_clone_flags(tmp_path: Path) -> None:
    wav = _write_club_wav(tmp_path / "sculpted_v2.wav")
    dsp = DSPAnalysisReport(
        bpm=134.02,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.448, 0.896, 1.343],
        key_camelot="8A",
        key_musical="A minor",
        swing_ratio_pct=55.0,
        sub_mono_correlation_120hz=0.9998,
        integrated_lufs=-8.65,
        true_peak_dbtp=-1.05,
        crest_factor_db=9.61,
    )

    # Normal remix with 0.972 anchor sim MUST trigger clone & timid_remix flags
    diag_remix = diagnose_club_groove(
        wav,
        target_genre="uk_garage",
        dsp_report=dsp,
        clap2_anchor_sim=0.972,
        is_self_sculpt_polish=False,
    )
    assert any(g.symptom == "too_clone_like_low_uniqueness" for g in diag_remix.diagnosed_gaps)

    crit_remix = evaluate_adversarial_critic(
        wav,
        dsp_report=dsp,
        target_genre="uk_garage",
        is_private_unreleased=True,
        clap2_anchor_sim=0.972,
        is_self_sculpt_polish=False,
    )
    assert "timid_remix" in crit_remix.hard_red_flags

    # Wave 37 self-sculpt v1->v2 mixdown polish MUST suppress both flags
    diag_sculpt = diagnose_club_groove(
        wav,
        target_genre="uk_garage",
        dsp_report=dsp,
        clap2_anchor_sim=0.972,
        is_self_sculpt_polish=True,
    )
    assert not any(g.symptom == "too_clone_like_low_uniqueness" for g in diag_sculpt.diagnosed_gaps)

    crit_sculpt = evaluate_adversarial_critic(
        wav,
        dsp_report=dsp,
        target_genre="uk_garage",
        is_private_unreleased=True,
        clap2_anchor_sim=0.972,
        is_self_sculpt_polish=True,
    )
    assert "timid_remix" not in crit_sculpt.hard_red_flags


def test_critic_bpm_gate_accepts_triplet_swing_harmonic_alias_and_rejects_true_drift(
    tmp_path: Path,
) -> None:
    wav = _write_club_wav(tmp_path / "speed_garage.wav")
    manifest = TrackManifest(
        track_id="00000000-0000-0000-0000-000000000038",
        original_filename="bota.mp3",
        source_drive_file_id="drive-bota",
        source_sha256="a" * 64,
        staging_b2_key="staging/bota.mp3",
        duration_sec=136.0,
        target_genre="speed_garage",
        rights_attestation_confirmed=True,
        is_private_unreleased=True,
    )
    mock_clap = MagicMock()
    mock_clap.score.return_value = (0.85, 0.30)
    critic = CalibratedThreeGateCritic(
        policy=CriticPolicy(max_bpm_drift=0.05),
        clap2_scorer=mock_clap,
    )

    # 90.58 BPM is 2/3 of 136 BPM (90.58 * 1.5 = 135.87 -> 0.1% drift)
    dsp_alias = DSPAnalysisReport(
        bpm=90.58,
        bpm_confidence=0.92,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.662, 1.325, 1.987],
        key_camelot="4A",
        key_musical="F minor",
        swing_ratio_pct=65.3,
        sub_mono_correlation_120hz=0.9998,
        integrated_lufs=-8.27,
        true_peak_dbtp=-1.05,
        crest_factor_db=9.39,
    )
    verdict_alias = critic.evaluate(
        wav,
        dsp_alias,
        manifest,
        target_bpm=136.0,
        text_prompt="speed garage club remix",
    )
    assert verdict_alias.dsp_hard_pass is True
    assert not any("bpm_drift" in f for f in verdict_alias.dsp_failures)

    # 112.0 BPM is NOT a harmonic ratio of 136.0 BPM -> MUST still fail
    dsp_drift = dsp_alias.model_copy(update={"bpm": 112.0})
    verdict_drift = critic.evaluate(
        wav,
        dsp_drift,
        manifest,
        target_bpm=136.0,
        text_prompt="speed garage club remix",
    )
    assert verdict_drift.dsp_hard_pass is False
    assert any("bpm_drift" in f for f in verdict_drift.dsp_failures)


def test_trim_main_edge_silence_preserves_quiet_intro_but_trims_hiss_tail() -> None:
    sr = 24000
    bar_samples = round(4.0 * (60.0 / 132.0) * sr)
    n_intro = 2 * bar_samples
    n_drop = 6 * bar_samples
    n_hiss = 3 * bar_samples

    t_intro = np.arange(n_intro, dtype=np.float64) / float(sr)
    t_drop = np.arange(n_drop, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(37)

    # Quiet melodic intro (~ -23 dBFS) + Loud Drop (~ -4 dBFS) + Trailing hiss (~ -34 dBFS)
    intro = np.column_stack(
        [0.07 * np.sin(2.0 * np.pi * 220.0 * t_intro), 0.07 * np.sin(2.0 * np.pi * 330.0 * t_intro)]
    )
    drop = np.column_stack(
        [0.65 * np.sin(2.0 * np.pi * 60.0 * t_drop), 0.65 * np.sin(2.0 * np.pi * 60.0 * t_drop)]
    )
    hiss = rng.normal(0.0, 0.018, size=(n_hiss, 2))
    audio = np.vstack([intro, drop, hiss])

    trimmed, trimmed_sec = _trim_main_edge_silence(audio, sample_rate=sr, bar_samples=bar_samples)
    # Trailing hiss (~5.4s) should be trimmed, while leading quiet intro MUST remain intact!
    assert trimmed_sec >= 4.0
    assert trimmed.shape[0] >= n_intro + n_drop - bar_samples // 2
    # Opening 0.5s must still contain the quiet melodic intro (not dropped into the loud drop)
    open_rms = float(np.sqrt(np.mean(np.square(trimmed[: sr // 2]))))
    assert 0.02 < open_rms < 0.15


def test_breath_gap_cutter_prefers_sustained_phrase_boundary_over_short_dip() -> None:
    sr = 24000
    n = int(6.0 * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    mono = 0.40 * np.sin(2.0 * np.pi * 300.0 * t)
    # Clean 350 ms phrase-end gap around 3.20s..3.55s
    mono[int(3.20 * sr) : int(3.55 * sr)] = 0.0
    # Tiny 80 ms inter-word dip at 5.20s..5.28s followed by stub word
    mono[int(5.20 * sr) : int(5.28 * sr)] = 0.0

    cut_idx, locked = _find_breath_gap_cut_sample(
        mono, sr, nominal_end=int(5.8 * sr), search_window_samples=int(3.0 * sr)
    )
    assert locked is True
    cut_sec = cut_idx / float(sr)
    # Must snap to the 350 ms phrase-end gap (~3.20..3.55s), NOT the tiny 80 ms dip at 5.2s
    assert 3.10 <= cut_sec <= 3.65


def test_studio_html_wave37_spark_badge_and_lora_datalist_defaults() -> None:
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert '<option value="booly_club_v3"></option>' in html
    assert "pill.textContent = `Slot ${dir.slot}`;" in html
    assert 'head.style.flexWrap = "wrap";' in html
