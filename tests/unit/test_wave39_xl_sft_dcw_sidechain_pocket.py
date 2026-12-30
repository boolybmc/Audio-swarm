"""Wave 39 tests: XL-SFT 4B LM + DCW + lookahead sidechain + rap downbeat pocket."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master.club_finisher import (
    align_bass_kick_sub_polarity,
    apply_kick_sidechain_ducking,
    polish_vocal_stem,
)
from packages.orchestrator.remix_from_scratch import (
    _detect_instrumental_downbeat_sec,
    _segment_chroma_vector,
    detect_optimal_instrumental_pitch_shift_semitones,
    marry_acapella_to_scratch_instrumental,
)
from packages.workers.modal_worker import (
    MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME,
    MODAL_ACE_STEP_5HZ_LM_4B_REPO,
    MODAL_WARMUP_TARGETS,
    execute_modal_warmup_weights,
)


def test_wave39_lookahead_sidechain_ducks_on_beat1_without_latency() -> None:
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Continuous 55 Hz mono sub bass
    bass_mono = 0.5 * np.sin(2.0 * np.pi * 55.0 * t)
    bass = np.column_stack([bass_mono, bass_mono])

    # Crisp 4x4 kick hits every 0.50s (120 BPM)
    drums_mono = np.zeros(n, dtype=np.float64)
    kick_len = round(0.09 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / float(sr)
    kick = 0.9 * np.sin(2.0 * np.pi * 62.0 * tk) * np.exp(-tk / 0.025)
    for beat_idx in range(1, 7):
        st = round(beat_idx * 0.50 * sr)
        drums_mono[st : st + kick_len] += kick
    drums = np.column_stack([drums_mono, drums_mono])

    ducked, max_duck = apply_kick_sidechain_ducking(
        bass,
        drums,
        sr,
        depth_db=5.0,
        release_ms=105.0,
        attack_ms=1.5,
        lookahead_ms=3.0,
        multiband_split_hz=150.0,
    )
    assert max_duck >= 4.2
    # Check Beat 3 (t=1.50s): first 15 ms MUST ALREADY be ducked cleanly (no 50-80 ms latency!)
    b3 = round(1.50 * sr)
    rms_at_kick = float(np.sqrt(np.mean(np.square(ducked[b3 : b3 + round(0.015 * sr)]))))
    rms_between = float(
        np.sqrt(np.mean(np.square(ducked[b3 + round(0.30 * sr) : b3 + round(0.40 * sr)])))
    )
    assert rms_at_kick < rms_between * 0.72


def test_wave39_kick_bass_sub_polarity_alignment_and_mono_safe_vocal_throw() -> None:
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)
    sub = 0.5 * np.sin(2.0 * np.pi * 60.0 * t)
    drums = np.column_stack([sub, sub])
    # Deliberately inverted bass polarity (-sub)
    bass_inv = np.column_stack([-sub, -sub])
    aligned, flipped = align_bass_kick_sub_polarity(drums, bass_inv, sr)
    assert flipped is True
    # Aligned bass now sums constructively with kick instead of canceling!
    sum_before = float(np.sqrt(np.mean(np.square(drums + bass_inv))))
    sum_after = float(np.sqrt(np.mean(np.square(drums + aligned))))
    assert sum_after > sum_before * 4.0

    # Mono-safe Side-only vocal micro-throw preserves exact mono center (0 dB comb filtering)
    voc_m = 0.3 * np.sin(2.0 * np.pi * 1100.0 * t)
    voc = np.column_stack([voc_m, voc_m])
    polished = polish_vocal_stem(voc, sr, skip_pre_eq_and_deess=True)
    mono_out = 0.5 * (polished[:, 0] + polished[:, 1])
    # Difference from dry mono must be practically zero when pre-EQ is skipped!
    assert float(np.max(np.abs(mono_out - voc_m))) < 1e-4


def test_wave39_4b_lm_warmup_target_and_modal_download_path(tmp_path: Path) -> None:
    assert "ace_step_lm_4b" in MODAL_WARMUP_TARGETS
    calls: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, _token: str | None) -> None:
        calls.append((repo_id, dest))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "config.json").write_text("{}", encoding="utf-8")

    res = execute_modal_warmup_weights(
        "ace_step_lm_4b",
        cache_dir=tmp_path,
        hf_downloader=_fake_dl,
    )
    assert res["warmup_results"]["ace_step_lm_4b"] == "cached"
    assert calls == [
        (
            MODAL_ACE_STEP_5HZ_LM_4B_REPO,
            tmp_path / "acestep-v15-core" / MODAL_ACE_STEP_5HZ_LM_4B_DIRNAME,
        )
    ]


def test_wave39_scratch_remix_downbeat_detection_and_28win_chroma_3st(tmp_path: Path) -> None:
    sr = 48000
    bpm = 136.0
    beat_sec = 60.0 / bpm
    n = sr * 12
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Instrumental with 180 ms pickup delay before 4x4 kicks + A minor chord (440/523/659 Hz)
    delay_sec = 0.180
    inst_m = (
        0.10 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 523.25 * t)
        + 0.08 * np.sin(2.0 * np.pi * 659.25 * t)
    )
    klen = round(0.06 * sr)
    tk = np.arange(klen, dtype=np.float64) / float(sr)
    kick = 0.85 * np.sin(2.0 * np.pi * 60.0 * tk) * np.exp(-tk / 0.02)
    b = 0
    while True:
        st = round((delay_sec + b * beat_sec) * sr)
        if st + klen >= n:
            break
        inst_m[st : st + klen] += kick
        b += 1

    inst_stereo = np.column_stack([inst_m, inst_m])
    detected_phase = _detect_instrumental_downbeat_sec(inst_stereo, sr, bpm)
    err = abs(detected_phase - (delay_sec % beat_sec))
    err = min(err, beat_sec - err)
    assert err < 0.035

    # 28-window chroma + +-3 semitone key-lock check (A minor vs C minor = +3 st)
    c_min_sig = (
        0.2 * np.sin(2.0 * np.pi * 523.25 * t)
        + 0.18 * np.sin(2.0 * np.pi * 622.25 * t)
        + 0.18 * np.sin(2.0 * np.pi * 783.99 * t)
    )
    ch_a = _segment_chroma_vector(inst_m, sr)
    ch_c = _segment_chroma_vector(c_min_sig, sr)
    shift, score = detect_optimal_instrumental_pitch_shift_semitones(ch_c, ch_a)
    assert shift == 3
    assert score > 0.75

    # End-to-end marry_acapella_to_scratch_instrumental smoke check
    inst_p = tmp_path / "inst.wav"
    ac_p = tmp_path / "ac.wav"
    out_p = tmp_path / "out.wav"
    sf.write(inst_p, inst_stereo.astype(np.float32), sr, subtype="PCM_24")
    sf.write(ac_p, np.column_stack([c_min_sig, c_min_sig]).astype(np.float32), sr, subtype="PCM_24")
    res: Any = marry_acapella_to_scratch_instrumental(
        acapella_path=ac_p,
        instrumental_path=inst_p,
        output_path=out_p,
        source_bpm=136.0,
        target_bpm=136.0,
        auto_harmonic_key_lock=False,
    )
    assert res.output_path.is_file()
    assert res.downbeat_pocket_locked is True
