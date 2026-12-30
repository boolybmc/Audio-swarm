"""Wave 30 offline unit tests: Harmonic Key-Lock Consensus, Auto-Pitch-Lock & Breath-Gap Framing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.orchestrator.remix_from_scratch import (
    _find_breath_gap_cut_sample,
    _find_first_active_vocal_sample,
    detect_optimal_instrumental_pitch_shift_semitones,
    extract_source_song_dna,
    marry_acapella_to_scratch_instrumental,
)


def _synth_chord_wav(path: Path, freqs_hz: tuple[float, ...], duration_sec: float = 4.0) -> None:
    sr = 48000
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float64)
    mono = np.zeros_like(t)
    for idx, hz in enumerate(freqs_hz):
        amp = 0.28 if idx == 0 else 0.18
        mono += amp * np.sin(2.0 * np.pi * hz * t)
    stereo = np.column_stack([mono, mono])
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")


def test_source_song_dna_locks_e_minor_consensus_over_wrong_dsp_key(tmp_path: Path) -> None:
    # E3 (164.81), G3 (196.00), B3 (246.94), E4 (329.63) -> pure E minor
    src_wav = tmp_path / "e_minor_song.wav"
    ac_wav = tmp_path / "e_minor_vocal.wav"
    _synth_chord_wav(src_wav, (164.81, 196.00, 246.94, 329.63), duration_sec=6.0)
    _synth_chord_wav(ac_wav, (329.63, 392.00, 493.88), duration_sec=6.0)

    dna = extract_source_song_dna(
        src_wav,
        source_bpm=136.0,
        key_musical="C major",  # Deliberately wrong key (like B.O.T.A. 8B mis-detect)
        acapella_path=ac_wav,
    )
    assert dna.consensus_key_musical == "E minor"
    assert dna.consensus_key_confidence >= 0.05
    assert "E minor" in dna.reproduction_prompt_hint


def test_detect_optimal_instrumental_pitch_shift_resolves_one_semitone_clash() -> None:
    # Reference vocal/song is E minor (pitch classes E=4, G=7, B=11)
    ref = np.zeros(12, dtype=np.float64)
    ref[4] = 1.0
    ref[7] = 0.85
    ref[11] = 0.80

    # Generated instrumental drifted +1 semitone sharp to F minor (F=5, Ab=8, C=0)
    inst_sharp = np.roll(ref, 1)
    shift, score = detect_optimal_instrumental_pitch_shift_semitones(ref, inst_sharp)
    assert shift == -1
    assert score >= 0.95

    # Already aligned instrumental returns exact 0 shift (never touches in-key beats)
    aligned_shift, aligned_score = detect_optimal_instrumental_pitch_shift_semitones(ref, ref)
    assert aligned_shift == 0
    assert aligned_score >= 0.99


def test_sustained_phrase_entry_ignores_short_pre_verse_click() -> None:
    sr = 48000
    n = sr * 4
    mono = np.zeros(n, dtype=np.float64)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # 25 ms stray breath/click at 0.30s
    c0, c1 = int(0.30 * sr), int(0.325 * sr)
    mono[c0:c1] = 0.35 * np.sin(2.0 * np.pi * 600.0 * t[c0:c1])
    # Real sustained vocal phrase starts at 1.60s
    v0, v1 = int(1.60 * sr), int(3.40 * sr)
    mono[v0:v1] = 0.30 * np.sin(2.0 * np.pi * 330.0 * t[v0:v1])

    lead_idx = _find_first_active_vocal_sample(np.column_stack([mono, mono]), sr)
    lead_sec = lead_idx / float(sr)
    assert 1.45 <= lead_sec <= 1.70


def test_breath_gap_outro_cut_and_dub_echo_tail_in_marry(tmp_path: Path) -> None:
    sr = 48000
    bpm = 136.0
    bar_sec = 4.0 * (60.0 / bpm)
    total_bars = 20
    n_inst = round(total_bars * bar_sec * sr)
    t_inst = np.arange(n_inst, dtype=np.float64) / float(sr)

    # Instrumental: E minor pad + beat for 20 bars (~35.3s)
    inst_mono = 0.22 * np.sin(2.0 * np.pi * 164.81 * t_inst) + 0.16 * np.sin(
        2.0 * np.pi * 246.94 * t_inst
    )
    inst_wav = tmp_path / "inst.wav"
    sf.write(str(inst_wav), np.column_stack([inst_mono, inst_mono]), sr, subtype="PCM_24")

    # Vocal longer than 16 bars, with a crisp natural breath gap ~0.75 bar before bar 16 cut
    n_ac = round(22 * bar_sec * sr)
    t_ac = np.arange(n_ac, dtype=np.float64) / float(sr)
    ac_mono = 0.26 * np.sin(2.0 * np.pi * 329.63 * t_ac)
    # Insert 250 ms breath silence right at bar 11.25 of the trimmed vocal (inside last 1.5 bars
    # before nominal 12-bar vocal window from bar 4..bar 16)
    gap_start = round(11.15 * bar_sec * sr)
    gap_end = round(11.40 * bar_sec * sr)
    ac_mono[gap_start:gap_end] = 0.0
    ac_wav = tmp_path / "vocal.wav"
    sf.write(str(ac_wav), np.column_stack([ac_mono, ac_mono]), sr, subtype="PCM_24")

    # Direct breath-gap helper check
    nominal_end = round(12.0 * bar_sec * sr)
    cut_idx, locked = _find_breath_gap_cut_sample(
        ac_mono[:nominal_end], sr, nominal_end, round(1.5 * bar_sec * sr)
    )
    assert locked is True
    assert gap_start <= cut_idx <= gap_end + round(0.06 * sr)

    # Full marry end-to-end check
    out_wav = tmp_path / "remixed.wav"
    res = marry_acapella_to_scratch_instrumental(
        acapella_path=ac_wav,
        instrumental_path=inst_wav,
        output_path=out_wav,
        source_bpm=bpm,
        target_bpm=bpm,
        save_split_stems=True,
        reference_harmonic_path=inst_wav,
        auto_harmonic_key_lock=True,
    )
    assert res.output_path.is_file()
    assert res.instrumental_pitch_shift_semitones == 0
    assert res.harmonic_alignment_score >= 0.70
    assert res.vocal_outro_breath_locked is True
    assert res.vocal_outro_dub_tail_applied is True
    assert res.aligned_vocal_path is not None and res.aligned_vocal_path.is_file()


def test_studio_tune_sculpt_auto_switches_to_studio_page() -> None:
    html = Path("docs/index.html").read_text(encoding="utf-8")
    assert 'navigateToPage("studio", { focusHeading: false });' in html
    assert "AudioContext" not in html
    assert "<canvas" not in html
