"""Unit tests for Wave 25: Pro-Engineer 4-Stem Rebalancer, Tempo Dub Space & Source Song DNA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master import (
    humanize_club_stems_mixdown,
    rebalance_club_stems_like_pro_engineer,
)
from packages.orchestrator.remix_from_scratch import extract_source_song_dna


def _make_triad_segment(
    freqs: tuple[float, float, float],
    duration_sec: float,
    sr: int,
    amp: float = 0.25,
) -> np.ndarray:
    t = np.arange(round(duration_sec * sr), dtype=np.float64) / float(sr)
    wave = sum(np.sin(2.0 * np.pi * f * t) for f in freqs) / float(len(freqs))
    mono = amp * wave
    return np.column_stack([mono, mono])


def test_rebalance_club_stems_tucks_overloud_synth_and_adds_tempo_dub_space() -> None:
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Recessed drums (quiet kicks + clicks), solid bass, and over-loud AI synth wall ("other")
    kick_env = np.exp(-((t % 0.45) * 28.0))
    drums_mono = 0.08 * kick_env * np.sin(2.0 * np.pi * 65.0 * t)
    bass_mono = 0.22 * np.sin(2.0 * np.pi * 55.0 * t)
    # Over-loud synth wall at 880 Hz + 1320 Hz
    other_mono = 0.45 * np.sin(2.0 * np.pi * 880.0 * t) * (np.sin(2.0 * np.pi * 2.0 * t) > 0)
    vocals_mono = 0.14 * np.sin(2.0 * np.pi * 520.0 * t) * (t < 1.5)

    stems = {
        "drums": np.column_stack([drums_mono, drums_mono]),
        "bass": np.column_stack([bass_mono, bass_mono]),
        "other": np.column_stack([other_mono, other_mono]),
        "vocals": np.column_stack([vocals_mono, vocals_mono]),
    }

    rebalanced, drums_db, other_db, dub_applied = rebalance_club_stems_like_pro_engineer(
        stems,
        sr,
        target_genre="uk_garage",
        bpm=134.0,
    )

    assert other_db < -0.5, f"Expected over-loud AI other stem to be tucked, got {other_db}"
    assert drums_db > 0.2, f"Expected recessed drums to be boosted, got {drums_db}"
    assert dub_applied is True
    for role, arr in rebalanced.items():
        assert arr.shape == (n, 2), f"Unexpected shape for {role}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in {role}"

    # Verify drums stayed dry and boosted relative to input
    assert float(np.sqrt(np.mean(np.square(rebalanced["drums"])))) > float(
        np.sqrt(np.mean(np.square(stems["drums"])))
    )
    # Verify over-loud other stem was tucked down relative to input
    assert float(np.sqrt(np.mean(np.square(rebalanced["other"])))) < float(
        np.sqrt(np.mean(np.square(stems["other"])))
    )


def test_humanize_club_stems_mixdown_reports_wave25_telemetry(tmp_path: Path) -> None:
    sr = 48000
    n = sr * 3
    t = np.arange(n, dtype=np.float64) / float(sr)

    drums = np.column_stack(
        [
            0.10 * np.exp(-((t % 0.45) * 24.0)) * np.sin(2.0 * np.pi * 70.0 * t),
            0.10 * np.exp(-((t % 0.45) * 24.0)) * np.sin(2.0 * np.pi * 70.0 * t),
        ]
    )
    bass = np.column_stack([0.22 * np.sin(2.0 * np.pi * 55.0 * t)] * 2)
    other = np.column_stack([0.42 * np.sin(2.0 * np.pi * 660.0 * t)] * 2)

    stem_paths: dict[str, Path] = {}
    for role, data in (("drums", drums), ("bass", bass), ("other", other)):
        p = tmp_path / f"{role}.wav"
        sf.write(str(p), data, sr, subtype="PCM_24")
        stem_paths[role] = p

    out_wav = tmp_path / "mixdown.wav"
    res = humanize_club_stems_mixdown(
        stem_paths,
        out_wav,
        target_genre="speed_garage",
        bpm=136.0,
    )

    assert res.output_path.is_file()
    assert res.dub_space_applied is True
    assert res.stem_rebalance_other_db < 0.0
    assert res.stem_rebalance_drums_db > 0.0
    audio, out_sr = sf.read(str(out_wav), always_2d=True)
    assert out_sr == sr
    assert audio.shape == (n, 2)
    assert np.all(np.isfinite(audio))


def test_extract_source_song_dna_detects_chords_and_hook_peak(tmp_path: Path) -> None:
    sr = 48000
    # 120 BPM => 1 bar = 2.0 sec. Build 4 chords (Am -> F -> C -> G), 1 bar each,
    # with the loudest "chorus/hook" energy on Bar 1 (Am) after a quiet 2s intro.
    intro = _make_triad_segment((220.0, 261.63, 329.63), 2.0, sr, amp=0.05)
    am = _make_triad_segment((220.0, 261.63, 329.63), 2.0, sr, amp=0.45)  # A3, C4, E4
    f_maj = _make_triad_segment((174.61, 220.0, 261.63), 2.0, sr, amp=0.35)  # F3, A3, C4
    c_maj = _make_triad_segment((261.63, 329.63, 392.0), 2.0, sr, amp=0.35)  # C4, E4, G4
    g_maj = _make_triad_segment((196.0, 246.94, 293.66), 2.0, sr, amp=0.35)  # G3, B3, D4
    song = np.vstack([intro, am, f_maj, c_maj, g_maj])

    src_wav = tmp_path / "pop_rap_source.wav"
    sf.write(str(src_wav), song, sr, subtype="PCM_24")

    dna = extract_source_song_dna(src_wav, source_bpm=120.0, key_musical="A minor")
    assert dna.chord_progression == ("Am", "F", "C", "G")
    assert 1.5 <= dna.hook_peak_sec <= 3.5
    assert dna.energy_arc_profile in (
        "dynamic_breakdown_lift",
        "punchy_verse_chorus",
        "driving_club_roller",
    )
    assert "Am -> F -> C -> G" in dna.reproduction_prompt_hint
    assert "A minor" in dna.reproduction_prompt_hint
    assert "300-3500 Hz" in dna.reproduction_prompt_hint
    payload = dna.to_dict()
    assert payload["chord_progression"] == ["Am", "F", "C", "G"]
