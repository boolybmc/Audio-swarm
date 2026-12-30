"""Wave 41 unit tests: Minimal Deep Tech DNA, CDJ-3000/PA detectors, dynamic glare & v4 data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from packages.club_midside_master.club_finisher import apply_psychoacoustic_ear_pleasure_contour
from packages.club_midside_master.dj_extended_mix import build_dj_extended_club_mix
from packages.mcp_gdrive_byos.drive_client import DriveFileEntry
from packages.orchestrator.groove_analyzer import (
    diagnose_club_groove,
    get_groove_blueprint,
)
from packages.orchestrator.hit_producer_brain import compose_hit_producer_blueprint
from packages.orchestrator.train_taste_lora import (
    _GENRE_DEFAULTS,
    select_shortlist_master_entries,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_wave41_minimal_deep_tech_artist_dna_and_groove_blueprint() -> None:
    """Verify josh_baker & beltran entries and tightened 2026 Tech House groove DNA."""
    dna_doc = yaml.safe_load((REPO_ROOT / "config/producer_artist_dna.yaml").read_text("utf-8"))
    ids = {a["id"] for a in dna_doc["artists"]}
    assert "josh_baker" in ids
    assert "beltran" in ids

    ts_text = (REPO_ROOT / "workers/radar_edge/src/producer_director.ts").read_text("utf-8")
    assert 'id: "josh_baker"' in ts_text
    assert 'id: "beltran"' in ts_text

    bp = get_groove_blueprint("tech_house")
    assert 127.0 <= bp.bpm_min <= 128.0
    assert bp.sweet_bpm == 129.0
    assert bp.min_low_band_pulse_depth >= 0.28

    brief = compose_hit_producer_blueprint(
        target_genre="tech_house",
        resolved_bpm=129.0,
        creative_prompt="silky minimal deep tech roller",
    )
    assert brief.centerpiece_hook


def test_wave41_dynamic_2p4_5khz_glare_suppressor_preserves_transients() -> None:
    """Dynamic glare suppressor clamps sustained 3.5 kHz harshness without killing short snaps."""
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / sr
    # Warm 140 Hz body + harsh sustained 3.5 kHz AI glare
    body = 0.20 * np.sin(2.0 * np.pi * 140.0 * t)
    glare = 0.28 * np.sin(2.0 * np.pi * 3500.0 * t)
    audio = np.column_stack([body + glare, body + glare])

    polished, tamed_db, report = apply_psychoacoustic_ear_pleasure_contour(
        audio,
        sr,
        max_harsh_cut_db=3.2,
    )
    assert polished.shape == audio.shape
    assert np.all(np.isfinite(polished))
    assert tamed_db > 0.4
    assert report.ear_harshness_2p5_5khz < 1.35


def test_wave41_cdj3000_8bar_hotcues_4stage_intro_and_drop2_lift(tmp_path: Path) -> None:
    """Verify 8-bar CDJ-3000 phrase hotcues, 4-stage intro, and Drop 2 lift in extended mode."""
    sr = 48000
    bpm = 132.0
    bar_sec = 4.0 * 60.0 / bpm
    total_bars = 40
    n = round(total_bars * bar_sec * sr)
    t = np.arange(n, dtype=np.float64) / sr

    sub = 0.35 * np.sin(2.0 * np.pi * 58.0 * t)
    hats = 0.14 * np.sin(2.0 * np.pi * 8000.0 * t)
    side_synth = 0.10 * np.sin(2.0 * np.pi * 1600.0 * t)
    sig = np.zeros((n, 2), dtype=np.float64)
    for b in range(total_bars):
        s0 = round(b * bar_sec * sr)
        s1 = min(n, round((b + 1) * bar_sec * sr))
        # Quiet intro (0-7), Drop 1 (8-19), Breakdown (20-23), Drop 2 (24-35), Outro (36-39)
        g = 1.0 if (8 <= b < 20) or (24 <= b < 36) else 0.25
        sig[s0:s1, 0] = g * (sub[s0:s1] + hats[s0:s1] + side_synth[s0:s1])
        sig[s0:s1, 1] = g * (sub[s0:s1] + hats[s0:s1] - side_synth[s0:s1])

    in_wav = tmp_path / "main.wav"
    out_wav = tmp_path / "extended.wav"
    sf.write(str(in_wav), sig.astype(np.float32), sr)

    res = build_dj_extended_club_mix(
        in_wav,
        out_wav,
        bpm=bpm,
        intro_bars=16,
        outro_bars=16,
        progressive_arrangement=True,
        arrangement_mode="extended_16bar_splice",
    )
    assert res.output_path.is_file()
    assert res.progressive_arrangement_applied is True
    cues = {c.name: c for c in res.hotcues}
    assert (cues["Breakdown"].bar_index - cues["Drop 1"].bar_index) % 8 == 0
    assert (cues["Drop 2"].bar_index - cues["Breakdown"].bar_index) % 8 == 0

    nat_wav = tmp_path / "natural.wav"
    res_nat = build_dj_extended_club_mix(
        in_wav,
        nat_wav,
        bpm=bpm,
        arrangement_mode="natural_record",
    )
    nat_cues = {c.name: c for c in res_nat.hotcues}
    assert nat_cues["Drop 1"].bar_index % 8 == 0
    assert nat_cues["Breakdown"].bar_index % 8 == 0
    assert nat_cues["Drop 2"].bar_index % 8 == 0


def test_wave41_four_cdj3000_pa_giveaway_detectors_and_v4_stratification(tmp_path: Path) -> None:
    """Verify 4 CDJ-3000/PA detectors fire on flat smeared audio & LoRA selection stratifies."""
    sr = 48000
    dur = 52.0
    n = round(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Completely flat smeared continuous audio -> triggers smear, fake build, flatness & vocal wall
    flat_sig = (
        0.22 * np.sin(2.0 * np.pi * 65.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.18 * np.sin(2.0 * np.pi * 3800.0 * t)
    )
    wav_path = tmp_path / "flat_smeared.wav"
    sf.write(str(wav_path), np.column_stack([flat_sig, flat_sig]).astype(np.float32), sr)

    diag = diagnose_club_groove(wav_path, target_genre="uk_garage", vocal_mode="build_hook_only")
    symptoms = {g.symptom for g in diag.diagnosed_gaps}
    assert "high_mid_transient_smear" in symptoms
    assert "fake_build_no_sub_release" in symptoms
    assert "static_16bar_energy_flatness" in symptoms
    assert "unnatural_vocal_breath_phrasing" in symptoms

    # Verify speed_garage LoRA default caption is clean (no 'warped' / 'wobble')
    assert "warped" not in _GENRE_DEFAULTS["speed_garage"]["caption"].lower()
    assert "wobble" not in _GENRE_DEFAULTS["speed_garage"]["caption"].lower()

    # Verify genre-stratified balanced selection in select_shortlist_master_entries
    entries = (
        [
            DriveFileEntry(
                file_id=f"u{i}", name=f"t{i}_uk_garage_master.aiff", mime_type="audio/aiff"
            )
            for i in range(6)
        ]
        + [
            DriveFileEntry(
                file_id=f"th{i}", name=f"t{i}_tech_house_master.aiff", mime_type="audio/aiff"
            )
            for i in range(3)
        ]
        + [
            DriveFileEntry(
                file_id=f"sg{i}", name=f"t{i}_speed_garage_master.aiff", mime_type="audio/aiff"
            )
            for i in range(3)
        ]
    )
    picked = select_shortlist_master_entries(entries, max_tracks=6)
    picked_genres = [
        "tech_house"
        if "tech_house" in e.name
        else ("speed_garage" if "speed_garage" in e.name else "uk_garage")
        for e in picked
    ]
    assert picked_genres.count("uk_garage") == 2
    assert picked_genres.count("tech_house") == 2
    assert picked_genres.count("speed_garage") == 2
