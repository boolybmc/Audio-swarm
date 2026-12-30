"""Wave 38 unit tests: 2026 Modern 4x4 Nu-UKG DNA, anti-dubstep negatives, and drift detectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from packages.orchestrator.creative_spark import generate_three_spark_directions
from packages.orchestrator.groove_analyzer import (
    diagnose_club_groove,
    measure_club_groove_physics,
)
from packages.orchestrator.hit_dna import filter_cross_genre_taste_traits
from packages.orchestrator.producer_director import plan_director_brief
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt
from packages.orchestrator.songwriter_planner import plan_song_blueprint


def _synth_drum_loop(
    path: Path,
    *,
    bpm: float = 134.0,
    bars: int = 8,
    sr: int = 24000,
    kick_beats: tuple[int, ...] = (0, 1, 2, 3),
    snare_beats: tuple[int, ...] = (1, 3),
    hat_offbeats: bool = True,
) -> Path:
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    n = round(bars * bar_sec * sr)
    sig = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(38)

    kick_len = round(0.11 * sr)
    tk = np.arange(kick_len, dtype=np.float64) / float(sr)
    kick = 0.72 * np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk * 38.0)) * tk) * np.exp(-tk * 22.0)

    sn_len = round(0.10 * sr)
    ts = np.arange(sn_len, dtype=np.float64) / float(sr)
    snare = (
        0.48 * np.sin(2.0 * np.pi * 1850.0 * ts) + 0.35 * rng.normal(0.0, 1.0, sn_len)
    ) * np.exp(-ts * 34.0)

    hat_len = round(0.04 * sr)
    th = np.arange(hat_len, dtype=np.float64) / float(sr)
    hat = 0.22 * np.sin(2.0 * np.pi * 6200.0 * th) * np.exp(-th * 75.0)

    for bar in range(bars):
        bar_off = round(bar * bar_sec * sr)
        for b in kick_beats:
            pos = bar_off + round(b * beat_sec * sr)
            end = min(n, pos + kick_len)
            sig[pos:end] += kick[: end - pos]
        for b in snare_beats:
            pos = bar_off + round(b * beat_sec * sr)
            end = min(n, pos + sn_len)
            sig[pos:end] += snare[: end - pos]
        if hat_offbeats:
            for half_b in (0.5, 1.5, 2.5, 3.5):
                pos = bar_off + round(half_b * beat_sec * sr)
                end = min(n, pos + hat_len)
                sig[pos:end] += hat[: end - pos]

    peak = float(np.max(np.abs(sig))) + 1e-9
    sig = 0.85 * sig / peak
    stereo = np.column_stack([sig, sig])
    sf.write(path, stereo, sr, subtype="PCM_16")
    return path


def test_modern_4x4_ukg_prompts_purge_2step_and_wobble_and_prioritize_anti_dubstep() -> None:
    compiled = compile_taste_scaps_prompt(
        target_genre="uk_garage",
        creative_prompt="modern bouncy club roller",
        explicit_target_bpm=134.0,
    )
    scaps_low = compiled.scaps_prompt.lower()
    assert "4x4" in scaps_low or "four-on-the-floor" in scaps_low
    assert "2-step" not in scaps_low
    assert "wobble" not in scaps_low
    assert "dubstep" in compiled.negative_prompt.lower()
    assert "half-time" in compiled.negative_prompt.lower()
    assert "2-step" in compiled.negative_prompt.lower()

    plan = plan_song_blueprint(
        creative_prompt="upbeat London garage club bounce",
        target_genre="uk_garage",
        bpm=134.0,
        key_musical="A minor",
        is_private_unreleased=True,
    )
    cap_low = plan.producer_caption.lower()
    assert "four-on-the-floor" in cap_low or "4x4" in cap_low
    assert "2-step" not in cap_low
    assert "wobble" not in cap_low
    assert "reese" not in cap_low
    assert "dubstep" in plan.negative_prompt.lower()[:120]

    # Director brief must never inject "2-step" or "half-time snare" and keeps anti-dubstep upfront
    brief = plan_director_brief(
        target_genre="uk_garage",
        seed_salt="wave38-check",
        use_gemini=False,
    )
    assert "2-step" not in brief.describe_your_track_prompt.lower()
    assert "half-time snare" not in brief.describe_your_track_prompt.lower()
    assert "dubstep" in brief.negative_prompt.lower()[:160]


def test_creative_spark_and_trait_filter_enforce_4x4_bounce_and_strip_2step() -> None:
    dirs = generate_three_spark_directions(
        'bouncy club hook "Wait a minute"',
        target_genre="uk_garage",
    )
    assert len(dirs) == 3
    for d in dirs:
        assert (
            "4x4" in d.creative_prompt.lower() or "four-on-the-floor" in d.creative_prompt.lower()
        )
        assert "zero dubstep" in d.creative_prompt.lower()

    filtered = filter_cross_genre_taste_traits(
        ["clean mono sub", "tight 2-step pocket", "reese bass drive", "swung 909 drums"],
        target_genre="uk_garage",
        melodic_density="bass_hook_stabs",
    )
    assert "clean mono sub" in filtered
    assert "swung 909 drums" in filtered
    assert "tight 2-step pocket" not in filtered
    assert "reese bass drive" not in filtered


def test_groove_analyzer_distinguishes_4x4_ukg_from_halftime_dubstep_and_broken_2step(
    tmp_path: Path,
) -> None:
    # 1. Authentic 4x4 Nu-UKG: kick on 1,2,3,4 + snare/clap on 2 & 4 + offbeat hats
    ukg_4x4 = _synth_drum_loop(
        tmp_path / "ukg_4x4.wav",
        bpm=134.0,
        bars=10,
        kick_beats=(0, 1, 2, 3),
        snare_beats=(1, 3),
        hat_offbeats=True,
    )
    p_4x4 = measure_club_groove_physics(ukg_4x4, bpm=134.0)
    assert p_4x4.kick_min_beat_ratio >= 0.55
    assert p_4x4.backbeat_24_vs_beat3_ratio >= 1.2
    diag_4x4 = diagnose_club_groove(ukg_4x4, target_genre="uk_garage")
    symptoms_4x4 = {g.symptom for g in diag_4x4.diagnosed_gaps}
    assert "halftime_dubstep_drift" not in symptoms_4x4
    assert "broken_2step_missing_kick" not in symptoms_4x4

    # 2. Half-time Dubstep: kick ONLY on beat 1, loud snare slam ONLY on beat 3!
    dubstep = _synth_drum_loop(
        tmp_path / "halftime_dubstep.wav",
        bpm=134.0,
        bars=10,
        kick_beats=(0,),
        snare_beats=(2,),
        hat_offbeats=True,
    )
    p_dub = measure_club_groove_physics(dubstep, bpm=134.0)
    assert p_dub.backbeat_24_vs_beat3_ratio < 0.72
    diag_dub = diagnose_club_groove(dubstep, target_genre="uk_garage")
    assert any(g.symptom == "halftime_dubstep_drift" for g in diag_dub.diagnosed_gaps)
