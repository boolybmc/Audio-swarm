"""Wave 42+43 Root-Cause Realism Leap unit tests (pure offline, deterministic)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from packages.club_midside_master.club_finisher import (
    apply_crate_spectral_match,
    rebalance_club_stems_like_pro_engineer,
)
from packages.club_midside_master.mastering import (
    _measure_lufs,
    apply_true_peak_brickwall_limiter,
)
from packages.orchestrator.creative_spark import generate_three_spark_directions
from packages.orchestrator.producer_director import (
    SystemIntelligenceSnapshot,
    plan_director_brief,
    select_best_human_engine,
    select_latest_cached_taste_lora,
)
from packages.orchestrator.songwriter_planner import plan_song_blueprint
from packages.orchestrator.taste_learner import GenreLearnedPriors, LearnedProducerProfile
from packages.workers.modal_worker import _stage_compact_clap2_excerpt


def test_ai_on_ai_lora_blocked_by_default_and_opt_in_works() -> None:
    """AI-self-distilled booly_club_v* adapters must NOT auto-load unless explicitly opted in."""
    name_default, scale_default = select_latest_cached_taste_lora(
        ["booly_club_v1", "booly_club_v3", "booly_club_v4"],
        engine="ace_step_15_xl_sft",
        genre="uk_garage",
    )
    assert name_default == ""
    assert scale_default == 0.0

    # Human studio provenance adapters still auto-load cleanly
    name_human, scale_human = select_latest_cached_taste_lora(
        ["booly_club_v3", "studio_london_909_v1"],
        engine="ace_step_15_xl",
        genre="uk_garage",
    )
    assert name_human == "studio_london_909_v1"
    assert 0.35 <= scale_human <= 0.50

    # Explicit opt-in still selects highest booly_club_vN
    name_optin, _ = select_latest_cached_taste_lora(
        ["booly_club_v2", "booly_club_v4"],
        engine="ace_step_15_xl_sft",
        genre="uk_garage",
        allow_ai_shortlist_lora=True,
    )
    assert name_optin == "booly_club_v4"


def test_create_original_prefers_flash_over_legacy_sft_taste_prior() -> None:
    """Legacy XL-SFT Taste Brain winners must not downgrade Create Original away from Flash."""
    legacy_profile = LearnedProducerProfile(
        genres={
            "uk_garage": GenreLearnedPriors(
                genre="uk_garage",
                kept_count=8,
                preferred_engine="ace_step_15_xl_sft",
            )
        }
    )
    eng, _ = select_best_human_engine(
        genre="uk_garage",
        is_remix=False,
        cached_models={"ace_music_v1_flash": True, "ace_step_15_xl_sft": True},
        learned_profile=legacy_profile,
    )
    assert eng == "ace_music_v1_flash"

    # Creative Spark also defaults to zero AI-on-AI LoRA
    dirs = generate_three_spark_directions("bouncy london 4x4", target_genre="uk_garage")
    assert all(d.lora_adapter_name == "" for d in dirs)


def test_corrupted_dark_crate_dna_skipped_and_dub_echo_opt_in() -> None:
    """Corrupted dark crate profiles must not muffle highs, and dub echoes require opt-in."""
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + 0.08 * np.sin(2.0 * np.pi * 9000.0 * t)
    stereo = np.column_stack([sig, sig])

    corrupted_dark_bands = {
        "sub_30_90": -2.62,
        "punch_90_220": -6.43,
        "low_mid_220_500": -12.66,
        "mid_500_2000": -14.69,
        "presence_2k_6k": -15.48,
        "air_6k_14k": -17.57,
    }
    out, applied = apply_crate_spectral_match(stereo, sr, corrupted_dark_bands, blend=0.55)
    assert applied is False
    assert np.allclose(out, stereo)

    # Dub micro-echo must NOT smear clean dry mixes when extra_dub_space=False
    stems = {
        "drums": stereo.copy(),
        "bass": stereo.copy(),
        "other": stereo.copy(),
        "vocals": stereo.copy(),
    }
    _, _, _, dub_default = rebalance_club_stems_like_pro_engineer(
        stems, sr, bpm=134.0, target_genre="uk_garage", extra_dub_space=False
    )
    assert dub_default is False
    _, _, _, dub_optin = rebalance_club_stems_like_pro_engineer(
        stems, sr, bpm=134.0, target_genre="uk_garage", extra_dub_space=True
    )
    assert dub_optin is True


def test_split_band_closed_loop_limiter_hits_club_lufs_and_peak_ceiling() -> None:
    """Closed-loop split-band limiter hits target LUFS tightly while respecting -1.0 dBTP."""
    sr = 48000
    t = np.arange(sr * 3, dtype=np.float64) / sr
    # Synthetic kick+sub+hat club groove with realistic peak transients
    sub = 0.22 * np.sin(2.0 * np.pi * 55.0 * t)
    hats = 0.06 * np.sin(2.0 * np.pi * 8500.0 * t) * (np.sin(2.0 * np.pi * 4.4 * t) > 0.7)
    kick_env = np.exp(-((t % 0.45) * 28.0))
    kick = 0.55 * kick_env * np.sin(2.0 * np.pi * (52.0 + 95.0 * kick_env) * t)
    mix = np.column_stack([sub + kick + hats, sub + kick + hats * 0.92])

    limited = apply_true_peak_brickwall_limiter(
        mix, sr, target_lufs=-8.2, ceiling_dbtp=-1.0, min_crest_factor_db=6.0
    )
    out_lufs = _measure_lufs(limited, sr)
    peak_db = 20.0 * np.log10(float(np.max(np.abs(limited))) + 1e-12)
    assert -8.9 <= out_lufs <= -7.7
    assert peak_db <= -0.95


def test_clean_non_truncated_caption_and_composite_clap2_excerpt(tmp_path: Path) -> None:
    """Captions must never truncate mid-word, and CLAP2 excerpts must capture Drop 1 + Drop 2."""
    plan = plan_song_blueprint(
        creative_prompt="Sammy Virji x Interplanetary Criminal 4x4 club banger with bouncy bass",
        target_genre="uk_garage",
        bpm=134.0,
        is_private_unreleased=True,
    )
    assert "four-," not in plan.producer_caption
    assert not plan.producer_caption.endswith("-")
    assert len(plan.producer_caption) <= 360
    assert "[Intro]" in plan.lyrics_with_tags
    assert "[Build]" in plan.lyrics_with_tags
    assert "[Outro]" in plan.lyrics_with_tags

    # 120s track: quiet center breakdown (45-75s), loud Drop 1 (20-44s) & Drop 2 (76-110s)
    sr = 48000
    n = sr * 120
    t = np.arange(n, dtype=np.float32) / sr
    env = np.full(n, 0.05, dtype=np.float32)
    env[sr * 20 : sr * 44] = 0.65  # Drop 1
    env[sr * 76 : sr * 110] = 0.70  # Drop 2
    wav_arr = np.column_stack([env * np.sin(2.0 * np.pi * 110.0 * t)] * 2)
    src = tmp_path / "full_120s.wav"
    dst = tmp_path / "clap2_45s.wav"
    sf.write(str(src), wav_arr, sr)

    ok = _stage_compact_clap2_excerpt(src, dst, max_sec=45.0, target_sr=32000)
    assert ok is True
    ex, ex_sr = sf.read(str(dst), dtype="float32")
    assert ex_sr == 32000
    # Composite Drop 1 + Breakdown + Drop 2 must have high RMS (unlike silent center breakdown!)
    rms = float(np.sqrt(np.mean(np.square(ex))))
    assert rms > 0.30

    # Create Original brief defaults to clean 2-bus mastering (club_humanize_stems=False)
    snap = SystemIntelligenceSnapshot(
        cached_models={"ace_music_v1_flash": True},
        available_loras=("booly_club_v3", "booly_club_v4"),
        modal_mtd_spend_usd=1.0,
        modal_soft_cap_usd=28.0,
        taste_stage="personalized",
        total_ratings=12,
        positive_traits=(),
        negative_avoidances=(),
        recent_artist_combos=(),
        recent_keys=(),
        recent_twists=(),
    )
    brief = plan_director_brief(
        mode="create_original",
        target_genre="uk_garage",
        use_gemini=False,
        snapshot=snap,
    )
    assert brief.club_humanize_stems is False
    assert brief.lora_adapter_name == ""
