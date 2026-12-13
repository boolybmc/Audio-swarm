"""Contract tests for frozen Pydantic v2 schemas and golden genre recipes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from packages.contracts import (
    CriticVerdict,
    DJMetadataPlan,
    DSPAnalysisReport,
    GenreRecipe,
    HotCue,
    JobTicket,
    SegmentMarker,
    SynthesisRequest,
    TrackManifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_track_manifest(**overrides: Any) -> TrackManifest:
    data: dict[str, Any] = {
        "track_id": uuid4(),
        "source_drive_file_id": "1AbCdEfGhIjKlMnOpQrStUvWxYz",
        "source_sha256": "a" * 64,
        "original_filename": "late_night_dub_v1.wav",
        "staging_b2_key": "staging/late_night_dub_v1.wav",
        "duration_sec": 214.5,
        "rights_attestation_confirmed": True,
        "target_genre": "uk_garage",
    }
    data.update(overrides)
    return TrackManifest(**data)


def _make_segment_marker(**overrides: Any) -> SegmentMarker:
    data: dict[str, Any] = {
        "label": "drop",
        "start_sec": 29.09,
        "end_sec": 87.27,
        "start_bar": 16,
        "end_bar": 48,
    }
    data.update(overrides)
    return SegmentMarker(**data)


def _make_dsp_report(**overrides: Any) -> DSPAnalysisReport:
    data: dict[str, Any] = {
        "bpm": 132.0,
        "bpm_confidence": 0.98,
        "downbeat_sec": 0.012,
        "beat_grid_sec": [0.012, 0.4665, 0.9211, 1.3756],
        "swing_ratio_pct": 60.0,
        "key_camelot": "8A",
        "key_musical": "A minor",
        "sub_mono_correlation_120hz": 0.96,
        "integrated_lufs": -8.4,
        "true_peak_dbtp": -1.05,
        "crest_factor_db": 7.8,
        "structural_segments": [_make_segment_marker()],
        "stem_b2_keys": {
            "drums": "stems/track1/drums.wav",
            "bass": "stems/track1/bass.wav",
            "vocals": "stems/track1/vocals.wav",
            "other": "stems/track1/other.wav",
        },
    }
    data.update(overrides)
    return DSPAnalysisReport(**data)


def _make_genre_recipe(**overrides: Any) -> GenreRecipe:
    data: dict[str, Any] = {
        "recipe_id": uuid4(),
        "genre": "uk_garage",
        "source_url": "https://example.com/ukg-recipe",
        "bpm_range": (130.0, 134.0),
        "swing_pct_range": (58.0, 62.0),
        "target_lufs": -8.5,
        "drum_pattern_notes": "2-step swung syncopated kick and rim pattern",
        "bass_synth_patch": {"type": "fm_organ", "cutoff_hz": 420},
        "mixing_chain": [{"processor": "lr4_hpf", "cutoff_hz": 28.0}],
        "arrangement_bars": {"intro": 16, "drop": 32, "outro": 16},
        "embedding": [0.1, -0.2, 0.3],
    }
    data.update(overrides)
    return GenreRecipe(**data)


def _make_synthesis_request(**overrides: Any) -> SynthesisRequest:
    data: dict[str, Any] = {
        "engine": "ace_step_15_xl_sft",
        "mode": "cover",
        "cover_strength": 0.65,
        "adapter_id": "lokr-ukg-v1",
        "repaint_window_sec": (16.0, 48.0),
        "duration_sec": 180.0,
        "stage": "full_render",
    }
    data.update(overrides)
    return SynthesisRequest(**data)


def _make_critic_verdict(**overrides: Any) -> CriticVerdict:
    data: dict[str, Any] = {
        "dsp_hard_pass": True,
        "dsp_failures": [],
        "clap2_anchor_sim": 0.84,
        "clap2_text_sim": 0.51,
        "gemini_structure_score": None,
        "composite_score": 0.86,
        "accepted": True,
        "actionable_feedback": "All hard DSP and CLAP2 gates passed.",
    }
    data.update(overrides)
    return CriticVerdict(**data)


def _make_job_ticket(**overrides: Any) -> JobTicket:
    data: dict[str, Any] = {
        "job_id": uuid4(),
        "track_id": uuid4(),
        "status": "queued",
        "compute_tier": "modal_l4",
        "lease_owner": "hub-worker-01",
        "lease_expires_at": datetime(2026, 12, 12, 18, 0, 0, tzinfo=UTC),
        "retry_count": 0,
        "estimated_cost_usd": 0.0,
        "output_artifacts": {"master_aiff": "exports/track1_v1.aiff"},
    }
    data.update(overrides)
    return JobTicket(**data)


def _make_hotcue(**overrides: Any) -> HotCue:
    data: dict[str, Any] = {
        "index": 0,
        "time_ms": 0,
        "rgb_hex": "#FF0055",
        "label": "Intro",
    }
    data.update(overrides)
    return HotCue(**data)


def _make_dj_metadata_plan(**overrides: Any) -> DJMetadataPlan:
    data: dict[str, Any] = {
        "bpm": 132.0,
        "key_camelot": "8A",
        "hotcues": [
            _make_hotcue(index=0, time_ms=0, rgb_hex="#00CC66", label="Intro"),
            _make_hotcue(index=1, time_ms=29090, rgb_hex="#FF3300", label="Drop 1"),
        ],
        "export_formats": ["aiff", "wav", "mp3"],
        "version_hash": "v1-9f86d081884c",
    }
    data.update(overrides)
    return DJMetadataPlan(**data)


def test_round_trip_json_serialization_all_models() -> None:
    """Every contract model must survive a strict JSON dump/validate round trip."""
    instances = [
        _make_track_manifest(),
        _make_segment_marker(),
        _make_dsp_report(),
        _make_genre_recipe(),
        _make_synthesis_request(),
        _make_critic_verdict(),
        _make_job_ticket(),
        _make_hotcue(),
        _make_dj_metadata_plan(),
    ]
    for model in instances:
        encoded = model.model_dump_json()
        decoded = type(model).model_validate_json(encoded)
        assert decoded == model


def test_models_are_frozen_immutable() -> None:
    """Contract models must reject attribute mutation."""
    manifest = _make_track_manifest()
    with pytest.raises(ValidationError):
        manifest.output_version = 2  # type: ignore[misc]

    ticket = _make_job_ticket()
    with pytest.raises(ValidationError):
        ticket.status = "completed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("factory", "extra_field"),
    [
        (_make_track_manifest, {"unexpected_key": "boom"}),
        (_make_segment_marker, {"bar_length": 32}),
        (_make_dsp_report, {"loudness_range": 4.2}),
        (_make_genre_recipe, {"extra_notes": "nope"}),
        (_make_synthesis_request, {"seed": 42}),
        (_make_critic_verdict, {"override": True}),
        (_make_job_ticket, {"region": "us-east-1"}),
        (_make_hotcue, {"color_name": "red"}),
        (_make_dj_metadata_plan, {"serato_version": "3.0"}),
    ],
)
def test_strict_extra_field_rejection(factory: Any, extra_field: dict[str, Any]) -> None:
    """Every contract model must forbid undeclared extra fields."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        factory(**extra_field)


def test_track_manifest_defaults_and_rights_attestation_gate() -> None:
    """TrackManifest must enforce defaults and reject rights_attestation_confirmed=False."""
    manifest = _make_track_manifest()
    assert manifest.sample_rate == 48000
    assert manifest.is_private_unreleased is True
    assert manifest.output_version == 1

    with pytest.raises(ValidationError, match="rights_attestation_confirmed must be True"):
        _make_track_manifest(rights_attestation_confirmed=False)

    with pytest.raises(ValidationError):
        _make_track_manifest(duration_sec=0.0)

    with pytest.raises(ValidationError):
        _make_track_manifest(output_version=0)


def test_segment_marker_bounds() -> None:
    """SegmentMarker must enforce end_sec > start_sec and end_bar > start_bar."""
    with pytest.raises(ValidationError, match="end_sec must be strictly greater than start_sec"):
        _make_segment_marker(start_sec=30.0, end_sec=30.0)

    with pytest.raises(ValidationError, match="end_bar must be strictly greater than start_bar"):
        _make_segment_marker(start_bar=16, end_bar=16)


def test_stable_audio_sfx_duration_limit() -> None:
    """stable_audio_sfx must allow <= 45.0s and reject > 45.0s."""
    valid_sfx = _make_synthesis_request(engine="stable_audio_sfx", duration_sec=45.0)
    assert valid_sfx.duration_sec == 45.0

    with pytest.raises(ValidationError, match=r"45\.0"):
        _make_synthesis_request(engine="stable_audio_sfx", duration_sec=45.01)

    with pytest.raises(ValidationError, match=r"45\.0"):
        _make_synthesis_request(engine="stable_audio_sfx", duration_sec=90.0)

    long_ace = _make_synthesis_request(engine="ace_step_15_xl_base", duration_sec=240.0)
    assert long_ace.duration_sec == 240.0


@pytest.mark.parametrize("cover_strength", [0.15, 0.5, 0.95])
def test_cover_strength_valid_bounds(cover_strength: float) -> None:
    """cover_strength accepts inclusive bounds [0.15, 0.95]."""
    req = _make_synthesis_request(cover_strength=cover_strength)
    assert req.cover_strength == cover_strength


@pytest.mark.parametrize("cover_strength", [0.0, 0.1499, 0.9501, 1.0, -0.2])
def test_cover_strength_invalid_bounds(cover_strength: float) -> None:
    """cover_strength rejects values outside [0.15, 0.95]."""
    with pytest.raises(ValidationError):
        _make_synthesis_request(cover_strength=cover_strength)


def test_repaint_window_validation() -> None:
    """repaint_window_sec must satisfy 0.0 <= start < end."""
    with pytest.raises(ValidationError, match="repaint_window_sec"):
        _make_synthesis_request(repaint_window_sec=(32.0, 32.0))

    with pytest.raises(ValidationError, match="repaint_window_sec"):
        _make_synthesis_request(repaint_window_sec=(-1.0, 10.0))


@pytest.mark.parametrize(
    "valid_key",
    [f"{num}{letter}" for num in range(1, 13) for letter in ("A", "B")],
)
def test_valid_camelot_keys(valid_key: str) -> None:
    """All 24 canonical Camelot keys (1A-12B) must validate."""
    report = _make_dsp_report(key_camelot=valid_key)
    plan = _make_dj_metadata_plan(key_camelot=valid_key)
    assert report.key_camelot == valid_key
    assert plan.key_camelot == valid_key


@pytest.mark.parametrize(
    "invalid_key",
    ["0A", "0B", "13A", "13B", "08A", "8a", "8b", "8C", "A8", "", "Am", "12"],
)
def test_invalid_camelot_keys(invalid_key: str) -> None:
    """Invalid Camelot keys must be rejected in DSPAnalysisReport and DJMetadataPlan."""
    with pytest.raises(ValidationError, match="Invalid Camelot key"):
        _make_dsp_report(key_camelot=invalid_key)

    with pytest.raises(ValidationError, match="Invalid Camelot key"):
        _make_dj_metadata_plan(key_camelot=invalid_key)


def test_dj_metadata_plan_hotcue_validation() -> None:
    """HotCue enforces index 0-7, RGB hex format, and unique indices in DJMetadataPlan."""
    with pytest.raises(ValidationError):
        _make_hotcue(index=8)

    with pytest.raises(ValidationError, match="Invalid rgb_hex"):
        _make_hotcue(rgb_hex="FF0055")

    with pytest.raises(ValidationError, match="unique"):
        _make_dj_metadata_plan(
            hotcues=[
                _make_hotcue(index=1, time_ms=1000, label="Cue A"),
                _make_hotcue(index=1, time_ms=2000, label="Cue B"),
            ]
        )


def test_genre_recipes_config_validates_against_contract() -> None:
    """config/genre_recipes.json must strictly satisfy GenreRecipe and expected club templates."""
    recipes_path = REPO_ROOT / "config" / "genre_recipes.json"
    raw_recipes = json.loads(recipes_path.read_text(encoding="utf-8"))
    recipes = [GenreRecipe.model_validate(item) for item in raw_recipes]
    by_genre = {recipe.genre: recipe for recipe in recipes}

    expected_targets = {
        "uk_garage": (132.0, 60.0),
        "speed_garage": (136.0, 58.0),
        "bassline": (138.0, 55.0),
        "tech_house": (128.0, 51.0),
    }
    assert set(by_genre.keys()) == set(expected_targets.keys())

    for genre, (nominal_bpm, nominal_swing) in expected_targets.items():
        recipe = by_genre[genre]
        assert recipe.bpm_range[0] <= nominal_bpm <= recipe.bpm_range[1]
        assert recipe.swing_pct_range[0] <= nominal_swing <= recipe.swing_pct_range[1]
        assert sum(recipe.arrangement_bars.values()) >= 64
