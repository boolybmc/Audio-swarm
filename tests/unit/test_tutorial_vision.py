"""Deterministic offline unit tests for `packages/mcp_tutorial_vision`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from pydantic import ValidationError

from packages.contracts import GenreRecipe, TargetGenre
from packages.hive_mind import HiveMindStore
from packages.mcp_tutorial_vision import (
    DEFAULT_GEMINI_VISION_MODEL,
    GoogleGenAIVideoClient,
    InvalidYouTubeURLError,
    RecipeExtractionError,
    TutorialVisionExtractor,
    TutorialVisionMCPServer,
    resolve_gemini_vision_model,
    validate_youtube_url,
)

PACKAGE_DIR = Path(__file__).resolve().parents[2] / "packages" / "mcp_tutorial_vision"


def _sample_gemini_recipe_json() -> str:
    return json.dumps(
        {
            "bpm_range": [130.0, 134.0],
            "swing_pct_range": [58.0, 62.0],
            "target_lufs": -8.5,
            "drum_pattern_notes": "2-step UKG kick on 1 and 'and' of 3, swung ghost snares.",
            "bass_synth_patch": {
                "architecture": "fm_organ_sub",
                "cutoff_hz": 450,
                "sidechain_duck_db": 4.5,
            },
            "mixing_chain": [
                {"stage": "hpf", "processor": "scipy_lr4_hpf", "cutoff_hz": 28.0},
                {"stage": "mono_sub", "processor": "midside_low_mono", "crossover_hz": 130.0},
            ],
            "arrangement_bars": {"intro": 16, "build": 8, "drop_1": 32, "outro": 16},
        }
    )


def test_zero_yt_dlp_usage_in_tutorial_vision_package() -> None:
    for py_file in PACKAGE_DIR.glob("*.py"):
        source = py_file.read_text(encoding="utf-8")
        assert "import yt_dlp" not in source
        assert "from yt_dlp" not in source
        assert "subprocess" not in source


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        ),
        (
            "https://youtu.be/dQw4w9WgXcQ?t=42",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        ),
        (
            "https://m.youtube.com/shorts/AbCdEf123_-",
            "https://www.youtube.com/watch?v=AbCdEf123_-",
        ),
        (
            "https://youtube.com/embed/1234567890A",
            "https://www.youtube.com/watch?v=1234567890A",
        ),
    ],
)
def test_validate_youtube_url_accepts_and_canonicalizes(raw_url: str, expected: str) -> None:
    assert validate_youtube_url(raw_url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "https://vimeo.com/123456789",
        "https://evil-youtube.com/watch?v=dQw4w9WgXcQ",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://www.youtube.com/watch?v=too_short",
        "https://www.youtube.com/watch",
        "https://youtu.be/",
    ],
)
def test_validate_youtube_url_rejects_non_youtube_and_malformed(bad_url: str) -> None:
    with pytest.raises(InvalidYouTubeURLError):
        validate_youtube_url(bad_url)


def test_extractor_parses_mocked_google_genai_into_frozen_recipe_and_persists() -> None:
    # Mock google.genai.Client directly to verify native Part.from_uri invocation
    fake_genai_client = MagicMock()
    fake_genai_client.models.generate_content.return_value = SimpleNamespace(
        text=_sample_gemini_recipe_json()
    )

    video_client = GoogleGenAIVideoClient(client=fake_genai_client)
    mock_store = MagicMock(spec=HiveMindStore)
    mock_store.upsert_recipe.side_effect = lambda recipe: recipe

    server = TutorialVisionMCPServer(gemini_client=video_client, hive_mind_store=mock_store)
    fixed_id = UUID("11111111-1111-4111-8111-111111111199")

    recipe = server.extract_tutorial_recipe(
        youtube_url="https://youtu.be/dQw4w9WgXcQ",
        target_genre="uk_garage",
        recipe_id=fixed_id,
        persist=True,
    )

    assert isinstance(recipe, GenreRecipe)
    assert recipe.recipe_id == fixed_id
    assert recipe.genre == "uk_garage"
    assert recipe.source_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert recipe.bpm_range == (130.0, 134.0)
    assert recipe.swing_pct_range == (58.0, 62.0)
    assert recipe.target_lufs == -8.5
    assert recipe.arrangement_bars["drop_1"] == 32

    # Confirm frozen contract immutability
    with pytest.raises(ValidationError):
        recipe.target_lufs = -6.0  # type: ignore[misc]

    # Confirm native multimodal URI call, default Gemini 3.5 Flash-Lite model, & Hive Mind upsert
    fake_genai_client.models.generate_content.assert_called_once()
    call_kwargs = fake_genai_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    parts = call_kwargs["contents"].parts
    assert parts[0].file_data.file_uri == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    mock_store.upsert_recipe.assert_called_once_with(recipe)


def test_tutorial_vision_default_model_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert DEFAULT_GEMINI_VISION_MODEL == "gemini-3.5-flash-lite"
    assert resolve_gemini_vision_model({}) == "gemini-3.5-flash-lite"
    assert TutorialVisionExtractor().model == "gemini-3.5-flash-lite"

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-pro-preview")
    assert resolve_gemini_vision_model() == "gemini-3.5-pro-preview"
    assert TutorialVisionExtractor().model == "gemini-3.5-pro-preview"
    assert TutorialVisionExtractor(model="custom-gemini").model == "custom-gemini"


def test_extractor_rejects_invalid_gemini_schema_payload() -> None:
    class _BadClient:
        def generate_recipe_json(
            self,
            *,
            youtube_url: str,
            target_genre: TargetGenre,
            prompt: str,
            model: str,
        ) -> dict[str, Any]:
            _ = (youtube_url, target_genre, prompt, model)
            return {
                "bpm_range": [140.0, 120.0],  # invalid: max < min
                "swing_pct_range": [55.0, 60.0],
                "target_lufs": -8.0,
                "drum_pattern_notes": "broken",
                "bass_synth_patch": {},
                "mixing_chain": [],
                "arrangement_bars": {"drop": 32},
            }

    extractor = TutorialVisionExtractor(gemini_client=_BadClient())
    with pytest.raises(RecipeExtractionError, match="GenreRecipe schema"):
        extractor.extract_recipe("https://youtu.be/dQw4w9WgXcQ", target_genre="speed_garage")
