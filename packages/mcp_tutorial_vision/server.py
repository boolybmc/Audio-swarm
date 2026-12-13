"""Typed MCP tool handlers for native Gemini YouTube tutorial recipe extraction."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from packages.contracts import GenreRecipe, TargetGenre
from packages.hive_mind import HiveMindStore
from packages.mcp_tutorial_vision.extractor import (
    DEFAULT_GEMINI_VISION_MODEL,
    GeminiVideoClient,
    TutorialVisionExtractor,
    validate_youtube_url,
)


class TutorialVisionMCPServer:
    """MCP server exposing native Gemini YouTube tutorial extraction tools."""

    def __init__(
        self,
        *,
        extractor: TutorialVisionExtractor | None = None,
        gemini_client: GeminiVideoClient | None = None,
        hive_mind_store: HiveMindStore | None = None,
        model: str = DEFAULT_GEMINI_VISION_MODEL,
    ) -> None:
        self._extractor = (
            extractor
            if extractor is not None
            else TutorialVisionExtractor(
                gemini_client=gemini_client,
                hive_mind_store=hive_mind_store,
                model=model,
            )
        )

    @staticmethod
    def tool_definitions() -> list[dict[str, str]]:
        return [
            {
                "name": "tutorial_validate_youtube_url",
                "description": (
                    "Validate and canonicalize a YouTube video URL before Gemini analysis."
                ),
            },
            {
                "name": "tutorial_extract_genre_recipe",
                "description": (
                    "Pass a YouTube URL directly to native Gemini multimodal vision to extract "
                    "a validated GenreRecipe (and optionally persist it to Neon Hive Mind)."
                ),
            },
        ]

    @staticmethod
    def validate_url(youtube_url: str) -> dict[str, str]:
        """Validate and canonicalize a YouTube tutorial URL."""
        canonical = validate_youtube_url(youtube_url)
        return {"canonical_url": canonical}

    def extract_tutorial_recipe(
        self,
        *,
        youtube_url: str,
        target_genre: TargetGenre,
        recipe_id: UUID | None = None,
        persist: bool = False,
    ) -> GenreRecipe:
        """Extract a validated `GenreRecipe` directly from a YouTube tutorial URL."""
        return self._extractor.extract_recipe(
            youtube_url,
            target_genre=target_genre,
            recipe_id=recipe_id,
            persist=persist,
        )

    def extract_tutorial_recipe_dict(
        self,
        *,
        youtube_url: str,
        target_genre: TargetGenre,
        recipe_id: UUID | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Extract a `GenreRecipe` and return its JSON-serializable dictionary representation."""
        recipe = self.extract_tutorial_recipe(
            youtube_url=youtube_url,
            target_genre=target_genre,
            recipe_id=recipe_id,
            persist=persist,
        )
        return recipe.model_dump(mode="json")
