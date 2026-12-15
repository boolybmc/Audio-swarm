"""Native Gemini YouTube Agentic Video URL recipe extractor using `google-genai`.

Passes canonical YouTube URLs directly to Gemini multimodal structured output —
NEVER installs, imports, or invokes `yt-dlp`.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable
from urllib.parse import parse_qs, urlparse
from uuid import UUID, uuid4

from google import genai
from google.genai import types

from packages.contracts import GenreRecipe, TargetGenre
from packages.hive_mind import HiveMindStore

DEFAULT_GEMINI_VISION_MODEL = "gemini-3.5-flash-lite"


def resolve_gemini_vision_model(env: Mapping[str, str] | None = None) -> str:
    """Resolve tutorial vision model from `GEMINI_MODEL` (default `gemini-3.5-flash-lite`)."""
    source = env if env is not None else os.environ
    return (source.get("GEMINI_MODEL") or "").strip() or DEFAULT_GEMINI_VISION_MODEL


_ALLOWED_YOUTUBE_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
    }
)
_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


class InvalidYouTubeURLError(ValueError):
    """Raised when a URL is malformed or not a supported YouTube video URL."""


class RecipeExtractionError(RuntimeError):
    """Raised when Gemini fails to return a valid `GenreRecipe` payload."""


@runtime_checkable
class GeminiVideoClient(Protocol):
    """Injectable protocol for native Gemini multimodal YouTube URL analysis."""

    def generate_recipe_json(
        self,
        *,
        youtube_url: str,
        target_genre: TargetGenre,
        prompt: str,
        model: str,
    ) -> str | Mapping[str, Any]:
        """Analyze a YouTube video URL and return structured JSON for a `GenreRecipe`."""
        ...


def validate_youtube_url(url: str) -> str:
    """Validate a YouTube video URL and return its canonical watch URL.

    Rejects non-YouTube domains, non-HTTP(S) schemes, and malformed/missing video IDs.
    """
    if not isinstance(url, str) or not url.strip():
        raise InvalidYouTubeURLError("YouTube URL must be a non-empty string")

    raw = url.strip()
    parsed = urlparse(raw)
    if parsed.scheme not in ("https", "http"):
        raise InvalidYouTubeURLError(
            f"Unsupported URL scheme '{parsed.scheme}'; expected https:// YouTube URL"
        )

    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_YOUTUBE_HOSTS:
        raise InvalidYouTubeURLError(
            f"Unsupported host '{host}'; only official YouTube video URLs are allowed"
        )

    video_id: str | None = None
    path_parts = [part for part in parsed.path.split("/") if part]

    if host == "youtu.be":
        if len(path_parts) == 1:
            video_id = path_parts[0]
    elif parsed.path == "/watch":
        v_values = parse_qs(parsed.query).get("v", [])
        if len(v_values) == 1:
            video_id = v_values[0]
    elif len(path_parts) == 2 and path_parts[0] in ("shorts", "embed", "live"):
        video_id = path_parts[1]

    if video_id is None or not _YOUTUBE_VIDEO_ID_RE.fullmatch(video_id):
        raise InvalidYouTubeURLError(
            f"Could not extract a valid 11-character YouTube video ID from '{raw}'"
        )

    return f"https://www.youtube.com/watch?v={video_id}"


def build_extraction_prompt(target_genre: TargetGenre) -> str:
    """Construct the structured extraction prompt for Gemini multimodal video analysis."""
    return (
        f"Watch this music production tutorial for club genre '{target_genre}' and extract a "
        "strict JSON object matching the GenreRecipe schema with keys:\n"
        "- genre: exact target genre literal\n"
        "- bpm_range: [min_bpm, max_bpm] (0 < min <= max)\n"
        "- swing_pct_range: [min_swing_pct, max_swing_pct] within [45.0, 75.0]\n"
        "- target_lufs: float (e.g. -8.5)\n"
        "- drum_pattern_notes: detailed rhythm, kick/snare/hat syncopation, and swing notes\n"
        "- bass_synth_patch: JSON object describing oscillator, FM/filter/envelope, and sidechain\n"
        "- mixing_chain: JSON array of processing stages (HPF, mono sub, comp, limiter)\n"
        "- arrangement_bars: JSON object mapping section names (intro, build, drop_1) to bars\n"
        "Return JSON only without markdown fences."
    )


def resolve_gemini_api_key(env: Mapping[str, str] | None = None) -> str:
    """Resolve the Gemini API key from `GEMINI_API_KEY` (fallback `GOOGLE_API_KEY`)."""
    source = env if env is not None else os.environ
    api_key = (source.get("GEMINI_API_KEY") or source.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise RecipeExtractionError(
            "GEMINI_API_KEY is required when no injected Gemini client is provided"
        )
    return api_key


class GoogleGenAIVideoClient:
    """Production `google-genai` client sending YouTube URLs directly to Gemini."""

    def __init__(self, *, api_key: str | None = None, client: genai.Client | None = None) -> None:
        if client is not None:
            self._client = client
        else:
            resolved_key = (api_key or "").strip() or resolve_gemini_api_key()
            self._client = genai.Client(api_key=resolved_key)

    def generate_recipe_json(
        self,
        *,
        youtube_url: str,
        target_genre: TargetGenre,
        prompt: str,
        model: str,
    ) -> str:
        _ = target_genre
        canonical_url = validate_youtube_url(youtube_url)
        contents = types.Content(
            role="user",
            parts=[
                types.Part.from_uri(file_uri=canonical_url, mime_type="video/mp4"),
                types.Part.from_text(text=prompt),
            ],
        )
        response = self._client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RecipeExtractionError("Gemini returned an empty response for YouTube tutorial")
        return text


class TutorialVisionExtractor:
    """Extracts frozen `GenreRecipe` entries from YouTube tutorials via native Gemini vision."""

    def __init__(
        self,
        *,
        gemini_client: GeminiVideoClient | None = None,
        hive_mind_store: HiveMindStore | None = None,
        model: str | None = None,
    ) -> None:
        self._gemini_client = gemini_client
        self._store = hive_mind_store
        self._model = (
            model.strip()
            if isinstance(model, str) and model.strip()
            else resolve_gemini_vision_model()
        )

    @property
    def model(self) -> str:
        return self._model

    def _get_client(self) -> GeminiVideoClient:
        if self._gemini_client is None:
            self._gemini_client = GoogleGenAIVideoClient()
        return self._gemini_client

    def extract_recipe(
        self,
        youtube_url: str,
        *,
        target_genre: TargetGenre,
        recipe_id: UUID | None = None,
        persist: bool = False,
    ) -> GenreRecipe:
        """Extract a validated `GenreRecipe` from a YouTube tutorial URL."""
        canonical_url = validate_youtube_url(youtube_url)
        prompt = build_extraction_prompt(target_genre)
        raw_output = self._get_client().generate_recipe_json(
            youtube_url=canonical_url,
            target_genre=target_genre,
            prompt=prompt,
            model=self._model,
        )

        payload: dict[str, Any]
        if isinstance(raw_output, Mapping):
            payload = dict(raw_output)
        else:
            cleaned = raw_output.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                raise RecipeExtractionError(
                    f"Gemini returned invalid JSON for '{canonical_url}': {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise RecipeExtractionError("Expected a JSON object matching GenreRecipe")
            payload = parsed

        payload.setdefault("recipe_id", str(recipe_id or uuid4()))
        payload["genre"] = target_genre
        payload["source_url"] = canonical_url

        if isinstance(payload.get("bpm_range"), list):
            payload["bpm_range"] = tuple(payload["bpm_range"])
        if isinstance(payload.get("swing_pct_range"), list):
            payload["swing_pct_range"] = tuple(payload["swing_pct_range"])

        try:
            recipe = GenreRecipe.model_validate(payload)
        except Exception as exc:
            raise RecipeExtractionError(
                f"Extracted payload failed GenreRecipe schema: {exc}"
            ) from exc

        if persist:
            if self._store is None:
                raise RecipeExtractionError(
                    "persist=True requested, but no HiveMindStore was configured"
                )
            recipe = self._store.upsert_recipe(recipe)

        return recipe
