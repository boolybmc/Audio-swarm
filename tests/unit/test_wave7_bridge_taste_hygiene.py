"""Wave 7 unit tests: Taste Brain trait hygiene, word-boundary prompt scrub, and Studio bridge."""

from __future__ import annotations

from pathlib import Path

from packages.orchestrator.taste_learner import (
    _is_clean_musical_clause,
    learn_producer_taste_profile,
)
from packages.orchestrator.taste_memory import _scrub_text


def test_taste_learner_filters_synthetic_autopilot_score_fragments() -> None:
    """Synthetic shortlist notes/tags must never leak into learned musical positive_traits."""
    entries = [
        {
            "feedback_id": "fb-wave6-1",
            "job_id": "job-1",
            "track_filename": "original_tech_house_1.wav",
            "target_genre": "tech_house",
            "verdict": "keep",
            "critic_score": 8.6,
            "notes": "Autopilot shortlist winner (8.60/10)",
            "engine": "ace_music_v1_flash",
            "remix_strength": 0.68,
            "creative_prompt": (
                "Raw 129.5 BPM A-minor tech-house white-label. Swung 909 kit, "
                "warm analog bassline, sparse tape-echoed minor-9th dub stabs, "
                "minimal spoken vocal hooks, rolling groove."
            ),
            "tags": ["autopilot_shortlist", "tech_house"],
            "recorded_utc": "2026-12-30T00:00:36Z",
            "signal_source": "autopilot_shortlist",
            "dsp_signature": {
                "bpm": 127.84,
                "swing_ratio_pct": 63.64,
                "crest_factor_db": 8.689,
                "integrated_lufs": -8.755,
                "sub_mono_corr": 0.9999,
            },
        }
    ]

    profile = learn_producer_taste_profile(entries)
    traits = list(profile.positive_traits)

    # Synthetic/broken fragments MUST NOT appear
    for bad in traits:
        assert "autopilot shortlist" not in bad
        assert "8.60" not in bad
        assert bad.count("(") == bad.count(")")

    # Genuine musical DNA phrases extracted cleanly
    assert "analog bassline" in traits
    assert "dub chord stabs" in traits
    assert "swung 909 drums" in traits
    assert "rolling groove" in traits
    assert "tech house" in traits


def test_is_clean_musical_clause_rejects_broken_tokens() -> None:
    assert not _is_clean_musical_clause("autopilot shortlist winner (8.60")
    assert not _is_clean_musical_clause("autopilot shortlist")
    assert not _is_clean_musical_clause("8.60/10")
    assert not _is_clean_musical_clause("10)")
    assert _is_clean_musical_clause("warm analog bassline")
    assert _is_clean_musical_clause("tight 2-step pocket")


def test_scrub_text_trims_cleanly_at_word_boundary() -> None:
    prompt = "Call-and-response vocal hooks tucked behind warm dub chords and crisp rimshots"
    trimmed = _scrub_text(prompt, max_len=35)
    assert len(trimmed) <= 35
    assert not trimmed.endswith("h")
    assert trimmed.endswith("hooks") or trimmed.endswith("vocal")


def test_studio_html_supports_live_studio_query_prefill_and_shortlist_dub_links() -> None:
    html = Path("docs/index.html").read_text(encoding="utf-8")
    css = Path("docs/studio.css").read_text(encoding="utf-8")

    # Zero forbidden Web Audio / canvas / WebGL regressions
    assert "AudioContext" not in html
    assert "<canvas" not in html.lower()
    assert "webgl" not in html.lower()

    # Wave 7 query prefill + Shortlist Club Dub + DJ Booth links
    assert "URLSearchParams(window.location.search" in html
    assert 'qSource === "live_studio"' in html
    assert "Shortlist Club Dub ↗" in html
    assert "DJ Booth ↗" in html

    # Wave 7b: hoisted top-level DJ Booth URL helpers (no ReferenceError in digest)
    assert "function extractDriveFileId(url)" in html
    assert "function buildListenUrl(info)" in html
    assert "const buildListenUrl =" not in html
    assert "fileId: boothFileId" in html
    assert "dubFileId: w.shortlist_dub_mp3_file_id || extractDriveFileId(dubMp3)" in html

    # Modern Web Guidance mobile clearance & anti-overflow rules
    assert "scroll-padding-bottom:" in css
    assert "min-inline-size: 0;" in css
