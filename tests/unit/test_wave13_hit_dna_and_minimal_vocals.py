"""Wave 13 unit tests — Hit-Track Structural DNA, Minimal Vocals & Melodic-Density Control."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from packages.orchestrator.hit_dna import (
    build_hit_lyrics_template,
    contains_ai_lyric_cliche_or_stage_leak,
    enforce_vocal_mode_sparsity,
    filter_cross_genre_taste_traits,
    load_hit_structure_dna,
    resolve_melodic_density,
    resolve_vocal_mode,
    simplify_bracket_tags_for_acestep,
)
from packages.orchestrator.producer_director import (
    load_artist_dna_catalog,
    plan_director_brief,
)
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt
from packages.orchestrator.songwriter_planner import plan_song_blueprint
from packages.orchestrator.taste_learner import LearnedProducerProfile


def test_hit_dna_yaml_loads_all_laws_densities_and_vocal_modes() -> None:
    dna = load_hit_structure_dna()
    assert len(dna.get("hit_structural_laws") or []) == 6
    assert set((dna.get("melodic_densities") or {}).keys()) == {
        "percussive_raw",
        "bass_hook_stabs",
        "melodic_soul",
    }
    assert set((dna.get("vocal_modes") or {}).keys()) == {
        "build_hook_only",
        "micro_chops",
        "deadpan_mantra",
        "instrumental_dub",
        "short_vocal_hook",
    }


def test_build_hook_only_is_minimal_and_keeps_intro_drop1_outro_instrumental() -> None:
    lyrics = build_hit_lyrics_template(
        genre_key="uk_garage",
        vocal_mode="build_hook_only",
        melodic_density="percussive_raw",
        seed_salt="test-seed",
    )
    sections: dict[str, list[str]] = {}
    current = ""
    for line in lyrics.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("["):
            current = s.lower()
            sections[current] = []
        else:
            sections.setdefault(current, []).append(s)

    # Intro, Drop 1, and Outro MUST have zero sung lines
    for tag, lines in sections.items():
        if tag.startswith("[intro") or tag.startswith("[drop 1") or tag.startswith("[outro"):
            assert lines == [], f"Expected instrumental section {tag}, got {lines}"

    non_bracket = [
        ln.strip() for ln in lyrics.splitlines() if ln.strip() and not ln.strip().startswith("[")
    ]
    assert 1 <= len(non_bracket) <= 3
    for ln in non_bracket:
        assert not contains_ai_lyric_cliche_or_stage_leak(ln)
        assert "rhodes" not in lyrics.lower()


def test_ai_cliche_and_stage_direction_sanitizer_and_acestep_bracket_simplifier() -> None:
    assert contains_ai_lyric_cliche_or_stage_leak("Minimal rolling groove, tightening snare")
    assert contains_ai_lyric_cliche_or_stage_leak("Hold me close till the room goes dark")
    assert contains_ai_lyric_cliche_or_stage_leak("Hands up high, feel the heat right now")
    assert not contains_ai_lyric_cliche_or_stage_leak("Wait a minute")
    assert not contains_ai_lyric_cliche_or_stage_leak("Can't decide")

    dirty = (
        "[Intro - Minimal rolling groove, tightening snare]\n"
        "Minimal rolling groove\n\n"
        "[Build - Snare build, rising tension]\n"
        "Hold me close till the room goes dark\n"
        "Neon glow in the city lights\n\n"
        "[Drop 1 - Heavy sub bass]\n"
        "Feel the heat right now\n\n"
        "[Breakdown - Stripped percussion]\n"
        "Say it again\n\n"
        "[Drop 2 - Bass switch up]\n"
        "(Right there)\n\n"
        "[Outro - Stripped drums]\n"
        "Fade out now"
    )
    cleaned = enforce_vocal_mode_sparsity(
        dirty,
        genre_key="uk_garage",
        vocal_mode="build_hook_only",
        seed_salt="clean-1",
    )
    non_bracket = [
        ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("[")
    ]
    assert len(non_bracket) <= 3
    for ln in non_bracket:
        assert not contains_ai_lyric_cliche_or_stage_leak(ln)

    simplified = simplify_bracket_tags_for_acestep(cleaned)
    assert "[Intro]" in simplified
    assert "[Build]" in simplified
    assert "[Drop 1]" in simplified
    assert "Minimal rolling groove" not in simplified
    assert "tightening snare" not in simplified.lower()


def test_percussive_raw_strips_rhodes_chords_and_blocks_cross_genre_taste_bleed() -> None:
    learned = LearnedProducerProfile(
        positive_traits=(
            "uk garage",
            "tight 2-step pocket",
            "dub chord stabs",
            "warm Rhodes chords",
            "punchy drums",
            "minimal club groove",
        ),
        negative_avoidances=(),
        total_ratings=5,
        total_keeps=5,
    )
    filtered_th = filter_cross_genre_taste_traits(
        learned.positive_traits,
        target_genre="tech_house",
        melodic_density="percussive_raw",
    )
    assert "uk garage" not in [t.lower() for t in filtered_th]
    assert "tight 2-step pocket" not in [t.lower() for t in filtered_th]
    assert "dub chord stabs" not in [t.lower() for t in filtered_th]
    assert "warm Rhodes chords" not in filtered_th
    assert "punchy drums" in filtered_th

    compiled = compile_taste_scaps_prompt(
        target_genre="tech_house",
        creative_prompt="Dark rolling tech house roller with warm Rhodes chords",
        learned_profile=learned,
        vocal_mode="build_hook_only",
        melodic_density="percussive_raw",
    )
    assert compiled.melodic_density == "percussive_raw"
    assert compiled.vocal_mode == "build_hook_only"
    assert "uk garage" not in compiled.scaps_prompt.lower()
    assert "rhodes" not in compiled.scaps_prompt.lower()
    assert "lush chord progressions" in compiled.negative_prompt.lower()
    assert "full sung verses" in compiled.negative_prompt.lower()


def test_songwriter_gemini_path_enforces_build_hook_only_and_raw_density() -> None:
    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.text = json.dumps(payload)

    class _FakeModels:
        def __init__(self) -> None:
            self.last_prompt = ""

        def generate_content(self, **kwargs: Any) -> _FakeResp:
            self.last_prompt = str(kwargs.get("contents") or "")
            return _FakeResp(
                {
                    "producer_caption": (
                        "Raw 130 BPM tech house groove with punchy 909 kick, rolling mono sub, "
                        "warm Rhodes minor-9th chords, and dry minimal percussion."
                    ),
                    "lyrics_with_tags": (
                        "[Intro - Stripped 909 Kick]\n"
                        "Minimal rolling groove\n\n"
                        "[Build - Snare Tension]\n"
                        "Wait a minute\n"
                        "Hold me close till the room goes dark\n\n"
                        "[Drop 1 - Full Groove]\n"
                        "Never stop the motion\n\n"
                        "[Breakdown - Moody Rhodes Chords]\n"
                        "Wait a minute\n\n"
                        "[Drop 2 - Heavy Sub]\n"
                        "(Right there)\n\n"
                        "[Outro - Clean Drums]"
                    ),
                    "is_instrumental": False,
                    "bpm": 130,
                    "keyscale": "D minor",
                    "negative_prompt": "80s disco",
                }
            )

    class _FakeClient:
        def __init__(self) -> None:
            self.models = _FakeModels()

    fake = _FakeClient()
    plan = plan_song_blueprint(
        creative_prompt="Raw stripped club roller",
        target_genre="tech_house",
        bpm=130.0,
        key_musical="D minor",
        vocal_mode="build_hook_only",
        melodic_density="percussive_raw",
        is_private_unreleased=False,
        gemini_client=fake,
    )
    assert plan.source == "gemini_songwriter"
    assert plan.vocal_mode == "build_hook_only"
    assert plan.melodic_density == "percussive_raw"
    assert "rhodes" not in plan.producer_caption.lower()
    assert "lush chord progressions" in plan.negative_prompt.lower()
    assert "Minimal rolling groove" not in plan.lyrics_with_tags
    assert "Never stop the motion" not in plan.lyrics_with_tags
    assert "Hold me close" not in plan.lyrics_with_tags
    non_bracket = [
        ln.strip()
        for ln in plan.lyrics_with_tags.splitlines()
        if ln.strip() and not ln.strip().startswith("[")
    ]
    assert len(non_bracket) <= 3


def test_artist_catalog_includes_max_dean_and_kettama_and_director_honors_raw_mode() -> None:
    cat = load_artist_dna_catalog()
    max_dean = cat.by_id("max_dean")
    kettama = cat.by_id("kettama")
    assert max_dean is not None and max_dean.default_melodic_density == "percussive_raw"
    assert max_dean.default_vocal_mode == "build_hook_only"
    assert kettama is not None and kettama.default_melodic_density == "percussive_raw"
    assert kettama.default_vocal_mode == "micro_chops"

    # Auto rotation should prevent consecutive melodic_soul tracks
    assert (
        resolve_melodic_density(
            target_genre="uk_garage",
            artist_default="melodic_soul",
            recent_densities=("melodic_soul",),
        )
        == "percussive_raw"
    )
    assert resolve_vocal_mode(target_genre="tech_house") in (
        "build_hook_only",
        "deadpan_mantra",
        "instrumental_dub",
        "micro_chops",
    )

    brief = plan_director_brief(
        target_genre="tech_house",
        requested_artists=("max_dean", "pawsa"),
        use_gemini=False,
        seed_salt="w13-test",
    )
    assert brief.melodic_density == "percussive_raw"
    assert brief.vocal_mode == "build_hook_only"
    assert "max dean" not in brief.describe_your_track_prompt.lower()
    assert "pawsa" not in brief.describe_your_track_prompt.lower()
    assert "rhodes" not in brief.describe_your_track_prompt.lower()
    assert "lush chord progressions" in brief.negative_prompt.lower()


def test_autopilot_workflow_remains_event_driven_and_forwards_hit_dna() -> None:
    wf = Path(".github/workflows/autopilot_session.yml").read_text(encoding="utf-8")
    assert "\n  schedule:" not in wf
    assert "DIR_VOCAL_MODE:" in wf
    assert "DIR_MELODIC_DENSITY:" in wf
    assert '--vocal-mode "$DIR_VOCAL_MODE"' in wf
    assert '--melodic-density "$DIR_MELODIC_DENSITY"' in wf
