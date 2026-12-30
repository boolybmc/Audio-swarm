"""Wave 36 unit tests: Seed-to-Direction Creative Spark Engine (3 Contrasting Blueprints)."""

from __future__ import annotations

from pathlib import Path

from packages.orchestrator.creative_spark import generate_three_spark_directions


def test_generate_three_spark_directions_produces_contrasting_archetypes() -> None:
    dirs = generate_three_spark_directions(
        'dark rainy garage with "Meet me at the afters"',
        target_genre="uk_garage",
        preferred_lora="booly_club_v3",
        positive_traits=("swung 909 drums", "clean mono sub"),
    )
    assert len(dirs) == 3
    assert [d.slot for d in dirs] == ["A", "B", "C"]
    assert [d.archetype for d in dirs] == [
        "peak_club_roller",
        "anthemic_hook_weapon",
        "warehouse_dubplate",
    ]
    # Vocal modes and melodic densities must genuinely contrast across A, B, and C
    assert len({d.vocal_mode for d in dirs}) == 3
    assert len({d.melodic_density for d in dirs}) == 3
    assert dirs[0].seed_lyric_hook == "Meet me at the afters"
    assert "Meet me at the afters" in dirs[1].creative_prompt
    assert dirs[2].vocal_mode == "instrumental_dub"
    assert all(d.lora_adapter_name == "booly_club_v3" for d in dirs)
    assert all("swung 909 drums" in d.creative_prompt for d in dirs)


def test_generate_three_spark_directions_works_from_blank_slate_across_all_genres() -> None:
    for genre in ("uk_garage", "speed_garage", "bassline", "tech_house"):
        dirs = generate_three_spark_directions("", target_genre=genre)
        assert len(dirs) == 3
        for d in dirs:
            assert d.target_genre == genre
            assert 124 <= d.target_bpm <= 140
            assert len(d.creative_prompt) >= 90
            # Strict copyright hygiene: zero artist names leaked
            for banned in ("sammy virji", "interplanetary criminal", "chris stussy", "fred again"):
                assert banned not in d.creative_prompt.lower()


def test_studio_html_wires_spark_3_directions_without_forbidden_apis() -> None:
    html = Path("docs/index.html").read_text(encoding="utf-8")
    assert 'id="btnSpark3Directions"' in html
    assert 'id="sparkDirectionsGrid"' in html
    assert 'id="btnQueueAll3Sparks"' in html
    assert "AudioContext" not in html
    assert "<canvas" not in html
