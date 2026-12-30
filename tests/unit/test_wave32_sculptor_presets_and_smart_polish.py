"""Wave 32 offline unit tests: Veteran Producer Sculpt Presets, Smart Fast-Sculpt & Lineage UI."""

from __future__ import annotations

from pathlib import Path

import pytest

from packages.orchestrator.song_sculptor import (
    SCULPT_QUICK_PRESETS,
    compile_sculpt_preset,
    should_fast_sculpt_instead_of_resynth,
)


def test_all_six_sculpt_quick_presets_compile_cleanly() -> None:
    expected = {
        "club_sub_punch",
        "vip_dubplate_no_vocals",
        "vocal_front_clear",
        "redo_drop2_harder",
        "keep_vocal_speed_garage",
        "darker_underground",
    }
    assert set(SCULPT_QUICK_PRESETS.keys()) >= expected

    sub_plan = compile_sculpt_preset("club_sub_punch", parent_job_id="v1-job")
    assert sub_plan.skip_neural_synth is True
    assert sub_plan.stem_gains_db["bass"] >= 3.0
    assert sub_plan.stem_gains_db["other"] <= -2.0
    assert sub_plan.extra_bass_punch is True
    assert sub_plan.extra_dub_space is True

    dub_plan = compile_sculpt_preset("vip_dubplate_no_vocals")
    assert dub_plan.skip_neural_synth is True
    assert dub_plan.stem_gains_db["vocals"] == -9.0

    sg_plan = compile_sculpt_preset("keep_vocal_speed_garage")
    assert sg_plan.resolved_remix_from_scratch is True

    with pytest.raises(ValueError, match="Unknown sculpt preset"):
        compile_sculpt_preset("nonexistent_preset")


def test_should_fast_sculpt_recommends_v2_only_for_high_groove_polite_bass() -> None:
    # Wave 25A Attempt 1 profile: 9.32 overall, 9.4 groove, polite bass (0.3717) -> fast sculpt!
    rec = should_fast_sculpt_instead_of_resynth(
        overall_score=9.32,
        groove_match_score=9.4,
        small_speaker_bass_translation=0.3717,
        hard_red_flags=[],
    )
    assert rec is not None
    assert rec.skip_neural_synth is True
    assert rec.stem_gains_db["bass"] >= 3.0

    # Genre whiplash must NOT fast-sculpt (needs real re-synth / surgical retake)
    blocked = should_fast_sculpt_instead_of_resynth(
        overall_score=8.5,
        groove_match_score=8.8,
        small_speaker_bass_translation=0.35,
        hard_red_flags=["mid_track_genre_whiplash"],
    )
    assert blocked is None

    # Already-punchy bass (>= 0.45) does NOT trigger unnecessary extra pass
    already_punchy = should_fast_sculpt_instead_of_resynth(
        overall_score=9.2,
        groove_match_score=9.0,
        small_speaker_bass_translation=0.62,
        hard_red_flags=[],
    )
    assert already_punchy is None


def test_studio_html_has_sculpt_quick_presets_and_lineage_cards_without_forbidden_apis() -> None:
    html = Path("docs/index.html").read_text(encoding="utf-8")
    assert 'id="sculptQuickPresets"' in html
    assert 'data-sculpt-preset="club_sub_punch"' in html
    assert 'data-sculpt-preset="vip_dubplate_no_vocals"' in html
    assert "Sculpt Next (v" in html
    assert "AudioContext" not in html
    assert "webkitAudioContext" not in html
    assert "<canvas" not in html
