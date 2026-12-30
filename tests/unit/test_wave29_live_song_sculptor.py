"""Unit tests for Wave 29: Live Song Sculptor & Iterative Producer Tuning Workbench."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master import rebalance_club_stems_like_pro_engineer
from packages.orchestrator.song_sculptor import (
    compile_sculpt_plan,
    record_song_version_lineage,
)


def test_compile_sculpt_plan_translates_plain_english_producer_notes() -> None:
    # 1. Plain-English bass + dark minimal sculpt note
    plan = compile_sculpt_plan(
        sculpt_note="Keep the drums and vocal hook, make the bassline way dirtier and strip pads",
        parent_job_id="job-v1",
        source_drive_file_id="drv-123",
    )
    assert plan.sculpt_action == "evolve_identity"
    assert plan.stem_gains_db["bass"] >= 2.0
    assert plan.stem_gains_db["other"] <= -3.0
    assert plan.extra_bass_punch is True
    assert plan.resolved_melodic_density == "percussive_raw"
    assert 0.30 <= plan.resolved_remix_strength <= 0.55
    assert "Producer tuning note:" in plan.compiled_prompt_delta

    # 2. Surgical Drop 2 rebuild snaps automatically right before parent Drop 2 hotcue
    d2_plan = compile_sculpt_plan(
        sculpt_action="redo_drop2_surgical",
        sculpt_note="Keep intro and Drop 1, redo Drop 2 harder with dub delay",
        parent_drop2_sec=87.5,
    )
    assert d2_plan.sculpt_action == "redo_drop2_surgical"
    assert d2_plan.resolved_retake_at_sec == 84.0
    assert d2_plan.extra_dub_space is True
    assert d2_plan.skip_neural_synth is False

    # 3. Instant Mix & Stem Tune skips neural re-synthesis completely
    mix_plan = compile_sculpt_plan(
        sculpt_action="stem_rebalance_only",
        stem_gains_db={"drums": 2.5, "bass": 3.0, "other": -4.0, "vocals": 1.0},
        extra_bass_punch=True,
    )
    assert mix_plan.skip_neural_synth is True
    assert mix_plan.resolved_remix_strength == 0.0
    assert mix_plan.stem_gains_db == {"drums": 2.5, "bass": 3.0, "vocals": 1.0, "other": -4.0}

    # 4. Keep Vocal -> New Beat activates remix_from_scratch
    voc_plan = compile_sculpt_plan(
        sculpt_note="Keep just the vocal hook and build a brand new beat from scratch"
    )
    assert voc_plan.sculpt_action == "keep_vocal_new_beat"
    assert voc_plan.resolved_remix_from_scratch is True


def test_rebalance_stems_applies_live_producer_faders_and_extra_bass_punch() -> None:
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / float(sr)
    stems = {
        "drums": np.column_stack([0.22 * np.sin(2.0 * np.pi * 80.0 * t)] * 2),
        "bass": np.column_stack([0.18 * np.sin(2.0 * np.pi * 55.0 * t)] * 2),
        "other": np.column_stack([0.20 * np.sin(2.0 * np.pi * 720.0 * t)] * 2),
        "vocals": np.column_stack([0.16 * np.sin(2.0 * np.pi * 480.0 * t)] * 2),
    }

    base_out, _, _, _ = rebalance_club_stems_like_pro_engineer(stems, sr, bpm=134.0)
    tuned_out, _, _, dub_ok = rebalance_club_stems_like_pro_engineer(
        stems,
        sr,
        bpm=134.0,
        stem_gain_overrides_db={"bass": 3.5, "other": -4.5},
        extra_bass_punch=True,
        extra_dub_space=True,
    )

    assert dub_ok is True
    bass_base_rms = float(np.sqrt(np.mean(np.square(base_out["bass"]))))
    bass_tuned_rms = float(np.sqrt(np.mean(np.square(tuned_out["bass"]))))
    other_base_rms = float(np.sqrt(np.mean(np.square(base_out["other"]))))
    other_tuned_rms = float(np.sqrt(np.mean(np.square(tuned_out["other"]))))
    assert bass_tuned_rms > bass_base_rms * 1.40
    assert other_tuned_rms < other_base_rms * 0.65


def test_record_song_version_lineage_tracks_v1_v2_v3_chain(tmp_path: Path) -> None:
    lineage_file = tmp_path / "song_versions.json"
    v1 = record_song_version_lineage(
        lineage_file,
        job_id="job-100",
        filename="ukg_v1.mp3",
        genre="uk_garage",
        engine="ace_step_15_xl_sft",
        bpm=134.0,
        key_camelot="8A",
        drop2_sec=86.2,
    )
    v2 = record_song_version_lineage(
        lineage_file,
        job_id="job-101",
        parent_job_id="job-100",
        filename="ukg_v2.mp3",
        genre="uk_garage",
        engine="ace_step_15_xl_sft",
        sculpt_action="stem_rebalance_only",
        sculpt_note="Heavier bass + strip pads",
        stem_gains_db={"bass": 3.0, "other": -3.0},
        bpm=134.0,
    )
    v3 = record_song_version_lineage(
        lineage_file,
        job_id="job-102",
        parent_job_id="job-101",
        filename="ukg_v3.mp3",
        genre="uk_garage",
        engine="ace_music_v1_flash",
        sculpt_action="redo_drop2_surgical",
        sculpt_note="Harder Drop 2 switch-up",
    )

    assert v1["version_label"] == "v1"
    assert v2["version_label"] == "v2"
    assert v2["song_root_id"] == "job-100"
    assert v3["version_label"] == "v3"
    assert v3["song_root_id"] == "job-100"

    saved = json.loads(lineage_file.read_text(encoding="utf-8"))
    assert len(saved["versions"]) == 3
    assert saved["versions"][0]["job_id"] == "job-102"


def test_studio_html_has_live_song_sculptor_workbench_and_stays_clean() -> None:
    html = Path("docs/index.html").read_text(encoding="utf-8")
    assert 'id="songSculptorDrawer"' in html
    assert 'id="sculptActionChips"' in html
    assert 'id="launchSculptBtn"' in html
    assert "loadTrackIntoSongSculptor" in html
    for forbidden in ("AudioContext", "webkitAudioContext", "<canvas", "webgl"):
        assert forbidden not in html
    # Keep soundfile imported & verified cleanly if needed
    assert sf is not None
