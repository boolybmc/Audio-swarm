"""Deterministic offline unit tests for `packages/mcp_dj_metadata_bridge`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from mutagen.id3 import GEOB, TBPM
from mutagen.wave import WAVE

from packages.contracts import DJMetadataPlan, DSPAnalysisReport, HotCue, SegmentMarker
from packages.mcp_dj_metadata_bridge import (
    BeatGridMarker,
    ContainerSanitizationError,
    DJMetadataBridgeMCPServer,
    decode_serato_autotags,
    decode_serato_beatgrid,
    decode_serato_markers2,
    encode_serato_autotags,
    encode_serato_beatgrid,
    encode_serato_markers2,
    read_dj_metadata_tags,
    sanitize_audio_container,
    write_dj_metadata_tags,
)


def _write_synthetic_audio(path: Path, *, sample_rate: int = 48000, fmt: str = "WAV") -> None:
    t = np.arange(sample_rate, dtype=np.float64) / float(sample_rate)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([tone, tone])
    sf.write(str(path), stereo, sample_rate, subtype="PCM_24", format=fmt)


def _make_sample_plan() -> DJMetadataPlan:
    return DJMetadataPlan(
        bpm=132.0,
        key_camelot="8A",
        hotcues=[
            HotCue(index=0, time_ms=0, rgb_hex="#00CCFF", label="INTRO"),
            HotCue(index=1, time_ms=29091, rgb_hex="#FF2222", label="DROP 1"),
            HotCue(index=2, time_ms=87273, rgb_hex="#AA44FF", label="BREAK"),
            HotCue(index=7, time_ms=145455, rgb_hex="#00CC66", label="OUTRO"),
        ],
        export_formats=["aiff", "wav"],
        version_hash="v1-sha256-abcdef1234",
    )


def test_serato_binary_geob_round_trip() -> None:
    plan = _make_sample_plan()

    markers_bytes = encode_serato_markers2(plan.hotcues, bpm_lock=True)
    decoded_cues, bpm_locked = decode_serato_markers2(markers_bytes)
    assert bpm_locked is True
    assert decoded_cues == plan.hotcues

    beatgrid_bytes = encode_serato_beatgrid(
        132.5,
        downbeat_sec=0.025,
        non_terminal_markers=[BeatGridMarker(position_sec=0.025, beats_till_next=64)],
    )
    decoded_grid = decode_serato_beatgrid(beatgrid_bytes)
    assert decoded_grid.bpm == pytest.approx(132.5, abs=1e-3)
    assert decoded_grid.downbeat_sec == pytest.approx(0.025, abs=1e-4)
    assert len(decoded_grid.non_terminal_markers) == 1
    assert decoded_grid.non_terminal_markers[0].beats_till_next == 64

    autotags_bytes = encode_serato_autotags(132.0, autogain_db=-1.25, gain_db=0.5)
    decoded_auto = decode_serato_autotags(autotags_bytes)
    assert decoded_auto.bpm == pytest.approx(132.0, abs=1e-3)
    assert decoded_auto.autogain_db == pytest.approx(-1.25, abs=1e-3)
    assert decoded_auto.gain_db == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize(
    ("filename", "fmt"), [("ukg_master.wav", "WAV"), ("ukg_master.aiff", "AIFF")]
)
def test_wav_and_aiff_dj_metadata_round_trip(tmp_path: Path, filename: str, fmt: str) -> None:
    audio_path = tmp_path / filename
    _write_synthetic_audio(audio_path, sample_rate=48000, fmt=fmt)
    plan = _make_sample_plan()

    write_dj_metadata_tags(
        audio_path,
        plan,
        downbeat_sec=0.015,
        autogain_db=-0.75,
        bpm_lock=True,
        key_musical="A minor",
    )

    decoded = read_dj_metadata_tags(audio_path)
    assert decoded.bpm == pytest.approx(132.0, abs=1e-2)
    assert decoded.key_camelot == "8A"
    assert decoded.version_hash == plan.version_hash
    assert decoded.bpm_locked is True
    assert decoded.hotcues == plan.hotcues
    assert decoded.beatgrid is not None
    assert decoded.beatgrid.bpm == pytest.approx(132.0, abs=1e-2)
    assert decoded.beatgrid.downbeat_sec == pytest.approx(0.015, abs=1e-4)
    assert decoded.autotags is not None
    assert decoded.autotags.autogain_db == pytest.approx(-0.75, abs=1e-3)


def test_sanitizer_cleans_corrupt_frames_and_rejects_bad_containers(tmp_path: Path) -> None:
    wav_path = tmp_path / "dirty_tags.wav"
    _write_synthetic_audio(wav_path, sample_rate=48000, fmt="WAV")

    # Inject a corrupt TBPM ("not-a-bpm") and an empty GEOB frame
    audio = WAVE(str(wav_path))
    audio.add_tags()
    assert audio.tags is not None
    audio.tags.add(TBPM(encoding=3, text=["not-a-bpm"]))
    audio.tags.add(GEOB(encoding=0, mime="application/octet-stream", desc="EmptyJunk", data=b""))
    audio.save()

    clean_path = tmp_path / "clean_tags.wav"
    report = sanitize_audio_container(wav_path, output_path=clean_path)

    assert report.container_format == "WAV"
    assert report.sample_rate == 48000
    assert report.channels == 2
    assert "TBPM" in report.removed_frame_keys
    assert any("EmptyJunk" in k for k in report.removed_frame_keys)
    assert clean_path.read_bytes()[:4] == b"RIFF"

    # Invalid magic header must raise ContainerSanitizationError
    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"NOT_A_RIFF_HEADER_AT_ALL")
    with pytest.raises(ContainerSanitizationError, match="Invalid RIFF/WAVE header"):
        sanitize_audio_container(bad_wav)


def test_mcp_server_builds_plan_and_tags_aiff(tmp_path: Path) -> None:
    aiff_path = tmp_path / "club_dub.aiff"
    _write_synthetic_audio(aiff_path, sample_rate=44100, fmt="AIFF")

    analysis = DSPAnalysisReport(
        bpm=136.0,
        bpm_confidence=0.97,
        downbeat_sec=0.02,
        beat_grid_sec=[0.02, 0.4612, 0.9024],
        swing_ratio_pct=58.0,
        key_camelot="9A",
        key_musical="E minor",
        sub_mono_correlation_120hz=0.97,
        integrated_lufs=-8.1,
        true_peak_dbtp=-1.05,
        crest_factor_db=7.5,
        structural_segments=[
            SegmentMarker(label="intro", start_sec=0.0, end_sec=28.2, start_bar=0, end_bar=16),
            SegmentMarker(label="drop", start_sec=28.2, end_sec=84.7, start_bar=16, end_bar=48),
        ],
    )

    server = DJMetadataBridgeMCPServer()
    plan = server.build_metadata_plan_from_analysis(analysis, version_hash="ver-0042")
    assert plan.bpm == 136.0
    assert plan.key_camelot == "9A"
    assert len(plan.hotcues) == 2

    tagged_out = tmp_path / "club_dub_tagged.aiff"
    result = server.sanitize_and_tag_audio(aiff_path, plan, report=analysis, output_path=tagged_out)
    assert result["sanitization"]["container_format"] == "AIFF"
    assert result["decoded_tags"]["key_camelot"] == "9A"
    assert result["decoded_tags"]["version_hash"] == "ver-0042"
    assert len(result["decoded_tags"]["hotcues"]) == 2
