"""Deterministic offline unit tests for Sound Cluster, Matchering 2.0, and symbolic bridge."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from google.oauth2.credentials import Credentials

from packages.contracts import DSPAnalysisReport
from packages.mcp_gdrive_byos import GoogleDriveBYOSClient
from packages.orchestrator.cluster_analyzer import (
    AnalyzedReference,
    ReferenceTrackSpec,
    analyze_sound_cluster,
    apply_cluster_matchering,
    compute_cluster_dna,
    compute_spectral_band_profile,
    generate_cluster_blueprint,
    normalize_cluster_weights,
    parse_reference_cluster_json,
    score_cluster_match,
)
from packages.workers.music_skill_bridge import render_symbolic_club_arrangement


def _make_synth_wav(
    path: Path,
    *,
    bpm: float = 132.0,
    freq_hz: float = 440.0,
    duration_sec: float = 4.0,
    sample_rate: int = 48000,
    sub_gain: float = 0.28,
    high_gain: float = 0.10,
) -> Path:
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    sub = sub_gain * np.sin(2.0 * np.pi * 55.0 * t)
    mid_l = 0.14 * np.sin(2.0 * np.pi * freq_hz * t)
    mid_r = 0.14 * np.sin(2.0 * np.pi * (freq_hz * 1.25) * t)
    high = high_gain * np.sin(2.0 * np.pi * 6500.0 * t)

    kick = np.zeros(n, dtype=np.float64)
    beat_period = 60.0 / bpm
    beat_t = 0.0
    while beat_t < duration_sec:
        start = int(beat_t * sample_rate)
        length = min(int(0.07 * sample_rate), n - start)
        if length > 0:
            env = np.exp(-np.linspace(0.0, 11.0, length))
            lt = np.arange(length, dtype=np.float64) / float(sample_rate)
            kick[start : start + length] += 0.45 * env * np.sin(2.0 * np.pi * 88.0 * lt)
        beat_t += beat_period

    stereo = np.column_stack([sub + kick + mid_l + high, sub + kick + mid_r + high]).astype(
        np.float32
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sample_rate, subtype="PCM_24", format="WAV")
    return path


def _wav_bytes_from_file(path: Path) -> bytes:
    return path.read_bytes()


def test_weight_normalization_and_max_five_cap() -> None:
    raw = [
        {"filename": "ref1.wav", "drive_file_id": "id1", "weight": 30},
        {"filename": "ref2.wav", "drive_file_id": "id2", "weight": 50},
        {"filename": "ref3.wav", "drive_file_id": None, "weight": 20},
        {"filename": "ref4.wav", "weight": 10},
        {"filename": "ref5.wav", "weight": 10},
        {"filename": "ref6_dropped.wav", "weight": 99},
    ]
    normalized = normalize_cluster_weights(raw)
    assert len(normalized) == 5
    assert all(r.filename != "ref6_dropped.wav" for r in normalized)
    assert sum(r.weight for r in normalized) == pytest.approx(1.0, abs=1e-5)
    assert normalized[1].weight > normalized[0].weight > normalized[2].weight

    # JSON parser handles empty, valid, and invalid payloads
    assert parse_reference_cluster_json("") == []
    assert parse_reference_cluster_json("[]") == []
    parsed = parse_reference_cluster_json(json.dumps(raw[:3]))
    assert len(parsed) == 3
    assert sum(r.weight for r in parsed) == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError, match="Invalid reference_cluster_json"):
        parse_reference_cluster_json("{bad-json")


def test_weighted_cluster_dna_folds_half_double_time_and_picks_weighted_key(tmp_path: Path) -> None:
    wav_a = _make_synth_wav(tmp_path / "a.wav", bpm=132.0, duration_sec=2.0)
    wav_b = _make_synth_wav(tmp_path / "b.wav", bpm=134.0, duration_sec=2.0)
    wav_c = _make_synth_wav(tmp_path / "c.wav", bpm=130.0, duration_sec=2.0)

    def _make_report(
        bpm: float, key_cam: str, key_mus: str, swing: float, lufs: float
    ) -> DSPAnalysisReport:
        return DSPAnalysisReport(
            bpm=bpm,
            bpm_confidence=0.95,
            downbeat_sec=0.0,
            beat_grid_sec=[0.0, 0.45],
            swing_ratio_pct=swing,
            key_camelot=key_cam,
            key_musical=key_mus,
            sub_mono_correlation_120hz=0.96,
            integrated_lufs=lufs,
            true_peak_dbtp=-1.05,
            crest_factor_db=7.5,
        )

    analyzed = [
        AnalyzedReference(
            filename="ref_a.wav",
            drive_file_id="id-a",
            weight=0.5,
            wav_path=wav_a,
            dsp_report=_make_report(132.0, "3A", "Bb minor", 60.0, -8.5),
            spectral_band_profile=(0.7, 0.5, 0.2),
        ),
        AnalyzedReference(
            filename="ref_b.wav",
            drive_file_id="id-b",
            weight=0.3,
            wav_path=wav_b,
            # Half-time outlier (67.0 BPM -> folds to 134.0 BPM!)
            dsp_report=_make_report(67.0, "8A", "A minor", 58.0, -9.0),
            spectral_band_profile=(0.6, 0.6, 0.3),
        ),
        AnalyzedReference(
            filename="ref_c.wav",
            drive_file_id="id-c",
            weight=0.2,
            wav_path=wav_c,
            # Double-time outlier (260.0 BPM -> folds to 130.0 BPM!)
            dsp_report=_make_report(260.0, "8A", "A minor", 55.0, -9.5),
            spectral_band_profile=(0.5, 0.7, 0.3),
        ),
    ]

    dna = compute_cluster_dna(analyzed)
    # 0.5 * 132 + 0.3 * 134 + 0.2 * 130 = 66 + 40.2 + 26 = 132.2 BPM
    assert dna["target_bpm"] == pytest.approx(132.2, abs=0.05)
    # 3A has 0.50 single weight; 8A has 0.30+0.20=0.50 combined, tie-break picks 3A (0.50 single)
    assert dna["target_key_camelot"] == "3A"
    # Swing: 0.5*60 + 0.3*58 + 0.2*55 = 58.4
    assert dna["target_swing_ratio"] == pytest.approx(58.4, abs=0.05)
    assert dna["target_lufs"] == pytest.approx(-8.85, abs=0.05)
    assert len(dna["spectral_band_profile"]) == 3
    assert np.linalg.norm(dna["spectral_band_profile"]) == pytest.approx(1.0, abs=1e-4)

    # score_cluster_match ranks exact match much higher than mismatched master
    close_report = _make_report(132.0, "3A", "Bb minor", 58.5, -8.8)
    far_report = _make_report(118.0, "9B", "G major", 46.0, -16.0)
    close_score = score_cluster_match(
        dna,
        close_report,
        output_spectral_profile=dna["spectral_band_profile"],
    )
    far_score = score_cluster_match(
        dna,
        far_report,
        output_spectral_profile=[0.05, 0.1, 0.99],
    )
    assert 0.92 <= close_score <= 1.0
    assert 0.0 <= far_score < 0.45
    assert close_score > far_score


def test_apply_cluster_matchering_native_weighted_real_and_unavailable_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_wav = _make_synth_wav(
        tmp_path / "target.wav", bpm=132.0, freq_hz=440.0, duration_sec=3.0
    )
    ref1_wav = _make_synth_wav(tmp_path / "ref1.wav", bpm=132.0, freq_hz=523.25, duration_sec=3.0)
    ref2_wav = _make_synth_wav(tmp_path / "ref2.wav", bpm=134.0, freq_hz=392.0, duration_sec=3.0)

    # 1. Mocked multi-reference Matchering API with reference_weights_levels/frequencies
    recorded_calls: list[dict[str, Any]] = []

    class _FakeWeightedMatchering:
        @staticmethod
        def pcm24(path: str) -> str:
            return path

        @staticmethod
        def process(
            target: str,
            reference: list[str],
            reference_weights_levels: list[float],
            reference_weights_frequencies: list[float],
            results: list[str],
        ) -> None:
            recorded_calls.append(
                {
                    "target": target,
                    "reference": reference,
                    "reference_weights_levels": reference_weights_levels,
                    "reference_weights_frequencies": reference_weights_frequencies,
                    "results": results,
                }
            )
            Path(results[0]).write_bytes(Path(target).read_bytes())

    out_mocked = tmp_path / "out_mocked.wav"
    res_mocked = apply_cluster_matchering(
        target_wav,
        [ref1_wav, ref2_wav],
        [0.7, 0.3],
        out_mocked,
        matchering_module=_FakeWeightedMatchering,
    )
    assert res_mocked.applied is True
    assert res_mocked.mode == "matchering_2_0_weighted_native"
    assert out_mocked.is_file()
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["reference"] == [str(ref1_wav), str(ref2_wav)]
    assert recorded_calls[0]["reference_weights_levels"] == pytest.approx([0.7, 0.3])
    assert recorded_calls[0]["reference_weights_frequencies"] == pytest.approx([0.7, 0.3])

    # 2. Real installed matchering==2.0.6 weighted blend path
    out_real = tmp_path / "out_real.wav"
    res_real = apply_cluster_matchering(
        target_wav,
        [ref1_wav, ref2_wav],
        [0.6, 0.4],
        out_real,
    )
    assert res_real.applied is True
    assert out_real.is_file()
    assert out_real.stat().st_size > 0

    # 3. Graceful fallback when matchering is unavailable
    import importlib

    real_import_module = importlib.import_module

    def _block_matchering(name: str, package: str | None = None) -> Any:
        if name == "matchering":
            raise ImportError("matchering not installed")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _block_matchering)
    out_fallback = tmp_path / "out_fallback.wav"
    res_fb = apply_cluster_matchering(target_wav, [ref1_wav], [1.0], out_fallback)
    assert res_fb.applied is False
    assert res_fb.mode == "unavailable_fallback"
    assert out_fallback.is_file()
    assert out_fallback.read_bytes() == target_wav.read_bytes()


def test_analyze_sound_cluster_with_three_mocked_drive_refs_and_blueprint_fallback(
    tmp_path: Path,
) -> None:
    ref1 = _make_synth_wav(tmp_path / "ref_ukg_1.wav", bpm=132.0, freq_hz=440.0, duration_sec=3.0)
    ref2 = _make_synth_wav(tmp_path / "ref_ukg_2.wav", bpm=134.0, freq_hz=493.88, duration_sec=3.0)
    ref3 = _make_synth_wav(tmp_path / "ref_ukg_3.wav", bpm=130.0, freq_hz=392.0, duration_sec=3.0)

    payloads = {
        "ref-id-1": _wav_bytes_from_file(ref1),
        "ref-id-2": _wav_bytes_from_file(ref2),
        "ref-id-3": _wav_bytes_from_file(ref3),
    }
    created_folders: list[str] = []

    def drive_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(
                    200, json={"files": [{"id": "root-1", "name": "Audio-swarm"}]}
                )
            if "'root-1' in parents" in q and "folder" in q:
                # References missing initially so auto-create path is exercised
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "in-1", "name": "Input"},
                            {"id": "out-1", "name": "Output"},
                        ]
                    },
                )
            if "'refs-created-1' in parents" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "ref-id-2", "name": "ref_ukg_2.wav", "mimeType": "audio/wav"},
                        ]
                    },
                )
            if "'in-1' in parents" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "ref-id-3", "name": "ref_ukg_3.wav", "mimeType": "audio/wav"},
                        ]
                    },
                )
            return httpx.Response(200, json={"files": []})

        if request.method == "POST" and request.url.path.endswith("/files"):
            body = json.loads(request.content.decode("utf-8"))
            created_folders.append(str(body.get("name")))
            return httpx.Response(200, json={"id": "refs-created-1", "name": body.get("name")})

        for fid, data in payloads.items():
            if request.method == "GET" and request.url.path.endswith(f"/files/{fid}"):
                return httpx.Response(200, content=data)
        return httpx.Response(404)

    creds = MagicMock(spec=Credentials)
    creds.valid = True
    creds.expired = False
    creds.token = "tok"
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )

    specs = [
        ReferenceTrackSpec(filename="ref_ukg_1.wav", drive_file_id="ref-id-1", weight=50),
        ReferenceTrackSpec(filename="ref_ukg_2.wav", drive_file_id=None, weight=30),
        ReferenceTrackSpec(filename="ref_ukg_3.wav", drive_file_id=None, weight=20),
    ]

    # Private unreleased track -> must NOT call external Gemini, uses deterministic DSP blueprint
    result = analyze_sound_cluster(
        specs,
        work_dir=tmp_path / "cluster_work",
        drive_client=drive_client,
        rights_attestation_confirmed=True,
        target_genre="uk_garage",
        is_private_unreleased=True,
    )
    assert created_folders == ["References"]
    assert len(result.references) == 3
    assert len(result.reference_wavs) == 3
    assert sum(result.normalized_weights) == pytest.approx(1.0, abs=1e-5)
    assert result.blueprint_source == "deterministic_dsp_fallback"
    assert "without copying reference motifs" in result.blueprint
    assert result.bytes_downloaded > 0

    # Public track with mocked Gemini 3.5 client -> returns synthesized blueprint
    class _FakeGeminiModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            return type(
                "_Resp",
                (),
                {
                    "text": (
                        "Punchy 2-step skippy snare transients with warm mono sub weight and "
                        "crisp swung hats."
                    )
                },
            )()

    fake_gemini = type("_FakeGemini", (), {"models": _FakeGeminiModels()})()
    bp_text, bp_src = generate_cluster_blueprint(
        result.cluster_dna,
        result.references,
        target_genre="uk_garage",
        is_private_unreleased=False,
        gemini_client=fake_gemini,
    )
    assert bp_src == "gemini_3_5_flash_lite"
    assert "2-step" in bp_text

    # Spectral profile utility is unit-normalized
    spec_vec = compute_spectral_band_profile(ref1)
    assert np.linalg.norm(spec_vec) == pytest.approx(1.0, abs=1e-4)


def test_symbolic_music_skill_bridge_locks_to_cluster_groove(tmp_path: Path) -> None:
    res = render_symbolic_club_arrangement(
        tmp_path / "sym",
        genre="uk_garage",
        creative_prompt="Dark 2-step London dub",
        target_bpm=134.5,
        target_key_camelot="3A",
        target_swing_ratio=61.0,
        cluster_blueprint="Tight skippy hat pocket with pure mono sub.",
        export_stems_and_midi=True,
        duration_sec=4.0,
    )
    assert res.mix_wav_path.is_file()
    assert res.midi_path is not None and res.midi_path.is_file()
    assert res.midi_path.read_bytes().startswith(b"MThd")
    assert set(res.stem_paths.keys()) == {"drums", "bass", "chords"}
    assert res.groove.bpm == pytest.approx(134.5)
    assert res.groove.key_camelot == "3A"
    assert res.groove.swing_ratio_pct == pytest.approx(61.0)
    _ = (io, sys)
