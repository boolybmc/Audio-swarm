"""Offline deterministic unit tests for BOOLY AUDIO v3 Vertical Slice 1 (`packages/daw_engine`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.daw_engine import (
    DEFAULT_SAMPLE_RATE,
    FXSetting,
    MixerProject,
    SidechainRoute,
    TrackChain,
    build_club_mixer_project,
    compile_mixer_project_to_rpp,
    render_project,
    render_project_fallback,
    resynthesize_drum_transients,
    resynthesize_phase_locked_sub,
    run_v3_daw_resynth,
    synth_ukg_hat_closed_oneshot,
    synth_ukg_kick_oneshot,
    synth_ukg_snare_oneshot,
)
from packages.daw_engine.pipeline import main as pipeline_cli_main
from packages.orchestrator import maybe_run_v3_daw_resynth

# ---------------------------------------------------------------------------
# Synthetic deterministic audio fixture builders
# ---------------------------------------------------------------------------


def _make_synthetic_gliding_bass(
    path: Path,
    *,
    duration_sec: float = 2.4,
    sr: int = DEFAULT_SAMPLE_RATE,
    f0_start_hz: float = 46.0,
    f0_end_hz: float = 74.0,
) -> Path:
    """Create a synthetic stereo bass stem with wide/wobbly sub glide + stereo mid-bass grit."""
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Smooth linear glide from f0_start_hz -> f0_end_hz
    f0_t = f0_start_hz + (f0_end_hz - f0_start_hz) * (t / duration_sec)
    phase = 2.0 * math.pi * np.cumsum(f0_t) / float(sr)

    # Deliberately decorrelated (phase-shifted) stereo sub to verify mono-locking fix
    env = np.ones(n, dtype=np.float64)
    fade = round(0.03 * sr)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)

    sub_l = 0.55 * np.sin(phase) * env
    sub_r = 0.55 * np.sin(phase + 0.9) * env  # wide stereo sub phase smear

    # Stereo Reese mid-bass grit well above 90 Hz crossover
    mid_l = 0.25 * np.sin(2.0 * math.pi * 220.0 * t) * env
    mid_r = 0.25 * np.sin(2.0 * math.pi * 223.5 * t + 0.4) * env

    stereo = np.column_stack([sub_l + mid_l, sub_r + mid_r])
    sf.write(str(path), stereo, sr, subtype="PCM_24")
    return path


def _make_synthetic_ukg_drum_loop(
    path: Path,
    *,
    bpm: float = 134.0,
    sr: int = DEFAULT_SAMPLE_RATE,
) -> tuple[Path, list[float], list[float], list[float], list[float]]:
    """Render a 2-bar swung UKG drum loop and return exact ground-truth onset times & velocities."""
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    duration_sec = 2.0 * bar_sec + 0.25
    n = round(duration_sec * sr)
    buf = np.zeros((n, 2), dtype=np.float64)

    kick_os = synth_ukg_kick_oneshot(sr)
    snare_os = synth_ukg_snare_oneshot(sr)
    hat_os = synth_ukg_hat_closed_oneshot(sr)

    # Classic swung 2-step UKG pocket (58% swing on offbeat 16th/8th hits)
    swing_16th = 0.29 * beat_sec  # vs straight 0.25 -> +18 ms swing pocket
    kick_specs: list[tuple[float, float]] = [
        (0.10, 1.00),
        (0.10 + 1.50 * beat_sec + swing_16th, 0.72),  # swung syncopated UKG kick
        (0.10 + 3.00 * beat_sec, 0.92),
        (0.10 + bar_sec, 1.00),
        (0.10 + bar_sec + 2.50 * beat_sec + swing_16th, 0.55),  # softer ghost kick
    ]
    snare_specs: list[tuple[float, float]] = [
        (0.10 + 1.00 * beat_sec, 0.95),
        (0.10 + 2.00 * beat_sec + swing_16th, 0.50),  # swung ghost snare
        (0.10 + bar_sec + 1.00 * beat_sec, 1.00),
        (0.10 + bar_sec + 3.00 * beat_sec, 0.90),
    ]

    def _add(oneshot: NDArray[np.float64], t_sec: float, gain: float) -> None:
        idx = round(t_sec * sr)
        end = min(n, idx + oneshot.shape[0])
        if end > idx >= 0:
            buf[idx:end] += oneshot[: end - idx] * gain

    for kt, kv in kick_specs:
        _add(kick_os, kt, kv * 0.85)
    for st, sv in snare_specs:
        _add(snare_os, st, sv * 0.80)
    # Add continuous swung hi-hat air pocket (>6 kHz)
    for step in range(16):
        ht = 0.10 + step * 0.5 * beat_sec + (0.014 if step % 2 == 1 else 0.0)
        _add(hat_os, ht, 0.25)

    peak = float(np.max(np.abs(buf)))
    if peak > 0.95:
        buf *= 0.95 / peak
    sf.write(str(path), buf, sr, subtype="PCM_24")

    return (
        path,
        [t for t, _ in kick_specs],
        [v for _, v in kick_specs],
        [t for t, _ in snare_specs],
        [v for _, v in snare_specs],
    )


# ---------------------------------------------------------------------------
# 1. WildFX DAG Schema Tests (`dag_schema.py`)
# ---------------------------------------------------------------------------


def test_dag_schema_valid_graph_and_yaml_json_roundtrip(tmp_path: Path) -> None:
    """Valid parallel-splitter + sidechain DAG validates and round-trips via YAML & JSON."""
    project = MixerProject(
        project_name="ukg_splitter_test",
        bpm=134.0,
        sample_rate=48000,
        bit_depth=24,
        chains=[
            TrackChain(
                track_id="kick",
                role="kick",
                audio_source="kick.wav",
                mono=True,
                next_chains=["drum_bus"],
            ),
            TrackChain(
                track_id="bass_src",
                role="mid_bass",
                audio_source="bass.wav",
                fx_chain=[
                    FXSetting(
                        plugin_name="Multiband_Splitter",
                        format="JSFX",
                        params={"crossover_hz": 90.0},
                        is_splitter=True,
                    )
                ],
                next_chains=["sub_bass", "mid_bass"],
            ),
            TrackChain(
                track_id="sub_bass",
                role="sub_bass",
                mono=True,
                fx_chain=[
                    FXSetting(
                        plugin_name="ReaComp",
                        format="VST3",
                        params={"threshold": 0.3, "ratio": 0.75},
                        sidechain_bus="3/4",
                    )
                ],
                next_chains=["master"],
            ),
            TrackChain(
                track_id="mid_bass",
                role="mid_bass",
                fx_chain=[
                    FXSetting(
                        plugin_name="Vital",
                        format="CLAP",
                        params={"drive": 0.25},
                    )
                ],
                next_chains=["master"],
            ),
            TrackChain(
                track_id="drum_bus",
                role="bus",
                next_chains=["master"],
            ),
            TrackChain(
                track_id="master",
                role="master",
                fx_chain=[FXSetting(plugin_name="ReaLimit", format="VST3")],
                next_chains=[],
            ),
        ],
        sidechains=[
            SidechainRoute(
                source_track_id="kick",
                target_track_id="sub_bass",
                dest_channels="3/4",
                send_db=0.0,
            )
        ],
    )

    order_ids = [c.track_id for c in project.topological_order()]
    assert order_ids[-1] == "master"
    assert order_ids.index("bass_src") < order_ids.index("sub_bass")
    assert order_ids.index("kick") < order_ids.index("drum_bus")

    yaml_path = project.save_yaml(tmp_path / "dag.yaml")
    reloaded_yaml = MixerProject.load_yaml(yaml_path)
    assert reloaded_yaml == project

    json_path = project.save_json(tmp_path / "dag.json")
    reloaded_json = MixerProject.load_json(json_path)
    assert reloaded_json == project


def test_dag_schema_rejects_cycles() -> None:
    """Cyclic graphs (direct 2-cycle and self-loop) raise ValueError."""
    with pytest.raises(ValueError, match="cycle"):
        MixerProject(
            chains=[
                TrackChain(track_id="a", role="kick", next_chains=["b"]),
                TrackChain(
                    track_id="b",
                    role="bus",
                    fx_chain=[FXSetting(plugin_name="Parallel_Splitter", is_splitter=True)],
                    next_chains=["a", "master"],
                ),
                TrackChain(track_id="master", role="master", next_chains=[]),
            ]
        )

    with pytest.raises(ValueError, match="routes to itself"):
        MixerProject(
            chains=[
                TrackChain(track_id="a", role="kick", next_chains=["a"]),
                TrackChain(track_id="master", role="master", next_chains=[]),
            ]
        )


def test_dag_schema_rejects_multiple_master_sinks_or_dangling_sinks() -> None:
    """Multiple master chains or extra dead-end sink nodes raise ValueError."""
    with pytest.raises(ValueError, match="exactly one 'master' chain"):
        MixerProject(
            chains=[
                TrackChain(track_id="kick", role="kick", next_chains=["m1"]),
                TrackChain(track_id="m1", role="master", next_chains=[]),
                TrackChain(track_id="m2", role="master", next_chains=[]),
            ]
        )

    with pytest.raises(ValueError, match="exactly one sink node"):
        MixerProject(
            chains=[
                TrackChain(track_id="kick", role="kick", next_chains=["master"]),
                TrackChain(track_id="orphan", role="snare", next_chains=[]),
                TrackChain(track_id="master", role="master", next_chains=[]),
            ]
        )


def test_dag_schema_enforces_splitter_placement_rules() -> None:
    """Fan-out without splitter, bypassed splitter, or splitter on master raise ValueError."""
    # Fan-out without terminal splitter FX
    with pytest.raises(ValueError, match="splitter FX"):
        MixerProject(
            chains=[
                TrackChain(
                    track_id="src",
                    role="mid_bass",
                    fx_chain=[FXSetting(plugin_name="ReaEQ")],
                    next_chains=["bus_a", "bus_b"],
                ),
                TrackChain(track_id="bus_a", role="bus", next_chains=["master"]),
                TrackChain(track_id="bus_b", role="bus", next_chains=["master"]),
                TrackChain(track_id="master", role="master", next_chains=[]),
            ]
        )

    # Fan-out with bypassed terminal splitter FX
    with pytest.raises(ValueError, match="cannot be bypassed"):
        MixerProject(
            chains=[
                TrackChain(
                    track_id="src",
                    role="mid_bass",
                    fx_chain=[
                        FXSetting(plugin_name="Multiband_Splitter", is_splitter=True, bypass=True)
                    ],
                    next_chains=["bus_a", "bus_b"],
                ),
                TrackChain(track_id="bus_a", role="bus", next_chains=["master"]),
                TrackChain(track_id="bus_b", role="bus", next_chains=["master"]),
                TrackChain(track_id="master", role="master", next_chains=[]),
            ]
        )

    # Master chain ending with splitter FX
    with pytest.raises(ValueError, match=r"Master chain .* cannot end with a splitter"):
        MixerProject(
            chains=[
                TrackChain(track_id="kick", role="kick", next_chains=["master"]),
                TrackChain(
                    track_id="master",
                    role="master",
                    fx_chain=[FXSetting(plugin_name="Multiband_Splitter", is_splitter=True)],
                    next_chains=[],
                ),
            ]
        )


# ---------------------------------------------------------------------------
# 2. Hybrid Drum & Phase-Locked Sub Resynthesis Tests (`resynth.py`)
# ---------------------------------------------------------------------------


def test_resynth_phase_locked_sub_tracks_glide_and_locks_mono(tmp_path: Path) -> None:
    """Synthetic bass glide yields continuous-phase mono sub (corr >= 0.99) & accurate F0."""
    bass_wav = _make_synthetic_gliding_bass(
        tmp_path / "bass.wav", duration_sec=2.4, f0_start_hz=46.0, f0_end_hz=74.0
    )
    out_dir = tmp_path / "sub_out"

    res = resynthesize_phase_locked_sub(bass_wav, out_dir, crossover_hz=90.0, harmonic_drive=0.08)

    assert res.sub_bass_path.is_file()
    assert res.mid_bass_path.is_file()
    assert res.sample_rate == 48000
    assert res.sub_mono_correlation >= 0.99
    assert res.voiced_ratio >= 0.85

    # Verify F0 glide tracking accuracy (expected median ~60 Hz, start ~46 Hz, end ~74 Hz)
    assert 56.0 <= res.median_f0_hz <= 64.0
    assert res.f0_min_tracked_hz <= 50.0
    assert res.f0_max_tracked_hz >= 70.0
    # Continuous-phase check: max per-sample phase step <= 2*pi*110/48000 + epsilon
    assert res.max_phase_step_rad <= (2.0 * math.pi * 112.0 / 48000.0)

    # Confirm 48 kHz / 24-bit WAV output and true dead-mono L == R on disk
    sub_info = sf.info(str(res.sub_bass_path))
    assert sub_info.samplerate == 48000
    assert sub_info.subtype == "PCM_24"
    sub_data, _ = sf.read(str(res.sub_bass_path), dtype="float64")
    assert np.allclose(sub_data[:, 0], sub_data[:, 1], atol=1e-6)

    # Confirm >90 Hz stereo mid-bass grit was preserved intact
    mid_data, _ = sf.read(str(res.mid_bass_path), dtype="float64")
    mid_rms = float(np.sqrt(np.mean(mid_data**2)))
    assert mid_rms > 0.08


def test_resynth_drum_transients_recovers_ukg_swing_within_3ms(tmp_path: Path) -> None:
    """Synthetic swung UKG drum loop recovers kick/snare onsets <= 3 ms & preserves swing/vel."""
    drums_wav, gt_kicks, gt_k_vels, gt_snares, gt_s_vels = _make_synthetic_ukg_drum_loop(
        tmp_path / "drums.wav", bpm=134.0
    )
    out_dir = tmp_path / "drum_out"

    res = resynthesize_drum_transients(drums_wav, out_dir)

    assert res.kick_path.is_file()
    assert res.snare_path.is_file()
    assert res.drums_top_path.is_file()
    assert res.onsets_json_path.is_file()
    assert not res.custom_oneshots_used

    for stem_path in (res.kick_path, res.snare_path, res.drums_top_path):
        info = sf.info(str(stem_path))
        assert info.samplerate == 48000
        assert info.subtype == "PCM_24"

    # Every ground-truth kick must match a detected kick within <= 3.0 ms
    assert len(res.kick_times_sec) == len(gt_kicks), (
        f"Expected {len(gt_kicks)} kicks, detected {len(res.kick_times_sec)}: {res.kick_times_sec}"
    )
    for expected_t, detected_t in zip(gt_kicks, res.kick_times_sec, strict=True):
        err_ms = abs(detected_t - expected_t) * 1000.0
        assert err_ms <= 3.0, f"Kick timing error {err_ms:.2f} ms > 3.0 ms"

    # Every ground-truth snare must match a detected snare within <= 3.0 ms
    assert len(res.snare_times_sec) == len(gt_snares), (
        f"Expected {len(gt_snares)} snares, detected {len(res.snare_times_sec)}: "
        f"{res.snare_times_sec}"
    )
    for expected_t, detected_t in zip(gt_snares, res.snare_times_sec, strict=True):
        err_ms = abs(detected_t - expected_t) * 1000.0
        assert err_ms <= 3.0, f"Snare timing error {err_ms:.2f} ms > 3.0 ms"

    # Verify swing pocket interval between beat-1 kick and syncopated swung kick is preserved
    expected_swing_gap = gt_kicks[1] - gt_kicks[0]
    detected_swing_gap = res.kick_times_sec[1] - res.kick_times_sec[0]
    assert abs(detected_swing_gap - expected_swing_gap) * 1000.0 <= 3.0

    # Verify velocity dynamics: loudest kick (index 0) > ghost kick (index 4)
    assert res.kick_velocities[0] > res.kick_velocities[-1]
    assert gt_k_vels[0] > gt_k_vels[-1]
    # Loudest snare (index 2) > ghost snare (index 1)
    assert res.snare_velocities[2] > res.snare_velocities[1]
    assert gt_s_vels[2] > gt_s_vels[1]

    # Verify JSON onset manifest
    onset_payload = json.loads(res.onsets_json_path.read_text(encoding="utf-8"))
    assert len(onset_payload["kick_times_sec"]) == len(gt_kicks)
    assert len(onset_payload["snare_times_sec"]) == len(gt_snares)
    assert "velocities" in onset_payload

    # Verify custom 24-bit one-shot override directory is honored
    custom_dir = tmp_path / "oneshots"
    custom_dir.mkdir()
    sf.write(str(custom_dir / "kick.wav"), synth_ukg_kick_oneshot(48000), 48000, subtype="PCM_24")
    res_custom = resynthesize_drum_transients(
        drums_wav, tmp_path / "drum_out_custom", oneshots_dir=custom_dir
    )
    assert res_custom.custom_oneshots_used is True


# ---------------------------------------------------------------------------
# 3. REAPER `.RPP` Compiler Tests (`rpp_compiler.py`)
# ---------------------------------------------------------------------------


def test_rpp_compiler_generates_valid_project_with_sidechain_and_fxchain(tmp_path: Path) -> None:
    """Compiled `.RPP` has balanced blocks, 48k/24-bit header, AUXRECV 3/4, and VST3/CLAP FX."""
    project = build_club_mixer_project(
        bpm=134.0,
        kick_wav=Path("resynth_stems/kick_resynth.wav"),
        snare_wav=Path("resynth_stems/snare_resynth.wav"),
        drums_top_wav=Path("resynth_stems/drums_top_pocket.wav"),
        sub_bass_wav=Path("resynth_stems/sub_bass_mono.wav"),
        mid_bass_wav=Path("resynth_stems/mid_bass_grit.wav"),
        vocals_wav=Path("vocals.wav"),
        other_wav=Path("other.wav"),
    )
    # Add a Linux CLAP plugin (Surge XT) onto Synths/Other to test CLAP serialization too
    for chain in project.chains:
        if chain.track_id == "synths_other":
            chain.fx_chain.append(
                FXSetting(plugin_name="Surge XT", format="CLAP", params={"cutoff": 0.65})
            )

    rpp = compile_mixer_project_to_rpp(project, render_file="v3_club_master.wav", base_dir=tmp_path)

    assert rpp.startswith("<REAPER_PROJECT 0.1 ")
    assert "SAMPLERATE 48000 1 0" in rpp
    assert "TEMPO 134.000 4 4" in rpp
    assert 'RENDER_FILE "v3_club_master.wav"' in rpp
    assert "RENDER_FMT 0 2 48000" in rpp
    assert "<RENDER_CFG" in rpp
    assert "<MASTERFXLIST" in rpp
    assert rpp.count("<TRACK ") == 7  # 7 non-master tracks + Master header/MASTERFXLIST
    assert 'NAME "Kick"' in rpp
    assert 'NAME "Sub Bass (Mono)"' in rpp
    assert 'NAME "Mid Bass"' in rpp
    assert "NCHAN 4" in rpp
    # Sidechain AUXRECV from Kick (track index 0) -> dst channel offset 2 (channels 3/4)
    assert "AUXRECV 0 3 " in rpp
    assert " 0 0 0 0 2 -1:U" in rpp
    assert "<FXCHAIN" in rpp
    assert '<VST "VST3: ReaComp"' in rpp
    assert '<CLAP "CLAP: Surge XT"' in rpp

    # Verify strict block nesting balance in RPP
    depth = 0
    for line in rpp.splitlines():
        stripped = line.strip()
        if stripped.startswith("<"):
            depth += 1
        elif stripped == ">":
            depth -= 1
            assert depth >= 0
    assert depth == 0


# ---------------------------------------------------------------------------
# 4. End-to-End Pipeline, Sidechain Ducking & Headless Runner Tests
# ---------------------------------------------------------------------------


def test_pipeline_end_to_end_renders_24bit_master_with_measurable_sidechain_ducking(
    tmp_path: Path,
) -> None:
    """Full Layer 2 + Layer 3 offline render creates 48k/24-bit master, RPP, DAG, & telemetry."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    drums_path, gt_kicks, _, _, _ = _make_synthetic_ukg_drum_loop(
        stems_dir / "drums.wav", bpm=134.0
    )
    dur_sec = sf.info(str(drums_path)).duration
    _make_synthetic_gliding_bass(
        stems_dir / "bass.wav", duration_sec=dur_sec, f0_start_hz=48.0, f0_end_hz=68.0
    )

    # Add optional vocals & other stems to test full 8-track graph
    n = round(dur_sec * 48000)
    t = np.arange(n, dtype=np.float64) / 48000.0
    chords = np.column_stack(
        [
            0.12 * np.sin(2.0 * math.pi * 440.0 * t),
            0.12 * np.sin(2.0 * math.pi * 554.37 * t),
        ]
    )
    sf.write(str(stems_dir / "other.wav"), chords, 48000, subtype="PCM_24")

    out_dir = tmp_path / "v3_out"
    result = run_v3_daw_resynth(stems_dir, out_dir, bpm=134.0, use_reaper=False)

    assert result.master_wav_path.is_file()
    assert result.rpp_path.is_file()
    assert result.dag_yaml_path.is_file()
    assert result.telemetry_json_path.is_file()

    # Check 48 kHz / 24-bit WAV properties and peak <= -0.9 dBTP
    info = sf.info(str(result.master_wav_path))
    assert info.samplerate == 48000
    assert info.channels == 2
    assert info.subtype == "PCM_24"
    assert result.render_result.true_peak_dbtp <= -0.9
    assert result.render_result.sub_mono_correlation >= 0.99

    # Confirm telemetry JSON & DAG YAML reload cleanly
    telemetry = json.loads(result.telemetry_json_path.read_text(encoding="utf-8"))
    assert telemetry["render"]["true_peak_dbtp"] <= -0.9
    assert telemetry["render"]["sidechain_duck_db"]["sub_bass"] >= 4.0
    assert telemetry["render"]["sidechain_duck_db"]["mid_bass"] >= 2.5
    assert MixerProject.load_yaml(result.dag_yaml_path).bpm == 134.0

    # Directly verify measurable pre-fader sidechain ducking on the sub-bass track during kick hits:
    # mute kick on master bus so master output contains ONLY sub_bass (ducked vs unducked).
    assert result.sub_result is not None
    assert result.drum_result is not None
    sr = 48000
    project_sc_on = MixerProject(
        bpm=134.0,
        chains=[
            TrackChain(
                track_id="kick",
                role="kick",
                audio_source=str(result.drum_result.kick_path),
                mute=True,  # ghost kick: silent on master, drives pre-fader 3/4 sidechain
                next_chains=["master"],
            ),
            TrackChain(
                track_id="sub_bass",
                role="sub_bass",
                audio_source=str(result.sub_result.sub_bass_path),
                mono=True,
                fx_chain=[
                    FXSetting(
                        plugin_name="ReaComp",
                        format="VST3",
                        params={"depth_db": 9.0, "release_ms": 80.0},
                        sidechain_bus="3/4",
                    )
                ],
                next_chains=["master"],
            ),
            TrackChain(track_id="master", role="master", next_chains=[]),
        ],
        sidechains=[
            SidechainRoute(
                source_track_id="kick",
                target_track_id="sub_bass",
                dest_channels="3/4",
                send_db=0.0,
                pre_fader=True,
            )
        ],
    )
    project_sc_off = MixerProject(
        bpm=134.0,
        chains=project_sc_on.chains,
        sidechains=[],
    )
    on_res = render_project_fallback(project_sc_on, tmp_path / "sub_sc_on.wav")
    off_res = render_project_fallback(project_sc_off, tmp_path / "sub_sc_off.wav")
    y_on, _ = sf.read(str(on_res.output_path), dtype="float64")
    y_off, _ = sf.read(str(off_res.output_path), dtype="float64")

    # Measure RMS in 35 ms window immediately following the first kick onset
    k0 = round(gt_kicks[0] * sr)
    k1 = min(y_on.shape[0], k0 + round(0.035 * sr))
    rms_on = float(np.sqrt(np.mean(y_on[k0:k1] ** 2)))
    rms_off = float(np.sqrt(np.mean(y_off[k0:k1] ** 2)))
    duck_measured_db = 20.0 * math.log10((rms_off + 1e-12) / (rms_on + 1e-12))
    assert duck_measured_db >= 4.0, f"Expected measurable sidechain ducking, got {duck_measured_db}"


def test_reaper_runner_mocked_cli_and_fallback_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`use_reaper=True` falls back cleanly when missing and invokes REAPER when present."""
    kick_wav = tmp_path / "kick.wav"
    sf.write(str(kick_wav), synth_ukg_kick_oneshot(48000), 48000, subtype="PCM_24")
    project = MixerProject(
        bpm=134.0,
        chains=[
            TrackChain(track_id="kick", role="kick", audio_source=str(kick_wav), next_chains=["m"]),
            TrackChain(track_id="m", role="master", next_chains=[]),
        ],
    )
    rpp_path = tmp_path / "project.RPP"
    rpp_path.write_text(compile_mixer_project_to_rpp(project), encoding="utf-8")

    # 1. Missing binary -> graceful fallback
    monkeypatch.delenv("REAPER_BIN", raising=False)
    monkeypatch.setattr("packages.daw_engine.reaper_runner.shutil.which", lambda _: None)
    fb = render_project(project, rpp_path, tmp_path / "fb.wav", use_reaper=True)
    assert fb.backend == "python_fallback"
    assert fb.fallback_reason == "reaper_binary_not_found"

    # 2. Fake executable REAPER_BIN -> mocked subprocess invocation
    fake_reaper = tmp_path / "reaper"
    fake_reaper.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_reaper.chmod(0o755)
    monkeypatch.setenv("REAPER_BIN", str(fake_reaper))

    captured_cmd: list[str] = []
    out_wav = tmp_path / "reaper_out.wav"

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        captured_cmd.extend(cmd)
        sf.write(str(out_wav), synth_ukg_kick_oneshot(48000) * 0.5, 48000, subtype="PCM_24")

        class _Proc:
            returncode = 0

        return _Proc()

    monkeypatch.setattr("packages.daw_engine.reaper_runner.subprocess.run", _fake_run)
    rr = render_project(project, rpp_path, out_wav, use_reaper=True)
    assert rr.backend == "reaper"
    assert "-renderproject" in captured_cmd
    assert str(rpp_path.resolve()) in captured_cmd


def test_pipeline_cli_and_orchestrator_opt_in_hook(tmp_path: Path) -> None:
    """CLI entrypoint works offline; orchestrator hook is strictly OFF by default."""
    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    _make_synthetic_ukg_drum_loop(stems_dir / "drums.wav", bpm=132.0)
    _make_synthetic_gliding_bass(stems_dir / "bass.wav", duration_sec=2.0)

    cli_out = tmp_path / "cli_out"
    rc = pipeline_cli_main(
        ["--stems-dir", str(stems_dir), "--out-dir", str(cli_out), "--bpm", "132"]
    )
    assert rc == 0
    assert (cli_out / "v3_club_master.wav").is_file()
    assert (cli_out / "project.RPP").is_file()
    assert (cli_out / "dag.yaml").is_file()
    assert (cli_out / "telemetry.json").is_file()

    # Orchestrator hook default OFF -> returns None, creates nothing
    stems_map = {"drums": stems_dir / "drums.wav", "bass": stems_dir / "bass.wav"}
    off_dir = tmp_path / "hook_off"
    assert maybe_run_v3_daw_resynth(stems_map, off_dir, bpm=132.0) is None
    assert not off_dir.exists()

    # Orchestrator hook opt-in ON -> renders v3 master cleanly
    on_dir = tmp_path / "hook_on"
    hook_res = maybe_run_v3_daw_resynth(stems_map, on_dir, bpm=132.0, enable_v3_daw_resynth=True)
    assert hook_res is not None
    assert hook_res.master_wav_path.is_file()
    assert hook_res.rpp_path.is_file()


def test_headless_reaper_dockerfile_spec_present() -> None:
    """Standalone headless REAPER Dockerfile documents Xvfb, REAPER, and VST3/CLAP mount points."""
    dockerfile = Path("docker/reaper_headless.Dockerfile")
    assert dockerfile.is_file()
    text = dockerfile.read_text(encoding="utf-8")
    assert "xvfb" in text.lower()
    assert "reaper" in text.lower()
    assert "/opt/plugins/vst3" in text
    assert "/opt/plugins/clap" in text
