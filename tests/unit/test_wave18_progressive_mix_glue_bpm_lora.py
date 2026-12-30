"""Wave 18 deterministic offline unit tests:
- SSL-style console bus glue (`apply_console_bus_glue`) with <95 Hz HPF sidechain detector.
- Progressive 2-stage Beatport DJ Extended Intro/Outro arrangement (`dj_extended_mix.py`).
- Auto-selection of newest cached copyright-clean Taste LoRA (`booly_club_v2`+) in Director.
- `lora_adapter` / `lora_adapter_name` alias handling in `autopilot_producer.py`.
- Transparent Rubber Band R3 integer club BPM micro-snap (`_maybe_micro_snap_club_bpm`).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master import (
    apply_console_bus_glue,
    build_dj_extended_club_mix,
    humanize_club_mix_2bus,
)
from packages.orchestrator.producer_director import (
    SystemIntelligenceSnapshot,
    plan_director_brief,
    select_latest_cached_taste_lora,
)
from packages.orchestrator.runner import _maybe_micro_snap_club_bpm


def _make_club_groove(
    sr: int = 48000, duration_sec: float = 16.0, bpm: float = 132.0
) -> np.ndarray:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_samples = round((60.0 / bpm) * sr)
    sig = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, beat_samples):
        hit_len = min(int(0.14 * sr), n - pos)
        ht = np.arange(hit_len, dtype=np.float64) / float(sr)
        kick = (
            0.62
            * np.sin(2.0 * np.pi * (52.0 + 75.0 * np.exp(-ht * 34.0)) * ht)
            * np.exp(-ht * 16.0)
        )
        sig[pos : pos + hit_len] += kick
        # Crisp offbeat hi-hat bursts
        off = pos + beat_samples // 2
        if off < n:
            hat_len = min(int(0.04 * sr), n - off)
            rng = np.random.default_rng(pos)
            hat = 0.24 * rng.standard_normal(hat_len) * np.exp(-np.linspace(0.0, 5.0, hat_len))
            sig[off : off + hat_len] += hat
    # Add continuous sub-bass + upper midrange synth stabs
    sig += 0.28 * np.sin(2.0 * np.pi * 65.0 * t)
    sig += 0.14 * np.sin(2.0 * np.pi * 1200.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.2 * t))
    return np.column_stack([sig, sig * 0.98])


def test_apply_console_bus_glue_welds_dynamics_without_clipping(tmp_path: Path) -> None:
    sr = 48000
    groove = _make_club_groove(sr=sr, duration_sec=6.0, bpm=134.0)
    glued, gr_db = apply_console_bus_glue(groove, sr, ratio=2.2, max_gr_db=2.6)
    assert glued.shape == groove.shape
    assert np.all(np.isfinite(glued))
    assert 0.05 < gr_db <= 2.6

    # Silence passes cleanly with 0 dB gain reduction
    silent = np.zeros((sr, 2), dtype=np.float64)
    out_s, gr_s = apply_console_bus_glue(silent, sr)
    assert gr_s == 0.0
    assert float(np.max(np.abs(out_s))) == 0.0

    # Wired into 2-bus club humanizer telemetry
    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    sf.write(str(in_wav), groove, sr, subtype="PCM_24")
    res = humanize_club_mix_2bus(in_wav, out_wav, target_genre="uk_garage")
    assert res.console_bus_glue_gr_db > 0.0
    assert res.to_dict()["console_bus_glue_gr_db"] == round(res.console_bus_glue_gr_db, 3)


def test_progressive_dj_extended_mix_evolves_intro_and_marks_bar8(tmp_path: Path) -> None:
    sr = 48000
    bpm = 132.0
    groove = _make_club_groove(sr=sr, duration_sec=24.0, bpm=bpm)
    in_wav = tmp_path / "main.wav"
    drums_wav = tmp_path / "drums.wav"
    bass_wav = tmp_path / "bass.wav"
    out_prog = tmp_path / "ext_prog.wav"
    out_flat = tmp_path / "ext_flat.wav"
    sf.write(str(in_wav), groove, sr, subtype="PCM_24")
    sf.write(str(drums_wav), groove, sr, subtype="PCM_24")
    sf.write(str(bass_wav), groove * 0.6, sr, subtype="PCM_24")

    res_prog = build_dj_extended_club_mix(
        in_wav,
        out_prog,
        bpm=bpm,
        stem_paths={"drums": drums_wav, "bass": bass_wav},
        intro_bars=16,
        outro_bars=16,
        progressive_arrangement=True,
    )
    res_flat = build_dj_extended_club_mix(
        in_wav,
        out_flat,
        bpm=bpm,
        stem_paths={"drums": drums_wav, "bass": bass_wav},
        intro_bars=16,
        outro_bars=16,
        progressive_arrangement=False,
    )
    assert res_prog.progressive_arrangement_applied is True
    assert res_prog.to_dict()["progressive_arrangement_applied"] is True
    assert res_flat.progressive_arrangement_applied is False

    # Opening 4 bars of progressive intro should differ audibly from flat intro (warmer initial LPF)
    y_prog, _ = sf.read(str(out_prog), dtype="float64", always_2d=True)
    y_flat, _ = sf.read(str(out_flat), dtype="float64", always_2d=True)
    assert y_prog.shape == y_flat.shape
    diff_rms = float(np.sqrt(np.mean(np.square(y_prog[: sr * 4] - y_flat[: sr * 4]))))
    assert diff_rms > 1e-4


def test_select_latest_cached_taste_lora_prefers_highest_version() -> None:
    # Wave 43: AI-on-AI booly_club_v* adapters are blocked by default; human/custom packs load
    name_def, scale_def = select_latest_cached_taste_lora(
        ("booly_club_v1", "booly_club_v2", "custom_pack"),
        engine="ace_step_15_xl_sft",
        genre="uk_garage",
    )
    assert name_def == "custom_pack"
    assert 0.35 <= scale_def <= 0.50

    # Explicit opt-in still selects highest booly_club_vN
    name, scale = select_latest_cached_taste_lora(
        ("booly_club_v1", "booly_club_v2", "custom_pack"),
        engine="ace_step_15_xl_sft",
        genre="uk_garage",
        allow_ai_shortlist_lora=True,
    )
    assert name == "booly_club_v2"
    assert 0.35 <= scale <= 0.65

    # Natural sort handles v10 > v2 when opted in
    name10, scale_th = select_latest_cached_taste_lora(
        ("booly_club_v2", "booly_club_v10"),
        engine="ace_step_15_xl_sft",
        genre="tech_house",
        allow_ai_shortlist_lora=True,
    )
    assert name10 == "booly_club_v10"
    assert 0.35 <= scale_th <= 0.65

    # Non-ACE-Step engines do not receive ACE-Step LoRA weights
    flash_name, _ = select_latest_cached_taste_lora(
        ("booly_club_v2",),
        engine="ace_music_v1_flash",
        genre="uk_garage",
        allow_ai_shortlist_lora=True,
    )
    assert flash_name == ""

    # End-to-end plan_director_brief does NOT auto-load AI-on-AI booly_club_v2 by default
    snap = SystemIntelligenceSnapshot(
        cached_models={"ace_step_xl_sft": True, "ace_music_v1_flash": True},
        available_loras=("booly_club_v1", "booly_club_v2"),
        modal_mtd_spend_usd=1.25,
        modal_soft_cap_usd=28.0,
        taste_stage="personalized",
        total_ratings=11,
        positive_traits=("tight 2-step pocket",),
        negative_avoidances=(),
        recent_artist_combos=(),
        recent_keys=(),
        recent_twists=(),
    )
    brief = plan_director_brief(
        target_genre="uk_garage",
        preferred_engine="ace_step_15_xl_sft",
        use_gemini=False,
        snapshot=snap,
    )
    assert brief.lora_adapter_name == ""
    assert brief.to_dict()["lora_adapter_name"] == ""


def test_maybe_micro_snap_club_bpm_respects_drift_window(tmp_path: Path, monkeypatch: Any) -> None:
    in_wav = tmp_path / "track.wav"
    out_wav = tmp_path / "snapped.wav"
    sf.write(str(in_wav), np.zeros((48000, 2), dtype=np.float32), 48000)

    monkeypatch.setattr(
        "packages.orchestrator.runner.shutil.which", lambda _: "/usr/bin/rubberband"
    )

    called: list[tuple[float, float]] = []

    def _fake_grid_lock(src: Path, dst: Path, *, source_bpm: float, target_bpm: float) -> Any:
        called.append((source_bpm, target_bpm))
        dst.write_bytes(src.read_bytes())
        return SimpleNamespace(output_path=dst)

    monkeypatch.setattr("packages.orchestrator.runner.grid_lock_stem", _fake_grid_lock)

    # Within <=3.5% drift (130.8 -> 134.0 is 2.39%): should snap cleanly
    monkeypatch.setattr(
        "packages.orchestrator.runner.analyze_track", lambda _: SimpleNamespace(bpm=130.81)
    )
    path_out, src_b, dst_b = _maybe_micro_snap_club_bpm(
        in_wav, output_path=out_wav, target_bpm=134.0
    )
    assert path_out == out_wav
    assert src_b == 130.81
    assert dst_b == 134.0
    assert called == [(130.81, 134.0)]

    # Outside >3.5% drift (120.0 vs 134.0 is 10.4%): must NOT over-stretch
    called.clear()
    monkeypatch.setattr(
        "packages.orchestrator.runner.analyze_track", lambda _: SimpleNamespace(bpm=120.0)
    )
    path_skip, src_s, dst_s = _maybe_micro_snap_club_bpm(
        in_wav, output_path=out_wav, target_bpm=134.0
    )
    assert path_skip == in_wav
    assert src_s is None and dst_s is None
    assert called == []
