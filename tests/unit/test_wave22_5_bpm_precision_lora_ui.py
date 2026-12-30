"""Wave 22.5 unit tests: sub-frame BPM precision, Autopilot LoRA forwarding, and BPM Lock UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from packages.mcp_dsp_analyzer.dsp_metrics import estimate_rhythm_and_grid

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synth_click_track(bpm: float, duration_sec: float = 16.0, sr: int = 48000) -> np.ndarray:
    """Synthesize a deterministic 4x4 club kick click track at an exact floating-point BPM."""
    total_samples = int(duration_sec * sr)
    audio = np.zeros(total_samples, dtype=np.float64)
    step_sec = 60.0 / bpm
    click_len = int(0.035 * sr)
    t_click = np.arange(click_len, dtype=np.float64) / float(sr)
    # Punchy sub-kick impulse envelope (fast pitch drop 160 Hz -> 52 Hz)
    sweep = (108.0 / 0.025) * (0.025 * (1.0 - np.exp(-t_click / 0.012)))
    phase = 2.0 * np.pi * (52.0 * t_click + sweep)
    kick = 0.85 * np.sin(phase) * np.exp(-t_click / 0.011)
    t = 0.0
    while t < duration_sec - 0.05:
        idx = round(t * sr)
        end = min(total_samples, idx + click_len)
        audio[idx:end] += kick[: end - idx]
        t += step_sec
    return audio


@pytest.mark.parametrize("target_bpm", [126.0, 128.0, 130.0, 134.0, 136.0])
def test_estimate_rhythm_and_grid_subframe_parabolic_bpm_precision(target_bpm: float) -> None:
    """Sub-frame parabolic autocorrelation refinement eliminates ~3 BPM hop=512 bin error."""
    mono = _synth_click_track(target_bpm, duration_sec=16.0, sr=48000)
    metrics = estimate_rhythm_and_grid(mono, 48000)
    assert abs(metrics.bpm - target_bpm) <= 0.15, (
        f"Expected BPM within ±0.15 of {target_bpm}, got {metrics.bpm}"
    )


def test_autopilot_workflow_forwards_lora_adapter_name_and_respects_boundaries() -> None:
    """autopilot_session.yml forwards top-level client_payload.job.lora_adapter_name cleanly."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "autopilot_session.yml"
    raw = wf_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    triggers = parsed.get(True) or parsed.get("on") or {}
    assert "schedule" not in triggers
    wf_inputs = (triggers.get("workflow_dispatch") or {}).get("inputs") or {}
    assert len(wf_inputs) <= 25
    assert "AP_LORA_ADAPTER_NAME" in raw
    assert "github.event.client_payload.job.lora_adapter_name" in raw
    assert '--lora-adapter-name "$AP_LORA_ADAPTER_NAME"' in raw


def test_studio_html_has_target_bpm_lock_rail_and_preserves_zero_audio_rules() -> None:
    """docs/index.html renders Target BPM Lock chips and preserves zero-AudioContext rules."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'id="targetBpmChips"' in html
    assert 'id="targetBpmBadge"' in html
    assert 'data-target-bpm="126"' in html
    assert 'data-target-bpm="136"' in html
    assert "function setTargetBpm(" in html
    assert "target_bpm: Number(state.targetBpm)" in html
    # Hard UI guardrails
    assert "AudioContext" not in html
    assert "webkitAudioContext" not in html
    assert "<canvas" not in html.lower()
    assert "webgl" not in html.lower()
