"""Lightweight neural beatgrid (`Beat This!`) & phrase-boundary DJ hotcue analyzer.

Attempts CPJKU `Beat This!` (`from beat_this.inference import File2Beats`) when installed,
and falls back cleanly to deterministic librosa/onset-envelope beat & downbeat estimation
offline. Converts downbeats + bar-level RMS energy into up to 5 DJ-ready structural hotcues
snapped to 8/16-bar phrase boundaries (`Intro`, `Drop 1`, `Breakdown`, `Drop 2`, `Outro`).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from packages.contracts import HotCue
from packages.mcp_dsp_analyzer.dsp_metrics import (
    estimate_rhythm_and_grid,
    load_stereo_audio,
    to_mono,
)

HOTCUE_COLORS: dict[str, str] = {
    "Intro": "#00CCFF",
    "Drop 1": "#FF2222",
    "Breakdown": "#AA44FF",
    "Drop 2": "#FF6600",
    "Outro": "#00CC66",
}


@dataclass(frozen=True)
class DJHotCue:
    """Single phrase-snapped DJ structural hotcue."""

    name: str
    position_ms: int
    bar_index: int
    color_hex: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "position_ms": int(self.position_ms),
            "bar_index": int(self.bar_index),
            "color_hex": self.color_hex,
        }

    def to_contract_hotcue(self, index: int) -> HotCue:
        return HotCue(
            index=index,
            time_ms=int(self.position_ms),
            rgb_hex=self.color_hex,
            label=self.name,
        )


@dataclass(frozen=True)
class BeatgridHotcueAnalysis:
    """Beatgrid, downbeats, and structural DJ hotcues extracted from an audio file."""

    bpm: float
    downbeat_sec: float
    beats_sec: list[float]
    downbeats_sec: list[float]
    hotcues: list[DJHotCue]
    engine: str

    def hotcues_as_dicts(self) -> list[dict[str, Any]]:
        return [cue.to_dict() for cue in self.hotcues]


def _try_beat_this_inference(
    audio_path: Path,
) -> tuple[list[float], list[float]] | None:
    """Attempt CPJKU `Beat This!` (`File2Beats(checkpoint_path='final0', device='cpu')`)."""
    try:
        mod: Any = importlib.import_module("beat_this.inference")
        file2beats_cls: Any = getattr(mod, "File2Beats", None)
        if file2beats_cls is None:
            return None
        predictor = file2beats_cls(checkpoint_path="final0", device="cpu", dbn=False)
        beats_raw, downbeats_raw = predictor(str(audio_path))
        beats = sorted(
            round(float(x), 4) for x in np.asarray(beats_raw, dtype=np.float64).ravel() if x >= 0.0
        )
        downbeats = sorted(
            round(float(x), 4)
            for x in np.asarray(downbeats_raw, dtype=np.float64).ravel()
            if x >= 0.0
        )
        if len(beats) >= 2:
            return beats, downbeats
    except Exception:
        return None
    return None


def _build_regular_downbeats(
    *,
    beats_sec: Sequence[float],
    downbeats_sec: Sequence[float],
    duration_sec: float,
    bpm: float,
    beats_per_bar: int = 4,
) -> list[float]:
    """Ensure a clean monotonic downbeat timeline spanning the full track duration."""
    bar_sec = (60.0 / max(60.0, float(bpm))) * float(max(1, beats_per_bar))
    if len(downbeats_sec) >= 2:
        cleaned = [round(float(d), 4) for d in downbeats_sec if 0.0 <= float(d) < duration_sec]
        if cleaned:
            # Extend if detected downbeats stopped early
            while cleaned[-1] + bar_sec < duration_sec:
                cleaned.append(round(cleaned[-1] + bar_sec, 4))
            return cleaned

    first_beat = float(beats_sec[0]) if beats_sec else 0.0
    start = max(0.0, min(first_beat, max(0.0, duration_sec - 0.05)))
    if len(beats_sec) >= beats_per_bar:
        derived = [
            round(float(beats_sec[i]), 4)
            for i in range(0, len(beats_sec), beats_per_bar)
            if 0.0 <= float(beats_sec[i]) < duration_sec
        ]
        if derived:
            while derived[-1] + bar_sec < duration_sec:
                derived.append(round(derived[-1] + bar_sec, 4))
            return derived

    n_bars = max(1, int(np.ceil(max(0.1, duration_sec - start) / bar_sec)))
    return [
        round(start + idx * bar_sec, 4)
        for idx in range(n_bars)
        if start + idx * bar_sec < duration_sec
    ]


def _compute_bar_rms_curve(
    mono: np.ndarray,
    sample_rate: int,
    downbeats_sec: Sequence[float],
) -> np.ndarray:
    """Compute per-bar RMS energy aligned to `downbeats_sec`."""
    total_samples = mono.shape[0]
    n_bars = len(downbeats_sec)
    if n_bars == 0 or total_samples == 0:
        return np.zeros(0, dtype=np.float64)

    rms = np.zeros(n_bars, dtype=np.float64)
    for idx, start_sec in enumerate(downbeats_sec):
        s_idx = max(0, min(total_samples - 1, round(start_sec * float(sample_rate))))
        if idx + 1 < n_bars:
            e_idx = max(
                s_idx + 1, min(total_samples, round(downbeats_sec[idx + 1] * float(sample_rate)))
            )
        else:
            e_idx = total_samples
        seg = mono[s_idx:e_idx]
        if seg.size > 0:
            rms[idx] = float(np.sqrt(np.mean(seg**2)))
    return rms


def _snap_bar_index(
    raw_bar: int,
    *,
    phrase_bars: int,
    min_bar: int,
    max_bar: int,
) -> int:
    """Snap `raw_bar` to the nearest `phrase_bars` multiple inside `[min_bar, max_bar]`."""
    if max_bar <= min_bar:
        return min_bar
    step = max(1, int(phrase_bars))
    snapped = round(float(raw_bar) / float(step)) * step
    if snapped < min_bar:
        snapped = ((min_bar + step - 1) // step) * step
    if snapped > max_bar:
        snapped = (max_bar // step) * step
    if snapped < min_bar or snapped > max_bar:
        return max(min_bar, min(max_bar, raw_bar))
    return int(snapped)


def build_structural_hotcues(
    downbeats_sec: Sequence[float],
    bar_rms: np.ndarray,
) -> list[DJHotCue]:
    """Convert downbeats + bar RMS curve into 1-5 phrase-snapped DJ structural hotcues."""
    n_bars = len(downbeats_sec)
    if n_bars == 0:
        return [
            DJHotCue(
                name="Intro",
                position_ms=0,
                bar_index=0,
                color_hex=HOTCUE_COLORS["Intro"],
            )
        ]

    # Choose phrase grid: 16-bar for full club arrangements (>=64 bars), 8-bar for medium (>=24),
    # and compact 2/4-bar boundaries for short synthetic clips.
    if n_bars >= 64:
        phrase_bars = 16
    elif n_bars >= 24:
        phrase_bars = 8
    elif n_bars >= 8:
        phrase_bars = 2
    else:
        phrase_bars = 1

    def _make_cue(name: str, bar_idx: int) -> DJHotCue:
        clamped = max(0, min(n_bars - 1, int(bar_idx)))
        pos_ms = max(0, round(float(downbeats_sec[clamped]) * 1000.0))
        return DJHotCue(
            name=name,
            position_ms=pos_ms,
            bar_index=clamped,
            color_hex=HOTCUE_COLORS[name],
        )

    cues: list[DJHotCue] = [_make_cue("Intro", 0)]
    if n_bars < 3:
        return cues

    # Estimate bar energy profile cleanly
    rms = np.asarray(bar_rms, dtype=np.float64)
    if rms.size != n_bars:
        rms = np.ones(n_bars, dtype=np.float64)

    # Drop 1: highest-energy onset window in first half (bars [phrase_bars .. 55%])
    d1_min = min(n_bars - 1, max(1, phrase_bars if n_bars >= phrase_bars * 2 else 1))
    d1_max = max(d1_min, min(n_bars - 1, int(n_bars * 0.50)))
    best_d1 = d1_min + int(np.argmax(rms[d1_min : d1_max + 1])) if d1_max > d1_min else d1_min
    drop1_bar = _snap_bar_index(best_d1, phrase_bars=phrase_bars, min_bar=1, max_bar=d1_max)
    if drop1_bar > cues[-1].bar_index:
        cues.append(_make_cue("Drop 1", drop1_bar))

    # Breakdown: lowest-energy trough in middle section
    if n_bars >= 5:
        brk_min = min(n_bars - 1, cues[-1].bar_index + max(1, phrase_bars // 2))
        brk_max = max(brk_min, min(n_bars - 2, int(n_bars * 0.72)))
        if brk_min <= brk_max and brk_min > cues[-1].bar_index:
            raw_brk = brk_min + int(np.argmin(rms[brk_min : brk_max + 1]))
            brk_bar = _snap_bar_index(
                raw_brk,
                phrase_bars=phrase_bars,
                min_bar=cues[-1].bar_index + 1,
                max_bar=brk_max,
            )
            if brk_bar > cues[-1].bar_index:
                cues.append(_make_cue("Breakdown", brk_bar))

    # Drop 2: post-breakdown high-energy surge
    if n_bars >= 7:
        d2_min = min(n_bars - 1, cues[-1].bar_index + max(1, phrase_bars // 2))
        d2_max = max(d2_min, min(n_bars - 2, int(n_bars * 0.88)))
        if d2_min <= d2_max and d2_min > cues[-1].bar_index:
            raw_d2 = d2_min + int(np.argmax(rms[d2_min : d2_max + 1]))
            d2_bar = _snap_bar_index(
                raw_d2,
                phrase_bars=phrase_bars,
                min_bar=cues[-1].bar_index + 1,
                max_bar=d2_max,
            )
            if d2_bar > cues[-1].bar_index:
                cues.append(_make_cue("Drop 2", d2_bar))

    # Outro: tail phrase boundary near the end of the track
    if n_bars >= 4:
        raw_outro = max(cues[-1].bar_index + 1, n_bars - max(1, phrase_bars))
        outro_bar = _snap_bar_index(
            raw_outro,
            phrase_bars=phrase_bars,
            min_bar=cues[-1].bar_index + 1,
            max_bar=n_bars - 1,
        )
        if outro_bar > cues[-1].bar_index and outro_bar < n_bars:
            cues.append(_make_cue("Outro", outro_bar))

    # Guarantee strictly increasing position_ms and max 5 cues
    deduped: list[DJHotCue] = []
    for cue in cues[:5]:
        if not deduped or (
            cue.position_ms > deduped[-1].position_ms and cue.bar_index > deduped[-1].bar_index
        ):
            deduped.append(cue)
    return deduped


def extract_beatgrid_and_hotcues(
    audio_path: Path,
    *,
    use_beat_this: bool = True,
    fallback_bpm: float | None = None,
    beats_per_bar: int = 4,
    beat_this_runner: Callable[[Path], tuple[list[float], list[float]] | None] | None = None,
) -> BeatgridHotcueAnalysis:
    """Analyze beatgrid & phrase boundaries using `Beat This!` or deterministic librosa fallback."""
    stereo, sample_rate = load_stereo_audio(audio_path)
    mono = to_mono(stereo)
    duration_sec = float(mono.shape[0]) / float(sample_rate) if sample_rate > 0 else 0.0

    beats_sec: list[float] = []
    downbeats_raw: list[float] = []
    engine = "librosa_onset_fallback"

    if use_beat_this:
        runner = beat_this_runner if beat_this_runner is not None else _try_beat_this_inference
        bt_res = runner(audio_path)
        if bt_res is not None:
            beats_sec, downbeats_raw = bt_res
            engine = "beat_this"

    if engine == "beat_this" and len(beats_sec) >= 2:
        diffs = np.diff(np.asarray(beats_sec, dtype=np.float64))
        valid_diffs = diffs[diffs > 0.15]
        if valid_diffs.size > 0:
            bpm = round(float(60.0 / np.median(valid_diffs)), 2)
        else:
            bpm = float(fallback_bpm or 132.0)
        downbeat_sec = float(downbeats_raw[0]) if downbeats_raw else float(beats_sec[0])
    else:
        rhythm = estimate_rhythm_and_grid(mono, sample_rate)
        bpm = round(float(rhythm.bpm if rhythm.bpm > 0 else (fallback_bpm or 132.0)), 2)
        beats_sec = list(rhythm.beat_grid_sec)
        downbeat_sec = float(rhythm.downbeat_sec)
        downbeats_raw = [
            beats_sec[idx] for idx in range(0, len(beats_sec), max(1, int(beats_per_bar)))
        ]
        engine = "librosa_onset_fallback"

    downbeats_sec = _build_regular_downbeats(
        beats_sec=beats_sec,
        downbeats_sec=downbeats_raw,
        duration_sec=max(0.1, duration_sec),
        bpm=bpm,
        beats_per_bar=beats_per_bar,
    )
    bar_rms = _compute_bar_rms_curve(mono, sample_rate, downbeats_sec)
    hotcues = build_structural_hotcues(downbeats_sec, bar_rms)

    return BeatgridHotcueAnalysis(
        bpm=bpm,
        downbeat_sec=round(float(downbeat_sec), 4),
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        hotcues=hotcues,
        engine=engine,
    )
