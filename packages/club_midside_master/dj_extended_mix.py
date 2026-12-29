"""Beat-locked DJ Extended Club Mix builder (16-bar DJ Intro & 16-bar DJ Outro + Serato hotcues).

Eliminates the #1 DJ-booth AI giveaway (tracks starting cold on bar 1 with vocals/melody and
ending abruptly). Constructs beat-grid-aligned percussion/bass mix-in and mix-out sections
using separated `drums`/`bass` stems when available or a clean filtered 2-bus groove pocket
fallback, and returns 5 exact beat-snapped `DJHotCue` markers.

Uses exclusively `numpy`, `scipy`, and `soundfile` — NEVER `pedalboard`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.mcp_dsp_analyzer import load_stereo_audio
from packages.mcp_dsp_analyzer.beatgrid_cues import HOTCUE_COLORS, DJHotCue


@dataclass(frozen=True)
class DJExtendedMixResult:
    """Outputs and exact beat-locked hotcues produced by `build_dj_extended_club_mix()`."""

    output_path: Path
    sample_rate: int
    bpm: float
    intro_bars: int
    outro_bars: int
    intro_sec: float
    outro_sec: float
    total_duration_sec: float
    used_stems: bool
    hotcues: tuple[DJHotCue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "sample_rate": int(self.sample_rate),
            "bpm": round(self.bpm, 2),
            "intro_bars": int(self.intro_bars),
            "outro_bars": int(self.outro_bars),
            "intro_sec": round(self.intro_sec, 3),
            "outro_sec": round(self.outro_sec, 3),
            "total_duration_sec": round(self.total_duration_sec, 3),
            "used_stems": bool(self.used_stems),
            "hotcues": [cue.to_dict() for cue in self.hotcues],
        }


def _ensure_stereo(audio: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(audio, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    return np.ascontiguousarray(arr[:, :2], dtype=np.float64)


def _safe_butter_apply(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    cutoff_hz: float | tuple[float, float],
    btype: str,
) -> NDArray[np.float64]:
    nyquist = 0.5 * float(sample_rate)
    if stereo.shape[0] <= 64 or nyquist <= 120.0:
        return stereo.copy()
    if isinstance(cutoff_hz, tuple):
        lo = max(0.002, min(0.90, cutoff_hz[0] / nyquist))
        hi = max(lo + 0.01, min(0.96, cutoff_hz[1] / nyquist))
        wn: Any = [lo, hi]
    else:
        wn = max(0.002, min(0.95, float(cutoff_hz) / nyquist))
    sos = np.asarray(signal.butter(2, wn, btype=btype, output="sos"), dtype=np.float64)
    left = np.asarray(signal.sosfiltfilt(sos, stereo[:, 0]), dtype=np.float64)
    right = np.asarray(signal.sosfiltfilt(sos, stereo[:, 1]), dtype=np.float64)
    return np.column_stack([left, right])


def _select_best_groove_window(
    stereo: NDArray[np.float64],
    *,
    bar_samples: int,
    downbeat_samples: int,
    loop_bars: int,
) -> tuple[int, int]:
    """Select the highest-energy bar-aligned groove window of length `loop_bars * bar_samples`."""
    n_samples = stereo.shape[0]
    win_len = min(n_samples, max(bar_samples, loop_bars * bar_samples))
    if n_samples <= win_len:
        return 0, n_samples

    start_offset = max(0, min(downbeat_samples, max(0, n_samples - win_len)))
    best_start = start_offset
    best_energy = -1.0
    energized_threshold = 10.0 ** (-38.0 / 10.0)  # RMS > -38 dBFS
    step = max(1, bar_samples)
    for pos in range(start_offset, n_samples - win_len + 1, step):
        seg = stereo[pos : pos + win_len]
        energy = float(np.mean(np.square(seg)))
        if energy < energized_threshold and best_energy >= energized_threshold:
            continue
        if energy > best_energy:
            best_energy = energy
            best_start = pos
    return best_start, best_start + win_len


def _tile_with_crossfade(
    loop_seg: NDArray[np.float64],
    target_samples: int,
    sample_rate: int,
) -> NDArray[np.float64]:
    """Tile `loop_seg` seamlessly to `target_samples` using 12 ms equal-power crossfades."""
    seg = _ensure_stereo(loop_seg)
    seg_len = seg.shape[0]
    if target_samples <= 0 or seg_len == 0:
        return np.zeros((max(0, target_samples), 2), dtype=np.float64)
    if seg_len >= target_samples:
        return seg[:target_samples].copy()

    fade = min(round(0.012 * float(sample_rate)), seg_len // 6)
    out = np.zeros((target_samples, 2), dtype=np.float64)
    pos = 0
    first = True
    while pos < target_samples:
        if not first and fade > 1 and pos >= fade:
            take = min(seg_len, target_samples - pos + fade)
            chunk = seg[:take].copy()
            if take > fade:
                t = np.linspace(0.0, 1.0, fade, dtype=np.float64)
                fade_in = np.sin(0.5 * np.pi * t)[:, np.newaxis]
                fade_out = np.cos(0.5 * np.pi * t)[:, np.newaxis]
                overlap_start = pos - fade
                out[overlap_start:pos] = out[overlap_start:pos] * fade_out + chunk[:fade] * fade_in
                rem = min(chunk.shape[0] - fade, target_samples - pos)
                if rem > 0:
                    out[pos : pos + rem] = chunk[fade : fade + rem]
                pos += rem
                continue
        take = min(seg_len, target_samples - pos)
        out[pos : pos + take] = seg[:take]
        pos += take
        first = False
    return out


def _crossfade_concat(
    parts: list[NDArray[np.float64]],
    sample_rate: int,
) -> NDArray[np.float64]:
    """Concatenate audio sections with 15 ms equal-power boundary crossfades."""
    non_empty = [_ensure_stereo(p) for p in parts if p.shape[0] > 0]
    if not non_empty:
        return np.zeros((0, 2), dtype=np.float64)
    result = non_empty[0].copy()
    fade_target = max(2, round(0.015 * float(sample_rate)))
    for nxt in non_empty[1:]:
        fade = min(fade_target, result.shape[0] // 4, nxt.shape[0] // 4)
        if fade > 1:
            t = np.linspace(0.0, 1.0, fade, dtype=np.float64)
            fade_in = np.sin(0.5 * np.pi * t)[:, np.newaxis]
            fade_out = np.cos(0.5 * np.pi * t)[:, np.newaxis]
            blended = result[-fade:] * fade_out + nxt[:fade] * fade_in
            result = np.vstack([result[:-fade], blended, nxt[fade:]])
        else:
            result = np.vstack([result, nxt])
    return result


def build_dj_extended_club_mix(
    main_mix_path: Path,
    output_path: Path,
    *,
    bpm: float,
    downbeat_sec: float = 0.0,
    stem_paths: Mapping[str, Path] | None = None,
    intro_bars: int = 16,
    outro_bars: int = 16,
) -> DJExtendedMixResult:
    """Wrap `main_mix_path` with beat-locked DJ intro & outro and exact Serato hotcues."""
    main_stereo, sr = load_stereo_audio(main_mix_path)
    main = _ensure_stereo(main_stereo)
    if main.shape[0] == 0:
        raise ValueError(f"Empty audio file: {main_mix_path}")

    clamped_bpm = max(85.0, min(185.0, float(bpm) if bpm > 0.0 else 132.0))
    bar_sec = 4.0 * (60.0 / clamped_bpm)
    bar_samples = max(256, round(bar_sec * float(sr)))
    total_main_bars = max(1, round(main.shape[0] / float(bar_samples)))

    req_intro = max(2, min(32, int(intro_bars)))
    req_outro = max(2, min(32, int(outro_bars)))
    if total_main_bars < 4:
        eff_intro_bars = min(req_intro, max(2, total_main_bars))
        eff_outro_bars = min(req_outro, max(2, total_main_bars))
    else:
        eff_intro_bars = req_intro
        eff_outro_bars = req_outro

    intro_samples = eff_intro_bars * bar_samples
    outro_samples = eff_outro_bars * bar_samples
    downbeat_samples = max(0, round(max(0.0, float(downbeat_sec)) * float(sr)))
    loop_bars = min(4, max(1, total_main_bars))

    # Load optional separated drums & bass stems for authentic DJ intro/outro construction
    drums_stem: NDArray[np.float64] | None = None
    bass_stem: NDArray[np.float64] | None = None
    used_stems = False
    if stem_paths is not None:
        drums_path = stem_paths.get("drums")
        if drums_path is not None and Path(drums_path).is_file():
            d_arr, d_sr = load_stereo_audio(Path(drums_path))
            if int(d_sr) == sr and d_arr.shape[0] >= bar_samples // 2:
                drums_stem = _ensure_stereo(d_arr)
                used_stems = True
        bass_path = stem_paths.get("bass")
        if used_stems and bass_path is not None and Path(bass_path).is_file():
            b_arr, b_sr = load_stereo_audio(Path(bass_path))
            if int(b_sr) == sr and b_arr.shape[0] >= bar_samples // 2:
                bass_stem = _ensure_stereo(b_arr)

    if used_stems and drums_stem is not None:
        w_start, w_end = _select_best_groove_window(
            drums_stem,
            bar_samples=bar_samples,
            downbeat_samples=downbeat_samples,
            loop_bars=loop_bars,
        )
        drum_loop = drums_stem[w_start:w_end]
        intro_drums = _tile_with_crossfade(drum_loop, intro_samples, sr)
        outro_drums = _tile_with_crossfade(drum_loop, outro_samples, sr)

        intro_mix = intro_drums.copy()
        outro_mix = outro_drums.copy()
        if bass_stem is not None and bass_stem.shape[0] > w_start:
            b_end = min(w_end, bass_stem.shape[0])
            bass_loop = bass_stem[w_start:b_end]
            intro_bass = _tile_with_crossfade(bass_loop, intro_samples, sr)
            outro_bass = _tile_with_crossfade(bass_loop, outro_samples, sr)
            # First half of intro = pure drums; second half = drums + smooth filtered bass entry
            half_intro = intro_samples // 2
            bass_env = np.zeros(intro_samples, dtype=np.float64)
            if intro_samples > half_intro:
                bass_env[half_intro:] = np.linspace(0.0, 0.92, intro_samples - half_intro)
            intro_bass_warm = _safe_butter_apply(intro_bass, sr, cutoff_hz=320.0, btype="lowpass")
            intro_mix = intro_drums + intro_bass_warm * bass_env[:, np.newaxis]

            # First half of outro = drums + bass; second half = stripped drums
            half_outro = outro_samples // 2
            outro_bass_env = np.zeros(outro_samples, dtype=np.float64)
            if half_outro > 0:
                outro_bass_env[:half_outro] = np.linspace(0.92, 0.0, half_outro)
            outro_mix = outro_drums + outro_bass * outro_bass_env[:, np.newaxis]

        # Subtle final 1-bar HPF DJ lift entering Drop 1
        lift_len = min(bar_samples, intro_samples // 2)
        if lift_len > 64:
            tail = intro_mix[-lift_len:]
            tail_hp = _safe_butter_apply(tail, sr, cutoff_hz=180.0, btype="highpass")
            blend = np.linspace(0.0, 0.65, lift_len, dtype=np.float64)[:, np.newaxis]
            intro_mix[-lift_len:] = tail * (1.0 - blend) + tail_hp * blend
    else:
        # 2-bus fallback: scoop center vocal band (350-3200 Hz) & sweep LPF smoothly for DJ mix-in
        w_start, w_end = _select_best_groove_window(
            main,
            bar_samples=bar_samples,
            downbeat_samples=downbeat_samples,
            loop_bars=loop_bars,
        )
        pocket = main[w_start:w_end]
        # Reduce center vocal band in DJ intro/outro loops so vocals never clash on bar 1
        mid_p = 0.5 * (pocket[:, 0] + pocket[:, 1])
        side_p = 0.5 * (pocket[:, 0] - pocket[:, 1])
        vocal_mid = _safe_butter_apply(
            np.column_stack([mid_p, mid_p]), sr, cutoff_hz=(350.0, 3200.0), btype="bandpass"
        )[:, 0]
        scooped_mid = mid_p - 0.60 * vocal_mid
        pocket_clean = np.column_stack([scooped_mid + side_p, scooped_mid - side_p])

        intro_raw = _tile_with_crossfade(pocket_clean, intro_samples, sr)
        intro_lp = _safe_butter_apply(intro_raw, sr, cutoff_hz=900.0, btype="lowpass")
        open_ramp = np.linspace(0.15, 0.95, intro_samples, dtype=np.float64)[:, np.newaxis]
        intro_mix = intro_lp * (1.0 - open_ramp) + intro_raw * open_ramp

        outro_raw = _tile_with_crossfade(pocket_clean, outro_samples, sr)
        outro_lp = _safe_butter_apply(outro_raw, sr, cutoff_hz=850.0, btype="lowpass")
        close_ramp = np.linspace(0.95, 0.15, outro_samples, dtype=np.float64)[:, np.newaxis]
        outro_mix = outro_lp * (1.0 - close_ramp) + outro_raw * close_ramp

    # Smooth 2-bar tail fade on DJ outro
    fade_out_len = min(2 * bar_samples, outro_samples // 2)
    if fade_out_len > 16:
        fade_curve = np.linspace(1.0, 0.0, fade_out_len, dtype=np.float64)[:, np.newaxis]
        outro_mix[-fade_out_len:] = outro_mix[-fade_out_len:] * fade_curve

    extended = _crossfade_concat([intro_mix, main, outro_mix], sr)

    # Safe -1.5 dBFS headroom normalization for downstream master_for_club()
    peak = float(np.max(np.abs(extended))) if extended.size else 0.0
    ceiling = 10.0 ** (-1.5 / 20.0)
    if peak > ceiling and peak > 1e-12:
        extended = extended * (ceiling / peak)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), extended, sr, subtype="PCM_24", format="WAV")

    intro_sec = round(intro_samples / float(sr), 3)
    main_sec = main.shape[0] / float(sr)
    outro_sec = round(outro_samples / float(sr), 3)
    total_sec = round(extended.shape[0] / float(sr), 3)

    # Exact bar-locked Serato DJ hotcues
    mid_main_bars = max(1, total_main_bars // 2)
    drop2_main_bars = max(mid_main_bars + 1, round(total_main_bars * 0.75))
    breakdown_sec = min(intro_sec + main_sec - bar_sec, intro_sec + mid_main_bars * bar_sec)
    drop2_sec = min(intro_sec + main_sec - 0.5 * bar_sec, intro_sec + drop2_main_bars * bar_sec)
    outro_start_sec = round(intro_sec + main_sec, 3)

    hotcues = (
        DJHotCue(name="Intro", position_ms=0, bar_index=0, color_hex=HOTCUE_COLORS["Intro"]),
        DJHotCue(
            name="Drop 1",
            position_ms=round(intro_sec * 1000.0),
            bar_index=eff_intro_bars,
            color_hex=HOTCUE_COLORS["Drop 1"],
        ),
        DJHotCue(
            name="Breakdown",
            position_ms=max(round(intro_sec * 1000.0) + 100, round(breakdown_sec * 1000.0)),
            bar_index=eff_intro_bars + mid_main_bars,
            color_hex=HOTCUE_COLORS["Breakdown"],
        ),
        DJHotCue(
            name="Drop 2",
            position_ms=max(round(breakdown_sec * 1000.0) + 100, round(drop2_sec * 1000.0)),
            bar_index=eff_intro_bars + drop2_main_bars,
            color_hex=HOTCUE_COLORS["Drop 2"],
        ),
        DJHotCue(
            name="Outro",
            position_ms=round(outro_start_sec * 1000.0),
            bar_index=eff_intro_bars + total_main_bars,
            color_hex=HOTCUE_COLORS["Outro"],
        ),
    )

    return DJExtendedMixResult(
        output_path=output_path,
        sample_rate=sr,
        bpm=round(clamped_bpm, 2),
        intro_bars=eff_intro_bars,
        outro_bars=eff_outro_bars,
        intro_sec=intro_sec,
        outro_sec=outro_sec,
        total_duration_sec=total_sec,
        used_stems=used_stems,
        hotcues=hotcues,
    )
