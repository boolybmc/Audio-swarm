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
    phrase_sweeps_applied: bool = False
    pre_drop_fakeout_applied: bool = False
    edge_silence_trimmed_sec: float = 0.0
    progressive_arrangement_applied: bool = False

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
            "phrase_sweeps_applied": bool(self.phrase_sweeps_applied),
            "pre_drop_fakeout_applied": bool(self.pre_drop_fakeout_applied),
            "edge_silence_trimmed_sec": round(self.edge_silence_trimmed_sec, 3),
            "progressive_arrangement_applied": bool(self.progressive_arrangement_applied),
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


def _apply_dj_hpf_lift(
    seg: NDArray[np.float64],
    sample_rate: int,
    *,
    max_wet: float = 0.72,
    cutoff_hz: float = 260.0,
) -> NDArray[np.float64]:
    """Apply a smooth cosine-shaped pre-drop HPF tension lift with zero transient clicks."""
    data = _ensure_stereo(seg)
    n = data.shape[0]
    if n <= 64 or sample_rate <= 0:
        return data.copy()
    hp = _safe_butter_apply(data, sample_rate, cutoff_hz=cutoff_hz, btype="highpass")
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    wet = (max(0.0, min(1.0, float(max_wet))) * (0.5 * (1.0 - np.cos(np.pi * t))))[:, np.newaxis]
    return np.ascontiguousarray(data * (1.0 - wet) + hp * wet)


def _apply_dj_outro_lpf_taper(
    seg: NDArray[np.float64],
    sample_rate: int,
    *,
    max_wet: float = 0.55,
    cutoff_hz: float = 2400.0,
) -> NDArray[np.float64]:
    """Apply a smooth quadratic-shaped outro LPF taper for effortless deck-to-deck blending."""
    data = _ensure_stereo(seg)
    n = data.shape[0]
    if n <= 64 or sample_rate <= 0:
        return data.copy()
    lp = _safe_butter_apply(data, sample_rate, cutoff_hz=cutoff_hz, btype="lowpass")
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    wet = (max(0.0, min(1.0, float(max_wet))) * (t * t))[:, np.newaxis]
    return np.ascontiguousarray(data * (1.0 - wet) + lp * wet)


def apply_pre_drop_sub_fakeout(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    drop_sample_idx: int,
    bpm: float = 132.0,
    carve_beats: float = 2.0,
    cutoff_hz: float = 135.0,
    depth_db: float = 11.0,
) -> tuple[NDArray[np.float64], bool]:
    """Carve <135 Hz sub energy for 2 beats before a drop downbeat, leaving vocals/hats intact."""
    data = _ensure_stereo(stereo)
    n = data.shape[0]
    clamped_bpm = max(85.0, min(185.0, float(bpm) if bpm > 0.0 else 132.0))
    clamped_beats = max(0.5, min(4.0, float(carve_beats)))
    clamped_depth = max(0.0, min(18.0, float(depth_db)))
    if sample_rate <= 0 or n <= 128 or clamped_depth <= 0.0:
        return data.copy(), False

    carve_len = round(clamped_beats * (60.0 / clamped_bpm) * float(sample_rate))
    end = int(drop_sample_idx)
    start = end - carve_len
    if carve_len < 64 or start < 0 or end > n:
        return data.copy(), False

    pad = min(carve_len, round(0.15 * float(sample_rate)))
    pad_start = max(0, start - pad)
    pad_end = min(n, end + pad)
    low_pad = _safe_butter_apply(
        data[pad_start:pad_end], sample_rate, cutoff_hz=cutoff_hz, btype="lowpass"
    )
    low = low_pad[start - pad_start : end - pad_start]
    if float(np.sqrt(np.mean(np.square(low)))) <= 1e-4:
        return data.copy(), False

    release_len = min(max(8, round(0.008 * float(sample_rate))), max(8, carve_len // 4))
    attack_len = max(1, carve_len - release_len)
    env = np.zeros(carve_len, dtype=np.float64)
    env[:attack_len] = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, attack_len)))
    env[attack_len:] = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, release_len)))

    gain = np.power(10.0, (-clamped_depth * env) / 20.0)[:, np.newaxis]
    out = data.copy()
    out[start:end] = (data[start:end] - low) + low * gain
    return np.ascontiguousarray(out), True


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


def _trim_main_edge_silence(
    main: NDArray[np.float64],
    *,
    sample_rate: int,
    bar_samples: int,
    threshold_dbfs: float = -42.0,
    min_silence_sec: float = 0.25,
) -> tuple[NDArray[np.float64], float]:
    """Trim >0.25s leading/trailing dead silence (< -42 dBFS) on beat boundaries."""
    data = _ensure_stereo(main)
    n = data.shape[0]
    if sample_rate <= 0 or n <= bar_samples:
        return data, 0.0

    frame_len = max(64, round(0.05 * float(sample_rate)))
    n_frames = n // frame_len
    if n_frames <= 0:
        return data, 0.0

    framed = data[: n_frames * frame_len].reshape(n_frames, frame_len, 2)
    frame_rms = np.sqrt(np.mean(np.square(framed), axis=(1, 2)) + 1e-18)
    abs_threshold_rms = 10.0 ** (float(threshold_dbfs) / 20.0)
    # Wave 34/37: Keep leading trim strictly on the absolute silence floor (-42 dBFS) so soft
    # melodic intros are NEVER clipped, while using a body-relative (-20 dB below P80 body RMS)
    # threshold strictly for trailing dead-air / low-level neural tape hiss (-30..-40 dBFS).
    body_p80_rms = float(np.percentile(frame_rms, 80)) if frame_rms.size else 0.0
    rel_threshold_rms = body_p80_rms * (10.0 ** (-20.0 / 20.0))
    trail_threshold_rms = max(abs_threshold_rms, rel_threshold_rms)
    lead_active = np.flatnonzero(frame_rms >= abs_threshold_rms)
    trail_active = np.flatnonzero(frame_rms >= trail_threshold_rms)
    if lead_active.size == 0 or trail_active.size == 0:
        return data, 0.0

    beat_samples = max(64, bar_samples // 4)
    min_silence_samples = round(max(0.05, float(min_silence_sec)) * float(sample_rate))

    first_sample = int(lead_active[0]) * frame_len
    if first_sample > min_silence_samples:
        pre_roll = round(0.02 * float(sample_rate))
        trim_start = (max(0, first_sample - pre_roll) // beat_samples) * beat_samples
    else:
        trim_start = 0

    last_sample = min(n, (int(trail_active[-1]) + 1) * frame_len)
    rem = data[n_frames * frame_len :]
    if rem.shape[0] > 0 and float(np.sqrt(np.mean(np.square(rem)) + 1e-18)) >= trail_threshold_rms:
        last_sample = n

    trail_silence = n - last_sample
    if trail_silence > min_silence_samples:
        tail_pad = round(0.12 * float(sample_rate))
        raw_len = max(beat_samples, (last_sample + tail_pad) - trim_start)
        snapped_beats = int(np.ceil(raw_len / float(beat_samples)))
        trim_end = min(n, trim_start + snapped_beats * beat_samples)
    else:
        trim_end = n

    min_keep = min(n, max(bar_samples, 2 * bar_samples))
    if (trim_end - trim_start) < min_keep or (trim_start == 0 and trim_end == n):
        return data, 0.0

    trimmed_sec = round((n - (trim_end - trim_start)) / float(sample_rate), 3)
    return np.ascontiguousarray(data[trim_start:trim_end]), trimmed_sec


def apply_musical_ending_polish(
    stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    bpm: float = 132.0,
) -> tuple[NDArray[np.float64], bool]:
    """Smooth abrupt neural cliff-endings with a cosine fade-out + dotted-8th stereo dub tail.

    Leaves tracks that already faded out naturally completely untouched (`applied=False`).
    """
    data = _ensure_stereo(stereo)
    n = data.shape[0]
    nyquist = 0.5 * float(sample_rate)
    if sample_rate <= 0 or n < int(sample_rate * 2.5) or nyquist <= 4000.0:
        return data, False

    # Measure track P80 RMS over 50 ms frames
    f_len = max(64, round(0.05 * float(sample_rate)))
    n_f = n // f_len
    if n_f < 10:
        return data, False
    f_rms = np.sqrt(
        np.mean(np.square(data[: n_f * f_len].reshape(n_f, f_len, 2)), axis=(1, 2)) + 1e-18
    )
    body_p80 = float(np.percentile(f_rms, 80))
    if body_p80 <= 1e-5:
        return data, False
    # Detect EITHER a loud EOF (>=20% body RMS in final 150 ms) OR a sharp vertical cliff-stop
    # (>=40% single-frame drop inside final 0.60s, e.g. mid-word cut before beat-snapped pad).
    # Smooth natural fade-outs have gentle frame-to-frame decay and stay 100% untouched.
    end_frames = max(1, min(f_rms.size, 3))
    loud_eof = float(np.mean(f_rms[-end_frames:])) >= body_p80 * 0.20
    scan_frames = max(2, min(f_rms.size, round(0.60 / 0.05)))
    tail_slice = f_rms[-scan_frames:]
    max_cliff_drop = (
        float(np.max(tail_slice[:-1] - tail_slice[1:])) if tail_slice.size >= 2 else 0.0
    )
    if not loud_eof and max_cliff_drop < body_p80 * 0.40:
        return data, False

    beat_sec = 60.0 / max(85.0, min(185.0, float(bpm)))
    dotted_8th = max(256, round(0.75 * beat_sec * float(sample_rate)))
    fade_len = min(
        n // 4,
        max(round(0.75 * float(sample_rate)), round(2.0 * beat_sec * float(sample_rate))),
    )
    capture_len = min(fade_len, max(512, round(1.25 * beat_sec * float(sample_rate))))

    # Capture final phrase before fade-out for warm dub-echo ring-out (380-3400 Hz)
    raw_cap = data[n - capture_len : n].copy()
    cap_edge = min(round(0.03 * float(sample_rate)), capture_len // 4)
    if cap_edge > 4:
        raw_cap[:cap_edge] *= np.linspace(0.0, 1.0, cap_edge)[:, np.newaxis]
        raw_cap[-cap_edge:] *= np.linspace(1.0, 0.0, cap_edge)[:, np.newaxis]
    b_lo = max(0.01, min(0.80, 380.0 / nyquist))
    b_hi = max(b_lo + 0.02, min(0.92, 3400.0 / nyquist))
    sos_dub = np.asarray(
        signal.butter(2, [b_lo, b_hi], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    dub_l = np.asarray(signal.sosfiltfilt(sos_dub, raw_cap[:, 0]), dtype=np.float64)
    dub_r = np.asarray(signal.sosfiltfilt(sos_dub, raw_cap[:, 1]), dtype=np.float64)
    dub_mono = 0.5 * (dub_l + dub_r)

    # Apply smooth half-cosine fade-out on the original ending
    ring_pad = min(int(sample_rate * 2.2), dotted_8th * 3)
    out = np.zeros((n + ring_pad, 2), dtype=np.float64)
    out[:n] = data
    t_fade = np.linspace(0.0, float(np.pi) * 0.5, fade_len, dtype=np.float64)
    fade_curve = np.square(np.cos(t_fade))
    out[n - fade_len : n] *= fade_curve[:, np.newaxis]

    # Add 2 subtle stereo dub-echo taps decaying smoothly into silence
    for tap_idx, gain, pan_l, pan_r in ((1, 0.28, 0.78, 0.35), (2, 0.13, 0.35, 0.78)):
        dst = (n - capture_len) + tap_idx * dotted_8th
        dst = max(n - fade_len // 2, dst)
        avail = min(capture_len, out.shape[0] - dst)
        if avail > 64:
            seg = dub_mono[:avail] * gain
            out[dst : dst + avail, 0] += seg * pan_l
            out[dst : dst + avail, 1] += seg * pan_r

    # Final 180 ms smooth cosine fade to guarantee pure zero-crossing at EOF
    eof_f = min(round(0.18 * float(sample_rate)), out.shape[0] // 6)
    if eof_f > 4:
        eof_curve = np.square(np.cos(np.linspace(0.0, float(np.pi) * 0.5, eof_f)))
        out[-eof_f:] *= eof_curve[:, np.newaxis]
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out *= 0.96 / peak
    return np.ascontiguousarray(out), True


def _overlap_concat(
    intro_mix: NDArray[np.float64],
    main: NDArray[np.float64],
    outro_mix: NDArray[np.float64],
    sample_rate: int,
    overlap_samples: int,
) -> tuple[NDArray[np.float64], int, int]:
    """Blend intro -> main -> outro using bar-aligned equal-power overlaps (zero hard cuts)."""
    intro = _ensure_stereo(intro_mix)
    body = _ensure_stereo(main)
    outro = _ensure_stereo(outro_mix)

    min_fade = max(2, round(0.015 * float(sample_rate)))
    max_body_half = max(min_fade, body.shape[0] // 3)
    intro_ov = min(
        max(min_fade, int(overlap_samples)),
        intro.shape[0] // 2,
        max_body_half,
    )
    outro_ov = min(
        max(min_fade, int(overlap_samples)),
        outro.shape[0] // 2,
        max_body_half,
    )
    if intro_ov + outro_ov > body.shape[0]:
        half = body.shape[0] // 2
        intro_ov = min(intro_ov, half)
        outro_ov = min(outro_ov, half)

    # 1. Blend intro -> main
    if intro_ov > 1 and intro.shape[0] >= intro_ov and body.shape[0] >= intro_ov:
        t1 = np.linspace(0.0, 1.0, intro_ov, dtype=np.float64)
        in1 = np.sin(0.5 * np.pi * t1)[:, np.newaxis]
        out1 = np.cos(0.5 * np.pi * t1)[:, np.newaxis]
        blend1 = intro[-intro_ov:] * out1 + body[:intro_ov] * in1
        head_body = np.vstack([intro[:-intro_ov], blend1, body[intro_ov:]])
    else:
        intro_ov = 0
        head_body = np.vstack([intro, body])

    # 2. Blend (intro+main) -> outro
    if outro_ov > 1 and head_body.shape[0] >= outro_ov and outro.shape[0] >= outro_ov:
        t2 = np.linspace(0.0, 1.0, outro_ov, dtype=np.float64)
        in2 = np.sin(0.5 * np.pi * t2)[:, np.newaxis]
        out2 = np.cos(0.5 * np.pi * t2)[:, np.newaxis]
        blend2 = head_body[-outro_ov:] * out2 + outro[:outro_ov] * in2
        extended = np.vstack([head_body[:-outro_ov], blend2, outro[outro_ov:]])
    else:
        outro_ov = 0
        extended = np.vstack([head_body, outro])

    return extended, intro_ov, outro_ov


def _compute_intro_energy_ratio(
    main: NDArray[np.float64],
    *,
    bar_samples: int,
) -> float:
    """Compare opening 4-bar RMS of `main` against peak 4-bar RMS across the track."""
    n = main.shape[0]
    win = min(n, max(bar_samples, 4 * bar_samples))
    if win <= 0:
        return 1.0
    opening_rms = float(np.sqrt(np.mean(np.square(main[:win])) + 1e-18))
    peak_rms = opening_rms
    step = max(1, bar_samples)
    for pos in range(0, max(1, n - win + 1), step):
        seg = main[pos : pos + win]
        rms = float(np.sqrt(np.mean(np.square(seg)) + 1e-18))
        if rms > peak_rms:
            peak_rms = rms
    return float(opening_rms / max(peak_rms, 1e-12))


def _snap_to_phrase(bar_idx: int, *, min_bar: int, max_bar: int, phrase: int = 4) -> int:
    snapped = round(bar_idx / float(phrase)) * phrase
    return max(min_bar, min(max_bar, snapped))


def _detect_energy_hotcues(
    main: NDArray[np.float64],
    *,
    sample_rate: int,
    bar_samples: int,
    bar_sec: float,
    main_start_sec: float,
    main_start_bar: int,
    outro_start_sec: float,
    outro_start_bar: int,
) -> tuple[DJHotCue, ...]:
    """Scan bar-by-bar full-band + <160 Hz sub energy to place exact Serato hotcues."""
    n_bars = max(1, main.shape[0] // max(1, bar_samples))
    sub_main = _safe_butter_apply(main, sample_rate, cutoff_hz=160.0, btype="lowpass")

    full_rms = np.zeros(n_bars, dtype=np.float64)
    sub_rms = np.zeros(n_bars, dtype=np.float64)
    for idx in range(n_bars):
        s0 = idx * bar_samples
        s1 = min(main.shape[0], s0 + bar_samples)
        if s1 <= s0:
            continue
        full_rms[idx] = float(np.sqrt(np.mean(np.square(main[s0:s1])) + 1e-18))
        sub_rms[idx] = float(np.sqrt(np.mean(np.square(sub_main[s0:s1])) + 1e-18))

    max_full = max(float(np.max(full_rms)) if full_rms.size else 1.0, 1e-12)
    max_sub = max(float(np.max(sub_rms)) if sub_rms.size else 1.0, 1e-12)
    energy = 0.55 * (full_rms / max_full) + 0.45 * (sub_rms / max_sub)
    peak_e = float(np.max(energy)) if energy.size else 1.0

    # Wave 41: Snap to 8-bar CDJ-3000 phrases when track >= 32 bars (4-bar on shorter edits)
    phrase_bars = 8 if n_bars >= 32 else 4
    # Drop 1: first bar in opening 65% reaching >= 75% peak energy
    d1_limit = max(1, round(0.65 * n_bars))
    d1_candidates = [i for i in range(d1_limit) if energy[i] >= 0.75 * peak_e]
    drop1_bar = d1_candidates[0] if d1_candidates else int(np.argmax(energy[:d1_limit]))
    if n_bars >= 16:
        drop1_bar = _snap_to_phrase(
            drop1_bar, min_bar=0, max_bar=max(0, d1_limit - 1), phrase=phrase_bars
        )

    # Breakdown: lowest-energy bar strictly after Drop 1 and before 85%
    bd_min = min(max(drop1_bar + 1, drop1_bar + max(1, n_bars // 6)), max(1, n_bars - 2))
    bd_max = max(bd_min + 1, min(n_bars - 1, round(0.85 * n_bars)))
    if bd_min < bd_max:
        breakdown_bar = bd_min + int(np.argmin(energy[bd_min:bd_max]))
    else:
        breakdown_bar = min(max(drop1_bar + 1, n_bars // 2), max(1, n_bars - 1))
    if n_bars >= 16:
        breakdown_bar = _snap_to_phrase(
            breakdown_bar,
            min_bar=drop1_bar + 1,
            max_bar=max(drop1_bar + 1, n_bars - 2),
            phrase=phrase_bars,
        )

    # Drop 2: highest-energy bar strictly after Breakdown
    d2_min = min(breakdown_bar + 1, max(1, n_bars - 1))
    if d2_min < n_bars:
        drop2_bar = d2_min + int(np.argmax(energy[d2_min:n_bars]))
    else:
        drop2_bar = breakdown_bar + 1
    if n_bars >= 16 and drop2_bar < n_bars:
        drop2_bar = _snap_to_phrase(
            drop2_bar,
            min_bar=breakdown_bar + 1,
            max_bar=max(breakdown_bar + 1, n_bars - 1),
            phrase=phrase_bars,
        )

    outro_ms = max(400, round(outro_start_sec * 1000.0))
    drop1_ms = max(100, min(outro_ms - 300, round((main_start_sec + drop1_bar * bar_sec) * 1000.0)))
    breakdown_ms = max(
        drop1_ms + 100,
        min(outro_ms - 200, round((main_start_sec + breakdown_bar * bar_sec) * 1000.0)),
    )
    drop2_ms = max(
        breakdown_ms + 100,
        min(outro_ms - 100, round((main_start_sec + drop2_bar * bar_sec) * 1000.0)),
    )

    return (
        DJHotCue(name="Intro", position_ms=0, bar_index=0, color_hex=HOTCUE_COLORS["Intro"]),
        DJHotCue(
            name="Drop 1",
            position_ms=drop1_ms,
            bar_index=max(1, main_start_bar + drop1_bar),
            color_hex=HOTCUE_COLORS["Drop 1"],
        ),
        DJHotCue(
            name="Breakdown",
            position_ms=breakdown_ms,
            bar_index=max(main_start_bar + drop1_bar + 1, main_start_bar + breakdown_bar),
            color_hex=HOTCUE_COLORS["Breakdown"],
        ),
        DJHotCue(
            name="Drop 2",
            position_ms=drop2_ms,
            bar_index=max(main_start_bar + breakdown_bar + 1, main_start_bar + drop2_bar),
            color_hex=HOTCUE_COLORS["Drop 2"],
        ),
        DJHotCue(
            name="Outro",
            position_ms=outro_ms,
            bar_index=max(main_start_bar + drop2_bar + 1, outro_start_bar),
            color_hex=HOTCUE_COLORS["Outro"],
        ),
    )


def _apply_drop2_payoff_lift(
    audio: NDArray[np.float64],
    *,
    sr: int,
    hotcues: tuple[DJHotCue, ...],
    bar_samples: int,
    outro_start_sec: float,
) -> NDArray[np.float64]:
    """Apply Wave 41 Drop 2 Payoff Lift (+0.55 dB, +0.8 dB >6 kHz, +12% Side >500 Hz)."""
    d1_cue = next((c for c in hotcues if c.name == "Drop 1"), None)
    d2_cue = next((c for c in hotcues if c.name == "Drop 2"), None)
    if d1_cue is None or d2_cue is None:
        return audio
    d1_i = round((d1_cue.position_ms / 1000.0) * float(sr))
    d2_i = round((d2_cue.position_ms / 1000.0) * float(sr))
    span = min(bar_samples * 8, max(bar_samples * 2, (audio.shape[0] - d2_i) // 2))
    if not (d1_i + span <= d2_i and d2_i + span <= audio.shape[0] and span > 256):
        return audio
    r1 = float(np.sqrt(np.mean(np.square(audio[d1_i : d1_i + span]))) + 1e-12)
    r2 = float(np.sqrt(np.mean(np.square(audio[d2_i : d2_i + span]))) + 1e-12)
    if r2 > r1 * 1.04:
        return audio
    outro_i = min(audio.shape[0], round(outro_start_sec * float(sr)))
    lift_end = max(d2_i + span, outro_i)
    lift_len = min(audio.shape[0] - d2_i, lift_end - d2_i)
    if lift_len <= 64:
        return audio

    out = audio.copy()
    seg = out[d2_i : d2_i + lift_len]
    w_env = np.ones(lift_len, dtype=np.float64)
    ramp_in = min(round(0.08 * float(sr)), lift_len // 4)
    ramp_out = min(bar_samples * 2, lift_len // 3)
    if ramp_in > 2:
        w_env[:ramp_in] = np.linspace(0.0, 1.0, ramp_in)
    if ramp_out > 2:
        w_env[-ramp_out:] = np.linspace(1.0, 0.0, ramp_out)

    gain_env = 1.0 + w_env * (10.0 ** (0.55 / 20.0) - 1.0)
    lifted = seg * gain_env[:, np.newaxis]

    nyquist = 0.5 * float(sr)
    if nyquist > 7000.0:
        hi_500 = _safe_butter_apply(lifted, sr, cutoff_hz=500.0, btype="highpass")
        lo_500 = lifted - hi_500
        mid_hi = 0.5 * (hi_500[:, 0] + hi_500[:, 1])
        side_hi = 0.5 * (hi_500[:, 0] - hi_500[:, 1]) * (1.0 + 0.12 * w_env)
        lifted = np.column_stack([lo_500[:, 0] + mid_hi + side_hi, lo_500[:, 1] + mid_hi - side_hi])
        air_6k = _safe_butter_apply(lifted, sr, cutoff_hz=6000.0, btype="highpass")
        air_boost = (10.0 ** (0.8 / 20.0) - 1.0) * w_env[:, np.newaxis]
        lifted = lifted + air_6k * air_boost

    # Wave 44 Fix: Local soft-ceiling saturation strictly on the lifted Drop 2 segment
    # so Intro and Drop 1 NEVER suffer a global loudness dip from 1 Drop-2 transient peak!
    local_peak = float(np.max(np.abs(lifted)))
    if local_peak > 0.92:
        thr = 0.92
        span_c = 0.045
        abs_l = np.abs(lifted)
        over = abs_l > thr
        if np.any(over):
            lifted = lifted.copy()
            lifted[over] = np.sign(lifted[over]) * (
                thr + span_c * np.tanh((abs_l[over] - thr) / span_c)
            )
    out[d2_i : d2_i + lift_len] = lifted
    return out


def _trim_overlong_bare_intro(
    main: NDArray[np.float64],
    *,
    sample_rate: int,
    bar_samples: int,
    bar_sec: float,
    hotcues: tuple[Any, ...] | list[Any],
) -> tuple[NDArray[np.float64], int]:
    """Trim redundant leading bars when a neural track opens with >=12 bars of bare drums.

    Preserves a clean 8-bar DJ-mixable intro snapped to 4-bar Beat-1 phrase boundaries with
    a 12 ms cosine fade-in so hooks/bass arrive promptly (~0:14-0:20 like real 2026 club records).
    """
    drop1_cue = next((c for c in hotcues if c.name == "Drop 1"), None)
    if drop1_cue is None or bar_samples <= 0 or sample_rate <= 0:
        return main, 0
    drop1_bar = int(drop1_cue.bar_index)
    if drop1_bar < 12 or main.shape[0] < (drop1_bar + 12) * bar_samples:
        return main, 0

    trim_bars = ((drop1_bar - 8) // 4) * 4
    if trim_bars < 4:
        return main, 0

    trim_samples = trim_bars * bar_samples
    d1_start = drop1_bar * bar_samples
    d1_end = min(main.shape[0], (drop1_bar + 4) * bar_samples)
    if trim_samples >= d1_start or d1_end - d1_start < bar_samples:
        return main, 0

    # Only trim if the leading bars truly lack bass+mid musical/vocal hook energy
    nyq = 0.5 * float(sample_rate)
    if nyq <= 2200.0:
        return main, 0
    sos_hook = signal.butter(
        2, [min(0.85, 140.0 / nyq), min(0.92, 1800.0 / nyq)], btype="bandpass", output="sos"
    )
    intro_mono = 0.5 * (main[:trim_samples, 0] + main[:trim_samples, 1])
    drop_mono = 0.5 * (main[d1_start:d1_end, 0] + main[d1_start:d1_end, 1])
    intro_hook_rms = float(np.sqrt(np.mean(np.square(signal.sosfilt(sos_hook, intro_mono)))))
    drop_hook_rms = float(np.sqrt(np.mean(np.square(signal.sosfilt(sos_hook, drop_mono)))) + 1e-9)
    if (intro_hook_rms / drop_hook_rms) >= 0.62:
        return main, 0

    trimmed = main[trim_samples:].copy()
    fade_n = min(round(0.012 * float(sample_rate)), trimmed.shape[0] // 8)
    if fade_n > 2:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n)))
        trimmed[:fade_n] *= ramp[:, np.newaxis]
    return trimmed, trim_bars


def build_dj_extended_club_mix(
    main_mix_path: Path,
    output_path: Path,
    *,
    bpm: float,
    downbeat_sec: float = 0.0,
    stem_paths: Mapping[str, Path] | None = None,
    intro_bars: int = 16,
    outro_bars: int = 16,
    phrase_filter_sweeps: bool = True,
    pre_drop_sub_fakeout: bool = True,
    progressive_arrangement: bool = True,
    arrangement_mode: str = "extended_16bar_splice",
) -> DJExtendedMixResult:
    """Wrap `main_mix_path` with beat-locked DJ hotcues (natural record or extended splice)."""
    main_stereo, sr = load_stereo_audio(main_mix_path)
    main = _ensure_stereo(main_stereo)
    if main.shape[0] == 0:
        raise ValueError(f"Empty audio file: {main_mix_path}")

    clamped_bpm = max(85.0, min(185.0, float(bpm) if bpm > 0.0 else 132.0))
    bar_sec = 4.0 * (60.0 / clamped_bpm)
    bar_samples = max(256, round(bar_sec * float(sr)))
    # Wave 15b: Trim >0.25s leading/trailing dead silence on beat grid so early-ending neural
    # renders never leave a silent pocket right before transitions.
    main, edge_silence_trimmed_sec = _trim_main_edge_silence(
        main, sample_rate=sr, bar_samples=bar_samples
    )
    total_main_bars = max(1, round(main.shape[0] / float(bar_samples)))

    # Wave 23+44: `natural_record` preserves authentic musical structure, trims redundant >12-bar
    # bare drum intros down to an 8-bar DJ intro, adds exact beat-locked Serato/Rekordbox hotcues,
    # and applies a 1.5-beat pre-drop sub-breath + Drop 2 local lift.
    if str(arrangement_mode or "").strip().lower() == "natural_record":
        total_sec = float(main.shape[0]) / float(sr)
        outro_bars_est = min(8, max(2, total_main_bars // 6))
        outro_start_bar = max(2, total_main_bars - outro_bars_est)
        outro_start_sec = max(bar_sec, total_sec - float(outro_bars_est) * bar_sec)
        hotcues = _detect_energy_hotcues(
            main,
            sample_rate=sr,
            bar_samples=bar_samples,
            bar_sec=bar_sec,
            main_start_sec=0.0,
            main_start_bar=0,
            outro_start_sec=outro_start_sec,
            outro_start_bar=outro_start_bar,
        )
        main, trimmed_intro_bars = _trim_overlong_bare_intro(
            main,
            sample_rate=sr,
            bar_samples=bar_samples,
            bar_sec=bar_sec,
            hotcues=hotcues,
        )
        if trimmed_intro_bars > 0:
            total_main_bars = max(1, round(main.shape[0] / float(bar_samples)))
            total_sec = float(main.shape[0]) / float(sr)
            outro_bars_est = min(8, max(2, total_main_bars // 6))
            outro_start_bar = max(2, total_main_bars - outro_bars_est)
            outro_start_sec = max(bar_sec, total_sec - float(outro_bars_est) * bar_sec)
            hotcues = _detect_energy_hotcues(
                main,
                sample_rate=sr,
                bar_samples=bar_samples,
                bar_sec=bar_sec,
                main_start_sec=0.0,
                main_start_bar=0,
                outro_start_sec=outro_start_sec,
                outro_start_bar=outro_start_bar,
            )
        nat_audio = main.copy()
        fakeout_applied = False
        if pre_drop_sub_fakeout:
            for cue in hotcues:
                if cue.name not in ("Drop 1", "Drop 2"):
                    continue
                d_idx = round((cue.position_ms / 1000.0) * float(sr))
                if d_idx < bar_samples or d_idx + bar_samples > nat_audio.shape[0]:
                    continue
                prev_sub = _safe_butter_apply(
                    nat_audio[d_idx - bar_samples : d_idx], sr, cutoff_hz=160.0, btype="lowpass"
                )
                drop_sub = _safe_butter_apply(
                    nat_audio[d_idx : d_idx + bar_samples], sr, cutoff_hz=160.0, btype="lowpass"
                )
                prev_rms = float(np.sqrt(np.mean(np.square(prev_sub))) + 1e-12)
                drop_rms = float(np.sqrt(np.mean(np.square(drop_sub))) + 1e-12)
                # Only carve subtle sub-breath if the neural build didn't already release sub
                if prev_rms / drop_rms >= 0.72:
                    nat_audio, did_c = apply_pre_drop_sub_fakeout(
                        nat_audio,
                        sr,
                        drop_sample_idx=d_idx,
                        bpm=clamped_bpm,
                        carve_beats=1.5,
                        depth_db=9.5,
                    )
                    if did_c:
                        fakeout_applied = True
        # Wave 41: Drop 2 Payoff Lift (+0.55 dB, +0.8 dB >6 kHz, +12% Side >500 Hz)
        nat_audio = _apply_drop2_payoff_lift(
            nat_audio,
            sr=sr,
            hotcues=hotcues,
            bar_samples=bar_samples,
            outro_start_sec=outro_start_sec,
        )
        # Wave 34: Smooth any abrupt mid-phrase cliff-ending with a musical dub-echo fade-out
        nat_audio, _ = apply_musical_ending_polish(nat_audio, sr, bpm=clamped_bpm)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), nat_audio, sr, subtype="PCM_24", format="WAV")
        return DJExtendedMixResult(
            output_path=output_path,
            sample_rate=sr,
            bpm=round(clamped_bpm, 2),
            intro_bars=0,
            outro_bars=0,
            intro_sec=0.0,
            outro_sec=0.0,
            total_duration_sec=round(float(nat_audio.shape[0]) / float(sr), 3),
            used_stems=False,
            hotcues=hotcues,
            phrase_sweeps_applied=False,
            pre_drop_fakeout_applied=fakeout_applied,
            edge_silence_trimmed_sec=edge_silence_trimmed_sec,
            progressive_arrangement_applied=False,
        )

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
    intro_energy_ratio = _compute_intro_energy_ratio(main, bar_samples=bar_samples)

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
        half_intro = intro_samples // 2

        if intro_energy_ratio < 0.55:
            # Quiet/melodic track opening: pure stripped 2-step drums (140 Hz HPF first half ->
            # full drums second half) so zero bass clashes with opening Rhodes/vocal intro.
            if half_intro > 64:
                hp_drums = _safe_butter_apply(intro_drums, sr, cutoff_hz=140.0, btype="highpass")
                hp_env = np.zeros(intro_samples, dtype=np.float64)
                hp_env[:half_intro] = 1.0
                ramp_len = min(bar_samples, intro_samples - half_intro)
                if ramp_len > 1:
                    hp_env[half_intro : half_intro + ramp_len] = np.linspace(
                        1.0, 0.0, ramp_len, dtype=np.float64
                    )
                intro_mix = hp_drums * hp_env[:, np.newaxis] + intro_drums * (
                    1.0 - hp_env[:, np.newaxis]
                )
            if bass_stem is not None and bass_stem.shape[0] > w_start:
                b_end = min(w_end, bass_stem.shape[0])
                bass_loop = bass_stem[w_start:b_end]
                outro_bass = _tile_with_crossfade(bass_loop, outro_samples, sr)
                half_outro = outro_samples // 2
                outro_bass_env = np.zeros(outro_samples, dtype=np.float64)
                if half_outro > 0:
                    outro_bass_env[:half_outro] = np.linspace(0.92, 0.0, half_outro)
                outro_mix = outro_drums + outro_bass * outro_bass_env[:, np.newaxis]
        else:
            if bass_stem is not None and bass_stem.shape[0] > w_start:
                b_end = min(w_end, bass_stem.shape[0])
                bass_loop = bass_stem[w_start:b_end]
                intro_bass = _tile_with_crossfade(bass_loop, intro_samples, sr)
                outro_bass = _tile_with_crossfade(bass_loop, outro_samples, sr)
                # First half = pure drums; second half = drums + smooth filtered bass entry
                bass_env = np.zeros(intro_samples, dtype=np.float64)
                if intro_samples > half_intro:
                    bass_env[half_intro:] = np.linspace(0.0, 0.92, intro_samples - half_intro)
                intro_bass_warm = _safe_butter_apply(
                    intro_bass, sr, cutoff_hz=320.0, btype="lowpass"
                )
                intro_mix = intro_drums + intro_bass_warm * bass_env[:, np.newaxis]

                # First half of outro = drums + bass; second half = stripped drums
                half_outro = outro_samples // 2
                outro_bass_env = np.zeros(outro_samples, dtype=np.float64)
                if half_outro > 0:
                    outro_bass_env[:half_outro] = np.linspace(0.92, 0.0, half_outro)
                outro_mix = outro_drums + outro_bass * outro_bass_env[:, np.newaxis]
    else:
        # 2-bus fallback: aggressively scoop center vocal band (300-3600 Hz, -14 dB)
        # and sweep 750 Hz LPF smoothly for DJ mix-in/mix-out
        w_start, w_end = _select_best_groove_window(
            main,
            bar_samples=bar_samples,
            downbeat_samples=downbeat_samples,
            loop_bars=loop_bars,
        )
        pocket = main[w_start:w_end]
        mid_p = 0.5 * (pocket[:, 0] + pocket[:, 1])
        side_p = 0.5 * (pocket[:, 0] - pocket[:, 1])
        vocal_mid = _safe_butter_apply(
            np.column_stack([mid_p, mid_p]), sr, cutoff_hz=(300.0, 3600.0), btype="bandpass"
        )[:, 0]
        # -14 dB center vocal band attenuation -> gain ~0.20 (remove 80% of center vocal band)
        scooped_mid = mid_p - 0.80 * vocal_mid
        pocket_clean = np.column_stack([scooped_mid + side_p, scooped_mid - side_p])

        intro_raw = _tile_with_crossfade(pocket_clean, intro_samples, sr)
        intro_lp = _safe_butter_apply(intro_raw, sr, cutoff_hz=750.0, btype="lowpass")
        open_ramp = np.linspace(0.10, 0.95, intro_samples, dtype=np.float64)[:, np.newaxis]
        intro_mix = intro_lp * (1.0 - open_ramp) + intro_raw * open_ramp

        outro_raw = _tile_with_crossfade(pocket_clean, outro_samples, sr)
        outro_lp = _safe_butter_apply(outro_raw, sr, cutoff_hz=750.0, btype="lowpass")
        close_ramp = np.linspace(0.95, 0.10, outro_samples, dtype=np.float64)[:, np.newaxis]
        outro_mix = outro_lp * (1.0 - close_ramp) + outro_raw * close_ramp

    # Wave 41: 4-Stage Progressive 16-Bar Beatport Extended DJ Intro/Outro evolution
    # (Bars 1-4: 1.8 kHz tight kick/hat entry -> Bars 5-8: 4.2 kHz bright hat open + Bar 8
    # 1-beat <150 Hz cue -> Bars 9-12: stereo side opening -> Bars 13-16: full peak drive).
    progressive_applied = False
    if progressive_arrangement:
        half_in = intro_samples // 2
        if eff_intro_bars >= 8 and half_in > 128:
            q1 = intro_samples // 4
            intro_first = intro_mix[:half_in]
            intro_lp_dark = _safe_butter_apply(intro_first, sr, cutoff_hz=1800.0, btype="lowpass")
            intro_lp_mid = _safe_butter_apply(intro_first, sr, cutoff_hz=4200.0, btype="lowpass")
            t_open = np.linspace(0.0, 1.0, half_in, dtype=np.float64)
            w_dark = (0.52 * np.clip(1.0 - 1.8 * t_open, 0.0, 1.0) ** 1.3)[:, np.newaxis]
            w_mid = (0.34 * np.clip(1.0 - t_open, 0.0, 1.0) ** 1.1)[:, np.newaxis]
            w_dry = np.clip(1.0 - w_dark - w_mid, 0.25, 1.0)
            intro_mix[:half_in] = (
                intro_first * w_dry + intro_lp_dark * w_dark + intro_lp_mid * w_mid
            )
            if intro_samples > half_in + 128 and q1 > 64:
                seg_hi = intro_mix[half_in:]
                t_st = np.linspace(0.0, 1.0, seg_hi.shape[0], dtype=np.float64)
                side_ramp = 0.78 + 0.22 * t_st
                m_seg = 0.5 * (seg_hi[:, 0] + seg_hi[:, 1])
                s_seg = 0.5 * (seg_hi[:, 0] - seg_hi[:, 1]) * side_ramp
                intro_mix[half_in:] = np.column_stack([m_seg + s_seg, m_seg - s_seg])
            intro_mix, _ = apply_pre_drop_sub_fakeout(
                intro_mix,
                sr,
                drop_sample_idx=half_in,
                bpm=clamped_bpm,
                carve_beats=1.0,
                cutoff_hz=150.0,
                depth_db=9.0,
            )
            progressive_applied = True
        half_out = outro_samples // 2
        if eff_outro_bars >= 8 and half_out > 128:
            outro_mix, did_out_cue = apply_pre_drop_sub_fakeout(
                outro_mix,
                sr,
                drop_sample_idx=half_out,
                bpm=clamped_bpm,
                carve_beats=1.0,
                cutoff_hz=150.0,
                depth_db=8.5,
            )
            if did_out_cue:
                progressive_applied = True

    # Phrase-locked DJ filter sweeps: 2-bar Pre-Drop 1 HPF lift + 4-bar Outro LPF taper
    sweeps_applied = False
    if phrase_filter_sweeps:
        lift_len = min(2 * bar_samples, intro_samples // 2)
        if lift_len > 64:
            intro_mix[-lift_len:] = _apply_dj_hpf_lift(
                intro_mix[-lift_len:], sr, max_wet=0.72, cutoff_hz=260.0
            )
            sweeps_applied = True
        taper_len = min(4 * bar_samples, outro_samples // 2)
        if taper_len > 64:
            outro_mix[-taper_len:] = _apply_dj_outro_lpf_taper(
                outro_mix[-taper_len:], sr, max_wet=0.55, cutoff_hz=2400.0
            )
            sweeps_applied = True

    # Smooth 2-bar tail fade on DJ outro
    fade_out_len = min(2 * bar_samples, outro_samples // 2)
    if fade_out_len > 16:
        fade_curve = np.linspace(1.0, 0.0, fade_out_len, dtype=np.float64)[:, np.newaxis]
        outro_mix[-fade_out_len:] = outro_mix[-fade_out_len:] * fade_curve

    # Bar-overlapping transitions: 2 bars on >=12-bar intro/outro, 1 bar on 4..11-bar intro/outro
    min_bookend_bars = min(eff_intro_bars, eff_outro_bars)
    overlap_bars = 2 if min_bookend_bars >= 12 else (1 if min_bookend_bars >= 4 else 0)
    overlap_samples = overlap_bars * bar_samples
    extended, actual_intro_ov, actual_outro_ov = _overlap_concat(
        intro_mix, main, outro_mix, sr, overlap_samples
    )

    main_start_samples = max(0, intro_samples - actual_intro_ov)
    outro_start_samples = max(
        main_start_samples + bar_samples,
        main_start_samples + main.shape[0] - actual_outro_ov,
    )
    main_start_sec = main_start_samples / float(sr)
    outro_start_sec = outro_start_samples / float(sr)
    main_start_bar = max(1, round(main_start_samples / float(bar_samples)))
    outro_start_bar = max(main_start_bar + 1, round(outro_start_samples / float(bar_samples)))

    hotcues = _detect_energy_hotcues(
        main,
        sample_rate=sr,
        bar_samples=bar_samples,
        bar_sec=bar_sec,
        main_start_sec=main_start_sec,
        main_start_bar=main_start_bar,
        outro_start_sec=outro_start_sec,
        outro_start_bar=outro_start_bar,
    )

    # Wave 15: Pre-Drop 2-beat sub-cut fakeout (<135 Hz) for authentic chest-punch drop impact
    fakeout_applied = False
    if pre_drop_sub_fakeout:
        carved_indices: list[int] = []
        if (
            phrase_filter_sweeps
            and intro_energy_ratio >= 0.55
            and main_start_samples >= bar_samples
        ):
            extended, did_intro = apply_pre_drop_sub_fakeout(
                extended,
                sr,
                drop_sample_idx=main_start_samples,
                bpm=clamped_bpm,
                carve_beats=2.0,
                depth_db=10.5,
            )
            if did_intro:
                fakeout_applied = True
                carved_indices.append(main_start_samples)

        for cue in hotcues:
            if cue.name not in ("Drop 1", "Drop 2"):
                continue
            d_idx = round((cue.position_ms / 1000.0) * float(sr))
            if any(abs(d_idx - prev) < bar_samples for prev in carved_indices):
                continue
            if not phrase_filter_sweeps and abs(d_idx - main_start_samples) <= bar_samples:
                continue
            if d_idx < bar_samples or d_idx + bar_samples > extended.shape[0]:
                continue
            prev_sub = _safe_butter_apply(
                extended[d_idx - bar_samples : d_idx], sr, cutoff_hz=160.0, btype="lowpass"
            )
            drop_sub = _safe_butter_apply(
                extended[d_idx : d_idx + bar_samples], sr, cutoff_hz=160.0, btype="lowpass"
            )
            prev_rms = float(np.sqrt(np.mean(np.square(prev_sub))) + 1e-12)
            drop_rms = float(np.sqrt(np.mean(np.square(drop_sub))) + 1e-12)
            # Wave 39 fix: Carve pre-drop sub ONLY when the neural build kept sub blasting into
            # Beat 1 (prev_rms >= 0.70 * drop_rms), creating genuine chest-slam contrast on Beat 1!
            if prev_rms >= 0.70 * drop_rms:
                extended, did_drop = apply_pre_drop_sub_fakeout(
                    extended,
                    sr,
                    drop_sample_idx=d_idx,
                    bpm=clamped_bpm,
                    carve_beats=2.0,
                    depth_db=12.0,
                )
                if did_drop:
                    fakeout_applied = True
                    carved_indices.append(d_idx)

    # Wave 41: Drop 2 Payoff Lift (+0.55 dB, +0.8 dB >6 kHz, +12% Side >500 Hz) in extended mode too
    extended = _apply_drop2_payoff_lift(
        extended,
        sr=sr,
        hotcues=hotcues,
        bar_samples=bar_samples,
        outro_start_sec=outro_start_samples / float(sr),
    )

    # Safe -1.5 dBFS headroom normalization for downstream master_for_club()
    peak = float(np.max(np.abs(extended))) if extended.size else 0.0
    ceiling = 10.0 ** (-1.5 / 20.0)
    if peak > ceiling and peak > 1e-12:
        extended = extended * (ceiling / peak)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), extended, sr, subtype="PCM_24", format="WAV")

    intro_sec = round(intro_samples / float(sr), 3)
    outro_sec = round(outro_samples / float(sr), 3)
    total_sec = round(extended.shape[0] / float(sr), 3)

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
        phrase_sweeps_applied=sweeps_applied,
        pre_drop_fakeout_applied=fakeout_applied,
        edge_silence_trimmed_sec=edge_silence_trimmed_sec,
        progressive_arrangement_applied=progressive_applied,
    )
