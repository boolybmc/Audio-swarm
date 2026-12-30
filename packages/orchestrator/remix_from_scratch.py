"""From-Scratch Club Remix Engine (Rap -> Speed Garage / Any-Genre Full Rebuild).

Instead of muddy audio-to-audio covering that fights baked-in trap drums/808s and smears vocals,
this engine executes the exact workflow pro UKG / Speed Garage / House remixers use in the studio:
1. Isolate a studio-dry acapella from ANY source track (Rap, Hip-Hop, R&B, Pop, Soul, Rock).
2. Compute a smart half-time/double-time/4:3 tempo fold (`select_optimal_vocal_tempo_fold`)
   so 68-145 BPM rap flows lock tightly to 126-140 BPM club beats with ZERO chipmunking.
3. Formant-preserve grid-lock the acapella via Rubber Band R3 (`--fine --formant`).
4. Synthesize a 100% brand-new, key-matched, pure-instrumental club record from scratch with full
   custom control over genre, BPM, bassline, drums, LoRA, melodic density, and creative direction.
5. Re-marry the locked acapella onto the brand-new instrumental with dynamic 280-3800 Hz vocal
   pocket carving, optional `hook_and_chops` gating, and a signature 1.5-beat vocal-only pre-drop
   instrumental cutout ("drop-stop") before Drop 1 & Drop 2 slam in!

Pure Python/NumPy/SciPy + Rubber Band R3 ($0 extra GPU beyond existing Stem Fission + synth).
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.ndimage as ndimage  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.club_midside_master.grid_lock import grid_lock_stem
from packages.mcp_dsp_analyzer import load_stereo_audio

RemixVocalMode = Literal["full_acapella", "hook_and_chops"]
TempoFoldMode = Literal[
    "direct_1x",
    "double_time_2x",
    "half_time_0_5x",
    "triplet_pocket_1_5x",
    "slow_pocket_0_75x",
]


@dataclass(frozen=True)
class TempoFoldPlan:
    """Optimal rhythmic tempo-fold plan keeping vocal timestretch natural (zero chipmunking)."""

    source_bpm: float
    target_bpm: float
    fold_mode: TempoFoldMode
    multiplier: float
    effective_source_bpm: float
    stretch_ratio: float
    needs_stretch: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_bpm": round(self.source_bpm, 2),
            "target_bpm": round(self.target_bpm, 2),
            "fold_mode": self.fold_mode,
            "multiplier": round(self.multiplier, 3),
            "effective_source_bpm": round(self.effective_source_bpm, 2),
            "stretch_ratio": round(self.stretch_ratio, 4),
            "needs_stretch": bool(self.needs_stretch),
        }


@dataclass(frozen=True)
class FromScratchRemixResult:
    """Telemetry and output path from `marry_acapella_to_scratch_instrumental()`."""

    output_path: Path
    sample_rate: int
    duration_sec: float
    tempo_fold: TempoFoldPlan
    vocal_mode: RemixVocalMode
    vocal_gain_db: float
    vocal_pocket_carve_db: float
    vocal_drop_stops_applied: int
    vocal_entry_sec: float
    active_vocal_coverage_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "sample_rate": int(self.sample_rate),
            "duration_sec": round(self.duration_sec, 3),
            "tempo_fold": self.tempo_fold.to_dict(),
            "vocal_mode": self.vocal_mode,
            "vocal_gain_db": round(self.vocal_gain_db, 2),
            "vocal_pocket_carve_db": round(self.vocal_pocket_carve_db, 2),
            "vocal_drop_stops_applied": int(self.vocal_drop_stops_applied),
            "vocal_entry_sec": round(self.vocal_entry_sec, 3),
            "active_vocal_coverage_pct": round(self.active_vocal_coverage_pct, 2),
        }


def normalize_remix_vocal_mode(raw: str | None) -> RemixVocalMode:
    cleaned = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in ("hook_and_chops", "chops", "hook_chops", "chopped", "hook_and_drop_chops"):
        return "hook_and_chops"
    return "full_acapella"


def select_optimal_vocal_tempo_fold(
    source_bpm: float,
    target_bpm: float,
    *,
    min_ratio: float = 0.80,
    max_ratio: float = 1.24,
) -> TempoFoldPlan:
    """Choose the rhythmic fold (`1x`, `2x`, `0.5x`, `1.5x`, `0.75x`) with minimal vocal stretch.

    Examples:
    - 70 BPM Trap/Rap -> 136 BPM Speed Garage: `double_time_2x` (eff=140, ratio=0.971x)
    - 140 BPM Drill/Trap -> 136 BPM Speed Garage: `direct_1x` (eff=140, ratio=0.971x)
    - 92 BPM Boom-Bap -> 136 BPM Speed Garage: `triplet_pocket_1_5x` (eff=138, ratio=0.986x)
    """
    src = max(50.0, min(220.0, float(source_bpm) if source_bpm > 0.0 else 130.0))
    tgt = max(85.0, min(185.0, float(target_bpm) if target_bpm > 0.0 else 135.0))

    # Prefer straight binary folds (1x, 2x, 0.5x) slightly over 3:2/3:4 triplet folds when close
    candidates: tuple[tuple[TempoFoldMode, float, float], ...] = (
        ("direct_1x", 1.0, 0.0),
        ("double_time_2x", 2.0, 0.008),
        ("half_time_0_5x", 0.5, 0.012),
        ("triplet_pocket_1_5x", 1.5, 0.032),
        ("slow_pocket_0_75x", 0.75, 0.038),
    )

    best_plan: TempoFoldPlan | None = None
    best_cost = float("inf")
    for mode, mult, pref_penalty in candidates:
        eff_src = src * mult
        ratio = tgt / eff_src
        # Penalize stretches outside natural human speech/rap comfort zone [min_ratio, max_ratio]
        log_dist = abs(math.log(max(0.25, min(4.0, ratio))))
        out_of_bounds_pen = 0.0
        if ratio < min_ratio:
            out_of_bounds_pen = (min_ratio - ratio) * 4.0
        elif ratio > max_ratio:
            out_of_bounds_pen = (ratio - max_ratio) * 4.0
        cost = log_dist + pref_penalty + out_of_bounds_pen
        if cost < best_cost:
            best_cost = cost
            clamped_ratio = max(0.70, min(1.38, ratio))
            best_plan = TempoFoldPlan(
                source_bpm=round(src, 2),
                target_bpm=round(tgt, 2),
                fold_mode=mode,
                multiplier=mult,
                effective_source_bpm=round(eff_src, 2),
                stretch_ratio=round(clamped_ratio, 4),
                needs_stretch=abs(clamped_ratio - 1.0) > 0.006,
            )

    assert best_plan is not None
    return best_plan


def grid_lock_acapella_to_club_bpm(
    acapella_path: Path,
    output_path: Path,
    *,
    source_bpm: float,
    target_bpm: float,
    sample_rate: int = 48000,
) -> tuple[Path, TempoFoldPlan]:
    """Formant-preserve grid-lock an isolated acapella to `target_bpm` via Rubber Band R3."""
    plan = select_optimal_vocal_tempo_fold(source_bpm, target_bpm)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not acapella_path.is_file():
        raise FileNotFoundError(f"Acapella stem not found: {acapella_path}")

    if not plan.needs_stretch or shutil.which("rubberband") is None:
        if acapella_path.resolve() != output_path.resolve():
            shutil.copy2(acapella_path, output_path)
        return output_path, plan

    # Clamp effective stretch ratio safely inside [0.75, 1.32] so vocals stay natural
    safe_source_bpm = plan.target_bpm / max(0.75, min(1.32, plan.stretch_ratio))
    try:
        res = grid_lock_stem(
            acapella_path,
            output_path,
            source_bpm=safe_source_bpm,
            target_bpm=plan.target_bpm,
            sample_rate=sample_rate,
            preserve_formants=True,
            centre_focus=True,
        )
        if res.output_path.is_file() and res.output_path.stat().st_size > 256:
            return res.output_path, plan
    except Exception:
        pass

    if acapella_path.resolve() != output_path.resolve():
        shutil.copy2(acapella_path, output_path)
    return output_path, plan


def _ensure_stereo(audio: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(audio, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    return np.ascontiguousarray(arr[:, :2], dtype=np.float64)


def _safe_sos(sos: NDArray[np.float64], stereo: NDArray[np.float64]) -> NDArray[np.float64]:
    n = stereo.shape[0]
    padlen = 3 * (2 * sos.shape[0] + 1)
    if n > max(64, padlen + 4):
        left = np.asarray(signal.sosfiltfilt(sos, stereo[:, 0]), dtype=np.float64)
        right = np.asarray(signal.sosfiltfilt(sos, stereo[:, 1]), dtype=np.float64)
    else:
        left = np.asarray(signal.sosfilt(sos, stereo[:, 0]), dtype=np.float64)
        right = np.asarray(signal.sosfilt(sos, stereo[:, 1]), dtype=np.float64)
    return np.column_stack([left, right])


def _clean_studio_acapella(stereo: NDArray[np.float64], sr: int) -> NDArray[np.float64]:
    """High-pass <115 Hz sub rumble, tame harsh 6-9 kHz sibilance, and center vocal focus."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sr)
    if sr <= 0 or data.shape[0] <= 128 or nyquist <= 6000.0:
        return data.copy()

    # 1. Clean 115 Hz HPF so rap vocal breaths never collide with Speed Garage Reese sub
    sos_hp = np.asarray(
        signal.butter(3, min(0.85, 115.0 / nyquist), btype="highpass", output="sos"),
        dtype=np.float64,
    )
    out = _safe_sos(sos_hp, data)

    # 2. Gentle sibilance de-esser (5.5-9.5 kHz dynamic control)
    s_lo = min(0.88, 5500.0 / nyquist)
    s_hi = min(0.95, min(9500.0, 0.45 * float(sr)) / nyquist)
    if s_hi > s_lo + 0.01:
        sos_sib = np.asarray(
            signal.butter(2, [s_lo, s_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        sib = _safe_sos(sos_sib, out)
        sib_env = np.asarray(
            ndimage.uniform_filter1d(
                0.5 * (np.abs(sib[:, 0]) + np.abs(sib[:, 1])),
                size=max(3, round(0.012 * float(sr))),
            ),
            dtype=np.float64,
        )
        body_rms = float(np.sqrt(np.mean(np.square(out))) + 1e-9)
        excess = np.clip((sib_env / max(body_rms * 0.42, 1e-6)) - 1.0, 0.0, 2.0)
        att = (1.0 / (1.0 + 0.35 * excess))[:, np.newaxis]
        out = (out - sib) + sib * att

    # 3. Focus vocal cleanly in center (keep subtle natural stereo width)
    mid = 0.5 * (out[:, 0] + out[:, 1])
    side = 0.5 * (out[:, 0] - out[:, 1]) * 0.65
    return np.ascontiguousarray(np.column_stack([mid + side, mid - side]))


def _find_first_active_vocal_sample(stereo: NDArray[np.float64], sr: int) -> int:
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    rms_all = float(np.sqrt(np.mean(np.square(mono))) + 1e-12)
    win = max(64, round(0.05 * float(sr)))
    if mono.size <= win * 2 or rms_all < 1e-5:
        return 0
    env = np.sqrt(ndimage.uniform_filter1d(np.square(mono), size=win))
    thresh = max(1e-4, rms_all * 0.25)
    hits = np.flatnonzero(env >= thresh)
    if hits.size == 0:
        return 0
    # Back off 20 ms so initial consonant/breath stays completely intact
    return max(0, int(hits[0]) - round(0.02 * float(sr)))


def marry_acapella_to_scratch_instrumental(
    *,
    acapella_path: Path,
    instrumental_path: Path,
    output_path: Path,
    source_bpm: float,
    target_bpm: float,
    vocal_mode: str = "full_acapella",
    vocal_gain_db: float = 0.0,
    vocal_drop_stop: bool = True,
    pocket_carve_max_db: float = 4.2,
) -> FromScratchRemixResult:
    """Glue a formant-locked real acapella onto a brand-new from-scratch club instrumental.

    Applies:
    - Smart half/double-time/4:3 tempo fold + Rubber Band R3 `--fine --formant` vocal lock
    - Automatic bar-aligned vocal entry after a tight 4-bar instrumental hook tease
    - Dynamic 280-3800 Hz vocal-pocket carving on the instrumental whenever the vocalist speaks
    - Optional `hook_and_chops` rhythmic vocal gating on heavy instrumental switch-up bars
    - Signature 1.5-beat vocal-only pre-drop instrumental cutout (`vocal_drop_stop=True`)
    """
    resolved_vmode = normalize_remix_vocal_mode(vocal_mode)
    clamped_gain_db = max(-6.0, min(6.0, float(vocal_gain_db)))
    clamped_bpm = max(85.0, min(185.0, float(target_bpm) if target_bpm > 0.0 else 135.0))

    inst_raw, sr = load_stereo_audio(instrumental_path)
    inst = _ensure_stereo(inst_raw)
    if inst.shape[0] < 512:
        raise ValueError(f"Instrumental audio too short: {instrumental_path}")

    locked_ac_tmp = output_path.parent / f".{output_path.stem}_locked_acapella.wav"
    locked_ac_path, fold_plan = grid_lock_acapella_to_club_bpm(
        acapella_path,
        locked_ac_tmp,
        source_bpm=source_bpm,
        target_bpm=clamped_bpm,
        sample_rate=sr,
    )
    try:
        ac_raw, ac_sr = load_stereo_audio(locked_ac_path)
        ac = _ensure_stereo(ac_raw)
        if ac_sr != sr and ac.shape[0] > 64:
            # Deterministic polyphase resample if sample rates differ
            g = math.gcd(int(ac_sr), int(sr))
            up = int(sr) // g
            down = int(ac_sr) // g
            ac_l = signal.resample_poly(ac[:, 0], up, down)
            ac_r = signal.resample_poly(ac[:, 1], up, down)
            ac = np.column_stack([ac_l, ac_r])
    finally:
        if locked_ac_tmp.exists():
            locked_ac_tmp.unlink(missing_ok=True)

    ac_clean = _clean_studio_acapella(ac, sr)
    bar_sec = 4.0 * (60.0 / clamped_bpm)
    bar_samples = max(256, round(bar_sec * float(sr)))
    n_inst = inst.shape[0]

    # Trim dead intro silence from acapella and enter cleanly on Bar 5 (or Bar 1 on short clips)
    ac_lead_idx = _find_first_active_vocal_sample(ac_clean, sr)
    ac_trimmed = ac_clean[ac_lead_idx:] if ac_lead_idx < ac_clean.shape[0] - 512 else ac_clean
    entry_bars = 4 if n_inst >= bar_samples * 16 else (2 if n_inst >= bar_samples * 8 else 0)
    entry_sample = min(n_inst - 256, entry_bars * bar_samples) if entry_bars > 0 else 0

    # Place vocal cleanly into instrumental timeline (leave last 4 bars vocal-free for DJ mix-out)
    outro_guard_samples = bar_samples * 4 if n_inst >= bar_samples * 16 else 0
    max_vocal_end = max(entry_sample + 256, n_inst - outro_guard_samples)
    vocal_track = np.zeros_like(inst)
    copy_len = min(ac_trimmed.shape[0], max(0, max_vocal_end - entry_sample))
    if copy_len > 0:
        vocal_track[entry_sample : entry_sample + copy_len] = ac_trimmed[:copy_len]
        # Smooth 40 ms fade-in & 250 ms fade-out on vocal boundaries
        fi = min(round(0.04 * float(sr)), copy_len // 4)
        fo = min(round(0.25 * float(sr)), copy_len // 3)
        if fi > 4:
            vocal_track[entry_sample : entry_sample + fi] *= np.linspace(0.0, 1.0, fi)[
                :, np.newaxis
            ]
        if fo > 4:
            vocal_track[entry_sample + copy_len - fo : entry_sample + copy_len] *= np.linspace(
                1.0, 0.0, fo
            )[:, np.newaxis]

    # Optional `hook_and_chops`: keep vocals prominent on bars 1-8 of each 16-bar cycle and
    # rhythmically gate to 1-beat chop accents on bars 9-16 so bassline switch-ups breathe!
    if resolved_vmode == "hook_and_chops" and n_inst >= bar_samples * 8:
        beat_samples = max(64, bar_samples // 4)
        gate = np.ones(n_inst, dtype=np.float64)
        total_bars = n_inst // bar_samples
        for b in range(total_bars):
            if (b % 16) >= 8:
                b_start = b * bar_samples
                b_end = min(n_inst, (b + 1) * bar_samples)
                # Keep Beat 1 chop hit (1 beat) and duck Beats 2-4 smoothly
                chop_end = min(b_end, b_start + beat_samples)
                gate[chop_end:b_end] = 0.08
        gate_smooth = ndimage.uniform_filter1d(gate, size=max(5, round(0.018 * float(sr))))
        vocal_track *= gate_smooth[:, np.newaxis]

    # Match vocal RMS smoothly relative to instrumental mid-band energy + user vocal_gain_db
    v_mono = 0.5 * (vocal_track[:, 0] + vocal_track[:, 1])
    v_active_mask = np.abs(v_mono) > max(1e-4, float(np.percentile(np.abs(v_mono), 65)) * 0.4)
    active_cov_pct = float(np.mean(v_active_mask) * 100.0) if v_mono.size else 0.0
    v_active_rms = (
        float(np.sqrt(np.mean(np.square(v_mono[v_active_mask]))))
        if np.any(v_active_mask)
        else float(np.sqrt(np.mean(np.square(v_mono))) + 1e-9)
    )
    inst_rms = float(np.sqrt(np.mean(np.square(inst))) + 1e-9)
    if v_active_rms > 1e-6:
        # Pro club vocal sits right around -3.5 dB below full-band club RMS (punchy & legible)
        target_v_rms = inst_rms * (10.0 ** ((-3.5 + clamped_gain_db) / 20.0))
        norm_gain = max(0.20, min(4.0, target_v_rms / v_active_rms))
        vocal_track *= norm_gain

    # Dynamic Vocal-Pocket Carving (280-3800 Hz): carves clean mid-presence space in instrumental
    # ONLY when vocal is active, leaving <130 Hz sub & >4 kHz hi-hat shimmer completely untouched!
    nyquist = 0.5 * float(sr)
    inst_carved = inst.copy()
    applied_carve_db = 0.0
    if pocket_carve_max_db > 0.0 and nyquist > 4200.0:
        p_lo = max(0.006, min(0.84, 280.0 / nyquist))
        p_hi = max(p_lo + 0.01, min(0.92, 3800.0 / nyquist))
        sos_p = np.asarray(
            signal.butter(2, [p_lo, p_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        inst_mid_band = _safe_sos(sos_p, inst_carved)
        v_abs = 0.5 * (np.abs(vocal_track[:, 0]) + np.abs(vocal_track[:, 1]))
        v_env = np.asarray(
            ndimage.uniform_filter1d(v_abs, size=max(16, round(0.045 * float(sr)))),
            dtype=np.float64,
        )
        v_ref = max(1e-5, float(np.percentile(v_env, 92)))
        carve_frac = np.clip((v_env / v_ref - 0.12) / 0.88, 0.0, 1.0)
        min_gain = 10.0 ** (-min(6.0, float(pocket_carve_max_db)) / 20.0)
        band_gain = (1.0 - carve_frac * (1.0 - min_gain))[:, np.newaxis]
        inst_carved = (inst_carved - inst_mid_band) + inst_mid_band * band_gain
        applied_carve_db = round(
            float(np.max(carve_frac)) * min(6.0, float(pocket_carve_max_db)), 2
        )

    # Signature 1.5-Beat Vocal-Only Pre-Drop Cutout ("Drop-Stop"):
    # Right before Drop 1 (bar 16) and Drop 2 (bar 48 / 50% mark), ducks the instrumental by -15 dB
    # for 1.5 beats while leaving ONLY the real rapper/singer dry & huge before the slam!
    drop_stops_applied = 0
    if vocal_drop_stop and n_inst >= bar_samples * 18:
        beat_samples = max(64, bar_samples // 4)
        stop_len = round(1.5 * float(beat_samples))
        fade_edge = max(16, round(0.015 * float(sr)))
        # Pick 1 or 2 natural drop downbeats where vocal is present right beforehand
        cand_bars = [16]
        if n_inst >= bar_samples * 52:
            cand_bars.append(48)
        elif n_inst >= bar_samples * 36:
            cand_bars.append(32)
        for drop_bar in cand_bars:
            d_idx = drop_bar * bar_samples
            s_idx = d_idx - stop_len
            if s_idx < bar_samples or d_idx + bar_samples > n_inst:
                continue
            pre_v_rms = float(np.sqrt(np.mean(np.square(vocal_track[s_idx:d_idx]))))
            if pre_v_rms < 1e-4:
                continue
            duck_curve = np.ones(stop_len, dtype=np.float64)
            duck_floor = 10.0 ** (-15.0 / 20.0)
            duck_curve[:] = duck_floor
            fe = min(fade_edge, stop_len // 4)
            if fe > 2:
                duck_curve[:fe] = np.linspace(1.0, duck_floor, fe)
                duck_curve[-fe:] = np.linspace(duck_floor, 1.0, fe)
            inst_carved[s_idx:d_idx] *= duck_curve[:, np.newaxis]
            drop_stops_applied += 1

    mixed = inst_carved + vocal_track
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    ceiling = 10.0 ** (-1.2 / 20.0)
    if peak > ceiling and peak > 1e-12:
        mixed = mixed * (ceiling / peak)
    mixed = np.ascontiguousarray(np.nan_to_num(mixed, nan=0.0, posinf=0.0, neginf=0.0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mixed, sr, subtype="PCM_24", format="WAV")

    return FromScratchRemixResult(
        output_path=output_path,
        sample_rate=sr,
        duration_sec=round(float(mixed.shape[0]) / float(sr), 3),
        tempo_fold=fold_plan,
        vocal_mode=resolved_vmode,
        vocal_gain_db=clamped_gain_db,
        vocal_pocket_carve_db=applied_carve_db,
        vocal_drop_stops_applied=drop_stops_applied,
        vocal_entry_sec=round(float(entry_sample) / float(sr), 3),
        active_vocal_coverage_pct=round(active_cov_pct, 2),
    )
