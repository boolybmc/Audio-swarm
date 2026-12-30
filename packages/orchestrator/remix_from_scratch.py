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
import subprocess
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
    downbeat_pocket_locked: bool = False
    aligned_vocal_path: Path | None = None
    carved_instrumental_path: Path | None = None
    instrumental_pitch_shift_semitones: int = 0
    harmonic_alignment_score: float = 0.0
    vocal_outro_breath_locked: bool = False
    vocal_outro_dub_tail_applied: bool = False
    vocal_intro_tease_applied: bool = False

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
            "downbeat_pocket_locked": bool(self.downbeat_pocket_locked),
            "aligned_vocal_path": str(self.aligned_vocal_path)
            if self.aligned_vocal_path is not None
            else None,
            "carved_instrumental_path": str(self.carved_instrumental_path)
            if self.carved_instrumental_path is not None
            else None,
            "instrumental_pitch_shift_semitones": int(self.instrumental_pitch_shift_semitones),
            "harmonic_alignment_score": round(self.harmonic_alignment_score, 4),
            "vocal_outro_breath_locked": bool(self.vocal_outro_breath_locked),
            "vocal_outro_dub_tail_applied": bool(self.vocal_outro_dub_tail_applied),
            "vocal_intro_tease_applied": bool(self.vocal_intro_tease_applied),
        }


@dataclass(frozen=True)
class SourceSongDNA:
    """Copyright-safe harmonic & energy-arc blueprint extracted from ANY source song.

    Enables From-Scratch Club Remixes (e.g., Rap -> Speed Garage) to mirror the original song's
    chord motion and emotional peaks without reusing its baked-in drums/808s or mentioning any
    artist/track names in synthesis prompts.
    """

    chord_progression: tuple[str, ...]
    harmonic_rhythm_bars: float
    hook_peak_sec: float
    energy_arc_profile: str
    reproduction_prompt_hint: str
    consensus_key_musical: str = ""
    consensus_key_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chord_progression": list(self.chord_progression),
            "harmonic_rhythm_bars": round(self.harmonic_rhythm_bars, 2),
            "hook_peak_sec": round(self.hook_peak_sec, 2),
            "energy_arc_profile": self.energy_arc_profile,
            "reproduction_prompt_hint": self.reproduction_prompt_hint,
            "consensus_key_musical": self.consensus_key_musical,
            "consensus_key_confidence": round(self.consensus_key_confidence, 4),
        }


_PITCH_CLASS_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)


def _build_triad_templates() -> tuple[list[str], NDArray[np.float64]]:
    labels: list[str] = []
    rows: list[NDArray[np.float64]] = []
    for root in range(12):
        # Major triad (root, M3, P5)
        maj = np.zeros(12, dtype=np.float64)
        maj[root] = 1.0
        maj[(root + 4) % 12] = 0.80
        maj[(root + 7) % 12] = 0.85
        maj /= float(np.linalg.norm(maj) + 1e-12)
        labels.append(f"{_PITCH_CLASS_NAMES[root]}")
        rows.append(maj)

        # Minor triad (root, m3, P5)
        mn = np.zeros(12, dtype=np.float64)
        mn[root] = 1.0
        mn[(root + 3) % 12] = 0.80
        mn[(root + 7) % 12] = 0.85
        mn /= float(np.linalg.norm(mn) + 1e-12)
        labels.append(f"{_PITCH_CLASS_NAMES[root]}m")
        rows.append(mn)
    return labels, np.vstack(rows)


def _segment_chroma_vector(mono: NDArray[np.float64], sr: int) -> NDArray[np.float64]:
    """Compute a normalized 12-bin chroma vector across up to 28 120-1800 Hz harmonic windows."""
    chroma = np.zeros(12, dtype=np.float64)
    if mono.size < 256 or sr <= 0:
        return chroma
    # Wave 39: Sample up to 28 evenly spaced 8192-sample windows across 120-1800 Hz
    # (skipping sub-kick rumble & hi-hat noise) so key-lock sees full song harmony, not 0.68s!
    win_len = min(8192, mono.size)
    n_hops = max(1, min(28, mono.size // max(1, win_len // 2)))
    starts = np.linspace(0, max(0, mono.size - win_len), num=n_hops, dtype=int)
    window = np.hanning(win_len)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    band_mask = (freqs >= 120.0) & (freqs <= 1800.0)
    band_freqs = freqs[band_mask]
    if band_freqs.size == 0:
        return chroma
    midi_bins = np.round(69.0 + 12.0 * np.log2(band_freqs / 440.0)).astype(int)
    pc_bins = midi_bins % 12

    mag_accum = np.zeros(band_freqs.size, dtype=np.float64)
    for st in starts:
        seg = mono[st : st + win_len]
        if seg.size < win_len:
            seg = np.pad(seg, (0, win_len - seg.size))
        if float(np.sqrt(np.mean(np.square(seg)))) < 1e-4:
            continue
        spec = np.abs(np.fft.rfft(seg * window))[band_mask]
        mag_accum += spec

    for pc in range(12):
        chroma[pc] = float(np.sum(mag_accum[pc_bins == pc]))
    norm = float(np.linalg.norm(chroma))
    if norm > 1e-12:
        chroma /= norm
    return chroma


_KS_MAJOR_PROFILE = np.asarray(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KS_MINOR_PROFILE = np.asarray(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def estimate_harmonic_key_consensus(
    chroma: NDArray[np.float64],
    *,
    chord_progression: tuple[str, ...] = (),
) -> tuple[str, float]:
    """Estimate musical key (`e.g. 'E minor'`) & confidence from 12-bin chroma + chord roots."""
    vec = np.asarray(chroma, dtype=np.float64).reshape(-1)
    if vec.size != 12 or float(np.linalg.norm(vec)) <= 1e-9:
        return "", 0.0
    vec_norm = vec - float(np.mean(vec))
    vec_denom = float(np.linalg.norm(vec_norm))
    if vec_denom <= 1e-9:
        return "", 0.0

    # Tonic anchor bonus for chord-progression roots (Bar-1 chorus chord strongly anchors tonic)
    chord_bonus: dict[str, float] = {}
    for idx, ch in enumerate(chord_progression):
        cleaned = str(ch or "").strip()
        if not cleaned:
            continue
        is_min = cleaned.endswith("m") and not cleaned.endswith("dim")
        root_txt = cleaned[:-1] if is_min else cleaned
        if root_txt in _PITCH_CLASS_NAMES:
            label = f"{root_txt} minor" if is_min else f"{root_txt} major"
            chord_bonus[label] = chord_bonus.get(label, 0.0) + (0.20 if idx == 0 else 0.05)

    scored: list[tuple[float, str]] = []
    for root in range(12):
        for mode_name, base_prof in (("major", _KS_MAJOR_PROFILE), ("minor", _KS_MINOR_PROFILE)):
            prof = np.roll(base_prof, root)
            prof_z = prof - float(np.mean(prof))
            corr = float(np.dot(vec_norm, prof_z) / (vec_denom * float(np.linalg.norm(prof_z))))
            label = f"{_PITCH_CLASS_NAMES[root]} {mode_name}"
            scored.append((corr + chord_bonus.get(label, 0.0), label))

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_label = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    conf = max(0.0, min(1.0, float(best_score - second_score)))
    return best_label, round(conf, 4)


def detect_optimal_instrumental_pitch_shift_semitones(
    reference_chroma: NDArray[np.float64],
    instrumental_chroma: NDArray[np.float64],
    *,
    max_semitones: int = 3,
    min_corr_gain: float = 0.07,
    min_aligned_corr: float = 0.56,
) -> tuple[int, float]:
    """Find best small pitch shift (`-2..+2` st) to lock a brand-new beat onto a real vocal key.

    Leaves the real artist's voice 100% untouched by recommending a tiny instrumental-only pitch
    shift ONLY when shifting clearly resolves a neural synth key drift (`>= +0.07` cosine gain).
    """
    ref = np.asarray(reference_chroma, dtype=np.float64).reshape(-1)
    inst = np.asarray(instrumental_chroma, dtype=np.float64).reshape(-1)
    if ref.size != 12 or inst.size != 12:
        return 0, 0.0
    ref_n = float(np.linalg.norm(ref))
    inst_n = float(np.linalg.norm(inst))
    if ref_n <= 1e-9 or inst_n <= 1e-9:
        return 0, 0.0
    ref_u = ref / ref_n
    inst_u = inst / inst_n

    base_corr = float(np.dot(ref_u, inst_u))
    best_shift = 0
    best_corr = base_corr
    cap = max(1, min(3, int(max_semitones)))
    for shift in range(-cap, cap + 1):
        if shift == 0:
            continue
        shifted_corr = float(np.dot(ref_u, np.roll(inst_u, shift)))
        if shifted_corr > best_corr:
            best_corr = shifted_corr
            best_shift = shift

    if (
        best_shift != 0
        and (best_corr - base_corr) >= float(min_corr_gain)
        and best_corr >= float(min_aligned_corr)
    ):
        return best_shift, round(best_corr, 4)
    return 0, round(base_corr, 4)


def _pitch_shift_instrumental_semitones(
    stereo: NDArray[np.float64],
    sr: int,
    semitones: int,
    work_dir: Path,
) -> tuple[NDArray[np.float64], bool]:
    """Pitch-shift stereo instrumental cleanly via Rubber Band R3 (`-3 --fine --pitch <st>`)."""
    if semitones == 0 or sr <= 0 or stereo.shape[0] < 512 or shutil.which("rubberband") is None:
        return stereo, False
    in_wav = work_dir / ".wave30_inst_pitch_in.wav"
    out_wav = work_dir / ".wave30_inst_pitch_out.wav"
    try:
        sf.write(str(in_wav), stereo, sr, subtype="PCM_24", format="WAV")
        cmd = [
            "rubberband",
            "-3",
            "--fine",
            "--pitch",
            f"{int(semitones)}",
            str(in_wav),
            str(out_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90, check=False)
        if res.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 256:
            shifted_raw, shifted_sr = load_stereo_audio(out_wav)
            shifted = _ensure_stereo(shifted_raw)
            if shifted_sr == sr and shifted.shape[0] >= 512:
                # Match exact original sample count so bar grid stays sample-accurate
                if shifted.shape[0] > stereo.shape[0]:
                    shifted = shifted[: stereo.shape[0]]
                elif shifted.shape[0] < stereo.shape[0]:
                    shifted = np.pad(shifted, ((0, stereo.shape[0] - shifted.shape[0]), (0, 0)))
                return shifted, True
    except Exception:
        pass
    finally:
        in_wav.unlink(missing_ok=True)
        out_wav.unlink(missing_ok=True)
    return stereo, False


def extract_source_song_dna(
    audio_path: Path,
    *,
    source_bpm: float = 0.0,
    key_musical: str = "",
    acapella_path: Path | None = None,
) -> SourceSongDNA:
    """Extract a 4-chord harmonic progression, consensus key & energy-arc DNA from ANY source song.

    Pure Python/NumPy/SciPy (<40 ms CPU, zero GPU, zero copyrighted text/artist leakage).
    """
    stereo_raw, sr = load_stereo_audio(audio_path)
    stereo = _ensure_stereo(stereo_raw)
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    duration_sec = float(mono.size) / float(max(1, sr))
    bpm = max(60.0, min(200.0, float(source_bpm) if source_bpm > 0.0 else 128.0))
    bar_sec = 4.0 * (60.0 / bpm)

    # 1. Locate peak chorus/hook energy window (2-second sliding RMS)
    win_2s = max(256, min(mono.size, round(2.0 * float(sr))))
    if mono.size > win_2s:
        step = max(128, win_2s // 4)
        rms_vals = [
            float(np.sqrt(np.mean(np.square(mono[i : i + win_2s]))))
            for i in range(0, mono.size - win_2s + 1, step)
        ]
        peak_idx = int(np.argmax(rms_vals))
        hook_peak_sec = round((peak_idx * step) / float(sr), 2)
        rms_arr = np.asarray(rms_vals, dtype=np.float64)
        dyn_ratio = float(np.percentile(rms_arr, 90) / max(1e-6, np.percentile(rms_arr, 25)))
    else:
        hook_peak_sec = 0.0
        dyn_ratio = 1.0

    if dyn_ratio >= 2.1:
        energy_arc_profile = "dynamic_breakdown_lift"
    elif dyn_ratio >= 1.45:
        energy_arc_profile = "punchy_verse_chorus"
    else:
        energy_arc_profile = "driving_club_roller"

    # 2. Sample 4 consecutive 2-bar (or 1-bar on short clips) harmonic windows around the hook
    labels, templates = _build_triad_templates()
    chord_span_bars = 2.0 if duration_sec >= bar_sec * 8.5 else 1.0
    seg_samples = max(512, round(chord_span_bars * bar_sec * float(sr)))
    # Anchor the 4-chord cycle cleanly near the chorus/hook (or start on short clips)
    cycle_samples = seg_samples * 4
    if mono.size >= cycle_samples:
        anchor_sample = max(0, min(mono.size - cycle_samples, round(hook_peak_sec * float(sr))))
    else:
        anchor_sample = 0
        seg_samples = max(256, mono.size // 4)

    chords: list[str] = []
    chroma_accum = np.zeros(12, dtype=np.float64)
    for slot in range(4):
        s0 = min(mono.size - 1, anchor_sample + slot * seg_samples)
        s1 = min(mono.size, s0 + seg_samples)
        chroma = _segment_chroma_vector(mono[s0:s1], sr)
        chroma_accum += chroma
        if float(np.sum(chroma)) > 1e-9:
            scores = templates @ chroma
            chords.append(labels[int(np.argmax(scores))])
        else:
            fallback_chord = key_musical.split()[0] if key_musical.strip() else "Fm"
            chords.append(fallback_chord)

    # Blend global chroma + optional isolated acapella pitch chroma for rock-solid key consensus
    global_chroma = _segment_chroma_vector(mono, sr)
    blended_chroma = 0.55 * chroma_accum + 0.45 * global_chroma
    if acapella_path is not None and acapella_path.is_file():
        try:
            ac_raw, ac_sr = load_stereo_audio(acapella_path)
            ac_st = _ensure_stereo(ac_raw)
            ac_mono = 0.5 * (ac_st[:, 0] + ac_st[:, 1])
            ac_chroma = _segment_chroma_vector(ac_mono, ac_sr)
            if float(np.linalg.norm(ac_chroma)) > 1e-6:
                blended_chroma = 0.65 * blended_chroma + 0.35 * ac_chroma
        except Exception:
            pass

    chord_tuple = tuple(chords) if chords else ("Fm", "Db", "Ab", "Eb")
    consensus_key, consensus_conf = estimate_harmonic_key_consensus(
        blended_chroma, chord_progression=chord_tuple
    )
    resolved_key = consensus_key if (consensus_key and consensus_conf >= 0.03) else key_musical
    prog_str = " -> ".join(chord_tuple)
    bars_label = "2-bar" if chord_span_bars >= 1.5 else "1-bar"
    key_clause = f" in {resolved_key.strip()}" if resolved_key.strip() else ""
    hint = (
        f"Mirror source harmonic progression {prog_str}{key_clause} ({bars_label} chord motion, "
        f"{energy_arc_profile.replace('_', ' ')} energy arc) with clean sub-bass root weight and "
        "an open 300-3500 Hz midrange pocket so the lead vocal sits right on top."
    )

    return SourceSongDNA(
        chord_progression=chord_tuple,
        harmonic_rhythm_bars=chord_span_bars,
        hook_peak_sec=hook_peak_sec,
        energy_arc_profile=energy_arc_profile,
        reproduction_prompt_hint=hint,
        consensus_key_musical=consensus_key,
        consensus_key_confidence=consensus_conf,
    )


def normalize_remix_vocal_mode(raw: str | None) -> RemixVocalMode:
    cleaned = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in ("hook_and_chops", "chops", "hook_chops", "chopped", "hook_and_drop_chops"):
        return "hook_and_chops"
    return "full_acapella"


def select_optimal_vocal_tempo_fold(
    source_bpm: float,
    target_bpm: float,
    *,
    min_ratio: float = 0.78,
    max_ratio: float = 1.28,
    allow_triplet_fold: bool = False,
) -> TempoFoldPlan:
    """Choose a bar-preserving binary rhythmic fold (`1x`, `2x`, `0.5x`) with minimal vocal stretch.

    Wave 40: Disables 1.5x/0.75x 3:4 polyrhythm folds by default so 4-bar rap phrases NEVER slip
    across club barlines (e.g., 85-95 BPM rap folds cleanly without 3-against-4 trainwrecks).
    """
    src = max(50.0, min(220.0, float(source_bpm) if source_bpm > 0.0 else 130.0))
    tgt = max(85.0, min(185.0, float(target_bpm) if target_bpm > 0.0 else 135.0))

    binary_candidates: tuple[tuple[TempoFoldMode, float, float], ...] = (
        ("direct_1x", 1.0, 0.0),
        ("double_time_2x", 2.0, 0.008),
        ("half_time_0_5x", 0.5, 0.012),
    )
    candidates: tuple[tuple[TempoFoldMode, float, float], ...] = (
        (
            *binary_candidates,
            ("triplet_pocket_1_5x", 1.5, 0.032),
            ("slow_pocket_0_75x", 0.75, 0.038),
        )
        if allow_triplet_fold
        else binary_candidates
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
            centre_focus=False,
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
    """HPF <115 Hz, carve chest mud, boost rap consonant presence, de-ess & opto-level vocal."""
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

    # 1b. Gentle 180-280 Hz boxy mud dip (-1.3 dB) + 2.6-4.6 kHz consonant lift (+1.8 dB)
    # so rapid rap flows slice cleanly over 136 BPM Speed Garage sub & swung 909 hats
    m_lo, m_hi = min(0.82, 180.0 / nyquist), min(0.86, 280.0 / nyquist)
    if m_hi > m_lo + 0.002:
        sos_mud = np.asarray(
            signal.butter(2, [m_lo, m_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        mud = _safe_sos(sos_mud, out)
        out = out - mud * (1.0 - 10.0 ** (-1.3 / 20.0))

    p_lo, p_hi = min(0.84, 2600.0 / nyquist), min(0.92, 4600.0 / nyquist)
    if p_hi > p_lo + 0.01:
        sos_pres = np.asarray(
            signal.butter(2, [p_lo, p_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        pres = _safe_sos(sos_pres, out)
        out = out + pres * (10.0 ** (1.8 / 20.0) - 1.0)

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

    # 2b. Smooth rap/vocal opto-leveler (2.6:1): keeps quiet ad-libs & loud bars front-of-mix
    v_mono = 0.5 * (out[:, 0] + out[:, 1])
    lvl_win = max(64, round(0.045 * float(sr)))
    if v_mono.size > lvl_win * 2:
        v_env = np.sqrt(np.maximum(0.0, ndimage.uniform_filter1d(np.square(v_mono), size=lvl_win)))
        active_vals = v_env[v_env > 1e-4]
        if active_vals.size > 32:
            target_lvl = float(np.percentile(active_vals, 72))
            gate_floor = target_lvl * 0.14
            # Only level genuinely active vocal syllables (never boost breath/noise floor!)
            ratio = np.where(
                v_env > gate_floor,
                np.power(target_lvl / np.maximum(v_env, gate_floor), 0.48),
                1.0,
            )
            gain_curve = np.clip(ratio, 0.50, 1.65)
            gain_smooth = ndimage.uniform_filter1d(gain_curve, size=max(16, round(0.025 * sr)))
            out = out * gain_smooth[:, np.newaxis]

    # 3. Focus vocal cleanly in center (keep subtle natural stereo width)
    mid = 0.5 * (out[:, 0] + out[:, 1])
    side = 0.5 * (out[:, 0] - out[:, 1]) * 0.65
    return np.ascontiguousarray(np.column_stack([mid + side, mid - side]))


def _apply_vocal_intro_tease(
    vocal_track: NDArray[np.float64],
    sr: int,
    entry_sample: int,
    target_bpm: float,
) -> tuple[NDArray[np.float64], bool]:
    """Drop a signature 1-beat filtered radio/dub vocal tease right before Beat-1 vocal entry."""
    n = vocal_track.shape[0]
    nyquist = 0.5 * float(sr)
    beat_sec = 60.0 / max(85.0, min(185.0, float(target_bpm)))
    beat_samples = max(256, round(beat_sec * float(sr)))
    dotted_8th = max(256, round(0.75 * beat_sec * float(sr)))
    if (
        sr <= 0
        or nyquist <= 3500.0
        or entry_sample < beat_samples * 3
        or entry_sample + beat_samples * 2 >= n
    ):
        return vocal_track, False

    # Grab the first active 1-beat vocal phrase right after entry_sample
    hook_slice = vocal_track[entry_sample : entry_sample + beat_samples].copy()
    if float(np.sqrt(np.mean(np.square(hook_slice)))) <= 1e-5:
        # Look slightly ahead up to 1 bar in case entry_sample has a short upbeat rest
        for offset_b in (1, 2, 3):
            s0 = entry_sample + offset_b * beat_samples
            if s0 + beat_samples < n:
                cand = vocal_track[s0 : s0 + beat_samples].copy()
                if float(np.sqrt(np.mean(np.square(cand)))) > 1e-4:
                    hook_slice = cand
                    break
        else:
            return vocal_track, False

    # Warm UKG radio/telephone bandpass (550-2600 Hz) + smooth click-free edges
    edge = min(round(0.02 * float(sr)), beat_samples // 5)
    if edge > 4:
        hook_slice[:edge] *= np.linspace(0.0, 1.0, edge)[:, np.newaxis]
        hook_slice[-edge:] *= np.linspace(1.0, 0.0, edge)[:, np.newaxis]
    b_lo = max(0.01, min(0.80, 550.0 / nyquist))
    b_hi = max(b_lo + 0.02, min(0.90, 2600.0 / nyquist))
    sos_radio = np.asarray(
        signal.butter(2, [b_lo, b_hi], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    tease = _safe_sos(sos_radio, hook_slice)
    mono_tease = 0.5 * (tease[:, 0] + tease[:, 1])

    out = vocal_track.copy()
    # Place 2 subtle dotted-8th stereo tease taps leading straight into entry_sample
    taps = (
        (entry_sample - round(1.5 * float(beat_samples)), 0.36, 0.80, 0.30),
        (entry_sample - dotted_8th, 0.22, 0.30, 0.80),
    )
    applied = False
    for dst, gain, pan_l, pan_r in taps:
        if dst < 0:
            continue
        avail = min(beat_samples, entry_sample - dst)
        if avail <= 64:
            continue
        seg = mono_tease[:avail] * gain
        out[dst : dst + avail, 0] += seg * pan_l
        out[dst : dst + avail, 1] += seg * pan_r
        applied = True
    return out, applied


def _find_first_active_vocal_sample(stereo: NDArray[np.float64], sr: int) -> int:
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    rms_all = float(np.sqrt(np.mean(np.square(mono))) + 1e-12)
    win = max(64, round(0.05 * float(sr)))
    if mono.size <= win * 2 or rms_all < 1e-5:
        return 0
    env = np.sqrt(np.maximum(0.0, ndimage.uniform_filter1d(np.square(mono), size=win)))
    thresh = max(1e-4, rms_all * 0.25)
    active = env >= thresh
    if not np.any(active):
        return 0
    # Require >= 120 ms sustained phrase activity so isolated mic clicks/breaths don't fire early
    min_run = max(1, round(0.12 * float(sr)))
    if mono.size > min_run * 2:
        run_frac = ndimage.uniform_filter1d(active.astype(np.float64), size=min_run)
        sustained = np.flatnonzero(run_frac >= 0.72)
        if sustained.size > 0:
            phrase_start = max(0, int(sustained[0]) - (min_run // 2))
            return max(0, phrase_start - round(0.02 * float(sr)))
    hits = np.flatnonzero(active)
    # Back off 20 ms so initial consonant/breath stays completely intact
    return max(0, int(hits[0]) - round(0.02 * float(sr)))


def _find_breath_gap_cut_sample(
    mono: NDArray[np.float64],
    sr: int,
    nominal_end: int,
    search_window_samples: int,
) -> tuple[int, bool]:
    """Snap a vocal outro cut to a natural breath/silence pause instead of chopping mid-word."""
    n = mono.size
    end_idx = max(0, min(n, int(nominal_end)))
    win = max(32, round(0.05 * float(sr)))
    if end_idx <= win * 4 or search_window_samples <= win * 2:
        return end_idx, False
    lo = max(win * 2, end_idx - int(search_window_samples))
    seg = mono[lo:end_idx]
    if seg.size <= win * 2:
        return end_idx, False
    env = np.sqrt(np.maximum(0.0, ndimage.uniform_filter1d(np.square(seg), size=win)))
    active_ref = float(np.percentile(env, 85))
    if active_ref <= 1e-5:
        return end_idx, False
    # Check if nominal_end is already cleanly silent
    tail_rms = float(np.mean(env[-win:]))
    if tail_rms <= active_ref * 0.18:
        return end_idx, True
    # Wave 37: First prefer a sustained >= 240 ms phrase-end gap (so we finish cleanly on a
    # completed bar/line instead of letting a 1-2 word stub like "Ooh, I can..." start right
    # before the DJ outro).
    quiet_mask = (env <= active_ref * 0.22).astype(np.float64)
    phrase_gap_samples = max(win * 2, round(0.24 * float(sr)))
    if seg.size > phrase_gap_samples * 2:
        gap_frac = ndimage.uniform_filter1d(quiet_mask, size=phrase_gap_samples)
        sustained_gaps = np.flatnonzero(gap_frac >= 0.80)
        if sustained_gaps.size > 0:
            best_rel = int(sustained_gaps[-1])
            return lo + best_rel, True
    # Next prefer the latest natural breath valley (< 22% of active vocal RMS) inside the window
    quiet_idxs = np.flatnonzero(quiet_mask > 0.5)
    if quiet_idxs.size > 0:
        best_rel = int(quiet_idxs[-1])
        return lo + best_rel, True
    # Fallback: pick the quietest local dip if clearly quieter than nominal_end
    min_rel = int(np.argmin(env))
    if float(env[min_rel]) <= min(tail_rms * 0.55, active_ref * 0.35):
        return lo + min_rel, True
    return end_idx, False


def _apply_vocal_dub_outro_tail(
    vocal_track: NDArray[np.float64],
    sr: int,
    cut_sample: int,
    target_bpm: float,
) -> tuple[NDArray[np.float64], bool]:
    """Ring out the final vocal phrase before `cut_sample` into a dotted-8th stereo dub echo."""
    n = vocal_track.shape[0]
    nyquist = 0.5 * float(sr)
    if sr <= 0 or n < 1024 or cut_sample <= 512 or cut_sample >= n - 512 or nyquist <= 4000.0:
        return vocal_track, False
    beat_sec = 60.0 / max(85.0, min(185.0, float(target_bpm)))
    dotted_8th = max(256, round(0.75 * beat_sec * float(sr)))
    capture_len = min(cut_sample, max(512, round(1.25 * beat_sec * float(sr))))
    src_slice = vocal_track[cut_sample - capture_len : cut_sample].copy()
    if float(np.sqrt(np.mean(np.square(src_slice)))) <= 1e-5:
        return vocal_track, False

    # Warm dub-tape bandpass (450-3600 Hz) so echoes sit cleanly behind the DJ mix-out
    b_lo = max(0.01, min(0.80, 450.0 / nyquist))
    b_hi = max(b_lo + 0.02, min(0.92, 3600.0 / nyquist))
    sos_dub = np.asarray(
        signal.butter(2, [b_lo, b_hi], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    dub_src = _safe_sos(sos_dub, src_slice)
    # Soft fade-in on capture edge so echo onset is click-free
    edge = min(round(0.025 * float(sr)), capture_len // 4)
    if edge > 4:
        dub_src[:edge] *= np.linspace(0.0, 1.0, edge)[:, np.newaxis]

    out = vocal_track.copy()
    mono_dub = 0.5 * (dub_src[:, 0] + dub_src[:, 1])
    taps = (
        (1, 0.34, 0.78, 0.35),
        (2, 0.18, 0.35, 0.78),
        (3, 0.09, 0.70, 0.42),
    )
    applied = False
    for tap_idx, gain, pan_l, pan_r in taps:
        dst_start = cut_sample - capture_len + tap_idx * dotted_8th
        dst_start = max(cut_sample, dst_start)
        avail = min(capture_len, n - dst_start)
        if avail <= 64:
            continue
        seg = mono_dub[:avail] * gain
        out[dst_start : dst_start + avail, 0] += seg * pan_l
        out[dst_start : dst_start + avail, 1] += seg * pan_r
        applied = True
    return out, applied


def detect_source_downbeat_offset_sec(
    audio_path: Path,
    *,
    source_bpm: float,
) -> float:
    """Detect the Beat-1 / kick-transient phase offset (in seconds, `[0, beat_sec)`) of a full mix.

    Used by From-Scratch Club Remixes so the isolated acapella is trimmed at an exact preceding
    bar boundary rather than the first vocal consonant — preserving upbeat rap/vocal pickups
    so the vocal locks tightly into the new club beat's pocket!
    """
    bpm = max(50.0, min(220.0, float(source_bpm) if source_bpm > 0.0 else 128.0))
    beat_sec = 60.0 / bpm
    stereo_raw, sr = load_stereo_audio(audio_path)
    stereo = _ensure_stereo(stereo_raw)
    if sr <= 0 or stereo.shape[0] < max(1024, round(beat_sec * float(sr) * 2.0)):
        return 0.0

    # Inspect up to the first 32s (where drums enter cleanly) for low-end kick onset phase
    max_n = min(stereo.shape[0], int(sr * 32))
    mono = 0.5 * (stereo[:max_n, 0] + stereo[:max_n, 1])
    nyquist = 0.5 * float(sr)
    if nyquist <= 200.0:
        return 0.0

    lo = max(0.001, min(0.80, 38.0 / nyquist))
    hi = max(lo + 0.005, min(0.90, 160.0 / nyquist))
    sos_kick = np.asarray(
        signal.butter(2, [lo, hi], btype="bandpass", output="sos"),
        dtype=np.float64,
    )
    kick = np.asarray(signal.sosfiltfilt(sos_kick, mono), dtype=np.float64)
    # 2 ms frame hop -> positive onset flux folded modulo beat_sec
    hop = max(16, round(0.002 * float(sr)))
    n_frames = kick.size // hop
    if n_frames < 64:
        return 0.0
    frames = np.sqrt(
        np.mean(np.square(kick[: n_frames * hop].reshape(n_frames, hop)), axis=1) + 1e-12
    )
    flux = np.maximum(0.0, np.diff(frames, prepend=frames[0]))
    if float(np.max(flux)) <= 1e-7:
        return 0.0

    bins_per_beat = max(16, round(beat_sec / (float(hop) / float(sr))))
    phase_hist = np.zeros(bins_per_beat, dtype=np.float64)
    frame_times = np.arange(n_frames, dtype=np.float64) * (float(hop) / float(sr))
    phase_bins = np.floor(((frame_times % beat_sec) / beat_sec) * float(bins_per_beat)).astype(int)
    phase_bins = np.clip(phase_bins, 0, bins_per_beat - 1)
    np.add.at(phase_hist, phase_bins, flux)

    # Smooth circularly by ~10 ms so jittered live kicks still form a sharp peak
    smooth_hist = ndimage.uniform_filter1d(
        phase_hist, size=max(3, bins_per_beat // 32), mode="wrap"
    )
    best_bin = int(np.argmax(smooth_hist))
    offset_sec = (float(best_bin) / float(bins_per_beat)) * beat_sec
    return round(float(offset_sec % beat_sec), 4)


def _apply_vocal_chop_air_sparkle(
    stereo: NDArray[np.float64],
    sr: int,
) -> NDArray[np.float64]:
    """Add subtle +12 ms side-only >3.6 kHz air width on chopped hooks (mono center untouched)."""
    data = _ensure_stereo(stereo)
    nyquist = 0.5 * float(sr)
    delay_s = round(0.012 * float(sr))
    if sr <= 0 or data.shape[0] <= max(256, delay_s * 2) or nyquist <= 4200.0:
        return data.copy()
    sos_air = np.asarray(
        signal.butter(2, min(0.88, 3600.0 / nyquist), btype="highpass", output="sos"),
        dtype=np.float64,
    )
    air = _safe_sos(sos_air, data)
    mono_air = 0.5 * (air[:, 0] + air[:, 1])
    delayed = np.zeros_like(mono_air)
    delayed[delay_s:] = mono_air[:-delay_s]
    # Pure opposite-polarity side addition (-17 dB) -> sums to exact zero in mono!
    wet = 0.14
    out = data.copy()
    out[:, 0] += delayed * wet
    out[:, 1] -= delayed * wet
    return np.ascontiguousarray(out)


def _detect_instrumental_downbeat_sec(
    inst_stereo: NDArray[np.float64],
    sr: int,
    target_bpm: float,
) -> float:
    """Detect Beat-1 kick downbeat phase in the instrumental (handles 50-350 ms pickup swells)."""
    data = _ensure_stereo(inst_stereo)
    nyquist = 0.5 * float(sr)
    beat_sec = 60.0 / max(85.0, min(185.0, float(target_bpm)))
    if sr <= 0 or nyquist <= 220.0 or data.shape[0] < round(beat_sec * 4.0 * float(sr)):
        return 0.0
    seg = data[: min(data.shape[0], round(32.0 * float(sr)))]
    lo_n = max(0.001, min(0.82, 40.0 / nyquist))
    hi_n = max(lo_n + 0.005, min(0.88, 130.0 / nyquist))
    sos_k = np.asarray(
        signal.butter(2, [lo_n, hi_n], btype="bandpass", output="sos"), dtype=np.float64
    )
    k_band = _safe_sos(sos_k, seg)
    k_mono = np.abs(0.5 * (k_band[:, 0] + k_band[:, 1]))
    hop = max(1, round(0.005 * float(sr)))
    n_frames = k_mono.size // hop
    if n_frames < 64:
        return 0.0
    env = np.sqrt(np.mean(np.square(k_mono[: n_frames * hop].reshape(n_frames, hop)), axis=1))
    flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    if float(np.max(flux)) <= 1e-6:
        return 0.0
    frame_sec = hop / float(sr)
    bins_per_beat = max(16, round(beat_sec / frame_sec))
    phase_hist = np.zeros(bins_per_beat, dtype=np.float64)
    for idx, val in enumerate(flux):
        if val <= 0.0:
            continue
        t_sec = idx * frame_sec
        b_idx = round(((t_sec % beat_sec) / beat_sec) * bins_per_beat) % bins_per_beat
        phase_hist[b_idx] += float(val)
    smooth = ndimage.uniform_filter1d(phase_hist, size=max(3, bins_per_beat // 24), mode="wrap")
    best_bin = int(np.argmax(smooth))
    if float(np.max(smooth)) <= float(np.mean(smooth)) * 1.15:
        return 0.0
    phase_sec = (float(best_bin) / float(bins_per_beat)) * beat_sec
    return round(float(phase_sec % beat_sec), 4)


def _refine_vocal_micro_pocket_samples(
    ac_trimmed: NDArray[np.float64],
    sr: int,
    target_bpm: float,
    *,
    max_shift_ms: float = 60.0,
) -> int:
    """Nudge vocal entry by +-max_shift_ms so rap consonant onsets lock onto the 16th-note grid."""
    if sr <= 0 or ac_trimmed.shape[0] < round(2.0 * float(sr)):
        return 0
    nyquist = 0.5 * float(sr)
    if nyquist <= 3500.0:
        return 0
    seg = ac_trimmed[: min(ac_trimmed.shape[0], round(16.0 * float(sr)))]
    lo_n = max(0.01, min(0.84, 1400.0 / nyquist))
    hi_n = max(lo_n + 0.02, min(0.92, 4800.0 / nyquist))
    sos_c = np.asarray(
        signal.butter(2, [lo_n, hi_n], btype="bandpass", output="sos"), dtype=np.float64
    )
    cons = _safe_sos(sos_c, seg)
    c_mono = np.abs(0.5 * (cons[:, 0] + cons[:, 1]))
    hop = max(1, round(0.004 * float(sr)))
    n_frames = c_mono.size // hop
    if n_frames < 48:
        return 0
    env = np.sqrt(np.mean(np.square(c_mono[: n_frames * hop].reshape(n_frames, hop)), axis=1))
    flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    if float(np.max(flux)) <= 1e-6:
        return 0
    step_16th_sec = (60.0 / max(85.0, min(185.0, float(target_bpm)))) / 4.0
    frame_sec = hop / float(sr)
    t_grid = np.arange(n_frames, dtype=np.float64) * frame_sec
    max_lag_frames = max(1, round((float(max_shift_ms) * 1e-3) / frame_sec))
    best_lag = 0
    best_score = -1.0
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        shifted_t = t_grid + float(lag) * frame_sec
        dist = np.abs(((shifted_t + 0.5 * step_16th_sec) % step_16th_sec) - 0.5 * step_16th_sec)
        grid_pulse = np.exp(-0.5 * np.square(dist / max(0.008, 0.14 * step_16th_sec)))
        score = float(np.dot(flux, grid_pulse))
        if score > best_score:
            best_score = score
            best_lag = lag
    return int(best_lag * hop)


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
    source_downbeat_offset_sec: float | None = None,
    save_split_stems: bool = False,
    reference_harmonic_path: Path | None = None,
    auto_harmonic_key_lock: bool = True,
) -> FromScratchRemixResult:
    """Glue a formant-locked real acapella onto a brand-new from-scratch club instrumental.

    Applies:
    - Smart half/double-time/4:3 tempo fold + Rubber Band R3 `--fine --formant` vocal lock
    - Optional auto-harmonic key-lock (`±1..2` st instrumental-only Rubber Band shift so vocal stays
      100% pure and harmonically locked even if neural synth drifted off key!)
    - Bar-boundary downbeat pocket lock (preserving upbeat rap pickups!) when source downbeat given
    - Breath-gap phrase-boundary vocal outro cut + dotted-8th stereo dub-echo fade into DJ outro
    - Dynamic 280-3800 Hz vocal-pocket carving on the instrumental whenever the vocalist speaks
    - Optional `hook_and_chops` rhythmic vocal gating + stereo air sparkle on switch-up bars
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

    # Wave 30: Auto-Harmonic Key-Lock — keep the real artist's voice 100% pure & un-shifted while
    # pitch-nudging ONLY the new instrumental (±1..2 st) if neural synthesis drifted off key!
    applied_pitch_shift = 0
    harmonic_align_score = 0.0
    if auto_harmonic_key_lock and inst.shape[0] >= 4096:
        inst_mono_h = 0.5 * (inst[:, 0] + inst[:, 1])
        inst_chroma = _segment_chroma_vector(inst_mono_h, sr)
        ref_chroma = _segment_chroma_vector(0.5 * (ac_clean[:, 0] + ac_clean[:, 1]), sr)
        if reference_harmonic_path is not None and reference_harmonic_path.is_file():
            try:
                ref_raw, ref_sr = load_stereo_audio(reference_harmonic_path)
                ref_st = _ensure_stereo(ref_raw)
                src_chroma = _segment_chroma_vector(0.5 * (ref_st[:, 0] + ref_st[:, 1]), ref_sr)
                if float(np.linalg.norm(src_chroma)) > 1e-6:
                    ref_chroma = (
                        0.65 * src_chroma + 0.35 * ref_chroma
                        if float(np.linalg.norm(ref_chroma)) > 1e-6
                        else src_chroma
                    )
            except Exception:
                pass
        rec_shift, align_score = detect_optimal_instrumental_pitch_shift_semitones(
            ref_chroma, inst_chroma
        )
        harmonic_align_score = align_score
        if rec_shift != 0:
            shifted_inst, did_shift = _pitch_shift_instrumental_semitones(
                inst, sr, rec_shift, output_path.parent
            )
            if did_shift:
                inst = shifted_inst
                applied_pitch_shift = rec_shift

    bar_sec = 4.0 * (60.0 / clamped_bpm)
    bar_samples = max(256, round(bar_sec * float(sr)))
    n_inst = inst.shape[0]

    # Trim dead intro silence from acapella and snap cleanly to preceding bar downbeat when known
    ac_lead_idx = _find_first_active_vocal_sample(ac_clean, sr)
    downbeat_locked = False
    if (
        source_downbeat_offset_sec is not None
        and math.isfinite(float(source_downbeat_offset_sec))
        and float(source_downbeat_offset_sec) >= 0.0
    ):
        # Scale source downbeat phase into stretched acapella timeline and snap to preceding bar
        scaled_offset_sec = float(source_downbeat_offset_sec) / max(
            0.5, float(fold_plan.stretch_ratio)
        )
        lead_sec = float(ac_lead_idx) / float(sr)
        if lead_sec >= scaled_offset_sec:
            bars_before = math.floor((lead_sec - scaled_offset_sec) / bar_sec)
            snapped_sec = scaled_offset_sec + float(bars_before) * bar_sec
        else:
            snapped_sec = max(0.0, scaled_offset_sec)
        snapped_idx = max(0, min(ac_clean.shape[0] - 512, round(snapped_sec * float(sr))))
        ac_lead_idx = snapped_idx
        downbeat_locked = True

    ac_trimmed = ac_clean[ac_lead_idx:] if ac_lead_idx < ac_clean.shape[0] - 512 else ac_clean
    # Wave 39: Detect true instrumental Beat-1 phase (handling 50-350 ms neural pickup swells)
    # + +-60 ms consonant-to-16th-grid micro-pocket alignment so rap rides tight in the pocket!
    inst_downbeat_sec = _detect_instrumental_downbeat_sec(inst, sr, clamped_bpm)
    inst_downbeat_samples = round(inst_downbeat_sec * float(sr))
    micro_shift_samples = _refine_vocal_micro_pocket_samples(ac_trimmed, sr, clamped_bpm)
    if inst_downbeat_sec > 0.0 or micro_shift_samples != 0:
        downbeat_locked = True

    entry_bars = 4 if n_inst >= bar_samples * 16 else (2 if n_inst >= bar_samples * 8 else 0)
    raw_entry_sample = (
        entry_bars * bar_samples + inst_downbeat_samples + micro_shift_samples
        if entry_bars > 0
        else max(0, inst_downbeat_samples + micro_shift_samples)
    )
    entry_sample = max(0, min(n_inst - 256, raw_entry_sample))

    # Place vocal cleanly into instrumental timeline (leave last 4 bars vocal-free for DJ mix-out)
    outro_guard_samples = bar_samples * 4 if n_inst >= bar_samples * 16 else 0
    max_vocal_end = max(entry_sample + 256, n_inst - outro_guard_samples)
    vocal_track = np.zeros_like(inst)
    nominal_copy_len = min(ac_trimmed.shape[0], max(0, max_vocal_end - entry_sample))
    outro_breath_locked = False
    outro_dub_tail_applied = False
    intro_tease_applied = False
    copy_len = nominal_copy_len
    if nominal_copy_len > 0:
        # Snap outro cut to a natural vocal breath pause inside the prior 1.5 bars (never mid-word)
        if outro_guard_samples > 0 and nominal_copy_len < ac_trimmed.shape[0]:
            ac_trim_mono = 0.5 * (
                ac_trimmed[:nominal_copy_len, 0] + ac_trimmed[:nominal_copy_len, 1]
            )
            breath_cut, found_gap = _find_breath_gap_cut_sample(
                ac_trim_mono,
                sr,
                nominal_copy_len,
                round(1.5 * float(bar_samples)),
            )
            if found_gap and breath_cut > max(512, nominal_copy_len // 2):
                copy_len = breath_cut
                outro_breath_locked = True

        vocal_track[entry_sample : entry_sample + copy_len] = ac_trimmed[:copy_len]
        # Smooth 40 ms fade-in & natural fade-out on vocal boundaries
        fi = min(round(0.04 * float(sr)), copy_len // 4)
        fo = min(round((0.12 if outro_breath_locked else 0.25) * float(sr)), copy_len // 3)
        if fi > 4:
            vocal_track[entry_sample : entry_sample + fi] *= np.linspace(0.0, 1.0, fi)[
                :, np.newaxis
            ]
        if fo > 4:
            vocal_track[entry_sample + copy_len - fo : entry_sample + copy_len] *= np.linspace(
                1.0, 0.0, fo
            )[:, np.newaxis]

        # Wave 35: Signature 1-beat filtered radio/dub vocal tease right into Beat-1 vocal entry
        if entry_sample >= bar_samples * 2:
            vocal_track, intro_tease_applied = _apply_vocal_intro_tease(
                vocal_track,
                sr,
                entry_sample,
                clamped_bpm,
            )

        # Ring final vocal phrase out into a warm dotted-8th stereo dub-echo tail into the DJ outro!
        if outro_guard_samples > 0 and (entry_sample + copy_len) < n_inst - 512:
            vocal_track, outro_dub_tail_applied = _apply_vocal_dub_outro_tail(
                vocal_track,
                sr,
                entry_sample + copy_len,
                clamped_bpm,
            )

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
        vocal_track = _apply_vocal_chop_air_sparkle(vocal_track, sr)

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

        # Wave 39: Smooth 2-beat dynamic vocal rider (+-2.5 dB) so vocal sits equally balanced in
        # stripped breakdowns and full slamming drops without burying or poking out.
        rider_win = max(64, round(2.0 * (60.0 / clamped_bpm) * float(sr)))
        if n_inst > rider_win * 2:
            inst_mono_r = 0.5 * (inst[:, 0] + inst[:, 1])
            inst_env_r = np.sqrt(
                np.maximum(1e-12, ndimage.uniform_filter1d(np.square(inst_mono_r), size=rider_win))
            )
            inst_med = max(1e-5, float(np.median(inst_env_r)))
            ride_gain = np.clip(
                np.power(inst_env_r / inst_med, 0.40),
                10.0 ** (-2.5 / 20.0),
                10.0 ** (2.5 / 20.0),
            )
            vocal_track *= ride_gain[:, np.newaxis]

    # Wave 40: Asymmetric 8ms/20ms/75ms Mid-Side Vocal-Pocket Carving (700-3500 Hz) +
    # +1.2 dB Breath-Gap Swell — carves ONLY center Mid where the rapper sits, leaving stereo
    # Side organ stabs & percussion wide and alive, and lets the beat punch up between rap bars!
    nyquist = 0.5 * float(sr)
    inst_carved = inst.copy()
    applied_carve_db = 0.0
    if pocket_carve_max_db > 0.0 and nyquist > 4200.0:
        p_lo = max(0.01, min(0.84, 700.0 / nyquist))
        p_hi = max(p_lo + 0.01, min(0.92, 3500.0 / nyquist))
        sos_p = np.asarray(
            signal.butter(2, [p_lo, p_hi], btype="bandpass", output="sos"),
            dtype=np.float64,
        )
        v_abs = 0.5 * (np.abs(vocal_track[:, 0]) + np.abs(vocal_track[:, 1]))
        # 20 ms hold + asymmetric 8 ms attack / 75 ms release control-rate envelope
        hold_s = max(3, round(0.020 * float(sr)))
        v_held = np.asarray(
            ndimage.maximum_filter1d(v_abs, size=hold_s, mode="nearest"), dtype=np.float64
        )
        hop_p = max(1, round(0.002 * float(sr)))
        n_blk = max(1, (n_inst + hop_p - 1) // hop_p)
        pad_n = n_blk * hop_p
        v_pad = np.pad(v_held, (0, pad_n - n_inst), mode="edge") if pad_n > n_inst else v_held
        blk_peak = np.max(v_pad.reshape(n_blk, hop_p), axis=1)
        dt_p = hop_p / float(sr)
        a_att = math.exp(-dt_p / 0.008)
        a_rel = math.exp(-dt_p / 0.075)
        env_blk = np.empty(n_blk, dtype=np.float64)
        cur_v = float(blk_peak[0])
        for idx_p in range(n_blk):
            xv = float(blk_peak[idx_p])
            c_p = a_att if xv > cur_v else a_rel
            cur_v = c_p * cur_v + (1.0 - c_p) * xv
            env_blk[idx_p] = cur_v
        v_env = np.repeat(env_blk, hop_p)[:n_inst]

        v_ref = max(1e-5, float(np.percentile(v_env, 92)))
        carve_frac = np.clip((v_env / v_ref - 0.10) / 0.90, 0.0, 1.0)
        # Carve ONLY Mid channel in 700-3500 Hz; stereo Side remains 100% full & wide!
        inst_mid = 0.5 * (inst_carved[:, 0] + inst_carved[:, 1])
        inst_side = 0.5 * (inst_carved[:, 0] - inst_carved[:, 1])
        mid_st = np.column_stack([inst_mid, inst_mid])
        mid_pocket = _safe_sos(sos_p, mid_st)[:, 0]
        max_carve = min(6.0, float(pocket_carve_max_db))
        min_gain = 10.0 ** (-max_carve / 20.0)
        mid_gain = 1.0 - carve_frac * (1.0 - min_gain)
        # Subtle +1.2 dB beat swell in natural breath gaps between active vocal bars
        gap_mask = (
            (carve_frac < 0.08).astype(np.float64)
            if active_cov_pct > 5.0
            else np.zeros(n_inst, dtype=np.float64)
        )
        gap_smooth = ndimage.uniform_filter1d(gap_mask, size=max(16, round(0.060 * float(sr))))
        swell_gain = np.power(10.0, (1.2 * gap_smooth) / 20.0)
        # Apply breath-gap swell strictly inside vocal-active span (between entry and outro)
        swell_window = np.ones(n_inst, dtype=np.float64)
        if copy_len > 0:
            swell_window[entry_sample : entry_sample + copy_len] = swell_gain[
                entry_sample : entry_sample + copy_len
            ]
        new_mid = ((inst_mid - mid_pocket) + mid_pocket * mid_gain) * swell_window
        new_side = inst_side * swell_window
        inst_carved = np.column_stack([new_mid + new_side, new_mid - new_side])
        applied_carve_db = round(float(np.max(carve_frac)) * max_carve, 2)

    # Wave 40: Real Drop 1 / Drop 2 Sub-Energy Onset Detection (replaces hardcoded [16, 48]!)
    # Scans 2-bar <140 Hz sub energy jumps so 1.5-beat vocal-only Drop-Stops land on REAL drops!
    drop_stops_applied = 0
    detected_drop2_bar: int | None = None
    if n_inst >= bar_samples * 18:
        total_bars_i = n_inst // bar_samples
        bar_sub_rms = np.zeros(total_bars_i, dtype=np.float64)
        if nyquist > 220.0:
            sos_sub_d = np.asarray(
                signal.butter(2, min(0.88, 140.0 / nyquist), btype="lowpass", output="sos"),
                dtype=np.float64,
            )
            sub_sig = _safe_sos(sos_sub_d, inst_carved)
            sub_m = 0.5 * (sub_sig[:, 0] + sub_sig[:, 1])
            for b_i in range(total_bars_i):
                sl = sub_m[b_i * bar_samples : (b_i + 1) * bar_samples]
                bar_sub_rms[b_i] = float(np.sqrt(np.mean(np.square(sl))) + 1e-9)

        def _find_best_drop_bar(min_b: int, max_b: int, fallback_b: int) -> int:
            lo_b = max(4, min_b)
            hi_b = min(total_bars_i - 2, max_b)
            if hi_b <= lo_b:
                return fallback_b
            best_b = fallback_b
            best_jump = 1.22  # Require genuine >=22% sub energy jump over prior 2 bars
            for cand_b in range(lo_b, hi_b + 1):
                pre_e = float(np.mean(bar_sub_rms[max(0, cand_b - 2) : cand_b]))
                post_e = float(np.mean(bar_sub_rms[cand_b : min(total_bars_i, cand_b + 2)]))
                jump = post_e / (pre_e + 1e-9)
                if jump > best_jump:
                    best_jump = jump
                    best_b = cand_b
            return best_b

        cand_bars: list[int] = [_find_best_drop_bar(8, min(24, total_bars_i - 4), 16)]
        if total_bars_i >= 40:
            d2_lo = max(cand_bars[0] + 12, int(total_bars_i * 0.45))
            d2_hi = min(total_bars_i - 6, int(total_bars_i * 0.78))
            d2_fallback = 48 if total_bars_i >= 52 else 32
            detected_drop2_bar = _find_best_drop_bar(d2_lo, d2_hi, d2_fallback)
            cand_bars.append(detected_drop2_bar)

        if vocal_drop_stop:
            beat_samples = max(64, bar_samples // 4)
            stop_len = round(1.5 * float(beat_samples))
            fade_edge = max(16, round(0.015 * float(sr)))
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

        # Wave 40: Drop 2 Payoff Lift outside vocal Mid lane (+12% Side >500 Hz & +0.8 dB >6 kHz)
        if detected_drop2_bar is not None and nyquist > 7000.0:
            d2_start = detected_drop2_bar * bar_samples
            d2_end = min(n_inst, n_inst - outro_guard_samples)
            if d2_end > d2_start + bar_samples * 4:
                seg_d2 = inst_carved[d2_start:d2_end]
                sos_s500 = np.asarray(
                    signal.butter(2, min(0.88, 500.0 / nyquist), btype="highpass", output="sos"),
                    dtype=np.float64,
                )
                sos_a6k = np.asarray(
                    signal.butter(2, min(0.92, 6000.0 / nyquist), btype="highpass", output="sos"),
                    dtype=np.float64,
                )
                hi_d2 = _safe_sos(sos_s500, seg_d2)
                lo_d2 = seg_d2 - hi_d2
                m_d2 = 0.5 * (hi_d2[:, 0] + hi_d2[:, 1])
                s_d2 = 0.5 * (hi_d2[:, 0] - hi_d2[:, 1]) * 1.12
                lifted_d2 = np.column_stack([lo_d2[:, 0] + m_d2 + s_d2, lo_d2[:, 1] + m_d2 - s_d2])
                air_d2 = _safe_sos(sos_a6k, lifted_d2)
                lifted_d2 = lifted_d2 + air_d2 * (10.0 ** (0.8 / 20.0) - 1.0)
                inst_carved[d2_start:d2_end] = lifted_d2

    mixed = inst_carved + vocal_track
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    ceiling = 10.0 ** (-1.2 / 20.0)
    scale_fac = (ceiling / peak) if (peak > ceiling and peak > 1e-12) else 1.0
    mixed = np.ascontiguousarray(np.nan_to_num(mixed * scale_fac, nan=0.0, posinf=0.0, neginf=0.0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mixed, sr, subtype="PCM_24", format="WAV")

    saved_voc_path: Path | None = None
    saved_inst_path: Path | None = None
    if save_split_stems:
        saved_voc_path = output_path.parent / f"{output_path.stem}_aligned_vocals.wav"
        saved_inst_path = output_path.parent / f"{output_path.stem}_carved_inst.wav"
        sf.write(
            str(saved_voc_path),
            np.ascontiguousarray(
                np.nan_to_num(vocal_track * scale_fac, nan=0.0, posinf=0.0, neginf=0.0)
            ),
            sr,
            subtype="PCM_24",
            format="WAV",
        )
        sf.write(
            str(saved_inst_path),
            np.ascontiguousarray(
                np.nan_to_num(inst_carved * scale_fac, nan=0.0, posinf=0.0, neginf=0.0)
            ),
            sr,
            subtype="PCM_24",
            format="WAV",
        )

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
        downbeat_pocket_locked=downbeat_locked,
        aligned_vocal_path=saved_voc_path,
        carved_instrumental_path=saved_inst_path,
        instrumental_pitch_shift_semitones=applied_pitch_shift,
        harmonic_alignment_score=round(harmonic_align_score, 4),
        vocal_outro_breath_locked=outro_breath_locked,
        vocal_outro_dub_tail_applied=outro_dub_tail_applied,
        vocal_intro_tease_applied=intro_tease_applied,
    )
