"""Self-Diagnosing Club Groove DNA & Booly Uniqueness Analyzer (Wave 19).

Measures quantifiable rhythmic/spectral groove physics of top House, Tech House,
UK Garage, Speed Garage, and Bass House tracks (plus optional user reference tracks
in `Audio-swarm/References`), compares every generated candidate against its target
genre groove + Booly Signature Uniqueness window, explicitly diagnoses *why* a track
isn't outputting the desired groove, and emits concrete self-healing mutations for
the next Autopilot Critic attempt (`$0` GPU, pure NumPy/SciPy, `<150 ms` CPU).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndimage  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer import load_stereo_audio

DEFAULT_GROOVE_DNA_PATH = Path("config/groove_reference_dna.yaml")


@dataclass(frozen=True)
class GenreGrooveBlueprint:
    """Target club groove physics and Booly Signature Twist for one dance genre."""

    genre: str
    label: str
    bpm_min: float
    bpm_max: float
    sweet_bpm: float
    swing_min: float
    swing_max: float
    min_offbeat_syncopation: float
    min_low_band_pulse_depth: float
    max_harmonic_clutter_raw: float
    max_harmonic_clutter_balanced: float
    min_drop_energy_contrast: float
    min_bass_flux_100_500hz: float
    crest_min_db: float
    crest_max_db: float
    core_groove_techniques: tuple[str, ...]
    booly_signature_twist: str


@dataclass(frozen=True)
class ClubGroovePhysics:
    """Deterministic DSP groove physics measured on a stereo audio file."""

    bpm_used: float
    offbeat_syncopation_ratio: float  # 0.0 - 1.0 (higher = richer 2-step/offbeat pocket)
    low_band_pulse_depth: float  # 0.0 - 1.0 (higher = punchy kick-sub pocket vs flat drone)
    harmonic_clutter_ratio: float  # 0.0 - 1.0 (higher = sustained tonal pad/chord dominance)
    bass_movement_flux: float  # 0.0 - 1.0 (100-500 Hz modulation / wobble / riff movement)
    drop_energy_contrast: float  # >= 1.0 (peak 4-bar RMS vs quietest active 4-bar RMS)
    measured_duration_sec: float
    whiplash_start_sec: float | None = None
    whiplash_end_sec: float | None = None
    whiplash_sustain_ratio: float = 0.0
    four_on_floor_kick_regularity: float = 0.65
    kick_min_beat_ratio: float = 0.55
    backbeat_24_vs_beat3_ratio: float = 1.40
    spectral_centroid_hz: float = 1800.0
    sub_to_mid_db: float = 6.0
    # Wave 41: 4 deterministic CDJ-3000 / Club PA AI-giveaway telemetry metrics
    high_mid_transient_crest: float = 2.40
    pre_drop_sub_release_ratio: float = 0.65
    phrase_energy_std: float = 0.14
    vocal_wall_density: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return {
            "bpm_used": round(self.bpm_used, 2),
            "offbeat_syncopation_ratio": round(self.offbeat_syncopation_ratio, 3),
            "low_band_pulse_depth": round(self.low_band_pulse_depth, 3),
            "harmonic_clutter_ratio": round(self.harmonic_clutter_ratio, 3),
            "bass_movement_flux": round(self.bass_movement_flux, 3),
            "drop_energy_contrast": round(self.drop_energy_contrast, 3),
            "measured_duration_sec": round(self.measured_duration_sec, 2),
            "whiplash_start_sec": self.whiplash_start_sec,
            "whiplash_end_sec": self.whiplash_end_sec,
            "whiplash_sustain_ratio": round(self.whiplash_sustain_ratio, 3),
            "four_on_floor_kick_regularity": round(self.four_on_floor_kick_regularity, 3),
            "kick_min_beat_ratio": round(self.kick_min_beat_ratio, 3),
            "backbeat_24_vs_beat3_ratio": round(self.backbeat_24_vs_beat3_ratio, 3),
            "spectral_centroid_hz": round(self.spectral_centroid_hz, 1),
            "sub_to_mid_db": round(self.sub_to_mid_db, 2),
            "high_mid_transient_crest": round(self.high_mid_transient_crest, 3),
            "pre_drop_sub_release_ratio": round(self.pre_drop_sub_release_ratio, 3),
            "phrase_energy_std": round(self.phrase_energy_std, 3),
            "vocal_wall_density": round(self.vocal_wall_density, 3),
        }


@dataclass(frozen=True)
class ReferenceGrooveProfile:
    """Aggregate groove physics distilled from 1+ real reference tracks (copyright-free stats)."""

    genre: str
    reference_count: int
    mean_offbeat_syncopation: float
    mean_low_band_pulse_depth: float
    mean_harmonic_clutter: float
    mean_bass_movement_flux: float
    mean_drop_energy_contrast: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "genre": self.genre,
            "reference_count": int(self.reference_count),
            "mean_offbeat_syncopation": round(self.mean_offbeat_syncopation, 3),
            "mean_low_band_pulse_depth": round(self.mean_low_band_pulse_depth, 3),
            "mean_harmonic_clutter": round(self.mean_harmonic_clutter, 3),
            "mean_bass_movement_flux": round(self.mean_bass_movement_flux, 3),
            "mean_drop_energy_contrast": round(self.mean_drop_energy_contrast, 3),
        }


@dataclass(frozen=True)
class GrooveGap:
    """One concrete, explainable mismatch between candidate audio and target club groove."""

    symptom: str
    severity: str  # "high" | "medium"
    why_it_failed: str
    auto_fix_action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "symptom": self.symptom,
            "severity": self.severity,
            "why_it_failed": self.why_it_failed,
            "auto_fix_action": self.auto_fix_action,
        }


@dataclass(frozen=True)
class GrooveAutoFix:
    """Actionable mutation bundle applied automatically on the next Autopilot attempt."""

    prompt_addendum: str = ""
    negative_addendum: str = ""
    force_melodic_density: str | None = None
    force_vocal_mode: str | None = None
    remix_strength_delta: float = 0.0
    lora_scale_delta: float = 0.0
    escalate_engine: str | None = None
    retake_at_sec: float | None = None
    retake_end_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_addendum": self.prompt_addendum,
            "negative_addendum": self.negative_addendum,
            "force_melodic_density": self.force_melodic_density,
            "force_vocal_mode": self.force_vocal_mode,
            "remix_strength_delta": round(self.remix_strength_delta, 3),
            "lora_scale_delta": round(self.lora_scale_delta, 3),
            "escalate_engine": self.escalate_engine,
            "retake_at_sec": self.retake_at_sec,
            "retake_end_sec": self.retake_end_sec,
        }


@dataclass(frozen=True)
class GrooveDiagnosticReport:
    """Complete self-diagnosing groove + Booly uniqueness report for Critic & Autopilot."""

    target_genre: str
    blueprint_label: str
    is_on_target: bool
    groove_match_score: float  # 0.0 - 10.0
    uniqueness_signature_score: float  # 0.0 - 10.0
    physics: ClubGroovePhysics
    diagnosed_gaps: tuple[GrooveGap, ...] = ()
    why_not_on_target_summary: str = ""
    booly_signature_twist: str = ""
    recommended_auto_fix: GrooveAutoFix = field(default_factory=GrooveAutoFix)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_genre": self.target_genre,
            "blueprint_label": self.blueprint_label,
            "is_on_target": bool(self.is_on_target),
            "groove_match_score": round(self.groove_match_score, 2),
            "uniqueness_signature_score": round(self.uniqueness_signature_score, 2),
            "physics": self.physics.to_dict(),
            "diagnosed_gaps": [g.to_dict() for g in self.diagnosed_gaps],
            "why_not_on_target_summary": self.why_not_on_target_summary,
            "booly_signature_twist": self.booly_signature_twist,
            "recommended_auto_fix": self.recommended_auto_fix.to_dict(),
        }


def normalize_groove_genre(raw_genre: str) -> str:
    """Map genre aliases (e.g. 'bass_house', 'deep_house', '2step') to canonical groove DNA."""
    val = str(raw_genre or "uk_garage").strip().lower().replace("-", "_").replace(" ", "_")
    if val in ("uk_garage", "ukg", "2step", "2_step", "garage"):
        return "uk_garage"
    if val in ("tech_house", "techhouse", "minimal_tech", "deep_tech"):
        return "tech_house"
    if val in ("house", "jackin_house", "deep_house", "club_house", "uk_house"):
        return "house"
    if val in ("speed_garage", "speedgarage"):
        return "speed_garage"
    if val in ("bassline", "bass_house", "basshouse", "uk_bass", "sheffield_bassline"):
        return "bassline"
    return "uk_garage"


@lru_cache(maxsize=4)
def load_groove_blueprints(path: Path = DEFAULT_GROOVE_DNA_PATH) -> dict[str, GenreGrooveBlueprint]:
    """Load Club Groove Reference DNA blueprints from YAML with deterministic fallback."""
    blueprints: dict[str, GenreGrooveBlueprint] = {}
    if path.is_file():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        raw_genres = raw.get("genres") if isinstance(raw, Mapping) else {}
        if isinstance(raw_genres, Mapping):
            for key, entry in raw_genres.items():
                if not isinstance(entry, Mapping):
                    continue
                bpm_r = entry.get("bpm_range") or [126.0, 136.0]
                sw_r = entry.get("swing_pct_range") or [53.0, 60.0]
                cr_r = entry.get("target_crest_db_range") or [8.5, 12.5]
                techs = entry.get("core_groove_techniques") or []
                blueprints[str(key).strip().lower()] = GenreGrooveBlueprint(
                    genre=str(key).strip().lower(),
                    label=str(entry.get("label") or key),
                    bpm_min=float(bpm_r[0]),
                    bpm_max=float(bpm_r[1]),
                    sweet_bpm=float(entry.get("sweet_bpm", 132.0)),
                    swing_min=float(sw_r[0]),
                    swing_max=float(sw_r[1]),
                    min_offbeat_syncopation=float(entry.get("min_offbeat_syncopation", 0.26)),
                    min_low_band_pulse_depth=float(entry.get("min_low_band_pulse_depth", 0.24)),
                    max_harmonic_clutter_raw=float(entry.get("max_harmonic_clutter_raw", 0.62)),
                    max_harmonic_clutter_balanced=float(
                        entry.get("max_harmonic_clutter_balanced", 0.75)
                    ),
                    min_drop_energy_contrast=float(entry.get("min_drop_energy_contrast", 1.15)),
                    min_bass_flux_100_500hz=float(entry.get("min_bass_flux_100_500hz", 0.12)),
                    crest_min_db=float(cr_r[0]),
                    crest_max_db=float(cr_r[1]),
                    core_groove_techniques=tuple(str(t).strip() for t in techs if str(t).strip()),
                    booly_signature_twist=" ".join(
                        str(entry.get("booly_signature_twist") or "").split()
                    ),
                )
    if "uk_garage" not in blueprints:
        blueprints["uk_garage"] = GenreGrooveBlueprint(
            genre="uk_garage",
            label="UK Garage",
            bpm_min=129.0,
            bpm_max=138.0,
            sweet_bpm=134.0,
            swing_min=55.0,
            swing_max=63.0,
            min_offbeat_syncopation=0.30,
            min_low_band_pulse_depth=0.22,
            max_harmonic_clutter_raw=0.66,
            max_harmonic_clutter_balanced=0.78,
            min_drop_energy_contrast=1.15,
            min_bass_flux_100_500hz=0.13,
            crest_min_db=8.8,
            crest_max_db=13.0,
            core_groove_techniques=("Skipped 2-step kick/snare pocket with swung hats",),
            booly_signature_twist=(
                "Keep London 2-step swing with grittier analog bass harmonics and "
                "an unexpected Drop 2 switchup."
            ),
        )
    return blueprints


def get_groove_blueprint(
    genre: str,
    *,
    dna_path: Path = DEFAULT_GROOVE_DNA_PATH,
) -> GenreGrooveBlueprint:
    """Return the canonical `GenreGrooveBlueprint` for House/Tech House/UKG/Bass House."""
    table = load_groove_blueprints(dna_path)
    norm = normalize_groove_genre(genre)
    return table.get(norm, table["uk_garage"])


def _safe_band_filter(
    mono: NDArray[np.float64],
    sr: int,
    *,
    cutoff_hz: float | tuple[float, float],
    btype: str,
) -> NDArray[np.float64]:
    nyquist = 0.5 * float(sr)
    if mono.size <= 64 or nyquist <= 120.0:
        return mono.copy()
    if isinstance(cutoff_hz, tuple):
        lo = max(0.002, min(0.88, cutoff_hz[0] / nyquist))
        hi = max(lo + 0.01, min(0.95, cutoff_hz[1] / nyquist))
        wn: Any = [lo, hi]
    else:
        wn = max(0.002, min(0.95, float(cutoff_hz) / nyquist))
    sos = np.asarray(signal.butter(2, wn, btype=btype, output="sos"), dtype=np.float64)
    return np.asarray(signal.sosfiltfilt(sos, mono), dtype=np.float64)


def _detect_mid_track_genre_whiplash(
    mono: NDArray[np.float64],
    sr: int,
    *,
    section_sec: float = 8.0,
) -> tuple[float | None, float | None, float]:
    """Detect jarring mid-track breakdown genre whiplash between Drop 1 and Drop 2.

    Scans non-overlapping 8s sections strictly between the first active drop and
    the last active drop (avoiding false positives on DJ intros, pre-Drop-1 vocal
    builds, and DJ outros). Flags sustained tonal mid-band walls (e.g. cheesy
    stadium EDM chords, rock-guitar buildups, tropical marimba plucks) whose
    400-3500 Hz sustain spikes >= 2.6x above the track's own drop baseline while
    staying loud (>= 70% of drop mid RMS).
    """
    duration_sec = float(mono.size) / float(max(1, sr))
    if duration_sec < 48.0 or sr < 8000:
        return None, None, 0.0

    sec_samples = max(sr * 4, round(section_sec * float(sr)))
    hop = max(64, round(0.010 * float(sr)))
    sections: list[dict[str, float]] = []

    for start_idx in range(0, mono.size, sec_samples):
        seg = mono[start_idx : min(mono.size, start_idx + sec_samples)]
        if seg.size < sec_samples // 2:
            continue
        t0 = round(start_idx / float(sr), 2)
        t1 = round((start_idx + seg.size) / float(sr), 2)
        tot_rms = float(np.sqrt(np.mean(np.square(seg)) + 1e-18))
        sub_sig = _safe_band_filter(seg, sr, cutoff_hz=(30.0, 120.0), btype="bandpass")
        mid_sig = _safe_band_filter(seg, sr, cutoff_hz=(400.0, 3500.0), btype="bandpass")
        sub_rms = float(np.sqrt(np.mean(np.square(sub_sig)) + 1e-18))
        mid_rms = float(np.sqrt(np.mean(np.square(mid_sig)) + 1e-18))

        n_fr = mid_sig.size // hop
        if n_fr >= 16:
            m_frames = mid_sig[: n_fr * hop].reshape(n_fr, hop)
            m_rms_arr = np.sqrt(np.mean(np.square(m_frames), axis=1) + 1e-18)
            mid_sustain = float(
                np.clip(
                    float(np.percentile(m_rms_arr, 30.0))
                    / max(float(np.percentile(m_rms_arr, 90.0)), 1e-9),
                    0.0,
                    1.0,
                )
            )
        else:
            mid_sustain = 0.0

        sections.append(
            {
                "t0": t0,
                "t1": t1,
                "tot_rms": tot_rms,
                "sub_rms": sub_rms,
                "mid_rms": mid_rms,
                "mid_sustain": mid_sustain,
                "mid_to_sub": mid_rms / max(sub_rms, 1e-6),
            }
        )

    if len(sections) < 5:
        return None, None, 0.0

    max_sub = max(s["sub_rms"] for s in sections)
    max_tot = max(s["tot_rms"] for s in sections)
    if max_sub <= 1e-4 or max_tot <= 1e-4:
        return None, None, 0.0

    drop_indices = [
        idx
        for idx, s in enumerate(sections)
        if s["sub_rms"] >= 0.55 * max_sub and s["tot_rms"] >= 0.55 * max_tot
    ]
    if len(drop_indices) < 2:
        return None, None, 0.0

    first_drop = drop_indices[0]
    last_drop = drop_indices[-1]
    if last_drop - first_drop < 2:
        return None, None, 0.0

    drop_sustain_med = float(np.median([sections[i]["mid_sustain"] for i in drop_indices]))
    drop_mid_med = float(np.median([sections[i]["mid_rms"] for i in drop_indices]))
    drop_mid_sub_med = float(np.median([sections[i]["mid_to_sub"] for i in drop_indices]))

    sustain_threshold = max(0.24, drop_sustain_med * 2.6)
    mid_sub_threshold = max(0.24, drop_mid_sub_med * 1.20)
    flagged_indices: list[int] = []
    peak_ratio = 0.0
    for idx in range(first_drop + 1, last_drop):
        s = sections[idx]
        # Only inspect true interior breakdowns (strictly before the pre-outro tail < 70% dur)
        # where bright tonal mid-band energy rises relative to sub (not dark sub-drones).
        if (
            s["t0"] < 0.70 * duration_sec
            and s["mid_sustain"] >= sustain_threshold
            and s["mid_rms"] >= 0.70 * drop_mid_med
            and s["mid_to_sub"] >= mid_sub_threshold
        ):
            flagged_indices.append(idx)
            ratio = s["mid_sustain"] / max(drop_sustain_med, 0.05)
            peak_ratio = max(peak_ratio, ratio)

    if not flagged_indices:
        return None, None, 0.0

    # Group contiguous flagged indices and select the strongest whiplash span
    start_i = flagged_indices[0]
    end_i = flagged_indices[-1]
    # Include an immediately preceding tonal lead-in section (e.g. bright plucky riff)
    if (
        start_i - 1 > first_drop
        and sections[start_i - 1]["mid_to_sub"] >= max(0.32, drop_mid_sub_med * 1.65)
        and sections[start_i - 1]["mid_rms"] >= 0.85 * drop_mid_med
    ):
        start_i -= 1

    return (
        round(sections[start_i]["t0"], 2),
        round(sections[end_i]["t1"], 2),
        round(peak_ratio, 3),
    )


def measure_club_groove_physics(
    audio_path: Path,
    *,
    bpm: float | None = None,
) -> ClubGroovePhysics:
    """Deterministically measure rhythmic/spectral club groove physics (`<150 ms` CPU)."""
    stereo, sr = load_stereo_audio(audio_path)
    arr = np.nan_to_num(np.asarray(stereo, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mono = 0.5 * (arr[:, 0] + arr[:, 1]) if arr.ndim == 2 else arr
    duration_sec = float(mono.size) / float(max(1, sr))
    eff_bpm = max(85.0, min(185.0, float(bpm) if bpm and bpm > 0.0 else 132.0))

    if mono.size < max(1024, sr // 2) or float(np.max(np.abs(mono))) <= 1e-6:
        return ClubGroovePhysics(
            bpm_used=eff_bpm,
            offbeat_syncopation_ratio=0.0,
            low_band_pulse_depth=0.0,
            harmonic_clutter_ratio=0.0,
            bass_movement_flux=0.0,
            drop_energy_contrast=1.0,
            measured_duration_sec=duration_sec,
        )

    # Analyze a representative central window (up to 48s) for fast O(N) groove physics
    max_win = min(mono.size, int(sr) * 48)
    start_idx = max(0, (mono.size - max_win) // 2)
    seg = mono[start_idx : start_idx + max_win]

    # 1. Offbeat 16th-note syncopation ratio on >1.2 kHz percussive attacks
    perc_hf = _safe_band_filter(seg, sr, cutoff_hz=1200.0, btype="highpass")
    hop = max(64, round(0.010 * float(sr)))  # 10 ms frames
    n_frames = seg.size // hop
    if n_frames >= 32:
        hf_frames = np.abs(perc_hf[: n_frames * hop]).reshape(n_frames, hop)
        hf_env = np.sqrt(np.mean(np.square(hf_frames), axis=1) + 1e-18)
        onset_env = np.maximum(0.0, np.diff(hf_env, prepend=hf_env[0]))

        # Fold onset energy onto 16th-note beat grid anchored at strongest 4-beat phase
        step_sec = (60.0 / eff_bpm) / 4.0  # 16th note
        step_frames = max(1.0, step_sec / (hop / float(sr)))
        bar_frames = 16.0 * step_frames
        grid = np.zeros(16, dtype=np.float64)
        counts = np.zeros(16, dtype=np.float64)
        for idx in range(onset_env.size):
            slot = math.floor((idx % bar_frames) / step_frames) % 16
            grid[slot] += float(onset_env[idx])
            counts[slot] += 1.0
        grid = grid / np.maximum(counts, 1.0)
        # Rotate grid so strongest quarter-note pulse sits at beat 1 (slot 0)
        quarter_sums = [
            float(grid[p] + grid[(p + 4) % 16] + grid[(p + 8) % 16] + grid[(p + 12) % 16])
            for p in range(4)
        ]
        best_phase = int(np.argmax(quarter_sums))
        grid_aligned = np.roll(grid, -best_phase)

        onbeat_slots = (0, 4, 8, 12)
        offbeat_slots = (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15)
        onbeat_e = float(np.mean(grid_aligned[list(onbeat_slots)]))
        offbeat_e = float(np.mean(grid_aligned[list(offbeat_slots)]))
        seg_rms = float(np.sqrt(np.mean(np.square(seg))) + 1e-12)
        onset_strength = float(np.percentile(onset_env, 95.0)) / seg_rms
        perc_activity = float(np.clip(onset_strength / 0.06, 0.0, 1.0))
        raw_sync = offbeat_e / max(onbeat_e + offbeat_e, 1e-12)
        offbeat_syncopation = float(np.clip(raw_sync * perc_activity, 0.0, 1.0))
    else:
        offbeat_syncopation = 0.0

    # 2. Kick-Bass Low-Band Pulse Depth (<140 Hz breathing pocket vs static flat sub drone)
    low_band = _safe_band_filter(seg, sr, cutoff_hz=140.0, btype="lowpass")
    if n_frames >= 32:
        low_frames = low_band[: n_frames * hop].reshape(n_frames, hop)
        low_rms = np.sqrt(np.mean(np.square(low_frames), axis=1) + 1e-18)
        low_smooth = np.asarray(ndimage.uniform_filter1d(low_rms, size=3, mode="nearest"))
        p90 = float(np.percentile(low_smooth, 90.0))
        p20 = float(np.percentile(low_smooth, 20.0))
        low_pulse_depth = float(np.clip((p90 - p20) / max(p90, 1e-9), 0.0, 1.0))
    else:
        low_pulse_depth = 0.0

    # 3. Harmonic / Sustained Pad Clutter Index (250-3500 Hz sustained energy vs percussive)
    mid_band = _safe_band_filter(seg, sr, cutoff_hz=(250.0, 3500.0), btype="bandpass")
    if n_frames >= 32:
        mid_frames = mid_band[: n_frames * hop].reshape(n_frames, hop)
        mid_rms = np.sqrt(np.mean(np.square(mid_frames), axis=1) + 1e-18)
        # Sustained floor (30th percentile) vs transient peaks (90th percentile):
        # lush chord pads hold high continuous mid energy; percussive grooves breathe!
        mid_floor = float(np.percentile(mid_rms, 30.0))
        mid_peak = float(np.percentile(mid_rms, 90.0))
        mid_sustain_ratio = float(np.clip(mid_floor / max(mid_peak, 1e-9), 0.0, 1.0))
        # Also weight by mid share of total broadband energy
        total_e = float(np.mean(np.square(seg))) + 1e-18
        mid_share = float(np.clip(float(np.mean(np.square(mid_band))) / total_e, 0.0, 1.0))
        harmonic_clutter = float(np.clip(0.65 * mid_sustain_ratio + 0.35 * mid_share, 0.0, 1.0))
    else:
        harmonic_clutter = 0.0

    # 4. Bass Movement / Wobble Flux (100-500 Hz spectral envelope modulation)
    midbass = _safe_band_filter(seg, sr, cutoff_hz=(100.0, 500.0), btype="bandpass")
    if n_frames >= 32:
        mb_frames = midbass[: n_frames * hop].reshape(n_frames, hop)
        mb_rms = np.sqrt(np.mean(np.square(mb_frames), axis=1) + 1e-18)
        mb_mean = float(np.mean(mb_rms)) + 1e-9
        mb_delta = np.abs(np.diff(mb_rms))
        bass_flux = float(np.clip(float(np.mean(mb_delta)) / mb_mean, 0.0, 1.0))
    else:
        bass_flux = 0.0

    # 5. Drop-to-Breakdown Dynamic Contrast across 4-bar RMS windows on full track
    bar_samples = max(256, round(4.0 * (60.0 / eff_bpm) * float(sr)))
    win_4bar = min(mono.size, 4 * bar_samples)
    if mono.size >= 2 * win_4bar:
        win_rms_vals: list[float] = []
        for pos in range(0, mono.size - win_4bar + 1, bar_samples):
            w_rms = float(np.sqrt(np.mean(np.square(mono[pos : pos + win_4bar])) + 1e-18))
            if w_rms > 1e-4:
                win_rms_vals.append(w_rms)
        if len(win_rms_vals) >= 2:
            hi_rms = float(np.percentile(win_rms_vals, 90.0))
            lo_rms = float(np.percentile(win_rms_vals, 15.0))
            drop_contrast = float(np.clip(hi_rms / max(lo_rms, 1e-6), 1.0, 6.0))
        else:
            drop_contrast = 1.0
    else:
        drop_contrast = 1.0

    # 6. Section-by-section mid-track genre whiplash scan (between Drop 1 and Drop 2)
    whip_start, whip_end, whip_ratio = _detect_mid_track_genre_whiplash(mono, sr)

    # 7. Wave 38: 4-on-the-floor kick regularity, beats 2&4 vs beat-3 half-time snare ratio,
    #    spectral centroid, and sub-to-mid ratio (catches dubstep / broken 2-step drift)
    four_on_floor_reg = 0.65
    kick_min_beat = 0.55
    backbeat_24_ratio = 1.40
    spec_centroid_hz = 1800.0
    sub_to_mid_db = 6.0
    if n_frames >= 32 and sr >= 8000:
        step_sec_w = (60.0 / eff_bpm) / 4.0
        step_fr_w = max(1.0, step_sec_w / (hop / float(sr)))
        bar_fr_w = 16.0 * step_fr_w

        low_onset = np.maximum(0.0, np.diff(low_rms, prepend=low_rms[0]))
        low_grid = np.zeros(16, dtype=np.float64)
        low_cnt = np.zeros(16, dtype=np.float64)
        snare_band = _safe_band_filter(seg, sr, cutoff_hz=(1000.0, 5000.0), btype="bandpass")
        sn_frames = snare_band[: n_frames * hop].reshape(n_frames, hop)
        sn_rms = np.sqrt(np.mean(np.square(sn_frames), axis=1) + 1e-18)
        sn_onset = np.maximum(0.0, np.diff(sn_rms, prepend=sn_rms[0]))
        sn_grid = np.zeros(16, dtype=np.float64)

        for idx in range(low_onset.size):
            slot = math.floor((idx % bar_fr_w) / step_fr_w) % 16
            low_grid[slot] += float(low_onset[idx])
            sn_grid[slot] += float(sn_onset[idx])
            low_cnt[slot] += 1.0
        low_grid = low_grid / np.maximum(low_cnt, 1.0)
        sn_grid = sn_grid / np.maximum(low_cnt, 1.0)

        # Anchor quarter-note grid on strongest quarter-note pulse phase (0..3)
        kick_phase = int(np.argmax(low_grid)) % 4
        low_rot = np.roll(low_grid, -kick_phase)
        sn_rot = np.roll(sn_grid, -kick_phase)
        q_vals = np.array([low_rot[0], low_rot[4], low_rot[8], low_rot[12]], dtype=np.float64)
        tot_low_g = float(np.sum(low_rot))
        max_q = float(np.max(q_vals))
        if tot_low_g > 1e-9 and max_q > 1e-9:
            four_on_floor_reg = float(np.clip(float(np.sum(q_vals)) / tot_low_g, 0.0, 1.0))
            kick_min_beat = float(np.clip(float(np.min(q_vals)) / max_q, 0.0, 1.0))

        # Bar-phase-invariant 2&4 backbeat vs half-time beat-3 snare detector:
        # 4x4 UKG/House claps hit TWICE per bar (2 beats apart: pair (0,2) or pair (1,3)), so
        # the weaker beat of the active clap pair is strong (>= 55% of max snare) and beats the
        # off-pair beats. Half-time dubstep slams ONCE per bar (beat 3 only), so even the best
        # opposing pair has min(pair) << max(pair) (~0.05-0.30).
        sn_q = np.array([sn_rot[0], sn_rot[4], sn_rot[8], sn_rot[12]], dtype=np.float64)
        if float(np.max(sn_q)) > 1e-9:
            pair_a_min = min(float(sn_q[0]), float(sn_q[2]))
            pair_b_min = min(float(sn_q[1]), float(sn_q[3]))
            if pair_b_min >= pair_a_min:
                active_min = pair_b_min
                active_pair_sum = float(sn_q[1] + sn_q[3])
                other_max = max(float(sn_q[0]), float(sn_q[2]))
            else:
                active_min = pair_a_min
                active_pair_sum = float(sn_q[0] + sn_q[2])
                other_max = max(float(sn_q[1]), float(sn_q[3]))
            # Ratio combines paired symmetry (2 hits/bar vs 1 hit/bar) and pair dominance
            pair_symmetry = active_min / max(float(np.max(sn_q)), 1e-9)
            pair_dominance = (0.5 * active_pair_sum) / max(other_max, 1e-9)
            backbeat_24_ratio = float(np.clip(pair_symmetry * min(pair_dominance, 2.5), 0.0, 5.0))

        # Spectral centroid & sub-to-mid ratio (30-110 Hz vs 250-2000 Hz)
        fft_len = min(seg.size, sr * 8)
        fft_seg = seg[:fft_len] * np.hanning(fft_len)
        mag = np.abs(np.fft.rfft(fft_seg))
        psd = np.square(mag)
        freqs = np.fft.rfftfreq(fft_len, d=1.0 / float(sr))
        psd_sum = float(np.sum(psd))
        if psd_sum > 1e-12:
            spec_centroid_hz = float(np.sum(freqs * psd) / psd_sum)
            sub_e = float(np.sum(psd[(freqs >= 30.0) & (freqs <= 110.0)]))
            mid_e = float(np.sum(psd[(freqs >= 250.0) & (freqs <= 2000.0)]))
            sub_to_mid_db = float(
                np.clip(10.0 * math.log10(max(sub_e, 1e-12) / max(mid_e, 1e-12)), -18.0, 24.0)
            )

    # Wave 41: 4 deterministic CDJ-3000 / Club PA AI-giveaway telemetry metrics
    # 1. High-mid transient smear (2.5-6.0 kHz peak/median crest ratio; smeared AI hats < 1.65)
    high_mid_crest = 2.40
    if n_frames >= 32 and sr >= 14000:
        hm_sig = _safe_band_filter(seg, sr, cutoff_hz=(2500.0, 6000.0), btype="bandpass")
        hm_frames = hm_sig[: n_frames * hop].reshape(n_frames, hop)
        hm_rms = np.sqrt(np.mean(np.square(hm_frames), axis=1) + 1e-18)
        hm_med = float(np.percentile(hm_rms, 50.0))
        hm_p95 = float(np.percentile(hm_rms, 95.0))
        if hm_med > 1e-6:
            high_mid_crest = float(np.clip(hm_p95 / hm_med, 1.0, 12.0))

    # 2. Fake build / no sub release (sub energy ratio in 2 bars right before peak drop bar)
    pre_drop_sub_release = 0.65
    bar_s_full = max(256, round(4.0 * (60.0 / eff_bpm) * float(sr)))
    total_bars_full = mono.size // bar_s_full
    if total_bars_full >= 12:
        sub_full = _safe_band_filter(mono, sr, cutoff_hz=140.0, btype="lowpass")
        b_sub = np.asarray(
            [
                float(
                    np.sqrt(
                        np.mean(np.square(sub_full[b * bar_s_full : (b + 1) * bar_s_full])) + 1e-18
                    )
                )
                for b in range(total_bars_full)
            ],
            dtype=np.float64,
        )
        # Scan opening 65% for peak drop bar after bar 4
        scan_end = max(6, round(0.65 * total_bars_full))
        peak_drop_b = 4 + int(np.argmax(b_sub[4:scan_end]))
        pre_sub_e = float(np.mean(b_sub[max(0, peak_drop_b - 2) : peak_drop_b]))
        drop_sub_e = float(np.mean(b_sub[peak_drop_b : min(total_bars_full, peak_drop_b + 2)]))
        if drop_sub_e > 1e-6:
            pre_drop_sub_release = float(np.clip(pre_sub_e / drop_sub_e, 0.0, 1.5))

    # 3. Static 16-bar / 8-bar energy flatness across body
    phrase_e_std = 0.14
    if total_bars_full >= 24:
        p_bars = 8
        n_p = total_bars_full // p_bars
        p_rms = np.asarray(
            [
                float(
                    np.sqrt(
                        np.mean(
                            np.square(mono[p * p_bars * bar_s_full : (p + 1) * p_bars * bar_s_full])
                        )
                        + 1e-18
                    )
                )
                for p in range(n_p)
            ],
            dtype=np.float64,
        )
        mean_p = float(np.mean(p_rms))
        if mean_p > 1e-6 and p_rms.size >= 3:
            phrase_e_std = float(np.clip(float(np.std(p_rms)) / mean_p, 0.0, 1.0))

    # 4. Unnatural wall-of-vocal density (fraction of 0.5s frames with unbroken center Mid energy)
    vocal_wall = 0.35
    if arr.ndim == 2 and arr.shape[1] >= 2 and seg.size >= sr * 4:
        seg_st = arr[start_idx : start_idx + max_win]
        mid_st = 0.5 * (seg_st[:, 0] + seg_st[:, 1])
        side_st = 0.5 * (seg_st[:, 0] - seg_st[:, 1])
        v_mid_s = _safe_band_filter(mid_st, sr, cutoff_hz=(320.0, 3200.0), btype="bandpass")
        v_side_s = _safe_band_filter(side_st, sr, cutoff_hz=(320.0, 3200.0), btype="bandpass")
        h_half = max(256, sr // 2)
        n_half = v_mid_s.size // h_half
        if n_half >= 6:
            vm_f = np.sqrt(
                np.mean(np.square(v_mid_s[: n_half * h_half].reshape(n_half, h_half)), axis=1)
                + 1e-18
            )
            vs_f = np.sqrt(
                np.mean(np.square(v_side_s[: n_half * h_half].reshape(n_half, h_half)), axis=1)
                + 1e-18
            )
            vf_f = np.sqrt(
                np.mean(np.square(mid_st[: n_half * h_half].reshape(n_half, h_half)), axis=1)
                + 1e-18
            )
            active_voc = ((vm_f / vf_f) >= 0.44) & ((vm_f / vs_f) >= 1.75)
            vocal_wall = float(np.mean(active_voc.astype(np.float64)))

    return ClubGroovePhysics(
        bpm_used=round(eff_bpm, 2),
        offbeat_syncopation_ratio=round(offbeat_syncopation, 3),
        low_band_pulse_depth=round(low_pulse_depth, 3),
        harmonic_clutter_ratio=round(harmonic_clutter, 3),
        bass_movement_flux=round(bass_flux, 3),
        drop_energy_contrast=round(drop_contrast, 3),
        measured_duration_sec=round(duration_sec, 2),
        whiplash_start_sec=whip_start,
        whiplash_end_sec=whip_end,
        whiplash_sustain_ratio=whip_ratio,
        four_on_floor_kick_regularity=round(four_on_floor_reg, 3),
        kick_min_beat_ratio=round(kick_min_beat, 3),
        backbeat_24_vs_beat3_ratio=round(backbeat_24_ratio, 3),
        spectral_centroid_hz=round(spec_centroid_hz, 1),
        sub_to_mid_db=round(sub_to_mid_db, 2),
        high_mid_transient_crest=round(high_mid_crest, 3),
        pre_drop_sub_release_ratio=round(pre_drop_sub_release, 3),
        phrase_energy_std=round(phrase_e_std, 3),
        vocal_wall_density=round(vocal_wall, 3),
    )


def extract_reference_groove_profile(
    reference_paths: Sequence[Path],
    *,
    target_genre: str = "uk_garage",
    bpm_hint: float | None = None,
) -> ReferenceGrooveProfile | None:
    """Distill copyright-free aggregate groove physics from 1+ real reference tracks."""
    valid_paths = [Path(p) for p in reference_paths if Path(p).is_file()]
    if not valid_paths:
        return None
    measured = [measure_club_groove_physics(p, bpm=bpm_hint) for p in valid_paths]
    return ReferenceGrooveProfile(
        genre=normalize_groove_genre(target_genre),
        reference_count=len(measured),
        mean_offbeat_syncopation=round(
            sum(m.offbeat_syncopation_ratio for m in measured) / len(measured), 3
        ),
        mean_low_band_pulse_depth=round(
            sum(m.low_band_pulse_depth for m in measured) / len(measured), 3
        ),
        mean_harmonic_clutter=round(
            sum(m.harmonic_clutter_ratio for m in measured) / len(measured), 3
        ),
        mean_bass_movement_flux=round(
            sum(m.bass_movement_flux for m in measured) / len(measured), 3
        ),
        mean_drop_energy_contrast=round(
            sum(m.drop_energy_contrast for m in measured) / len(measured), 3
        ),
    )


def diagnose_club_groove(
    audio_path: Path,
    *,
    target_genre: str = "uk_garage",
    melodic_density: str = "auto",
    vocal_mode: str = "auto",
    dsp_report: DSPAnalysisReport | None = None,
    clap2_anchor_sim: float | None = None,
    reference_profile: ReferenceGrooveProfile | None = None,
    dna_path: Path = DEFAULT_GROOVE_DNA_PATH,
    is_self_sculpt_polish: bool = False,
) -> GrooveDiagnosticReport:
    """Audit candidate audio against Genre Groove DNA + Booly Uniqueness with auto-fixes."""
    bp = get_groove_blueprint(target_genre, dna_path=dna_path)
    bpm_hint = (
        float(dsp_report.bpm)
        if dsp_report is not None and float(dsp_report.bpm) > 0.0
        else bp.sweet_bpm
    )
    physics = measure_club_groove_physics(audio_path, bpm=bpm_hint)

    # Blend 70% reference-vault groove physics + 30% genre blueprint when reference tracks exist
    min_sync = bp.min_offbeat_syncopation
    min_pulse = bp.min_low_band_pulse_depth
    min_flux = bp.min_bass_flux_100_500hz
    max_clutter = (
        bp.max_harmonic_clutter_raw
        if str(melodic_density or "").strip().lower() == "percussive_raw"
        else bp.max_harmonic_clutter_balanced
    )
    if reference_profile is not None and reference_profile.reference_count > 0:
        min_sync = round(
            0.70 * (reference_profile.mean_offbeat_syncopation * 0.82) + 0.30 * min_sync, 3
        )
        min_pulse = round(
            0.70 * (reference_profile.mean_low_band_pulse_depth * 0.82) + 0.30 * min_pulse, 3
        )
        min_flux = round(
            0.70 * (reference_profile.mean_bass_movement_flux * 0.80) + 0.30 * min_flux, 3
        )

    gaps: list[GrooveGap] = []
    prompt_fixes: list[str] = []
    neg_fixes: list[str] = []
    force_density: str | None = None
    force_vocal: str | None = None
    strength_delta = 0.0
    lora_delta = 0.0
    escalate_engine: str | None = None

    groove_score = 9.4
    uniqueness_score = 8.9

    # Check 1: Offbeat Syncopation / Pocket (catches robotic straight 4/4 on UKG/House)
    if physics.offbeat_syncopation_ratio < min_sync:
        deficit = min_sync - physics.offbeat_syncopation_ratio
        sev = "high" if deficit >= 0.12 else "medium"
        groove_score -= 1.8 if sev == "high" else 0.9
        gaps.append(
            GrooveGap(
                symptom="straight_robotic_groove",
                severity=sev,
                why_it_failed=(
                    f"Offbeat 16th syncopation is {physics.offbeat_syncopation_ratio:.2f} "
                    f"(< {bp.genre} target {min_sync:.2f}) — drums felt too straight/quantized "
                    "instead of an authentic swung club pocket."
                ),
                auto_fix_action=(
                    "Inject explicit swung 16th hi-hats, ghost rimshots, and syncopated snare "
                    "pocket + bump remix_strength by +0.06."
                ),
            )
        )
        prompt_fixes.append(
            f"Lock an authentic {bp.label} groove: pronounced swung 16th offbeat hi-hats, "
            "ghost rimshots, and human micro-timing pocket (zero robotic quantization)"
        )
        neg_fixes.append("robotic straight quantized drums, stiff flat beat")
        strength_delta += 0.06

    # Check 2: Kick-Bass Low-End Pocket Depth (catches smeared sub drones)
    if physics.low_band_pulse_depth < min_pulse:
        deficit = min_pulse - physics.low_band_pulse_depth
        sev = "high" if deficit >= 0.10 else "medium"
        groove_score -= 1.6 if sev == "high" else 0.8
        gaps.append(
            GrooveGap(
                symptom="flat_sub_drone_no_kick_pocket",
                severity=sev,
                why_it_failed=(
                    f"Low-band (<140 Hz) pulse depth is {physics.low_band_pulse_depth:.2f} "
                    f"(< target {min_pulse:.2f}) — kick and sub smeared together instead of "
                    "pumping cleanly in a club pocket."
                ),
                auto_fix_action=(
                    "Enforce punchy kick-sidechained mono sub-bass phrasing with clear space "
                    "between bass notes."
                ),
            )
        )
        prompt_fixes.append(
            "Tight punchy club kick carving clean space above a breathing sidechained mono sub-bass"
        )
        neg_fixes.append("muddy continuous sub drone, weak buried kick")

    # Check 3: Melodic / Pad Clutter Overload (catches ballad chord washes in raw club grooves)
    if physics.harmonic_clutter_ratio > max_clutter:
        excess = physics.harmonic_clutter_ratio - max_clutter
        sev = "high" if excess >= 0.12 else "medium"
        groove_score -= 1.7 if sev == "high" else 0.9
        gaps.append(
            GrooveGap(
                symptom="melodic_pad_overload",
                severity=sev,
                why_it_failed=(
                    f"Sustained mid-band harmonic clutter is {physics.harmonic_clutter_ratio:.2f} "
                    f"(> ceiling {max_clutter:.2f}) — track leaned too melodic/pad-heavy instead "
                    "of a raw percussive club groove."
                ),
                auto_fix_action=(
                    "Force melodic_density='percussive_raw', strip chord pads via negative CFG, "
                    "and center drums + bass dominance."
                ),
            )
        )
        force_density = "percussive_raw"
        prompt_fixes.append(
            "Strictly raw percussive groove-first club tool: drums and bassline carry 90% of the "
            "track with zero lush chord progressions or ballad pads"
        )
        neg_fixes.append(
            "lush Rhodes ballad chords, sustained synth pads, uplifting pop piano progressions"
        )

    # Check 4: Bass Movement / Wobble Flux (catches static boring low end)
    if physics.bass_movement_flux < min_flux:
        sev = "medium"
        groove_score -= 0.75
        gaps.append(
            GrooveGap(
                symptom="static_boring_bassline",
                severity=sev,
                why_it_failed=(
                    f"100-500 Hz bass movement flux is {physics.bass_movement_flux:.2f} "
                    f"(< target {min_flux:.2f}) — bassline lacked dynamic club modulation/bounce."
                ),
                auto_fix_action=(
                    "Inject dynamic LFO bass modulation, pitch slides, and Booly signature "
                    "Drop 2 bass switchup."
                ),
            )
        )
        prompt_fixes.append(
            "Dynamic modulated club bassline with expressive filter movement, tight note rests, "
            "and a gritty Drop 2 bass switchup"
        )

    # Check 5: Arrangement Drop Energy Contrast (only meaningful on >= 24s tracks)
    if (
        physics.measured_duration_sec >= 24.0
        and physics.drop_energy_contrast < bp.min_drop_energy_contrast
    ):
        groove_score -= 0.85
        gaps.append(
            GrooveGap(
                symptom="flat_energy_arc_no_drop",
                severity="medium",
                why_it_failed=(
                    f"Drop-to-breakdown contrast is {physics.drop_energy_contrast:.2f}x "
                    f"(< target {bp.min_drop_energy_contrast:.2f}x) — track stayed flat without "
                    "authentic club build tension and drop release."
                ),
                auto_fix_action=(
                    "Add stripped breakdown tension, 2-beat sub-cut pre-drop fakeout, and clear "
                    "Drop 1 -> Breakdown -> Drop 2 dynamic contrast."
                ),
            )
        )
        prompt_fixes.append(
            "Clear club arrangement tension-and-release: stripped build, brief vocal hook cue, "
            "heavy Drop 1, sparse breakdown, and harder Drop 2 switchup"
        )

    # Check 6: Booly Uniqueness / Anti-Clone Guard ("our sound, slightly different & unique")
    if not is_self_sculpt_polish and clap2_anchor_sim is not None and clap2_anchor_sim > 0.93:
        uniqueness_score = round(max(3.5, 9.0 - (clap2_anchor_sim - 0.90) * 45.0), 2)
        gaps.append(
            GrooveGap(
                symptom="too_clone_like_low_uniqueness",
                severity="high",
                why_it_failed=(
                    f"CLAP2 anchor similarity is {clap2_anchor_sim:.3f} (> 0.93) — output stayed "
                    "too close to reference instead of carrying our unique Booly club signature."
                ),
                auto_fix_action=(
                    "Increase remix_strength by +0.12, nudge LoRA scale -0.05 for fresh textures, "
                    "and inject Booly Signature Twist."
                ),
            )
        )
        prompt_fixes.append(bp.booly_signature_twist)
        strength_delta += 0.12
        lora_delta -= 0.05
    elif str(vocal_mode or "").strip().lower() in ("", "auto", "short_vocal_hook"):
        # Gently reward minimal vocal restraint for uniqueness
        uniqueness_score = round(min(9.8, uniqueness_score + 0.25), 2)
    else:
        uniqueness_score = round(min(9.8, uniqueness_score + 0.45), 2)

    # Check 7: Mid-track genre whiplash between Drop 1 and Drop 2 (e.g. cheesy rock-guitar/marimba)
    retake_start: float | None = None
    retake_end: float | None = None
    if (
        physics.whiplash_start_sec is not None
        and physics.whiplash_end_sec is not None
        and physics.whiplash_end_sec > physics.whiplash_start_sec + 1.0
    ):
        retake_start = round(float(physics.whiplash_start_sec), 2)
        retake_end = round(float(physics.whiplash_end_sec), 2)
        groove_score -= 2.4
        gaps.append(
            GrooveGap(
                symptom="mid_track_genre_whiplash",
                severity="high",
                why_it_failed=(
                    f"Mid-track section {retake_start:g}s-{retake_end:g}s spiked to "
                    f"{physics.whiplash_sustain_ratio:.1f}x sustained tonal mid-band density "
                    "between Drop 1 and Drop 2 — jarring genre whiplash (cheesy EDM chords, "
                    "plucky melody, or rock-guitar buildup) clashing with the dark club drops."
                ),
                auto_fix_action=(
                    f"Surgically repaint ONLY {retake_start:g}s-{retake_end:g}s into a stripped "
                    "dark percussive breakdown and block cheesy chords/guitars via negative CFG."
                ),
            )
        )
        prompt_fixes.append(
            f"Keep breakdown {retake_start:g}s-{retake_end:g}s strictly percussive and "
            f"cohesive in the same {bp.label} palette (no genre switch)"
        )
        neg_fixes.append("rock guitar, stadium EDM chords, tropical marimba, cheesy pop breakdown")

    # Check 8 & 9 (Wave 38): Half-time Dubstep / Broken 2-Step Drift Detector for 4x4 club genres
    canon_genre = normalize_groove_genre(target_genre)
    if canon_genre in ("uk_garage", "speed_garage") and physics.measured_duration_sec >= 12.0:
        is_halftime_snare = (
            physics.backbeat_24_vs_beat3_ratio < 0.72 and physics.offbeat_syncopation_ratio >= 0.05
        )
        is_dark_sub_rumble = physics.sub_to_mid_db > 12.5 and physics.spectral_centroid_hz < 1050.0
        if is_halftime_snare or is_dark_sub_rumble:
            groove_score -= 2.6
            gaps.append(
                GrooveGap(
                    symptom="halftime_dubstep_drift",
                    severity="high",
                    why_it_failed=(
                        f"Backbeat 2&4/beat-3 ratio is {physics.backbeat_24_vs_beat3_ratio:.2f}"
                        f" (sub/mid={physics.sub_to_mid_db:.1f} dB, centroid="
                        f"{physics.spectral_centroid_hz:.0f} Hz) — drifted into half-time dubstep "
                        "or dark 140 bass music instead of upbeat 2026 4x4 Nu-UKG."
                    ),
                    auto_fix_action=(
                        "Force relentless 4-on-the-floor kick on beats 1, 2, 3, and 4 with crisp "
                        "clap strictly on beats 2 & 4, bubbly FM organ bass, and anti-dubstep CFG."
                    ),
                )
            )
            prompt_fixes.append(
                "Strictly upbeat 2026 4x4 four-on-the-floor club kick on every beat with crisp "
                "clap on beats 2 and 4, bubbly rubbery FM organ bass — ZERO half-time dubstep"
            )
            neg_fixes.append(
                "dubstep, brostep, riddim, half-time snare, snare on beat 3, wobble bass, 2-step"
            )
        elif physics.kick_min_beat_ratio < 0.25 and physics.low_band_pulse_depth >= 0.25:
            groove_score -= 1.6
            gaps.append(
                GrooveGap(
                    symptom="broken_2step_missing_kick",
                    severity="medium",
                    why_it_failed=(
                        f"Minimum quarter-note kick ratio is {physics.kick_min_beat_ratio:.2f} "
                        "(< 0.25) — kick dropped out into a broken 2-step pattern instead of a "
                        "driving 4-on-the-floor modern UKG bounce."
                    ),
                    auto_fix_action=(
                        "Lock punchy 4-on-the-floor kick on beats 1, 2, 3, and 4 while keeping "
                        "UKG swing strictly on 16th hi-hats and shakers."
                    ),
                )
            )
            prompt_fixes.append(
                "Lock steady four-on-the-floor punchy club kick on beats 1, 2, 3, and 4 with "
                "swung 16th hi-hats on top — ZERO broken 2-step or missing beat-3 kicks"
            )
            neg_fixes.append("2-step beat, two-step, broken beat, missing kicks")

    # Checks 10-13 (Wave 41): 4 Deterministic CDJ-3000 / Club PA AI-Giveaway Detectors
    if physics.measured_duration_sec >= 12.0 and physics.high_mid_transient_crest < 1.65:
        groove_score -= 0.7
        gaps.append(
            GrooveGap(
                symptom="high_mid_transient_smear",
                severity="medium",
                why_it_failed=(
                    f"2.5-6 kHz transient crest is {physics.high_mid_transient_crest:.2f} "
                    "(< 1.65) — hi-hats and claps sound smeared/phasey on club PA tweeters."
                ),
                auto_fix_action=(
                    "Tighten 909 hi-hat and clap transient snap and suppress sustained metallic "
                    "diffusion wash in 2.5-6 kHz."
                ),
            )
        )
        prompt_fixes.append("Razor-crisp dry 909 hi-hat and clap transients with zero smeared wash")
        neg_fixes.append("smeared hi-hats, metallic cymbal wash, phasey percussion")

    if physics.measured_duration_sec >= 32.0 and physics.pre_drop_sub_release_ratio >= 0.90:
        groove_score -= 0.6
        gaps.append(
            GrooveGap(
                symptom="fake_build_no_sub_release",
                severity="medium",
                why_it_failed=(
                    f"Pre-drop 2-bar sub ratio is {physics.pre_drop_sub_release_ratio:.2f} "
                    "(>= 0.90) — build kept sub blasting into Beat 1 with no tension release."
                ),
                auto_fix_action=(
                    "High-pass the final 2 bars of the build and carve a crisp 1-beat silence "
                    "before Drop 1 so Beat 1 slams cleanly on club rigs."
                ),
            )
        )
        prompt_fixes.append("Clean 2-bar sub-bass HPF lift and 1-beat breath before Beat 1 drop")

    if physics.measured_duration_sec >= 48.0 and physics.phrase_energy_std < 0.045:
        groove_score -= 0.7
        gaps.append(
            GrooveGap(
                symptom="static_16bar_energy_flatness",
                severity="medium",
                why_it_failed=(
                    f"8-bar phrase energy std is {physics.phrase_energy_std:.3f} (< 0.045) — "
                    "arrangement stays flat like a copy-pasted loop with no DJ phrasing arc."
                ),
                auto_fix_action=(
                    "Add 8-bar percussion lifts, a real stripped breakdown, and an energetic "
                    "Drop 2 octave/hat switch-up."
                ),
            )
        )
        prompt_fixes.append(
            "Dynamic 8-bar phrase evolution with a real stripped breakdown and lifted Drop 2"
        )

    if (
        physics.measured_duration_sec >= 16.0
        and str(vocal_mode or "").strip().lower() not in ("instrumental_dub", "short_vocal_hook")
        and physics.vocal_wall_density >= 0.86
    ):
        groove_score -= 0.8
        gaps.append(
            GrooveGap(
                symptom="unnatural_vocal_breath_phrasing",
                severity="medium",
                why_it_failed=(
                    f"Center-Mid vocal wall density is {physics.vocal_wall_density:.2f} (>= 0.86) "
                    "— continuous wall-of-vocal singing without natural club breath pockets."
                ),
                auto_fix_action=(
                    "Switch to sparse 2-5 word build hooks or rhythmic micro-chops leaving "
                    "Drop 1 & Drop 2 breathing cleanly."
                ),
            )
        )
        force_vocal = "build_hook_only"
        prompt_fixes.append("Sparse minimal vocal hook with generous instrumental breath pockets")

    # Also ensure high-severity robotic/pad failures nudge vocal restraint cleanly
    high_gaps = [g for g in gaps if g.severity == "high"]
    if high_gaps and str(vocal_mode or "").strip().lower() not in (
        "build_hook_only",
        "micro_chops",
        "deadpan_mantra",
        "instrumental_dub",
    ):
        force_vocal = "build_hook_only"
    if len(high_gaps) >= 2:
        escalate_engine = "ace_step_15_xl_sft"

    groove_score = round(max(1.0, min(10.0, groove_score)), 2)
    is_on_target = len(high_gaps) == 0 and groove_score >= 7.6 and uniqueness_score >= 7.5

    if is_on_target:
        summary = (
            f"ON TARGET ({bp.label}): groove={groove_score:.1f}/10, "
            f"uniqueness={uniqueness_score:.1f}/10 "
            f"(sync={physics.offbeat_syncopation_ratio:.2f}, "
            f"pulse={physics.low_band_pulse_depth:.2f}, "
            f"clutter={physics.harmonic_clutter_ratio:.2f})."
        )
    else:
        reasons = "; ".join(f"[{g.symptom}] {g.why_it_failed}" for g in gaps[:3])
        summary = f"OFF TARGET ({bp.label}, groove={groove_score:.1f}/10): {reasons}"

    auto_fix = GrooveAutoFix(
        prompt_addendum=" | ".join(prompt_fixes)[:420],
        negative_addendum=", ".join(neg_fixes)[:260],
        force_melodic_density=force_density,
        force_vocal_mode=force_vocal,
        remix_strength_delta=round(min(0.18, strength_delta), 3),
        lora_scale_delta=round(max(-0.15, min(0.15, lora_delta)), 3),
        escalate_engine=escalate_engine,
        retake_at_sec=retake_start,
        retake_end_sec=retake_end,
    )

    return GrooveDiagnosticReport(
        target_genre=bp.genre,
        blueprint_label=bp.label,
        is_on_target=is_on_target,
        groove_match_score=groove_score,
        uniqueness_signature_score=uniqueness_score,
        physics=physics,
        diagnosed_gaps=tuple(gaps),
        why_not_on_target_summary=summary,
        booly_signature_twist=bp.booly_signature_twist,
        recommended_auto_fix=auto_fix,
    )
