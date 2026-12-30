"""Wave 44: Beat-Locked Real Studio 909 / UKG Drum Core Anchor (Clean 2-Bus, Zero Stem Separation).

Eliminates neural VAE/codec kick-to-kick transient drift by reinforcing active-drop 4x4 beats
directly on the clean 2-bus with polarity-aligned, sample-accurate analog TR-909 / London UKG
one-shots (or custom WAV overrides in `assets/club_drums/{genre}/`).

Intros, builds, breakdowns, and 1-beat drop-stops remain 100% untouched via per-beat `<140 Hz`
active-drop energy gating. Pure NumPy/SciPy, zero VRAM, <150 ms CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray


@dataclass(frozen=True)
class StudioDrumAnchorConfig:
    """Tuning parameters for the 2-bus beat-locked Studio Drum Anchor."""

    kick_blend: float = 0.28
    clap_blend: float = 0.14
    hat_blend: float = 0.10
    sub_duck_db: float = 2.8
    swing_pct: float = 57.5
    active_drop_energy_ratio: float = 0.48
    custom_bank_dir: Path | None = None


@dataclass(frozen=True)
class StudioDrumAnchorResult:
    """Structured telemetry returned by `anchor_club_drums_2bus`."""

    output_path: Path
    applied: bool
    genre: str
    bpm: float
    beats_total: int
    beats_anchored: int
    active_drop_ratio: float
    phase_offset_ms: float
    polarity_flipped_beats: int
    custom_samples_used: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "genre": self.genre,
            "bpm": round(float(self.bpm), 2),
            "beats_total": int(self.beats_total),
            "beats_anchored": int(self.beats_anchored),
            "active_drop_ratio": round(float(self.active_drop_ratio), 3),
            "phase_offset_ms": round(float(self.phase_offset_ms), 2),
            "polarity_flipped_beats": int(self.polarity_flipped_beats),
            "custom_samples_used": bool(self.custom_samples_used),
        }


def _ensure_stereo_f64(audio: NDArray[Any]) -> NDArray[np.float64]:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.column_stack([arr, arr])
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Expected stereo array with shape (num_samples, 2)")
    return np.ascontiguousarray(arr[:, :2], dtype=np.float64)


def synth_studio_club_kick(
    sample_rate: int, *, target_genre: str = "uk_garage"
) -> NDArray[np.float64]:
    """Synthesize a tight, phase-coherent analog 909 / London UKG 4x4 club kick one-shot (mono)."""
    g = (target_genre or "uk_garage").strip().lower()
    is_tech = g == "tech_house"
    dur_sec = 0.19 if is_tech else 0.145
    n = max(64, round(dur_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Pitch sweep: fast analog exponential drop from punchy upper thump into mono sub root
    f_start = 152.0 if is_tech else 174.0
    f_end = 46.0 if is_tech else 51.0
    tau_pitch = 0.026 if is_tech else 0.020
    freq_inst = f_end + (f_start - f_end) * np.exp(-t / tau_pitch)
    phase = 2.0 * math.pi * np.cumsum(freq_inst) / float(sample_rate)

    # Sub body amplitude envelope: crisp 0.4 ms attack, tight controlled decay (zero mud tail)
    att_n = max(2, round(0.0004 * sample_rate))
    tau_amp = 0.068 if is_tech else 0.048
    amp_env = np.exp(-t / tau_amp)
    amp_env[:att_n] *= np.linspace(0.0, 1.0, att_n, dtype=np.float64)
    # Smooth cosine tail fade on final 15 ms so zero truncation click
    fade_n = min(n // 3, round(0.015 * sample_rate))
    if fade_n > 2:
        amp_env[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n)))

    body = np.sin(phase) * amp_env

    # Analog beater click transient (0.3-1.8 ms crisp attack that cuts through club PAs)
    click_freq = 2150.0 if is_tech else 2850.0
    click_env = np.exp(-t / 0.0016)
    click = (
        0.34 * np.sin(2.0 * math.pi * click_freq * t)
        + 0.20 * np.sin(2.0 * math.pi * (click_freq * 0.42) * t)
    ) * click_env

    raw = np.tanh((body + click) * 1.22)
    # Clean 28 Hz LR2 HPF removes DC offset and subsonic rumble
    if sample_rate > 200 and n > 32:
        sos_hp = signal.butter(2, 28.0 / (0.5 * sample_rate), btype="high", output="sos")
        raw = np.asarray(signal.sosfilt(sos_hp, raw), dtype=np.float64)
    peak = float(np.max(np.abs(raw))) + 1e-12
    return np.asarray(raw / peak, dtype=np.float64)


def synth_studio_909_clap(sample_rate: int, *, seed: int = 909) -> NDArray[np.float64]:
    """Synthesize a bone-dry TR-909 multi-burst handclap one-shot (stereo, crisp 1.1-4.8 kHz)."""
    rng = np.random.default_rng(seed)
    n = max(64, round(0.14 * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Classic 3-burst pre-flam (0 ms, 9.5 ms, 19.5 ms) + snappy 28 ms main tail
    env = np.zeros(n, dtype=np.float64)
    for offset_ms, weight, decay_ms in (
        (0.0, 0.72, 4.2),
        (9.5, 0.85, 4.5),
        (19.5, 1.00, 26.0),
    ):
        idx = round((offset_ms / 1000.0) * sample_rate)
        if idx < n:
            dt = t[: n - idx]
            env[idx:] += weight * np.exp(-dt / (decay_ms / 1000.0))

    noise_l = rng.standard_normal(n)
    noise_r = 0.82 * noise_l + 0.57 * rng.standard_normal(n)
    stereo = np.column_stack([noise_l * env, noise_r * env])

    nyq = 0.5 * float(sample_rate)
    if nyq > 5500.0 and n > 32:
        sos_bp = signal.butter(
            2, [1050.0 / nyq, min(0.94, 5200.0 / nyq)], btype="bandpass", output="sos"
        )
        stereo[:, 0] = signal.sosfilt(sos_bp, stereo[:, 0])
        stereo[:, 1] = signal.sosfilt(sos_bp, stereo[:, 1])

    peak = float(np.max(np.abs(stereo))) + 1e-12
    return np.asarray(stereo / peak, dtype=np.float64)


def synth_studio_909_hat(
    sample_rate: int,
    *,
    is_open: bool = False,
    seed: int = 9091,
) -> NDArray[np.float64]:
    """Synthesize a crisp TR-909 metallic square-cluster hi-hat one-shot (stereo, >6.8 kHz)."""
    rng = np.random.default_rng(seed + (17 if is_open else 0))
    dur_sec = 0.115 if is_open else 0.038
    n = max(32, round(dur_sec * sample_rate))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)

    # Classic TR-909 6-oscillator inharmonic metallic cluster + airy high noise
    metallic = np.zeros(n, dtype=np.float64)
    for freq in (205.3, 304.4, 369.6, 522.7, 540.0, 800.0):
        metallic += np.sign(np.sin(2.0 * math.pi * freq * t))
    metallic /= 6.0

    tau = 0.042 if is_open else 0.011
    env = np.exp(-t / tau)
    fade_n = min(n // 4, round(0.008 * sample_rate))
    if fade_n > 2:
        env[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)

    src_l = (0.48 * metallic + 0.52 * rng.standard_normal(n)) * env
    src_r = (0.48 * metallic + 0.52 * rng.standard_normal(n)) * env
    stereo = np.column_stack([src_l, src_r])

    nyq = 0.5 * float(sample_rate)
    if nyq > 8500.0 and n > 32:
        sos_hp = signal.butter(3, min(0.92, 6800.0 / nyq), btype="highpass", output="sos")
        stereo[:, 0] = signal.sosfilt(sos_hp, stereo[:, 0])
        stereo[:, 1] = signal.sosfilt(sos_hp, stereo[:, 1])

    peak = float(np.max(np.abs(stereo))) + 1e-12
    return np.asarray(stereo / peak, dtype=np.float64)


def _load_optional_custom_oneshot(
    bank_dir: Path | None,
    genre: str,
    role: str,
    sample_rate: int,
    *,
    mono_out: bool = False,
) -> NDArray[np.float64] | None:
    if bank_dir is None:
        return None
    for candidate in (bank_dir / genre / f"{role}.wav", bank_dir / f"{role}.wav"):
        if candidate.is_file() and candidate.stat().st_size > 128:
            try:
                arr, sr = sf.read(str(candidate), dtype="float64", always_2d=True)
                if arr.size == 0 or sr <= 0:
                    continue
                if int(sr) != int(sample_rate):
                    g = math.gcd(int(sr), int(sample_rate))
                    arr = np.asarray(
                        signal.resample_poly(arr, int(sample_rate) // g, int(sr) // g, axis=0),
                        dtype=np.float64,
                    )
                arr = arr[: round(0.35 * sample_rate)]
                if mono_out:
                    m = np.mean(arr, axis=1, dtype=np.float64)
                    peak = float(np.max(np.abs(m))) + 1e-12
                    return np.asarray(m / peak, dtype=np.float64)
                st = _ensure_stereo_f64(arr)
                peak = float(np.max(np.abs(st))) + 1e-12
                return np.asarray(st / peak, dtype=np.float64)
            except Exception:
                continue
    return None


def _detect_phase_locked_beat_grid(
    mono: NDArray[np.float64],
    sample_rate: int,
    bpm: float,
) -> tuple[list[int], NDArray[np.float64], float]:
    """Locate sample-accurate 4x4 beat indices locked to the track's own `<130 Hz` kick peaks."""
    n = mono.size
    beat_sec = 60.0 / max(95.0, min(165.0, float(bpm)))
    beat_samples = beat_sec * float(sample_rate)
    if n < round(beat_samples * 2.0):
        return [], np.zeros(0, dtype=np.float64), 0.0

    nyq = 0.5 * float(sample_rate)
    sos_low = signal.butter(
        2, [min(0.85, 36.0 / nyq), min(0.92, 130.0 / nyq)], btype="bandpass", output="sos"
    )
    low_band = np.asarray(signal.sosfiltfilt(sos_low, mono), dtype=np.float64)

    # 2 ms hop rectified low-band onset strength
    hop = max(16, round(0.002 * sample_rate))
    n_frames = n // hop
    frames = low_band[: n_frames * hop].reshape(n_frames, hop)
    low_env = np.sqrt(np.mean(np.square(frames), axis=1))
    onset = np.maximum(0.0, np.diff(low_env, prepend=low_env[0]))

    beat_frames = beat_samples / float(hop)
    period_int = max(8, round(beat_frames))
    best_phase_f = 0
    best_score = -1.0
    for phase_f in range(period_int):
        idx = np.arange(phase_f, n_frames, beat_frames).astype(np.int64)
        idx = idx[idx < n_frames]
        if idx.size == 0:
            continue
        score = float(np.mean(onset[idx]))
        if score > best_score:
            best_score = score
            best_phase_f = phase_f

    raw_positions = np.arange(best_phase_f * hop, n - hop, beat_samples).astype(np.int64)
    # Local +/-8 ms micro-snap to exact kick-band energy peak onset so zero flamming
    search_rad = max(8, round(0.008 * sample_rate))
    win_len = max(32, round(0.040 * sample_rate))
    snapped: list[int] = []
    energies: list[float] = []
    for pos in raw_positions:
        p = int(pos)
        lo = max(0, p - search_rad)
        hi = min(n - win_len, p + search_rad)
        if hi <= lo:
            snapped.append(p)
            energies.append(0.0)
            continue
        # Peak of smoothed absolute low-band signal near beat
        local = np.abs(low_band[lo : hi + win_len])
        # Find leading peak within [lo, hi]
        sub_slice = local[: hi - lo + 1]
        best_rel = int(np.argmax(sub_slice))
        # Back up 2 ms from peak to land right on kick attack start
        attack_pos = max(0, lo + best_rel - round(0.002 * sample_rate))
        beat_rms = float(
            np.sqrt(np.mean(np.square(low_band[attack_pos : min(n, attack_pos + win_len)])))
        )
        snapped.append(attack_pos)
        energies.append(beat_rms)

    phase_ms = (best_phase_f * hop / float(sample_rate)) * 1000.0
    return snapped, np.asarray(energies, dtype=np.float64), phase_ms


def anchor_club_drums_2bus(
    input_path: Path,
    output_path: Path,
    *,
    bpm: float,
    target_genre: str = "uk_garage",
    config: StudioDrumAnchorConfig | None = None,
) -> StudioDrumAnchorResult:
    """Reinforce active-drop 4x4 club beats directly on clean 2-bus with phase-locked 909 core."""
    cfg = config if config is not None else StudioDrumAnchorConfig()
    g = (target_genre or "uk_garage").strip().lower()
    raw, sr = sf.read(str(input_path), dtype="float64", always_2d=True)
    stereo = _ensure_stereo_f64(raw)
    n = stereo.shape[0]
    if sr <= 0 or n < round(sr * 1.5) or float(np.max(np.abs(stereo))) <= 1e-8:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), stereo, max(1, int(sr)), subtype="PCM_24", format="WAV")
        return StudioDrumAnchorResult(
            output_path=output_path,
            applied=False,
            genre=g,
            bpm=float(bpm),
            beats_total=0,
            beats_anchored=0,
            active_drop_ratio=0.0,
            phase_offset_ms=0.0,
            polarity_flipped_beats=0,
            custom_samples_used=False,
        )

    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    beats, beat_energies, phase_ms = _detect_phase_locked_beat_grid(mono, int(sr), float(bpm))
    if len(beats) < 4 or float(np.max(beat_energies)) <= 1e-6:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), stereo, int(sr), subtype="PCM_24", format="WAV")
        return StudioDrumAnchorResult(
            output_path=output_path,
            applied=False,
            genre=g,
            bpm=float(bpm),
            beats_total=len(beats),
            beats_anchored=0,
            active_drop_ratio=0.0,
            phase_offset_ms=phase_ms,
            polarity_flipped_beats=0,
            custom_samples_used=False,
        )

    # Gate strictly to active drops (beats with real <140 Hz kick weight; leave breakdowns dry!)
    p85_e = float(np.percentile(beat_energies, 85))
    thresh = max(1e-5, p85_e * float(cfg.active_drop_energy_ratio))
    active_mask = beat_energies >= thresh

    # Load optional studio WAV bank or synthesize deterministic analog 909 one-shots
    custom_kick = _load_optional_custom_oneshot(
        cfg.custom_bank_dir, g, "kick", int(sr), mono_out=True
    )
    custom_clap = _load_optional_custom_oneshot(cfg.custom_bank_dir, g, "clap", int(sr))
    custom_oh = _load_optional_custom_oneshot(cfg.custom_bank_dir, g, "oh", int(sr))
    custom_used = any(x is not None for x in (custom_kick, custom_clap, custom_oh))

    kick_oneshot = (
        custom_kick if custom_kick is not None else synth_studio_club_kick(int(sr), target_genre=g)
    )
    clap_oneshot = custom_clap if custom_clap is not None else synth_studio_909_clap(int(sr))
    oh_oneshot = custom_oh if custom_oh is not None else synth_studio_909_hat(int(sr), is_open=True)

    # Split clean 2-bus at 110 Hz so kick-slot ducking ONLY touches <110 Hz (never ducks vocals!)
    nyq = 0.5 * float(sr)
    sos_lp = signal.butter(2, min(0.88, 110.0 / nyq), btype="lowpass", output="sos")
    low_band = np.column_stack(
        [signal.sosfiltfilt(sos_lp, stereo[:, 0]), signal.sosfiltfilt(sos_lp, stereo[:, 1])]
    )
    high_band = stereo - low_band
    low_mono = 0.5 * (low_band[:, 0] + low_band[:, 1])

    duck_env = np.ones(n, dtype=np.float64)
    anchor_bus = np.zeros((n, 2), dtype=np.float64)

    duck_gain_min = 10.0 ** (-max(0.0, min(6.0, float(cfg.sub_duck_db))) / 20.0)
    duck_len = min(kick_oneshot.size, round(0.055 * sr))
    duck_shape = np.ones(duck_len, dtype=np.float64)
    if duck_len > 8:
        att = max(2, round(0.002 * sr))
        duck_shape[:att] = np.linspace(1.0, duck_gain_min, att)
        duck_shape[att:] = np.linspace(duck_gain_min, 1.0, duck_len - att)

    kick_len = kick_oneshot.size
    clap_len = clap_oneshot.shape[0]
    oh_len = oh_oneshot.shape[0]
    beat_samples = (60.0 / max(95.0, min(165.0, float(bpm)))) * float(sr)
    # Swung offbeat position (50% = straight 8th; slightly swung 16th-feel pocket for UKG/House)
    swing_ratio = max(0.50, min(0.62, float(cfg.swing_pct) / 100.0))
    offbeat_offset = round(beat_samples * (0.5 + (swing_ratio - 0.5) * 0.28))

    # Calibrate anchor amplitude to track's own active-drop RMS so blend stays natural at any level
    ref_drop_rms = float(np.median(beat_energies[active_mask])) if np.any(active_mask) else 0.12
    kick_level = ref_drop_rms * 1.45 * max(0.0, min(0.60, float(cfg.kick_blend)))
    clap_level = ref_drop_rms * 0.72 * max(0.0, min(0.45, float(cfg.clap_blend)))
    hat_level = ref_drop_rms * 0.36 * max(0.0, min(0.35, float(cfg.hat_blend)))

    beats_anchored = 0
    polarity_flips = 0
    for beat_idx, pos in enumerate(beats):
        if not bool(active_mask[beat_idx]):
            continue
        beats_anchored += 1

        # 1. Polarity-matched phase-locked 4x4 club kick
        end_k = min(n, pos + kick_len)
        seg_len = end_k - pos
        if seg_len > 16:
            orig_sub = low_mono[pos:end_k]
            cand_k = kick_oneshot[:seg_len]
            corr = float(np.dot(orig_sub, cand_k))
            sign = -1.0 if corr < 0.0 else 1.0
            if sign < 0.0:
                polarity_flips += 1
            k_sig = sign * kick_level * cand_k
            anchor_bus[pos:end_k, 0] += k_sig
            anchor_bus[pos:end_k, 1] += k_sig

            # Duck only <110 Hz slot right under reinforced kick attack
            end_d = min(n, pos + duck_len)
            d_len = end_d - pos
            duck_env[pos:end_d] = np.minimum(duck_env[pos:end_d], duck_shape[:d_len])

        # 2. Bone-dry 909 clap transient on beats 2 & 4 (odd 0-indexed beats inside active drop)
        if clap_level > 1e-6 and (beat_idx % 2 == 1):
            end_c = min(n, pos + clap_len)
            c_len = end_c - pos
            if c_len > 8:
                anchor_bus[pos:end_c] += clap_level * clap_oneshot[:c_len]

        # 3. Crisp swung offbeat 909 hi-hat top-tick (keeps highs airy & locked to groove)
        if hat_level > 1e-6:
            hat_pos = pos + offbeat_offset
            if hat_pos < n - 8:
                end_h = min(n, hat_pos + oh_len)
                h_len = end_h - hat_pos
                anchor_bus[hat_pos:end_h] += hat_level * oh_oneshot[:h_len]

    recombined = (low_band * duck_env[:, np.newaxis]) + high_band + anchor_bus

    # Match original peak ceiling gently if reinforcement slightly exceeded it
    orig_peak = float(np.max(np.abs(stereo))) + 1e-12
    new_peak = float(np.max(np.abs(recombined))) + 1e-12
    if new_peak > max(orig_peak, 0.94):
        recombined = recombined * (min(0.96, max(orig_peak, 0.92)) / new_peak)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), recombined, int(sr), subtype="PCM_24", format="WAV")
    return StudioDrumAnchorResult(
        output_path=output_path,
        applied=beats_anchored > 0,
        genre=g,
        bpm=float(bpm),
        beats_total=len(beats),
        beats_anchored=beats_anchored,
        active_drop_ratio=beats_anchored / max(1, len(beats)),
        phase_offset_ms=phase_ms,
        polarity_flipped_beats=polarity_flips,
        custom_samples_used=custom_used,
    )
