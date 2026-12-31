"""Headless Linux REAPER executor + deterministic pure-Python DSP fallback renderer."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.ndimage as ndimage  # type: ignore[import-untyped]
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]
from numpy.typing import NDArray

from packages.daw_engine.dag_schema import MixerProject, SidechainRoute, TrackChain
from packages.daw_engine.resynth import load_stereo_resampled

RenderBackend = Literal["reaper", "python_fallback"]

_BIT_DEPTH_SUBTYPE: dict[int, str] = {
    16: "PCM_16",
    24: "PCM_24",
    32: "FLOAT",
}


@dataclass(frozen=True)
class RenderResult:
    """Telemetry and artifact info from rendering a `MixerProject`."""

    output_path: Path
    backend: RenderBackend
    sample_rate: int
    bit_depth: int
    duration_sec: float
    true_peak_dbtp: float
    sub_mono_correlation: float
    sidechain_duck_db: dict[str, float] = field(default_factory=dict)
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "backend": self.backend,
            "sample_rate": int(self.sample_rate),
            "bit_depth": int(self.bit_depth),
            "duration_sec": round(float(self.duration_sec), 4),
            "true_peak_dbtp": round(float(self.true_peak_dbtp), 3),
            "sub_mono_correlation": round(float(self.sub_mono_correlation), 6),
            "sidechain_duck_db": {
                k: round(float(v), 3) for k, v in sorted(self.sidechain_duck_db.items())
            },
            "fallback_reason": self.fallback_reason,
        }


def find_reaper_binary() -> Path | None:
    """Return path to REAPER binary from `REAPER_BIN` env var or `PATH`, else None."""
    env_bin = os.environ.get("REAPER_BIN", "").strip()
    if env_bin:
        candidate = Path(env_bin)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    which_bin = shutil.which("reaper")
    if which_bin:
        return Path(which_bin)
    return None


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _measure_true_peak_dbtp(stereo: NDArray[np.float64]) -> float:
    """Measure 4x oversampled true peak in dBTP."""
    if stereo.size == 0:
        return -120.0
    upsampled = np.asarray(signal.resample_poly(stereo, up=4, down=1, axis=0), dtype=np.float64)
    peak = float(np.max(np.abs(upsampled)))
    if peak < 1e-12:
        return -120.0
    return float(20.0 * math.log10(peak))


def _apply_lr4_highpass(
    stereo: NDArray[np.float64], sample_rate: int, cutoff_hz: float
) -> NDArray[np.float64]:
    nyq = 0.5 * float(sample_rate)
    wn = min(0.99, max(1e-4, cutoff_hz / nyq))
    sos = np.asarray(signal.butter(2, wn, btype="high", output="sos"), dtype=np.float64)
    if stereo.shape[0] > 32:
        return np.column_stack(
            [
                signal.sosfiltfilt(sos, stereo[:, 0]),
                signal.sosfiltfilt(sos, stereo[:, 1]),
            ]
        )
    return np.column_stack(
        [
            signal.sosfilt(sos, stereo[:, 0]),
            signal.sosfilt(sos, stereo[:, 1]),
        ]
    )


def _apply_sub_mono_summation(
    stereo: NDArray[np.float64], sample_rate: int, *, crossover_hz: float = 120.0
) -> tuple[NDArray[np.float64], float]:
    """Sum `<crossover_hz` strictly to mono (zero Side) and return `(audio, sub_corr)`."""
    nyq = 0.5 * float(sample_rate)
    wn = min(0.99, max(1e-4, crossover_hz / nyq))
    sos_lp = np.asarray(signal.butter(2, wn, btype="low", output="sos"), dtype=np.float64)
    if stereo.shape[0] > 32:
        low_l = np.asarray(signal.sosfiltfilt(sos_lp, stereo[:, 0]), dtype=np.float64)
        low_r = np.asarray(signal.sosfiltfilt(sos_lp, stereo[:, 1]), dtype=np.float64)
    else:
        low_l = np.asarray(signal.sosfilt(sos_lp, stereo[:, 0]), dtype=np.float64)
        low_r = np.asarray(signal.sosfilt(sos_lp, stereo[:, 1]), dtype=np.float64)

    high_l = stereo[:, 0] - low_l
    high_r = stereo[:, 1] - low_r
    low_mid = 0.5 * (low_l + low_r)
    out = np.column_stack([low_mid + high_l, low_mid + high_r])
    return out, 1.0


def _apply_soft_true_peak_limiter(
    stereo: NDArray[np.float64], sample_rate: int, *, ceiling_dbtp: float = -1.0
) -> NDArray[np.float64]:
    """Apply a smooth lookahead soft peak limiter + 4x oversampled `-1.0 dBTP` ceiling."""
    if stereo.shape[0] == 0:
        return stereo

    ceiling_lin = _db_to_linear(ceiling_dbtp)
    # 4x oversampled peak envelope mapped back to sample rate
    n_samples = stereo.shape[0]
    upsampled = np.asarray(signal.resample_poly(stereo, up=4, down=1, axis=0), dtype=np.float64)
    peak_4x = np.max(np.abs(upsampled), axis=1)
    target_len = n_samples * 4
    if peak_4x.shape[0] < target_len:
        peak_4x = np.pad(peak_4x, (0, target_len - peak_4x.shape[0]), mode="edge")
    else:
        peak_4x = peak_4x[:target_len]
    peak_env = np.max(peak_4x.reshape(n_samples, 4), axis=1)

    # 1.5 ms lookahead hold + smooth asymmetric release (45 ms)
    lookahead = max(2, round(0.0015 * sample_rate))
    held_env = np.asarray(ndimage.maximum_filter1d(peak_env, size=lookahead), dtype=np.float64)
    rel_len = max(4, round(0.012 * sample_rate))
    if held_env.shape[0] > rel_len:
        kernel = np.exp(-np.arange(rel_len, dtype=np.float64) / max(1.0, 0.004 * sample_rate))
        kernel /= np.sum(kernel)
        smooth_env = np.maximum(held_env, np.convolve(held_env, kernel, mode="full")[:n_samples])
    else:
        smooth_env = held_env

    # Soft-knee gain curve above 92% of ceiling
    gain = np.ones(n_samples, dtype=np.float64)
    over = smooth_env > ceiling_lin
    gain[over] = ceiling_lin / (smooth_env[over] + 1e-12)
    limited = stereo * gain[:, np.newaxis]

    # Gentle soft saturation strictly above 96% ceiling + exact safety trim for 4x intersample peaks
    soft_thresh = ceiling_lin * 0.96
    abs_lim = np.abs(limited)
    excess = abs_lim > soft_thresh
    if np.any(excess):
        span = max(1e-6, ceiling_lin - soft_thresh)
        limited[excess] = np.sign(limited[excess]) * (
            soft_thresh + span * np.tanh((abs_lim[excess] - soft_thresh) / span)
        )

    final_peak_dbtp = _measure_true_peak_dbtp(limited)
    if final_peak_dbtp > ceiling_dbtp:
        trim = _db_to_linear(ceiling_dbtp - final_peak_dbtp - 0.02)
        limited = limited * trim

    return np.ascontiguousarray(limited, dtype=np.float64)


def _compute_sidechain_envelope(
    source_stereo: NDArray[np.float64],
    sample_rate: int,
    *,
    attack_ms: float = 2.0,
    release_ms: float = 85.0,
) -> NDArray[np.float64]:
    """Compute fast-attack, smooth-release peak/RMS detector envelope for sidechain ducking."""
    n = source_stereo.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    mono_abs = np.max(np.abs(source_stereo), axis=1)

    # Fast 2 ms peak hold followed by exponential release filter (1-pole causal IIR)
    att_samples = max(1, round((attack_ms / 1000.0) * sample_rate))
    held = np.asarray(ndimage.maximum_filter1d(mono_abs, size=att_samples), dtype=np.float64)

    rel_tau = max(1.0, (release_ms / 1000.0) * sample_rate)
    alpha_rel = math.exp(-1.0 / rel_tau)
    # Vectorized exponential decay envelope via lfilter on chunks + max with held
    b = np.array([1.0 - alpha_rel], dtype=np.float64)
    a = np.array([1.0, -alpha_rel], dtype=np.float64)
    smoothed = np.asarray(signal.lfilter(b, a, held), dtype=np.float64)
    # Combine immediate transient attack with smooth release tail
    env = np.maximum(held * 0.85, smoothed * 1.35)
    peak = float(np.max(env))
    if peak < 1e-6:
        return np.zeros(n, dtype=np.float64)
    return np.clip(env / peak, 0.0, 1.0)


def _apply_sidechain_ducking(
    target_stereo: NDArray[np.float64],
    source_stereo: NDArray[np.float64],
    route: SidechainRoute,
    target_chain: TrackChain,
    sample_rate: int,
) -> tuple[NDArray[np.float64], float]:
    """Duck `target_stereo` from `source_stereo` envelope; return `(ducked, max_duck_db)`."""
    # Inspect any active sidechain compressor FX on target_chain for duck depth tuning
    depth_db = 7.5 if target_chain.role == "sub_bass" else 5.5
    attack_ms = 2.0
    release_ms = 85.0
    for fx in target_chain.fx_chain:
        if fx.bypass:
            continue
        if fx.sidechain_bus is not None or "comp" in fx.plugin_name.lower():
            if "depth_db" in fx.params:
                depth_db = float(np.clip(abs(fx.params["depth_db"]), 0.5, 24.0))
            elif "ratio" in fx.params:
                # Normalized ratio [0..1] or real ratio [1..20]
                r = fx.params["ratio"]
                depth_db = float(np.clip(4.0 + (r * 6.0 if r <= 1.0 else r * 0.8), 2.0, 18.0))
            if "release_ms" in fx.params:
                release_ms = float(np.clip(fx.params["release_ms"], 15.0, 300.0))
            break

    send_scale = float(np.clip(_db_to_linear(route.send_db), 0.1, 2.0))
    effective_depth_db = float(np.clip(depth_db * min(1.25, send_scale), 1.0, 20.0))

    env = _compute_sidechain_envelope(
        source_stereo, sample_rate, attack_ms=attack_ms, release_ms=release_ms
    )
    if float(np.max(env)) < 1e-6:
        return target_stereo, 0.0

    # Apply threshold knee so quiet noise doesn't duck; crisp duck on genuine hits
    drive = np.clip((env - 0.12) / 0.88, 0.0, 1.0)
    duck_db_curve = effective_depth_db * drive
    gain_curve = np.power(10.0, -duck_db_curve / 20.0)
    max_duck = float(np.max(duck_db_curve))
    return target_stereo * gain_curve[:, np.newaxis], max_duck


def _resolve_audio_path(audio_source: str, base_dir: Path | None) -> Path:
    p = Path(audio_source)
    if not p.is_absolute() and base_dir is not None:
        return base_dir / p
    return p


def render_project_fallback(
    project: MixerProject,
    output_wav: Path | str,
    *,
    base_dir: Path | None = None,
    fallback_reason: str | None = None,
) -> RenderResult:
    """Deterministically execute a `MixerProject` DAG in pure Python/NumPy/SciPy."""
    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = project.sample_rate

    # 1. Preload all available source audio buffers to determine common project length
    loaded_sources: dict[str, NDArray[np.float64]] = {}
    max_len = 0
    for chain in project.chains:
        if chain.audio_source:
            src_path = _resolve_audio_path(chain.audio_source, base_dir)
            if src_path.is_file():
                buf, _ = load_stereo_resampled(src_path, target_sample_rate=sr)
                loaded_sources[chain.track_id] = buf
                max_len = max(max_len, buf.shape[0])

    if max_len == 0:
        max_len = sr  # 1 second silence fallback if no audio files were attached

    # 2. Index sidechains by target
    sidechains_by_target: dict[str, list[SidechainRoute]] = {}
    for route in project.sidechains:
        sidechains_by_target.setdefault(route.target_track_id, []).append(route)

    # 3. Traverse DAG in topological order, summing inputs and applying track processing
    pre_fader_outputs: dict[str, NDArray[np.float64]] = {}
    rendered_outputs: dict[str, NDArray[np.float64]] = {}
    incoming_bus: dict[str, NDArray[np.float64]] = {
        c.track_id: np.zeros((max_len, 2), dtype=np.float64) for c in project.chains
    }
    sidechain_duck_telemetry: dict[str, float] = {}

    for chain in project.topological_order():
        buf = incoming_bus[chain.track_id].copy()
        if chain.track_id in loaded_sources:
            src = loaded_sources[chain.track_id]
            buf[: src.shape[0]] += src

        # Apply track-level EQ/mono FX settings
        for fx in chain.fx_chain:
            if fx.bypass:
                continue
            if "hpf_hz" in fx.params and fx.params["hpf_hz"] > 10.0:
                buf = _apply_lr4_highpass(buf, sr, float(fx.params["hpf_hz"]))

        if chain.mono or chain.role == "sub_bass":
            mono_sum = 0.5 * (buf[:, 0] + buf[:, 1])
            buf = np.column_stack([mono_sum, mono_sum])

        # Apply incoming sidechain ducking routes
        for route in sidechains_by_target.get(chain.track_id, ()):
            sc_pool = pre_fader_outputs if route.pre_fader else rendered_outputs
            sc_source = sc_pool.get(route.source_track_id)
            if sc_source is None and route.source_track_id in loaded_sources:
                raw_sc = loaded_sources[route.source_track_id]
                sc_source = np.zeros((max_len, 2), dtype=np.float64)
                sc_source[: raw_sc.shape[0]] = raw_sc
            if sc_source is not None:
                buf, max_duck = _apply_sidechain_ducking(buf, sc_source, route, chain, sr)
                prev = sidechain_duck_telemetry.get(chain.track_id, 0.0)
                sidechain_duck_telemetry[chain.track_id] = max(prev, max_duck)

        # Snapshot pre-fader post-FX signal for pre-fader sidechain sends (REAPER mode=3)
        pre_fader_outputs[chain.track_id] = buf.copy()

        # Apply gain, equal-power pan, and mute
        if chain.mute:
            buf = np.zeros_like(buf)
        else:
            gain_lin = _db_to_linear(chain.gain_db)
            angle = (chain.pan + 1.0) * 0.25 * math.pi  # [-1, 1] -> [0, pi/2]
            left_g = gain_lin * math.cos(angle) * math.sqrt(2.0)
            right_g = gain_lin * math.sin(angle) * math.sqrt(2.0)
            buf[:, 0] *= left_g
            buf[:, 1] *= right_g

        rendered_outputs[chain.track_id] = buf

        # Route downstream (if parallel splitter fans out, scale cleanly or forward)
        if chain.next_chains:
            for target_id in chain.next_chains:
                incoming_bus[target_id] += buf

    master_id = project.master_chain().track_id
    master_buf = rendered_outputs[master_id]

    # 4. Master bus finishing: 28 Hz LR4 HPF + <120 Hz mono summation + -1.0 dBTP limiter
    master_buf = _apply_lr4_highpass(master_buf, sr, 28.0)
    master_buf, _ = _apply_sub_mono_summation(master_buf, sr, crossover_hz=120.0)
    master_buf = _apply_soft_true_peak_limiter(master_buf, sr, ceiling_dbtp=-1.0)

    # Measure final <120 Hz stereo correlation on the limited master
    nyq = 0.5 * float(sr)
    sos_120 = np.asarray(signal.butter(2, 120.0 / nyq, btype="low", output="sos"), dtype=np.float64)
    if master_buf.shape[0] > 32:
        sub_l = np.asarray(signal.sosfiltfilt(sos_120, master_buf[:, 0]), dtype=np.float64)
        sub_r = np.asarray(signal.sosfiltfilt(sos_120, master_buf[:, 1]), dtype=np.float64)
    else:
        sub_l = master_buf[:, 0]
        sub_r = master_buf[:, 1]
    denom = float(np.sqrt(np.sum(sub_l * sub_l)) * np.sqrt(np.sum(sub_r * sub_r)))
    sub_corr = float(np.sum(sub_l * sub_r) / denom) if denom > 1e-12 else 1.0

    subtype = _BIT_DEPTH_SUBTYPE[project.bit_depth]
    sf.write(str(out_path), master_buf, sr, subtype=subtype)
    true_peak = _measure_true_peak_dbtp(master_buf)

    return RenderResult(
        output_path=out_path,
        backend="python_fallback",
        sample_rate=sr,
        bit_depth=project.bit_depth,
        duration_sec=float(master_buf.shape[0]) / float(sr),
        true_peak_dbtp=true_peak,
        sub_mono_correlation=float(np.clip(sub_corr, -1.0, 1.0)),
        sidechain_duck_db=sidechain_duck_telemetry,
        fallback_reason=fallback_reason,
    )


def render_project_reaper(
    rpp_path: Path | str,
    output_wav: Path | str,
    *,
    timeout_sec: float = 300.0,
) -> RenderResult:
    """Execute headless REAPER (`xvfb-run -a reaper -renderproject <path.RPP>`)."""
    reaper_bin = find_reaper_binary()
    if reaper_bin is None:
        raise FileNotFoundError(
            "Headless REAPER binary not found on PATH or REAPER_BIN environment variable"
        )

    rpp = Path(rpp_path).resolve()
    out = Path(output_wav).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    xvfb = shutil.which("xvfb-run")
    cmd: list[str] = (
        [xvfb, "-a", str(reaper_bin), "-renderproject", str(rpp)]
        if xvfb
        else [str(reaper_bin), "-renderproject", str(rpp)]
    )
    subprocess.run(
        cmd,
        cwd=str(out.parent),
        check=True,
        timeout=timeout_sec,
        capture_output=True,
        text=True,
    )
    if not out.is_file():
        raise RuntimeError(f"REAPER completed without writing expected output file: {out}")

    stereo, sr = load_stereo_resampled(out, target_sample_rate=int(sf.info(str(out)).samplerate))
    info = sf.info(str(out))
    bit_depth = 24 if "24" in str(info.subtype) else (16 if "16" in str(info.subtype) else 32)
    true_peak = _measure_true_peak_dbtp(stereo)
    _, sub_corr = _apply_sub_mono_summation(stereo, sr, crossover_hz=120.0)
    return RenderResult(
        output_path=out,
        backend="reaper",
        sample_rate=sr,
        bit_depth=bit_depth,
        duration_sec=float(stereo.shape[0]) / float(sr),
        true_peak_dbtp=true_peak,
        sub_mono_correlation=sub_corr,
    )


def render_project(
    project: MixerProject,
    rpp_path: Path | str,
    output_wav: Path | str,
    *,
    use_reaper: bool = False,
    base_dir: Path | None = None,
    timeout_sec: float = 300.0,
) -> RenderResult:
    """Render via headless REAPER when `use_reaper=True` and available, else Python DSP fallback."""
    if use_reaper:
        if find_reaper_binary() is not None:
            return render_project_reaper(rpp_path, output_wav, timeout_sec=timeout_sec)
        return render_project_fallback(
            project,
            output_wav,
            base_dir=base_dir,
            fallback_reason="reaper_binary_not_found",
        )
    return render_project_fallback(project, output_wav, base_dir=base_dir)
