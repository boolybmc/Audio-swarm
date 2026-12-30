"""Surgery-image-safe CLAP2-L (`laion/clap2-large-audioxl-s1B`) + TuneJury B1L scorer.

Intentionally imports ONLY Python stdlib, `numpy`, `scipy`, and `soundfile` (with lazy
`torch` and `open_clip` imports) so Modal's `surgery_image` can run GPU CLAP2-L and
TuneJury B1L scoring with zero `google-genai`, `psycopg`, `fastapi`, or `pyloudnorm`
dependencies.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from scipy import signal  # type: ignore[import-untyped]

CLAP2_MODEL_ID = "projects.laion.ai/clap2"
CLAP2_HF_REPO_ID = "laion/clap2-large-audioxl-s1B"
CLAP2M_HF_REPO_ID = "laion/clap2-medium-audioxl-s1B"
CLAP2_LICENSE = "Apache-2.0"
CLAP2_SAMPLE_RATE_HZ = 32000
CLAP2_MAX_SEGMENT_SEC = 30.0
TUNEJURY_B1L_FILENAME = "B1L_clap2_large_audio_only.pt"
LAION_497_WEIGHTS_FILENAME = "clap2m_all497_aesthetics_mlps_bf16.pt"
LAION_497_STATS_FILENAME = "subgenre_497_zscore_stats.json"
LAION_497_GENRE_WEIGHTS: dict[str, tuple[tuple[str, float], ...]] = {
    "uk_garage": (("uk_garage", 0.70), ("uk_funky", 0.15), ("deep_house", 0.15)),
    "speed_garage": (("uk_garage", 0.45), ("bassline", 0.35), ("bass_house", 0.20)),
    "bassline": (("bassline", 0.55), ("uk_garage", 0.25), ("bass_house", 0.20)),
    "tech_house": (("tech_house", 0.65), ("deep_house", 0.20), ("house", 0.15)),
}


@dataclass(frozen=True)
class CLAP2Metrics:
    """CLAP2-L (`projects.laion.ai/clap2`) anchor, prompt, and TuneJury B1L metrics."""

    anchor_sim: float | None
    text_sim: float | None
    model_id: str = CLAP2_MODEL_ID
    source: str = "deterministic_spectral_fallback"
    tunejury_preference_score: float | None = None
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "anchor_sim": round(self.anchor_sim, 4) if self.anchor_sim is not None else None,
            "text_sim": round(self.text_sim, 4) if self.text_sim is not None else None,
            "model_id": self.model_id,
            "source": self.source,
        }
        if self.tunejury_preference_score is not None:
            payload["tunejury_preference_score"] = round(float(self.tunejury_preference_score), 2)
        if self.fallback_reason:
            payload["fallback_reason"] = self.fallback_reason
        return payload


def _load_mono_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Read an audio file as mono float64 samples using `soundfile` with `ffmpeg` fallback."""
    try:
        arr, sr = sf.read(str(audio_path), dtype="float64", always_2d=True)
        mono = np.mean(np.asarray(arr, dtype=np.float64), axis=1)
        return np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0), int(sr)
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise
        tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-decode-"))
        try:
            decoded_wav = tmp_dir / "decoded.wav"
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(audio_path),
                    "-ac",
                    "1",
                    "-f",
                    "wav",
                    str(decoded_wav),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if proc.returncode != 0 or not decoded_wav.is_file():
                raise RuntimeError(
                    f"ffmpeg decode failed for {audio_path.name}: {proc.stderr.strip()[:160]}"
                )
            arr, sr = sf.read(str(decoded_wav), dtype="float64", always_2d=True)
            mono = np.mean(np.asarray(arr, dtype=np.float64), axis=1)
            return np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0), int(sr)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def score_tunejury_clap2_head(
    audio_embedding: np.ndarray,
    checkpoint_path: Path,
    *,
    torch_module: Any = None,
) -> float | None:
    """Run Apache-2.0 TuneJury `B1L_clap2_large_audio_only.pt` MLP on a normalized CLAP2-L vector.

    Matches the exact `CLAP2OnlyHead` state_dict (`net.*` sequential MLP:
    `D -> 1024 -> 512 -> 256 -> 128 -> 1` with `Linear + BatchNorm1d + ReLU + Dropout(0.5)`)
    and maps the scalar preference logit onto a calibrated `[0.0, 10.0]` score.
    """
    if not checkpoint_path.is_file():
        return None
    vec = np.asarray(audio_embedding, dtype=np.float32).reshape(-1)
    if vec.size == 0:
        return None
    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec = vec / norm

    try:
        torch_mod = torch_module if torch_module is not None else importlib.import_module("torch")
        nn_mod = torch_mod.nn

        layers: list[Any] = []
        prev = int(vec.size)
        for width in (1024, 512, 256, 128):
            layers.extend(
                [
                    nn_mod.Linear(prev, width),
                    nn_mod.BatchNorm1d(width),
                    nn_mod.ReLU(),
                    nn_mod.Dropout(0.5),
                ]
            )
            prev = width
        layers.append(nn_mod.Linear(prev, 1))
        net = nn_mod.Sequential(*layers)

        state = torch_mod.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        if not isinstance(state, Mapping):
            return None
        remapped = {(k[4:] if k.startswith("net.") else k): v for k, v in state.items()}
        net.load_state_dict(remapped, strict=True)
        net.eval()
        with torch_mod.no_grad():
            inp = torch_mod.from_numpy(vec).unsqueeze(0)
            logit = float(net(inp).reshape(-1)[0].item())
        if not math.isfinite(logit):
            return None
        bounded_logit = max(-20.0, min(20.0, logit))
        return round(10.0 / (1.0 + math.exp(-bounded_logit)), 2)
    except Exception:
        return None


def _band_profile_for_clap2(audio_path: Path) -> np.ndarray:
    mono, sr = _load_mono_audio(audio_path)
    if mono.size == 0:
        return np.zeros(16, dtype=np.float64)
    max_len = min(mono.size, sr * 12)
    seg = mono[:max_len]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, d=1.0 / float(max(sr, 1)))
    edges = np.geomspace(30.0, min(16000.0, sr * 0.48), num=17)
    bands = np.zeros(16, dtype=np.float64)
    for idx in range(16):
        mask = (freqs >= edges[idx]) & (freqs < edges[idx + 1])
        if np.any(mask):
            bands[idx] = float(np.log1p(np.mean(spec[mask])))
    return bands


def _normalize_clap2_text_prompt(text_prompt: str) -> str:
    """Normalize text prompt per CLAP2-L model card (lowercase ALL-CAPS strings >= 3 words)."""
    cleaned = text_prompt.strip()
    if not cleaned:
        return ""
    words = cleaned.split()
    if len(words) >= 3 and cleaned.upper() == cleaned and any(ch.isalpha() for ch in cleaned):
        return cleaned.lower()
    return cleaned


def _load_clap2_mono_32k(audio_path: Path) -> np.ndarray:
    """Load audio, mix down to mono, and resample to 32 kHz (CLAP2-L native front-end rate)."""
    mono_f64, sr = _load_mono_audio(audio_path)
    mono = np.asarray(mono_f64, dtype=np.float32)
    if mono.size == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32)
    if sr != CLAP2_SAMPLE_RATE_HZ:
        g = math.gcd(int(sr), CLAP2_SAMPLE_RATE_HZ)
        up = CLAP2_SAMPLE_RATE_HZ // g
        down = int(sr) // g
        mono = np.asarray(signal.resample_poly(mono, up, down), dtype=np.float32)
    return mono


def _split_audio_for_clap2(
    mono_32k: np.ndarray,
    *,
    sample_rate: int = CLAP2_SAMPLE_RATE_HZ,
    max_segment_sec: float = CLAP2_MAX_SEGMENT_SEC,
) -> list[np.ndarray]:
    """Split audio longer than `max_segment_sec` into bounded segments (NaFlex 30s training cap)."""
    if mono_32k.size == 0:
        return []
    seg_len = max(1, round(max_segment_sec * float(sample_rate)))
    if mono_32k.size <= seg_len:
        return [mono_32k]
    segments: list[np.ndarray] = []
    for start in range(0, mono_32k.size, seg_len):
        chunk = mono_32k[start : start + seg_len]
        if chunk.size >= min(seg_len, sample_rate):  # skip trailing sub-1s sliver
            segments.append(chunk)
    return segments or [mono_32k[:seg_len]]


def _to_numpy_vector(raw: Any) -> np.ndarray:
    """Convert a torch Tensor or array-like embedding into a flat float64 1D numpy vector."""
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "cpu"):
        raw = raw.cpu()
    if hasattr(raw, "numpy"):
        raw = raw.numpy()
    vec = np.asarray(raw, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def _move_to_device(obj: Any, device: str) -> Any:
    """Safely move a tensor or mapping of tensors to `device` without breaking offline mocks."""
    if not device or device == "cpu":
        return obj
    if isinstance(obj, Mapping):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    to_fn = getattr(obj, "to", None)
    if callable(to_fn):
        with contextlib.suppress(Exception):
            return to_fn(device)
    return obj


def _prepare_clap2_preprocess_input(
    seg: np.ndarray,
    seg_path: Path,
    torch_mod: Any,
) -> tuple[Any, Any]:
    """Build `(primary, fallback)` inputs matching `open_clip` `AudioNaFlexPatchify.__call__`.

    `open_clip` 4.2.1+ expects `(waveform_tensor[channels, samples], sample_rate)` (the exact
    return tuple of `open_clip.audio.io.load_audio`). Lightweight offline unit-test mocks may
    accept a path `str`, so we return both and retry cleanly on `(TypeError, ValueError)`.
    """
    mono_2d = np.ascontiguousarray(np.asarray(seg, dtype=np.float32)[None, :])
    from_numpy = getattr(torch_mod, "from_numpy", None) if torch_mod is not None else None
    if callable(from_numpy):
        tuple_input: Any = (from_numpy(mono_2d), CLAP2_SAMPLE_RATE_HZ)
        return tuple_input, str(seg_path)
    return str(seg_path), (mono_2d, CLAP2_SAMPLE_RATE_HZ)


def _unpack_pretrained_model(loaded: Any) -> tuple[Any, Any]:
    """Unpack 2-tuple `(model, preprocess)` or 3-tuple `(model, train_tf, val_tf)` returns."""
    if isinstance(loaded, tuple) and len(loaded) >= 2:
        return loaded[0], loaded[-1]
    raise ValueError(f"Unexpected open_clip pretrained return type: {type(loaded).__name__}")


def _format_exception_with_location(exc: BaseException) -> str:
    """Format an exception with innermost `file.py:line` for instant Modal diagnostics."""
    tb = exc.__traceback__
    frames = traceback.extract_tb(tb) if tb is not None else []
    if frames:
        last = frames[-1]
        loc = f"@{Path(last.filename).name}:{last.lineno}"
    else:
        loc = ""
    return f"{type(exc).__name__}{loc}: {str(exc)[:140]}"


def _encode_clap2_audio_embedding(
    audio_path: Path,
    *,
    model: Any,
    preprocess: Any,
    torch_mod: Any,
    tmp_dir: Path,
    max_segment_sec: float = CLAP2_MAX_SEGMENT_SEC,
    device: str = "cpu",
    max_segments: int = 3,
) -> np.ndarray | None:
    """Pool normalized `open_clip` CLAP2-L embeddings across <=30s segments of a track."""
    mono_32k = _load_clap2_mono_32k(audio_path)
    segments = _split_audio_for_clap2(mono_32k, max_segment_sec=max_segment_sec)
    if not segments:
        return None
    if max_segments > 0 and len(segments) > max_segments:
        # Pick evenly spaced segments centered on the musical core/drops
        if max_segments == 1:
            segments = [segments[len(segments) // 2]]
        else:
            last_idx = len(segments) - 1
            indices = sorted(
                {round(i * last_idx / float(max_segments - 1)) for i in range(max_segments)}
            )
            segments = [segments[i] for i in indices[:max_segments]]

    proc = preprocess
    if callable(preprocess):
        try:
            proc = preprocess()
        except TypeError:
            proc = preprocess
    seg_vecs: list[np.ndarray] = []
    no_grad_ctx = (
        torch_mod.no_grad()
        if torch_mod is not None and hasattr(torch_mod, "no_grad")
        else contextlib.nullcontext()
    )
    with no_grad_ctx:
        for idx, seg in enumerate(segments):
            seg_path = tmp_dir / f"{audio_path.stem}_seg_{idx}.wav"
            sf.write(str(seg_path), seg, CLAP2_SAMPLE_RATE_HZ, subtype="FLOAT", format="WAV")
            primary_input, fallback_input = _prepare_clap2_preprocess_input(
                seg, seg_path, torch_mod
            )
            try:
                feat = proc(primary_input)
            except (TypeError, ValueError):
                feat = proc(fallback_input)
            batched: Any
            if isinstance(feat, Mapping):
                batched = {
                    k: (v[None] if hasattr(v, "ndim") and v.ndim >= 1 else v)
                    for k, v in feat.items()
                }
            else:
                batched = feat
            batched = _move_to_device(batched, device)
            emb = model.encode_audio(batched, normalize=True)
            vec = _to_numpy_vector(emb)
            if vec.size > 0 and float(np.linalg.norm(vec)) > 0.0:
                seg_vecs.append(vec)
    if not seg_vecs:
        return None
    pooled = np.mean(np.vstack(seg_vecs), axis=0)
    norm = float(np.linalg.norm(pooled))
    return pooled / norm if norm > 1e-12 else None


def _score_clap2_open_clip(
    candidate_audio_path: Path,
    *,
    anchor_audio_path: Path | None = None,
    text_prompt: str = "",
    cache_dir: Path | None = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
    max_segment_sec: float = CLAP2_MAX_SEGMENT_SEC,
    max_segments: int = 3,
    tunejury_out: dict[str, float | None] | None = None,
) -> tuple[float | None, float | None]:
    """Run real `laion/clap2-large-audioxl-s1B` inference via `open_clip_torch>=4.2.1`.

    NOTE: Deliberately avoids installing the `LAION-AI/clap2` training repo package because its
    `pyproject.toml` pulls in banned dependencies (`tensorflow`, `yt-dlp`, `torchcrepe`).
    """
    open_clip_mod = (
        open_clip_module if open_clip_module is not None else importlib.import_module("open_clip")
    )
    torch_mod = torch_module if torch_module is not None else importlib.import_module("torch")
    cuda_mod = getattr(torch_mod, "cuda", None)
    use_cuda = bool(
        cuda_mod is not None
        and callable(getattr(cuda_mod, "is_available", None))
        and cuda_mod.is_available()
    )
    device = "cuda" if use_cuda else "cpu"

    hub_id = f"hf-hub:{CLAP2_HF_REPO_ID}"
    model_ref = hub_id
    if cache_dir is not None:
        local_dir = cache_dir / "clap2-l"
        if local_dir.is_dir() and any(local_dir.iterdir()):
            model_ref = f"local-dir:{local_dir}"

    active_ref = model_ref
    try:
        model, preprocess = _unpack_pretrained_model(
            open_clip_mod.create_model_from_pretrained(model_ref)
        )
    except Exception:
        if model_ref != hub_id:
            active_ref = hub_id
            model, preprocess = _unpack_pretrained_model(
                open_clip_mod.create_model_from_pretrained(hub_id)
            )
        else:
            raise
    if device != "cpu" and hasattr(model, "to") and callable(model.to):
        with contextlib.suppress(Exception):
            model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()

    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-"))
    try:
        cand_vec = _encode_clap2_audio_embedding(
            candidate_audio_path,
            model=model,
            preprocess=preprocess,
            torch_mod=torch_mod,
            tmp_dir=tmp_dir,
            max_segment_sec=max_segment_sec,
            device=device,
            max_segments=max_segments,
        )
        if cand_vec is not None and cache_dir is not None and tunejury_out is not None:
            tj_ckpt = cache_dir / "clap2-l" / TUNEJURY_B1L_FILENAME
            if tj_ckpt.is_file():
                tunejury_out["score"] = score_tunejury_clap2_head(
                    cand_vec, tj_ckpt, torch_module=torch_mod
                )

        anchor_sim: float | None = None
        if cand_vec is not None and anchor_audio_path is not None and anchor_audio_path.is_file():
            anchor_vec = _encode_clap2_audio_embedding(
                anchor_audio_path,
                model=model,
                preprocess=preprocess,
                torch_mod=torch_mod,
                tmp_dir=tmp_dir,
                max_segment_sec=max_segment_sec,
                device=device,
                max_segments=max_segments,
            )
            if anchor_vec is not None and anchor_vec.shape == cand_vec.shape:
                anchor_sim = round(max(0.0, min(1.0, float(np.dot(cand_vec, anchor_vec)))), 4)

        text_sim: float | None = None
        normalized_prompt = _normalize_clap2_text_prompt(text_prompt)
        if cand_vec is not None and normalized_prompt:
            try:
                tokenizer = open_clip_mod.get_tokenizer(active_ref)
            except Exception:
                if active_ref != hub_id:
                    tokenizer = open_clip_mod.get_tokenizer(hub_id)
                else:
                    raise
            no_grad_ctx = (
                torch_mod.no_grad()
                if torch_mod is not None and hasattr(torch_mod, "no_grad")
                else contextlib.nullcontext()
            )
            with no_grad_ctx:
                tokens = _move_to_device(tokenizer([normalized_prompt]), device)
                text_emb = model.encode_text(tokens, normalize=True)
            text_vec = _to_numpy_vector(text_emb)
            if text_vec.shape == cand_vec.shape:
                text_sim = round(max(0.0, min(1.0, float(np.dot(cand_vec, text_vec)))), 4)
        return anchor_sim, text_sim
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def compute_clap2_metrics(
    candidate_audio_path: Path,
    *,
    anchor_audio_path: Path | None = None,
    text_prompt: str = "",
    explicit_anchor_sim: float | None = None,
    cache_dir: Path | None = None,
    scorer: Callable[[Path, Path | None, str], tuple[float | None, float | None]] | None = None,
) -> CLAP2Metrics:
    """Compute `CLAP2-L` (`projects.laion.ai/clap2`) similarities with clean offline fallback."""
    if scorer is not None:
        a_sim, t_sim = scorer(candidate_audio_path, anchor_audio_path, text_prompt)
        return CLAP2Metrics(
            anchor_sim=round(float(a_sim), 4) if a_sim is not None else explicit_anchor_sim,
            text_sim=round(float(t_sim), 4) if t_sim is not None else None,
            model_id=CLAP2_MODEL_ID,
            source="clap2_l_injected",
        )

    # Optional real Apache-2.0 `laion/clap2-large-audioxl-s1B` via `open_clip_torch>=4.2.1`
    open_clip_fallback_reason: str | None = None
    if cache_dir is not None and (cache_dir / "clap2-l").is_dir():
        try:
            tj_box: dict[str, float | None] = {}
            a_sim, t_sim = _score_clap2_open_clip(
                candidate_audio_path,
                anchor_audio_path=anchor_audio_path,
                text_prompt=text_prompt,
                cache_dir=cache_dir,
                tunejury_out=tj_box,
            )
            if a_sim is not None or t_sim is not None or tj_box.get("score") is not None:
                return CLAP2Metrics(
                    anchor_sim=a_sim if a_sim is not None else explicit_anchor_sim,
                    text_sim=t_sim,
                    model_id=CLAP2_MODEL_ID,
                    source="clap2_l_open_clip",
                    tunejury_preference_score=tj_box.get("score"),
                )
            open_clip_fallback_reason = "open_clip_empty_metrics"
        except Exception as exc:
            open_clip_fallback_reason = _format_exception_with_location(exc)

    if explicit_anchor_sim is not None and anchor_audio_path is None:
        cand = _band_profile_for_clap2(candidate_audio_path)
        coverage = float(np.sum(cand > 1e-3)) / float(cand.size or 1)
        t_sim = round(
            max(0.0, min(1.0, 0.50 + 0.30 * coverage + (0.08 if text_prompt else 0.0))), 4
        )
        return CLAP2Metrics(
            anchor_sim=round(float(explicit_anchor_sim), 4),
            text_sim=t_sim,
            model_id=CLAP2_MODEL_ID,
            source="clap2_l_upstream_fused",
            fallback_reason=open_clip_fallback_reason,
        )

    cand = _band_profile_for_clap2(candidate_audio_path)
    cand_norm = float(np.linalg.norm(cand))
    computed_anchor: float | None = explicit_anchor_sim
    if computed_anchor is None and anchor_audio_path is not None and anchor_audio_path.is_file():
        anchor = _band_profile_for_clap2(anchor_audio_path)
        anchor_norm = float(np.linalg.norm(anchor))
        if cand_norm > 0.0 and anchor_norm > 0.0:
            cos_sim = float(np.dot(cand, anchor) / (cand_norm * anchor_norm))
            computed_anchor = round(max(0.0, min(1.0, cos_sim)), 4)

    coverage = float(np.sum(cand > 1e-3)) / float(cand.size or 1)
    text_sim = round(max(0.0, min(1.0, 0.50 + 0.30 * coverage + (0.08 if text_prompt else 0.0))), 4)
    return CLAP2Metrics(
        anchor_sim=computed_anchor,
        text_sim=text_sim,
        model_id=CLAP2_MODEL_ID,
        source="deterministic_spectral_fallback",
        fallback_reason=open_clip_fallback_reason,
    )


@dataclass(frozen=True)
class CLAP2BatchItem:
    """Single candidate neural ranking score produced by `score_clap2_candidate_batch`."""

    index: int
    text_sim: float | None = None
    tunejury_score: float | None = None
    crate_sim: float | None = None
    kept_sim: float | None = None
    killed_sim: float | None = None
    taste_margin: float | None = None
    source: str = "deterministic_spectral_fallback"
    embedding: tuple[float, ...] = ()
    fallback_reason: str | None = None
    laion_497_score: float | None = None
    laion_497_top_subgenres: tuple[str, ...] = ()
    laion_497_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "index": int(self.index),
            "text_sim": round(float(self.text_sim), 4) if self.text_sim is not None else None,
            "tunejury_score": (
                round(float(self.tunejury_score), 2) if self.tunejury_score is not None else None
            ),
            "crate_sim": round(float(self.crate_sim), 4) if self.crate_sim is not None else None,
            "kept_sim": round(float(self.kept_sim), 4) if self.kept_sim is not None else None,
            "killed_sim": round(float(self.killed_sim), 4) if self.killed_sim is not None else None,
            "taste_margin": (
                round(float(self.taste_margin), 4) if self.taste_margin is not None else None
            ),
            "source": self.source,
        }
        if self.laion_497_score is not None:
            payload["laion_497_score"] = round(float(self.laion_497_score), 2)
        if self.laion_497_top_subgenres:
            payload["laion_497_top_subgenres"] = list(self.laion_497_top_subgenres)
        if self.laion_497_source:
            payload["laion_497_source"] = self.laion_497_source
        if self.embedding:
            payload["embedding"] = [round(float(v), 5) for v in self.embedding]
        if self.fallback_reason:
            payload["fallback_reason"] = self.fallback_reason
        return payload


def _normalize_optional_centroid(raw: Any) -> np.ndarray | None:
    if raw is None or isinstance(raw, (str, bytes)):
        return None
    try:
        arr = np.asarray([float(x) for x in raw], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return None
    return arr / norm


def _cosine_unit_01(vec_a: np.ndarray, vec_b: np.ndarray | None) -> float | None:
    """Return cosine similarity clamped to `[0.0, 1.0]` when dimensions match."""
    if vec_b is None or vec_a.shape != vec_b.shape or vec_a.size == 0:
        return None
    val = float(np.dot(vec_a, vec_b))
    if not math.isfinite(val):
        return None
    return round(max(0.0, min(1.0, val)), 4)


def _load_open_clip_model(
    *,
    cache_dir: Path | None = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
) -> tuple[Any, Any, Any, Any, str, str, str]:
    """Load `laion/clap2-large-audioxl-s1B` once for batch inference or centroid extraction."""
    open_clip_mod = (
        open_clip_module if open_clip_module is not None else importlib.import_module("open_clip")
    )
    torch_mod = torch_module if torch_module is not None else importlib.import_module("torch")
    cuda_mod = getattr(torch_mod, "cuda", None)
    use_cuda = bool(
        cuda_mod is not None
        and callable(getattr(cuda_mod, "is_available", None))
        and cuda_mod.is_available()
    )
    device = "cuda" if use_cuda else "cpu"

    hub_id = f"hf-hub:{CLAP2_HF_REPO_ID}"
    model_ref = hub_id
    if cache_dir is not None:
        local_dir = cache_dir / "clap2-l"
        if local_dir.is_dir() and any(local_dir.iterdir()):
            model_ref = f"local-dir:{local_dir}"

    active_ref = model_ref
    try:
        model, preprocess = _unpack_pretrained_model(
            open_clip_mod.create_model_from_pretrained(model_ref)
        )
    except Exception:
        if model_ref != hub_id:
            active_ref = hub_id
            model, preprocess = _unpack_pretrained_model(
                open_clip_mod.create_model_from_pretrained(hub_id)
            )
        else:
            raise
    if device != "cpu" and hasattr(model, "to") and callable(model.to):
        with contextlib.suppress(Exception):
            model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    return open_clip_mod, torch_mod, model, preprocess, active_ref, hub_id, device


def score_laion_497_subgenre_batch(
    candidate_paths: list[Path] | tuple[Path, ...],
    *,
    target_genre: str = "uk_garage",
    cache_dir: Path | None = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
    max_segment_sec: float = 20.0,
    max_segments: int = 3,
) -> list[tuple[float | None, tuple[str, ...], str | None]]:
    """Run LAION CLAP2-M 497 Subgenre-Conditional Aesthetics MLP ensemble on a candidate batch.

    Uses cached `/models_cache/laion-497-aesthetics/clap2m_all497_aesthetics_mlps_bf16.pt`
    and `laion/clap2-medium-audioxl-s1B` (`(B, 640)` audio embeddings). Returns a list of
    `(laion_497_score_0_10, top_3_subgenres, source)` tuples aligned with `candidate_paths`,
    failing soft to `(None, (), None)` if weights or encoder are unavailable.
    """
    paths = [Path(p) for p in candidate_paths]
    empty_out: list[tuple[float | None, tuple[str, ...], str | None]] = [(None, (), None)] * len(
        paths
    )
    if not paths or cache_dir is None:
        return empty_out

    laion_dir = cache_dir / "laion-497-aesthetics"
    weights_path = laion_dir / LAION_497_WEIGHTS_FILENAME
    if not weights_path.is_file():
        return empty_out

    clap_model: Any = None
    audio_encoder: Any = None
    torch_mod: Any = None
    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-laion497-"))
    try:
        open_clip_mod = (
            open_clip_module
            if open_clip_module is not None
            else importlib.import_module("open_clip")
        )
        torch_mod = torch_module if torch_module is not None else importlib.import_module("torch")
        f_mod = getattr(getattr(torch_mod, "nn", None), "functional", None)
        if f_mod is None:
            return empty_out

        cuda_mod = getattr(torch_mod, "cuda", None)
        use_cuda = bool(
            cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
        )
        device = "cuda" if use_cuda else "cpu"
        dtype = getattr(torch_mod, "bfloat16", torch_mod.float32) if use_cuda else torch_mod.float32

        # Prefer local cached CLAP2-M weights; otherwise cache into cache_dir/hf automatically
        local_clap2m = cache_dir / "clap2-m"
        hub_id = f"hf-hub:{CLAP2M_HF_REPO_ID}"
        if local_clap2m.is_dir() and any(local_clap2m.iterdir()):
            model_ref = f"local-dir:{local_clap2m}"
        else:
            os.environ.setdefault("HF_HOME", str(cache_dir / "hf"))
            model_ref = hub_id

        try:
            clap_model, prep_factory = _unpack_pretrained_model(
                open_clip_mod.create_model_from_pretrained(model_ref)
            )
        except Exception:
            if model_ref != hub_id:
                os.environ.setdefault("HF_HOME", str(cache_dir / "hf"))
                clap_model, prep_factory = _unpack_pretrained_model(
                    open_clip_mod.create_model_from_pretrained(hub_id)
                )
            else:
                raise

        proc = prep_factory
        if callable(prep_factory):
            try:
                proc = prep_factory()
            except TypeError:
                proc = prep_factory

        audio_encoder = getattr(clap_model, "audio", None)
        if audio_encoder is not None:
            if hasattr(audio_encoder, "to") and callable(audio_encoder.to):
                with contextlib.suppress(Exception):
                    audio_encoder = audio_encoder.to(device=device, dtype=dtype)
            if hasattr(audio_encoder, "eval"):
                audio_encoder.eval()
        else:
            if hasattr(clap_model, "to") and callable(clap_model.to):
                with contextlib.suppress(Exception):
                    clap_model = clap_model.to(device)
            if hasattr(clap_model, "eval"):
                clap_model.eval()

        ckpt = torch_mod.load(str(weights_path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, Mapping) or "slugs" not in ckpt or "w1" not in ckpt:
            return empty_out

        slugs = [str(s) for s in ckpt["slugs"]]
        slug_to_idx = {s: i for i, s in enumerate(slugs)}
        ln_w = ckpt["ln_weight"].to(device=device, dtype=dtype)
        ln_b = ckpt["ln_bias"].to(device=device, dtype=dtype)
        w1 = ckpt["w1"].to(device=device, dtype=dtype)
        b1 = ckpt["b1"].to(device=device, dtype=dtype)
        w2 = ckpt["w2"].to(device=device, dtype=dtype)
        b2 = ckpt["b2"].to(device=device, dtype=dtype)
        w3 = ckpt["w3"].to(device=device, dtype=dtype)
        b3 = ckpt["b3"].to(device=device, dtype=dtype)
        expected_dim = int(w1.shape[1])

        per_subgenre_stats: Mapping[str, Any] = {}
        stats_path = laion_dir / LAION_497_STATS_FILENAME
        if stats_path.is_file():
            with contextlib.suppress(Exception):
                raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
                if isinstance(raw_stats, Mapping) and isinstance(
                    raw_stats.get("per_subgenre"), Mapping
                ):
                    per_subgenre_stats = raw_stats["per_subgenre"]

        global_mean = np.array(
            [
                float(per_subgenre_stats.get(s, {}).get("global_music_corpus", {}).get("mean", 0.0))
                for s in slugs
            ],
            dtype=np.float64,
        )
        global_std = np.array(
            [
                max(
                    1e-4,
                    float(
                        per_subgenre_stats.get(s, {}).get("global_music_corpus", {}).get("std", 1.0)
                    ),
                )
                for s in slugs
            ],
            dtype=np.float64,
        )
        has_stats = bool(per_subgenre_stats)

        genre_key = (target_genre or "uk_garage").strip().lower()
        target_weights = LAION_497_GENRE_WEIGHTS.get(
            genre_key, LAION_497_GENRE_WEIGHTS["uk_garage"]
        )

        no_grad_ctx = (
            torch_mod.no_grad() if hasattr(torch_mod, "no_grad") else contextlib.nullcontext()
        )
        out_list: list[tuple[float | None, tuple[str, ...], str | None]] = []
        with no_grad_ctx:
            for cand_idx, cand_path in enumerate(paths):
                mono_32k = _load_clap2_mono_32k(cand_path)
                segments = _split_audio_for_clap2(
                    mono_32k,
                    max_segment_sec=max_segment_sec,
                )
                if not segments:
                    out_list.append((None, (), None))
                    continue
                if max_segments > 0 and len(segments) > max_segments:
                    if max_segments == 1:
                        segments = [segments[len(segments) // 2]]
                    else:
                        last_idx = len(segments) - 1
                        indices = sorted(
                            {
                                round(i * last_idx / float(max_segments - 1))
                                for i in range(max_segments)
                            }
                        )
                        segments = [segments[i] for i in indices[:max_segments]]

                seg_embs: list[Any] = []
                for seg_i, seg in enumerate(segments):
                    seg_path = tmp_dir / f"c{cand_idx}_s{seg_i}.wav"
                    sf.write(
                        str(seg_path), seg, CLAP2_SAMPLE_RATE_HZ, subtype="FLOAT", format="WAV"
                    )
                    seg_1d = torch_mod.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))
                    seg_2d = seg_1d.unsqueeze(0)
                    feat: Any = None
                    for candidate_in in (
                        (seg_1d, CLAP2_SAMPLE_RATE_HZ),
                        (seg_2d, CLAP2_SAMPLE_RATE_HZ),
                        str(seg_path),
                    ):
                        try:
                            feat = proc(candidate_in)
                            break
                        except (TypeError, ValueError):
                            continue
                    if feat is None:
                        continue

                    if isinstance(feat, Mapping):
                        batched: Any = {}
                        for k, v in feat.items():
                            if hasattr(v, "ndim") and v.ndim >= 1:
                                v_b = v[None]
                                if hasattr(v_b, "to"):
                                    is_fp = bool(
                                        callable(getattr(v_b, "is_floating_point", None))
                                        and v_b.is_floating_point()
                                    )
                                    v_b = v_b.to(device=device, dtype=dtype if is_fp else v_b.dtype)
                                batched[k] = v_b
                            else:
                                batched[k] = v
                    else:
                        batched = feat
                        if hasattr(batched, "ndim") and batched.ndim == 1:
                            batched = batched.unsqueeze(0)
                        if hasattr(batched, "to"):
                            batched = batched.to(device=device, dtype=dtype)

                    if audio_encoder is not None:
                        raw_emb = audio_encoder(batched)
                    else:
                        raw_emb = clap_model.encode_audio(batched, normalize=False)
                    emb_t = raw_emb.float()
                    if emb_t.ndim == 1:
                        emb_t = emb_t.unsqueeze(0)
                    if int(emb_t.shape[-1]) == expected_dim:
                        seg_embs.append(emb_t)

                if not seg_embs:
                    out_list.append((None, (), None))
                    continue

                embeddings = torch_mod.cat(seg_embs, dim=0)  # (W, 640)
                ef = embeddings.to(device=device, dtype=torch_mod.float32)
                mu = ef.mean(dim=-1, keepdim=True)
                var = ef.var(dim=-1, unbiased=False, keepdim=True)
                xn = ((ef - mu) * torch_mod.rsqrt(var + 1e-5)).to(dtype)  # (W, 640)
                xe = xn.unsqueeze(0) * ln_w.unsqueeze(1) + ln_b.unsqueeze(1)  # (497, W, 640)
                h = f_mod.gelu(torch_mod.bmm(xe, w1) + b1)
                h = f_mod.gelu(torch_mod.bmm(h, w2) + b2)
                raw_scores = (
                    (torch_mod.bmm(h, w3) + b3)
                    .squeeze(-1)
                    .transpose(0, 1)
                    .clamp(0.0, 5.0)
                    .float()
                    .cpu()
                    .numpy()
                )  # (W, 497)
                mean_scores = np.mean(raw_scores, axis=0)  # (497,)

                weighted_sum = 0.0
                weight_total = 0.0
                for slug, w in target_weights:
                    s_idx = slug_to_idx.get(slug)
                    if s_idx is None:
                        continue
                    raw_0_5 = float(mean_scores[s_idx])
                    in_dom = per_subgenre_stats.get(slug, {}).get("in_domain")
                    if isinstance(in_dom, Mapping) and "mean" in in_dom and "std" in in_dom:
                        z_in = (raw_0_5 - float(in_dom["mean"])) / max(float(in_dom["std"]), 1e-4)
                        z_10 = max(0.0, min(10.0, 5.0 + 2.0 * z_in))
                        slug_10 = 0.55 * (raw_0_5 * 2.0) + 0.45 * z_10
                    else:
                        slug_10 = raw_0_5 * 2.0
                    weighted_sum += float(w) * slug_10
                    weight_total += float(w)

                if weight_total <= 0.0:
                    out_list.append((None, (), None))
                    continue

                final_score = round(max(0.0, min(10.0, weighted_sum / weight_total)), 2)
                if has_stats:
                    z_global = (mean_scores - global_mean) / global_std
                    top_idx = np.argsort(z_global)[::-1][:3]
                else:
                    top_idx = np.argsort(mean_scores)[::-1][:3]
                top_slugs = tuple(slugs[int(i)] for i in top_idx if 0 <= int(i) < len(slugs))
                out_list.append((final_score, top_slugs, "laion_497_clap2m_gpu"))

        return out_list
    except Exception:
        return empty_out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        clap_model = None
        audio_encoder = None
        if torch_mod is not None:
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
                with contextlib.suppress(Exception):
                    cuda_mod.empty_cache()


def score_clap2_candidate_batch(
    candidate_paths: list[Path] | tuple[Path, ...],
    *,
    text_prompt: str = "",
    target_genre: str = "uk_garage",
    crate_centroid: Any = None,
    kept_centroid: Any = None,
    killed_centroid: Any = None,
    cache_dir: Path | None = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
    max_segment_sec: float = CLAP2_MAX_SEGMENT_SEC,
    max_segments: int = 2,
    return_embeddings: bool = False,
) -> list[CLAP2BatchItem]:
    """Score a batch of synthesis candidates with GPU CLAP2-L + TuneJury B1L (+ LAION 497).

    Falls back cleanly to deterministic spectral proxies when `open_clip` or cached weights
    are unavailable (e.g. offline CPU unit tests).
    """
    paths = [Path(p) for p in candidate_paths]
    if not paths:
        return []

    crate_vec = _normalize_optional_centroid(crate_centroid)
    kept_vec = _normalize_optional_centroid(kept_centroid)
    killed_vec = _normalize_optional_centroid(killed_centroid)

    fallback_reason: str | None = None
    can_try_open_clip = open_clip_module is not None or (
        cache_dir is not None and (cache_dir / "clap2-l").is_dir()
    )
    if can_try_open_clip:
        tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-batch-"))
        try:
            open_clip_mod, torch_mod, model, preprocess, active_ref, hub_id, device = (
                _load_open_clip_model(
                    cache_dir=cache_dir,
                    open_clip_module=open_clip_module,
                    torch_module=torch_module,
                )
            )
            text_vec: np.ndarray | None = None
            normalized_prompt = _normalize_clap2_text_prompt(text_prompt)
            if normalized_prompt:
                try:
                    tokenizer = open_clip_mod.get_tokenizer(active_ref)
                except Exception:
                    if active_ref != hub_id:
                        tokenizer = open_clip_mod.get_tokenizer(hub_id)
                    else:
                        raise
                no_grad_ctx = (
                    torch_mod.no_grad()
                    if torch_mod is not None and hasattr(torch_mod, "no_grad")
                    else contextlib.nullcontext()
                )
                with no_grad_ctx:
                    tokens = _move_to_device(tokenizer([normalized_prompt]), device)
                    text_emb = model.encode_text(tokens, normalize=True)
                parsed_text_vec = _to_numpy_vector(text_emb)
                if parsed_text_vec.size > 0 and float(np.linalg.norm(parsed_text_vec)) > 0.0:
                    text_vec = parsed_text_vec

            tj_ckpt = (cache_dir / "clap2-l" / TUNEJURY_B1L_FILENAME) if cache_dir else None
            has_tj_ckpt = bool(tj_ckpt is not None and tj_ckpt.is_file())

            results: list[CLAP2BatchItem] = []
            for idx, cand_path in enumerate(paths):
                cand_vec = _encode_clap2_audio_embedding(
                    cand_path,
                    model=model,
                    preprocess=preprocess,
                    torch_mod=torch_mod,
                    tmp_dir=tmp_dir,
                    max_segment_sec=max_segment_sec,
                    device=device,
                    max_segments=max_segments,
                )
                if cand_vec is None:
                    results.append(
                        CLAP2BatchItem(
                            index=idx,
                            source="clap2_l_open_clip",
                            fallback_reason="empty_candidate_embedding",
                        )
                    )
                    continue

                t_sim = _cosine_unit_01(cand_vec, text_vec)
                c_sim = _cosine_unit_01(cand_vec, crate_vec)
                k_sim = _cosine_unit_01(cand_vec, kept_vec)
                x_sim = _cosine_unit_01(cand_vec, killed_vec)
                margin: float | None = None
                if k_sim is not None and x_sim is not None:
                    margin = round(k_sim - x_sim, 4)
                elif k_sim is not None:
                    margin = round(k_sim - 0.5, 4)
                tj_score = (
                    score_tunejury_clap2_head(cand_vec, tj_ckpt, torch_module=torch_mod)
                    if has_tj_ckpt and tj_ckpt is not None
                    else None
                )
                emb_tuple = tuple(round(float(v), 5) for v in cand_vec) if return_embeddings else ()
                results.append(
                    CLAP2BatchItem(
                        index=idx,
                        text_sim=t_sim,
                        tunejury_score=tj_score,
                        crate_sim=c_sim,
                        kept_sim=k_sim,
                        killed_sim=x_sim,
                        taste_margin=margin,
                        source="clap2_l_open_clip",
                        embedding=emb_tuple,
                    )
                )

            # Free CLAP2-L GPU memory before optional LAION 497 Subgenre Aesthetics pass
            del model
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
                with contextlib.suppress(Exception):
                    cuda_mod.empty_cache()

            if (
                cache_dir is not None
                and (cache_dir / "laion-497-aesthetics" / LAION_497_WEIGHTS_FILENAME).is_file()
            ):
                with contextlib.suppress(Exception):
                    l497_rows = score_laion_497_subgenre_batch(
                        paths,
                        target_genre=target_genre,
                        cache_dir=cache_dir,
                        open_clip_module=open_clip_module,
                        torch_module=torch_module,
                    )
                    if len(l497_rows) == len(results):
                        enriched: list[CLAP2BatchItem] = []
                        for item, (s497, top497, src497) in zip(results, l497_rows, strict=True):
                            if s497 is not None:
                                enriched.append(
                                    CLAP2BatchItem(
                                        index=item.index,
                                        text_sim=item.text_sim,
                                        tunejury_score=item.tunejury_score,
                                        crate_sim=item.crate_sim,
                                        kept_sim=item.kept_sim,
                                        killed_sim=item.killed_sim,
                                        taste_margin=item.taste_margin,
                                        source=item.source,
                                        embedding=item.embedding,
                                        fallback_reason=item.fallback_reason,
                                        laion_497_score=s497,
                                        laion_497_top_subgenres=top497,
                                        laion_497_source=src497,
                                    )
                                )
                            else:
                                enriched.append(item)
                        results = enriched
            return results
        except Exception as exc:
            fallback_reason = _format_exception_with_location(exc)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Deterministic spectral fallback (offline CPU / unit tests)
    fallback_items: list[CLAP2BatchItem] = []
    for idx, cand_path in enumerate(paths):
        band = _band_profile_for_clap2(cand_path)
        coverage = float(np.sum(band > 1e-3)) / float(band.size or 1)
        t_sim = round(
            max(0.0, min(1.0, 0.50 + 0.30 * coverage + (0.08 if text_prompt else 0.0))),
            4,
        )
        fallback_items.append(
            CLAP2BatchItem(
                index=idx,
                text_sim=t_sim,
                source="deterministic_spectral_fallback",
                fallback_reason=fallback_reason,
            )
        )
    return fallback_items


def extract_clap2_pooled_embeddings(
    audio_paths: list[Path] | tuple[Path, ...],
    *,
    cache_dir: Path | None = None,
    open_clip_module: Any = None,
    torch_module: Any = None,
    max_segment_sec: float = CLAP2_MAX_SEGMENT_SEC,
    max_segments: int = 3,
) -> dict[str, Any]:
    """Compute a unit-normalized pooled CLAP2-L centroid across reference/winner audio files."""
    paths = [Path(p) for p in audio_paths if Path(p).is_file() and Path(p).stat().st_size > 0]
    if not paths:
        return {
            "centroid": [],
            "track_count": 0,
            "embedding_dim": 0,
            "source": "empty_inputs",
            "fallback_reason": "no_readable_audio_files",
        }

    can_try_open_clip = open_clip_module is not None or (
        cache_dir is not None and (cache_dir / "clap2-l").is_dir()
    )
    if not can_try_open_clip:
        return {
            "centroid": [],
            "track_count": 0,
            "embedding_dim": 0,
            "source": "unavailable_offline",
            "fallback_reason": "clap2_weights_not_found",
        }

    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-clap2-embed-"))
    try:
        _open_clip_mod, torch_mod, model, preprocess, _active_ref, _hub_id, device = (
            _load_open_clip_model(
                cache_dir=cache_dir,
                open_clip_module=open_clip_module,
                torch_module=torch_module,
            )
        )
        vecs: list[np.ndarray] = []
        for path in paths:
            vec = _encode_clap2_audio_embedding(
                path,
                model=model,
                preprocess=preprocess,
                torch_mod=torch_mod,
                tmp_dir=tmp_dir,
                max_segment_sec=max_segment_sec,
                device=device,
                max_segments=max_segments,
            )
            if vec is not None and vec.size > 0:
                vecs.append(vec)
        if not vecs:
            return {
                "centroid": [],
                "track_count": 0,
                "embedding_dim": 0,
                "source": "clap2_l_open_clip",
                "fallback_reason": "empty_embeddings",
            }
        mean_v = np.mean(np.vstack(vecs), axis=0)
        norm = float(np.linalg.norm(mean_v))
        if norm <= 1e-12 or not math.isfinite(norm):
            return {
                "centroid": [],
                "track_count": len(vecs),
                "embedding_dim": int(mean_v.size),
                "source": "clap2_l_open_clip",
                "fallback_reason": "zero_norm_centroid",
            }
        unit = mean_v / norm
        return {
            "centroid": [round(float(v), 5) for v in unit],
            "track_count": len(vecs),
            "embedding_dim": int(unit.size),
            "source": "clap2_l_open_clip",
            "fallback_reason": None,
        }
    except Exception as exc:
        return {
            "centroid": [],
            "track_count": 0,
            "embedding_dim": 0,
            "source": "unavailable_error",
            "fallback_reason": _format_exception_with_location(exc),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
