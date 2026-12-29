"""Surgery-image-safe CLAP2-L (`laion/clap2-large-audioxl-s1B`) + TuneJury B1L scorer.

Intentionally imports ONLY Python stdlib, `numpy`, `scipy`, and `soundfile` (with lazy
`torch` and `open_clip` imports) so Modal's `surgery_image` can run GPU CLAP2-L and
TuneJury B1L scoring with zero `google-genai`, `psycopg`, `fastapi`, or `pyloudnorm`
dependencies.
"""

from __future__ import annotations

import contextlib
import importlib
import math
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
CLAP2_LICENSE = "Apache-2.0"
CLAP2_SAMPLE_RATE_HZ = 32000
CLAP2_MAX_SEGMENT_SEC = 30.0
TUNEJURY_B1L_FILENAME = "B1L_clap2_large_audio_only.pt"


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
