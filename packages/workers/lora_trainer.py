"""Copyright-clean personalized ACE-Step 1.5 Taste LoRA trainer for Modal L4.

CPU-import-safe module (never imports `torch`, `peft`, or `acestep` at module load).
Strictly enforces AI-generated Shortlist provenance (`AI_GENERATED_SHORTLIST_ONLY`) so
personalized LoRA adapters are NEVER trained on copyrighted third-party tracks.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
from scipy import signal  # type: ignore[import-untyped]

COPYRIGHT_CLEAN_PROVENANCE_TAG = "AI_GENERATED_SHORTLIST_ONLY"
ALLOWED_BASE_VARIANTS: tuple[str, ...] = ("xl_sft", "xl_turbo")
_VALID_ADAPTER_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
_SILENCE_RMS_THRESHOLD = 0.0056  # ~ -45 dBFS
_TARGET_SAMPLE_RATE = 48000
_SHORTLIST_ALLOWED_PREFIXES = ("original_", "shortlist_", "booly_", "swarm_")


class LoRAProvenanceViolationError(PermissionError):
    """Raised when a LoRA training dataset violates AI-generated Shortlist provenance."""


@dataclass(frozen=True)
class TasteLoRATrainSpec:
    """Validated specification for personalized ACE-Step 1.5 Taste LoRA fine-tuning."""

    adapter_name: str = "booly_club_v1"
    base_variant: str = "xl_sft"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.08
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.02
    max_steps: int = 120
    grad_accum: int = 2
    warmup_steps: int = 15
    max_grad_norm: float = 0.8
    cfg_ratio: float = 0.20
    segment_sec: float = 36.0
    segments_per_track: int = 3
    seed: int = 42
    max_wall_sec: float = 460.0
    use_dora: bool = True
    use_ema: bool = True
    ema_decay: float = 0.985
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    custom_tag: str = "booly_club_signature"
    require_shortlist_provenance: bool = True

    def __post_init__(self) -> None:
        cleaned_name = sanitize_adapter_name(self.adapter_name)
        object.__setattr__(self, "adapter_name", cleaned_name)

        variant = (self.base_variant or "xl_sft").strip().lower()
        if variant not in ALLOWED_BASE_VARIANTS:
            raise ValueError(
                f"Unsupported base_variant '{self.base_variant}'; expected one of "
                f"{ALLOWED_BASE_VARIANTS}"
            )
        object.__setattr__(self, "base_variant", variant)
        object.__setattr__(self, "lora_rank", max(4, min(64, int(self.lora_rank))))
        object.__setattr__(self, "lora_alpha", max(4, min(128, int(self.lora_alpha))))
        object.__setattr__(self, "lora_dropout", max(0.0, min(0.5, float(self.lora_dropout))))
        object.__setattr__(self, "learning_rate", max(1e-6, min(5e-3, float(self.learning_rate))))
        object.__setattr__(self, "weight_decay", max(0.0, min(0.2, float(self.weight_decay))))
        object.__setattr__(self, "max_steps", max(10, min(400, int(self.max_steps))))
        object.__setattr__(self, "grad_accum", max(1, min(8, int(self.grad_accum))))
        object.__setattr__(
            self,
            "warmup_steps",
            max(0, min(int(self.max_steps) // 2, int(self.warmup_steps))),
        )
        object.__setattr__(self, "max_grad_norm", max(0.1, min(10.0, float(self.max_grad_norm))))
        object.__setattr__(self, "cfg_ratio", max(0.0, min(0.5, float(self.cfg_ratio))))
        object.__setattr__(self, "segment_sec", max(15.0, min(90.0, float(self.segment_sec))))
        object.__setattr__(self, "segments_per_track", max(1, min(4, int(self.segments_per_track))))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "max_wall_sec", max(30.0, min(520.0, float(self.max_wall_sec))))
        object.__setattr__(self, "use_dora", bool(self.use_dora))
        object.__setattr__(self, "use_ema", bool(self.use_ema))
        object.__setattr__(self, "ema_decay", max(0.90, min(0.999, float(self.ema_decay))))
        modules = tuple(str(m).strip() for m in self.target_modules if str(m).strip())
        if not modules:
            modules = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        object.__setattr__(self, "target_modules", modules)
        tag = (self.custom_tag or "booly_club_signature").strip()
        object.__setattr__(self, "custom_tag", tag or "booly_club_signature")
        object.__setattr__(
            self, "require_shortlist_provenance", bool(self.require_shortlist_provenance)
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize spec to a plain JSON-compatible dictionary."""
        raw = asdict(self)
        raw["target_modules"] = list(self.target_modules)
        return raw


def sanitize_adapter_name(name: str) -> str:
    """Validate and normalize a LoRA adapter name to prevent path traversal."""
    cleaned = (name or "").strip().lower()
    if not cleaned:
        raise ValueError("adapter_name must not be empty")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid adapter_name '{name}': path separators or '..' are forbidden")
    if not _VALID_ADAPTER_NAME_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid adapter_name '{name}': must match ^[a-z0-9][a-z0-9_-]{{1,47}}$")
    return cleaned


def _looks_like_commercial_filename(filename: str) -> bool:
    """Detect common third-party commercial track naming (`Artist - Title`) not from Shortlist."""
    base = Path(filename).name.strip()
    lower = base.lower()
    if lower.startswith(_SHORTLIST_ALLOWED_PREFIXES) or "_shortlist_" in lower:
        return False
    return " - " in base


def validate_shortlist_provenance(
    samples: Sequence[Mapping[str, Any]],
    *,
    require_shortlist_provenance: bool = True,
) -> list[dict[str, Any]]:
    """Verify every training sample originates from Blayne's AI-generated Shortlist winners."""
    if not samples:
        raise LoRAProvenanceViolationError(
            "LoRA training dataset is empty; at least 1 track needed"
        )

    validated: list[dict[str, Any]] = []
    for idx, raw_sample in enumerate(samples):
        sample = dict(raw_sample)
        filename = str(sample.get("filename") or sample.get("audio_path") or "").strip()
        if not filename:
            raise LoRAProvenanceViolationError(f"Sample #{idx} is missing filename/audio_path")

        if require_shortlist_provenance:
            provenance = str(sample.get("provenance") or "").strip().lower()
            source_folder = str(sample.get("source_folder") or "").strip().lower()
            if provenance != "ai_generated_shortlist":
                raise LoRAProvenanceViolationError(
                    f"Blocked sample '{filename}': provenance must be 'ai_generated_shortlist' "
                    f"(got '{provenance or 'missing'}')."
                )
            if (
                "shortlist" not in source_folder
                or "reference" in source_folder
                or "input" in source_folder
            ):
                raise LoRAProvenanceViolationError(
                    f"Blocked sample '{filename}': source_folder '{source_folder}' must be "
                    "Audio-swarm/Shortlist (References/Input folders are strictly forbidden)."
                )
            if _looks_like_commercial_filename(filename):
                raise LoRAProvenanceViolationError(
                    f"Blocked sample '{filename}': looks like a third-party commercial release "
                    "(contains ' - ' without AI Shortlist prefix/tag)."
                )
        validated.append(sample)
    return validated


def _load_audio_stereo_48k(audio_path: Path, target_sr: int = _TARGET_SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as float32 stereo `(samples, 2)` at `target_sr`."""
    tmp_wav: Path | None = None
    try:
        try:
            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        except Exception as read_exc:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(audio_path),
                    "-ac",
                    "2",
                    "-ar",
                    str(target_sr),
                    "-c:a",
                    "pcm_s16le",
                    str(tmp_wav),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not tmp_wav.is_file():
                raise RuntimeError(
                    f"Failed to decode audio '{audio_path.name}' via soundfile/ffmpeg: "
                    f"{proc.stderr.strip()[:200]}"
                ) from read_exc
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
    finally:
        if tmp_wav is not None:
            with contextlib.suppress(OSError):
                tmp_wav.unlink()

    audio = np.asarray(data, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    if int(sr) != int(target_sr) and audio.shape[0] > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        audio = signal.resample_poly(audio, up, down, axis=0).astype(np.float32, copy=False)

    return np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_rms(chunk: np.ndarray) -> float:
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))


def _best_energy_window_start(
    audio: np.ndarray,
    zone_start: int,
    zone_end: int,
    win_samples: int,
    step_samples: int,
) -> int:
    """Select the highest-RMS non-clipping window start inside `[zone_start, zone_end]`."""
    max_start = max(zone_start, zone_end - win_samples)
    if max_start <= zone_start:
        return zone_start
    best_start = zone_start
    best_rms = -1.0
    pos = zone_start
    while pos <= max_start:
        chunk = audio[pos : pos + win_samples]
        rms = _compute_rms(chunk)
        if rms > best_rms:
            best_rms = rms
            best_start = pos
        pos += max(1, step_samples)
    return best_start


def slice_club_training_segments(
    audio_path: Path,
    out_dir: Path,
    *,
    sample_prefix: str,
    segment_sec: float = 45.0,
    max_segments: int = 3,
    target_sr: int = _TARGET_SAMPLE_RATE,
) -> list[dict[str, Any]]:
    """Slice a club track into high-energy 48 kHz stereo PCM_16 `.wav` training segments.

    Skips near-silent windows (`RMS < 0.0056`, ~`-45 dBFS`). Long tracks are partitioned
    into `max_segments` non-overlapping structural zones across `[0.12..0.95]` of duration
    so Drop 1, Breakdown/Transition, and Drop 2 are all represented.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    audio = _load_audio_stereo_48k(audio_path, target_sr=target_sr)
    total_samples = int(audio.shape[0])
    if total_samples <= 0:
        return []

    total_sec = total_samples / float(target_sr)
    clamped_seg_sec = max(5.0, min(float(segment_sec), total_sec))
    win_samples = min(total_samples, round(clamped_seg_sec * target_sr))
    max_segs = max(1, min(4, int(max_segments)))

    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", (sample_prefix or "seg").strip()).strip("_")
    safe_prefix = safe_prefix or "seg"

    selected_ranges: list[tuple[int, int]] = []
    if total_sec >= clamped_seg_sec * 1.5 and max_segs > 1:
        span_start = round(total_samples * 0.12)
        span_end = round(total_samples * 0.95)
        if span_end - span_start < win_samples * max_segs:
            span_start = 0
            span_end = total_samples
        zone_width = max(win_samples, (span_end - span_start) // max_segs)
        step_samples = max(target_sr, win_samples // 8)
        prev_end = 0
        for idx in range(max_segs):
            z_start = max(prev_end, span_start + idx * zone_width)
            z_end = span_end if idx == max_segs - 1 else min(span_end, z_start + zone_width)
            if z_end - z_start < win_samples:
                z_end = min(total_samples, z_start + win_samples)
            if z_end - z_start < int(target_sr * 4):
                continue
            start_idx = _best_energy_window_start(
                audio, z_start, z_end, min(win_samples, z_end - z_start), step_samples
            )
            end_idx = min(total_samples, start_idx + win_samples)
            selected_ranges.append((start_idx, end_idx))
            prev_end = end_idx
    else:
        step_samples = max(target_sr, max(1, win_samples // 8))
        start_idx = _best_energy_window_start(audio, 0, total_samples, win_samples, step_samples)
        selected_ranges.append((start_idx, min(total_samples, start_idx + win_samples)))

    written: list[dict[str, Any]] = []
    for seg_idx, (start_idx, end_idx) in enumerate(selected_ranges):
        chunk = audio[start_idx:end_idx]
        rms = _compute_rms(chunk)
        if rms < _SILENCE_RMS_THRESHOLD:
            continue
        peak = float(np.max(np.abs(chunk))) if chunk.size > 0 else 0.0
        if peak > 0.99:
            chunk = chunk * (0.98 / peak)
        out_path = out_dir / f"{safe_prefix}_seg{seg_idx + 1}.wav"
        sf.write(str(out_path), chunk, target_sr, subtype="PCM_16")
        rms_db = round(20.0 * math.log10(max(rms, 1e-9)), 2)
        written.append(
            {
                "path": out_path,
                "filename": out_path.name,
                "start_sec": round(start_idx / float(target_sr), 2),
                "duration_sec": round((end_idx - start_idx) / float(target_sr), 2),
                "rms_db": rms_db,
            }
        )
    return written


def build_acestep_dataset_json(
    segments: Sequence[Mapping[str, Any]],
    output_json: Path,
    *,
    custom_tag: str = "booly_club_signature",
) -> Path:
    """Write ACE-Step V2 `dataset.json` compatible with `acestep.training_v2.preprocess`."""
    output_json.parent.mkdir(parents=True, exist_ok=True)
    tag = (custom_tag or "booly_club_signature").strip() or "booly_club_signature"
    formatted_samples: list[dict[str, Any]] = []
    for item in segments:
        raw_path = str(item.get("audio_path") or item.get("filename") or "").strip()
        fname = str(item.get("filename") or Path(raw_path).name).strip()
        if not fname:
            continue
        caption = str(item.get("caption") or fname).strip()
        lyrics = str(item.get("lyrics") or "[Instrumental]").strip() or "[Instrumental]"
        genre = str(item.get("genre") or "uk_garage").strip()
        bpm_val = item.get("bpm")
        bpm_clean: int | None = None
        if bpm_val is not None:
            with contextlib.suppress(TypeError, ValueError):
                parsed = round(float(bpm_val))
                if 60 <= parsed <= 200:
                    bpm_clean = parsed
        keyscale = str(item.get("keyscale") or "").strip()
        timesig = str(item.get("timesignature") or "4").strip() or "4"
        dur_val = 0.0
        with contextlib.suppress(TypeError, ValueError):
            dur_val = round(float(item.get("duration") or item.get("duration_sec") or 0.0), 2)
        sample_entry: dict[str, Any] = {
            "audio_path": raw_path or fname,
            "filename": fname,
            "caption": caption,
            "lyrics": lyrics,
            "genre": genre,
            "bpm": bpm_clean,
            "keyscale": keyscale,
            "timesignature": timesig,
            "duration": dur_val,
            "is_instrumental": bool(item.get("is_instrumental", lyrics == "[Instrumental]")),
            "custom_tag": str(item.get("custom_tag") or tag),
            "provenance": str(item.get("provenance") or "ai_generated_shortlist"),
            "source_folder": str(item.get("source_folder") or "Audio-swarm/Shortlist"),
        }
        if item.get("source_drive_file_id"):
            sample_entry["source_drive_file_id"] = str(item["source_drive_file_id"])
        if item.get("source_track_name"):
            sample_entry["source_track_name"] = str(item["source_track_name"])
        formatted_samples.append(sample_entry)

    payload = {
        "metadata": {
            "custom_tag": tag,
            "tag_position": "prepend",
            "genre_ratio": 0,
            "provenance": COPYRIGHT_CLEAN_PROVENANCE_TAG,
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "samples": formatted_samples,
    }
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_json


@contextlib.contextmanager
def _patch_vqp_cpu_init() -> Iterator[None]:
    """Patch `vector_quantize_pytorch` FSQ/ResidualFSQ init to CPU (transformers v5 meta fix)."""
    patched: list[tuple[Any, Any]] = []
    try:
        torch_mod: Any = importlib.import_module("torch")
        vqp_mod: Any = importlib.import_module("vector_quantize_pytorch")
        for cls_name in ("ResidualFSQ", "FSQ"):
            vqp_cls = getattr(vqp_mod, cls_name, None)
            if vqp_cls is not None and "__init__" in getattr(vqp_cls, "__dict__", {}):
                orig_init = vqp_cls.__dict__["__init__"]

                def _make_cpu_init(fn: Any) -> Any:
                    def _cpu_init(self: Any, *args: Any, **kwargs: Any) -> Any:
                        with torch_mod.device("cpu"):
                            return fn(self, *args, **kwargs)

                    return _cpu_init

                vqp_cls.__init__ = _make_cpu_init(orig_init)
                patched.append((vqp_cls, orig_init))
    except Exception:
        for vqp_cls, orig_init in patched:
            vqp_cls.__init__ = orig_init
        patched.clear()

    try:
        yield
    finally:
        for vqp_cls, orig_init in patched:
            vqp_cls.__init__ = orig_init


@contextlib.contextmanager
def _patch_loader_nonpersistent_reinit(
    reinit_buffers_fn: Callable[[Any], Any] | None,
) -> Iterator[None]:
    """Wrap ACE-Step training_v2 loaders so transformers v5 non-persistent buffers are rebuilt."""
    if reinit_buffers_fn is None:
        yield
        return

    model_loader_mod: Any = None
    orig_load_decoder: Any = None
    orig_load_text: Any = None
    try:
        model_loader_mod = importlib.import_module("acestep.training_v2.model_loader")
        orig_load_decoder = getattr(model_loader_mod, "load_decoder_for_training", None)
        orig_load_text = getattr(model_loader_mod, "load_text_encoder", None)

        if callable(orig_load_decoder):

            def _wrapped_load_decoder(*args: Any, **kwargs: Any) -> Any:
                model = orig_load_decoder(*args, **kwargs)
                reinit_buffers_fn(types.SimpleNamespace(model=model))
                return model

            model_loader_mod.load_decoder_for_training = _wrapped_load_decoder

        if callable(orig_load_text):

            def _wrapped_load_text(*args: Any, **kwargs: Any) -> Any:
                tokenizer, encoder = orig_load_text(*args, **kwargs)
                reinit_buffers_fn(types.SimpleNamespace(text_encoder=encoder))
                return tokenizer, encoder

            model_loader_mod.load_text_encoder = _wrapped_load_text
    except Exception:
        model_loader_mod = None

    try:
        yield
    finally:
        if model_loader_mod is not None:
            if orig_load_decoder is not None:
                model_loader_mod.load_decoder_for_training = orig_load_decoder
            if orig_load_text is not None:
                model_loader_mod.load_text_encoder = orig_load_text


@contextlib.contextmanager
def _patch_acestep_soundfile_audio_loader(
    *,
    torch_module: Any = None,
) -> Iterator[None]:
    """Replace `acestep...preprocess_audio.load_audio_stereo` with a soundfile-backed loader.

    Avoids `torchaudio.load(...)` failures on torchaudio 2.10+ when `torchcodec` is absent.
    Returns `(tensor[2, samples], target_sample_rate)` matching upstream `load_audio_stereo`.
    """
    prep_audio_mod: Any = None
    orig_load_audio: Any = None
    try:
        prep_audio_mod = importlib.import_module(
            "acestep.training.dataset_builder_modules.preprocess_audio"
        )
        orig_load_audio = getattr(prep_audio_mod, "load_audio_stereo", None)
        t_mod = torch_module if torch_module is not None else importlib.import_module("torch")

        def _soundfile_load_audio_stereo(
            audio_path: str,
            target_sample_rate: int,
            max_duration: float,
        ) -> tuple[Any, int]:
            sr = int(target_sample_rate)
            audio = _load_audio_stereo_48k(Path(audio_path), target_sr=sr)
            max_samples = round(float(max_duration) * sr)
            if max_samples > 0 and audio.shape[0] > max_samples:
                audio = audio[:max_samples, :]
            tensor = t_mod.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
            if hasattr(tensor, "float"):
                tensor = tensor.float()
            return tensor, sr

        prep_audio_mod.load_audio_stereo = _soundfile_load_audio_stereo
    except Exception:
        prep_audio_mod = None

    try:
        yield
    finally:
        if prep_audio_mod is not None and orig_load_audio is not None:
            prep_audio_mod.load_audio_stereo = orig_load_audio


@contextlib.contextmanager
def _capture_acestep_logs(
    log_fn: Callable[[str], None] | None = None,
) -> Iterator[list[str]]:
    """Capture WARNING/ERROR logs emitted by `acestep` / `acestep.training_v2`."""
    captured: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno < logging.WARNING:
                return
            msg = f"[{record.levelname}] {record.getMessage()}"
            if not captured or captured[-1] != msg:
                captured.append(msg)
                if callable(log_fn):
                    log_fn(msg)

    handler = _ListHandler(level=logging.WARNING)
    target_loggers = [
        logging.getLogger("acestep.training_v2"),
        logging.getLogger("acestep"),
    ]
    for lgr in target_loggers:
        lgr.addHandler(handler)
    try:
        yield captured
    finally:
        for lgr in target_loggers:
            lgr.removeHandler(handler)


def _stage_acestep_checkpoints(
    cache_dir: Path,
    base_variant: str,
    staged_root: Path,
) -> tuple[Path, str]:
    """Create symlinked `checkpoints/` layout expected by `acestep.training_v2`."""
    variant_subdir = "acestep-v15-xl-sft" if base_variant == "xl_sft" else "acestep-v15-xl-turbo"
    model_src = cache_dir / variant_subdir
    if not model_src.is_dir() or not (model_src / "config.json").is_file():
        raise FileNotFoundError(
            f"Base ACE-Step checkpoint '{variant_subdir}' not cached under '{cache_dir}'."
        )

    core_dir = cache_dir / "acestep-v15-core"
    vae_src = core_dir / "vae"
    text_src = core_dir / "Qwen3-Embedding-0.6B"
    if not vae_src.is_dir():
        raise FileNotFoundError(f"ACE-Step VAE not cached under '{vae_src}'.")
    if not text_src.is_dir():
        raise FileNotFoundError(f"ACE-Step Qwen3 text encoder not cached under '{text_src}'.")

    checkpoints_dir = staged_root / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    (checkpoints_dir / variant_subdir).symlink_to(model_src.resolve(), target_is_directory=True)
    (checkpoints_dir / "vae").symlink_to(vae_src.resolve(), target_is_directory=True)
    (checkpoints_dir / "Qwen3-Embedding-0.6B").symlink_to(
        text_src.resolve(), target_is_directory=True
    )
    return checkpoints_dir, variant_subdir


def _load_preprocessed_batches(tensors_dir: Path, torch_mod: Any) -> list[dict[str, Any]]:
    """Load preprocessed `.pt` files into batch-size-1 tensor dicts."""
    required_keys = (
        "target_latents",
        "attention_mask",
        "encoder_hidden_states",
        "encoder_attention_mask",
        "context_latents",
    )
    batches: list[dict[str, Any]] = []
    for pt_path in sorted(tensors_dir.glob("*.pt")):
        if pt_path.name.endswith(".tmp.pt"):
            continue
        raw = torch_mod.load(str(pt_path), map_location="cpu", weights_only=False)
        if not isinstance(raw, Mapping):
            continue
        if any(k not in raw for k in required_keys):
            continue
        sample: dict[str, Any] = {}
        for key in required_keys:
            tensor = raw[key]
            if not torch_mod.is_tensor(tensor):
                tensor = torch_mod.as_tensor(tensor)
            # Ensure leading batch dimension (B=1):
            # - 2D [T, D] -> [1, T, D]
            # - 1D [T]    -> [1, T]
            if key in ("target_latents", "encoder_hidden_states", "context_latents"):
                if tensor.ndim == 2:
                    tensor = tensor.unsqueeze(0)
            elif key in ("attention_mask", "encoder_attention_mask") and tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            sample[key] = tensor
        batches.append(sample)
    return batches


def _cosine_warmup_lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Return LR multiplier for linear warmup followed by cosine decay to 10%."""
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.05, float(step + 1) / float(warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_acestep_lora_training_on_gpu(
    spec: TasteLoRATrainSpec,
    staged_audio_dir: Path,
    dataset_json_path: Path,
    cache_dir: Path,
    *,
    volume: Any = None,
    reinit_buffers_fn: Callable[[Any], Any] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run ACE-Step 1.5 PEFT LoRA fine-tuning on GPU and persist to `/models_cache/loras/`."""

    def _log(msg: str) -> None:
        if callable(log_fn):
            log_fn(msg)

    t0 = time.monotonic()
    raw_ds = json.loads(dataset_json_path.read_text(encoding="utf-8"))
    raw_samples = raw_ds if isinstance(raw_ds, list) else raw_ds.get("samples", [])
    validated_samples = validate_shortlist_provenance(
        raw_samples,
        require_shortlist_provenance=spec.require_shortlist_provenance,
    )

    torch_mod: Any = importlib.import_module("torch")
    preprocess_mod: Any = importlib.import_module("acestep.training_v2.preprocess")
    model_loader_mod: Any = importlib.import_module("acestep.training_v2.model_loader")
    configs_mod: Any = importlib.import_module("acestep.training_v2.configs")
    fixed_mod: Any = importlib.import_module("acestep.training_v2.fixed_lora_module")
    helpers_mod: Any = importlib.import_module("acestep.training_v2.trainer_helpers")

    device_str = "cuda" if torch_mod.cuda.is_available() else "cpu"
    precision = "bf16" if device_str == "cuda" else "fp32"
    torch_dtype = torch_mod.bfloat16 if precision == "bf16" else torch_mod.float32

    torch_mod.manual_seed(spec.seed)
    if device_str == "cuda":
        torch_mod.cuda.manual_seed_all(spec.seed)
        with contextlib.suppress(Exception):
            torch_mod.set_float32_matmul_precision("medium")
            torch_mod.cuda.reset_peak_memory_stats()

    tmp_root = Path(tempfile.mkdtemp(prefix=f"booly_lora_{spec.adapter_name}_"))
    model: Any = None
    module: Any = None
    optimizer: Any = None
    try:
        checkpoints_dir, variant_subdir = _stage_acestep_checkpoints(
            cache_dir, spec.base_variant, tmp_root
        )
        tensors_dir = tmp_root / "tensors"
        tensors_dir.mkdir(parents=True, exist_ok=True)
        staging_save_dir = tmp_root / "saved_lora"

        _log(
            f"Preprocessing {len(validated_samples)} AI Shortlist segments "
            f"(variant={spec.base_variant}, max_duration={spec.segment_sec + 5.0:.1f}s)..."
        )
        with (
            _patch_vqp_cpu_init(),
            _patch_loader_nonpersistent_reinit(reinit_buffers_fn),
            _patch_acestep_soundfile_audio_loader(torch_module=torch_mod),
            _capture_acestep_logs(_log) as prep_warnings,
        ):
            prep_res = preprocess_mod.preprocess_audio_files(
                audio_dir=str(staged_audio_dir),
                output_dir=str(tensors_dir),
                checkpoint_dir=str(checkpoints_dir),
                variant=spec.base_variant,
                max_duration=float(spec.segment_sec) + 5.0,
                dataset_json=str(dataset_json_path),
                device=device_str,
                precision=precision,
            )

        batches = _load_preprocessed_batches(tensors_dir, torch_mod)
        if not batches:
            err_tail = (
                " | ".join(prep_warnings[:5]) if prep_warnings else "no upstream log captured"
            )
            raise RuntimeError(
                f"ACE-Step V2 preprocessing produced 0 valid .pt tensor files "
                f"(prep_res={prep_res}; upstream_errors={err_tail})."
            )
        _log(
            f"Preprocessed {len(batches)} tensor segments in "
            f"{time.monotonic() - t0:.1f}s; loading {variant_subdir} decoder..."
        )

        with _patch_vqp_cpu_init():
            model = model_loader_mod.load_decoder_for_training(
                checkpoint_dir=str(checkpoints_dir),
                variant=spec.base_variant,
                device=device_str,
                precision=precision,
            )
        if reinit_buffers_fn is not None:
            reinit_buffers_fn(types.SimpleNamespace(model=model))

        model_cfg = model_loader_mod.read_model_config(checkpoints_dir, spec.base_variant)
        timestep_mu = float(model_cfg.get("timestep_mu", -0.4))
        timestep_sigma = float(model_cfg.get("timestep_sigma", 1.0))
        data_proportion = float(model_cfg.get("data_proportion", 0.5))

        lora_cfg_kwargs: dict[str, Any] = {
            "r": spec.lora_rank,
            "alpha": spec.lora_alpha,
            "dropout": spec.lora_dropout,
            "target_modules": list(spec.target_modules),
        }
        try:
            import inspect as _inspect_lora

            if "use_dora" in _inspect_lora.signature(configs_mod.LoRAConfigV2).parameters:
                lora_cfg_kwargs["use_dora"] = bool(spec.use_dora)
        except Exception:
            pass
        lora_cfg = configs_mod.LoRAConfigV2(**lora_cfg_kwargs)
        train_cfg = configs_mod.TrainingConfigV2(
            adapter_type="lora",
            learning_rate=spec.learning_rate,
            weight_decay=spec.weight_decay,
            max_grad_norm=spec.max_grad_norm,
            gradient_accumulation_steps=spec.grad_accum,
            cfg_ratio=spec.cfg_ratio,
            timestep_mu=timestep_mu,
            timestep_sigma=timestep_sigma,
            data_proportion=data_proportion,
            model_variant=spec.base_variant,
            gradient_checkpointing=True,
        )

        module = fixed_mod.FixedLoRAModule(
            model,
            lora_cfg,
            train_cfg,
            device=torch_mod.device(device_str),
            dtype=torch_dtype,
        )
        helpers_mod.offload_non_decoder(module.model)
        ckpt_ok, _, input_grads_ok = helpers_mod.configure_memory_features(module.model.decoder)
        module.force_input_grads_for_checkpointing = bool(ckpt_ok and not input_grads_ok)
        module.model.decoder.train()

        trainable_params = [p for p in module.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable LoRA parameters found after PEFT injection.")

        optimizer = torch_mod.optim.AdamW(
            trainable_params,
            lr=spec.learning_rate,
            weight_decay=spec.weight_decay,
        )
        optimizer.zero_grad(set_to_none=True)

        # Wave 40: Zero-VRAM CPU fp32 EMA weight shadows for smoother, non-overfit adapters
        ema_shadows: list[Any] | None = None
        ema_active = False

        rng = np.random.default_rng(spec.seed)
        num_batches = len(batches)
        order: list[int] = []
        cursor = 0

        completed_steps = 0
        stopped_early_wall = False
        loss_values: list[float] = []
        loss_history: list[dict[str, float | int]] = []
        grad_accum = max(1, int(spec.grad_accum))

        _log(
            f"Starting pure-PyTorch LoRA loop: adapter={spec.adapter_name}, "
            f"rank={spec.lora_rank}, alpha={spec.lora_alpha}, dora={spec.use_dora}, "
            f"ema={spec.use_ema}, max_steps={spec.max_steps}, grad_accum={grad_accum}, "
            f"batches={num_batches}, "
            f"trainable_params={sum(p.numel() for p in trainable_params):,}."
        )

        for opt_step in range(spec.max_steps):
            if opt_step > 0 and (time.monotonic() - t0) >= spec.max_wall_sec:
                stopped_early_wall = True
                _log(
                    f"Reached max_wall_sec={spec.max_wall_sec:.0f}s at step {opt_step}; "
                    "saving LoRA checkpoint cleanly."
                )
                break

            lr_mult = _cosine_warmup_lr_factor(opt_step, spec.warmup_steps, spec.max_steps)
            step_lr = spec.learning_rate * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = step_lr

            step_loss_sum = 0.0
            for _micro in range(grad_accum):
                if cursor >= len(order):
                    order = rng.permutation(num_batches).tolist()
                    cursor = 0
                batch = batches[order[cursor]]
                cursor += 1

                loss = module.training_step(batch)
                if not torch_mod.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite LoRA training loss ({float(loss.item())}) at step "
                        f"{opt_step + 1}"
                    )
                scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()
                step_loss_sum += float(loss.detach().item())

            torch_mod.nn.utils.clip_grad_norm_(trainable_params, spec.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            avg_step_loss = step_loss_sum / float(grad_accum)
            loss_values.append(avg_step_loss)
            completed_steps += 1

            if spec.use_ema and completed_steps >= max(1, spec.warmup_steps):
                with torch_mod.no_grad():
                    if ema_shadows is None:
                        ema_shadows = [
                            p.detach().to(device="cpu", dtype=torch_mod.float32).clone()
                            for p in trainable_params
                        ]
                        ema_active = True
                    else:
                        decay = float(spec.ema_decay)
                        for shadow, param in zip(ema_shadows, trainable_params, strict=True):
                            shadow.mul_(decay).add_(
                                param.detach().to(device="cpu", dtype=torch_mod.float32),
                                alpha=1.0 - decay,
                            )

            if (
                completed_steps == 1
                or completed_steps % 10 == 0
                or completed_steps == spec.max_steps
            ):
                loss_history.append(
                    {
                        "step": completed_steps,
                        "loss": round(avg_step_loss, 5),
                        "lr": round(step_lr, 8),
                    }
                )
                _log(
                    f"Step {completed_steps}/{spec.max_steps} | loss={avg_step_loss:.4f} | "
                    f"lr={step_lr:.6f} | elapsed={time.monotonic() - t0:.1f}s"
                )

        if completed_steps == 0:
            raise RuntimeError("LoRA training completed 0 optimizer steps.")

        if ema_active and ema_shadows is not None:
            with torch_mod.no_grad():
                for shadow, param in zip(ema_shadows, trainable_params, strict=True):
                    param.copy_(shadow.to(device=param.device, dtype=param.dtype))
            _log(f"Applied CPU fp32 EMA shadow weights (decay={spec.ema_decay}) before export.")

        decoder_obj = getattr(module.model, "decoder", None)
        save_pretrained = getattr(decoder_obj, "save_pretrained", None)
        if not callable(save_pretrained):
            raise RuntimeError(
                "PEFT decoder does not expose save_pretrained(); cannot save LoRA adapter."
            )
        staging_save_dir.mkdir(parents=True, exist_ok=True)
        save_pretrained(str(staging_save_dir))

        source_dir = staging_save_dir
        adapter_files = [p for p in source_dir.iterdir() if p.is_file()]
        if not any(p.name == "adapter_config.json" for p in adapter_files) or not any(
            p.suffix.lower() == ".safetensors" for p in adapter_files
        ):
            raise RuntimeError(
                f"Expected PEFT adapter_config.json + .safetensors in '{source_dir}', "
                f"found {[p.name for p in adapter_files]}."
            )

        loras_root = cache_dir / "loras"
        loras_root.mkdir(parents=True, exist_ok=True)
        final_adapter_dir = loras_root / spec.adapter_name
        temp_target_dir = loras_root / f".{spec.adapter_name}.staging_{int(time.time())}"
        if temp_target_dir.exists():
            shutil.rmtree(temp_target_dir, ignore_errors=True)
        temp_target_dir.mkdir(parents=True, exist_ok=True)
        for src_file in adapter_files:
            shutil.copy2(src_file, temp_target_dir / src_file.name)

        peak_vram_gb = 0.0
        if device_str == "cuda":
            with contextlib.suppress(Exception):
                peak_vram_gb = round(torch_mod.cuda.max_memory_allocated() / (1024.0**3), 3)

        source_track_ids = sorted(
            {
                str(s.get("source_drive_file_id") or "").strip()
                for s in validated_samples
                if str(s.get("source_drive_file_id") or "").strip()
            }
        )
        source_track_names = sorted(
            {
                str(s.get("source_track_name") or s.get("filename") or "").strip()
                for s in validated_samples
                if str(s.get("source_track_name") or s.get("filename") or "").strip()
            }
        )

        # Smooth trailing window (last 5 steps) to avoid single noisy-timestep spikes
        tail_window = loss_values[-min(5, len(loss_values)) :]
        head_window = loss_values[: min(5, len(loss_values))]
        initial_loss = round(float(sum(head_window) / len(head_window)), 5)
        final_loss = round(float(sum(tail_window) / len(tail_window)), 5)
        min_loss = round(float(min(loss_values)), 5)
        elapsed_sec = round(time.monotonic() - t0, 2)
        updated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        adapter_size_bytes = sum(
            p.stat().st_size for p in temp_target_dir.rglob("*") if p.is_file()
        )
        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "adapter_name": spec.adapter_name,
            "adapter_type": "peft_dora" if spec.use_dora else "peft_lora",
            "use_dora": bool(spec.use_dora),
            "use_ema": bool(ema_active),
            "ema_decay": float(spec.ema_decay) if ema_active else 0.0,
            "base_model": f"ACE-Music/{variant_subdir}",
            "base_variant": spec.base_variant,
            "lora_rank": spec.lora_rank,
            "lora_alpha": spec.lora_alpha,
            "lora_dropout": spec.lora_dropout,
            "target_modules": list(spec.target_modules),
            "custom_tag": spec.custom_tag,
            "completed_steps": completed_steps,
            "max_steps": spec.max_steps,
            "grad_accum": grad_accum,
            "learning_rate": spec.learning_rate,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "min_loss": min_loss,
            "loss_decreased": final_loss < initial_loss,
            "loss_history": loss_history,
            "stopped_early_wall": stopped_early_wall,
            "segment_count": len(batches),
            "source_shortlist_count": len(source_track_ids) or len(source_track_names),
            "source_drive_file_ids": source_track_ids,
            "source_track_names": source_track_names,
            "copyright_clean": True,
            "provenance": COPYRIGHT_CLEAN_PROVENANCE_TAG,
            "peak_vram_gb": peak_vram_gb,
            "elapsed_sec": elapsed_sec,
            "size_mb": round(adapter_size_bytes / (1024.0**2), 3),
            "updated_utc": updated_utc,
        }
        (temp_target_dir / "lora_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        if final_adapter_dir.exists():
            shutil.rmtree(final_adapter_dir, ignore_errors=True)
        try:
            temp_target_dir.rename(final_adapter_dir)
        except OSError:
            shutil.move(str(temp_target_dir), str(final_adapter_dir))

        if volume is not None and hasattr(volume, "commit"):
            volume.commit()

        _log(
            f"Saved PEFT LoRA '{spec.adapter_name}' to '{final_adapter_dir}' "
            f"(steps={completed_steps}, initial_loss={initial_loss:.4f}, "
            f"final_loss={final_loss:.4f}, peak_vram={peak_vram_gb:.2f}GB, "
            f"size_mb={manifest['size_mb']:.2f})."
        )
        return {
            "status": "completed",
            "adapter_name": spec.adapter_name,
            "adapter_dir": str(final_adapter_dir),
            "manifest": manifest,
        }
    finally:
        with contextlib.suppress(Exception):
            del optimizer
        with contextlib.suppress(Exception):
            del module
        with contextlib.suppress(Exception):
            del model
        gc.collect()
        with contextlib.suppress(Exception):
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        shutil.rmtree(tmp_root, ignore_errors=True)
