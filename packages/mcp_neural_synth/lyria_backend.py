"""Native Google Lyria 4 (`lyria-4`) and Lyria 3.5 (`lyria-3.5`) Music Synthesis Backend.

Explicit opt-in Paid-tier Gemini API engine (`$0.10/song` for `lyria-4` 48 kHz WAV,
`$0.08/song` for `lyria-3.5`). Never invoked by default so `$0/month` Modal GPU
(`ace_music_v1_flash`) remains the strict default.

Key `lyria-4` API behaviors:
- Uses `google-genai` Interactions API on `api_version="v1beta"` with `timeout >= 300_000` ms.
- Requests uncompressed 48 kHz stereo WAV via
  `response_format={"type": "audio", "mime_type": "audio/wav"}`.
- Supports purely instrumental WAV/MP3 reference audio (`3s..300s`) — never uploads vocal
  reference audio so requests don't trigger `PROHIBITED_CONTENT`.
- Supports multi-turn editing (section rewrites, single-stem replacement, arrangement edits)
  via `previous_interaction_id` (`store=True`).
"""

from __future__ import annotations

import base64
import importlib
import os
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf  # type: ignore[import-untyped]

from packages.mcp_dsp_analyzer import audit_audio_integrity

LYRIA_MODEL_IDS: dict[str, str] = {
    "lyria_4": "lyria-4",
    "lyria_35": "lyria-3.5",
}

LYRIA_ESTIMATED_COST_USD: dict[str, float] = {
    "lyria_4": 0.10,
    "lyria_35": 0.08,
}

LYRIA_DEFAULT_TIMEOUT_MS = 300_000
LYRIA_MIN_REF_AUDIO_SEC = 3.0
LYRIA_MAX_REF_AUDIO_SEC = 300.0


class LyriaBillingRequiredError(RuntimeError):
    """Raised when `lyria_4` / `lyria_35` is requested without a Paid-tier `GEMINI_API_KEY`."""


@dataclass(frozen=True)
class LyriaSynthesisResult:
    """Structured outcome from a native Google Lyria 4 / 3.5 synthesis call."""

    output_wav_path: Path
    model_id: str
    interaction_id: str
    song_plan_text: str
    estimated_cost_usd: float
    mime_type: str
    elapsed_sec: float
    integrity_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_wav_path": str(self.output_wav_path),
            "model_id": self.model_id,
            "interaction_id": self.interaction_id,
            "song_plan_text": self.song_plan_text,
            "estimated_cost_usd": round(float(self.estimated_cost_usd), 4),
            "mime_type": self.mime_type,
            "elapsed_sec": round(float(self.elapsed_sec), 3),
            "integrity_passed": bool(self.integrity_passed),
        }


def _looks_like_billing_or_quota_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    markers = (
        "403",
        "429",
        "billing",
        "paid",
        "quota",
        "resource_exhausted",
        "permission_denied",
        "not available on the free tier",
        "tier",
        "api key not valid",
        "unauthenticated",
        "401",
    )
    return any(marker in msg for marker in markers)


def _compose_lyria_prompt(
    *,
    producer_caption: str,
    lyrics_with_tags: str,
    is_instrumental: bool,
    bpm: int | None,
    keyscale: str,
    duration_sec: float,
    negative_prompt: str,
) -> str:
    lines: list[str] = [producer_caption.strip()]
    meta_bits: list[str] = []
    if bpm is not None and 60 <= int(bpm) <= 200:
        meta_bits.append(f"{int(bpm)} BPM")
    if keyscale.strip():
        meta_bits.append(f"Key of {keyscale.strip()}")
    clamped_dur = max(45, min(300, round(float(duration_sec or 120.0))))
    meta_bits.append(f"Target length around {clamped_dur} seconds")
    if meta_bits:
        lines.append("Musical specs: " + ", ".join(meta_bits) + ".")
    if is_instrumental:
        lines.append("Purely instrumental club track, no vocals or singing.")
        if lyrics_with_tags.strip():
            lines.append("Section arrangement:\n" + lyrics_with_tags.strip())
    elif lyrics_with_tags.strip():
        lines.append("Structured lyrics and arrangement:\n" + lyrics_with_tags.strip())
    if negative_prompt.strip():
        lines.append(f"Avoid: {negative_prompt.strip()}.")
    return "\n\n".join(part for part in lines if part.strip())


def _trim_reference_wav_if_needed(src_wav: Path, work_dir: Path) -> Path | None:
    """Validate and trim a purely instrumental reference WAV to Lyria's 3s..300s window."""
    if not src_wav.is_file() or src_wav.stat().st_size == 0:
        return None
    try:
        info = sf.info(str(src_wav))
    except Exception:
        return None
    dur = float(info.duration or 0.0)
    if dur < LYRIA_MIN_REF_AUDIO_SEC:
        return None
    if dur <= LYRIA_MAX_REF_AUDIO_SEC:
        return src_wav
    trimmed = work_dir / "lyria_ref_trimmed.wav"
    audio, sr = sf.read(str(src_wav), always_2d=True, dtype="float32")
    max_frames = int(LYRIA_MAX_REF_AUDIO_SEC * sr)
    sf.write(str(trimmed), audio[:max_frames], sr, subtype="PCM_16")
    return trimmed


def _extract_outputs_from_interaction(interaction: Any) -> tuple[bytes | None, str, str]:
    """Return `(audio_bytes, mime_type, song_plan_text)` from a Lyria interaction response."""
    outputs = getattr(interaction, "outputs", None)
    if outputs is None and isinstance(interaction, Mapping):
        outputs = interaction.get("outputs")
    if not outputs:
        # Fallback for step-structured interaction payloads
        steps = getattr(interaction, "steps", None)
        if steps is None and isinstance(interaction, Mapping):
            steps = interaction.get("steps")
        if steps:
            outputs = []
            for step in steps:
                step_out = (
                    step.get("outputs")
                    if isinstance(step, Mapping)
                    else getattr(step, "outputs", None)
                )
                if step_out:
                    outputs.extend(step_out)

    audio_bytes: bytes | None = None
    mime_type = "audio/wav"
    plan_chunks: list[str] = []

    for item in outputs or ():
        item_type = item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)
        if item_type == "audio":
            raw_data = (
                item.get("data") if isinstance(item, Mapping) else getattr(item, "data", None)
            )
            item_mime = (
                item.get("mime_type")
                if isinstance(item, Mapping)
                else getattr(item, "mime_type", None)
            )
            if item_mime:
                mime_type = str(item_mime)
            if isinstance(raw_data, bytes):
                audio_bytes = raw_data
            elif isinstance(raw_data, str) and raw_data.strip():
                audio_bytes = base64.b64decode(raw_data)
        elif item_type == "text":
            txt = item.get("text") if isinstance(item, Mapping) else getattr(item, "text", None)
            if txt:
                plan_chunks.append(str(txt).strip())

    return audio_bytes, mime_type, "\n".join(c for c in plan_chunks if c)


def _decode_bytes_to_48k_wav(audio_bytes: bytes, mime_type: str, output_wav_path: Path) -> Path:
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    is_wav = "wav" in (mime_type or "").lower() or audio_bytes[:4] == b"RIFF"
    if is_wav:
        output_wav_path.write_bytes(audio_bytes)
        return output_wav_path

    raw_ext = (
        ".mp3"
        if "mpeg" in (mime_type or "").lower() or "mp3" in (mime_type or "").lower()
        else ".bin"
    )
    raw_tmp = output_wav_path.with_suffix(f".lyria_raw{raw_ext}")
    raw_tmp.write_bytes(audio_bytes)
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_tmp),
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(output_wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=90,
        )
        if proc.returncode != 0 or not output_wav_path.is_file():
            raise RuntimeError(
                f"ffmpeg failed converting Lyria {mime_type} to 48 kHz WAV "
                f"(exit {proc.returncode}): {proc.stderr[:240]}"
            )
    finally:
        raw_tmp.unlink(missing_ok=True)
    return output_wav_path


def synthesize_with_lyria(
    *,
    engine: str,
    producer_caption: str,
    output_wav_path: Path,
    lyrics_with_tags: str = "",
    is_instrumental: bool = False,
    bpm: int | None = None,
    keyscale: str = "",
    duration_sec: float = 120.0,
    negative_prompt: str = "",
    reference_instrumental_wav: Path | None = None,
    previous_interaction_id: str = "",
    env: Mapping[str, str] | None = None,
    client: Any | None = None,
    timeout_ms: int = LYRIA_DEFAULT_TIMEOUT_MS,
) -> LyriaSynthesisResult:
    """Synthesize a full 48 kHz stereo club track using Google `lyria-4` or `lyria-3.5`."""
    engine_key = (engine or "lyria_4").strip().lower()
    if engine_key not in LYRIA_MODEL_IDS:
        raise ValueError(f"Unsupported Lyria engine '{engine}'. Expected 'lyria_4' or 'lyria_35'.")

    model_id = LYRIA_MODEL_IDS[engine_key]
    est_cost = LYRIA_ESTIMATED_COST_USD[engine_key]
    source_env = env if env is not None else os.environ
    api_key = str(
        source_env.get("GEMINI_API_KEY") or source_env.get("GOOGLE_API_KEY") or ""
    ).strip()

    if client is None:
        if not api_key:
            raise LyriaBillingRequiredError(
                f"Google {model_id} requires a Paid-tier Gemini API key (${est_cost:.2f}/song). "
                "Switch to ACE-Music V1 Flash for $0/month free GPU generation, or configure a "
                "Pay-as-you-go GEMINI_API_KEY in Google AI Studio."
            )
        genai_mod = importlib.import_module("google.genai")
        client = genai_mod.Client(
            api_key=api_key,
            http_options={"api_version": "v1beta", "timeout": int(timeout_ms)},
        )

    prompt_text = _compose_lyria_prompt(
        producer_caption=producer_caption,
        lyrics_with_tags=lyrics_with_tags,
        is_instrumental=is_instrumental,
        bpm=bpm,
        keyscale=keyscale,
        duration_sec=duration_sec,
        negative_prompt=negative_prompt,
    )

    input_payload: Any = prompt_text
    if reference_instrumental_wav is not None:
        valid_ref = _trim_reference_wav_if_needed(
            reference_instrumental_wav, output_wav_path.parent
        )
        if valid_ref is not None:
            ref_b64 = base64.b64encode(valid_ref.read_bytes()).decode("ascii")
            input_payload = [
                {"type": "text", "text": prompt_text},
                {"type": "audio", "data": ref_b64, "mime_type": "audio/wav"},
            ]

    create_kwargs: dict[str, Any] = {
        "model": model_id,
        "input": input_payload,
        "store": True,
    }
    if engine_key == "lyria_4":
        create_kwargs["response_format"] = {"type": "audio", "mime_type": "audio/wav"}
    if previous_interaction_id.strip():
        create_kwargs["previous_interaction_id"] = previous_interaction_id.strip()

    t0 = time.monotonic()
    try:
        interaction = client.interactions.create(**create_kwargs)
    except Exception as exc:
        if _looks_like_billing_or_quota_error(exc):
            raise LyriaBillingRequiredError(
                f"Google {model_id} requires a Paid-tier Gemini API key (${est_cost:.2f}/song). "
                "Switch to ACE-Music V1 Flash for $0/month free GPU generation, or upgrade "
                "GEMINI_API_KEY to Pay-as-you-go in Google AI Studio. "
                f"(Provider detail: {type(exc).__name__})"
            ) from None
        raise
    elapsed = time.monotonic() - t0

    audio_bytes, mime_type, song_plan_text = _extract_outputs_from_interaction(interaction)
    if not audio_bytes:
        raise RuntimeError(
            f"Google {model_id} returned no audio output (plan_len={len(song_plan_text)})."
        )

    wav_path = _decode_bytes_to_48k_wav(audio_bytes, mime_type, output_wav_path)
    integrity = audit_audio_integrity(wav_path)
    if not integrity.passed:
        raise RuntimeError(
            f"Google {model_id} audio failed integrity gate: {', '.join(integrity.failure_reasons)}"
        )

    interaction_id = str(
        interaction.get("id")
        if isinstance(interaction, Mapping)
        else getattr(interaction, "id", "") or ""
    )

    return LyriaSynthesisResult(
        output_wav_path=wav_path,
        model_id=model_id,
        interaction_id=interaction_id,
        song_plan_text=song_plan_text,
        estimated_cost_usd=est_cost,
        mime_type=mime_type,
        elapsed_sec=elapsed,
        integrity_passed=integrity.passed,
    )
