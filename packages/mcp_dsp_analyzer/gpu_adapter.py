"""Injectable GPU worker adapter interfaces for BS-RoFormer/Demucs, beat_this, and torchcrepe.

Decouples CPU/hub analysis and offline tests from optional GPU dependencies (`torch`,
`audio-separator`, `beat-this`, `torchcrepe`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class StemSeparationResult:
    """Outputs from a GPU stem separator (BS-RoFormer or Demucs)."""

    stem_paths: dict[str, Path] = field(default_factory=dict)
    stem_b2_keys: dict[str, str] = field(default_factory=dict)
    model_name: str = "cpu_none"


@dataclass(frozen=True)
class BeatThisResult:
    """Beat and downbeat tracking result from `beat_this`."""

    bpm: float
    bpm_confidence: float
    downbeat_sec: float
    beat_grid_sec: list[float]


@dataclass(frozen=True)
class PitchTrackResult:
    """Pitch contour and optional key refinement from `torchcrepe`."""

    f0_hz: list[float] = field(default_factory=list)
    confidence: list[float] = field(default_factory=list)
    key_camelot: str | None = None
    key_musical: str | None = None


@runtime_checkable
class GPUAnalyzerAdapter(Protocol):
    """Protocol implemented by Modal/Kaggle/Colab GPU workers or offline test doubles."""

    def separate_stems(
        self,
        audio_path: Path,
        output_dir: Path,
        *,
        model_name: str = "bs_roformer",
    ) -> StemSeparationResult:
        """Separate an input mix into stems inside `output_dir`."""
        ...

    def track_beats(self, audio_path: Path) -> BeatThisResult | None:
        """Run neural beat/downbeat tracking (e.g. `beat_this`), or return None."""
        ...

    def estimate_pitch(self, audio_path: Path) -> PitchTrackResult | None:
        """Run neural pitch tracking (e.g. `torchcrepe`), or return None."""
        ...


class CPUFallbackGPUAdapter:
    """Default zero-GPU adapter allowing hub/CPU environments to run offline without `torch`."""

    def separate_stems(
        self,
        audio_path: Path,
        output_dir: Path,
        *,
        model_name: str = "bs_roformer",
    ) -> StemSeparationResult:
        _ = (audio_path, output_dir)
        return StemSeparationResult(model_name=f"cpu_skipped:{model_name}")

    def track_beats(self, audio_path: Path) -> BeatThisResult | None:
        _ = audio_path
        return None

    def estimate_pitch(self, audio_path: Path) -> PitchTrackResult | None:
        _ = audio_path
        return None
