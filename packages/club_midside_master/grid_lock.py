"""Rubber Band R3 (`--fine`) stem time-stretching and beat-grid lock wrapper."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SubprocessRunner(Protocol):
    """Injectable subprocess runner protocol for deterministic offline testing."""

    def __call__(
        self,
        cmd: Sequence[str],
        *,
        check: bool = True,
        capture_output: bool = True,
        text: bool = True,
    ) -> subprocess.CompletedProcess[str]: ...


class GridLockError(RuntimeError):
    """Raised when `rubberband-cli` execution fails."""


@dataclass(frozen=True)
class GridLockResult:
    """Result metadata for a Rubber Band R3 stem grid-lock run."""

    input_path: Path
    output_path: Path
    source_bpm: float
    target_bpm: float
    command: list[str]
    used_timemap: bool


def _default_subprocess_runner(
    cmd: Sequence[str],
    *,
    check: bool = True,
    capture_output: bool = True,
    text: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        check=check,
        capture_output=capture_output,
        text=text,
    )


def _write_timemap(
    timemap_path: Path,
    beat_grid_sec: Sequence[float],
    *,
    target_bpm: float,
    sample_rate: int,
) -> None:
    """Write a Rubber Band `--timemap` mapping detected beats onto an exact target grid."""
    if len(beat_grid_sec) < 2:
        raise ValueError("beat_grid_sec must contain at least 2 beats for timemap generation")

    target_beat_sec = 60.0 / target_bpm
    anchor_sec = beat_grid_sec[0]
    lines: list[str] = []
    prev_src = -1
    prev_dst = -1
    for idx, src_sec in enumerate(beat_grid_sec):
        src_frame = max(0, round(src_sec * sample_rate))
        dst_frame = max(0, round((anchor_sec + idx * target_beat_sec) * sample_rate))
        if src_frame <= prev_src or dst_frame <= prev_dst:
            continue
        lines.append(f"{src_frame} {dst_frame}")
        prev_src = src_frame
        prev_dst = dst_frame

    timemap_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def grid_lock_stem(
    input_path: Path,
    output_path: Path,
    *,
    source_bpm: float,
    target_bpm: float,
    beat_grid_sec: Sequence[float] | None = None,
    sample_rate: int = 48000,
    preserve_formants: bool = False,
    centre_focus: bool = True,
    rubberband_bin: str = "rubberband",
    runner: SubprocessRunner | None = None,
) -> GridLockResult:
    """Time-stretch and grid-lock an audio stem using Rubber Band R3 (`--fine`)."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input stem not found: {input_path}")
    if source_bpm <= 0.0 or target_bpm <= 0.0:
        raise ValueError("source_bpm and target_bpm must be positive")

    exec_runner = runner if runner is not None else _default_subprocess_runner
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="audio_swarm_r3_"))
    try:
        cmd: list[str] = [
            rubberband_bin,
            "--fine",
            "--quiet",
            "--tempo",
            f"{source_bpm:.4f}:{target_bpm:.4f}",
        ]
        if centre_focus:
            cmd.append("--centre-focus")
        if preserve_formants:
            cmd.extend(["--formant", "--pitch-hq"])

        used_timemap = False
        if beat_grid_sec is not None and len(beat_grid_sec) >= 2:
            timemap_file = tmp_dir / "beat_timemap.txt"
            _write_timemap(
                timemap_file,
                beat_grid_sec,
                target_bpm=target_bpm,
                sample_rate=sample_rate,
            )
            cmd.extend(["--timemap", str(timemap_file)])
            used_timemap = True

        cmd.extend([str(input_path), str(output_path)])

        try:
            proc = exec_runner(cmd, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise GridLockError(f"Failed to invoke '{rubberband_bin}': {exc}") from exc

        if proc.returncode != 0 and "--pitch-hq" in cmd:
            fallback_cmd = [arg for arg in cmd if arg != "--pitch-hq"]
            proc = exec_runner(fallback_cmd, check=False, capture_output=True, text=True)

        if proc.returncode != 0:
            raise GridLockError(
                f"rubberband R3 exited with code {proc.returncode}: {proc.stderr.strip()}"
            )

        return GridLockResult(
            input_path=input_path,
            output_path=output_path,
            source_bpm=source_bpm,
            target_bpm=target_bpm,
            command=cmd,
            used_timemap=used_timemap,
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
