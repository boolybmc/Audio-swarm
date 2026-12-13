"""Top-level `master_for_club()` pipeline with `compute_policy.yaml` hard-gate checks."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from packages.club_midside_master.grid_lock import (
    GridLockResult,
    SubprocessRunner,
    grid_lock_stem,
)
from packages.club_midside_master.mastering import MasteringConfig, run_club_mastering_chain
from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer import analyze_track, load_stereo_audio

DEFAULT_COMPUTE_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "compute_policy.yaml"


@dataclass(frozen=True)
class DSPHardGatePolicy:
    """DSP hard-gate thresholds loaded from `config/compute_policy.yaml`."""

    min_sub_mono_corr_120hz: float = 0.85
    max_bpm_drift: float = 0.05
    max_true_peak_dbtp: float = -1.00
    min_crest_factor_db: float = 6.0


@dataclass(frozen=True)
class MasteringGateCheck:
    """Evaluation of a mastered render against `compute_policy.yaml` DSP hard gates."""

    passed: bool
    failures: list[str]
    sub_mono_correlation_120hz: float
    integrated_lufs: float
    true_peak_dbtp: float
    crest_factor_db: float


@dataclass(frozen=True)
class ClubMasterResult:
    """Outputs and post-master DSP verification for `master_for_club()`."""

    output_path: Path
    sample_rate: int
    dsp_report: DSPAnalysisReport
    gate_check: MasteringGateCheck
    grid_lock_result: GridLockResult | None = None


def load_dsp_hard_gates(policy_path: Path | None = None) -> DSPHardGatePolicy:
    """Load `critic_gates.dsp_hard_gates` from `config/compute_policy.yaml`."""
    resolved = policy_path if policy_path is not None else DEFAULT_COMPUTE_POLICY_PATH
    raw: dict[str, Any] = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    gates = raw.get("critic_gates", {}).get("dsp_hard_gates", {})
    return DSPHardGatePolicy(
        min_sub_mono_corr_120hz=float(gates.get("min_sub_mono_corr_120hz", 0.85)),
        max_bpm_drift=float(gates.get("max_bpm_drift", 0.05)),
        max_true_peak_dbtp=float(gates.get("max_true_peak_dbtp", -1.00)),
        min_crest_factor_db=float(gates.get("min_crest_factor_db", 6.0)),
    )


def evaluate_mastering_gates(
    report: DSPAnalysisReport,
    policy: DSPHardGatePolicy,
) -> MasteringGateCheck:
    """Evaluate a `DSPAnalysisReport` against `compute_policy.yaml` hard gates."""
    failures: list[str] = []
    if report.sub_mono_correlation_120hz < policy.min_sub_mono_corr_120hz:
        failures.append(
            f"sub_mono_correlation_120hz {report.sub_mono_correlation_120hz:.4f} "
            f"< {policy.min_sub_mono_corr_120hz:.2f}"
        )
    if report.true_peak_dbtp > policy.max_true_peak_dbtp:
        failures.append(
            f"true_peak_dbtp {report.true_peak_dbtp:.3f} > {policy.max_true_peak_dbtp:.2f}"
        )
    if report.crest_factor_db < policy.min_crest_factor_db:
        failures.append(
            f"crest_factor_db {report.crest_factor_db:.3f} < {policy.min_crest_factor_db:.2f}"
        )

    return MasteringGateCheck(
        passed=len(failures) == 0,
        failures=failures,
        sub_mono_correlation_120hz=report.sub_mono_correlation_120hz,
        integrated_lufs=report.integrated_lufs,
        true_peak_dbtp=report.true_peak_dbtp,
        crest_factor_db=report.crest_factor_db,
    )


def master_for_club(
    input_path: Path,
    output_path: Path,
    *,
    target_lufs: float = -8.5,
    ceiling_dbtp: float | None = None,
    hpf_cutoff_hz: float = 28.0,
    mono_crossover_hz: float = 130.0,
    source_bpm: float | None = None,
    target_bpm: float | None = None,
    beat_grid_sec: Sequence[float] | None = None,
    grid_lock_runner: SubprocessRunner | None = None,
    policy_path: Path | None = None,
) -> ClubMasterResult:
    """Run optional R3 grid lock + deterministic club mastering chain + hard-gate verification."""
    policy = load_dsp_hard_gates(policy_path)
    resolved_ceiling = (
        min(ceiling_dbtp, policy.max_true_peak_dbtp)
        if ceiling_dbtp is not None
        else policy.max_true_peak_dbtp
    )

    grid_lock_result: GridLockResult | None = None
    tmp_dir: Path | None = None

    try:
        working_input = input_path
        if (
            source_bpm is not None
            and target_bpm is not None
            and abs(source_bpm - target_bpm) > 0.01
        ):
            tmp_dir = Path(tempfile.mkdtemp(prefix="audio_swarm_master_"))
            locked_path = tmp_dir / f"grid_locked{input_path.suffix or '.wav'}"
            _, input_sr = load_stereo_audio(input_path)
            grid_lock_result = grid_lock_stem(
                input_path,
                locked_path,
                source_bpm=source_bpm,
                target_bpm=target_bpm,
                beat_grid_sec=beat_grid_sec,
                sample_rate=input_sr,
                runner=grid_lock_runner,
            )
            if locked_path.is_file():
                working_input = locked_path

        stereo, sample_rate = load_stereo_audio(working_input)
        config = MasteringConfig(
            hpf_cutoff_hz=hpf_cutoff_hz,
            mono_crossover_hz=mono_crossover_hz,
            target_lufs=target_lufs,
            ceiling_dbtp=resolved_ceiling,
            min_crest_factor_db=policy.min_crest_factor_db,
        )
        mastered = run_club_mastering_chain(stereo, sample_rate, config=config)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf_format = "AIFF" if output_path.suffix.lower() in (".aif", ".aiff") else "WAV"
        sf.write(str(output_path), mastered, sample_rate, subtype="PCM_24", format=sf_format)
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    report = analyze_track(output_path)
    gate_check = evaluate_mastering_gates(report, policy)
    return ClubMasterResult(
        output_path=output_path,
        sample_rate=sample_rate,
        dsp_report=report,
        gate_check=gate_check,
        grid_lock_result=grid_lock_result,
    )
