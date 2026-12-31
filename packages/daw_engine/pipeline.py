"""High-level BOOLY AUDIO v3 Vertical Slice 1 pipeline & CLI.

Runs Layer 2 hybrid drum/sub resynthesis -> compiles Layer 3 WildFX DAG to REAPER `.RPP`
and `dag.yaml` -> renders 48 kHz / 24-bit `v3_club_master.wav` + `telemetry.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packages.daw_engine.dag_schema import (
    FXSetting,
    MixerProject,
    SidechainRoute,
    TrackChain,
)
from packages.daw_engine.reaper_runner import RenderResult, render_project
from packages.daw_engine.resynth import (
    DEFAULT_SAMPLE_RATE,
    DrumResynthResult,
    SubResynthResult,
    resynthesize_drum_transients,
    resynthesize_phase_locked_sub,
)
from packages.daw_engine.rpp_compiler import write_rpp


@dataclass(frozen=True)
class V3DawResynthResult:
    """Complete artifacts and telemetry produced by `run_v3_daw_resynth`."""

    output_dir: Path
    master_wav_path: Path
    rpp_path: Path
    dag_yaml_path: Path
    telemetry_json_path: Path
    project: MixerProject
    render_result: RenderResult
    sub_result: SubResynthResult | None
    drum_result: DrumResynthResult | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "master_wav_path": str(self.master_wav_path),
            "rpp_path": str(self.rpp_path),
            "dag_yaml_path": str(self.dag_yaml_path),
            "telemetry_json_path": str(self.telemetry_json_path),
            "bpm": self.project.bpm,
            "sample_rate": self.project.sample_rate,
            "bit_depth": self.project.bit_depth,
            "render": self.render_result.to_dict(),
            "sub_resynth": self.sub_result.to_dict() if self.sub_result is not None else None,
            "drum_resynth": self.drum_result.to_dict() if self.drum_result is not None else None,
        }


def _find_stem_file(stems_dir: Path, role: str) -> Path | None:
    """Locate `<role>.wav` (or `*_finisher_<role>.wav` / `*_<role>.wav`) inside `stems_dir`."""
    exact = stems_dir / f"{role}.wav"
    if exact.is_file():
        return exact
    for pattern in (f"*_{role}.wav", f"*{role}*.wav"):
        matches = sorted(stems_dir.glob(pattern))
        for match in matches:
            if match.is_file():
                return match
    return None


def build_club_mixer_project(
    *,
    bpm: float,
    kick_wav: Path | None = None,
    snare_wav: Path | None = None,
    drums_top_wav: Path | None = None,
    sub_bass_wav: Path | None = None,
    mid_bass_wav: Path | None = None,
    vocals_wav: Path | None = None,
    other_wav: Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    bit_depth: int = 24,
    project_name: str = "v3_club_project",
) -> MixerProject:
    """Build the canonical 8-node club `MixerProject` DAG with Kick -> Bass 3/4 sidechains."""

    def _rel_or_str(p: Path | None) -> str | None:
        return str(p) if p is not None else None

    chains: list[TrackChain] = [
        TrackChain(
            track_id="kick",
            role="kick",
            name="Kick",
            audio_source=_rel_or_str(kick_wav),
            mono=True,
            gain_db=0.0,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 28.0, "punch_gain": 0.55},
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="snare",
            role="snare",
            name="Snare",
            audio_source=_rel_or_str(snare_wav),
            gain_db=-1.0,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 120.0, "snap_gain": 0.52},
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="drums_top",
            role="drums_top",
            name="Drums Top",
            audio_source=_rel_or_str(drums_top_wav),
            gain_db=-1.5,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 2500.0},
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="sub_bass",
            role="sub_bass",
            name="Sub Bass (Mono)",
            audio_source=_rel_or_str(sub_bass_wav),
            mono=True,
            gain_db=-0.5,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 28.0},
                ),
                FXSetting(
                    plugin_name="ReaComp",
                    format="VST3",
                    params={"threshold": 0.35, "ratio": 0.70, "depth_db": 8.0, "release_ms": 90.0},
                    sidechain_bus="3/4",
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="mid_bass",
            role="mid_bass",
            name="Mid Bass",
            audio_source=_rel_or_str(mid_bass_wav),
            gain_db=-1.0,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 90.0},
                ),
                FXSetting(
                    plugin_name="ReaComp",
                    format="VST3",
                    params={"threshold": 0.40, "ratio": 0.55, "depth_db": 5.5, "release_ms": 80.0},
                    sidechain_bus="3/4",
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="vocals",
            role="vocal",
            name="Vocals",
            audio_source=_rel_or_str(vocals_wav),
            gain_db=0.0,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 110.0},
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="synths_other",
            role="chords",
            name="Synths/Other",
            audio_source=_rel_or_str(other_wav),
            gain_db=-1.5,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 130.0},
                ),
            ],
            next_chains=["master"],
        ),
        TrackChain(
            track_id="master",
            role="master",
            name="Master",
            gain_db=0.0,
            fx_chain=[
                FXSetting(
                    plugin_name="ReaEQ",
                    format="BUILTIN",
                    params={"hpf_hz": 28.0},
                ),
                FXSetting(
                    plugin_name="ReaLimit",
                    format="VST3",
                    params={"ceiling_dbtp": -1.0},
                ),
            ],
            next_chains=[],
        ),
    ]

    sidechains = [
        SidechainRoute(
            source_track_id="kick",
            target_track_id="sub_bass",
            dest_channels="3/4",
            send_db=0.0,
            pre_fader=True,
        ),
        SidechainRoute(
            source_track_id="kick",
            target_track_id="mid_bass",
            dest_channels="3/4",
            send_db=-2.0,
            pre_fader=True,
        ),
    ]

    validated_bit_depth = 24 if bit_depth not in (16, 24, 32) else bit_depth
    return MixerProject(
        project_name=project_name,
        bpm=float(bpm),
        sample_rate=int(sample_rate),
        bit_depth=validated_bit_depth,  # type: ignore[arg-type]
        chains=chains,
        sidechains=sidechains,
    )


def run_v3_daw_resynth(
    stems_dir: Path | str,
    output_dir: Path | str,
    bpm: float,
    *,
    oneshots_dir: Path | str | None = None,
    use_reaper: bool = False,
    crossover_hz: float = 90.0,
    harmonic_drive: float = 0.08,
) -> V3DawResynthResult:
    """Execute full Layer 2 resynthesis + Layer 3 REAPER/Python DAG render."""
    src_dir = Path(stems_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"stems_dir does not exist or is not a directory: {src_dir}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resynth_dir = out_dir / "resynth_stems"
    resynth_dir.mkdir(parents=True, exist_ok=True)

    scratch_dir = Path(tempfile.mkdtemp(prefix="booly_v3_daw_"))
    try:
        drums_src = _find_stem_file(src_dir, "drums")
        bass_src = _find_stem_file(src_dir, "bass")
        vocals_src = _find_stem_file(src_dir, "vocals")
        other_src = _find_stem_file(src_dir, "other")

        if drums_src is None and bass_src is None and vocals_src is None and other_src is None:
            raise FileNotFoundError(
                f"No stem WAV files (drums.wav, bass.wav, vocals.wav, other.wav) found in {src_dir}"
            )

        drum_result: DrumResynthResult | None = None
        if drums_src is not None:
            drum_result = resynthesize_drum_transients(
                drums_src,
                resynth_dir,
                oneshots_dir=oneshots_dir,
                target_sample_rate=DEFAULT_SAMPLE_RATE,
            )

        sub_result: SubResynthResult | None = None
        if bass_src is not None:
            sub_result = resynthesize_phase_locked_sub(
                bass_src,
                resynth_dir,
                crossover_hz=crossover_hz,
                harmonic_drive=harmonic_drive,
                target_sample_rate=DEFAULT_SAMPLE_RATE,
            )

        # Build relative paths from out_dir so project.RPP is portable and human-openable
        def _portable(path: Path | None) -> Path | None:
            if path is None:
                return None
            try:
                return path.resolve().relative_to(out_dir.resolve())
            except ValueError:
                return path.resolve()

        project = build_club_mixer_project(
            bpm=float(bpm),
            kick_wav=_portable(drum_result.kick_path if drum_result else None),
            snare_wav=_portable(drum_result.snare_path if drum_result else None),
            drums_top_wav=_portable(drum_result.drums_top_path if drum_result else None),
            sub_bass_wav=_portable(sub_result.sub_bass_path if sub_result else None),
            mid_bass_wav=_portable(sub_result.mid_bass_path if sub_result else None),
            vocals_wav=_portable(vocals_src),
            other_wav=_portable(other_src),
            sample_rate=DEFAULT_SAMPLE_RATE,
            bit_depth=24,
        )

        dag_yaml_path = project.save_yaml(out_dir / "dag.yaml")
        master_wav_path = out_dir / "v3_club_master.wav"
        rpp_path = write_rpp(
            project,
            out_dir / "project.RPP",
            render_file=master_wav_path.name,
            base_dir=out_dir,
        )

        render_result = render_project(
            project,
            rpp_path,
            master_wav_path,
            use_reaper=use_reaper,
            base_dir=out_dir,
        )

        telemetry_path = out_dir / "telemetry.json"
        result = V3DawResynthResult(
            output_dir=out_dir,
            master_wav_path=master_wav_path,
            rpp_path=rpp_path,
            dag_yaml_path=dag_yaml_path,
            telemetry_json_path=telemetry_path,
            project=project,
            render_result=render_result,
            sub_result=sub_result,
            drum_result=drum_result,
        )
        telemetry_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return result
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `uv run python -m packages.daw_engine.pipeline --stems-dir ...`."""
    parser = argparse.ArgumentParser(
        description="BOOLY AUDIO v3 Headless REAPER WildFX DAG + Hybrid Drum/Sub Resynthesis"
    )
    parser.add_argument("--stems-dir", required=True, help="Directory containing separated stems")
    parser.add_argument("--out-dir", required=True, help="Output directory for master/RPP/DAG")
    parser.add_argument("--bpm", type=float, default=134.0, help="Track BPM (default: 134.0)")
    parser.add_argument(
        "--oneshots-dir",
        default=None,
        help="Optional directory containing 24-bit kick.wav/snare.wav/clap.wav/hat_closed.wav",
    )
    parser.add_argument(
        "--use-reaper",
        action="store_true",
        help="Render via headless REAPER if installed (falls back to pure-Python DSP otherwise)",
    )
    parser.add_argument(
        "--crossover-hz",
        type=float,
        default=90.0,
        help="Sub-bass phase-locked mono crossover frequency in Hz (default: 90.0)",
    )
    parser.add_argument(
        "--harmonic-drive",
        type=float,
        default=0.08,
        help="Sub-bass triangle/2nd-harmonic warmth blend [0.0..0.5] (default: 0.08)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    res = run_v3_daw_resynth(
        stems_dir=args.stems_dir,
        output_dir=args.out_dir,
        bpm=args.bpm,
        oneshots_dir=args.oneshots_dir,
        use_reaper=bool(args.use_reaper),
        crossover_hz=args.crossover_hz,
        harmonic_drive=args.harmonic_drive,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
