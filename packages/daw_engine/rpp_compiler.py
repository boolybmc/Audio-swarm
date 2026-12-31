"""Compile a validated WildFX `MixerProject` DAG into a real, editable REAPER `.RPP` project."""

from __future__ import annotations

import base64
import math
import struct
import uuid
from pathlib import Path

import soundfile as sf  # type: ignore[import-untyped]

from packages.daw_engine.dag_schema import FXSetting, MixerProject, SidechainRoute, TrackChain

_REAPER_VERSION_TAG = "7.22/linux-x86_64"
_REAPER_EPOCH = 1735680000

_PLUGIN_FILENAMES: dict[str, str] = {
    "reaeq": "reaeq.vst3",
    "reacomp": "reacomp.vst3",
    "realimit": "realimit.vst3",
    "vital": "Vital.vst3",
    "surge xt": "Surge XT.clap",
    "surge_xt": "Surge XT.clap",
    "brickwalllimiter": "realimit.vst3",
}


def _deterministic_guid(namespace_key: str) -> str:
    """Return a deterministic REAPER-style `{UPPER-UUID}` identifier."""
    uid = uuid.uuid5(uuid.NAMESPACE_DNS, f"boolyaudio.v3.rpp.{namespace_key}")
    return "{" + str(uid).upper() + "}"


def _db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _escape_rpp_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', "'")


def _encode_wav_render_cfg(bit_depth: int) -> str:
    """Encode REAPER `<RENDER_CFG>` payload for uncompressed PCM WAV at `bit_depth`."""
    payload = struct.pack("<4sI", b"evaw", int(bit_depth))
    return base64.b64encode(payload).decode("ascii")


def _plugin_file_for_fx(fx: FXSetting) -> str:
    if fx.plugin_path:
        return fx.plugin_path
    key = fx.plugin_name.strip().lower()
    if key in _PLUGIN_FILENAMES:
        mapped = _PLUGIN_FILENAMES[key]
        # Respect explicit format override if user chose CLAP vs VST3
        if fx.format == "CLAP" and mapped.endswith(".vst3"):
            return mapped[:-5] + ".clap"
        if fx.format == "VST3" and mapped.endswith(".clap"):
            return mapped[:-5] + ".vst3"
        return mapped
    slug = key.replace(" ", "_")
    ext_map = {
        "VST3": ".vst3",
        "CLAP": ".clap",
        "LV2": ".lv2",
        "JSFX": ".jsfx",
        "BUILTIN": ".vst3",
    }
    return f"{slug}{ext_map[fx.format]}"


def _probe_audio_duration_sec(audio_source: str, base_dir: Path | None) -> float:
    candidate = Path(audio_source)
    if not candidate.is_absolute() and base_dir is not None:
        candidate = base_dir / candidate
    if candidate.is_file():
        try:
            info = sf.info(str(candidate))
            if info.frames > 0 and info.samplerate > 0:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass
    return 8.0


def _compile_fx_entries(fx_chain: list[FXSetting], *, track_id: str, indent: str) -> list[str]:
    lines: list[str] = []
    for idx, fx in enumerate(fx_chain):
        bypass_int = 1 if fx.bypass else 0
        lines.append(f"{indent}BYPASS {bypass_int} 0 0")
        plugin_file = _escape_rpp_str(_plugin_file_for_fx(fx))
        plugin_label = _escape_rpp_str(fx.plugin_name)
        fx_guid = _deterministic_guid(f"fx.{track_id}.{idx}.{fx.plugin_name}")
        plugin_hash = abs(int(uuid.uuid5(uuid.NAMESPACE_DNS, fx.plugin_name).int)) % (2**31)

        if fx.format == "CLAP":
            lines.append(f'{indent}<CLAP "CLAP: {plugin_label}" "{plugin_file}" ""')
            if fx.params:
                encoded = base64.b64encode(
                    ",".join(f"{k}={v:.4f}" for k, v in sorted(fx.params.items())).encode("utf-8")
                ).decode("ascii")
                lines.append(f"{indent}  {encoded}")
            lines.append(f"{indent}>")
        elif fx.format == "LV2":
            lines.append(f'{indent}<LV2 "LV2: {plugin_label}" "{plugin_file}"')
            lines.append(f"{indent}>")
        elif fx.format == "JSFX":
            lines.append(f'{indent}<JS "{plugin_file}" "{plugin_label}"')
            if fx.params:
                vals = " ".join(f"{v:.4f}" for _, v in sorted(fx.params.items()))
                lines.append(f"{indent}  {vals}")
            lines.append(f"{indent}>")
        else:
            # VST3 and BUILTIN (Cockos ReaEQ / ReaComp / ReaLimit)
            vendor = " (Cockos)" if fx.format == "BUILTIN" else ""
            lines.append(
                f'{indent}<VST "VST3: {plugin_label}{vendor}" "{plugin_file}" 0 "" {plugin_hash} ""'
            )
            if fx.params:
                encoded = base64.b64encode(
                    ",".join(f"{k}={v:.4f}" for k, v in sorted(fx.params.items())).encode("utf-8")
                ).decode("ascii")
                lines.append(f"{indent}  {encoded}")
            lines.append(f"{indent}>")

        # Sidechain pin routing (channels 3/4 -> detector inputs 3/4)
        if fx.sidechain_bus:
            lines.append(f"{indent}FLOATPOS 0 0 0 0")
            lines.append(f"{indent}FXID {fx_guid}")
            lines.append(f"{indent}WAK 0 0")
            lines.append(f"{indent}; SIDECHAIN_BUS {fx.sidechain_bus}")
        else:
            lines.append(f"{indent}FLOATPOS 0 0 0 0")
            lines.append(f"{indent}FXID {fx_guid}")
            lines.append(f"{indent}WAK 0 0")
    return lines


def _compile_track_block(
    chain: TrackChain,
    *,
    track_idx_by_id: dict[str, int],
    master_id: str,
    upstream_audio_sources: list[str],
    incoming_sidechains: list[SidechainRoute],
    base_dir: Path | None,
) -> list[str]:
    guid = _deterministic_guid(f"track.{chain.track_id}")
    name = _escape_rpp_str(chain.display_name())
    vol = _db_to_linear(chain.gain_db)
    mute_int = 1 if chain.mute else 0
    solo_int = 1 if chain.solo else 0
    routes_to_master = 1 if master_id in chain.next_chains else 0

    nchan = 2
    for route in incoming_sidechains:
        nchan = max(nchan, route.required_target_channels())
    if nchan % 2 == 1:
        nchan += 1

    lines: list[str] = [
        f"  <TRACK {guid}",
        f'    NAME "{name}"',
        "    PEAKCOL 16576",
        "    BEAT -1",
        "    AUTOMODE 0",
        f"    VOLPAN {vol:.6f} {chain.pan:.6f} -1 -1 1",
        f"    MUTESOLO {mute_int} {solo_int} 0",
        "    IPHASE 0",
        "    ISBUS 0 0",
        "    BUSCOMP 0 0 0 0 0",
        "    SHOWINMIX 1 0.6667 0.5 1 0.5 0 0 0",
        "    REC 0 0 1 0 0 0 0 0",
        f"    NCHAN {nchan}",
        f"    MAINSEND {routes_to_master} 0",
    ]

    # Bus audio receives (channels 1/2 -> 1/2)
    for src_id in upstream_audio_sources:
        src_idx = track_idx_by_id[src_id]
        lines.append(f'    AUXRECV {src_idx} 0 1.000000 0.000000 0 0 0 0 0 -1:U 0 -1 ""')

    # Sidechain auxiliary receives (e.g., Kick -> channels 3/4)
    for route in incoming_sidechains:
        src_idx = track_idx_by_id[route.source_track_id]
        mode = 3 if route.pre_fader else 0
        send_vol = _db_to_linear(route.send_db)
        dst_ch = route.dest_channel_offset()
        lines.append(
            f'    AUXRECV {src_idx} {mode} {send_vol:.6f} 0.000000 0 0 0 0 {dst_ch} -1:U 0 -1 ""'
        )

    if chain.fx_chain:
        lines.extend(
            [
                "    <FXCHAIN",
                "      WNDRECT 0 0 0 0",
                "      SHOW 0",
                "      LASTSEL 0",
                "      DOCKED 0",
            ]
        )
        lines.extend(_compile_fx_entries(chain.fx_chain, track_id=chain.track_id, indent="      "))
        lines.append("    >")

    if chain.audio_source:
        duration_sec = _probe_audio_duration_sec(chain.audio_source, base_dir)
        item_guid = _deterministic_guid(f"item.{chain.track_id}")
        take_guid = _deterministic_guid(f"take.{chain.track_id}")
        src_escaped = _escape_rpp_str(chain.audio_source)
        item_label = _escape_rpp_str(Path(chain.audio_source).name)
        chanmode = 2 if chain.mono else 0  # REAPER CHANMODE 2 = mono downmix
        lines.extend(
            [
                "    <ITEM",
                "      POSITION 0.000000",
                "      SNAPOFFS 0.000000",
                f"      LENGTH {duration_sec:.6f}",
                "      LOOP 0",
                "      ALLTAKES 0",
                "      FADEIN 1 0 0 1 0 0 0",
                "      FADEOUT 1 0 0 1 0 0 0",
                "      MUTE 0 0",
                "      SEL 0",
                f"      IGUID {item_guid}",
                "      IID 1",
                f'      NAME "{item_label}"',
                "      VOLPAN 1 0 1 -1",
                "      SOFFS 0",
                "      PLAYRATE 1 1 0 -1 0 0.0025",
                f"      CHANMODE {chanmode}",
                f"      GUID {take_guid}",
                "      <SOURCE WAVE",
                f'        FILE "{src_escaped}"',
                "      >",
                "    >",
            ]
        )
    elif chain.midi_spec and isinstance(chain.midi_spec.get("path"), str):
        midi_path = _escape_rpp_str(str(chain.midi_spec["path"]))
        midi_len = float(chain.midi_spec.get("length_sec", 8.0))
        if not math.isfinite(midi_len) or midi_len <= 0.0:
            midi_len = 8.0
        item_guid = _deterministic_guid(f"midi_item.{chain.track_id}")
        take_guid = _deterministic_guid(f"midi_take.{chain.track_id}")
        lines.extend(
            [
                "    <ITEM",
                "      POSITION 0.000000",
                "      SNAPOFFS 0.000000",
                f"      LENGTH {midi_len:.6f}",
                "      LOOP 0",
                "      ALLTAKES 0",
                "      MUTE 0 0",
                "      SEL 0",
                f"      IGUID {item_guid}",
                "      IID 1",
                f'      NAME "{_escape_rpp_str(Path(midi_path).name)}"',
                f"      GUID {take_guid}",
                "      <SOURCE MIDI",
                f'        FILE "{midi_path}"',
                "      >",
                "    >",
            ]
        )

    lines.append("  >")
    return lines


def compile_mixer_project_to_rpp(
    project: MixerProject,
    *,
    render_file: str = "v3_club_master.wav",
    base_dir: Path | None = None,
) -> str:
    """Compile a validated `MixerProject` into a valid REAPER `.RPP` string."""
    master = project.master_chain()
    non_master_chains = [c for c in project.chains if c.track_id != master.track_id]
    track_idx_by_id = {c.track_id: idx for idx, c in enumerate(non_master_chains)}

    # Build upstream audio bus map (non-master -> non-master edges)
    upstream_bus_map: dict[str, list[str]] = {c.track_id: [] for c in non_master_chains}
    for chain in non_master_chains:
        for target_id in chain.next_chains:
            if target_id != master.track_id and target_id in upstream_bus_map:
                upstream_bus_map[target_id].append(chain.track_id)

    # Group sidechains by target track
    sidechains_by_target: dict[str, list[SidechainRoute]] = {
        c.track_id: [] for c in non_master_chains
    }
    for route in project.sidechains:
        if route.target_track_id in sidechains_by_target:
            sidechains_by_target[route.target_track_id].append(route)

    tail_ms = round(project.tail_sec * 1000.0)
    render_cfg_b64 = _encode_wav_render_cfg(project.bit_depth)
    master_vol = _db_to_linear(master.gain_db)

    lines: list[str] = [
        f'<REAPER_PROJECT 0.1 "{_REAPER_VERSION_TAG}" {_REAPER_EPOCH}',
        "  RIPPLE 0",
        "  GROUPOVERRIDE 0 0 0",
        "  AUTOXFADE 129",
        f"  SAMPLERATE {project.sample_rate} 1 0",
        f"  TEMPO {project.bpm:.3f} 4 4",
        f'  RENDER_FILE "{_escape_rpp_str(render_file)}"',
        '  RENDER_PATTERN ""',
        f"  RENDER_FMT 0 2 {project.sample_rate}",
        "  RENDER_1X 0",
        "  RENDER_RANGE 1 0 0 18 1000",
        "  RENDER_RESAMPLE 3 0 1",
        "  RENDER_ADDTOPROJ 0",
        "  RENDER_STEMS 0",
        "  RENDER_DITHER 0",
        f"  RENDER_TAILFLAG {1 if tail_ms > 0 else 0}",
        f"  RENDER_TAILMS {tail_ms}",
        "  <RENDER_CFG",
        f"    {render_cfg_b64}",
        "  >",
        "  MASTER_NCH 2 2",
        f"  MASTER_VOLUME {master_vol:.6f} {master.pan:.6f} -1 -1 1",
    ]

    if master.fx_chain:
        lines.extend(
            [
                "  <MASTERFXLIST",
                "    WNDRECT 0 0 0 0",
                "    SHOW 0",
                "    LASTSEL 0",
                "    DOCKED 0",
            ]
        )
        lines.extend(_compile_fx_entries(master.fx_chain, track_id=master.track_id, indent="    "))
        lines.append("  >")

    for chain in non_master_chains:
        lines.extend(
            _compile_track_block(
                chain,
                track_idx_by_id=track_idx_by_id,
                master_id=master.track_id,
                upstream_audio_sources=upstream_bus_map[chain.track_id],
                incoming_sidechains=sidechains_by_target[chain.track_id],
                base_dir=base_dir,
            )
        )

    lines.append(">")
    return "\n".join(lines) + "\n"


def write_rpp(
    project: MixerProject,
    output_path: Path | str,
    *,
    render_file: str = "v3_club_master.wav",
    base_dir: Path | None = None,
) -> Path:
    """Compile and write `project` to `output_path` (.RPP)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rpp_text = compile_mixer_project_to_rpp(
        project,
        render_file=render_file,
        base_dir=base_dir or out.parent,
    )
    out.write_text(rpp_text, encoding="utf-8")
    return out
