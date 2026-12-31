"""WildFX-inspired Pydantic v2 DAW routing & FX DAG schema (BOOLY AUDIO v3 Layer 3)."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from pathlib import Path
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FXFormat = Literal["VST3", "CLAP", "LV2", "JSFX", "BUILTIN"]
TrackRole = Literal[
    "kick",
    "snare",
    "hats",
    "drums_top",
    "sub_bass",
    "mid_bass",
    "chords",
    "vocal",
    "bus",
    "master",
]

_SPLITTER_KEYWORDS: tuple[str, ...] = (
    "splitter",
    "crossover",
    "multiband_split",
    "parallel_split",
    "band_split",
)
_CHANNEL_PAIR_RE = re.compile(r"^([1-9][0-9]*)/([1-9][0-9]*)$")


class FXSetting(BaseModel):
    """Single audio FX plugin instance inside a track's ordered FX chain."""

    model_config = ConfigDict(extra="forbid")

    plugin_name: str = Field(min_length=1, max_length=160)
    format: FXFormat = "VST3"
    params: dict[str, float] = Field(default_factory=dict)
    bypass: bool = False
    sidechain_bus: str | None = None
    plugin_path: str | None = None
    is_splitter: bool = False

    @field_validator("plugin_name")
    @classmethod
    def _validate_plugin_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("plugin_name must not be empty or whitespace")
        return cleaned

    @field_validator("params")
    @classmethod
    def _validate_params_finite(cls, value: dict[str, float]) -> dict[str, float]:
        for key, param_val in value.items():
            if not key.strip():
                raise ValueError("FX parameter names must be non-empty strings")
            if not math.isfinite(param_val):
                raise ValueError(f"FX parameter '{key}' must be a finite float, got {param_val}")
        return value

    @field_validator("sidechain_bus")
    @classmethod
    def _validate_sidechain_bus(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("sidechain_bus must be non-empty when specified")
        return cleaned

    def is_splitter_fx(self) -> bool:
        """Return True if this FX acts as a multiband or parallel routing splitter."""
        if self.is_splitter:
            return True
        lowered = self.plugin_name.lower().replace("-", "_").replace(" ", "_")
        return any(token in lowered for token in _SPLITTER_KEYWORDS)


class TrackChain(BaseModel):
    """Single audio/MIDI track or bus node in the WildFX mixer DAG."""

    model_config = ConfigDict(extra="forbid")

    track_id: str = Field(min_length=1, max_length=80)
    role: TrackRole
    name: str | None = None
    audio_source: str | None = None
    midi_spec: dict[str, Any] | None = None
    fx_chain: list[FXSetting] = Field(default_factory=list)
    gain_db: float = Field(default=0.0, ge=-60.0, le=24.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False
    mono: bool = False
    next_chains: list[str] = Field(default_factory=list)

    @field_validator("track_id")
    @classmethod
    def _validate_track_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("track_id must not be empty or whitespace")
        return cleaned

    @field_validator("next_chains")
    @classmethod
    def _validate_next_chains(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for target in value:
            t = target.strip()
            if not t:
                raise ValueError("next_chains entries must be non-empty track IDs")
            if t in seen:
                raise ValueError(f"Duplicate outgoing routing target '{t}' in next_chains")
            seen.add(t)
            cleaned.append(t)
        return cleaned

    def display_name(self) -> str:
        """Return a human-readable track title for REAPER and logs."""
        if self.name and self.name.strip():
            return self.name.strip()
        role_labels: dict[str, str] = {
            "kick": "Kick",
            "snare": "Snare",
            "hats": "Hats",
            "drums_top": "Drums Top",
            "sub_bass": "Sub Bass (Mono)",
            "mid_bass": "Mid Bass",
            "chords": "Synths/Other",
            "vocal": "Vocals",
            "bus": "Bus",
            "master": "Master",
        }
        return role_labels.get(self.role, self.track_id)


class SidechainRoute(BaseModel):
    """Auxiliary sidechain send (e.g., Kick -> Sub Bass channels 3/4)."""

    model_config = ConfigDict(extra="forbid")

    source_track_id: str = Field(min_length=1, max_length=80)
    target_track_id: str = Field(min_length=1, max_length=80)
    dest_channels: str = "3/4"
    send_db: float = Field(default=0.0, ge=-60.0, le=12.0)
    pre_fader: bool = True

    @field_validator("dest_channels")
    @classmethod
    def _validate_dest_channels(cls, value: str) -> str:
        cleaned = value.strip()
        match = _CHANNEL_PAIR_RE.match(cleaned)
        if not match:
            raise ValueError(
                f"dest_channels must be a channel pair like '3/4' or '5/6', got '{value}'"
            )
        ch_a = int(match.group(1))
        ch_b = int(match.group(2))
        if ch_b != ch_a + 1 or ch_a % 2 == 0:
            raise ValueError(
                f"dest_channels must be an adjacent stereo pair starting on an odd channel, "
                f"got '{value}'"
            )
        return cleaned

    def dest_channel_offset(self) -> int:
        """Return 0-based destination channel offset for REAPER AUXRECV (e.g. '3/4' -> 2)."""
        first_ch = int(self.dest_channels.split("/", maxsplit=1)[0])
        return first_ch - 1

    def required_target_channels(self) -> int:
        """Return minimum track channel count required on target track (e.g. '3/4' -> 4)."""
        second_ch = int(self.dest_channels.split("/", maxsplit=1)[1])
        return second_ch


class MixerProject(BaseModel):
    """Validated WildFX-inspired mixer DAG ready for REAPER compilation or DSP fallback."""

    model_config = ConfigDict(extra="forbid")

    project_name: str = Field(default="v3_club_project", min_length=1, max_length=120)
    bpm: float = Field(default=134.0, gt=20.0, le=300.0)
    sample_rate: int = Field(default=48000, ge=8000, le=192000)
    bit_depth: Literal[16, 24, 32] = 24
    tail_sec: float = Field(default=1.0, ge=0.0, le=30.0)
    chains: list[TrackChain] = Field(min_length=1)
    sidechains: list[SidechainRoute] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dag_invariants(self) -> MixerProject:
        by_id: dict[str, TrackChain] = {}
        for chain in self.chains:
            if chain.track_id in by_id:
                raise ValueError(f"Duplicate track_id '{chain.track_id}' in MixerProject.chains")
            by_id[chain.track_id] = chain

        # 1. Validate outgoing edge targets and self-loops
        in_degree: dict[str, int] = {tid: 0 for tid in by_id}
        for chain in self.chains:
            for target_id in chain.next_chains:
                if target_id == chain.track_id:
                    raise ValueError(f"Cycle detected: track '{chain.track_id}' routes to itself")
                if target_id not in by_id:
                    raise ValueError(
                        f"Track '{chain.track_id}' routes to unknown track_id '{target_id}'"
                    )
                in_degree[target_id] += 1

        # 2. Enforce strict DAG acyclicity via Kahn's algorithm
        queue: deque[str] = deque(tid for tid, deg in in_degree.items() if deg == 0)
        visited_count = 0
        rem_in_degree = dict(in_degree)
        while queue:
            curr = queue.popleft()
            visited_count += 1
            for nxt in by_id[curr].next_chains:
                rem_in_degree[nxt] -= 1
                if rem_in_degree[nxt] == 0:
                    queue.append(nxt)
        if visited_count != len(by_id):
            cyclic_nodes = sorted(tid for tid, deg in rem_in_degree.items() if deg > 0)
            raise ValueError(
                f"MixerProject routing graph contains a cycle involving tracks: {cyclic_nodes}"
            )

        # 3. Enforce exactly one sink node, which must have role == 'master'
        sinks = [chain for chain in self.chains if len(chain.next_chains) == 0]
        master_chains = [chain for chain in self.chains if chain.role == "master"]
        if len(master_chains) != 1:
            raise ValueError(
                f"MixerProject must contain exactly one 'master' chain, found {len(master_chains)}"
            )
        if len(sinks) != 1:
            sink_ids = [s.track_id for s in sinks]
            raise ValueError(
                f"MixerProject must have exactly one sink node ('master'), found {len(sinks)}: "
                f"{sink_ids}"
            )
        if sinks[0].role != "master":
            raise ValueError(
                f"The sole sink node '{sinks[0].track_id}' must have role='master', "
                f"got role='{sinks[0].role}'"
            )

        # 4. Enforce at least one source node (in-degree == 0 and not master)
        sources = [
            chain
            for chain in self.chains
            if in_degree[chain.track_id] == 0 and chain.role != "master"
        ]
        if not sources:
            raise ValueError(
                "MixerProject must contain at least one non-master source chain with in-degree 0"
            )

        # 5. Enforce splitter placement rules
        for chain in self.chains:
            ends_with_splitter = bool(chain.fx_chain) and chain.fx_chain[-1].is_splitter_fx()
            if chain.role == "master" and ends_with_splitter:
                raise ValueError(
                    f"Master chain '{chain.track_id}' cannot end with a splitter FX "
                    f"('{chain.fx_chain[-1].plugin_name}')"
                )
            if len(chain.next_chains) > 1:
                if not ends_with_splitter:
                    raise ValueError(
                        f"Chain '{chain.track_id}' fans out to {len(chain.next_chains)} downstream "
                        f"chains ({chain.next_chains}) and must terminate with a "
                        f"multiband/parallel splitter FX"
                    )
                if chain.fx_chain[-1].bypass:
                    raise ValueError(
                        f"Chain '{chain.track_id}' terminal splitter FX "
                        f"('{chain.fx_chain[-1].plugin_name}') cannot be bypassed while fanning out"
                    )

        # 6. Validate sidechain routes
        for route in self.sidechains:
            if route.source_track_id not in by_id:
                raise ValueError(
                    f"Sidechain source_track_id '{route.source_track_id}' does not exist"
                )
            if route.target_track_id not in by_id:
                raise ValueError(
                    f"Sidechain target_track_id '{route.target_track_id}' does not exist"
                )
            if route.source_track_id == route.target_track_id:
                raise ValueError(
                    f"Sidechain route cannot self-route track '{route.source_track_id}'"
                )
            # Reject feedback sidechain where target is upstream of source
            if self._is_reachable(by_id, route.target_track_id, route.source_track_id):
                raise ValueError(
                    f"Sidechain route '{route.source_track_id}' -> '{route.target_track_id}' "
                    f"creates a feedback loop because target is upstream of source"
                )

        return self

    @staticmethod
    def _is_reachable(by_id: dict[str, TrackChain], start: str, goal: str) -> bool:
        seen: set[str] = set()
        stack = [start]
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            if node in seen:
                continue
            seen.add(node)
            stack.extend(by_id[node].next_chains)
        return False

    def chain_map(self) -> dict[str, TrackChain]:
        """Return mapping from track_id to TrackChain."""
        return {c.track_id: c for c in self.chains}

    def master_chain(self) -> TrackChain:
        """Return the unique master sink chain."""
        for chain in self.chains:
            if chain.role == "master":
                return chain
        raise ValueError("Master chain not found")  # pragma: no cover

    def topological_order(self) -> list[TrackChain]:
        """Return chains in deterministic topological order (sources first, master last)."""
        by_id = self.chain_map()
        order_idx = {c.track_id: idx for idx, c in enumerate(self.chains)}
        in_degree: dict[str, int] = {tid: 0 for tid in by_id}
        for chain in self.chains:
            for nxt in chain.next_chains:
                in_degree[nxt] += 1

        ready = sorted(
            (tid for tid, deg in in_degree.items() if deg == 0),
            key=order_idx.__getitem__,
        )
        result: list[TrackChain] = []
        while ready:
            curr = ready.pop(0)
            result.append(by_id[curr])
            for nxt in by_id[curr].next_chains:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=order_idx.__getitem__)
        return result

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the MixerProject manifest to formatted JSON."""
        return json.dumps(self.model_dump(mode="json"), indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> MixerProject:
        """Deserialize and strictly validate a MixerProject from JSON."""
        data = json.loads(raw)
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        """Serialize the MixerProject manifest to clean YAML."""
        return str(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))

    @classmethod
    def from_yaml(cls, raw: str) -> MixerProject:
        """Deserialize and strictly validate a MixerProject from YAML."""
        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            raise ValueError("MixerProject YAML manifest must decode to a mapping")
        return cls.model_validate(data)

    def save_yaml(self, path: Path | str) -> Path:
        """Write YAML manifest to disk and return its Path."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_yaml(), encoding="utf-8")
        return out

    @classmethod
    def load_yaml(cls, path: Path | str) -> MixerProject:
        """Load and validate a MixerProject YAML manifest from disk."""
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"))

    def save_json(self, path: Path | str) -> Path:
        """Write JSON manifest to disk and return its Path."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> MixerProject:
        """Load and validate a MixerProject JSON manifest from disk."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
