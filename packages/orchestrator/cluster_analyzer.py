"""Multi-track Sound Cluster ("Mimic Palette") analyzer & Matchering 2.0 weighted matching.

Downloads up to 5 weighted reference tracks from Google Drive (`Audio-swarm/References` or
`Audio-swarm/Input`), extracts weighted Cluster DNA via `mcp_dsp_analyzer`, synthesizes a
copyright-clean Cluster Production Blueprint (Gemini 3.5 Flash Lite when public, deterministic
DSP fallback offline/private), runs weighted Matchering 2.0 acoustic matching prior to
`club_midside_master`, and computes a 0.0-1.0 post-master Cluster Match similarity score.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.agents.critic import resolve_gemini_audio_critic_model
from packages.contracts import DSPAnalysisReport
from packages.mcp_dsp_analyzer import analyze_track, load_stereo_audio, to_mono
from packages.mcp_gdrive_byos import GoogleDriveBYOSClient, ScratchWorkspace
from packages.mcp_tutorial_vision import resolve_gemini_api_key

MAX_CLUSTER_REFERENCES = 5
DEFAULT_CLUSTER_BLUEPRINT_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class ReferenceTrackSpec:
    """Single reference track entry inside a Sound Cluster palette."""

    filename: str
    drive_file_id: str | None = None
    weight: float = 1.0
    local_path: Path | None = None


@dataclass(frozen=True)
class AnalyzedReference:
    """DSP report, normalized weight, and spectral profile for one reference track."""

    filename: str
    drive_file_id: str | None
    weight: float
    wav_path: Path
    dsp_report: DSPAnalysisReport
    spectral_band_profile: tuple[float, float, float]


@dataclass(frozen=True)
class MatcheringResult:
    """Outcome of weighted Matchering 2.0 processing."""

    applied: bool
    output_path: Path
    mode: str
    note: str


@dataclass(frozen=True)
class SoundClusterAnalysis:
    """Complete Sound Cluster analysis result ready for synthesis, matchering, and telemetry."""

    references: list[dict[str, Any]]
    cluster_dna: dict[str, Any]
    blueprint: str
    blueprint_source: str
    reference_wavs: list[Path]
    normalized_weights: list[float]
    bytes_downloaded: int = 0

    def to_telemetry_dict(
        self,
        *,
        matchering_applied: bool = False,
        matchering_note: str | None = None,
        cluster_match_score: float | None = None,
    ) -> dict[str, Any]:
        """Serialize Sound Cluster summary for `SUMMARY.md`, `latest_status.json`, and history."""
        return {
            "references": list(self.references),
            "target_bpm": self.cluster_dna["target_bpm"],
            "target_key_camelot": self.cluster_dna["target_key_camelot"],
            "target_key_musical": self.cluster_dna.get("target_key_musical"),
            "target_swing_ratio": self.cluster_dna["target_swing_ratio"],
            "target_lufs": self.cluster_dna["target_lufs"],
            "target_crest_factor_db": self.cluster_dna["target_crest_factor_db"],
            "target_sub_mono_120hz": self.cluster_dna["target_sub_mono_120hz"],
            "spectral_band_profile": list(self.cluster_dna["spectral_band_profile"]),
            "matchering_applied": bool(matchering_applied),
            "matchering_note": matchering_note,
            "blueprint": self.blueprint,
            "blueprint_source": self.blueprint_source,
            "cluster_match_score": (
                round(float(cluster_match_score), 4) if cluster_match_score is not None else None
            ),
        }


def normalize_cluster_weights(
    specs: Sequence[ReferenceTrackSpec | Mapping[str, Any]],
    *,
    max_tracks: int = MAX_CLUSTER_REFERENCES,
) -> list[ReferenceTrackSpec]:
    """Validate up to `max_tracks` reference specs and auto-normalize positive weights to 1.0."""
    parsed: list[ReferenceTrackSpec] = []
    for raw in list(specs)[: max(1, int(max_tracks))]:
        if isinstance(raw, ReferenceTrackSpec):
            filename = raw.filename.strip()
            drive_file_id = (raw.drive_file_id or "").strip() or None
            weight = float(raw.weight)
            local_path = raw.local_path
        else:
            filename = str(raw.get("filename") or raw.get("name") or "").strip()
            raw_id = raw.get("drive_file_id") or raw.get("file_id") or raw.get("id")
            drive_file_id = (
                str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else None
            )
            try:
                weight = float(raw.get("weight", 1.0))
            except (TypeError, ValueError):
                weight = 1.0
            raw_local = raw.get("local_path")
            local_path = Path(str(raw_local)) if raw_local else None

        if not filename and drive_file_id is None and local_path is None:
            continue
        if not filename:
            filename = local_path.name if local_path is not None else f"{drive_file_id}.wav"
        if not math.isfinite(weight) or weight <= 0.0:
            continue
        parsed.append(
            ReferenceTrackSpec(
                filename=filename,
                drive_file_id=drive_file_id,
                weight=weight,
                local_path=local_path,
            )
        )

    if not parsed:
        return []

    total = sum(item.weight for item in parsed)
    if total <= 0.0 or not math.isfinite(total):
        even = 1.0 / float(len(parsed))
        return [
            ReferenceTrackSpec(
                filename=item.filename,
                drive_file_id=item.drive_file_id,
                weight=round(even, 6),
                local_path=item.local_path,
            )
            for item in parsed
        ]

    normalized: list[ReferenceTrackSpec] = []
    running = 0.0
    for idx, item in enumerate(parsed):
        if idx == len(parsed) - 1:
            norm_w = max(0.0, round(1.0 - running, 6))
        else:
            norm_w = round(item.weight / total, 6)
            running += norm_w
        normalized.append(
            ReferenceTrackSpec(
                filename=item.filename,
                drive_file_id=item.drive_file_id,
                weight=norm_w,
                local_path=item.local_path,
            )
        )
    return normalized


def parse_reference_cluster_json(raw_json: str) -> list[ReferenceTrackSpec]:
    """Parse `--reference-cluster-json` into normalized `ReferenceTrackSpec` entries (max 5)."""
    cleaned = (raw_json or "").strip()
    if not cleaned or cleaned == "[]":
        return []
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid reference_cluster_json payload: {exc}") from exc
    if not isinstance(parsed, list):
        raise ValueError("reference_cluster_json must be a JSON array")
    return normalize_cluster_weights(parsed, max_tracks=MAX_CLUSTER_REFERENCES)


def compute_spectral_band_profile(audio_path: Path) -> tuple[float, float, float]:
    """Compute a unit-normalized `(low, mid, high)` spectral energy vector for cosine scoring.

    Bands:
    - Low: 20 Hz - 250 Hz (sub + punch)
    - Mid: 250 Hz - 4000 Hz (body, bass harmonics, vocals, snare crack)
    - High: 4000 Hz - Nyquist (hats, air, sheen)
    """
    stereo, sample_rate = load_stereo_audio(audio_path)
    mono = to_mono(stereo)
    if mono.size == 0 or float(np.max(np.abs(mono))) <= 1e-12:
        val = round(1.0 / math.sqrt(3.0), 6)
        return (val, val, val)

    # Cap FFT window to at most 12 seconds centered for fast, deterministic CPU computation
    max_len = min(mono.size, int(sample_rate * 12))
    start = max(0, (mono.size - max_len) // 2)
    windowed = mono[start : start + max_len] * np.hanning(max_len)
    power = np.square(np.abs(np.fft.rfft(windowed)))
    freqs = np.fft.rfftfreq(max_len, d=1.0 / float(sample_rate))

    low_mask = (freqs >= 20.0) & (freqs < 250.0)
    mid_mask = (freqs >= 250.0) & (freqs < 4000.0)
    high_mask = freqs >= 4000.0

    low_e = float(np.sqrt(np.mean(power[low_mask]))) if np.any(low_mask) else 0.0
    mid_e = float(np.sqrt(np.mean(power[mid_mask]))) if np.any(mid_mask) else 0.0
    high_e = float(np.sqrt(np.mean(power[high_mask]))) if np.any(high_mask) else 0.0

    vec = np.array([low_e, mid_e, high_e], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        val = round(1.0 / math.sqrt(3.0), 6)
        return (val, val, val)
    unit = vec / norm
    return (round(float(unit[0]), 6), round(float(unit[1]), 6), round(float(unit[2]), 6))


def _fold_bpm_to_anchor(bpm: float, anchor_bpm: float) -> float:
    """Fold half-time or double-time BPM estimates toward `anchor_bpm`."""
    if bpm <= 0.0 or anchor_bpm <= 0.0:
        return bpm
    candidates = [bpm, bpm * 2.0, bpm * 0.5]
    return min(candidates, key=lambda candidate: abs(candidate - anchor_bpm))


def _camelot_distance(key_a: str, key_b: str) -> int:
    """Compute harmonic wheel distance (0 = identical, 1 = adjacent/relative, max 7)."""
    a = key_a.strip().upper()
    b = key_b.strip().upper()
    if a == b:
        return 0
    try:
        num_a, mode_a = int(a[:-1]), a[-1]
        num_b, mode_b = int(b[:-1]), b[-1]
    except (ValueError, IndexError):
        return 6
    if not (
        1 <= num_a <= 12 and 1 <= num_b <= 12 and mode_a in ("A", "B") and mode_b in ("A", "B")
    ):
        return 6
    ring_diff = min((num_a - num_b) % 12, (num_b - num_a) % 12)
    mode_penalty = 0 if mode_a == mode_b else 1
    return ring_diff + mode_penalty


def compute_cluster_dna(analyzed_refs: Sequence[AnalyzedReference]) -> dict[str, Any]:
    """Aggregate weighted DSP reports & spectral vectors into a Cluster DNA dictionary."""
    if not analyzed_refs:
        raise ValueError("At least one analyzed reference track is required to compute Cluster DNA")

    raw_weights = [max(0.0, float(ref.weight)) for ref in analyzed_refs]
    weight_sum = sum(raw_weights)
    weights = (
        [w / weight_sum for w in raw_weights]
        if weight_sum > 0.0
        else [1.0 / float(len(analyzed_refs))] * len(analyzed_refs)
    )

    # Anchor BPM from the highest-weight reference to fold half/double-time outliers
    anchor_idx = int(np.argmax(weights))
    anchor_bpm = float(analyzed_refs[anchor_idx].dsp_report.bpm)
    folded_bpms = [_fold_bpm_to_anchor(ref.dsp_report.bpm, anchor_bpm) for ref in analyzed_refs]
    target_bpm = round(
        sum(w * bpm for w, bpm in zip(weights, folded_bpms, strict=True)),
        2,
    )

    # Highest combined weight Camelot key (tie-break by highest single-track weight)
    key_weights: dict[str, float] = {}
    key_musical_map: dict[str, str] = {}
    key_max_single: dict[str, float] = {}
    for w, ref in zip(weights, analyzed_refs, strict=True):
        code = ref.dsp_report.key_camelot
        key_weights[code] = key_weights.get(code, 0.0) + w
        key_musical_map.setdefault(code, ref.dsp_report.key_musical)
        key_max_single[code] = max(key_max_single.get(code, 0.0), w)

    target_key_camelot = max(
        key_weights,
        key=lambda code: (round(key_weights[code], 6), round(key_max_single[code], 6)),
    )
    target_key_musical = key_musical_map[target_key_camelot]

    target_swing_ratio = round(
        sum(
            w * ref.dsp_report.swing_ratio_pct
            for w, ref in zip(weights, analyzed_refs, strict=True)
        ),
        2,
    )
    target_lufs = round(
        sum(
            w * ref.dsp_report.integrated_lufs
            for w, ref in zip(weights, analyzed_refs, strict=True)
        ),
        2,
    )
    target_crest_factor_db = round(
        sum(
            w * ref.dsp_report.crest_factor_db
            for w, ref in zip(weights, analyzed_refs, strict=True)
        ),
        2,
    )
    target_sub_mono_120hz = round(
        sum(
            w * ref.dsp_report.sub_mono_correlation_120hz
            for w, ref in zip(weights, analyzed_refs, strict=True)
        ),
        4,
    )

    spectral_accum = np.zeros(3, dtype=np.float64)
    for w, ref in zip(weights, analyzed_refs, strict=True):
        spectral_accum += w * np.asarray(ref.spectral_band_profile, dtype=np.float64)
    spec_norm = float(np.linalg.norm(spectral_accum))
    if spec_norm > 1e-12:
        spectral_unit = spectral_accum / spec_norm
    else:
        spectral_unit = np.full(3, 1.0 / math.sqrt(3.0), dtype=np.float64)

    return {
        "target_bpm": target_bpm,
        "target_key_camelot": target_key_camelot,
        "target_key_musical": target_key_musical,
        "target_swing_ratio": target_swing_ratio,
        "target_lufs": target_lufs,
        "target_crest_factor_db": target_crest_factor_db,
        "target_sub_mono_120hz": target_sub_mono_120hz,
        "spectral_band_profile": [
            round(float(spectral_unit[0]), 6),
            round(float(spectral_unit[1]), 6),
            round(float(spectral_unit[2]), 6),
        ],
    }


SCAPS_REQUIRED_BLOCKS: tuple[str, ...] = (
    "[GLOBAL_METADATA]",
    "[VOCAL_DETAILS]",
    "[SECTION_ARRANGEMENT_EVOLUTION]",
)


def format_scaps_blueprint(
    *,
    global_metadata: str,
    vocal_details: str,
    section_arrangement_evolution: str,
) -> str:
    """Format a 3-block SCAPs structured caption for ACE-Step 1.5 XL Turbo structure control."""
    return (
        f"[GLOBAL_METADATA] {' '.join(global_metadata.split())}\n"
        f"[VOCAL_DETAILS] {' '.join(vocal_details.split())}\n"
        f"[SECTION_ARRANGEMENT_EVOLUTION] {' '.join(section_arrangement_evolution.split())}"
    )


def build_deterministic_cluster_blueprint(
    cluster_dna: Mapping[str, Any],
    references: Sequence[Mapping[str, Any]],
    *,
    target_genre: str = "uk_garage",
) -> str:
    """Synthesize a deterministic, copyright-clean 3-block SCAPs Cluster Production Blueprint."""
    bpm = float(cluster_dna.get("target_bpm", 132.0))
    key_camelot = str(cluster_dna.get("target_key_camelot", "8A"))
    key_musical = str(cluster_dna.get("target_key_musical") or key_camelot)
    swing = float(cluster_dna.get("target_swing_ratio", 58.0))
    lufs = float(cluster_dna.get("target_lufs", -8.9))
    crest = float(cluster_dna.get("target_crest_factor_db", 7.5))
    sub_mono = float(cluster_dna.get("target_sub_mono_120hz", 0.96))
    profile = list(cluster_dna.get("spectral_band_profile", [0.58, 0.58, 0.58]))
    low_s, mid_s, high_s = (
        float(profile[0]) if len(profile) > 0 else 0.58,
        float(profile[1]) if len(profile) > 1 else 0.58,
        float(profile[2]) if len(profile) > 2 else 0.58,
    )

    if swing >= 58.0:
        groove_desc = "bouncy 4x4 swung UKG club pocket with pronounced offbeat hat lift"
    elif swing >= 53.5:
        groove_desc = "tight micro-swung 4x4 club drive balancing skippy tops and punchy kick"
    else:
        groove_desc = "locked straight-grid rolling club propulsion"

    if crest >= 8.5:
        transient_desc = "snappy, open drum transients with generous punch and headroom"
    elif crest >= 6.8:
        transient_desc = "controlled, club-glued kick/snare snap with firm bus compression"
    else:
        transient_desc = "dense, saturated peak-hour drum wall with tight transient clipping"

    if low_s >= mid_s and low_s >= high_s:
        tonal_desc = "sub-forward low-end weight anchored by warm mono bass pressure"
    elif high_s >= mid_s:
        tonal_desc = "crisp, air-rich upper percussion sheen over focused low-mid punch"
    else:
        tonal_desc = "present midrange harmonic drive with balanced sub foundation and clean tops"

    genre_label = target_genre.replace("_", " ")
    ref_summary = ", ".join(
        f"{r.get('filename', 'ref')} ({round(float(r.get('weight', 0.0)) * 100.0)}%)"
        for r in references[:MAX_CLUSTER_REFERENCES]
    )
    global_block = (
        f"Original {genre_label} club palette informed by {len(references)} weighted reference(s) "
        f"[{ref_summary}]: target {bpm:.1f} BPM in {key_musical} ({key_camelot}) with {swing:.1f}% "
        f"swing ({groove_desc}); {transient_desc}; {tonal_desc}; mono sub correlation "
        f"{sub_mono:.2f} below 120 Hz; {lufs:.1f} LUFS club energy (crest ~{crest:.1f} dB)."
    )
    vocal_block = (
        "Clean rhythmic vocal chops or dry foreground acapella pockets carved cleanly above "
        "220 Hz with zero reverb wash or ghost bleed into instrumental sub/drum lanes."
    )
    arrangement_block = (
        "16-bar DJ-friendly rhythmic intro -> tight 8-bar tension build -> high-impact Drop 1 "
        "with locked mono sub & skippy percussion -> stripped 16-bar mid-track breakdown -> "
        "elevated Drop 2 switch-up -> clean 16-bar mix-out outro. "
        "Compose strictly original melodies, chords, and phrasing without copying reference motifs."
    )
    return format_scaps_blueprint(
        global_metadata=global_block,
        vocal_details=vocal_block,
        section_arrangement_evolution=arrangement_block,
    )


def generate_cluster_blueprint(
    cluster_dna: Mapping[str, Any],
    references: Sequence[Mapping[str, Any]],
    *,
    target_genre: str = "uk_garage",
    is_private_unreleased: bool = True,
    env: Mapping[str, str] | None = None,
    gemini_client: Any = None,
) -> tuple[str, str]:
    """Synthesize a copyright-clean 3-block SCAPs Cluster Production Blueprint ($0 extra GPU).

    Returns `(blueprint_text, blueprint_source)` where `blueprint_source` is
    `"gemini_3_5_flash_lite"` or `"deterministic_dsp_fallback"`.
    """
    fallback = build_deterministic_cluster_blueprint(
        cluster_dna,
        references,
        target_genre=target_genre,
    )
    if is_private_unreleased:
        return fallback, "deterministic_dsp_fallback"

    client = gemini_client
    model = resolve_gemini_audio_critic_model(env) or DEFAULT_CLUSTER_BLUEPRINT_MODEL
    if client is None:
        try:
            api_key = resolve_gemini_api_key(env)
        except Exception:
            return fallback, "deterministic_dsp_fallback"
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
        except Exception:
            return fallback, "deterministic_dsp_fallback"

    ref_lines = [
        f"- {r.get('filename', 'ref')}: weight={float(r.get('weight', 0.0)) * 100.0:.1f}%, "
        f"bpm={r.get('bpm', '?')}, key={r.get('key_camelot', '?')}, "
        f"swing={r.get('swing_ratio_pct', '?')}%, lufs={r.get('integrated_lufs', '?')}"
        for r in references
    ]
    prompt = (
        "You are a club mastering & sound-design director. Emit a concise 3-block SCAPs "
        "structured caption for ACE-Step 1.5 XL Turbo using these EXACT section headers:\n"
        "[GLOBAL_METADATA] <BPM, key, genre, drum transient texture, bass timbre, mix character>\n"
        "[VOCAL_DETAILS] <vocal placement, dryness, chop style, zero-bleed treatment>\n"
        "[SECTION_ARRANGEMENT_EVOLUTION] <16-bar intro -> Drop 1 -> breakdown -> Drop 2 -> outro>\n"
        f"Target genre: {target_genre.replace('_', ' ')}.\n"
        "STRICT COPYRIGHT RULE: Do NOT copy, quote, or imitate any specific melodies, chord "
        "progressions, vocal hooks, or lyrics from the references — describe only general "
        "acoustic texture, rhythmic feel, tonal balance, and mix engineering traits.\n"
        f"Weighted Cluster DNA: {json.dumps(dict(cluster_dna))}\n"
        "References:\n" + "\n".join(ref_lines)
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=[prompt],
        )
        raw_text = str(getattr(response, "text", "") or "").strip()
        if raw_text:
            if all(tag in raw_text for tag in SCAPS_REQUIRED_BLOCKS):
                return raw_text, "gemini_3_5_flash_lite"
            # Wrap concise freeform Gemini output into guaranteed 3-block SCAPs structure
            return (
                format_scaps_blueprint(
                    global_metadata=" ".join(raw_text.split()),
                    vocal_details=(
                        "Dry, phase-clean vocal foreground or rhythmic chops without ghost bleed."
                    ),
                    section_arrangement_evolution=(
                        "16-bar DJ intro -> Drop 1 groove lock -> 16-bar tension breakdown -> "
                        "Drop 2 peak switch-up -> clean 16-bar club outro."
                    ),
                ),
                "gemini_3_5_flash_lite",
            )
    except Exception:
        pass
    return fallback, "deterministic_dsp_fallback"


def _decode_reference_to_48k_wav(source_path: Path, output_wav: Path) -> Path:
    """Decode any audio reference (`.wav`/`.mp3`/`.aiff`/`.flac`/`.m4a`) to 48 kHz 24-bit WAV."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(source_path),
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s24le",
                str(output_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode == 0 and output_wav.is_file():
            return output_wav

    stereo, sr = load_stereo_audio(source_path)
    sf.write(str(output_wav), stereo, sr, subtype="PCM_24", format="WAV")
    return output_wav


def _resolve_drive_reference_entry(
    spec: ReferenceTrackSpec,
    *,
    drive_client: GoogleDriveBYOSClient,
    cached_ref_entries: list[Any] | None,
    cached_input_entries: list[Any] | None,
) -> tuple[str, str, list[Any] | None, list[Any] | None]:
    """Resolve `(drive_file_id, resolved_filename)` from ID, `/References`, or `/Input`."""
    if spec.drive_file_id:
        return spec.drive_file_id, spec.filename, cached_ref_entries, cached_input_entries

    target_lower = spec.filename.strip().lower()
    if cached_ref_entries is None:
        try:
            cached_ref_entries = drive_client.list_reference_tracks(create_if_missing=True)
        except Exception:
            cached_ref_entries = []

    for entry in cached_ref_entries:
        if entry.name.strip().lower() == target_lower:
            return entry.file_id, entry.name, cached_ref_entries, cached_input_entries

    if cached_input_entries is None:
        try:
            cached_input_entries = drive_client.list_input_tracks()
        except Exception:
            cached_input_entries = []

    for entry in cached_input_entries:
        if entry.name.strip().lower() == target_lower:
            return entry.file_id, entry.name, cached_ref_entries, cached_input_entries

    raise FileNotFoundError(
        f"Reference track '{spec.filename}' not found in Google Drive "
        "Audio-swarm/References or Audio-swarm/Input"
    )


def analyze_sound_cluster(
    specs: Sequence[ReferenceTrackSpec | Mapping[str, Any]],
    *,
    workspace: ScratchWorkspace | None = None,
    work_dir: Path | None = None,
    drive_client: GoogleDriveBYOSClient | None = None,
    rights_attestation_confirmed: bool = True,
    target_genre: str = "uk_garage",
    is_private_unreleased: bool = True,
    env: Mapping[str, str] | None = None,
    gemini_client: Any = None,
) -> SoundClusterAnalysis:
    """Download/decode up to 5 reference tracks, compute Cluster DNA, and build blueprint."""
    normalized_specs = normalize_cluster_weights(specs, max_tracks=MAX_CLUSTER_REFERENCES)
    if not normalized_specs:
        raise ValueError("Sound Cluster requires at least one valid reference track")

    if workspace is not None:
        cluster_dir = workspace.root / "cluster"
        cluster_dir.mkdir(parents=True, exist_ok=True)
    elif work_dir is not None:
        cluster_dir = work_dir
        cluster_dir.mkdir(parents=True, exist_ok=True)
    else:
        raise ValueError("Either workspace or work_dir must be provided to analyze_sound_cluster")

    cached_ref_entries: list[Any] | None = None
    cached_input_entries: list[Any] | None = None
    analyzed_refs: list[AnalyzedReference] = []
    ref_summaries: list[dict[str, Any]] = []
    bytes_downloaded = 0

    for idx, spec in enumerate(normalized_specs):
        resolved_file_id = spec.drive_file_id
        resolved_name = spec.filename

        if spec.local_path is not None and spec.local_path.is_file():
            raw_path = spec.local_path
        elif drive_client is not None:
            (
                resolved_file_id,
                resolved_name,
                cached_ref_entries,
                cached_input_entries,
            ) = _resolve_drive_reference_entry(
                spec,
                drive_client=drive_client,
                cached_ref_entries=cached_ref_entries,
                cached_input_entries=cached_input_entries,
            )
            dest_raw = cluster_dir / f"ref_{idx}_{Path(resolved_name).name}"
            raw_path, _sha = drive_client.download_track(
                resolved_file_id,
                dest_raw,
                rights_attestation_confirmed=rights_attestation_confirmed,
            )
            if raw_path.is_file():
                bytes_downloaded += int(raw_path.stat().st_size)
        else:
            candidate = Path(spec.filename)
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"Reference track '{spec.filename}' cannot be loaded "
                    "without drive_client or local_path"
                )
            raw_path = candidate

        decoded_wav = _decode_reference_to_48k_wav(
            raw_path,
            cluster_dir / f"ref_{idx}_{Path(resolved_name).stem}_48k.wav",
        )
        dsp_report = analyze_track(decoded_wav)
        spectral_profile = compute_spectral_band_profile(decoded_wav)

        analyzed_refs.append(
            AnalyzedReference(
                filename=resolved_name,
                drive_file_id=resolved_file_id,
                weight=spec.weight,
                wav_path=decoded_wav,
                dsp_report=dsp_report,
                spectral_band_profile=spectral_profile,
            )
        )
        ref_summaries.append(
            {
                "filename": resolved_name,
                "drive_file_id": resolved_file_id,
                "weight": round(float(spec.weight), 4),
                "bpm": round(float(dsp_report.bpm), 2),
                "key_camelot": dsp_report.key_camelot,
                "key_musical": dsp_report.key_musical,
                "swing_ratio_pct": round(float(dsp_report.swing_ratio_pct), 2),
                "integrated_lufs": round(float(dsp_report.integrated_lufs), 2),
            }
        )

    cluster_dna = compute_cluster_dna(analyzed_refs)
    blueprint, blueprint_source = generate_cluster_blueprint(
        cluster_dna,
        ref_summaries,
        target_genre=target_genre,
        is_private_unreleased=is_private_unreleased,
        env=env,
        gemini_client=gemini_client,
    )

    return SoundClusterAnalysis(
        references=ref_summaries,
        cluster_dna=cluster_dna,
        blueprint=blueprint,
        blueprint_source=blueprint_source,
        reference_wavs=[ref.wav_path for ref in analyzed_refs],
        normalized_weights=[ref.weight for ref in analyzed_refs],
        bytes_downloaded=bytes_downloaded,
    )


def _blend_matchered_dry_wet(
    target_wav: Path,
    matched_wav: Path,
    *,
    dry_wet_blend: float,
) -> bool:
    """RMS-match and blend `(1 - blend) * target + blend * matched` in place on `matched_wav`."""
    blend = max(0.0, min(1.0, float(dry_wet_blend)))
    if blend >= 0.999:
        return True
    if blend <= 0.001:
        shutil.copy2(target_wav, matched_wav)
        return True
    dry, dry_sr = load_stereo_audio(target_wav)
    wet, wet_sr = load_stereo_audio(matched_wav)
    if dry.size == 0 or wet.size == 0 or dry_sr != wet_sr:
        return True
    n = min(dry.shape[0], wet.shape[0])
    dry_seg = dry[:n]
    wet_seg = wet[:n]
    dry_rms = float(np.sqrt(np.mean(np.square(dry_seg))) + 1e-12)
    wet_rms = float(np.sqrt(np.mean(np.square(wet_seg))) + 1e-12)
    wet_aligned = wet_seg * (dry_rms / wet_rms) if wet_rms > 1e-9 and dry_rms > 1e-9 else wet_seg
    mixed = (1.0 - blend) * dry_seg + blend * wet_aligned
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    ceiling = 10.0 ** (-0.8 / 20.0)
    if peak > ceiling and peak > 1e-12:
        mixed = mixed * (ceiling / peak)
    sf.write(str(matched_wav), mixed, dry_sr, subtype="PCM_24", format="WAV")
    return True


def apply_cluster_matchering(
    target_wav: Path,
    ref_wavs: Sequence[Path],
    weights: Sequence[float],
    output_wav: Path,
    *,
    dry_wet_blend: float = 1.0,
    min_ref_lufs: float = -13.0,
    matchering_module: Any = None,
) -> MatcheringResult:
    """Apply Matchering 2.0 weighted EQ/RMS/stereo matching before `club_midside_master`.

    Uses a guarded `import matchering as mg` so environments without `matchering` fall back
    cleanly while preserving `target_wav`. Supports both multi-reference `mg.process(...,
    reference=[...], reference_weights_levels=..., reference_weights_frequencies=...)` and
    standard PyPI `matchering==2.0.6` (weighted blend across per-reference passes inside a
    `try/finally`-cleaned temp directory). Filters quiet rip references (`< min_ref_lufs`)
    whenever at least one louder commercial master reference is available, and supports an
    RMS-matched `dry_wet_blend` (`0.0..1.0`) to preserve humanized drum punch.
    """
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    blend = max(0.0, min(1.0, float(dry_wet_blend)))
    valid_pairs = [
        (Path(p), float(w))
        for p, w in zip(ref_wavs, weights, strict=False)
        if Path(p).is_file() and math.isfinite(float(w)) and float(w) > 0.0
    ]
    if not valid_pairs:
        shutil.copy2(target_wav, output_wav)
        return MatcheringResult(
            applied=False,
            output_path=output_wav,
            mode="skipped_no_refs",
            note="Matchering 2.0 skipped (no readable reference WAVs).",
        )

    # Filter out quiet YouTube rips (< -13.0 LUFS) whenever at least one clean master exists
    quiet_filtered_count = 0
    if len(valid_pairs) > 1:
        loud_pairs: list[tuple[Path, float]] = []
        for ref_p, ref_w in valid_pairs:
            try:
                ref_dsp = analyze_track(ref_p)
                if float(ref_dsp.integrated_lufs) >= float(min_ref_lufs):
                    loud_pairs.append((ref_p, ref_w))
            except Exception:
                loud_pairs.append((ref_p, ref_w))
        if loud_pairs and len(loud_pairs) < len(valid_pairs):
            quiet_filtered_count = len(valid_pairs) - len(loud_pairs)
            valid_pairs = loud_pairs

    weight_sum = sum(w for _, w in valid_pairs)
    norm_refs = [p for p, _ in valid_pairs]
    norm_weights = [w / weight_sum for _, w in valid_pairs]
    blend_suffix = f" (dry/wet={round(blend * 100)}%)" if blend < 0.999 else ""
    rip_suffix = (
        f" [filtered {quiet_filtered_count} quiet ref(s) < {min_ref_lufs:.0f} LUFS]"
        if quiet_filtered_count > 0
        else ""
    )

    mg: Any = matchering_module
    if mg is None:
        try:
            mg = importlib.import_module("matchering")
        except ImportError:
            shutil.copy2(target_wav, output_wav)
            return MatcheringResult(
                applied=False,
                output_path=output_wav,
                mode="unavailable_fallback",
                note=(
                    "Matchering 2.0 package unavailable; continued directly to club_midside_master."
                ),
            )

    tmp_dir = Path(tempfile.mkdtemp(prefix="audio-swarm-matchering-"))
    try:
        process_fn = mg.process
        sig = inspect.signature(process_fn)
        params = sig.parameters
        supports_multi_weights = "reference_weights_levels" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

        if supports_multi_weights:
            process_fn(
                target=str(target_wav),
                reference=[str(p) for p in norm_refs],
                reference_weights_levels=norm_weights,
                reference_weights_frequencies=norm_weights,
                results=[mg.pcm24(str(output_wav))],
            )
            if output_wav.is_file() and output_wav.stat().st_size > 0:
                if blend < 0.999:
                    _blend_matchered_dry_wet(target_wav, output_wav, dry_wet_blend=blend)
                return MatcheringResult(
                    applied=True,
                    output_path=output_wav,
                    mode="matchering_2_0_weighted_native",
                    note=(
                        "Applied Matchering 2.0 weighted acoustic match across "
                        f"{len(norm_refs)} ref(s){blend_suffix}{rip_suffix}."
                    ),
                )

        # Standard PyPI matchering 2.0.6 single-reference API: process each ref at target SR
        # and blend with normalized cluster weights in float64 before club_midside_master.
        _, target_sr = load_stereo_audio(target_wav)
        mg_config_cls = getattr(mg, "Config", None)
        mg_config = (
            mg_config_cls(
                internal_sample_rate=target_sr,
                allow_equality=True,
                temp_folder=str(tmp_dir),
            )
            if callable(mg_config_cls)
            else None
        )

        if len(norm_refs) == 1:
            call_kwargs: dict[str, Any] = {
                "target": str(target_wav),
                "reference": str(norm_refs[0]),
                "results": [mg.pcm24(str(output_wav))],
            }
            if mg_config is not None:
                call_kwargs["config"] = mg_config
            process_fn(**call_kwargs)
            if output_wav.is_file() and output_wav.stat().st_size > 0:
                if blend < 0.999:
                    _blend_matchered_dry_wet(target_wav, output_wav, dry_wet_blend=blend)
                return MatcheringResult(
                    applied=True,
                    output_path=output_wav,
                    mode="matchering_2_0_single",
                    note=(
                        f"Applied Matchering 2.0 acoustic match against '{norm_refs[0].name}'"
                        f"{blend_suffix}{rip_suffix}."
                    ),
                )
        else:
            blended: np.ndarray | None = None
            out_sr = target_sr
            for idx, (ref_path, weight) in enumerate(zip(norm_refs, norm_weights, strict=True)):
                part_wav = tmp_dir / f"matched_ref_{idx}.wav"
                call_kwargs = {
                    "target": str(target_wav),
                    "reference": str(ref_path),
                    "results": [mg.pcm24(str(part_wav))],
                }
                if mg_config is not None:
                    call_kwargs["config"] = mg_config
                process_fn(**call_kwargs)
                part_stereo, part_sr = load_stereo_audio(part_wav)
                out_sr = part_sr
                if blended is None:
                    blended = weight * part_stereo
                else:
                    min_len = min(blended.shape[0], part_stereo.shape[0])
                    blended = blended[:min_len] + weight * part_stereo[:min_len]

            if blended is not None and blended.shape[0] > 0:
                peak = float(np.max(np.abs(blended)))
                ceiling = 10.0 ** (-1.0 / 20.0)
                if peak > ceiling and peak > 1e-12:
                    blended = blended * (ceiling / peak)
                sf.write(str(output_wav), blended, out_sr, subtype="PCM_24", format="WAV")
                if blend < 0.999:
                    _blend_matchered_dry_wet(target_wav, output_wav, dry_wet_blend=blend)
                return MatcheringResult(
                    applied=True,
                    output_path=output_wav,
                    mode="matchering_2_0_weighted_blend",
                    note=(
                        f"Applied Matchering 2.0 weighted EQ & dynamics match across "
                        f"{len(norm_refs)} reference tracks{blend_suffix}{rip_suffix}."
                    ),
                )

        shutil.copy2(target_wav, output_wav)
        return MatcheringResult(
            applied=False,
            output_path=output_wav,
            mode="empty_output_fallback",
            note="Matchering 2.0 produced no output; fell back to original track.",
        )
    except Exception as exc:
        shutil.copy2(target_wav, output_wav)
        return MatcheringResult(
            applied=False,
            output_path=output_wav,
            mode="error_fallback",
            note=(
                f"Matchering 2.0 fallback ({type(exc).__name__}); continued to club_midside_master."
            ),
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def score_cluster_match(
    cluster_dna: Mapping[str, Any],
    output_dsp: DSPAnalysisReport | Mapping[str, Any],
    *,
    output_spectral_profile: Sequence[float] | None = None,
    output_audio_path: Path | None = None,
) -> float:
    """Compute a deterministic 0.0-1.0 similarity score between master output and Cluster DNA.

    Compares BPM (half/double-time aware), Camelot harmonic distance, swing ratio, integrated
    LUFS loudness, and low/mid/high spectral balance (cosine similarity).
    """
    if isinstance(output_dsp, DSPAnalysisReport):
        out_bpm = float(output_dsp.bpm)
        out_key = output_dsp.key_camelot
        out_swing = float(output_dsp.swing_ratio_pct)
        out_lufs = float(output_dsp.integrated_lufs)
    else:
        out_bpm = float(output_dsp.get("bpm", 128.0))
        out_key = str(output_dsp.get("key_camelot", "8A"))
        out_swing = float(output_dsp.get("swing_ratio_pct", 50.0))
        out_lufs = float(output_dsp.get("integrated_lufs", -9.0))

    target_bpm = float(cluster_dna.get("target_bpm", out_bpm))
    folded_out_bpm = _fold_bpm_to_anchor(out_bpm, target_bpm)
    bpm_sim = max(0.0, 1.0 - abs(folded_out_bpm - target_bpm) / 14.0)

    target_key = str(cluster_dna.get("target_key_camelot", out_key))
    key_dist = _camelot_distance(target_key, out_key)
    key_sim = max(0.0, 1.0 - (0.16 * float(key_dist)))

    target_swing = float(cluster_dna.get("target_swing_ratio", out_swing))
    swing_sim = max(0.0, 1.0 - abs(out_swing - target_swing) / 15.0)

    target_lufs = float(cluster_dna.get("target_lufs", out_lufs))
    lufs_sim = max(0.0, 1.0 - abs(out_lufs - target_lufs) / 8.0)

    target_spec_raw = cluster_dna.get("spectral_band_profile")
    out_spec: Sequence[float] | None = output_spectral_profile
    if out_spec is None and output_audio_path is not None and output_audio_path.is_file():
        out_spec = compute_spectral_band_profile(output_audio_path)

    if (
        isinstance(target_spec_raw, Sequence)
        and len(target_spec_raw) == 3
        and out_spec is not None
        and len(out_spec) == 3
    ):
        a = np.asarray(target_spec_raw, dtype=np.float64)
        b = np.asarray(out_spec, dtype=np.float64)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        spectral_sim = max(0.0, min(1.0, float(np.dot(a, b) / denom))) if denom > 1e-12 else 0.5
        score = (
            0.25 * bpm_sim
            + 0.20 * key_sim
            + 0.15 * swing_sim
            + 0.15 * lufs_sim
            + 0.25 * spectral_sim
        )
    else:
        score = 0.34 * bpm_sim + 0.26 * key_sim + 0.20 * swing_sim + 0.20 * lufs_sim

    return round(max(0.0, min(1.0, float(score))), 4)
