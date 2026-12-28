"""Drive Vault Sonic Cluster Auto-Indexer & Personal ACE-Step 1.5 LoRA Dataset Builder.

Pure Python + NumPy (zero scikit-learn / zero extra dependencies):
1. Analyzes local/vault audio folders via `mcp_dsp_analyzer` + spectral band profiles.
2. Runs deterministic cosine K-Means++ clustering with automatic outlier pruning
   (`cosine_sim < outlier_cosine_threshold`) so off-style mixes never pollute clusters.
3. Emits SoundPalette-compatible top-5 weighted reference specs AND exports clean
   48 kHz 24-bit stereo SCAPs-captioned ACE-Step 1.5 LoRA dataset bundles
   (`metadata.jsonl` + `dataset_summary.json`) with RMS silence gating.

CLI:
    python -m packages.orchestrator.dataset_clusterer cluster --dir ./refs --out clusters.json
    python -m packages.orchestrator.dataset_clusterer export-lora --dir ./refs --out ./bundle \
        --style-name dark_ukg_signature --genre uk_garage
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.mcp_dsp_analyzer import analyze_track, load_stereo_audio
from packages.orchestrator.cluster_analyzer import (
    compute_spectral_band_profile,
    format_scaps_blueprint,
)
from packages.orchestrator.taste_learner import (
    LORA_MIN_KEPT_TRACKS,
    dsp_signature_to_vector,
    extract_dsp_signature,
)

AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".mp3", ".aiff", ".aif", ".flac", ".m4a"})
DEFAULT_OUTLIER_COSINE_THRESHOLD = 0.72
MIN_LORA_SEGMENTS = 18
TARGET_LORA_SAMPLE_RATE = 48000


@dataclass(frozen=True)
class VaultTrackDNA:
    """Extracted DSP DNA & unit-normalized 8-D acoustic feature vector for one vault track."""

    path: Path
    filename: str
    bpm: float
    key_camelot: str
    key_musical: str
    swing_ratio_pct: float
    integrated_lufs: float
    crest_factor_db: float
    sub_mono_corr: float
    spectral_profile: tuple[float, float, float]
    dsp_signature: dict[str, float]
    vector: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "filename": self.filename,
            "bpm": round(self.bpm, 2),
            "key_camelot": self.key_camelot,
            "key_musical": self.key_musical,
            "swing_ratio_pct": round(self.swing_ratio_pct, 2),
            "integrated_lufs": round(self.integrated_lufs, 2),
            "crest_factor_db": round(self.crest_factor_db, 2),
            "sub_mono_corr": round(self.sub_mono_corr, 4),
            "spectral_profile": [round(float(v), 5) for v in self.spectral_profile],
            "vector": [round(float(v), 6) for v in self.vector],
        }


@dataclass(frozen=True)
class SonicCluster:
    """Cohesive sonic cluster ready for 1-click Sound Palettes or personal LoRA training."""

    cluster_id: str
    label: str
    centroid: list[float]
    mean_bpm: float
    dominant_key_camelot: str
    mean_cohesion: float
    tracks: tuple[VaultTrackDNA, ...] = ()
    similarities: tuple[float, ...] = ()

    def to_palette_references(self, max_refs: int = 5) -> list[dict[str, Any]]:
        """Return top-N SoundPalette-compatible weighted reference specs."""
        ranked = sorted(
            zip(self.tracks, self.similarities, strict=True),
            key=lambda item: (-item[1], item[0].filename.lower()),
        )[: max(1, int(max_refs))]
        raw_weights = [max(0.05, float(sim)) for _, sim in ranked]
        total = sum(raw_weights) or 1.0
        out: list[dict[str, Any]] = []
        for (trk, sim), rw in zip(ranked, raw_weights, strict=True):
            out.append(
                {
                    "filename": trk.filename,
                    "local_path": str(trk.path),
                    "weight": round(rw / total, 4),
                    "cohesion_sim": round(float(sim), 4),
                    "bpm": round(trk.bpm, 2),
                    "key_camelot": trk.key_camelot,
                }
            )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "label": self.label,
            "track_count": len(self.tracks),
            "mean_bpm": round(self.mean_bpm, 2),
            "dominant_key_camelot": self.dominant_key_camelot,
            "mean_cohesion": round(self.mean_cohesion, 4),
            "lora_candidate": len(self.tracks) >= LORA_MIN_KEPT_TRACKS,
            "centroid": [round(float(v), 6) for v in self.centroid],
            "palette_references": self.to_palette_references(),
            "tracks": [t.filename for t in self.tracks],
        }


@dataclass(frozen=True)
class VaultClusteringResult:
    """Full output of cosine K-Means++ clustering + outlier pruning across a track vault."""

    clusters: tuple[SonicCluster, ...]
    pruned_outliers: tuple[VaultTrackDNA, ...] = ()
    outlier_cosine_threshold: float = DEFAULT_OUTLIER_COSINE_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "cluster_count": len(self.clusters),
            "pruned_outlier_count": len(self.pruned_outliers),
            "outlier_cosine_threshold": self.outlier_cosine_threshold,
            "clusters": [c.to_dict() for c in self.clusters],
            "pruned_outliers": [o.filename for o in self.pruned_outliers],
        }


@dataclass(frozen=True)
class LoRABundleManifest:
    """Exported SCAPs-captioned 48 kHz ACE-Step 1.5 LoRA dataset bundle manifest."""

    style_name: str
    target_genre: str
    output_dir: Path
    metadata_jsonl_path: Path
    summary_json_path: Path
    clean_track_count: int
    segment_count: int
    rejected_silent_segments: int
    lora_ready: bool
    license_tier: str = "USER_OWNED_COMMERCIAL_SAFE"
    tracks_used: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "style_name": self.style_name,
            "target_genre": self.target_genre,
            "output_dir": str(self.output_dir),
            "metadata_jsonl_path": str(self.metadata_jsonl_path),
            "summary_json_path": str(self.summary_json_path),
            "clean_track_count": self.clean_track_count,
            "segment_count": self.segment_count,
            "rejected_silent_segments": self.rejected_silent_segments,
            "lora_ready": bool(self.lora_ready),
            "license_tier": self.license_tier,
            "tracks_used": list(self.tracks_used),
        }


def analyze_vault_tracks(audio_paths: Sequence[Path]) -> list[VaultTrackDNA]:
    """Extract DSP DNA + unit-normalized 8-D vectors for readable audio files."""
    analyzed: list[VaultTrackDNA] = []
    for raw_path in audio_paths:
        path = Path(raw_path)
        if not path.is_file():
            continue
        report = analyze_track(path)
        spec_vec = compute_spectral_band_profile(path)
        sig = extract_dsp_signature(report, spectral_profile=spec_vec)
        vec = dsp_signature_to_vector(sig)
        if not vec:
            continue
        analyzed.append(
            VaultTrackDNA(
                path=path,
                filename=path.name,
                bpm=float(report.bpm),
                key_camelot=str(report.key_camelot),
                key_musical=str(report.key_musical),
                swing_ratio_pct=float(report.swing_ratio_pct),
                integrated_lufs=float(report.integrated_lufs),
                crest_factor_db=float(report.crest_factor_db),
                sub_mono_corr=float(report.sub_mono_correlation_120hz),
                spectral_profile=spec_vec,
                dsp_signature=sig,
                vector=vec,
            )
        )
    return analyzed


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.asarray(mat / safe, dtype=np.float64)


def _kmeans_plus_plus_cosine(
    vectors: np.ndarray,
    k: int,
    *,
    seed: int = 42,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic cosine K-Means++ returning `(labels, unit_centroids)`."""
    n = vectors.shape[0]
    k_eff = max(1, min(int(k), n))
    unit_vecs = _normalize_rows(vectors)
    rng = np.random.default_rng(int(seed))

    # Deterministic K-Means++ centroid seeding by max cosine distance
    chosen_indices: list[int] = [int(rng.integers(0, n))]
    while len(chosen_indices) < k_eff:
        cur_cents = unit_vecs[chosen_indices]
        sims = unit_vecs @ cur_cents.T
        max_sim = np.max(sims, axis=1)
        dists = np.maximum(0.0, 1.0 - max_sim)
        for idx in chosen_indices:
            dists[idx] = -1.0
        next_idx = int(np.argmax(dists))
        if next_idx in chosen_indices:
            break
        chosen_indices.append(next_idx)

    centroids = unit_vecs[chosen_indices].copy()
    labels = np.zeros(n, dtype=np.int64)

    for _ in range(max_iter):
        sims = unit_vecs @ centroids.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for c_idx in range(centroids.shape[0]):
            members = unit_vecs[labels == c_idx]
            if members.shape[0] > 0:
                mean_vec = members.mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-12:
                    centroids[c_idx] = mean_vec / norm

    return labels, centroids


def cluster_sonic_vault(
    tracks: Sequence[VaultTrackDNA],
    *,
    max_clusters: int = 4,
    outlier_cosine_threshold: float = DEFAULT_OUTLIER_COSINE_THRESHOLD,
    target_genre: str = "uk_garage",
    seed: int = 42,
) -> VaultClusteringResult:
    """Cluster vault tracks with deterministic cosine K-Means++ and prune off-style outliers."""
    if not tracks:
        return VaultClusteringResult(
            clusters=(),
            pruned_outliers=(),
            outlier_cosine_threshold=outlier_cosine_threshold,
        )

    ordered_tracks = sorted(tracks, key=lambda t: t.filename.lower())
    mat = np.asarray([t.vector for t in ordered_tracks], dtype=np.float64)
    k = max(1, min(int(max_clusters), len(ordered_tracks)))
    labels, centroids = _kmeans_plus_plus_cosine(mat, k, seed=seed)

    clusters_out: list[SonicCluster] = []
    pruned: list[VaultTrackDNA] = []
    genre_slug = (target_genre or "uk_garage").strip().lower().replace(" ", "_")

    for c_idx in range(centroids.shape[0]):
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == c_idx]
        if not member_indices:
            continue
        centroid = centroids[c_idx]
        kept_pairs: list[tuple[VaultTrackDNA, float]] = []
        for idx in member_indices:
            trk = ordered_tracks[idx]
            sim = float(np.dot(mat[idx], centroid))
            if len(member_indices) > 1 and sim < float(outlier_cosine_threshold):
                pruned.append(trk)
            else:
                kept_pairs.append((trk, sim))

        if not kept_pairs:
            continue

        # Recompute tight centroid on kept members
        kept_mat = np.asarray([t.vector for t, _ in kept_pairs], dtype=np.float64)
        tight_mean = kept_mat.mean(axis=0)
        tight_norm = float(np.linalg.norm(tight_mean))
        tight_centroid = tight_mean / tight_norm if tight_norm > 1e-12 else centroid
        re_sims = [float(np.dot(t.vector, tight_centroid)) for t, _ in kept_pairs]

        # Re-prune if a single outlier dragged initial centroid (only for clusters of 3+)
        if len(kept_pairs) >= 3:
            final_pairs: list[tuple[VaultTrackDNA, float]] = []
            for (trk, _), sim in zip(kept_pairs, re_sims, strict=True):
                if sim < float(outlier_cosine_threshold):
                    pruned.append(trk)
                else:
                    final_pairs.append((trk, sim))
            if final_pairs:
                kept_pairs = final_pairs
                re_sims = [s for _, s in kept_pairs]

        kept_tracks = tuple(t for t, _ in kept_pairs)
        mean_bpm = float(np.mean([t.bpm for t in kept_tracks]))
        key_counts: dict[str, int] = {}
        for t in kept_tracks:
            key_counts[t.key_camelot] = key_counts.get(t.key_camelot, 0) + 1
        dom_key = max(key_counts, key=lambda code: (key_counts[code], code))
        mean_cohesion = float(np.mean(re_sims)) if re_sims else 1.0
        cluster_num = len(clusters_out) + 1
        label = f"{genre_slug}_{round(mean_bpm)}bpm_cluster_{cluster_num}"
        clusters_out.append(
            SonicCluster(
                cluster_id=f"sc-{cluster_num:02d}-{round(mean_bpm)}bpm",
                label=label,
                centroid=[round(float(x), 6) for x in tight_centroid],
                mean_bpm=round(mean_bpm, 2),
                dominant_key_camelot=dom_key,
                mean_cohesion=round(mean_cohesion, 4),
                tracks=kept_tracks,
                similarities=tuple(round(float(s), 4) for s in re_sims),
            )
        )

    clusters_out.sort(key=lambda c: (-len(c.tracks), -c.mean_cohesion, c.label))
    return VaultClusteringResult(
        clusters=tuple(clusters_out),
        pruned_outliers=tuple(pruned),
        outlier_cosine_threshold=float(outlier_cosine_threshold),
    )


def _resample_to_48k_linear(stereo: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == TARGET_LORA_SAMPLE_RATE or stereo.shape[0] < 2:
        return np.asarray(stereo, dtype=np.float32)
    ratio = float(TARGET_LORA_SAMPLE_RATE) / float(orig_sr)
    target_len = max(2, round(stereo.shape[0] * ratio))
    x_old = np.linspace(0.0, 1.0, stereo.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
    ch0 = np.interp(x_new, x_old, stereo[:, 0])
    ch1 = np.interp(x_new, x_old, stereo[:, 1])
    return np.column_stack([ch0, ch1]).astype(np.float32)


def export_acestep_lora_bundle(
    cluster: SonicCluster,
    output_dir: Path,
    *,
    style_name: str,
    target_genre: str = "uk_garage",
    segment_sec: float = 16.0,
    max_segments_per_track: int = 6,
    min_rms_db: float = -34.0,
) -> LoRABundleManifest:
    """Export 48 kHz 24-bit stereo SCAPs-captioned ACE-Step 1.5 LoRA bundle from a cluster."""
    out_root = Path(output_dir)
    seg_dir = out_root / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    clean_style = (style_name or cluster.label or "custom_club_style").strip()
    genre_slug = (target_genre or "uk_garage").strip().lower()
    genre_label = genre_slug.replace("_", " ")
    seg_samples = max(TARGET_LORA_SAMPLE_RATE, round(float(segment_sec) * TARGET_LORA_SAMPLE_RATE))
    min_chunk_samples = max(
        TARGET_LORA_SAMPLE_RATE, round(min(4.0, float(segment_sec)) * TARGET_LORA_SAMPLE_RATE)
    )
    target_peak_lin = 10.0 ** (-1.5 / 20.0)

    records: list[dict[str, Any]] = []
    tracks_used: list[str] = []
    rejected_silent = 0

    for t_idx, trk in enumerate(cluster.tracks):
        if not trk.path.is_file():
            continue
        stereo, sr = load_stereo_audio(trk.path)
        stereo_48k = _resample_to_48k_linear(stereo, int(sr))
        total_samples = stereo_48k.shape[0]
        if total_samples < min_chunk_samples:
            continue

        n_segs = max(1, total_samples // seg_samples)
        wrote_any_for_track = False
        for s_idx in range(min(n_segs, max(1, int(max_segments_per_track)))):
            start = s_idx * seg_samples
            chunk = stereo_48k[start : start + seg_samples]
            if chunk.shape[0] < min_chunk_samples:
                continue
            rms_lin = float(np.sqrt(np.mean(np.square(chunk.astype(np.float64)))))
            rms_db = 20.0 * math.log10(max(rms_lin, 1e-9))
            if rms_db < float(min_rms_db):
                rejected_silent += 1
                continue

            peak = float(np.max(np.abs(chunk)))
            if peak > 1e-6:
                chunk = (chunk / peak) * target_peak_lin

            seg_path = seg_dir / f"{t_idx:02d}_{s_idx:02d}_{trk.path.stem[:24]}.wav"
            sf.write(str(seg_path), chunk, TARGET_LORA_SAMPLE_RATE, subtype="PCM_24", format="WAV")
            caption = format_scaps_blueprint(
                global_metadata=(
                    f"{clean_style} {genre_label} club groove, {trk.bpm:.1f} BPM, "
                    f"{trk.key_musical} ({trk.key_camelot}), {trk.swing_ratio_pct:.1f}% swing, "
                    f"mono sub <120 Hz ({trk.sub_mono_corr:.2f}), "
                    f"crest {trk.crest_factor_db:.1f} dB"
                ),
                vocal_details=(
                    "Dry, phase-clean foreground vocal chops or instrumental "
                    "groove with zero bleed."
                ),
                section_arrangement_evolution=(
                    "Tight DJ-ready rhythmic section with locked sub-bass "
                    "and crisp transient energy."
                ),
            )
            records.append(
                {
                    "audio_path": str(seg_path),
                    "relative_audio_path": f"segments/{seg_path.name}",
                    "source_filename": trk.filename,
                    "bpm": round(trk.bpm, 2),
                    "key_camelot": trk.key_camelot,
                    "key": trk.key_musical,
                    "swing_ratio_pct": round(trk.swing_ratio_pct, 2),
                    "genre": genre_slug,
                    "style_name": clean_style,
                    "rms_db": round(rms_db, 2),
                    "caption": caption,
                }
            )
            wrote_any_for_track = True

        if wrote_any_for_track:
            tracks_used.append(trk.filename)

    metadata_path = out_root / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    lora_ready = len(tracks_used) >= LORA_MIN_KEPT_TRACKS and len(records) >= MIN_LORA_SEGMENTS
    summary_path = out_root / "dataset_summary.json"
    manifest = LoRABundleManifest(
        style_name=clean_style,
        target_genre=genre_slug,
        output_dir=out_root,
        metadata_jsonl_path=metadata_path,
        summary_json_path=summary_path,
        clean_track_count=len(tracks_used),
        segment_count=len(records),
        rejected_silent_segments=rejected_silent,
        lora_ready=lora_ready,
        license_tier="USER_OWNED_COMMERCIAL_SAFE",
        tracks_used=tuple(tracks_used),
    )
    summary_doc = {
        **manifest.to_dict(),
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cluster_label": cluster.label,
        "cluster_mean_cohesion": cluster.mean_cohesion,
    }
    summary_path.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    return manifest


def _collect_audio_files(root_dir: Path) -> list[Path]:
    return sorted(
        p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `dataset_clusterer` (`cluster` and `export-lora`)."""
    parser = argparse.ArgumentParser(description="Audio-swarm Sonic Vault Clusterer & LoRA Builder")
    sub = parser.add_subparsers(dest="command", required=True)

    cl = sub.add_parser("cluster", help="Cluster local/vault audio folder into cohesive palettes")
    cl.add_argument("--dir", dest="audio_dir", required=True)
    cl.add_argument("--out", default="vault_clusters.json")
    cl.add_argument("--max-clusters", type=int, default=4)
    cl.add_argument("--outlier-threshold", type=float, default=DEFAULT_OUTLIER_COSINE_THRESHOLD)
    cl.add_argument("--genre", default="uk_garage")
    cl.add_argument("--seed", type=int, default=42)

    ex = sub.add_parser("export-lora", help="Export top cluster as SCAPs ACE-Step LoRA bundle")
    ex.add_argument("--dir", dest="audio_dir", required=True)
    ex.add_argument("--out", required=True)
    ex.add_argument("--style-name", default="custom_club_signature")
    ex.add_argument("--genre", default="uk_garage")
    ex.add_argument("--segment-sec", type=float, default=16.0)
    ex.add_argument("--max-segments-per-track", type=int, default=6)
    ex.add_argument("--min-rms-db", type=float, default=-34.0)

    args = parser.parse_args(list(argv) if argv is not None else None)
    files = _collect_audio_files(Path(str(args.audio_dir)))
    tracks = analyze_vault_tracks(files)
    result = cluster_sonic_vault(
        tracks,
        max_clusters=int(getattr(args, "max_clusters", 4)),
        outlier_cosine_threshold=float(
            getattr(args, "outlier_threshold", DEFAULT_OUTLIER_COSINE_THRESHOLD)
        ),
        target_genre=str(args.genre),
        seed=int(getattr(args, "seed", 42)),
    )

    if args.command == "cluster":
        out_path = Path(str(args.out))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(
            f"Clustered {len(tracks)} track(s) into {len(result.clusters)} cluster(s) "
            f"(pruned {len(result.pruned_outliers)} outlier(s)) -> {out_path}"
        )
        return 0

    if args.command == "export-lora":
        if not result.clusters:
            print("No cohesive cluster found to export.", file=sys.stderr)
            return 1
        manifest = export_acestep_lora_bundle(
            result.clusters[0],
            Path(str(args.out)),
            style_name=str(args.style_name),
            target_genre=str(args.genre),
            segment_sec=float(args.segment_sec),
            max_segments_per_track=int(args.max_segments_per_track),
            min_rms_db=float(args.min_rms_db),
        )
        print(
            f"Exported LoRA bundle '{manifest.style_name}': {manifest.clean_track_count} tracks, "
            f"{manifest.segment_count} segments, lora_ready={manifest.lora_ready}"
        )
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
