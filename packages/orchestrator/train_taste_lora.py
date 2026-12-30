"""Orchestrator CLI for training a copyright-clean personalized Taste LoRA on Modal L4.

Pulls ONLY Blayne's AI-generated Shortlist winners from Google Drive `Audio-swarm/Shortlist`,
slices 48 kHz stereo club segments, stages them onto zero-egress Modal Volume v2, invokes
`audio-swarm-synth.train_taste_lora` on Modal L4, cleans up staged audio in `try/finally`,
and writes the updated `docs/model_cache_status.json`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from packages.mcp_gdrive_byos.b2_staging import (
    DEFAULT_MODAL_STAGING_VOLUME,
    B2Config,
    B2StagingClient,
    sanitize_b2_key_segment,
)
from packages.mcp_gdrive_byos.drive_client import DriveFileEntry, GoogleDriveBYOSClient
from packages.workers.lora_trainer import (
    ALLOWED_BASE_VARIANTS,
    LoRAProvenanceViolationError,
    TasteLoRATrainSpec,
    build_acestep_dataset_json,
    sanitize_adapter_name,
    slice_club_training_segments,
    validate_shortlist_provenance,
)
from packages.workers.modal_worker import MODAL_APP_NAME, MODAL_TRAIN_LORA_FUNCTION_NAME

_LOSSLESS_EXTS = {".aiff", ".aif", ".wav", ".flac"}
_FALLBACK_EXTS = {".mp3"}
_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE
)
_GENRE_DEFAULTS: dict[str, dict[str, Any]] = {
    "speed_garage": {
        "bpm": 136,
        "keyscale": "F minor",
        "caption": (
            "Modern 2026 bouncy 4x4 UK speed garage club weapon, 136 BPM, F minor, driving "
            "four-on-the-floor kick, crisp claps on 2 and 4, swung 16th hats, bubbly organ "
            "and elastic mono sub-bass, tight dub chord stabs, punchy club low-end."
        ),
    },
    "bassline": {
        "bpm": 134,
        "keyscale": "C# minor",
        "caption": (
            "Modern 2026 4x4 UK bassline club roller, 134 BPM, C# minor, punchy four-on-the-floor "
            "kick, bouncy melodic FM organ sub-bass, crisp swung hats, clean club negative space."
        ),
    },
    "tech_house": {
        "bpm": 129,
        "keyscale": "D minor",
        "caption": (
            "Silky 2026 minimal deep tech house club roller, 129 BPM, D minor, tight "
            "four-on-the-floor kick, rolling rubbery analog sub-bass, dry 909 claps on 2 and 4, "
            "swung 16th shakers, spacious clean club mix."
        ),
    },
    "uk_garage": {
        "bpm": 134,
        "keyscale": "A minor",
        "caption": (
            "Modern 2026 upbeat 4x4 nu-UK garage club roller, 134 BPM, A minor, punchy "
            "four-on-the-floor kick, crisp claps on 2 and 4, swung 16th hats, bubbly FM organ "
            "and warm elastic mono sub-bass, bright Rhodes dub stabs."
        ),
    },
}


def _infer_genre_from_name(filename: str) -> str:
    lower = filename.lower()
    for genre in ("speed_garage", "bassline", "tech_house", "uk_garage"):
        if genre in lower:
            return genre
    return "uk_garage"


def _is_dub_filename(filename: str) -> bool:
    lower = filename.lower()
    return "_dub" in lower or lower.endswith("_dub.mp3") or lower.endswith("_dub.aiff")


def extract_killed_job_ids(taste_memory_data: Mapping[str, Any]) -> set[str]:
    """Return full and 8-char prefix job IDs whose latest producer verdict is 'kill'."""
    entries = taste_memory_data.get("entries")
    if not isinstance(entries, list):
        return set()
    latest_verdict_by_job: dict[str, str] = {}
    for item in entries:
        if not isinstance(item, Mapping):
            continue
        jid = str(item.get("job_id") or "").strip().lower()
        verdict = str(item.get("verdict") or "").strip().lower()
        if not jid or verdict not in ("keep", "kill"):
            continue
        # docs/taste_memory.json stores newest entries first; keep the first seen per job_id
        if jid not in latest_verdict_by_job:
            latest_verdict_by_job[jid] = verdict
    killed: set[str] = set()
    for jid, verdict in latest_verdict_by_job.items():
        if verdict == "kill":
            killed.add(jid)
            if len(jid) >= 8:
                killed.add(jid[:8])
    return killed


def select_shortlist_master_entries(
    entries: Sequence[DriveFileEntry],
    *,
    max_tracks: int = 12,
    exclude_job_ids: Sequence[str] | set[str] = (),
) -> list[DriveFileEntry]:
    """Select Main (non-dub) lossless AIFF/WAV Shortlist masters with genre-stratified balance.

    Preserves every unique Drive `file_id` for lossless masters (even when two winning runs
    share the same filename stem in Google Drive), excludes any job ID explicitly rated
    `kill` in producer taste memory, balances selection round-robin across genres so one genre
    never starves others, and only falls back to Main `.mp3` files whose stem has no lossless
    master present.
    """
    excluded = {str(x).strip().lower() for x in exclude_job_ids if str(x).strip()}
    seen_lossless_ids: set[str] = set()
    seen_mp3_ids: set[str] = set()
    lossless_stems: set[str] = set()
    lossless_entries: list[DriveFileEntry] = []
    mp3_candidates: list[tuple[str, DriveFileEntry]] = []

    for entry in entries:
        name = (entry.name or "").strip()
        if not name or _is_dub_filename(name):
            continue
        if excluded:
            hint = _extract_job_id_hint(name)
            low_name = name.lower()
            if (hint and (hint in excluded or hint[:8] in excluded)) or any(
                ex in low_name for ex in excluded if len(ex) >= 8
            ):
                continue
        p = Path(name)
        ext = p.suffix.lower()
        stem_key = p.stem.lower()
        fid = (entry.file_id or "").strip() or name
        if ext in _LOSSLESS_EXTS:
            if fid not in seen_lossless_ids:
                seen_lossless_ids.add(fid)
                lossless_stems.add(stem_key)
                lossless_entries.append(entry)
        elif ext in _FALLBACK_EXTS and fid not in seen_mp3_ids:
            seen_mp3_ids.add(fid)
            mp3_candidates.append((stem_key, entry))

    limit = max(1, int(max_tracks))

    def _stratify_by_genre(items: Sequence[DriveFileEntry], cap: int) -> list[DriveFileEntry]:
        if len(items) <= cap:
            return list(items)
        buckets: dict[str, list[DriveFileEntry]] = {}
        order: list[str] = []
        for it in items:
            g = _infer_genre_from_name(it.name)
            if g not in buckets:
                buckets[g] = []
                order.append(g)
            buckets[g].append(it)
        out: list[DriveFileEntry] = []
        while len(out) < cap:
            progressed = False
            for g in order:
                if buckets[g]:
                    out.append(buckets[g].pop(0))
                    progressed = True
                    if len(out) >= cap:
                        break
            if not progressed:
                break
        return out

    selected: list[DriveFileEntry] = _stratify_by_genre(lossless_entries, limit)
    if len(selected) < limit:
        eligible_mp3 = [
            entry for stem_key, entry in mp3_candidates if stem_key not in lossless_stems
        ]
        selected.extend(_stratify_by_genre(eligible_mp3, limit - len(selected)))
    return selected


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _extract_job_id_hint(filename: str) -> str:
    match = _UUID_RE.search(filename)
    if match:
        return match.group(0).lower()
    # Also check short 8-char hex job prefixes like `_655337dd`
    short_match = re.search(r"[_-]([0-9a-f]{8})(?:[_.-]|$)", filename.lower())
    return short_match.group(1) if short_match else ""


def enrich_shortlist_track_metadata(
    entry: DriveFileEntry,
    *,
    taste_memory_data: Mapping[str, Any],
    run_history_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve genre, BPM, musical key, and caption for a Shortlist winner."""
    inferred_genre = _infer_genre_from_name(entry.name)
    defaults = _GENRE_DEFAULTS.get(inferred_genre, _GENRE_DEFAULTS["uk_garage"])
    hint = _extract_job_id_hint(entry.name)

    matched_taste: Mapping[str, Any] | None = None
    taste_entries = taste_memory_data.get("entries")
    if isinstance(taste_entries, list):
        # 1. Exact job_id / short prefix match
        if hint:
            for item in taste_entries:
                if not isinstance(item, Mapping):
                    continue
                jid = str(item.get("job_id") or "").lower()
                if jid and (jid == hint or jid.startswith(hint)):
                    matched_taste = item
                    break
        # 2. Genre + filename prefix fallback
        if matched_taste is None:
            for item in taste_entries:
                if not isinstance(item, Mapping):
                    continue
                if str(item.get("target_genre") or "").strip().lower() == inferred_genre:
                    matched_taste = item
                    break

    matched_run: Mapping[str, Any] | None = None
    runs = run_history_data.get("runs")
    if isinstance(runs, list):
        target_jid = str((matched_taste or {}).get("job_id") or hint).lower()
        if target_jid:
            for run in runs:
                if not isinstance(run, Mapping):
                    continue
                jid = str(run.get("job_id") or "").lower()
                if jid and (jid == target_jid or jid.startswith(target_jid)):
                    matched_run = run
                    break
        if matched_run is None:
            for run in runs:
                if not isinstance(run, Mapping):
                    continue
                if str(run.get("target_genre") or "").strip().lower() == inferred_genre:
                    matched_run = run
                    break

    genre = str(
        (matched_taste or {}).get("target_genre")
        or (matched_run or {}).get("target_genre")
        or inferred_genre
    ).strip()

    bpm_val: Any = None
    if matched_taste and isinstance(matched_taste.get("dsp_signature"), Mapping):
        bpm_val = matched_taste["dsp_signature"].get("bpm")
    if bpm_val is None and matched_run and isinstance(matched_run.get("sound_cluster"), Mapping):
        bpm_val = matched_run["sound_cluster"].get("target_bpm")
    if bpm_val is None:
        bpm_val = defaults["bpm"]

    keyscale = ""
    if matched_run and isinstance(matched_run.get("sound_cluster"), Mapping):
        keyscale = str(matched_run["sound_cluster"].get("target_key_musical") or "").strip()
    if not keyscale:
        keyscale = str(defaults["keyscale"])

    caption = str((matched_taste or {}).get("creative_prompt") or "").strip()
    if not caption and matched_run and isinstance(matched_run.get("sound_cluster"), Mapping):
        caption = str(matched_run["sound_cluster"].get("blueprint") or "").strip()[:560]
    if not caption:
        caption = str(defaults["caption"])

    return {
        "genre": genre,
        "bpm": bpm_val,
        "keyscale": keyscale,
        "caption": caption,
        "lyrics": "[Instrumental]",
        "is_instrumental": True,
        "provenance": "ai_generated_shortlist",
        "source_folder": "Audio-swarm/Shortlist",
        "source_drive_file_id": entry.file_id,
        "source_track_name": entry.name,
    }


def run_train_taste_lora_pipeline(
    *,
    adapter_name: str = "booly_club_v1",
    base_variant: str = "xl_sft",
    lora_rank: int = 16,
    lora_alpha: int = 32,
    learning_rate: float = 1.5e-4,
    max_steps: int = 120,
    grad_accum: int = 2,
    segment_sec: float = 45.0,
    segments_per_track: int = 3,
    seed: int = 42,
    confirm_ai_shortlist_only: bool = True,
    max_tracks: int = 12,
    model_cache_status_path: Path = Path("docs/model_cache_status.json"),
    taste_memory_path: Path = Path("docs/taste_memory.json"),
    run_history_path: Path = Path("docs/run_history.json"),
    drive_client: GoogleDriveBYOSClient | None = None,
    staging_client: B2StagingClient | None = None,
    remote_trainer: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """End-to-end Shortlist -> 48k segments -> Modal L4 PEFT LoRA -> model_cache_status.json."""
    if not confirm_ai_shortlist_only:
        raise LoRAProvenanceViolationError(
            "confirm_ai_shortlist_only must be True to train a copyright-clean Taste LoRA "
            "strictly from AI-generated Shortlist winners."
        )

    spec = TasteLoRATrainSpec(
        adapter_name=sanitize_adapter_name(adapter_name),
        base_variant=base_variant,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        learning_rate=learning_rate,
        max_steps=max_steps,
        grad_accum=grad_accum,
        segment_sec=segment_sec,
        segments_per_track=segments_per_track,
        seed=seed,
        require_shortlist_provenance=True,
    )

    taste_memory_data = _load_json_safe(taste_memory_path)
    run_history_data = _load_json_safe(run_history_path)
    killed_job_ids = extract_killed_job_ids(taste_memory_data)

    drive = drive_client if drive_client is not None else GoogleDriveBYOSClient.from_env()
    shortlist_folder_id = drive.resolve_shortlist_folder_id(create_if_missing=False)
    all_entries = drive.list_folder_tracks(shortlist_folder_id)
    selected_entries = select_shortlist_master_entries(
        all_entries,
        max_tracks=max_tracks,
        exclude_job_ids=killed_job_ids,
    )
    if not selected_entries:
        raise FileNotFoundError(
            "No eligible Main Shortlist masters found in Google Drive 'Audio-swarm/Shortlist'."
        )
    if killed_job_ids:
        n_killed = len(killed_job_ids) // 2 or len(killed_job_ids)
        print(
            f"[train_taste_lora] Kill-filter excluded {n_killed} KILL-rated job(s); "
            f"selected {len(selected_entries)} clean Shortlist masters."
        )

    # Pre-validate Shortlist entries before downloading anything
    track_meta_by_id: dict[str, dict[str, Any]] = {}
    pre_samples: list[dict[str, Any]] = []
    for entry in selected_entries:
        meta = enrich_shortlist_track_metadata(
            entry,
            taste_memory_data=taste_memory_data,
            run_history_data=run_history_data,
        )
        track_meta_by_id[entry.file_id] = meta
        pre_samples.append({**meta, "filename": entry.name})
    validate_shortlist_provenance(pre_samples, require_shortlist_provenance=True)

    staging = (
        staging_client
        if staging_client is not None
        else B2StagingClient(
            B2Config.modal_volume(
                (
                    os.environ.get("MODAL_STAGING_VOLUME_NAME") or DEFAULT_MODAL_STAGING_VOLUME
                ).strip()
                or DEFAULT_MODAL_STAGING_VOLUME
            )
        )
    )

    stage_run_id = uuid.uuid4().hex[:10]
    stage_prefix = f"lora_train/{spec.adapter_name}_{stage_run_id}"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"train_taste_lora_{spec.adapter_name}_"))
    uploaded_keys: list[str] = []

    try:
        raw_dir = tmp_dir / "raw_shortlist"
        seg_dir = tmp_dir / "segments"
        raw_dir.mkdir(parents=True, exist_ok=True)
        seg_dir.mkdir(parents=True, exist_ok=True)

        dataset_samples: list[dict[str, Any]] = []
        audio_b2_keys: list[str] = []

        print(
            f"[train_taste_lora] Downloading {len(selected_entries)} Shortlist winners "
            f"from Audio-swarm/Shortlist (folder={shortlist_folder_id})..."
        )
        seg_global_idx = 0
        for idx, entry in enumerate(selected_entries, start=1):
            safe_local_name = sanitize_b2_key_segment(entry.name, fallback=f"shortlist_{idx}.aiff")
            local_raw = raw_dir / f"{idx:02d}_{safe_local_name}"
            drive.download_track(
                entry.file_id,
                local_raw,
                rights_attestation_confirmed=True,
            )
            meta = dict(track_meta_by_id[entry.file_id])
            # Wave 41: Measure real BPM & key from audio whenever Shortlist metadata fell back
            with contextlib.suppress(Exception):
                from packages.mcp_dsp_analyzer import analyze_track

                dsp_probe = analyze_track(local_raw)
                if 90.0 <= float(dsp_probe.bpm) <= 165.0 and float(dsp_probe.bpm_confidence) >= 0.4:
                    meta["bpm"] = round(float(dsp_probe.bpm))
                if str(dsp_probe.key_musical or "").strip():
                    meta["keyscale"] = str(dsp_probe.key_musical).strip()
            seg_prefix = f"shortlist_{idx:02d}_{meta['genre']}"
            written = slice_club_training_segments(
                local_raw,
                seg_dir,
                sample_prefix=seg_prefix,
                segment_sec=spec.segment_sec,
                max_segments=spec.segments_per_track,
            )
            print(
                f"[train_taste_lora] [{idx}/{len(selected_entries)}] {entry.name} -> "
                f"{len(written)} segments (genre={meta['genre']}, bpm={meta['bpm']}, "
                f"key={meta['keyscale']})"
            )
            for seg in written:
                seg_path = Path(seg["path"])
                b2_key = f"{stage_prefix}/audio/{seg_path.name}"
                staging.upload_file(seg_path, b2_key, content_type="audio/wav")
                uploaded_keys.append(b2_key)
                audio_b2_keys.append(b2_key)
                # Wave 41: Detect real vocal activity in 300-3400 Hz center Mid so vocal segments
                # are NOT falsely labeled `[Instrumental]` (which suppresses vocal generation!).
                seg_is_inst = bool(meta.get("is_instrumental", True))
                seg_lyrics = str(meta.get("lyrics") or "[Instrumental]")
                with contextlib.suppress(Exception):
                    import numpy as np
                    import scipy.signal as sp_sig  # type: ignore[import-untyped]
                    import soundfile as sf  # type: ignore[import-untyped]

                    s_arr, s_sr = sf.read(str(seg_path), always_2d=True)
                    if s_arr.shape[0] > s_sr * 2 and s_sr >= 16000:
                        mid_s = 0.5 * (s_arr[:, 0] + s_arr[:, 1])
                        side_s = 0.5 * (s_arr[:, 0] - s_arr[:, 1])
                        nyq = 0.5 * float(s_sr)
                        sos_v = sp_sig.butter(
                            2,
                            [min(0.85, 320.0 / nyq), min(0.92, 3200.0 / nyq)],
                            btype="bandpass",
                            output="sos",
                        )
                        v_mid = sp_sig.sosfiltfilt(sos_v, mid_s)
                        v_side = sp_sig.sosfiltfilt(sos_v, side_s)
                        mid_e = float(np.sqrt(np.mean(np.square(v_mid))) + 1e-12)
                        side_e = float(np.sqrt(np.mean(np.square(v_side))) + 1e-12)
                        full_e = float(np.sqrt(np.mean(np.square(mid_s))) + 1e-12)
                        # High center-focused 320-3200 Hz energy -> vocal hook/chop present
                        if (mid_e / full_e) >= 0.42 and (mid_e / side_e) >= 1.65:
                            seg_is_inst = False
                            seg_lyrics = ""
                # Wave 41: 70% custom_tag regularization (30% untagged preserves base promptability)
                use_tag = (seg_global_idx % 10) < 7
                seg_global_idx += 1
                dataset_samples.append(
                    {
                        **meta,
                        "is_instrumental": seg_is_inst,
                        "lyrics": seg_lyrics,
                        "audio_path": seg_path.name,
                        "filename": seg_path.name,
                        "duration": seg["duration_sec"],
                        "custom_tag": spec.custom_tag if use_tag else "",
                    }
                )

        if not dataset_samples:
            raise RuntimeError(
                "Zero non-silent 48 kHz segments produced from Shortlist masters; aborting."
            )

        validate_shortlist_provenance(dataset_samples, require_shortlist_provenance=True)
        dataset_json_local = tmp_dir / "dataset.json"
        build_acestep_dataset_json(
            dataset_samples,
            dataset_json_local,
            custom_tag=spec.custom_tag,
        )
        dataset_b2_key = f"{stage_prefix}/dataset.json"
        staging.upload_file(dataset_json_local, dataset_b2_key, content_type="application/json")
        uploaded_keys.append(dataset_b2_key)

        b2_cfg = staging.config
        b2_payload: dict[str, str] = {
            "provider": b2_cfg.provider,
            "endpoint_url": b2_cfg.endpoint_url,
            "bucket_name": b2_cfg.bucket_name,
            "access_key_id": b2_cfg.access_key_id,
            "secret_access_key": b2_cfg.secret_access_key,
            "region_name": b2_cfg.region_name,
        }

        print(
            f"[train_taste_lora] Invoking Modal {MODAL_APP_NAME}.{MODAL_TRAIN_LORA_FUNCTION_NAME} "
            f"(adapter={spec.adapter_name}, variant={spec.base_variant}, "
            f"segments={len(audio_b2_keys)}, steps={spec.max_steps}, rank={spec.lora_rank})..."
        )
        if remote_trainer is not None:
            result = dict(
                remote_trainer(
                    dataset_b2_key=dataset_b2_key,
                    audio_b2_keys=audio_b2_keys,
                    adapter_name=spec.adapter_name,
                    base_variant=spec.base_variant,
                    lora_rank=spec.lora_rank,
                    lora_alpha=spec.lora_alpha,
                    learning_rate=spec.learning_rate,
                    max_steps=spec.max_steps,
                    grad_accum=spec.grad_accum,
                    segment_sec=spec.segment_sec,
                    segments_per_track=spec.segments_per_track,
                    seed=spec.seed,
                    require_shortlist_provenance=True,
                    b2_config=b2_payload,
                )
            )
        else:
            modal_sdk: Any = importlib.import_module("modal")
            remote_fn = modal_sdk.Function.from_name(MODAL_APP_NAME, MODAL_TRAIN_LORA_FUNCTION_NAME)
            result = dict(
                remote_fn.remote(
                    dataset_b2_key=dataset_b2_key,
                    audio_b2_keys=audio_b2_keys,
                    adapter_name=spec.adapter_name,
                    base_variant=spec.base_variant,
                    lora_rank=spec.lora_rank,
                    lora_alpha=spec.lora_alpha,
                    learning_rate=spec.learning_rate,
                    max_steps=spec.max_steps,
                    grad_accum=spec.grad_accum,
                    segment_sec=spec.segment_sec,
                    segments_per_track=spec.segments_per_track,
                    seed=spec.seed,
                    require_shortlist_provenance=True,
                    b2_config=b2_payload,
                )
            )

        inventory = result.get("cache_inventory")
        if isinstance(inventory, Mapping):
            model_cache_status_path.parent.mkdir(parents=True, exist_ok=True)
            model_cache_status_path.write_text(
                json.dumps(dict(inventory), indent=2) + "\n", encoding="utf-8"
            )

        raw_manifest = result.get("manifest")
        manifest: Mapping[str, Any] = raw_manifest if isinstance(raw_manifest, Mapping) else {}
        print(
            f"[train_taste_lora] Completed adapter='{spec.adapter_name}': "
            f"steps={manifest.get('completed_steps')}, "
            f"initial_loss={manifest.get('initial_loss')}, "
            f"final_loss={manifest.get('final_loss')}, "
            f"size_mb={manifest.get('size_mb')}, "
            f"copyright_clean={manifest.get('copyright_clean')}"
        )
        return result
    finally:
        if staging.provider == "modal_volume":
            staging.cleanup_prefix(stage_prefix)
        else:
            for key in uploaded_keys:
                with contextlib.suppress(Exception):
                    staging.delete_object(key)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _parse_bool(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `.github/workflows/train_taste_lora.yml`."""
    parser = argparse.ArgumentParser(
        description="Train a copyright-clean personalized ACE-Step 1.5 Taste LoRA on Modal L4"
    )
    parser.add_argument("--adapter-name", default="booly_club_v1")
    parser.add_argument(
        "--base-variant",
        default="xl_sft",
        choices=list(ALLOWED_BASE_VARIANTS),
    )
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--segment-sec", type=float, default=45.0)
    parser.add_argument("--segments-per-track", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirm-ai-shortlist-only", default="true")
    parser.add_argument("--output-cache-status", default="docs/model_cache_status.json")
    args = parser.parse_args(list(argv) if argv is not None else None)

    run_train_taste_lora_pipeline(
        adapter_name=str(args.adapter_name),
        base_variant=str(args.base_variant),
        lora_rank=int(args.lora_rank),
        lora_alpha=int(args.lora_alpha),
        learning_rate=float(args.learning_rate),
        max_steps=int(args.max_steps),
        grad_accum=int(args.grad_accum),
        segment_sec=float(args.segment_sec),
        segments_per_track=int(args.segments_per_track),
        seed=int(args.seed),
        confirm_ai_shortlist_only=_parse_bool(args.confirm_ai_shortlist_only),
        model_cache_status_path=Path(str(args.output_cache_status)),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv[1:]))
