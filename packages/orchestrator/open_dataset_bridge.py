"""Strictly License-Gated Cleared Public Dataset Bridge (Commercial-Safe vs Quarantined).

Maintains a verified December 2026 music dataset registry enforcing strict license hygiene:
- Commercial-safe allowlist (`commercial_safe=True`):
  `user_vault_shortlist`, `openmusic_cc0`, `openmusic_pdmx`, `freesound_cc0`, `fsd50k_cc_by`.
- Quarantined research / non-commercial datasets (`commercial_safe=False`):
  `mtg_jamendo`, `fma_mixed`, `musdb18_hq`, `gigamidi` — ALWAYS raise
  `NonCommercialDatasetBlockedError` unless `allow_noncommercial_private_prep=True`,
  and stamp outputs `NON_COMMERCIAL_PRIVATE_PREP_ONLY`.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

NONCOMMERCIAL_PRIVATE_PREP_STAMP = "NON_COMMERCIAL_PRIVATE_PREP_ONLY"
FREESOUND_CC0_FILTER = 'license:"Creative Commons 0"'


class NonCommercialDatasetBlockedError(PermissionError):
    """Raised when a quarantined non-commercial dataset is requested without explicit opt-in."""


@dataclass(frozen=True)
class DatasetCatalogEntry:
    """Verified music dataset metadata & license policy entry."""

    dataset_id: str
    source_uri: str
    license: str
    commercial_safe: bool
    modality: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source_uri": self.source_uri,
            "license": self.license,
            "commercial_safe": bool(self.commercial_safe),
            "modality": self.modality,
            "notes": self.notes,
        }


DATASET_CATALOG: dict[str, DatasetCatalogEntry] = {
    # Commercial-safe allowlist
    "user_vault_shortlist": DatasetCatalogEntry(
        dataset_id="user_vault_shortlist",
        source_uri="gdrive://Audio-swarm/Shortlist",
        license="User-Owned / Rights-Attested",
        commercial_safe=True,
        modality="audio_48k",
        notes="User's own cleared masters, references, and Autopilot Shortlist winners.",
    ),
    "openmusic_cc0": DatasetCatalogEntry(
        dataset_id="openmusic_cc0",
        source_uri="hf://openmusic/cc0-1.0-music",
        license="CC0-1.0",
        commercial_safe=True,
        modality="audio",
        notes="Public-domain CC0-1.0 music corpus suitable for commercial LoRA augmentation.",
    ),
    "openmusic_pdmx": DatasetCatalogEntry(
        dataset_id="openmusic_pdmx",
        source_uri="hf://openmusic/pdmx",
        license="CC0-1.0 / Public Domain",
        commercial_safe=True,
        modality="symbolic_musicxml",
        notes="250k+ public-domain MusicXML scores for harmonic cadence & ABC melody priors.",
    ),
    "freesound_cc0": DatasetCatalogEntry(
        dataset_id="freesound_cc0",
        source_uri="https://freesound.org/apiv2/search/text/",
        license="CC0-1.0",
        commercial_safe=True,
        modality="audio_loops",
        notes='Freesound API strictly filtered with license:"Creative Commons 0".',
    ),
    "fsd50k_cc_by": DatasetCatalogEntry(
        dataset_id="fsd50k_cc_by",
        source_uri="hf://Fhrozen/FSD50k",
        license="CC-BY-4.0",
        commercial_safe=True,
        modality="audio_foley_percussion",
        notes="CC-BY 4.0 sound events & percussion textures (attribution required).",
    ),
    # Quarantined non-commercial / research-only datasets
    "mtg_jamendo": DatasetCatalogEntry(
        dataset_id="mtg_jamendo",
        source_uri="https://mtg.github.io/mtg-jamendo-dataset/",
        license="CC-BY-NC-SA / Mixed",
        commercial_safe=False,
        modality="audio",
        notes="Contains non-commercial CC-BY-NC tracks; quarantined for private prep only.",
    ),
    "fma_mixed": DatasetCatalogEntry(
        dataset_id="fma_mixed",
        source_uri="https://github.com/mdeff/fma",
        license="Mixed CC-BY-NC / CC-BY-ND",
        commercial_safe=False,
        modality="audio",
        notes="Mixed NC/ND licenses; blocked for commercial release training.",
    ),
    "musdb18_hq": DatasetCatalogEntry(
        dataset_id="musdb18_hq",
        source_uri="https://zenodo.org/records/3338373",
        license="Research / Non-Commercial",
        commercial_safe=False,
        modality="audio_stems",
        notes="Research benchmark stems; strictly quarantined for private prep/eval only.",
    ),
    "gigamidi": DatasetCatalogEntry(
        dataset_id="gigamidi",
        source_uri="hf://Metacreation/GigaMIDI",
        license="CC-BY-NC-4.0",
        commercial_safe=False,
        modality="symbolic_midi",
        notes="Non-commercial research MIDI corpus; strictly blocked unless private prep opted in.",
    ),
}


def list_commercial_safe_datasets() -> list[DatasetCatalogEntry]:
    """Return all commercial-safe catalog entries."""
    return [entry for entry in DATASET_CATALOG.values() if entry.commercial_safe]


def enforce_dataset_license_gate(
    dataset_id: str,
    *,
    allow_noncommercial_private_prep: bool = False,
) -> dict[str, Any]:
    """Enforce commercial vs CC-BY-NC quarantine gate for any catalog dataset."""
    key = (dataset_id or "").strip().lower()
    if key not in DATASET_CATALOG:
        raise KeyError(
            f"Unknown dataset_id '{dataset_id}'; valid datasets: {sorted(DATASET_CATALOG)}"
        )
    entry = DATASET_CATALOG[key]
    if not entry.commercial_safe and not allow_noncommercial_private_prep:
        raise NonCommercialDatasetBlockedError(
            f"Dataset '{entry.dataset_id}' ({entry.license}) is quarantined as non-commercial. "
            "Set allow_noncommercial_private_prep=True ONLY for private DJ prep / research."
        )

    return {
        **entry.to_dict(),
        "commercial_release_allowed": bool(entry.commercial_safe),
        "license_stamp": (
            "COMMERCIAL_SAFE" if entry.commercial_safe else NONCOMMERCIAL_PRIVATE_PREP_STAMP
        ),
    }


def fetch_cleared_freesound_cc0_metadata(
    query: str,
    *,
    api_key: str | None = None,
    max_results: int = 10,
    fetcher: Callable[[str], Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Query Freesound API v2 strictly restricted to CC0-1.0 public-domain sounds (fail-soft)."""
    enforce_dataset_license_gate("freesound_cc0", allow_noncommercial_private_prep=False)
    clean_query = " ".join((query or "").split()).strip()
    if not clean_query:
        return []

    bounded = max(1, min(30, int(max_results)))
    params = urllib.parse.urlencode(
        {
            "query": clean_query,
            "filter": FREESOUND_CC0_FILTER,
            "page_size": str(bounded),
            "fields": "id,name,duration,tags,license,url,previews",
        }
    )
    url = f"https://freesound.org/apiv2/search/text/?{params}"

    payload: Mapping[str, Any] | None = None
    if fetcher is not None:
        payload = fetcher(url)
    else:
        token = (api_key or os.environ.get("FREESOUND_API_KEY") or "").strip()
        if not token:
            return []
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Token {token}",
                    "User-Agent": "Audio-swarm/2.0 (CC0 loop metadata bridge)",
                },
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                if isinstance(parsed, Mapping):
                    payload = parsed
        except Exception:
            return []

    if not isinstance(payload, Mapping):
        return []

    raw_results = payload.get("results")
    if not isinstance(raw_results, Sequence):
        return []

    cleared: list[dict[str, Any]] = []
    for item in raw_results[:bounded]:
        if not isinstance(item, Mapping):
            continue
        lic = str(item.get("license") or "")
        # Double-check CC0 on every returned item so non-CC0 results can never slip through
        if "creativecommons.org/publicdomain/zero" not in lic.lower() and "cc0" not in lic.lower():
            continue
        cleared.append(
            {
                "id": item.get("id"),
                "name": str(item.get("name") or ""),
                "duration": float(item.get("duration") or 0.0),
                "tags": list(item.get("tags") or [])[:12],
                "license": "CC0-1.0",
                "url": str(item.get("url") or ""),
                "commercial_safe": True,
            }
        )
    return cleared


def extract_pdmx_cadence_priors(
    records: Sequence[Mapping[str, Any]],
    *,
    target_genre: str = "uk_garage",
) -> dict[str, Any]:
    """Extract commercial-safe harmonic cadence & key priors from public-domain PDMX records."""
    gate = enforce_dataset_license_gate("openmusic_pdmx", allow_noncommercial_private_prep=False)
    key_counter: Counter[str] = Counter()
    cadence_counter: Counter[str] = Counter()
    tempo_values: list[float] = []

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        key_val = str(rec.get("key") or rec.get("key_signature") or "").strip()
        if key_val:
            key_counter[key_val] += 1

        raw_chords = rec.get("chords") or rec.get("progression") or []
        chord_tokens: list[str]
        if isinstance(raw_chords, str):
            chord_tokens = [
                tok.strip() for tok in raw_chords.replace("->", " ").split() if tok.strip()
            ]
        elif isinstance(raw_chords, Sequence):
            chord_tokens = [str(tok).strip() for tok in raw_chords if str(tok).strip()]
        else:
            chord_tokens = []

        if len(chord_tokens) >= 2:
            cadence_counter[" -> ".join(chord_tokens[:4])] += 1

        raw_bpm = rec.get("bpm") or rec.get("tempo")
        if raw_bpm is not None:
            try:
                bpm_f = float(raw_bpm)
                if 60.0 <= bpm_f <= 200.0:
                    tempo_values.append(bpm_f)
            except (TypeError, ValueError):
                pass

    top_keys = [k for k, _ in key_counter.most_common(5)]
    top_cadences = [c for c, _ in cadence_counter.most_common(6)]
    if not top_cadences:
        top_cadences = ["Am7 -> Fmaj7 -> Dm7 -> Em7", "Fm7 -> DbMaj7 -> Bbm7 -> C7"]

    return {
        "dataset_id": gate["dataset_id"],
        "license": gate["license"],
        "license_stamp": gate["license_stamp"],
        "commercial_release_allowed": True,
        "target_genre": (target_genre or "uk_garage").strip().lower(),
        "records_analyzed": len(records),
        "top_keys": top_keys,
        "top_cadences": top_cadences,
        "median_bpm": (
            round(sorted(tempo_values)[len(tempo_values) // 2], 2) if tempo_values else None
        ),
    }
