"""Wave 12 unit tests: Studio UI sync for Personal LoRA chips, 14-bundle cache & telemetry."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_studio_html_wave12_lora_and_telemetry_invariants() -> None:
    """Verify Wave 12 UI hooks exist and docs/index.html honors every hard browser boundary."""
    html_path = REPO_ROOT / "docs" / "index.html"
    html = html_path.read_text(encoding="utf-8")

    # Wave 12 required UI IDs, workflow links, and cache keys
    required_tokens = (
        "cachedLorasRow",
        "trainLoraModalLink",
        "train_taste_lora.yml",
        "trainedLorasSummaryNote",
        "scragvae",
        "clap2_l",
        "laion_497_aesthetics",
        "trainLoraNotebookLink",
        "tasteBrainLoraLink",
        "loraAdapterInput",
        "loraAdapterList",
        "loraScaleSlider",
        "loraReadinessBar",
        "loraReadinessText",
    )
    for token in required_tokens:
        assert token in html, f"Missing expected Wave 12 token '{token}' in docs/index.html"

    # Hard browser-API & secret boundaries MUST NEVER be violated in docs/index.html
    forbidden_patterns = (
        r"\bAudioContext\b",
        r"\bwebkitAudioContext\b",
        r"<audio\b",
        r"<canvas\b",
        r"\bwebgl\b",
        r"ghp_[A-Za-z0-9]{20,}",
        r"AIza[0-9A-Za-z_-]{30,}",
    )
    for pattern in forbidden_patterns:
        assert re.search(pattern, html, re.IGNORECASE) is None, (
            f"Forbidden pattern '{pattern}' found in docs/index.html"
        )

    # Live cache inventory lists our copyright-clean booly_club_v1 LoRA
    cache_path = REPO_ROOT / "docs" / "model_cache_status.json"
    cache_doc = json.loads(cache_path.read_text(encoding="utf-8"))
    lora_names = [item["name"] for item in cache_doc.get("loras", []) if isinstance(item, dict)]
    assert "booly_club_v1" in lora_names
