"""Wave 17 tests: Studio UI & Cloudflare Director Vocal Mode + Groove-vs-Melody controls."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX_HTML = ROOT / "docs" / "index.html"
PRODUCER_DIRECTOR_TS = ROOT / "workers" / "radar_edge" / "src" / "producer_director.ts"


def test_studio_ui_exposes_hit_dna_vocal_mode_and_melodic_density_controls() -> None:
    """Studio Create & Autonomous Director expose 1-tap Vocal Mode & Groove-vs-Melody controls."""
    html = INDEX_HTML.read_text(encoding="utf-8")

    # Studio Create 1-tap chip rails
    assert 'id="vocalModeChips"' in html
    for mode in (
        "build_hook_only",
        "micro_chops",
        "deadpan_mantra",
        "instrumental_dub",
        "short_vocal_hook",
        "auto",
    ):
        assert f'data-vocal-mode="{mode}"' in html

    assert 'id="melodicDensityChips"' in html
    for density in ("percussive_raw", "bass_hook_stabs", "melodic_soul", "auto"):
        assert f'data-melodic-density="{density}"' in html

    # Autonomous Director selectors + JS wiring
    assert 'id="directorVocalModeSelect"' in html
    assert 'id="directorMelodicDensitySelect"' in html
    assert "function setVocalMode(" in html
    assert "function setMelodicDensity(" in html
    assert "vocal_mode: state.vocalMode" in html
    assert "melodic_density: state.melodicDensity" in html
    assert "vocal_mode: cfg.vocal_mode" in html
    assert "melodic_density: cfg.melodic_density" in html
    assert "if (w.vocal_mode)" in html
    assert "if (w.melodic_density)" in html


def test_studio_ui_preserves_strict_zero_webaudio_and_zero_secret_guardrails() -> None:
    """docs/index.html remains strictly free of Web Audio, <audio, <canvas, WebGL, and secrets."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    lower = html.lower()
    assert "audiocontext" not in lower
    assert "<audio" not in lower
    assert "<canvas" not in lower
    assert "webgl" not in lower
    assert not re.search(r"ghp_[A-Za-z0-9]{20,}", html)
    assert not re.search(r"AIzaSy[A-Za-z0-9_-]{25,}", html)


def test_cloudflare_director_forwards_hit_dna_fields() -> None:
    """Cloudflare Worker producer_director.ts validates & forwards vocal_mode/melodic_density."""
    ts = PRODUCER_DIRECTOR_TS.read_text(encoding="utf-8")
    assert "export const VOCAL_MODES" in ts
    assert "export const MELODIC_DENSITIES" in ts
    assert "_hit_dna_prefs" in ts
    assert "vocal_mode: cfg.vocal_mode" in ts
    assert "melodic_density: cfg.melodic_density" in ts
