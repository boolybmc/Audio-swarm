"""Wave 3 unit tests: surgery-safe CLAP2-L, breakdown-clean Club Dub, Listen Room & Studio UI."""

from __future__ import annotations

import ast
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master.club_finisher import suppress_dub_vocal_bleed
from packages.orchestrator import adversarial_critic as critic_mod
from packages.workers import clap2_scorer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_wav(path: Path, *, duration_sec: float = 1.5, freq_hz: float = 330.0) -> Path:
    sr = 48000
    n = round(duration_sec * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    stereo = np.column_stack([tone, tone])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_16", format="WAV")
    return path


def test_clap2_scorer_runs_cleanly_in_surgery_image_without_genai_or_hub_deps(
    tmp_path: Path,
) -> None:
    """Simulate Modal surgery_image by blocking google/psycopg/fastapi/pyloudnorm imports."""
    cand_wav = _make_wav(tmp_path / "cand.wav", duration_sec=1.0, freq_hz=220.0)
    anchor_wav = _make_wav(tmp_path / "anchor.wav", duration_sec=1.0, freq_hz=220.0)

    script = f"""
import importlib.abc
import sys
from pathlib import Path

BLOCKED = {{"google", "psycopg", "pgvector", "fastapi", "pyloudnorm", "langgraph"}}

class _SurgeryBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".")[0]
        if root in BLOCKED:
            raise ImportError(f"Blocked in simulated surgery_image: {{fullname}}")
        return None

sys.meta_path.insert(0, _SurgeryBlocker())

from packages.workers.modal_worker import execute_modal_clap2_score

res = execute_modal_clap2_score(
    candidate_audio_path=Path({str(cand_wav)!r}),
    anchor_audio_path=Path({str(anchor_wav)!r}),
    text_prompt="dark uk garage 2-step club track",
    cache_dir=Path({str(tmp_path / "empty_cache")!r}),
)
assert res["anchor_sim"] is not None and res["anchor_sim"] > 0.9
assert res["text_sim"] is not None and res["text_sim"] > 0.5
assert res["fallback_reason"] is None
print("SURGERY_CLAP2_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "SURGERY_CLAP2_OK" in proc.stdout


def test_adversarial_critic_reexports_clap2_and_has_no_eager_gemini_imports() -> None:
    """Confirm adversarial_critic re-exports clap2_scorer cleanly with lazy Gemini imports."""
    assert critic_mod.CLAP2Metrics is clap2_scorer.CLAP2Metrics
    assert critic_mod.compute_clap2_metrics is clap2_scorer.compute_clap2_metrics
    assert critic_mod.score_tunejury_clap2_head is clap2_scorer.score_tunejury_clap2_head
    assert critic_mod._score_clap2_open_clip is clap2_scorer._score_clap2_open_clip
    assert critic_mod.TUNEJURY_B1L_FILENAME == clap2_scorer.TUNEJURY_B1L_FILENAME

    src = (REPO_ROOT / "packages/orchestrator/adversarial_critic.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_level_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module)
        elif isinstance(node, ast.Import):
            top_level_imports.extend(alias.name for alias in node.names)

    for forbidden_eager in ("packages.agents", "packages.mcp_tutorial_vision", "google"):
        assert not any(
            mod == forbidden_eager or mod.startswith(f"{forbidden_eager}.")
            for mod in top_level_imports
        ), f"Found eager top-level import {forbidden_eager!r} in adversarial_critic.py"


def test_suppress_dub_vocal_bleed_ducks_breakdown_side_reverb_but_keeps_drop_side_pads() -> None:
    """During stripped breakdowns Side reverb ghosts are ducked; during drops Side stays clean."""
    sr = 48000
    dur = 8.0
    n = round(dur * sr)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Drums: heavy 60 Hz kick pulses during 0..4s (drop), completely silent during 4..8s (breakdown)
    drums = np.zeros((n, 2), dtype=np.float64)
    beat_samples = round(0.45 * sr)
    for start in range(0, round(4.0 * sr), beat_samples):
        end = min(round(4.0 * sr), start + round(0.08 * sr))
        dt = np.arange(end - start, dtype=np.float64) / float(sr)
        kick = 0.70 * np.exp(-dt * 28.0) * np.sin(2.0 * np.pi * 65.0 * dt)
        drums[start:end, 0] += kick
        drums[start:end, 1] += kick

    # Vocals active across both drop (1.0..3.5s) and breakdown (4.5..7.5s)
    vocals = np.zeros((n, 2), dtype=np.float64)
    for s0, s1 in ((1.0, 3.5), (4.5, 7.5)):
        sl = slice(round(s0 * sr), round(s1 * sr))
        v_tone = 0.40 * np.sin(2.0 * np.pi * 1100.0 * t[sl])
        vocals[sl, 0] = v_tone
        vocals[sl, 1] = v_tone

    # `other` stem has stereo Side tone (1200 Hz, opposite L/R polarity) + center Mid bleed
    mid_bleed = 0.20 * np.sin(2.0 * np.pi * 1100.0 * t)
    side_tone = 0.22 * np.sin(2.0 * np.pi * 1200.0 * t)
    other = np.column_stack([mid_bleed + side_tone, mid_bleed - side_tone])

    cleaned, max_mid_duck = suppress_dub_vocal_bleed(
        other,
        vocals,
        sr,
        max_mid_duck_db=14.0,
        drums_stereo=drums,
        max_breakdown_side_duck_db=8.5,
    )
    assert max_mid_duck >= 10.0

    # Active drop window (1.5s..2.8s): stereo Side pad must stay untouched (< 0.5 dB change)
    drop_sl = slice(round(1.5 * sr), round(2.8 * sr))
    side_drop_before = 0.5 * (other[drop_sl, 0] - other[drop_sl, 1])
    side_drop_after = 0.5 * (cleaned[drop_sl, 0] - cleaned[drop_sl, 1])
    drop_side_diff_db = abs(
        20.0
        * math.log10(
            float(np.sqrt(np.mean(side_drop_before**2)))
            / max(float(np.sqrt(np.mean(side_drop_after**2))), 1e-9)
        )
    )
    assert drop_side_diff_db < 0.5, f"Drop Side changed by {drop_side_diff_db:.2f} dB"

    # Stripped breakdown window (5.6s..7.0s): stereo Side vocal reverb ghost suppressed >= 4.0 dB
    bd_sl = slice(round(5.6 * sr), round(7.0 * sr))
    side_bd_before = 0.5 * (other[bd_sl, 0] - other[bd_sl, 1])
    side_bd_after = 0.5 * (cleaned[bd_sl, 0] - cleaned[bd_sl, 1])
    bd_side_reduction_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(side_bd_before**2)))
        / max(float(np.sqrt(np.mean(side_bd_after**2))), 1e-9)
    )
    assert bd_side_reduction_db >= 4.0, f"Breakdown Side ducked only {bd_side_reduction_db:.2f} dB"


def _assert_inline_scripts_parse_with_node(html_path: Path) -> None:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not installed")
    html = html_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
    assert scripts, f"No inline <script> found in {html_path}"
    for idx, js in enumerate(scripts):
        proc = subprocess.run(
            [node_bin, "-e", "new Function(require('fs').readFileSync(0, 'utf8'));"],
            input=js,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, (
            f"JS syntax error in {html_path.name} script #{idx}:\n{proc.stderr}"
        )


def test_listen_room_has_ab_dub_hotcues_retake_and_valid_js() -> None:
    """Verify docs/listen/index.html Wave 3 DJ Booth upgrades and JS syntax."""
    listen_path = REPO_ROOT / "docs/listen/index.html"
    html = listen_path.read_text(encoding="utf-8")
    for token in (
        'id="btnVersionMain"',
        'id="btnVersionDub"',
        'aria-pressed="true"',
        'role="toolbar"',
        'focusgroup="toolbar wrap"',
        'id="hotcueToolbar"',
        'id="retakeAtSecInput"',
        'id="btnRunSurgicalRetake"',
        "retake_at_sec",
        "main_drive_file_id",
        "dubFileId",
        "clap2_tunejury_score",
    ):
        assert token in html, f"Missing Wave 3 Listening Room token {token!r}"
    _assert_inline_scripts_parse_with_node(listen_path)


def test_studio_index_html_wave3_crate_dna_dub_timings_and_hard_boundaries() -> None:
    """Verify docs/index.html fixes telemetry keys, adds Crate DNA/Dub/Timings, and stays clean."""
    index_path = REPO_ROOT / "docs/index.html"
    html = index_path.read_text(encoding="utf-8")
    lower = html.lower()

    for forbidden in ("audiocontext", "webkitaudiocontext", "<audio", "<canvas", "webgl"):
        assert forbidden not in lower, f"Forbidden token {forbidden!r} found in docs/index.html"

    for required in (
        "rankInfo.selected_score",
        "tbInfo.taste_affinity_score",
        'id="btnPlayDubMp3"',
        'id="crateDnaCard"',
        'id="stageTimingsWrap"',
        "dubFileId",
        "docs/crate_dna.json",
        "clap2_tunejury_score",
    ):
        assert required in html, f"Missing Wave 3 Studio UI token {required!r} in docs/index.html"

    _assert_inline_scripts_parse_with_node(index_path)
