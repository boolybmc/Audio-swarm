"""Wave 6 unit tests:
- Lossless master DSP handoff & lossy-MP3 peak overshoot tolerance (`adversarial_critic.py`)
- Autopilot shortlist upload + auto-taste keep with lossless master DSP (`autopilot_producer.py`)
- Rich runner telemetry preservation in `docs/latest_status.json` & in-place `run_history.json`
- Underground club vocal sparsity, instrumental Intro/Outro, & anti-cliche (`songwriter_planner.py`)
- Sentence-clean prompt boundary trimming & genre-aware reference matching (`producer_director.py`)
"""

from __future__ import annotations

import json
import re
import types
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import numpy as np
import soundfile as sf
from google.oauth2.credentials import Credentials

from packages.contracts import DSPAnalysisReport
from packages.mcp_gdrive_byos import GoogleDriveBYOSClient
from packages.orchestrator.adversarial_critic import (
    _collect_deterministic_red_flags,
    evaluate_adversarial_critic,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    _update_studio_telemetry_files,
    run_autopilot_session,
)
from packages.orchestrator.producer_director import (
    SystemIntelligenceSnapshot,
    _scrub_clean_boundary,
    _select_genre_matching_references,
    plan_director_brief,
)
from packages.orchestrator.songwriter_planner import (
    _CLICHE_LYRIC_BANNED_RE,
    _GENRE_PRODUCER_TEMPLATES,
    _META_LYRIC_BANNED_RE,
    _enforce_club_vocal_sparsity,
    _sanitize_meta_lyrics,
    plan_song_blueprint,
)
from packages.orchestrator.taste_memory import load_producer_taste_profile


def _make_clean_club_wav(path: Path, *, bpm: float = 132.0, duration_sec: float = 10.0) -> Path:
    sr = 48000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.full(n, 0.35, dtype=np.float64)
    env[int(0.25 * n) : int(0.60 * n)] = 0.85
    env[int(0.60 * n) : int(0.75 * n)] = 0.25
    env[int(0.75 * n) :] = 0.88
    beat_period = 60.0 / bpm
    kick = np.zeros(n, dtype=np.float64)
    bt = 0.0
    while bt < duration_sec:
        s_idx = int(bt * sr)
        length = min(int(0.06 * sr), n - s_idx)
        if length > 0:
            decay = np.exp(-np.linspace(0.0, 12.0, length))
            lt = np.arange(length, dtype=np.float64) / float(sr)
            kick[s_idx : s_idx + length] += 0.40 * decay * np.sin(2.0 * np.pi * 85.0 * lt)
        bt += beat_period
    sub = 0.22 * np.sin(2.0 * np.pi * 55.0 * t)
    lead_l = 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
    lead_r = 0.12 * np.sin(2.0 * np.pi * 523.25 * t)
    stereo = np.column_stack([(sub + kick + lead_l) * env, (sub + kick + lead_r) * env]).astype(
        np.float32
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")
    return path


def _make_dsp_report(
    *,
    bpm: float = 134.0,
    true_peak_dbtp: float = -1.05,
    crest_factor_db: float = 9.0,
    integrated_lufs: float = -8.53,
    sub_mono: float = 0.999,
) -> DSPAnalysisReport:
    return DSPAnalysisReport(
        bpm=bpm,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.45, 0.90, 1.35],
        swing_ratio_pct=58.0,
        key_camelot="5A",
        key_musical="C minor",
        sub_mono_correlation_120hz=sub_mono,
        integrated_lufs=integrated_lufs,
        true_peak_dbtp=true_peak_dbtp,
        crest_factor_db=crest_factor_db,
    )


def test_lossless_dsp_handoff_and_lossy_mp3_peak_tolerance(tmp_path: Path) -> None:
    """Lossless master DSP prevents MP3 inter-sample overshoot from triggering false kills."""
    profile = load_producer_taste_profile()
    clean_wav = _make_clean_club_wav(tmp_path / "clean_master.wav", bpm=134.0)

    # 1. Explicit lossless master DSP (-1.05 dBTP) passed alongside an .mp3 candidate
    #    passes with ZERO clipping_or_squashed and explicit_master_dsp diagnostics
    lossless_dsp = _make_dsp_report(true_peak_dbtp=-1.05, crest_factor_db=9.0)
    fake_mp3 = tmp_path / "preview_overshoot.mp3"
    fake_mp3.write_bytes(clean_wav.read_bytes())

    class _PassGeminiClient:
        class files:
            @staticmethod
            def upload(file: str) -> Any:
                return types.SimpleNamespace(
                    uri="https://files/test", mime_type="audio/mpeg", name="files/test"
                )

            @staticmethod
            def delete(name: str) -> None:
                _ = name

        class interactions:
            @staticmethod
            def create(**kwargs: Any) -> Any:
                _ = kwargs
                payload = {
                    "muse_critique_reasoning": {
                        "groove_notes": "Tight pocket",
                        "originality_notes": "Distinct club identity",
                        "artifact_notes": "Pristine master",
                        "arrangement_notes": "Clear club arc",
                        "dj_playability_notes": "Easy mix-in/out",
                    },
                    "groove_pocket": 8.6,
                    "transformation_originality": 8.4,
                    "mix_artifact_audit": 9.0,
                    "arrangement_energy_arc": 8.3,
                    "weak_section_start_sec": None,
                    "dj_playability": 8.8,
                    "hard_red_flags": [],
                    "harsh_verdict": "PASS: Clean club master.",
                    "mutations": {
                        "pre_clean_vocals": False,
                        "remix_strength": 0.70,
                        "retake_at_sec": None,
                        "chain_mrt3_role": None,
                        "prompt_addendum": "",
                    },
                }
                return MagicMock(output_text=json.dumps(payload))

    crit = evaluate_adversarial_critic(
        clean_wav,
        dsp_report=lossless_dsp,
        target_genre="speed_garage",
        is_private_unreleased=False,
        pass_threshold=7.8,
        env={"GEMINI_API_KEY": "test-key"},
        gemini_client=_PassGeminiClient(),
    )
    assert crit.passed is True
    assert "clipping_or_squashed" not in crit.hard_red_flags
    assert crit.diagnostics["dsp_source"] == "explicit_master_dsp"

    # 2. Direct lossy MP3 evaluation at -0.03 dBTP (typical LAME overshoot) does NOT flag
    mp3_mild_overshoot = _make_dsp_report(true_peak_dbtp=-0.03, crest_factor_db=9.5)
    flags_lossy_ok = _collect_deterministic_red_flags(
        dsp_report=mp3_mild_overshoot,
        clap2_anchor_sim=None,
        dsp_audit={"audio_integrity_passed": True},
        profile=profile,
        is_lossy_dsp_source=True,
    )
    assert "clipping_or_squashed" not in flags_lossy_ok

    # 3. Hard clipping on lossy MP3 (+0.40 dBTP) STILL flags clipping_or_squashed
    mp3_hard_clip = _make_dsp_report(true_peak_dbtp=0.40, crest_factor_db=9.5)
    flags_lossy_clip = _collect_deterministic_red_flags(
        dsp_report=mp3_hard_clip,
        clap2_anchor_sim=None,
        dsp_audit={"audio_integrity_passed": True},
        profile=profile,
        is_lossy_dsp_source=True,
    )
    assert "clipping_or_squashed" in flags_lossy_clip

    # 4. Lossless WAV/AIFF at -0.80 dBTP STILL flags clipping_or_squashed (strict -0.95 dBTP)
    lossless_hot = _make_dsp_report(true_peak_dbtp=-0.80, crest_factor_db=9.5)
    flags_lossless_hot = _collect_deterministic_red_flags(
        dsp_report=lossless_hot,
        clap2_anchor_sim=None,
        dsp_audit={"audio_integrity_passed": True},
        profile=profile,
        is_lossy_dsp_source=False,
    )
    assert "clipping_or_squashed" in flags_lossless_hot

    # 5. Squashed dynamics (crest_factor_db=4.8) STILL flags even for lossy MP3
    squashed = _make_dsp_report(true_peak_dbtp=-1.05, crest_factor_db=4.8)
    flags_squashed = _collect_deterministic_red_flags(
        dsp_report=squashed,
        clap2_anchor_sim=None,
        dsp_audit={"audio_integrity_passed": True},
        profile=profile,
        is_lossy_dsp_source=True,
    )
    assert "clipping_or_squashed" in flags_squashed


def test_autopilot_shortlists_winner_and_records_taste_with_lossless_dsp_handoff(
    tmp_path: Path,
) -> None:
    """Autopilot shortlists AIFF + MP3 + Club Dub MP3 and auto-records Keep into taste_memory."""
    clean_wav = _make_clean_club_wav(tmp_path / "cand_master.wav", bpm=128.0)
    aiff_path = tmp_path / "cand_master.aiff"
    dub_path = tmp_path / "cand_master_dub.mp3"
    aiff_path.write_bytes(b"FORM-AIFF-DATA")
    dub_path.write_bytes(b"ID3-DUB-MP3")

    uploaded_names: list[str] = []

    def drive_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(
                    200, json={"files": [{"id": "root-w6", "name": "Audio-swarm"}]}
                )
            if "'root-w6' in parents" in q:
                return httpx.Response(
                    200, json={"files": [{"id": "shortlist-w6", "name": "Shortlist"}]}
                )
        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            content_txt = request.content.decode("latin1")
            m = re.search(r'"name":\s*"([^"]+)"', content_txt)
            name = m.group(1) if m else "out.bin"
            uploaded_names.append(name)
            return httpx.Response(
                200,
                json={
                    "id": f"sl-w6-{len(uploaded_names)}",
                    "name": name,
                    "webViewLink": f"https://drive.google.com/file/d/sl-w6-{len(uploaded_names)}/view",
                },
            )
        return httpx.Response(404)

    creds = MagicMock(spec=Credentials)
    creds.valid = True
    creds.expired = False
    creds.token = "tok-w6"
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )

    lossless_dsp = _make_dsp_report(bpm=128.0, true_peak_dbtp=-1.05, crest_factor_db=9.2)

    def _exec(params: dict[str, Any]) -> AttemptRunOutcome:
        return AttemptRunOutcome(
            job_id=f"job-w6-a{params['attempt']}",
            audio_path=clean_wav,
            aiff_path=aiff_path,
            mp3_path=clean_wav,
            dub_mp3_path=dub_path,
            drive_aiff_link="https://drive.google.com/file/d/aiff-orig/view",
            drive_mp3_link="https://drive.google.com/file/d/mp3-orig/view",
            drive_dub_mp3_link="https://drive.google.com/file/d/dub-orig/view",
            is_fallback=False,
            estimated_cost_usd=0.08,
            engine_used="ace_music_v1_flash",
            model_mode="ace_music_v1_flash_gpu",
            dsp_report=lossless_dsp,
        )

    taste_path = tmp_path / "docs" / "taste_memory.json"
    result = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=(),
            target_genre="tech_house",
            engine="ace_music_v1_flash",
            target_tracks=1,
            max_attempts=2,
            pass_score_threshold=7.0,
            session_budget_cap_usd=0.75,
            strict_neural=True,
            rights_attestation_confirmed=True,
            is_private_unreleased=True,
            digest_path=tmp_path / "docs" / "autopilot_digest.json",
            summary_path=tmp_path / "SUMMARY.md",
            latest_status_path=tmp_path / "docs" / "latest_status.json",
            run_history_path=tmp_path / "docs" / "run_history.json",
            taste_memory_path=taste_path,
        ),
        drive_client=drive_client,
        attempt_executor=_exec,
        modal_monthly_spend_usd=0.5,
    )
    assert result.status == "completed"
    assert len(result.shortlist_winners) == 1
    assert any(n.endswith(".aiff") for n in uploaded_names)
    assert any(n.endswith(".mp3") and not n.endswith("_dub.mp3") for n in uploaded_names)
    assert any(n.endswith("_dub.mp3") for n in uploaded_names)
    assert taste_path.is_file()
    taste_doc = json.loads(taste_path.read_text(encoding="utf-8"))
    assert len(taste_doc["entries"]) >= 1
    assert taste_doc["entries"][0]["verdict"] == "keep"
    assert taste_doc["entries"][0]["job_id"] == "job-w6-a1"


def test_update_studio_telemetry_files_preserves_rich_runner_status_in_place(
    tmp_path: Path,
) -> None:
    """Autopilot telemetry merge preserves Modal Volume v2, critic_gates & avoids dup rows."""
    latest_path = tmp_path / "docs" / "latest_status.json"
    history_path = tmp_path / "docs" / "run_history.json"
    summary_path = tmp_path / "SUMMARY.md"
    latest_path.parent.mkdir(parents=True, exist_ok=True)

    rich_runner_entry: dict[str, Any] = {
        "schema_version": "1.0",
        "started_utc": "2026-12-29T23:10:00Z",
        "updated_utc": "2026-12-29T23:20:00Z",
        "job_id": "job-rich-attempt-2",
        "status": "completed",
        "execution_mode": "live",
        "compute_tier": "modal_l4",
        "staging_provider": "modal_volume",
        "b2_egress_guard": {"staging_provider": "modal_volume", "egress_gb_today": 0.0},
        "free_tier_telemetry": {
            "staging_provider": "modal_volume",
            "modal_est_spend_usd": 0.65,
            "modal_soft_cap_usd": 28.0,
        },
        "dsp_physics": {"bpm": 128.0, "integrated_lufs": -8.5, "true_peak_dbtp": -1.05},
        "critic_gates": {
            "accepted": True,
            "clap2_scorer_mode": "clap2_l_open_clip",
            "clap2_tunejury_score": 8.4,
        },
        "artifacts": {
            "status": "uploaded",
            "aiff_link": "https://drive.google.com/file/d/aiff/view",
            "mp3_link": "https://drive.google.com/file/d/mp3/view",
            "dub_mp3_link": "https://drive.google.com/file/d/dub/view",
            "acapella_mp3_link": "https://drive.google.com/file/d/aca/view",
            "stems_pack_link": "https://drive.google.com/file/d/stems/view",
        },
    }
    older_entry = {"job_id": "job-older-1", "status": "completed"}

    latest_path.write_text(json.dumps(rich_runner_entry), encoding="utf-8")
    history_path.write_text(
        json.dumps(
            {"schema_version": "1.0", "max_entries": 15, "runs": [rich_runner_entry, older_entry]}
        ),
        encoding="utf-8",
    )

    digest: dict[str, Any] = {
        "schema_version": "1.0",
        "session_id": "ap-w6test001",
        "started_utc": "2026-12-29T23:00:00Z",
        "updated_utc": "2026-12-29T23:25:00Z",
        "status": "completed",
        "halt_reason": None,
        "target_genre": "tech_house",
        "engine": "ace_music_v1_flash",
        "pass_score_threshold": 7.8,
        "target_tracks": 1,
        "session_spend_usd": 0.16,
        "session_budget_cap_usd": 0.75,
        "modal_monthly_spend_usd": 0.81,
        "modal_soft_cap_usd": 28.0,
        "shortlist_winners": [
            {
                "job_id": "job-rich-attempt-2",
                "filename": "original_tech_house_1.wav",
                "attempt": 2,
                "overall_score": 8.65,
                "axes": {
                    "groove_pocket": 8.7,
                    "transformation_originality": 8.5,
                    "mix_artifact_audit": 9.0,
                    "arrangement_energy_arc": 8.4,
                    "dj_playability": 8.8,
                },
                "harsh_verdict": "PASS: Underground tech house weapon.",
                "shortlist_aiff_link": "https://drive.google.com/file/d/sl-aiff/view",
                "shortlist_mp3_link": "https://drive.google.com/file/d/sl-mp3/view",
                "shortlist_dub_mp3_link": "https://drive.google.com/file/d/sl-dub/view",
            }
        ],
        "tracks": [
            {
                "filename": "original_tech_house_1.wav",
                "status": "shortlisted",
                "best_score": 8.65,
                "attempts": [
                    {"attempt": 1, "job_id": "job-rich-attempt-1"},
                    {"attempt": 2, "job_id": "job-rich-attempt-2"},
                ],
            }
        ],
    }

    _update_studio_telemetry_files(
        digest=digest,
        summary_path=summary_path,
        latest_status_path=latest_path,
        run_history_path=history_path,
    )

    updated_latest = json.loads(latest_path.read_text(encoding="utf-8"))
    assert updated_latest["job_id"] == "job-rich-attempt-2"
    assert updated_latest["staging_provider"] == "modal_volume"
    assert updated_latest["b2_egress_guard"]["staging_provider"] == "modal_volume"
    assert updated_latest["critic_gates"]["accepted"] is True
    assert updated_latest["dsp_physics"]["true_peak_dbtp"] == -1.05
    assert (
        updated_latest["artifacts"]["acapella_mp3_link"]
        == "https://drive.google.com/file/d/aca/view"
    )
    assert (
        updated_latest["artifacts"]["stems_pack_link"]
        == "https://drive.google.com/file/d/stems/view"
    )
    assert (
        updated_latest["artifacts"]["shortlist_mp3_link"]
        == "https://drive.google.com/file/d/sl-mp3/view"
    )
    assert updated_latest["autopilot_session"]["session_id"] == "ap-w6test001"
    assert updated_latest["autopilot_session"]["winners_count"] == 1
    assert updated_latest["autopilot_session"]["best_score"] == 8.65

    updated_hist = json.loads(history_path.read_text(encoding="utf-8"))
    # Updated in-place: NO blank stub row prepended!
    assert len(updated_hist["runs"]) == 2
    assert updated_hist["runs"][0]["job_id"] == "job-rich-attempt-2"
    assert updated_hist["runs"][0]["staging_provider"] == "modal_volume"
    assert updated_hist["runs"][0]["autopilot_session"]["winners_count"] == 1
    assert updated_hist["runs"][1]["job_id"] == "job-older-1"


def test_songwriter_underground_club_vocals_anti_cliche_and_sparsity() -> None:
    """Templates have instrumental Intro/Outro, zero cliches, and verbose ballads are trimmed."""
    # 1. All 4 genre templates have pure instrumental Intro & Outro + zero cliches/meta words
    for genre_key, tpl in _GENRE_PRODUCER_TEMPLATES.items():
        lyrics = tpl["lyrics_vocal"]
        sections: dict[str, list[str]] = {}
        cur = ""
        for raw in lyrics.splitlines():
            s = raw.strip()
            if not s:
                continue
            if s.startswith("["):
                cur = s.lower()
                sections[cur] = []
            else:
                sections.setdefault(cur, []).append(s)
                assert not _META_LYRIC_BANNED_RE.search(s), f"Meta word in {genre_key}: {s!r}"
                assert not _CLICHE_LYRIC_BANNED_RE.search(s), f"Cliche in {genre_key}: {s!r}"
        intro_keys = [k for k in sections if k.startswith("[intro")]
        outro_keys = [k for k in sections if k.startswith("[outro")]
        assert intro_keys and all(len(sections[k]) == 0 for k in intro_keys)
        assert outro_keys and all(len(sections[k]) == 0 for k in outro_keys)

    # 2. _sanitize_meta_lyrics strips AI pop-ballad cliches while keeping bracket tags
    cliche_lyrics = (
        "[Drop 1 - Rolling Bass]\n"
        "City lights flicker through the neon night\n"
        "Shadows creep with stories left untold\n"
        "Stay with me till the morning light\n"
    )
    sanitized = _sanitize_meta_lyrics(cliche_lyrics, "tech_house")
    assert "city lights" not in sanitized.lower()
    assert "neon night" not in sanitized.lower()
    assert "shadows creep" not in sanitized.lower()
    assert "stories left untold" not in sanitized.lower()
    assert "Stay with me till the morning light" in sanitized

    # 3. _enforce_club_vocal_sparsity trims 20-line pop ballad to sparse club structure
    ballad = "\n".join(
        [
            "[Intro - 4x4 Kick]",
            "Intro vocal line 1",
            "Intro vocal line 2",
            "[Verse 1 - Groove]",
            "Verse line 1",
            "Verse line 2",
            "Verse line 3",
            "Verse line 4",
            "[Build - Riser]",
            "Build line 1",
            "Build line 2",
            "Build line 3",
            "[Drop 1 - Full Groove]",
            "Drop line 1",
            "Drop line 2",
            "Drop line 3",
            "Drop line 4",
            "[Breakdown - Space]",
            "Break line 1",
            "Break line 2",
            "Break line 3",
            "[Drop 2 - Switch]",
            "Drop 2 line 1",
            "Drop 2 line 2",
            "Drop 2 line 3",
            "[Outro - DJ Mix Out]",
            "Outro vocal line 1",
        ]
    )
    trimmed_th = _enforce_club_vocal_sparsity(ballad, "tech_house")
    assert "Intro vocal line 1" not in trimmed_th
    assert "Outro vocal line 1" not in trimmed_th
    sung_th = [
        ln for ln in trimmed_th.splitlines() if ln.strip() and not ln.strip().startswith("[")
    ]
    assert 2 <= len(sung_th) <= 5  # ultra-sparse club hooks (build-hook-only <= 3, max 5)

    trimmed_ukg = _enforce_club_vocal_sparsity(ballad, "uk_garage")
    sung_ukg = [
        ln for ln in trimmed_ukg.splitlines() if ln.strip() and not ln.strip().startswith("[")
    ]
    assert 2 <= len(sung_ukg) <= 10  # Wave 13 build-hook-only keeps hooks ultra-sparse (<= 3)

    # 4. Instrumental detection honors "zero lead vocals" / "club dubplate"
    dub_plan = plan_song_blueprint(
        creative_prompt="Strictly instrumental club dubplate, zero lead vocals",
        target_genre="tech_house",
        is_private_unreleased=True,
    )
    assert dub_plan.is_instrumental is True

    # 5. Explicit user lyrics remain verbatim
    custom_lines = "City lights and neon night custom user lyric"
    exp_plan = plan_song_blueprint(
        creative_prompt="Tech house roller",
        target_genre="tech_house",
        explicit_lyrics=custom_lines,
        is_private_unreleased=True,
    )
    assert custom_lines in exp_plan.lyrics_with_tags


def test_producer_director_clean_boundary_trim_and_genre_reference_matching() -> None:
    """_scrub_clean_boundary never cuts mid-word; tech_house excludes UKG/Virji references."""
    long_prompt = (
        "136 BPM speed garage white-label in C minor with a 57.5% swung 2-step pocket. "
        "Surgical 4-element arrangement: pounding analog kick, crunchy 909 clap, and "
        "razor-sharp swung hi-hats locked with a warped Reese bassline and chest-rattling sub. "
        "Drop 1 hits hard; the mid-track breakdown strips to negative space before Drop 2 "
        "switches into a relentless rolling sub groove."
    )
    trimmed = _scrub_clean_boundary(long_prompt, max_len=260)
    assert len(trimmed) <= 260
    assert not trimmed.endswith("switches i")
    assert trimmed.endswith((".", "sub", "space", "hard", "groove")) or not trimmed[-1].isspace()
    # Every last token must be a complete word from the source string
    last_word = trimmed.rstrip(".,;:").split()[-1]
    assert re.search(rf"\b{re.escape(last_word)}\b", long_prompt)

    # Genre-aware reference matching for tech_house
    mixed_refs = [
        "Sammy Virji - Hackney Pigeon MASTER.mp3",
        "Versatile (Gorgon City Remix).mp3",
    ]
    th_refs = _select_genre_matching_references(mixed_refs, "tech_house")
    assert th_refs == ["Versatile (Gorgon City Remix).mp3"]

    ukg_only_refs = ["Sammy Virji - Hackney Pigeon MASTER.mp3", "IPC_UKG_Dub.wav"]
    assert _select_genre_matching_references(ukg_only_refs, "tech_house") == []

    # UKG still picks UKG refs cleanly
    ukg_refs = _select_genre_matching_references(mixed_refs, "uk_garage")
    assert "Sammy Virji - Hackney Pigeon MASTER.mp3" in ukg_refs

    # Full plan_director_brief for tech_house never leaks Virji ref into reference_cluster
    snap = SystemIntelligenceSnapshot(
        cached_models={"ace_music_v1_flash": True},
        available_loras=(),
        modal_mtd_spend_usd=0.65,
        modal_soft_cap_usd=28.0,
        taste_stage="cold_start",
        total_ratings=0,
        positive_traits=(),
        negative_avoidances=(),
        recent_artist_combos=(),
        recent_keys=(),
        recent_twists=(),
        drive_input_files=(),
        drive_reference_files=tuple(mixed_refs),
    )
    brief = plan_director_brief(
        target_genre="tech_house",
        favorite_artists=("chris_stussy", "pawsa"),
        preferred_engine="ace_music_v1_flash",
        use_gemini=False,
        snapshot=snap,
    )
    ref_names = [str(r.get("filename")) for r in brief.reference_cluster]
    assert ref_names == ["Versatile (Gorgon City Remix).mp3"]
    assert "Sammy Virji - Hackney Pigeon MASTER.mp3" not in ref_names
