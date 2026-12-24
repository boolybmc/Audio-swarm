"""Unit tests for the pure-Python ABC Melody Remixer, ACE Flash wiring, Autopilot & SheetSage2."""

from __future__ import annotations

import json
import re
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml

from packages.orchestrator.abc_remixer import (
    CONTOUR_STRATEGIES,
    INS_TRACK_MODES,
    REHARMONIZE_MODES,
    compute_recommended_max_duration,
    extract_abc_from_text,
    parse_abc_score,
    remix_abc_score,
    strip_abc_wrapper,
    wrap_abc_block,
)
from packages.orchestrator.abc_remixer import main as abc_remixer_main
from packages.orchestrator.adversarial_critic import (
    AdversarialCritique,
    CriticMutations,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.orchestrator.runner import run_cli_orchestration
from packages.workers.modal_worker import (
    MODAL_SHEETSAGE2_FUNCTION_NAME,
    MODAL_SHEETSAGE2_MERT_REPO,
    MODAL_SHEETSAGE2_REPO,
    MODAL_WARMUP_TARGETS,
    execute_modal_transcribe_audio_to_abc,
    execute_modal_warmup_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


SAMPLE_DUAL_TRACK_ABC = """X:1
T:Garage Vocal Hook
M:4/4
L:1/8
Q:1/4=130
K:Am
V: Vocal
"Am" A2 c2 e2 c2 | "F" c2 A2 F2 A2 | "C" G2 c2 e2 g2 | "G" d2 B2 G2 A2 |
"Am" A2 A2 c2 e2 | "Dm" f2 e2 d2 c2 | "F" A2 c2 d2 c2 | "E" B2 G2 E2 A2 |
V: Ins
"Am" A,2 E2 A2 E2 | "F" F,2 C2 F2 C2 | "C" C2 G2 c2 G2 | "G" G,2 D2 G2 D2 |
"Am" A,2 E2 A2 E2 | "Dm" D2 A2 d2 A2 | "F" F,2 C2 F2 C2 | "E" E,2 B,2 E2 B,2 |
"""

SAMPLE_SINGLE_TRACK_ABC = """X:1
T:Single Track Garage Melody
M:4/4
L:1/8
Q:1/4=128
K:Dm
"Dm" D2 F2 A2 F2 | "Bb" B2 A2 G2 F2 | "C" G2 A2 c2 G2 | "A" E2 G2 F2 D2 |
"Dm" D2 F2 A2 d2 | "Gm" G2 B2 d2 B2 | "C" c2 B2 A2 G2 | "Dm" F2 E2 D4 |
"""


def _build_32_bar_dual_track_abc() -> str:
    """Build a deterministic 32-bar dual-track (V: Vocal + V: Ins) score for perf testing."""
    vocal_phrase = [
        '"Am" A2 c2 e2 c2 |',
        '"F" c2 A2 F2 A2 |',
        '"C" G2 c2 e2 g2 |',
        '"G" d2 B2 G2 A2 |',
        '"Am" A2 A2 c2 e2 |',
        '"Dm" f2 e2 d2 c2 |',
        '"F" A2 c2 d2 c2 |',
        '"E" B2 G2 E2 A2 |',
    ]
    ins_phrase = [
        '"Am" A,2 E2 A2 E2 |',
        '"F" F,2 C2 F2 C2 |',
        '"C" C2 G2 c2 G2 |',
        '"G" G,2 D2 G2 D2 |',
        '"Am" A,2 E2 A2 E2 |',
        '"Dm" D2 A2 d2 A2 |',
        '"F" F,2 C2 F2 C2 |',
        '"E" E,2 B,2 E2 B,2 |',
    ]
    lines = [
        "X:1",
        "T:32 Bar Club Arrangement",
        "M:4/4",
        "L:1/8",
        "Q:1/4=132",
        "K:Am",
        "V: Vocal",
    ]
    for _ in range(4):
        lines.append(" ".join(vocal_phrase[:4]))
        lines.append(" ".join(vocal_phrase[4:]))
    lines.append("V: Ins")
    for _ in range(4):
        lines.append(" ".join(ins_phrase[:4]))
        lines.append(" ".join(ins_phrase[4:]))
    return "\n".join(lines) + "\n"


def _write_test_wav(path: Path, duration_sec: float = 4.0, sr: int = 48000) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16")
    return path


def _bar_durations(abc_text: str) -> list[Fraction]:
    parsed = parse_abc_score(abc_text)
    vocal = next((t for t in parsed.tracks if t.is_vocal), parsed.tracks[0])
    durs: list[Fraction] = []
    for bar in vocal.bars:
        total = Fraction(0)
        for tok in bar.tokens:
            if tok.kind in ("note", "chord_notes", "rest"):
                total += tok.duration
        durs.append(total)
    return durs


def _vocal_attack_pitches(abc_text: str) -> list[int]:
    parsed = parse_abc_score(abc_text)
    vocal = next((t for t in parsed.tracks if t.is_vocal), parsed.tracks[0])
    pitches: list[int] = []
    for bar in vocal.bars:
        for tok in bar.tokens:
            if (
                tok.kind in ("note", "chord_notes")
                and tok.midi is not None
                and not tok.is_tied_continuation
            ):
                pitches.append(tok.midi)
    return pitches


# ---------------------------------------------------------------------------
# 1. 1:1 Vocal Note-Attack / Syllable Count Preservation Across All Modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", CONTOUR_STRATEGIES)
@pytest.mark.parametrize("jitter", [0.0, 0.35])
def test_syllable_count_and_bar_duration_preserved_across_all_strategies(
    strategy: Any,
    jitter: float,
) -> None:
    orig_durs = _bar_durations(SAMPLE_DUAL_TRACK_ABC)
    orig_attacks = _vocal_attack_pitches(SAMPLE_DUAL_TRACK_ABC)

    res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy=strategy,
        core_similarity=0.30,
        variation_strength=0.75,
        rhythm_jitter=jitter,
        seed=42,
    )

    assert res.syllable_count_preserved is True
    assert res.similarity_report.dialect_valid is True
    assert res.similarity_report.dialect_issues == ()
    assert res.similarity_report.vocal_note_attacks_original == len(orig_attacks)
    assert res.similarity_report.vocal_note_attacks_remixed == len(orig_attacks)

    # Bar durations must stay strictly invariant even when rhythm_jitter redistributes ticks
    assert _bar_durations(res.remixed_abc) == orig_durs


def test_single_track_abc_and_wrapper_roundtrip() -> None:
    wrapped = wrap_abc_block(SAMPLE_SINGLE_TRACK_ABC)
    assert wrapped.startswith("<abc>\n")
    assert wrapped.endswith("\n</abc>")
    assert strip_abc_wrapper(wrapped).startswith("X:1")
    assert extract_abc_from_text(f"Intro text\n{wrapped}\nOutro") is not None

    res = remix_abc_score(wrapped, contour_strategy="arch_climax", seed=7)
    assert res.syllable_count_preserved is True
    assert res.similarity_report.dialect_valid is True
    assert "V: Ins" not in res.remixed_abc


# ---------------------------------------------------------------------------
# 2. core_preserving: Cadence Lock & Monotonic core_similarity Response
# ---------------------------------------------------------------------------


def test_core_preserving_keeps_cadences_and_is_monotonic_with_core_similarity() -> None:
    orig_pitches = _vocal_attack_pitches(SAMPLE_DUAL_TRACK_ABC)

    low_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy="core_preserving",
        core_similarity=0.10,
        variation_strength=0.85,
        seed=101,
    )
    mid_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy="core_preserving",
        core_similarity=0.50,
        variation_strength=0.85,
        seed=101,
    )
    high_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy="core_preserving",
        core_similarity=0.90,
        variation_strength=0.85,
        seed=101,
    )

    def _match_rate(abc: str) -> float:
        remixed = _vocal_attack_pitches(abc)
        return sum(1 for a, b in zip(orig_pitches, remixed, strict=True) if a == b) / len(
            orig_pitches
        )

    low_match = _match_rate(low_res.remixed_abc)
    mid_match = _match_rate(mid_res.remixed_abc)
    high_match = _match_rate(high_res.remixed_abc)

    assert low_match <= mid_match <= high_match
    assert high_match > low_match

    # Phrase-ending cadence notes (bar 4 end & bar 8 end) remain tonic-anchored
    for res in (low_res, mid_res, high_res):
        pitches = _vocal_attack_pitches(res.remixed_abc)
        # Key is Am (tonic pitch class 9 = A); final cadence note stays on tonic PC
        assert pitches[-1] % 12 == orig_pitches[-1] % 12


# ---------------------------------------------------------------------------
# 3. auto_contrast: 4-Gram Overlap Reduction & Deterministic Seed Reproducibility
# ---------------------------------------------------------------------------


def test_auto_contrast_reduces_overlap_and_is_seed_deterministic() -> None:
    res_a = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy="auto_contrast",
        variation_strength=0.85,
        seed=42,
    )
    res_b = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy="auto_contrast",
        variation_strength=0.85,
        seed=42,
    )
    res_diff_seed = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        contour_strategy="auto_contrast",
        variation_strength=0.85,
        seed=99,
    )

    assert res_a.remixed_abc == res_b.remixed_abc
    rep_a = {k: v for k, v in res_a.similarity_report.to_dict().items() if k != "elapsed_ms"}
    rep_b = {k: v for k, v in res_b.similarity_report.to_dict().items() if k != "elapsed_ms"}
    assert rep_a == rep_b
    assert res_a.remixed_abc != res_diff_seed.remixed_abc

    # Target Pearson r <= 0.45 and substantially reduced 4-gram pitch overlap
    assert res_a.similarity_report.contour_correlation <= 0.45
    assert res_a.similarity_report.pitch_4gram_overlap_ratio < 0.50


# ---------------------------------------------------------------------------
# 4. Harmonic & Accompaniment Modes + CLI
# ---------------------------------------------------------------------------


def test_reharmonize_modes_and_ins_track_modes() -> None:
    # color_substitute upgrades plain triads while keeping root motion
    color_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        reharmonize_mode="color_substitute",
        ins_track_mode="clear_to_rests",
        seed=42,
    )
    assert color_res.similarity_report.chord_change_ratio > 0.0
    assert any(tok in color_res.remixed_abc for tok in ('"Am7"', '"Fmaj7"', '"Cmaj7"', '"G6"'))

    # functional_reharm substitutes non-cadence chords while locking cadence bars
    func_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        reharmonize_mode="functional_reharm",
        ins_track_mode="keep_original",
        seed=42,
    )
    assert func_res.similarity_report.chord_change_ratio > 0.0
    assert func_res.similarity_report.dialect_valid is True

    # strip_chords_melody_only removes all inline chord symbols
    strip_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        reharmonize_mode="strip_chords_melody_only",
        ins_track_mode="clear_to_rests",
        seed=42,
    )
    assert '"' not in strip_res.remixed_abc
    assert strip_res.similarity_report.chord_change_ratio == 1.0

    # ins_track_mode="clear_to_rests" replaces V: Ins notes with measure-aligned rests
    parsed_cleared = parse_abc_score(color_res.remixed_abc)
    ins_track = next(t for t in parsed_cleared.tracks if not t.is_vocal)
    assert len(ins_track.bars) == 8
    for bar in ins_track.bars:
        assert all(tok.kind != "note" and tok.kind != "chord_notes" for tok in bar.tokens)
        assert any(tok.kind == "rest" for tok in bar.tokens)

    # ins_track_mode="recompose_riff" writes pitched riff tokens in V: Ins
    riff_res = remix_abc_score(
        SAMPLE_DUAL_TRACK_ABC,
        ins_track_mode="recompose_riff",
        seed=42,
    )
    parsed_riff = parse_abc_score(riff_res.remixed_abc)
    ins_riff = next(t for t in parsed_riff.tracks if not t.is_vocal)
    assert any(tok.kind == "note" for bar in ins_riff.bars for tok in bar.tokens)
    assert all(m in REHARMONIZE_MODES for m in ("keep_chords", "color_substitute"))
    assert all(m in INS_TRACK_MODES for m in ("clear_to_rests", "keep_original", "recompose_riff"))


def test_abc_remixer_cli_invocation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    in_file = tmp_path / "input.abc"
    out_file = tmp_path / "output.abc"
    in_file.write_text(SAMPLE_DUAL_TRACK_ABC, encoding="utf-8")

    rc = abc_remixer_main(
        [
            "--in",
            str(in_file),
            "--out",
            str(out_file),
            "--strategy",
            "core_preserving",
            "--core-similarity",
            "0.30",
            "--seed",
            "42",
            "--json",
        ]
    )
    assert rc == 0
    assert out_file.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["syllable_count_preserved"] is True
    assert payload["similarity_report"]["dialect_valid"] is True
    assert payload["recommended_max_duration"] > 0.0


# ---------------------------------------------------------------------------
# 5. recommended_max_duration Accuracy & <30 ms CPU Runtime on 32-Bar Score
# ---------------------------------------------------------------------------


def test_recommended_max_duration_accuracy_and_32bar_runtime_under_30ms() -> None:
    # 8 bars in 4/4 at Q:1/4=120 => 8 * 4 beats = 32 beats = 16.0 seconds
    abc_4_4 = (
        "X:1\nT:Meter 4/4\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\n"
        "C2 D2 E2 F2 | G2 A2 B2 c2 | c2 B2 A2 G2 | F2 E2 D2 C2 |\n"
        "C2 D2 E2 F2 | G2 A2 B2 c2 | c2 B2 A2 G2 | F2 E2 D2 C2 |\n"
    )
    assert compute_recommended_max_duration(parse_abc_score(abc_4_4)) == pytest.approx(
        16.0, abs=0.1
    )

    # 8 bars in 3/4 at Q:1/4=120 => 8 * 3 beats = 24 beats = 12.0 seconds
    abc_3_4 = (
        "X:1\nT:Meter 3/4\nM:3/4\nL:1/8\nQ:1/4=120\nK:C\n"
        "C2 D2 E2 | F2 G2 A2 | B2 c2 B2 | A2 G2 F2 |\n"
        "E2 D2 C2 | D2 E2 F2 | G2 A2 B2 | c6 |\n"
    )
    assert compute_recommended_max_duration(parse_abc_score(abc_3_4)) == pytest.approx(
        12.0, abs=0.1
    )

    # 4 bars in 6/8 at Q:3/8=120 => 4 * 2 dotted-quarter beats = 8 beats = 4.0 seconds
    abc_6_8 = (
        "X:1\nT:Meter 6/8\nM:6/8\nL:1/8\nQ:3/8=120\nK:G\n"
        "G A B c B A | G F E D E F | G A B c d B | A G F G3 |\n"
    )
    assert compute_recommended_max_duration(parse_abc_score(abc_6_8)) == pytest.approx(4.0, abs=0.1)

    # 32-bar dual-track performance benchmark: strictly <30 ms on CPU
    score_32 = _build_32_bar_dual_track_abc()
    # Warm up JIT/regex caches once, then time the 32-bar remix
    _ = remix_abc_score(score_32, contour_strategy="core_preserving", seed=1)
    t0 = time.perf_counter()
    res_32 = remix_abc_score(
        score_32,
        contour_strategy="core_preserving",
        core_similarity=0.30,
        reharmonize_mode="functional_reharm",
        ins_track_mode="clear_to_rests",
        rhythm_jitter=0.20,
        seed=42,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_32.similarity_report.total_bars == 32
    assert res_32.syllable_count_preserved is True
    assert elapsed_ms < 30.0, (
        f"Expected <30 ms CPU runtime on 32-bar score, got {elapsed_ms:.2f} ms"
    )


# ---------------------------------------------------------------------------
# 6. Runner Integration (`ACE Music V1 Flash` + CPU ABC Remixing)
# ---------------------------------------------------------------------------


def test_runner_remixes_abc_on_cpu_before_ace_music_v1_flash(tmp_path: Path) -> None:
    input_wav = _write_test_wav(tmp_path / "hook_source.wav", duration_sec=4.0)
    captured: dict[str, Any] = {}

    from packages.mcp_gdrive_byos.drive_client import DriveFileEntry

    class _FakeDrive:
        def list_input_tracks(self, *, folder_id: str | None = None) -> list[DriveFileEntry]:
            return [
                DriveFileEntry(
                    file_id="drv-1",
                    name="hook_source.wav",
                    mime_type="audio/wav",
                    size_bytes=input_wav.stat().st_size,
                    web_view_link="https://drive.google.com/file/d/drv-1/view",
                )
            ]

        def resolve_input_file(self, filename: str, *, file_id: str | None = None) -> Any:
            return DriveFileEntry(
                file_id="drv-1",
                name=filename,
                mime_type="audio/wav",
                size_bytes=input_wav.stat().st_size,
            )

        def find_file_in_input(self, filename: str) -> Any:
            return self.resolve_input_file(filename)

        def get_file_metadata(self, file_id: str) -> Any:
            return self.resolve_input_file("hook_source.wav", file_id=file_id)

        def download_file(self, file_id: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(input_wav.read_bytes())
            return dest

        def download_track(
            self,
            file_id: str,
            dest: Path,
            *,
            rights_attestation_confirmed: bool = False,
        ) -> tuple[Path, str]:
            out = self.download_file(file_id, dest)
            return out, "a" * 64

        def upload_master(self, local_path: Path, *, remote_name: str | None = None) -> Any:
            return DriveFileEntry(
                file_id=f"out-{local_path.suffix}",
                name=remote_name or local_path.name,
                mime_type="audio/aiff" if local_path.suffix == ".aiff" else "audio/mpeg",
                size_bytes=local_path.stat().st_size if local_path.is_file() else 0,
                web_view_link=f"https://drive.google.com/file/d/out-{local_path.suffix}/view",
            )

        def upload_output(
            self, local_path: Path, *, remote_name: str | None = None, **kwargs: Any
        ) -> Any:
            return self.upload_master(local_path, remote_name=remote_name)

    class _FakeB2:
        provider = "b2"

        def __init__(self) -> None:
            self.blobs: dict[str, bytes] = {}
            self.config = type(
                "Cfg",
                (),
                {
                    "access_key_id": "k",
                    "secret_access_key": "s",
                    "bucket_name": "b",
                    "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
                    "region_name": "us-west-004",
                    "provider": "b2",
                },
            )()

        def upload_file(self, local_path: Path, remote_key: str, **kwargs: Any) -> str:
            self.blobs[remote_key] = local_path.read_bytes()
            return remote_key

        def download_file(self, remote_key: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(self.blobs[remote_key])
            return dest

    class _FakeStore:
        def __init__(self) -> None:
            self.tickets: list[Any] = []

        def apply_schema(self) -> None:
            return None

        def seed_genre_recipes(self, recipes: Any = None) -> int:
            return 0

        def upsert_genre_recipe(self, recipe: Any) -> Any:
            return recipe

        def upsert_track_manifest(self, manifest: Any) -> Any:
            return manifest

        def upsert_dsp_report(self, report: Any) -> Any:
            return report

        def upsert_job_ticket(self, ticket: Any) -> Any:
            self.tickets.append(ticket)
            return ticket

        def acquire_job_lease(self, job_id: Any, *, owner: str, ttl_seconds: int = 900) -> Any:
            return self.tickets[-1] if self.tickets else None

        def release_job_lease(self, job_id: Any, *, owner: str) -> None:
            return None

        def acquire_lease(self, *args: Any, **kwargs: Any) -> Any:
            return self.tickets[-1] if self.tickets else True

        def release_lease(self, *args: Any, **kwargs: Any) -> None:
            return None

        def list_recipes(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def get_genre_recipes(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def query_similar_recipes(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def record_reward_event(self, *args: Any, **kwargs: Any) -> None:
            return None

        def record_critic_reward(self, *args: Any, **kwargs: Any) -> None:
            return None

        def log_critic_reward(self, *args: Any, **kwargs: Any) -> None:
            return None

        def list_recent_rewards(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

    fake_b2 = _FakeB2()

    def _fake_modal_synth(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        out_key = str(kwargs["b2_output_key"])
        fake_b2.blobs[out_key] = input_wav.read_bytes()
        return {
            "b2_output_key": out_key,
            "compute_tier": "modal_l4",
            "engine_used": "ace_music_v1_flash",
            "gpu_type": "L4",
            "model_mode": "ace_music_v1_flash_gpu",
            "is_fallback": False,
            "checkpoint": "ACE-Music/ACE-Music-V1-Flash",
            "elapsed_sec": 1.2,
        }

    result = run_cli_orchestration(
        filename="hook_source.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="ace_music_v1_flash",
        abc_score=SAMPLE_DUAL_TRACK_ABC,
        abc_contour_strategy="auto_contrast",
        abc_reharmonize_mode="color_substitute",
        abc_ins_track_mode="clear_to_rests",
        abc_seed=77,
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        palettes_json_path=tmp_path / "sound_palettes.json",
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        b2_client=fake_b2,  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        modal_synth_invoker=_fake_modal_synth,
        scratch_base_dir=tmp_path / "scratch",
        env={},
    )

    assert result.ticket.status == "completed"
    cond = captured["conditioning"]
    assert cond["abc_score"].startswith("<abc>\n")
    assert cond["abc_score"].endswith("\n</abc>")
    assert cond["recommended_max_duration"] == pytest.approx(14.77, abs=0.2)
    assert captured["synthesis_request"]["duration_sec"] == pytest.approx(14.77, abs=0.2)
    assert cond["abc_remix_telemetry"]["dialect_valid"] is True
    assert result.ticket.output_artifacts["abc_remix_strategy"] == "auto_contrast"


# ---------------------------------------------------------------------------
# 7. Autopilot Critic `timid_remix` ABC Mutation at $0 Extra GPU Cost
# ---------------------------------------------------------------------------


def test_autopilot_mutates_abc_on_timid_remix_at_zero_extra_gpu_cost(tmp_path: Path) -> None:
    seen_attempts: list[dict[str, Any]] = []

    def _exec(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_attempts.append(dict(params))
        return AttemptRunOutcome(
            job_id=f"job-a{params['attempt']}",
            audio_path=None,
            is_fallback=False,
            estimated_cost_usd=0.05,
            clap2_anchor_sim=0.97 if params["attempt"] == 1 else 0.78,
            engine_used="ace_music_v1_flash",
            model_mode="ace_music_v1_flash_gpu",
        )

    def _critic(outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        if params["attempt"] == 1:
            return AdversarialCritique(
                groove_pocket=8.4,
                transformation_originality=5.5,
                mix_artifact_audit=8.5,
                arrangement_energy_arc=8.0,
                dj_playability=8.4,
                weak_section_start_sec=None,
                overall_score=7.6,
                pass_threshold=8.5,
                passed=False,
                hard_red_flags=("timid_remix",),
                harsh_verdict="Timid remix (CLAP2 0.97 > 0.94); push harmonic & melodic contrast.",
                mutations=CriticMutations(
                    pre_clean_vocals=False,
                    remix_strength=0.82,
                    retake_at_sec=None,
                    chain_mrt3_role=None,
                    prompt_addendum="Push vocal hook contour away from original.",
                ),
                scorer_source="offline_heuristic_dsp",
            )
        return AdversarialCritique(
            groove_pocket=9.0,
            transformation_originality=8.9,
            mix_artifact_audit=8.8,
            arrangement_energy_arc=8.9,
            dj_playability=9.1,
            weak_section_start_sec=None,
            overall_score=8.94,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="Strong transformation with locked UKG pocket.",
            mutations=CriticMutations(
                pre_clean_vocals=False,
                remix_strength=0.82,
                retake_at_sec=None,
                chain_mrt3_role=None,
                prompt_addendum="",
            ),
            scorer_source="offline_heuristic_dsp",
        )

    cfg = AutopilotSessionConfig(
        filenames=("hook.mp3",),
        target_genre="uk_garage",
        engine="ace_music_v1_flash",
        target_tracks=1,
        max_attempts=3,
        abc_score=SAMPLE_DUAL_TRACK_ABC,
        abc_contour_strategy="core_preserving",
        abc_core_similarity=0.35,
        abc_reharmonize_mode="keep_chords",
        abc_seed=42,
        summary_path=tmp_path / "SUMMARY.md",
        digest_path=tmp_path / "autopilot_digest.json",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
        taste_memory_path=tmp_path / "taste_memory.json",
    )

    res = run_autopilot_session(
        cfg,
        attempt_executor=_exec,
        critic_evaluator=_critic,
        modal_monthly_spend_usd=0.0,
        env={},
    )

    assert res.status == "completed"
    assert len(seen_attempts) == 2
    a1, a2 = seen_attempts[0], seen_attempts[1]
    assert a2["abc_seed"] != a1["abc_seed"]
    assert a2["abc_core_similarity"] < a1["abc_core_similarity"]
    assert a2["abc_reharmonize_mode"] == "functional_reharm"
    assert a2["abc_score"] != a1["abc_score"]
    # Recorded $0 extra GPU cost on the attempt 1 mutation telemetry
    a1_record = res.digest["tracks"][0]["attempts"][0]
    assert a1_record["abc_mutated_for_next"]["extra_gpu_cost_usd"] == 0.0
    assert a1_record["abc_mutated_for_next"]["next_reharmonize_mode"] == "functional_reharm"


# ---------------------------------------------------------------------------
# 8. SheetSage2 Warmup Workflow & Optional Audio-to-ABC Modal Hook
# ---------------------------------------------------------------------------


def test_warmup_modal_weights_accepts_sheetsage2_and_transcribe_hook_works_offline(
    tmp_path: Path,
) -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "warmup_modal_weights.yml"
    wf_parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    triggers = wf_parsed.get("on", wf_parsed.get(True, {}))
    assert "schedule" not in triggers
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert len(inputs) <= 25
    assert "sheetsage2" in inputs["target"]["options"]
    assert "sheetsage2" in MODAL_WARMUP_TARGETS
    assert MODAL_SHEETSAGE2_FUNCTION_NAME == "transcribe_audio_to_abc"

    # Verify execute_modal_warmup_weights(target="sheetsage2") downloads both repos
    downloaded: list[tuple[str, Path]] = []

    def _fake_dl(repo_id: str, dest: Path, token: str | None) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "weights.bin").write_bytes(b"ok")
        downloaded.append((repo_id, dest))

    inv = execute_modal_warmup_weights(
        target="sheetsage2",
        cache_dir=tmp_path / "models_cache",
        hf_downloader=_fake_dl,
    )
    assert [r for r, _ in downloaded] == [MODAL_SHEETSAGE2_REPO, MODAL_SHEETSAGE2_MERT_REPO]
    assert inv["warmup_results"] == {"sheetsage2": "cached"}
    assert inv["models"]["sheetsage2"]["cached"] is True
    assert "CC-BY-NC-4.0" in inv["models"]["sheetsage2"]["license_notice"]

    # Verify offline Audio-to-ABC hook produces valid full & melody ABC scores
    wav = _write_test_wav(tmp_path / "phrase.wav", duration_sec=4.0)
    full_res = execute_modal_transcribe_audio_to_abc(
        audio_path=wav,
        mode="full",
        cache_dir=tmp_path / "models_cache",
    )
    assert full_res["mode"] == "full"
    assert full_res["is_fallback"] is True
    assert "V: Vocal" in full_res["abc_score"]
    assert "V: Ins" in full_res["abc_score"]
    remixed_from_transcribed = remix_abc_score(full_res["abc_score"], seed=42)
    assert remixed_from_transcribed.syllable_count_preserved is True
    assert remixed_from_transcribed.similarity_report.dialect_valid is True

    melody_res = execute_modal_transcribe_audio_to_abc(
        audio_path=wav,
        mode="melody",
        cache_dir=tmp_path / "models_cache",
    )
    assert melody_res["mode"] == "melody"
    assert "V: Vocal" in melody_res["abc_score"]
    assert "V: Ins" not in melody_res["abc_score"]
    assert re.search(r"(?m)^K:", melody_res["abc_score"])


def test_acemusic_flash_cli_strips_abc_wrapper_and_uses_recommended_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from packages.workers import modal_worker as mw

    model_dir = tmp_path / "ace-music-v1-flash"
    model_dir.mkdir(parents=True, exist_ok=True)
    source_wav = _write_test_wav(tmp_path / "src.wav", duration_sec=2.0)
    out_wav = tmp_path / "out.wav"

    captured_cmds: list[list[str]] = []
    captured_score_text: list[str] = []

    def _fake_which(name: str) -> str | None:
        return "/usr/local/bin/acemusic" if name == "acemusic" else None

    def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
        captured_cmds.append(list(cmd))
        if len(cmd) >= 2 and cmd[1] == "run":
            if "--score" in cmd:
                score_path = Path(cmd[cmd.index("--score") + 1])
                captured_score_text.append(score_path.read_text(encoding="utf-8"))
            if "-o" in cmd:
                target_out = Path(cmd[cmd.index("-o") + 1])
                target_out.write_bytes(source_wav.read_bytes())
        return type("Proc", (), {"returncode": 0, "stdout": "{}", "stderr": ""})()

    monkeypatch.setattr(mw.shutil, "which", _fake_which)
    monkeypatch.setattr(mw.subprocess, "run", _fake_run)

    remixed = remix_abc_score(SAMPLE_DUAL_TRACK_ABC, seed=42)
    ok, fb_reason, mode, ckpt = mw._run_acemusic_flash_cli(
        acemusic_bin="/usr/local/bin/acemusic",
        checkpoint_id=mw.MODAL_ACE_MUSIC_FLASH_REPO,
        prompt="uk garage vocal club track",
        source_wav_path=source_wav,
        output_wav_path=out_wav,
        model_dir=model_dir,
        duration_sec=120.0,
        retake_at_sec=None,
        conditioning={
            "abc_score": remixed.to_wrapped_abc(),
            "recommended_max_duration": remixed.recommended_max_duration,
        },
    )

    assert ok is True
    assert fb_reason is None
    assert mode == "ace_music_v1_flash_gpu"
    assert ckpt == mw.MODAL_ACE_MUSIC_FLASH_REPO
    run_cmd = next(c for c in captured_cmds if len(c) >= 2 and c[1] == "run")
    assert "--score" in run_cmd
    dur_val = float(run_cmd[run_cmd.index("--duration") + 1])
    assert dur_val == pytest.approx(remixed.recommended_max_duration, abs=0.05)
    assert len(captured_score_text) == 1
    assert "<abc>" not in captured_score_text[0]
    assert "</abc>" not in captured_score_text[0]
    assert captured_score_text[0].startswith("X:1")
