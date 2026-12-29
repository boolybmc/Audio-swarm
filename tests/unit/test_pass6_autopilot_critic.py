"""Deterministic offline unit tests for Pass 6: RoFormer Fix, Auto-Deploy, Taste Memory,
Harsh 5-Axis Adversarial Critic, Bounded Autopilot Loop, Shortlist Upload, & Workflow."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]
from google.oauth2.credentials import Credentials

import packages.workers.modal_worker as modal_worker_module
from packages.mcp_gdrive_byos import GoogleDriveBYOSClient
from packages.orchestrator.adversarial_critic import (
    ADVERSARIAL_CRITIC_JSON_SCHEMA,
    AdversarialCritique,
    CriticMutations,
    clamp_remix_strength,
    evaluate_adversarial_critic,
)
from packages.orchestrator.autopilot_producer import (
    AttemptRunOutcome,
    AutopilotSessionConfig,
    run_autopilot_session,
)
from packages.orchestrator.taste_memory import (
    TasteMemoryStore,
    load_producer_taste_profile,
    summarize_taste_context,
)
from packages.orchestrator.taste_memory import (
    main as taste_memory_main,
)
from packages.workers import StrictNeuralExecutionError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_club_wav(path: Path, *, bpm: float = 132.0, duration_sec: float = 12.0) -> Path:
    sr = 48000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    env = np.full(n, 0.30, dtype=np.float64)
    env[int(0.25 * n) : int(0.60 * n)] = 0.85
    env[int(0.60 * n) : int(0.75 * n)] = 0.20
    env[int(0.75 * n) :] = 0.90
    beat_period = 60.0 / bpm
    kick = np.zeros(n, dtype=np.float64)
    bt = 0.0
    while bt < duration_sec:
        s_idx = int(bt * sr)
        length = min(int(0.06 * sr), n - s_idx)
        if length > 0:
            decay = np.exp(-np.linspace(0.0, 12.0, length))
            lt = np.arange(length, dtype=np.float64) / float(sr)
            kick[s_idx : s_idx + length] += 0.45 * decay * np.sin(2.0 * np.pi * 88.0 * lt)
        bt += beat_period
    sub = 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
    lead_l = 0.14 * np.sin(2.0 * np.pi * 440.0 * t)
    lead_r = 0.14 * np.sin(2.0 * np.pi * 523.25 * t)
    stereo = np.column_stack([(sub + kick + lead_l) * env, (sub + kick + lead_r) * env]).astype(
        np.float32
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")
    return path


def test_pass6_roformer_surgery_image_and_deploy_modal_autodeploy() -> None:
    """Confirm surgery_image chains audioread + Separator check & deploy_modal auto-deploys."""
    worker_src = (REPO_ROOT / "packages" / "workers" / "modal_worker.py").read_text(
        encoding="utf-8"
    )
    assert '"audioread"' in worker_src
    assert '"rotary-embedding-torch"' in worker_src
    assert '"ml-collections"' in worker_src
    assert "from audio_separator.separator import Separator; print(Separator)" in worker_src
    assert re.search(
        r"separate_stems_roformer\s*=\s*app\.function\([^)]*image=surgery_image",
        worker_src,
        flags=re.DOTALL,
    )
    assert re.search(
        r"warmup_model_weights\s*=\s*app\.function\([^)]*image=surgery_image",
        worker_src,
        flags=re.DOTALL,
    )
    assert modal_worker_module.MODAL_DEFAULT_TIMEOUT_SEC == 600
    assert modal_worker_module.MODAL_STARTUP_TIMEOUT_SEC == 300

    deploy_wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "deploy_modal.yml").read_text(encoding="utf-8")
    )
    triggers = deploy_wf.get("on", deploy_wf.get(True, {}))
    assert "schedule" not in triggers
    assert "workflow_dispatch" in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert "packages/workers/modal_worker.py" in triggers["push"]["paths"]
    assert "packages/workers/music_skill_bridge.py" in triggers["push"]["paths"]
    assert deploy_wf["concurrency"]["cancel-in-progress"] is False


def test_producer_taste_profile_and_keep_kill_memory_cli_and_neon(tmp_path: Path) -> None:
    """Verify producer_taste.yaml bounds, Keep/Kill JSON cap=50, parameterized Neon & CLI."""
    profile = load_producer_taste_profile(REPO_ROOT / "config" / "producer_taste.yaml")
    assert profile.pass_score_threshold == pytest.approx(8.5)
    assert profile.default_max_attempts == 4
    assert profile.max_attempts_cap == 5
    assert profile.clamp_max_attempts(99) == 5
    assert profile.clamp_max_attempts(0) == 1
    assert profile.default_target_tracks == 2
    assert profile.max_target_tracks_cap == 3
    assert profile.clamp_target_tracks(10) == 3
    assert profile.default_session_budget_cap_usd == pytest.approx(1.50)
    assert profile.timid_remix_clap2_threshold == pytest.approx(0.94)
    assert "timid_remix" in profile.hard_red_flags
    assert "vocal_bleed" in profile.hard_red_flags
    assert "metallic_artifacts" in profile.hard_red_flags

    # Capture parameterized SQL executed against mocked Neon cursor
    executed_sql: list[tuple[str, Any]] = []

    class _FakeCursor:
        def execute(self, sql: str, params: Any = None) -> None:
            executed_sql.append((sql, params))

        def fetchall(self) -> list[Any]:
            return []

    def _neon_runner(fn: Any) -> Any:
        return fn(_FakeCursor())

    json_path = tmp_path / "docs" / "taste_memory.json"
    store = TasteMemoryStore(json_path=json_path, dsn="", neon_runner=_neon_runner, max_entries=50)

    # Record 55 entries -> capped at latest 50 & secret scrubbed
    for idx in range(55):
        store.record_feedback(
            job_id=f"job-{idx:03d}",
            track_filename=f"track_{idx:03d}.mp3",
            verdict="keep" if idx % 2 == 0 else "kill",
            target_genre="uk_garage",
            critic_score=8.9 if idx % 2 == 0 else 6.1,
            notes=f"Note {idx} with secret ghp_supersecret1234567890",
            remix_strength=0.72,
            recorded_utc=f"2026-12-20T00:{idx:02d}:00Z",
        )

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(doc["entries"]) == 50
    assert doc["entries"][0]["job_id"] == "job-054"
    raw_txt = json_path.read_text(encoding="utf-8")
    assert "ghp_supersecret1234567890" not in raw_txt
    assert "<redacted>" in raw_txt
    assert any(
        "INSERT INTO producer_taste_memory" in sql and "%s" in sql for sql, _ in executed_sql
    )

    # CLI `record` + `summarize_taste_context(limit=20)`
    cli_json = tmp_path / "docs" / "taste_cli.json"
    rc = taste_memory_main(
        [
            "record",
            "--job-id",
            "job-cli-1",
            "--filename",
            "ukg_roller.mp3",
            "--verdict",
            "keep",
            "--genre",
            "uk_garage",
            "--critic-score",
            "9.1",
            "--notes",
            "Heavy sub weight and skippy 2-step hats",
            "--remix-strength",
            "0.78",
            "--json-path",
            str(cli_json),
        ]
    )
    assert rc == 0
    summary = summarize_taste_context(limit=20, json_path=cli_json, dsn="")
    assert "1 KEEP" in summary
    assert "ukg_roller.mp3" in summary


def test_adversarial_critic_privacy_gate_timid_remix_and_gemini_schema(tmp_path: Path) -> None:
    """Verify 5-axis critic: privacy wall, timid_remix red flag, Gemini upload & clamping."""
    wav_path = _make_club_wav(tmp_path / "cand.wav", bpm=132.0, duration_sec=12.0)

    # 1. Privacy wall: is_private_unreleased=True NEVER calls Gemini client
    called_gemini = False

    class _SpyClient:
        class files:
            @staticmethod
            def upload(**_kwargs: Any) -> Any:
                nonlocal called_gemini
                called_gemini = True
                return MagicMock(uri="https://files/x", mime_type="audio/mpeg", name="files/x")

        class interactions:
            @staticmethod
            def create(**_kwargs: Any) -> Any:
                nonlocal called_gemini
                called_gemini = True
                return MagicMock(output_text="{}")

    private_res = evaluate_adversarial_critic(
        wav_path,
        target_genre="uk_garage",
        is_private_unreleased=True,
        clap2_anchor_sim=0.96,  # > 0.94 -> MUST flag timid_remix and fail!
        current_remix_strength=0.55,
        gemini_client=_SpyClient(),
    )
    assert called_gemini is False
    assert private_res.scorer_source == "deterministic_offline_dsp"
    assert "timid_remix" in private_res.hard_red_flags
    assert private_res.passed is False
    assert 0.25 <= private_res.mutations.remix_strength <= 0.92
    assert private_res.mutations.remix_strength > 0.55

    # 2. Public audio uses gemini-3.5-flash-lite upload + strict JSON schema + cleans up file
    deleted_files: list[str] = []
    captured_req: dict[str, Any] = {}

    class _MockGeminiClient:
        class files:
            @staticmethod
            def upload(file: str) -> Any:
                from types import SimpleNamespace

                captured_req["uploaded_file"] = file
                return SimpleNamespace(
                    uri="https://generativelanguage.googleapis.com/v1beta/files/abc",
                    mime_type="audio/mpeg",
                    name="files/abc",
                )

            @staticmethod
            def delete(name: str) -> None:
                deleted_files.append(name)

        class interactions:
            @staticmethod
            def create(**kwargs: Any) -> Any:
                captured_req.update(kwargs)
                payload = {
                    "groove_pocket": 9.0,
                    "transformation_originality": 8.8,
                    "mix_artifact_audit": 8.9,
                    "arrangement_energy_arc": 8.6,
                    "weak_section_start_sec": None,
                    "dj_playability": 9.1,
                    "hard_red_flags": [],
                    "harsh_verdict": "PASS: Tight UKG roller ready for club rotation.",
                    "mutations": {
                        "pre_clean_vocals": False,
                        "remix_strength": 1.40,  # out-of-bounds -> must clamp to 0.92
                        "retake_at_sec": None,
                        "chain_mrt3_role": None,
                        "prompt_addendum": "",
                    },
                }
                return MagicMock(output_text=json.dumps(payload))

    public_res = evaluate_adversarial_critic(
        wav_path,
        target_genre="uk_garage",
        is_private_unreleased=False,
        clap2_anchor_sim=0.82,
        current_remix_strength=0.70,
        env={"GEMINI_API_KEY": "test-key"},
        gemini_client=_MockGeminiClient(),
    )
    assert captured_req["model"] == "gemini-3.5-flash-lite"
    assert captured_req["response_format"]["schema"] == ADVERSARIAL_CRITIC_JSON_SCHEMA
    assert deleted_files == ["files/abc"]
    assert public_res.scorer_source == "gemini_3_5_flash_lite"
    assert public_res.overall_score >= 8.5
    assert public_res.passed is True
    assert public_res.mutations.remix_strength == pytest.approx(0.92)
    assert clamp_remix_strength(0.05) == pytest.approx(0.25)
    assert clamp_remix_strength(0.99) == pytest.approx(0.92)


def test_autopilot_loop_mutations_shortlist_upload_and_circuit_breakers(tmp_path: Path) -> None:
    """Verify Generate->Critique->Mutate loop, Shortlist folder auto-create, & all 3 breakers."""
    aiff_file = tmp_path / "winner.aiff"
    mp3_file = tmp_path / "winner.mp3"
    aiff_file.write_bytes(b"FORM-AIFF-MASTER")
    mp3_file.write_bytes(b"ID3-MP3-MASTER")

    # Mock Google Drive auto-creating Audio-swarm/Shortlist and uploading AIFF + MP3
    created_folders: list[str] = []
    uploaded_names: list[str] = []

    def drive_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(
                    200, json={"files": [{"id": "root-ap", "name": "Audio-swarm"}]}
                )
            if "'root-ap' in parents" in q:
                return httpx.Response(200, json={"files": [{"id": "in-ap", "name": "Input"}]})
        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            content_txt = request.content.decode("latin1")
            m = re.search(r'"name":\s*"([^"]+)"', content_txt)
            name = m.group(1) if m else "out.bin"
            uploaded_names.append(name)
            return httpx.Response(
                200,
                json={
                    "id": f"sl-{len(uploaded_names)}",
                    "name": name,
                    "webViewLink": f"https://drive.google.com/file/d/sl-{len(uploaded_names)}/view",
                },
            )
        if request.method == "POST" and request.url.path.endswith("/files"):
            body = json.loads(request.content.decode("utf-8"))
            created_folders.append(body["name"])
            return httpx.Response(200, json={"id": "shortlist-id", "name": body["name"]})
        return httpx.Response(404)

    creds = MagicMock(spec=Credentials)
    creds.valid = True
    creds.expired = False
    creds.token = "tok-ap"
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )

    seen_params: list[dict[str, Any]] = []

    def _exec(params: dict[str, Any]) -> AttemptRunOutcome:
        seen_params.append(dict(params))
        return AttemptRunOutcome(
            job_id=f"job-a{params['attempt']}",
            audio_path=aiff_file,
            aiff_path=aiff_file,
            mp3_path=mp3_file,
            is_fallback=False,
            estimated_cost_usd=0.12,
            engine_used="ace_step_15_xl",
            model_mode="ace_step_15_xl_turbo_gpu",
        )

    def _crit(_outcome: AttemptRunOutcome, params: dict[str, Any]) -> AdversarialCritique:
        if params["attempt"] == 1:
            return AdversarialCritique(
                groove_pocket=7.2,
                transformation_originality=6.0,
                mix_artifact_audit=6.8,
                arrangement_energy_arc=7.1,
                weak_section_start_sec=32.0,
                dj_playability=8.0,
                overall_score=6.95,
                pass_threshold=8.5,
                passed=False,
                hard_red_flags=("vocal_bleed", "timid_remix"),
                harsh_verdict="KILL: Vocal bleed + timid remix.",
                mutations=CriticMutations(
                    pre_clean_vocals=True,
                    remix_strength=0.84,
                    retake_at_sec=32.0,
                    chain_mrt3_role="percussion",
                    prompt_addendum="Punchier 2-step skippy snares.",
                ),
            )
        return AdversarialCritique(
            groove_pocket=9.1,
            transformation_originality=8.9,
            mix_artifact_audit=9.0,
            arrangement_energy_arc=8.8,
            dj_playability=9.2,
            overall_score=9.01,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=(),
            harsh_verdict="PASS: Club-ready UKG weapon.",
            mutations=CriticMutations(remix_strength=0.84),
        )

    digest_path = tmp_path / "docs" / "autopilot_digest.json"
    summary_path = tmp_path / "SUMMARY.md"
    latest_path = tmp_path / "docs" / "latest_status.json"
    history_path = tmp_path / "docs" / "run_history.json"
    taste_path = tmp_path / "docs" / "taste_memory.json"

    result = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=("demo_club.mp3",),
            target_genre="uk_garage",
            engine="ace_step_15_xl",
            target_tracks=1,
            max_attempts=4,
            pass_score_threshold=8.5,
            session_budget_cap_usd=1.50,
            strict_neural=True,
            rights_attestation_confirmed=True,
            digest_path=digest_path,
            summary_path=summary_path,
            latest_status_path=latest_path,
            run_history_path=history_path,
            taste_memory_path=taste_path,
        ),
        drive_client=drive_client,
        attempt_executor=_exec,
        critic_evaluator=_crit,
        modal_monthly_spend_usd=1.0,
    )
    assert result.status == "completed"
    assert len(result.shortlist_winners) == 1
    assert len(seen_params) == 2
    # Attempt 2 received Attempt 1 mutations
    assert seen_params[1]["pre_clean_vocals"] is True
    assert seen_params[1]["remix_strength"] == pytest.approx(0.84)
    assert seen_params[1]["retake_at_sec"] == pytest.approx(32.0)
    assert seen_params[1]["chain_mrt3_role"] == "percussion"
    assert "Punchier 2-step skippy snares." in seen_params[1]["creative_prompt"]
    # Shortlist folder auto-created & both AIFF + MP3 uploaded
    assert created_folders == ["Shortlist"]
    assert any(n.endswith(".aiff") for n in uploaded_names)
    assert any(n.endswith(".mp3") for n in uploaded_names)
    assert digest_path.is_file()
    assert summary_path.is_file()
    assert latest_path.is_file()
    assert history_path.is_file()

    # Circuit Breaker 1: session_budget_cap_usd stops before exceeding cap
    calls_budget = 0

    def _costly_exec(params: dict[str, Any]) -> AttemptRunOutcome:
        nonlocal calls_budget
        calls_budget += 1
        return AttemptRunOutcome(
            job_id=f"cost-{calls_budget}",
            audio_path=aiff_file,
            estimated_cost_usd=0.60,
        )

    def _always_fail(_o: AttemptRunOutcome, _p: dict[str, Any]) -> AdversarialCritique:
        return AdversarialCritique(
            groove_pocket=6.0,
            transformation_originality=6.0,
            mix_artifact_audit=6.0,
            arrangement_energy_arc=6.0,
            dj_playability=6.0,
            overall_score=6.0,
            pass_threshold=8.5,
            passed=False,
            hard_red_flags=("timid_remix",),
            harsh_verdict="KILL",
            mutations=CriticMutations(remix_strength=0.80),
        )

    budget_res = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=("t1.mp3",),
            max_attempts=5,
            session_budget_cap_usd=1.00,
            strict_neural=False,
            digest_path=tmp_path / "b_digest.json",
            summary_path=tmp_path / "b_summary.md",
            latest_status_path=tmp_path / "b_latest.json",
            run_history_path=tmp_path / "b_hist.json",
            taste_memory_path=taste_path,
        ),
        attempt_executor=_costly_exec,
        critic_evaluator=_always_fail,
        modal_monthly_spend_usd=0.0,
    )
    assert budget_res.status == "halted_budget"
    assert calls_budget == 2  # 0.60 + 0.60 = 1.20 >= 1.00 stops before Attempt 3

    # Circuit Breaker 2: Modal $28.00 monthly soft cap blocks Attempt 1 immediately
    modal_cap_calls = 0

    def _never_exec(params: dict[str, Any]) -> AttemptRunOutcome:
        nonlocal modal_cap_calls
        modal_cap_calls += 1
        return AttemptRunOutcome(job_id="nope", audio_path=aiff_file)

    cap_res = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=("t1.mp3",),
            digest_path=tmp_path / "m_digest.json",
            summary_path=tmp_path / "m_summary.md",
            latest_status_path=tmp_path / "m_latest.json",
            run_history_path=tmp_path / "m_hist.json",
            taste_memory_path=taste_path,
        ),
        attempt_executor=_never_exec,
        critic_evaluator=_always_fail,
        modal_monthly_spend_usd=28.05,
    )
    assert cap_res.status == "halted_modal_cap"
    assert modal_cap_calls == 0

    # Circuit Breaker 3: strict_neural=True halts immediately on Attempt 1 DSP fallback / error
    strict_calls = 0

    def _fallback_exec(_params: dict[str, Any]) -> AttemptRunOutcome:
        nonlocal strict_calls
        strict_calls += 1
        return AttemptRunOutcome(
            job_id="fb-1",
            audio_path=aiff_file,
            is_fallback=True,
            fallback_reason="weights_not_cached:/models_cache/acestep-v15-xl-turbo",
        )

    strict_res = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=("t1.mp3", "t2.mp3"),
            max_attempts=4,
            strict_neural=True,
            digest_path=tmp_path / "s_digest.json",
            summary_path=tmp_path / "s_summary.md",
            latest_status_path=tmp_path / "s_latest.json",
            run_history_path=tmp_path / "s_hist.json",
            taste_memory_path=taste_path,
        ),
        attempt_executor=_fallback_exec,
        critic_evaluator=_always_fail,
        modal_monthly_spend_usd=0.0,
    )
    assert strict_res.status == "halted_strict_neural"
    assert strict_calls == 1

    # Also halts cleanly on StrictNeuralExecutionError exception
    def _raise_strict(_params: dict[str, Any]) -> AttemptRunOutcome:
        raise StrictNeuralExecutionError("Missing neural weights in /models_cache")

    strict_exc_res = run_autopilot_session(
        AutopilotSessionConfig(
            filenames=("t1.mp3",),
            strict_neural=True,
            digest_path=tmp_path / "se_digest.json",
            summary_path=tmp_path / "se_summary.md",
            latest_status_path=tmp_path / "se_latest.json",
            run_history_path=tmp_path / "se_hist.json",
            taste_memory_path=taste_path,
        ),
        attempt_executor=_raise_strict,
        critic_evaluator=_always_fail,
        modal_monthly_spend_usd=0.0,
    )
    assert strict_exc_res.status == "halted_strict_neural"
    assert "strict_neural_fallback_halt" in (strict_exc_res.halt_reason or "")


def test_autopilot_session_workflow_guardrails_secrets_and_env_quoting() -> None:
    """Verify .github/workflows/autopilot_session.yml meets all $0 and security guardrails."""
    wf_path = REPO_ROOT / ".github" / "workflows" / "autopilot_session.yml"
    assert wf_path.is_file()
    raw = wf_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)

    triggers = parsed.get("on", parsed.get(True, {}))
    assert "schedule" not in triggers
    assert set(triggers["repository_dispatch"]["types"]) == {
        "audio-swarm-autopilot",
        "audio-swarm-taste-feedback",
        "audio-swarm-director",
    }
    wf_inputs = triggers["workflow_dispatch"]["inputs"]
    assert len(wf_inputs) <= 12
    assert len(wf_inputs) <= 25

    jobs = parsed["jobs"]
    taste_job = jobs["record_taste_feedback"]
    ap_job = jobs["run_autopilot_session"]

    assert taste_job["runs-on"] == "ubuntu-24.04"
    assert taste_job["timeout-minutes"] == 5
    assert ap_job["runs-on"] == "ubuntu-24.04"
    assert ap_job["timeout-minutes"] == 45

    for job_name, job_cfg in jobs.items():
        for step in job_cfg["steps"]:
            assert "${{" not in step.get("run", ""), (
                f"Job '{job_name}' step '{step.get('name')}' must quote all inputs via env:"
            )

    ap_step = next(s for s in ap_job["steps"] if "Autopilot Producer" in s.get("name", ""))
    expected_11_secrets = (
        "NEON_DATABASE_URL",
        "B2_BUCKET_NAME",
        "B2_ENDPOINT_URL",
        "B2_KEY_ID",
        "B2_APP_KEY",
        "GEMINI_API_KEY",
        "GDRIVE_CLIENT_ID",
        "GDRIVE_CLIENT_SECRET",
        "GDRIVE_REFRESH_TOKEN",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
    )
    for sec in expected_11_secrets:
        assert ap_step["env"][sec] == f"${{{{ secrets.{sec} }}}}"

    assert taste_job["steps"][-1].get("if") == "always()"
    assert "[skip ci]" in taste_job["steps"][-1]["run"]
    assert "docs/taste_memory.json" in taste_job["steps"][-1]["run"]

    assert ap_job["steps"][-1].get("if") == "always()"
    assert "[skip ci]" in ap_job["steps"][-1]["run"]
    assert "docs/autopilot_digest.json" in ap_job["steps"][-1]["run"]
    assert "docs/taste_memory.json" in ap_job["steps"][-1]["run"]


def test_autopilot_default_executor_stages_drive_audio_for_critic_and_cleans_scratch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default Autopilot executor fetches Drive audio for critic & wipes temp scratch."""
    import types

    import packages.orchestrator.autopilot_producer as ap_mod

    seen_audio_paths: list[Path] = []
    uploaded_shortlist: list[str] = []

    class _FakeDrive:
        def download_track(
            self,
            file_id: str,
            dest_path: Path,
            *,
            rights_attestation_confirmed: bool | None = None,
        ) -> tuple[Path, str]:
            assert rights_attestation_confirmed is True
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(f"master:{file_id}".encode())
            return dest_path, "deadbeef"

        def resolve_shortlist_folder_id(self, *, create_if_missing: bool = True) -> str:
            assert create_if_missing is True
            return "shortlist-folder-1"

        def upload_shortlist(
            self,
            local_path: Path,
            *,
            shortlist_folder_id: str | None = None,
            remote_name: str | None = None,
        ) -> Any:
            assert shortlist_folder_id == "shortlist-folder-1"
            assert local_path.is_file()
            uploaded_shortlist.append(remote_name or local_path.name)
            return types.SimpleNamespace(
                file_id=f"sl-{len(uploaded_shortlist)}",
                web_view_link=f"https://drive.google.com/file/d/sl-{len(uploaded_shortlist)}/view",
            )

    def _fake_run_cli(**_kwargs: Any) -> Any:
        ticket = types.SimpleNamespace(
            job_id="job-live-1",
            output_artifacts={
                "engine_used": "ace_step_15_xl",
                "synth_model_mode": "ace_step_15_xl_turbo_gpu",
                "drive_output_file_id": "aiff-id-1",
                "drive_output_filename": "demo_uk_garage_master.aiff",
                "drive_output_link": "https://drive.google.com/file/d/aiff-id-1/view",
                "drive_output_mp3_file_id": "mp3-id-1",
                "drive_output_mp3_filename": "demo_uk_garage_master.mp3",
                "drive_output_mp3_link": "https://drive.google.com/file/d/mp3-id-1/view",
            },
        )
        return types.SimpleNamespace(ticket=ticket, verdict=None)

    def _fake_critic(outcome: Any, params: dict[str, Any]) -> AdversarialCritique:
        assert outcome.audio_path is not None and outcome.audio_path.is_file()
        assert outcome.aiff_path is not None and outcome.aiff_path.is_file()
        assert outcome.mp3_path is not None and outcome.mp3_path.is_file()
        seen_audio_paths.append(outcome.audio_path)
        return AdversarialCritique(
            groove_pocket=9.1,
            transformation_originality=8.9,
            mix_artifact_audit=9.2,
            arrangement_energy_arc=8.8,
            dj_playability=9.0,
            overall_score=9.0,
            pass_threshold=8.5,
            passed=True,
            hard_red_flags=[],
            harsh_verdict="Club-ready UKG neural master.",
            weak_section_start_sec=None,
            mutations=CriticMutations(remix_strength=0.65),
            scorer_source="offline_dsp",
        )

    monkeypatch.setattr(ap_mod, "run_cli_orchestration", _fake_run_cli)

    cfg = AutopilotSessionConfig(
        filenames=("demo.mp3",),
        target_genre="uk_garage",
        engine="ace_step_15_xl",
        target_tracks=1,
        max_attempts=1,
        pass_score_threshold=8.5,
        session_budget_cap_usd=0.50,
        strict_neural=True,
        rights_attestation_confirmed=True,
        digest_path=tmp_path / "autopilot_digest.json",
        taste_memory_path=tmp_path / "taste_memory.json",
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "latest_status.json",
        run_history_path=tmp_path / "run_history.json",
    )
    res = run_autopilot_session(
        cfg,
        critic_evaluator=_fake_critic,
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        env={},
    )
    assert res.status == "completed"
    assert len(res.shortlist_winners) == 1
    assert len(uploaded_shortlist) == 2
    assert len(seen_audio_paths) == 1
    # Temp scratch dir MUST be wiped cleanly in try/finally
    assert not seen_audio_paths[0].parent.exists()
