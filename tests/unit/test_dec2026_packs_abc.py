"""Unit tests for December 2026 Research Upgrade Packs A, B, and C.

Verifies:
- Pack A: 3-pillar reward engine (`Kurt6k` HF crackle vs clean 808 club sub, low-pass dullness
  penalty, LAION 497-subgenre aesthetics fusion), anti-pink-elephant Negative CFG (`apg`),
  `humaneness_jukebox_12` Modal engine + warmup target, and `adversarial_critic.py` Kurt6k flag.
- Pack B: `kobimusic/dettato` Apache-2.0 CPU multi-track `.mid` (Type-1 SMF header, 4 tracks,
  onset confidence filtering, micro-timing preservation), `woongzip1/universr-audio` CC-BY 4.0
  full-mix 48 kHz pre-restore (distinct from vocal-only `LavaSR v2`), and `runner.py` end-to-end
  wiring for both `universr_pre_restore` and `export_dettato_midi` -> Google Drive `/Output`.
- Pack C: `dataset_clusterer.py` Keep-vs-Kill Flow-DPO pair builder (pairing, weighting, secret
  scrubbing, `dpo_ready`, `export-dpo` CLI) and upgraded 4-cell Kaggle `Side-Step` LoKr /
  Flow-DPO (`beta=0.05` + KL anchor) notebook.
- Studio UI & Workflows: `humaneness_jukebox_12`, `export_dettato_midi`, `universr_pre_restore`,
  1-key `client_payload: { job }`, zero banned tokens/secrets, `inputs <= 25`, zero `schedule:`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from packages.contracts import DSPAnalysisReport
from packages.orchestrator.adversarial_critic import evaluate_adversarial_critic
from packages.orchestrator.dataset_clusterer import export_keep_kill_dpo_pairs
from packages.orchestrator.dataset_clusterer import main as clusterer_main
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt
from packages.orchestrator.reward_engine import (
    LAION_497_AESTHETICS_LICENSE,
    LAION_497_AESTHETICS_REPO,
    compute_kurt6k_crackle,
    compute_lowpass_dullness_score,
    evaluate_three_pillar_reward,
)
from packages.orchestrator.runner import SYNTH_ENGINE_CHOICES, run_cli_orchestration
from packages.orchestrator.taste_learner import learn_producer_taste_profile
from packages.radar_agent.seed_baseline import build_baseline_payload
from packages.workers.dettato_midi import (
    DETTATO_LICENSE,
    DETTATO_REPO_ID,
    DettatoNoteEvent,
    transcribe_audio_to_multitrack_midi,
)
from packages.workers.modal_worker import (
    MODAL_HUMANENESS_JUKEBOX_12_REPO,
    MODAL_SUPPORTED_ENGINES,
    MODAL_WARMUP_TARGETS,
    execute_modal_warmup_weights,
    rank_synthesis_candidates,
)
from packages.workers.stemfx_bridge import (
    UNIVERSR_LICENSE,
    UNIVERSR_REPO_ID,
    LavaSRVocalStemOnlyError,
    restore_full_mix_universr,
    restore_vocal_stem_lavasr,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_clean_club_wav(path: Path, *, sr: int = 48000, duration_sec: float = 2.0) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Mono 55 Hz 808 sub + warm 220 Hz chord + crisp 8 kHz hi-hat ticks every 0.25s
    sub = 0.42 * np.sin(2.0 * np.pi * 55.0 * t)
    mid = 0.18 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 330.0 * t)
    rng = np.random.default_rng(7)
    hat_env = np.zeros_like(t)
    for beat_t in np.arange(0.0, duration_sec, 0.25):
        idx = int(beat_t * sr)
        width = min(int(0.035 * sr), t.size - idx)
        if width > 0:
            hat_env[idx : idx + width] = np.exp(-np.linspace(0.0, 5.0, width))
    air = 0.14 * hat_env * np.sin(2.0 * np.pi * 8200.0 * t + 0.15 * rng.standard_normal(t.size))
    left = np.clip(sub + mid + air, -0.82, 0.82)
    right = np.clip(sub + mid * 0.96 + air * 1.04, -0.82, 0.82)
    sf.write(str(path), np.column_stack([left, right]), sr, subtype="PCM_24", format="WAV")
    return path


def _write_hf_crackle_wav(path: Path, *, sr: int = 48000, duration_sec: float = 2.0) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = 0.30 * np.sin(2.0 * np.pi * 110.0 * t)
    # Inject sparse 1-sample impulsive digital clicks so 6 kHz+ kurtosis spikes massively
    for idx in (8000, 29000, 61000, 82000):
        if idx < sig.size:
            sig[idx] = 0.95
            sig[idx + 1] = -0.95
    sf.write(str(path), np.column_stack([sig, sig]), sr, subtype="PCM_24", format="WAV")
    return path


def _write_muffled_lowpass_wav(path: Path, *, sr: int = 16000, duration_sec: float = 2.0) -> Path:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    # Strictly below 1.2 kHz (zero >4 kHz air)
    sig = 0.35 * np.sin(2.0 * np.pi * 140.0 * t) + 0.20 * np.sin(2.0 * np.pi * 520.0 * t)
    sf.write(str(path), np.column_stack([sig, sig]), sr, subtype="PCM_16", format="WAV")
    return path


def test_pack_a_three_pillar_reward_kurt6k_and_lowpass_dullness(tmp_path: Path) -> None:
    """Verify Kurt6k catches HF crackle while passing clean 808 club sub + low-pass catch."""
    clean_wav = _write_clean_club_wav(tmp_path / "clean_club.wav")
    crackle_wav = _write_hf_crackle_wav(tmp_path / "hf_crackle.wav")
    muffled_wav = _write_muffled_lowpass_wav(tmp_path / "muffled_16k.wav", sr=48000)

    clean_arr, clean_sr = sf.read(str(clean_wav), dtype="float64", always_2d=True)
    crackle_arr, crackle_sr = sf.read(str(crackle_wav), dtype="float64", always_2d=True)
    muffled_arr, muffled_sr = sf.read(str(muffled_wav), dtype="float64", always_2d=True)

    clean_k6 = compute_kurt6k_crackle(clean_arr, clean_sr)
    crackle_k6 = compute_kurt6k_crackle(crackle_arr, crackle_sr)
    assert clean_k6 < 80.0
    assert crackle_k6 > 180.0

    clean_air, clean_dull_pen = compute_lowpass_dullness_score(clean_arr, clean_sr)
    muffled_air, muffled_dull_pen = compute_lowpass_dullness_score(muffled_arr, muffled_sr)
    assert clean_air > muffled_air
    assert clean_dull_pen == 0.0
    assert muffled_dull_pen > 0.5

    clean_rep = evaluate_three_pillar_reward(clean_wav, target_genre="uk_garage")
    crackle_rep = evaluate_three_pillar_reward(crackle_wav, target_genre="uk_garage")
    assert LAION_497_AESTHETICS_REPO == "laion/clap2m-497-subgenre-aesthetics"
    assert LAION_497_AESTHETICS_LICENSE == "CC-BY-4.0"
    assert clean_rep.composite_reward_score > crackle_rep.composite_reward_score
    assert "hf_impulsive_crackle_kurt6k" in crackle_rep.artifact_flags
    assert "hf_impulsive_crackle_kurt6k" not in clean_rep.artifact_flags

    # Verify adversarial_critic also surfaces hf_impulsive_crackle_kurt6k deterministically
    critic_res = evaluate_adversarial_critic(
        crackle_wav,
        target_genre="uk_garage",
        is_private_unreleased=True,
    )
    assert "hf_impulsive_crackle_kurt6k" in critic_res.hard_red_flags
    assert critic_res.passed is False


def test_pack_a_anti_pink_elephant_negative_cfg_and_jukebox_routing(tmp_path: Path) -> None:
    """Verify Negative CFG APG routing, humaneness_jukebox_12 warmup/engine, and 3-pillar rank."""
    learned = learn_producer_taste_profile(
        [
            {
                "verdict": "kill",
                "target_genre": "uk_garage",
                "notes": "muddy vocal bleed and metallic fizz",
                "tags": ["vocal_bleed", "metallic_artifacts"],
                "signal_source": "explicit_user",
            },
            {
                "verdict": "keep",
                "target_genre": "uk_garage",
                "notes": "punchy 2-step sub pocket",
                "tags": ["punchy_sub"],
                "remix_strength": 0.72,
                "signal_source": "explicit_user",
            },
        ]
    )
    dsp = DSPAnalysisReport(
        bpm=132.0,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.4545, 0.9091, 1.3636],
        key_camelot="8A",
        key_musical="A minor",
        swing_ratio_pct=58.0,
        integrated_lufs=-9.0,
        true_peak_dbtp=-1.0,
        crest_factor_db=7.8,
        sub_mono_correlation_120hz=0.98,
    )
    compiled = compile_taste_scaps_prompt(
        target_genre="uk_garage",
        creative_prompt="skippy dark garage stepper",
        source_dsp=dsp,
        learned_profile=learned,
        auto_apply_taste=True,
    )
    assert "avoid:" not in compiled.scaps_prompt.lower()
    assert "vocal bleed" in compiled.negative_prompt.lower()
    assert "harsh 6khz crackle" in compiled.negative_prompt.lower()
    assert compiled.guidance_method == "apg"
    assert compiled.to_telemetry_dict()["guidance_method"] == "apg"

    assert "humaneness_jukebox_12" in MODAL_SUPPORTED_ENGINES
    assert "humaneness_jukebox_12" in SYNTH_ENGINE_CHOICES
    for target in ("humaneness_jukebox_12", "laion_497_aesthetics", "universr_48k", "dettato_midi"):
        assert target in MODAL_WARMUP_TARGETS

    downloaded_repos: list[str] = []

    def _fake_download(repo_id: str, local_dir: Path, token: str | None = None) -> Path:
        _ = token
        downloaded_repos.append(repo_id)
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "weights.safetensors").write_bytes(b"ok")
        return local_dir

    warm = execute_modal_warmup_weights(
        target="humaneness_jukebox_12",
        cache_dir=tmp_path / "cache",
        hf_downloader=_fake_download,
    )
    assert MODAL_HUMANENESS_JUKEBOX_12_REPO in downloaded_repos
    assert warm["models"]["humaneness_jukebox_12"]["cached"] is True

    # Best-of-N reranker fuses 3-pillar reward telemetry
    c1 = _write_clean_club_wav(tmp_path / "cand_clean.wav")
    c2 = _write_hf_crackle_wav(tmp_path / "cand_crackle.wav")
    best_idx, best_path, ranked = rank_synthesis_candidates(
        [c2, c1],
        target_genre="uk_garage",
        target_bpm=132.0,
    )
    assert best_idx == 1
    assert best_path == c1
    assert ranked["selected_index"] == 1
    assert ranked["candidates"][1]["kurt6k"] < ranked["candidates"][0]["kurt6k"]
    assert "subgenre_aesthetic_score" in ranked["candidates"][1]
    assert "songeval_score" in ranked["candidates"][1]


def test_pack_b_dettato_midi_and_universr_full_mix_restore(tmp_path: Path) -> None:
    """Verify Dettato Type-1 .mid + confidence filter & UniverSR 48k full-mix restore."""
    club_wav = _write_clean_club_wav(tmp_path / "club_master.wav")
    midi_out = tmp_path / "club_master.mid"
    conf_out = tmp_path / "club_master_conf.json"

    res = transcribe_audio_to_multitrack_midi(
        club_wav,
        midi_out,
        confidence_json_path=conf_out,
        min_confidence=0.35,
        bpm_hint=132.0,
    )
    assert res.applied is True
    assert res.checkpoint == DETTATO_REPO_ID == "kobimusic/dettato"
    assert res.license == DETTATO_LICENSE == "Apache-2.0"
    assert res.commercial_safe is True
    assert res.micro_timing_preserved is True
    assert midi_out.is_file()
    raw_mid = midi_out.read_bytes()
    assert raw_mid[:4] == b"MThd"
    _hdr_len, fmt, n_tracks, ppq = struct.unpack(">IHHH", raw_mid[4:14])
    assert fmt == 1
    assert n_tracks == 4
    assert ppq == 960
    assert raw_mid.count(b"MTrk") == 4
    conf_doc = json.loads(conf_out.read_text(encoding="utf-8"))
    assert conf_doc["license"] == "Apache-2.0"
    assert conf_doc["total_notes"] == res.total_notes

    # Verify onset confidence filtering drops low-confidence detections
    filtered_res = transcribe_audio_to_multitrack_midi(
        club_wav,
        tmp_path / "filtered.mid",
        min_confidence=0.50,
        live_transcriber=lambda _p: [
            DettatoNoteEvent("drums", 36, 0.0, 0.09, 110, 0.92),
            DettatoNoteEvent("bass", 41, 0.23, 0.45, 96, 0.20),  # filtered out
            DettatoNoteEvent("melody", 65, 0.51, 0.80, 90, 0.78),
        ],
    )
    assert filtered_res.total_notes == 2
    assert filtered_res.filtered_low_confidence_notes == 1
    assert filtered_res.track_note_counts["drums"] == 1
    assert filtered_res.track_note_counts["melody"] == 1
    assert filtered_res.track_note_counts["bass"] == 0

    # Verify UniverSR restores 16 kHz muffled full-mix to 48 kHz (distinct from vocal-only LavaSR)
    low_sr_wav = _write_muffled_lowpass_wav(tmp_path / "muffled_16k.wav", sr=16000)
    uni_out = tmp_path / "restored_48k.wav"
    uni_res = restore_full_mix_universr(low_sr_wav, uni_out)
    assert uni_res.applied is True
    assert uni_res.checkpoint == UNIVERSR_REPO_ID == "woongzip1/universr-audio"
    assert uni_res.license == UNIVERSR_LICENSE == "CC-BY-4.0"
    assert uni_res.input_sample_rate == 16000
    assert uni_res.output_sample_rate == 48000
    assert sf.info(str(uni_out)).samplerate == 48000

    # Confirm LavaSR v2 STILL refuses full mixes
    try:
        restore_vocal_stem_lavasr(low_sr_wav, tmp_path / "bad_lava.wav", stem_role="full_mix")
        raise AssertionError("LavaSR v2 must refuse full_mix")
    except LavaSRVocalStemOnlyError:
        pass


def test_pack_b_runner_wires_universr_and_dettato_midi(tmp_path: Path) -> None:
    """Verify runner.py executes UniverSR pre-restore + Dettato MIDI -> Drive /Output link."""
    from dataclasses import dataclass

    src_wav = _write_muffled_lowpass_wav(tmp_path / "input_rip.wav", sr=16000)

    @dataclass
    class _DriveEntry:
        file_id: str
        name: str
        mime_type: str = "audio/wav"
        size_bytes: int = 0
        web_view_link: str = ""

    class _FakeDrive:
        def __init__(self) -> None:
            self.uploaded: list[str] = []

        def list_input_tracks(self, *, folder_id: str | None = None) -> list[_DriveEntry]:
            _ = folder_id
            return [
                _DriveEntry(
                    file_id="drv-in-1",
                    name="input_rip.wav",
                    size_bytes=int(src_wav.stat().st_size),
                )
            ]

        def download_track(
            self,
            file_id: str,
            dest_path: Path,
            *,
            rights_attestation_confirmed: bool = False,
        ) -> tuple[Path, str]:
            _ = (file_id, rights_attestation_confirmed)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(src_wav.read_bytes())
            return dest_path, "a" * 64

        def upload_output(
            self,
            local_path: Path,
            remote_name: str | None = None,
            **_kwargs: Any,
        ) -> _DriveEntry:
            name = remote_name or local_path.name
            self.uploaded.append(name)
            fid = f"drv-out-{len(self.uploaded)}"
            return _DriveEntry(
                file_id=fid,
                name=name,
                web_view_link=f"https://drive.google.com/file/d/{fid}/view",
            )

        def close(self) -> None:
            return None

    class _FakeB2Config:
        endpoint_url = "https://s3.us-west-004.backblazeb2.com"
        bucket_name = "test-bucket"
        access_key_id = "test-key"
        secret_access_key = "test-sec"
        region_name = "us-west-004"
        provider = "backblaze_b2"

    class _FakeB2:
        config = _FakeB2Config()
        provider = "backblaze_b2"

        def __init__(self) -> None:
            self.keys: list[str] = []

        def upload_file(self, local_path: Path, object_key: str, **kwargs: Any) -> str:
            self.keys.append(object_key)
            return object_key

        def download_file(self, object_key: str, dest_path: Path) -> Path:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(src_wav.read_bytes())
            return dest_path

    class _FakeStore:
        def __init__(self) -> None:
            self._ticket: Any = None

        def apply_schema(self) -> None:
            return None

        def seed_genre_recipes(self) -> None:
            return None

        def upsert_job_ticket(self, ticket: Any) -> Any:
            self._ticket = ticket
            return ticket

        def acquire_lease(self, *_args: Any, **_kwargs: Any) -> Any:
            return self._ticket

        def release_lease(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def query_top_recipes(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        def log_critic_reward(self, *args: Any, **kwargs: Any) -> None:
            return None

        def close(self) -> None:
            return None

    fake_drive = _FakeDrive()
    fake_b2 = _FakeB2()
    summary_path = tmp_path / "SUMMARY.md"
    latest_path = tmp_path / "docs" / "latest_status.json"
    history_path = tmp_path / "docs" / "run_history.json"

    res = run_cli_orchestration(
        filename="input_rip.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="dsp_master_only",
        universr_pre_restore=True,
        export_dettato_midi=True,
        summary_path=summary_path,
        latest_status_path=latest_path,
        run_history_path=history_path,
        drive_client=fake_drive,  # type: ignore[arg-type]
        b2_client=fake_b2,  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        scratch_base_dir=tmp_path / "scratch",
        env={},
    )
    assert res.ticket.status == "completed"
    assert any(k.endswith("_universr.wav") for k in fake_b2.keys)
    assert any(name.endswith("_dettato.mid") for name in fake_drive.uploaded)
    assert "drive_output_midi_link" in res.ticket.output_artifacts
    latest_doc = json.loads(latest_path.read_text(encoding="utf-8"))
    assert latest_doc["universr_telemetry"]["output_sample_rate"] == 48000
    assert latest_doc["dettato_midi_telemetry"]["license"] == "Apache-2.0"
    assert latest_doc["artifacts"]["midi_link"] is not None
    assert "UniverSR 48k Pre-Restore" in res.summary_markdown
    assert "Dettato Multi-Track MIDI" in res.summary_markdown


def test_pack_c_flow_dpo_pair_builder_and_kaggle_lokr_notebook(tmp_path: Path) -> None:
    """Verify Keep-vs-Kill Flow-DPO pair export, secret scrubbing, and 4-cell LoKr notebook."""
    taste_path = tmp_path / "taste_memory.json"
    taste_doc = {
        "entries": [
            {
                "verdict": "keep",
                "target_genre": "uk_garage",
                "track_filename": "winner_1.wav",
                "critic_score": 9.3,
                "creative_prompt": "crisp 2-step sub pocket ghp_secret1234567890",
                "signal_source": "explicit_user",
            },
            {
                "verdict": "keep",
                "target_genre": "uk_garage",
                "track_filename": "winner_2.wav",
                "critic_score": 8.9,
                "creative_prompt": "deep dark reese rollers",
                "signal_source": "autopilot_shortlist",
            },
            {
                "verdict": "kill",
                "target_genre": "uk_garage",
                "track_filename": "loser_1.wav",
                "critic_score": 5.4,
                "notes": "vocal bleed and harsh crackle sk-secret99999999",
                "tags": ["vocal_bleed", "hf_crackle"],
                "signal_source": "explicit_user",
            },
            {
                "verdict": "kill",
                "target_genre": "uk_garage",
                "track_filename": "loser_2.wav",
                "critic_score": 6.1,
                "notes": "muddy low end",
                "tags": ["muddy_sub"],
                "signal_source": "explicit_user",
            },
        ]
    }
    taste_path.write_text(json.dumps(taste_doc, indent=2), encoding="utf-8")

    out_dir = tmp_path / "dpo_out"
    manifest = export_keep_kill_dpo_pairs(
        taste_path, out_dir, target_genre="uk_garage", min_pairs=4
    )
    assert manifest.keep_count == 2
    assert manifest.kill_count == 2
    assert manifest.pair_count == 4
    assert manifest.dpo_ready is True
    assert manifest.beta_default == 0.05
    assert manifest.kl_anchor_weight == 0.15
    assert manifest.adapter_recommended == "lokr"

    raw_jsonl = manifest.pairs_jsonl_path.read_text(encoding="utf-8")
    assert "ghp_secret" not in raw_jsonl
    assert "sk-secret" not in raw_jsonl
    rows = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
    assert len(rows) == 4
    # Explicit user Keep + larger score margin must outrank autopilot_shortlist Keep
    assert rows[0]["winner_filename"] == "winner_1.wav"
    assert rows[0]["pair_weight"] > rows[-1]["pair_weight"]

    # Verify CLI subcommand `export-dpo` exits 0
    cli_out = tmp_path / "dpo_cli"
    rc = clusterer_main(
        ["export-dpo", "--taste-memory", str(taste_path), "--out", str(cli_out), "--min-pairs", "4"]
    )
    assert rc == 0
    assert (cli_out / "dpo_pairs.jsonl").is_file()
    assert (cli_out / "dpo_summary.json").is_file()

    # Verify Kaggle notebook preserves 4 code cells + Side-Step LoKr + Flow-DPO + zero secrets
    nb_path = REPO_ROOT / "notebooks" / "train_ace_step_lora_kaggle.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4
    joined_src = "\n".join("".join(c.get("source", [])) for c in code_cells)
    for required in (
        "ACE-Music/acestep-v15-xl-turbo",
        "LoraConfig",
        "lycoris-lora",
        'ADAPTER_TYPE = "lokr"',
        "sample_logit_normal_timestep",
        "DPO_BETA = 0.05",
        "DPO_KL_ANCHOR_WEIGHT = 0.15",
        "embed_tokens",
        "lm_head",
        "UserSecretsClient",
    ):
        assert required in joined_src
    for secret_prefix in ("ghp_", "github_pat_", "AIzaSy", "sk-"):
        assert secret_prefix not in joined_src


def test_studio_html_workflows_and_radar_baseline_packs_abc() -> None:
    """Verify Studio UI, Radar baseline, and GitHub workflows wire Packs A-C cleanly."""
    html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for token in (
        'data-engine="humaneness_jukebox_12"',
        'id="universrRestoreCheck"',
        'id="dettatoMidiCheck"',
        "universr_pre_restore:",
        "export_dettato_midi:",
        "497-Subgenre:",
        "Kurt6k:",
        "flowDpoReadinessNote",
    ):
        assert token in html
    lower_html = html.lower()
    for banned in ("audiocontext", "webkitaudiocontext", "<audio", "<canvas", "webgl"):
        assert banned not in lower_html

    # Workflows: zero schedule:, inputs <= 25, env-quoted flags
    for wf_name in ("swarm_dispatch.yml", "warmup_modal_weights.yml"):
        wf_path = REPO_ROOT / ".github" / "workflows" / wf_name
        parsed = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        triggers = parsed.get("on", parsed.get(True, {}))
        assert "schedule" not in triggers
        wf_inputs = triggers.get("workflow_dispatch", {}).get("inputs", {})
        assert len(wf_inputs) <= 25
        for job in parsed.get("jobs", {}).values():
            for step in job.get("steps", []):
                assert "${{" not in step.get("run", "")

    # Radar baseline includes all 4 Pack A & B models
    baseline = build_baseline_payload()
    ids = {row["entity_id"] for row in baseline["models"]}
    for expected_id in (
        "hf:laion/Humaneness-Jukebox-1.2",
        "hf:woongzip1/universr-audio",
        "hf:laion/clap2m-497-subgenre-aesthetics",
        "hf:kobimusic/dettato",
    ):
        assert expected_id in ids
