"""Wave 4 unit tests: CLAP2-L tuple fix, vocal-aware Remix, DJ Acapella/4-Stem pack & DJ Booth."""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]

from packages.contracts import (
    CriticVerdict,
    DJMetadataPlan,
    DSPAnalysisReport,
    JobTicket,
    TrackManifest,
)
from packages.mcp_gdrive_byos import B2Config, B2StagingClient, ScratchWorkspace
from packages.mcp_gdrive_byos.b2_staging import (
    DEFAULT_MODAL_STAGING_VOLUME,
    sanitize_b2_key_segment,
)
from packages.orchestrator.runner import (
    _build_b2_egress_guard,
    _build_rekordbox_cue_xml,
    _export_dj_acapella_and_stems_pack,
    build_telemetry_payload,
    inspect_live_readiness,
    run_cli_orchestration,
)
from packages.orchestrator.songwriter_planner import plan_song_blueprint
from packages.orchestrator.taste_learner import GenreLearnedPriors, LearnedProducerProfile
from packages.workers import clap2_scorer
from packages.workers.modal_worker import (
    _resolve_b2_config_for_worker,
    _run_acestep_v15_handler,
    _slice_cover_source_window,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_tone_wav(
    path: Path,
    *,
    sr: int = 48000,
    duration_sec: float = 2.0,
    freq_hz: float = 220.0,
    amp: float = 0.25,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, round(sr * duration_sec))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(path), stereo, sr, subtype="PCM_16", format="WAV")
    return path


def test_clap2_naflex_tuple_unpack_3tuple_loader_tokenizer_fallback_and_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict real-open_clip AudioNaFlexPatchify mock unpacks `(waveform[1, T], 32000)` cleanly."""
    cand_wav = _write_tone_wav(tmp_path / "cand.wav", duration_sec=1.5, freq_hz=110.0)
    anchor_wav = _write_tone_wav(tmp_path / "anchor.wav", duration_sec=1.5, freq_hz=115.0)
    cache_dir = tmp_path / "models_cache"
    local_clap_dir = cache_dir / "clap2-l"
    local_clap_dir.mkdir(parents=True, exist_ok=True)
    (local_clap_dir / "open_clip_config.json").write_text("{}", encoding="utf-8")

    received_inputs: list[tuple[tuple[int, ...], int]] = []
    tokenizer_refs: list[str] = []

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr)
            self.ndim = self.arr.ndim
            self.shape = self.arr.shape

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self.arr[item])

        def to(self, _device: str) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _StrictNaFlexPreprocess:
        """Exact mirror of upstream `open_clip.audio.naflex_audio.AudioNaFlexPatchify.__call__`."""

        def __call__(self, audio_data: Any) -> dict[str, _FakeTensor]:
            # If passed a str path like Wave 3 did, this immediately raises:
            # ValueError: too many values to unpack (expected 2)
            waveform, sr = audio_data
            assert isinstance(waveform, _FakeTensor)
            assert waveform.ndim == 2 and waveform.shape[0] == 1
            assert int(sr) == clap2_scorer.CLAP2_SAMPLE_RATE_HZ
            received_inputs.append((tuple(waveform.shape), int(sr)))
            return {
                "patches": _FakeTensor(np.ones((8, 256), dtype=np.float32)),
                "patch_coord": _FakeTensor(np.zeros((8, 2), dtype=np.int64)),
                "patch_valid": _FakeTensor(np.ones((8,), dtype=bool)),
            }

    class _FakeModel:
        def to(self, _device: str) -> _FakeModel:
            return self

        def eval(self) -> None:
            return None

        def encode_audio(self, batched: Any, normalize: bool = True) -> _FakeTensor:
            assert isinstance(batched, dict) and "patches" in batched
            assert normalize is True
            return _FakeTensor(np.array([0.8, 0.6], dtype=np.float32))

        def encode_text(self, tokens: Any, normalize: bool = True) -> _FakeTensor:
            _ = tokens
            assert normalize is True
            return _FakeTensor(np.array([0.8, 0.6], dtype=np.float32))

    class _FakeOpenClip:
        def create_model_from_pretrained(self, ref: str) -> tuple[_FakeModel, Any, Any]:
            assert ref.startswith("local-dir:")
            # Return 3-tuple `(model, train_tf, val_tf)` to verify 3-tuple unpacking!
            return _FakeModel(), None, lambda: _StrictNaFlexPreprocess()

        def get_tokenizer(self, ref: str) -> Any:
            tokenizer_refs.append(ref)
            if ref.startswith("local-dir:"):
                raise FileNotFoundError("local tokenizer config missing")
            return lambda texts: _FakeTensor(np.ones((len(texts), 6), dtype=np.int64))

    class _FakeTorch:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

        @staticmethod
        def from_numpy(arr: np.ndarray) -> _FakeTensor:
            return _FakeTensor(arr)

        @staticmethod
        def no_grad() -> Any:
            return contextlib.nullcontext()

    a_sim, t_sim = clap2_scorer._score_clap2_open_clip(
        cand_wav,
        anchor_audio_path=anchor_wav,
        text_prompt="uk garage club remix",
        cache_dir=cache_dir,
        open_clip_module=_FakeOpenClip(),
        torch_module=_FakeTorch(),
    )
    assert a_sim is not None and a_sim > 0.99
    assert t_sim is not None and t_sim > 0.99
    assert len(received_inputs) == 2
    assert all(sr == 32000 and shape[0] == 1 for shape, sr in received_inputs)
    assert tokenizer_refs[0].startswith("local-dir:")
    assert tokenizer_refs[1] == f"hf-hub:{clap2_scorer.CLAP2_HF_REPO_ID}"

    # Verify concise `file.py:line` diagnostic format on runtime failure
    def _boom(*_args: Any, **_kwargs: Any) -> tuple[float | None, float | None]:
        raise RuntimeError("simulated_naflex_failure")

    monkeypatch.setattr(clap2_scorer, "_score_clap2_open_clip", _boom)
    metrics = clap2_scorer.compute_clap2_metrics(
        cand_wav,
        text_prompt="uk garage",
        cache_dir=cache_dir,
    )
    assert metrics.source == "deterministic_spectral_fallback"
    assert metrics.fallback_reason is not None
    assert "RuntimeError@" in metrics.fallback_reason
    assert ".py:" in metrics.fallback_reason
    assert "simulated_naflex_failure" in metrics.fallback_reason


def test_songwriter_planner_remix_locks_bpm_key_and_avoids_invented_lyrics() -> None:
    """Remix blueprints lock source BPM/key and emit structural tags without invented lyrics."""
    offline_plan = plan_song_blueprint(
        creative_prompt="Late-night Manchester UKG remix, keep vocal hook crisp",
        target_genre="uk_garage",
        bpm=134.0,
        key_musical="F minor",
        duration_sec=135.0,
        is_private_unreleased=True,
        is_remix=True,
        pre_clean_vocals=False,
    )
    assert offline_plan.bpm == 134
    assert offline_plan.keyscale == "F minor"
    assert offline_plan.is_instrumental is False
    assert "original vocal hook" in offline_plan.producer_caption.lower()
    # Every non-empty line in remix lyrics_with_tags must be a bracketed section tag
    non_empty_lines = [
        ln.strip() for ln in offline_plan.lyrics_with_tags.splitlines() if ln.strip()
    ]
    assert len(non_empty_lines) >= 3
    assert all(ln.startswith("[") and ln.endswith("]") for ln in non_empty_lines)

    # Even if Gemini returns altered BPM/key + invented lyrics on remix, lock & strip them
    class _FakeGeminiClient:
        class models:
            @staticmethod
            def generate_content(**_kwargs: Any) -> Any:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "producer_caption": (
                                "Tight swung Manchester 2-step garage club remix with deep rolling "
                                "sub-bass, crisp rimshots, and dusty Rhodes chords around the vocal"
                            ),
                            "lyrics_with_tags": (
                                "[Intro - Swung 2-Step Drums]\n"
                                "Invented hallucinated chorus line that would clash\n"
                                "[Drop 1 - Rolling Sub & Vocal Chop]\n"
                                "Another invented vocal line\n"
                                "[Breakdown - Warm Rhodes]\n"
                                "[Outro - Stripped Drums]"
                            ),
                            "is_instrumental": True,
                            "bpm": 122,
                            "keyscale": "C major",
                            "negative_prompt": "brass, saxophone",
                        }
                    )
                )

    gemini_plan = plan_song_blueprint(
        creative_prompt="Underground UK garage remix",
        target_genre="uk_garage",
        bpm=134.0,
        key_musical="F minor",
        duration_sec=135.0,
        is_private_unreleased=False,
        is_remix=True,
        pre_clean_vocals=False,
        gemini_client=_FakeGeminiClient(),
    )
    assert gemini_plan.source == "gemini_songwriter"
    assert gemini_plan.bpm == 134
    assert gemini_plan.keyscale == "F minor"
    assert gemini_plan.is_instrumental is False
    assert "hallucinated" not in gemini_plan.lyrics_with_tags.lower()
    g_lines = [ln.strip() for ln in gemini_plan.lyrics_with_tags.splitlines() if ln.strip()]
    assert all(ln.startswith("[") and ln.endswith("]") for ln in g_lines)


def test_runner_remix_duration_cap_and_no_silent_vocal_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Remix path caps synthesis duration <=135s on studio mode and preserves source vocals."""
    src_wav = _write_tone_wav(tmp_path / "source_long.wav", duration_sec=3.0, freq_hz=150.0)
    captured_synth: dict[str, Any] = {}
    roformer_modes_called: list[str] = []

    class _FakeDrive:
        def list_input_tracks(self) -> list[dict[str, Any]]:
            return [{"file_id": "drv-src-remix-1", "name": "Diffrent - A Little Closer.mp3"}]

        def get_file_metadata(self, file_id: str) -> Any:
            return SimpleNamespace(file_id=file_id, name="Diffrent - A Little Closer.mp3")

        def download_track(
            self,
            file_id: str,
            local_path: Path,
            *,
            rights_attestation_confirmed: bool = False,
        ) -> tuple[Path, str]:
            _ = (file_id, rights_attestation_confirmed)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_wav, local_path)
            return local_path, "a" * 64

        def upload_output(
            self,
            local_path: Path,
            *,
            remote_name: str | None = None,
            **_kwargs: Any,
        ) -> Any:
            from dataclasses import dataclass

            @dataclass
            class _Entry:
                file_id: str
                name: str
                web_view_link: str

            name = remote_name or local_path.name
            fid = f"drv-out-{abs(hash(name)) % 100000}"
            return _Entry(
                file_id=fid,
                name=name,
                web_view_link=f"https://drive.google.com/file/d/{fid}/view",
            )

    class _FakeB2:
        provider = "backblaze_b2"
        config = SimpleNamespace(
            endpoint_url="https://s3.example.test",
            bucket_name="test-bucket",
            access_key_id="k",
            secret_access_key="s",
            region_name="us-west-004",
            provider="backblaze_b2",
        )

        def __init__(self) -> None:
            self.store: dict[str, bytes] = {}

        def upload_file(self, local_path: Path, key: str, **_kwargs: Any) -> None:
            self.store[key] = local_path.read_bytes()

        def download_file(self, key: str, local_path: Path) -> Path:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(self.store.get(key, src_wav.read_bytes()))
            return local_path

    class _FakeStore:
        def apply_schema(self) -> None:
            return None

        def seed_genre_recipes(self) -> None:
            return None

        def upsert_job_ticket(self, ticket: JobTicket) -> JobTicket:
            return ticket

        def acquire_lease(self, _job_id: Any, _owner: str, ttl_seconds: int = 600) -> None:
            _ = ttl_seconds
            return None

        def release_lease(self, _job_id: Any, _owner: str) -> None:
            return None

        def list_genre_recipes(self, _genre: str) -> list[Any]:
            return []

        def log_critic_reward(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    # Simulate a 240s extended source track via monkeypatched _decode_to_48k_stereo_wav
    def _fake_decode(source_path: Path, out_wav: Path) -> tuple[Path, int, float]:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, out_wav)
        return out_wav, 48000, 240.0

    monkeypatch.setattr("packages.orchestrator.runner._decode_to_48k_stereo_wav", _fake_decode)
    # Learned profile that WOULD trigger pre_clean_vocals if not guarded on vocal remixes
    learned_with_vocal_avoid = LearnedProducerProfile(
        total_ratings=5,
        total_keeps=3,
        total_kills=2,
        confidence_stage="calibrated",
        negative_avoidances=("vocal bleed",),
        genres={
            "uk_garage": GenreLearnedPriors(
                genre="uk_garage",
                kept_count=3,
                recommended_pre_clean_vocals=True,
            )
        },
    )
    monkeypatch.setattr(
        "packages.orchestrator.runner.load_learned_taste_profile",
        lambda _p: learned_with_vocal_avoid,
    )
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs" / "taste_profile_learned.json").write_text("{}", encoding="utf-8")

    b2 = _FakeB2()

    def _fake_modal_synth(**kwargs: Any) -> dict[str, Any]:
        captured_synth.update(kwargs)
        b2.upload_file(src_wav, str(kwargs["b2_output_key"]))
        return {
            "b2_output_key": kwargs["b2_output_key"],
            "engine_used": "ace_step_15_xl_sft",
            "model_mode": "ace_step_15_xl_sft_gpu",
            "gpu_type": "L4",
            "elapsed_sec": 12.0,
            "is_fallback": False,
        }

    def _fake_modal_roformer(**kwargs: Any) -> dict[str, Any]:
        roformer_modes_called.append(str(kwargs.get("separation_mode") or ""))
        return {"model_mode": "stem_fission_fast", "stems_b2_keys": {}}

    res = run_cli_orchestration(
        filename="Diffrent - A Little Closer.mp3",
        main_drive_file_id="drv-src-remix-1",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="ace_step_15_xl_sft",
        quality_mode="studio",
        creative_prompt="Underground Manchester UKG remix, keep vocal hook crisp",
        pre_clean_vocals=False,
        auto_apply_taste=True,
        club_humanizer=False,
        club_humanize_stems=False,
        dj_extended_mix=False,
        export_stems_pack=False,
        summary_path=tmp_path / "SUMMARY.md",
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        b2_client=b2,  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        modal_synth_invoker=_fake_modal_synth,
        modal_roformer_invoker=_fake_modal_roformer,
        scratch_base_dir=tmp_path / "scratch",
    )
    assert res.ticket.status == "completed"
    # Duration MUST be capped <= 135s on studio remix (not 240s!)
    assert float(captured_synth["synthesis_request"]["duration_sec"]) == pytest.approx(135.0)
    # Learned "vocal bleed" avoidance MUST NOT silently run pre_clean_vocals on a vocal remix
    assert "dereverb_clean_inst" not in roformer_modes_called
    assert "stem_fission_full_dereverb" not in roformer_modes_called
    # Lyrics passed to Modal synth must have ZERO invented vocal lines (section tags only)
    synth_lyrics = str(captured_synth["conditioning"]["lyrics"])
    non_empty = [ln.strip() for ln in synth_lyrics.splitlines() if ln.strip()]
    assert all(ln.startswith("[") and ln.endswith("]") for ln in non_empty)


def test_dj_acapella_4stem_flac_pack_rekordbox_xml_and_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify zero-GPU DJ Acapella MP3 + 4-Stem FLAC ZIP + Rekordbox XML + telemetry."""
    if shutil.which("ffmpeg") is None:
        orig_which = shutil.which

        def _fake_which(cmd: str, *_args: Any, **_kwargs: Any) -> str | None:
            if cmd == "ffmpeg":
                return "/usr/bin/ffmpeg"
            return orig_which(cmd)

        orig_run = subprocess.run

        def _fake_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("ffmpeg"):
                out_path = Path(str(cmd[-1]))
                in_idx = cmd.index("-i") + 1
                in_path = Path(str(cmd[in_idx]))
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".flac":
                    data, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
                    sf.write(str(out_path), data, int(sr), format="FLAC", subtype="PCM_16")
                else:
                    out_path.write_bytes(
                        b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 64
                    )
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return orig_run(cmd, *args, **kwargs)

        monkeypatch.setattr("packages.orchestrator.runner.shutil.which", _fake_which)
        monkeypatch.setattr("packages.orchestrator.runner.subprocess.run", _fake_run)
        monkeypatch.setattr(
            "packages.orchestrator.runner.write_dj_metadata_tags",
            lambda *_a, **_kw: None,
        )

    stems = {
        "drums": _write_tone_wav(tmp_path / "drums.wav", duration_sec=1.2, freq_hz=80.0, amp=0.30),
        "bass": _write_tone_wav(tmp_path / "bass.wav", duration_sec=1.2, freq_hz=55.0, amp=0.30),
        "vocals": _write_tone_wav(
            tmp_path / "vocals.wav", duration_sec=1.2, freq_hz=440.0, amp=0.25
        ),
        "other": _write_tone_wav(tmp_path / "other.wav", duration_sec=1.2, freq_hz=660.0, amp=0.20),
    }
    hotcues = [
        {"index": 0, "name": "Intro", "position_ms": 0, "color_hex": "#10B981", "bar_index": 0},
        {
            "index": 1,
            "name": "Drop 1",
            "position_ms": 29090,
            "color_hex": "#EF4444",
            "bar_index": 16,
        },
        {
            "index": 2,
            "name": "Breakdown",
            "position_ms": 87272,
            "color_hex": "#3B82F6",
            "bar_index": 48,
        },
    ]

    # Standalone Rekordbox XML validation
    xml_str = _build_rekordbox_cue_xml("Test UKG Remix", 132.5, "F minor", hotcues)
    root = ET.fromstring(xml_str)
    assert root.tag == "DJ_PLAYLISTS"
    track_el = root.find("./COLLECTION/TRACK")
    assert track_el is not None
    assert track_el.attrib["AverageBpm"] == "132.50"
    assert track_el.attrib["Tonality"] == "F minor"
    marks = track_el.findall("POSITION_MARK")
    assert len(marks) == 3
    assert marks[1].attrib["Name"] == "Drop 1"
    assert marks[1].attrib["Red"] == "239"
    assert marks[1].attrib["Green"] == "68"
    assert marks[1].attrib["Blue"] == "68"

    uploaded_files: dict[str, bytes] = {}

    class _FakeGDriveServer:
        def publish_output_to_drive(
            self,
            manifest: TrackManifest,
            local_path: Path,
            *,
            remote_name: str,
        ) -> dict[str, str]:
            _ = manifest
            uploaded_files[remote_name] = local_path.read_bytes()
            fid = f"fid_{remote_name.replace('.', '_')}"
            return {
                "file_id": fid,
                "name": remote_name,
                "web_view_link": f"https://drive.google.com/file/d/{fid}/view",
            }

    manifest = TrackManifest(
        track_id=uuid4(),
        source_drive_file_id="drv-source-track-99",
        source_sha256="b" * 64,
        original_filename="diffrent_closer.mp3",
        staging_b2_key="staging/test/diffrent_closer.mp3",
        duration_sec=120.0,
        rights_attestation_confirmed=True,
        is_private_unreleased=False,
        target_genre="uk_garage",
    )
    dsp_report = DSPAnalysisReport(
        bpm=132.5,
        bpm_confidence=0.95,
        downbeat_sec=0.0,
        beat_grid_sec=[0.0, 0.453, 0.906],
        key_musical="F minor",
        key_camelot="4A",
        swing_ratio_pct=61.0,
        integrated_lufs=-8.8,
        true_peak_dbtp=-1.0,
        crest_factor_db=9.2,
        sub_mono_correlation_120hz=0.999,
    )
    metadata_plan = DJMetadataPlan(
        bpm=132.5,
        key_camelot="4A",
        export_formats=["aiff", "mp3"],
        version_hash="v1-abcdef123456",
    )

    with ScratchWorkspace(uuid4(), base_dir=tmp_path / "ws") as ws:
        exported = _export_dj_acapella_and_stems_pack(
            finisher_stems=stems,
            ws=ws,
            stem_name="diffrent_closer",
            genre="uk_garage",
            metadata_plan=metadata_plan,
            dsp_report=dsp_report,
            hotcues_summary=hotcues,
            manifest=manifest,
            gdrive_server=_FakeGDriveServer(),  # type: ignore[arg-type]
            export_stems_pack=True,
        )

    assert "diffrent_closer_uk_garage_acapella.mp3" in uploaded_files
    assert "diffrent_closer_uk_garage_stems_pack.zip" in uploaded_files
    assert exported["drive_output_acapella_mp3_link"].startswith("https://drive.google.com/file/d/")
    assert exported["drive_output_stems_pack_link"].startswith("https://drive.google.com/file/d/")

    # Inspect ZIP contents directly
    zip_path = tmp_path / "inspect_pack.zip"
    zip_path.write_bytes(uploaded_files["diffrent_closer_uk_garage_stems_pack.zip"])
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert {
            "drums.flac",
            "bass.flac",
            "vocals.flac",
            "other.flac",
            "serato_hotcues.json",
            "rekordbox_cues.xml",
        }.issubset(names)
        parsed_cues = json.loads(zf.read("serato_hotcues.json").decode("utf-8"))
        assert parsed_cues["bpm"] == 132.5
        assert len(parsed_cues["hotcues"]) == 3
        parsed_xml = ET.fromstring(zf.read("rekordbox_cues.xml").decode("utf-8"))
        assert parsed_xml.tag == "DJ_PLAYLISTS"

    # Verify telemetry payload propagation
    ticket = JobTicket(
        job_id=uuid4(),
        track_id=manifest.track_id,
        status="completed",
        compute_tier="modal_l4",
        estimated_cost_usd=0.0,
        output_artifacts={
            "drive_output_status": "uploaded",
            "drive_output_mp3_link": "https://drive.google.com/file/d/main123/view",
            "drive_output_dub_mp3_link": "https://drive.google.com/file/d/dub456/view",
            **exported,
        },
    )
    verdict = CriticVerdict(
        accepted=True,
        dsp_hard_pass=True,
        clap2_anchor_sim=0.79,
        clap2_text_sim=0.84,
        gemini_structure_score=0.91,
        composite_score=0.87,
        actionable_feedback="Tight remix groove.",
    )
    payload = build_telemetry_payload(
        ticket,
        manifest=manifest,
        verdict=verdict,
        dsp_report=dsp_report,
        clap2_scorer_mode="clap2_l_open_clip",
        clap2_tunejury_score=8.6,
    )
    assert payload["source_drive_file_id"] == "drv-source-track-99"
    assert payload["artifacts"]["acapella_mp3_link"] == exported["drive_output_acapella_mp3_link"]
    assert payload["artifacts"]["stems_pack_link"] == exported["drive_output_stems_pack_link"]
    assert (
        payload["output_artifacts"]["drive_output_acapella_mp3_file_id"]
        == exported["drive_output_acapella_mp3_file_id"]
    )
    assert (
        payload["output_artifacts"]["drive_output_stems_pack_file_id"]
        == exported["drive_output_stems_pack_file_id"]
    )


def test_wave4_listen_room_and_studio_ui_syntax_and_boundaries(tmp_path: Path) -> None:
    """Validate Wave 4 DJ Booth + Studio UI elements, JS syntax & index.html boundaries."""
    listen_html = (REPO_ROOT / "docs" / "listen" / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="btnVersionAcapella"',
        'id="btnVersionSource"',
        'id="cueTimelineWrap"',
        'id="cueTimelineRange"',
        'id="cueTimelineProgress"',
        'id="cueRetakePin"',
        'id="btnDownloadStemsPack"',
    ):
        assert token in listen_html, f"Missing {token} in docs/listen/index.html"
    assert "<canvas" not in listen_html.lower()

    studio_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    for token in (
        'id="btnPlayAcapellaMp3"',
        'id="btnDownloadStemsPack"',
        'id="cClap2ModeBadge"',
        "acapellaFileId",
        "sourceFileId",
        "stemsPack",
    ):
        assert token in studio_html, f"Missing {token} in docs/index.html"
    for forbidden in ("AudioContext", "webkitAudioContext", "<audio", "<canvas", "webgl"):
        assert forbidden.lower() not in studio_html.lower(), (
            f"Forbidden token {forbidden!r} found in docs/index.html"
        )

    node_bin = shutil.which("node")
    if node_bin is not None:
        for label, html_text in (("listen", listen_html), ("studio", studio_html)):
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_text, flags=re.DOTALL)
            assert scripts, f"No inline script found in {label} HTML"
            for idx, body in enumerate(scripts):
                if not body.strip():
                    continue
                js_path = tmp_path / f"{label}_{idx}.js"
                js_path.write_text(body, encoding="utf-8")
                proc = subprocess.run(
                    [node_bin, "--check", str(js_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"{label} JS syntax error: {proc.stderr}"


def test_wave4b_sanitize_b2_key_segment_preserves_ascii_and_cleans_dj_filenames() -> None:
    """Confirm clean ASCII keys stay verbatim while DJ filenames become strict URL-safe ASCII."""
    assert sanitize_b2_key_segment("ukg_demo.wav") == "ukg_demo.wav"
    assert sanitize_b2_key_segment("test_track.mp3") == "test_track.mp3"
    assert sanitize_b2_key_segment("original_uk_garage.wav") == "original_uk_garage.wav"

    cleaned_diffrent = sanitize_b2_key_segment("Diffrent - A Little Closer (Extended).mp3")
    assert cleaned_diffrent == "Diffrent_-_A_Little_Closer_Extended.mp3"
    assert re.fullmatch(r"[A-Za-z0-9._-]+", cleaned_diffrent)

    cleaned_virji = sanitize_b2_key_segment(
        "Sammy Virji & Interplanetary Criminal - Damager (Quartz Edit) 140.mp3"
    )
    assert cleaned_virji == "Sammy_Virji_Interplanetary_Criminal_-_Damager_Quartz_Edit_140.mp3"
    assert re.fullmatch(r"[A-Za-z0-9._-]+", cleaned_virji)

    assert sanitize_b2_key_segment("   ", fallback="track.wav") == "track.wav"
    assert sanitize_b2_key_segment("((()))", fallback="track.wav") == "track.wav"


def test_wave4b_b2_download_falls_back_to_get_object_on_head_object_403(tmp_path: Path) -> None:
    """Confirm B2StagingClient.download_file streams via get_object on HeadObject 403 Forbidden."""
    payload_bytes = b"RIFF_FAKE_WAVE_AUDIO_PAYLOAD_1234567890" * 16

    class _HeadForbiddenError(Exception):
        def __init__(self) -> None:
            super().__init__(
                "An error occurred (403) when calling the HeadObject operation: Forbidden"
            )
            self.response = {"Error": {"Code": "403", "Message": "Forbidden"}}

    class _FakeS3WithGetObject:
        def __init__(self) -> None:
            self.get_object_calls: list[tuple[str, str]] = []

        def download_file(self, bucket: str, key: str, dest: str) -> None:
            raise _HeadForbiddenError()

        def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
            self.get_object_calls.append((Bucket, Key))
            return {"Body": io.BytesIO(payload_bytes)}

    cfg = B2Config(
        endpoint_url="https://s3.us-west-004.backblazeb2.com",
        bucket_name="audio-swarm-test",
        access_key_id="key",
        secret_access_key="secret",
    )
    fake_s3 = _FakeS3WithGetObject()
    client = B2StagingClient(cfg, s3_client=fake_s3)
    out_path = tmp_path / "downloaded.mp3"
    result = client.download_file("staging/job/Diffrent_-_A_Little_Closer_Extended.mp3", out_path)
    assert result == out_path
    assert out_path.read_bytes() == payload_bytes
    assert fake_s3.get_object_calls == [
        ("audio-swarm-test", "staging/job/Diffrent_-_A_Little_Closer_Extended.mp3")
    ]

    # When get_object is absent, HeadObject 403 must still propagate cleanly.
    class _FakeS3WithoutGetObject:
        def download_file(self, bucket: str, key: str, dest: str) -> None:
            raise _HeadForbiddenError()

    client_no_fallback = B2StagingClient(cfg, s3_client=_FakeS3WithoutGetObject())
    with pytest.raises(_HeadForbiddenError):
        client_no_fallback.download_file("staging/job/file.mp3", tmp_path / "fail.mp3")


def test_wave4b_studio_clap2_badge_compact_labels_and_css_containment() -> None:
    """Confirm #cClap2ModeBadge uses compact GPU/DSP labels with tooltips and safe CSS wrapping."""
    studio_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'badgeEl.textContent = "GPU";' in studio_html
    assert 'badgeEl.textContent = "DSP";' in studio_html
    assert 'badgeEl.title = "GPU CLAP2-L (laion/clap2-large-audioxl-s1B)";' in studio_html

    studio_css = (REPO_ROOT / "docs" / "studio.css").read_text(encoding="utf-8")
    assert ".metric-tile .micro-badge" in studio_css
    assert "flex-wrap: wrap;" in studio_css
    assert "max-inline-size: 100%;" in studio_css


def test_wave4c_modal_volume_staging_upload_download_list_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm B2StagingClient(B2Config.modal_volume()) runs end-to-end with zero boto3 calls."""
    import boto3  # type: ignore[import-untyped]

    def _forbid_boto3(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("boto3.client must not be invoked for modal_volume staging")

    monkeypatch.setattr(boto3, "client", _forbid_boto3)

    class _FakeBatch:
        def __init__(self, store: dict[str, bytes]) -> None:
            self._store = store

        def __enter__(self) -> _FakeBatch:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def put_file(self, local_file: str, remote_path: str) -> None:
            self._store[remote_path.lstrip("/")] = Path(local_file).read_bytes()

    class _FakeModalVolume:
        def __init__(self) -> None:
            self.store: dict[str, bytes] = {}
            self.removed: list[tuple[str, bool]] = []

        def batch_upload(self, *, force: bool = False) -> _FakeBatch:
            assert force is True
            return _FakeBatch(self.store)

        def read_file_into_fileobj(self, path: str, fileobj: Any) -> int:
            key = path.lstrip("/")
            if key not in self.store:
                raise FileNotFoundError(key)
            data = self.store[key]
            fileobj.write(data)
            return len(data)

        def listdir(self, path: str, *, recursive: bool = False) -> list[Any]:
            prefix = path.lstrip("/")
            entries: list[Any] = []
            for k in sorted(self.store):
                if not prefix or k.startswith(prefix):
                    entries.append(SimpleNamespace(path=k, type=1))
            # Include a directory entry (type=2) to verify filtering
            entries.append(SimpleNamespace(path=f"{prefix}/dir_placeholder", type=2))
            return entries

        def remove_file(self, path: str, *, recursive: bool = False) -> None:
            self.removed.append((path, recursive))
            key = path.lstrip("/")
            if recursive:
                for k in [k for k in self.store if k == key or k.startswith(f"{key}/")]:
                    del self.store[k]
            elif key in self.store:
                del self.store[key]
            else:
                raise FileNotFoundError(key)

    fake_vol = _FakeModalVolume()
    cfg = B2Config.modal_volume()
    assert cfg.provider == "modal_volume"
    assert cfg.bucket_name == DEFAULT_MODAL_STAGING_VOLUME
    assert cfg.endpoint_url == f"modal://{DEFAULT_MODAL_STAGING_VOLUME}"

    client = B2StagingClient(cfg, modal_volume=fake_vol)
    src = tmp_path / "source.mp3"
    payload = b"ID3_ZERO_EGRESS_MODAL_VOLUME_V2_AUDIO" * 32
    src.write_bytes(payload)

    uploaded_key = client.upload_file(src, "staging/track-1/Diffrent_-_Closer.mp3")
    assert uploaded_key == "staging/track-1/Diffrent_-_Closer.mp3"
    client.upload_file(src, "staging/track-1/extra.wav")

    keys = client.list_keys("staging/track-1")
    assert keys == ["staging/track-1/Diffrent_-_Closer.mp3", "staging/track-1/extra.wav"]

    dl_path = tmp_path / "out" / "source_dl.mp3"
    assert client.download_file(uploaded_key, dl_path) == dl_path
    assert dl_path.read_bytes() == payload

    client.delete_object(uploaded_key)
    assert client.list_keys("staging/track-1") == ["staging/track-1/extra.wav"]

    client.cleanup_prefix("staging/track-1")
    assert client.list_keys("staging/track-1") == []
    assert ("/staging/track-1", True) in fake_vol.removed


def test_wave4c_modal_worker_resolves_modal_volume_b2_config() -> None:
    """Confirm modal_worker resolves modal_volume b2_config without requiring B2 secrets."""
    cfg = _resolve_b2_config_for_worker(
        {"provider": "modal_volume", "bucket_name": "audio-swarm-staging"}
    )
    assert cfg.provider == "modal_volume"
    assert cfg.bucket_name == "audio-swarm-staging"
    assert cfg.endpoint_url == "modal://audio-swarm-staging"

    cfg_uri = _resolve_b2_config_for_worker({"endpoint_url": "modal://custom-staging-vol"})
    assert cfg_uri.provider == "modal_volume"
    assert cfg_uri.bucket_name == "custom-staging-vol"


def test_wave4c_readiness_and_egress_guard_prefer_modal_volume_over_b2_and_keep_r2_first() -> None:
    """Confirm staging priority: cloudflare_r2 > modal_volume > backblaze_b2 (with opt-out)."""
    base_b2 = {
        "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
        "B2_BUCKET_NAME": "b2-bucket",
        "B2_KEY_ID": "b2-key",
        "B2_APP_KEY": "b2-secret",
    }
    base_modal = {
        "MODAL_TOKEN_ID": "ak-modal-id",
        "MODAL_TOKEN_SECRET": "as-modal-secret",
    }
    base_r2 = {
        "R2_ENDPOINT_URL": "https://acct.r2.cloudflarestorage.com",
        "R2_BUCKET_NAME": "r2-bucket",
        "R2_ACCESS_KEY_ID": "r2-key",
        "R2_SECRET_ACCESS_KEY": "r2-secret",
    }

    # Priority 1: R2 wins even when Modal and B2 are also configured
    r_r2 = inspect_live_readiness({**base_b2, **base_modal, **base_r2})
    assert r_r2.staging_provider == "cloudflare_r2"
    assert r_r2.b2_ready is True

    # Priority 2: Modal Volume v2 wins over Backblaze B2 when Modal tokens are set
    r_modal = inspect_live_readiness({**base_b2, **base_modal})
    assert r_modal.staging_provider == "modal_volume"
    assert r_modal.b2_ready is True

    # Opt-out to Backblaze B2 works explicitly
    r_opt_out = inspect_live_readiness(
        {**base_b2, **base_modal, "AUDIO_SWARM_STAGING_PROVIDER": "backblaze_b2"}
    )
    assert r_opt_out.staging_provider == "backblaze_b2"
    assert r_opt_out.b2_ready is True

    # Priority 3: Backblaze B2 when Modal is absent
    r_b2 = inspect_live_readiness(base_b2)
    assert r_b2.staging_provider == "backblaze_b2"
    assert r_b2.b2_ready is True

    # Egress guard reports zero-egress ok for modal_volume
    guard = _build_b2_egress_guard(
        staged_bytes=50 * 1024 * 1024,
        egress_bytes=200 * 1024 * 1024,
        staging_provider="modal_volume",
    )
    assert guard["status"] == "ok"
    assert guard["free_tier_rule"] == "modal_volume_v2_zero_egress"
    assert guard["staging_provider"] == "modal_volume"

    # Studio UI renders Modal Volume v2 badge
    studio_html = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert 'prov === "modal_volume"' in studio_html
    assert "Modal Volume v2 ($0 egress · zero daily cap)" in studio_html


def test_wave4d_slice_cover_source_window_selects_peak_energy_core_and_skips_short_tracks(
    tmp_path: Path,
) -> None:
    """Confirm long cover sources slice to peak-energy core while short tracks stay untouched."""
    sr = 16000
    t = np.linspace(0.0, 12.0, sr * 12, endpoint=False)
    env = np.full_like(t, 0.04)
    env[(t >= 4.0) & (t < 9.0)] = 0.55
    mono = env * (0.65 * np.sin(2.0 * np.pi * 65.0 * t) + 0.35 * np.sin(2.0 * np.pi * 440.0 * t))
    stereo = np.column_stack([mono, mono]).astype(np.float32)

    long_wav = tmp_path / "long_extended_mix.wav"
    sf.write(str(long_wav), stereo, sr, subtype="PCM_24", format="WAV")

    dest_wav = tmp_path / "cover_window.wav"
    out_path, out_dur, start_sec = _slice_cover_source_window(long_wav, dest_wav, 5.0)
    assert out_path == dest_wav
    assert dest_wav.is_file()
    assert 4.9 <= out_dur <= 5.1
    assert 2.0 <= start_sec <= 5.5

    sliced, sliced_sr = sf.read(str(dest_wav), dtype="float32", always_2d=True)
    assert sliced_sr == sr
    assert float(np.max(np.abs(sliced[:10]))) < 0.05
    assert float(np.max(np.abs(sliced[-10:]))) < 0.05
    assert float(np.sqrt(np.mean(sliced * sliced))) > 0.20

    short_wav = tmp_path / "short_radio_edit.wav"
    sf.write(str(short_wav), stereo[: sr * 4], sr, subtype="PCM_24", format="WAV")
    untouched, short_dur, short_start = _slice_cover_source_window(
        short_wav, tmp_path / "unused.wav", 5.0
    )
    assert untouched == short_wav
    assert 3.9 <= short_dur <= 4.1
    assert short_start == 0.0


def test_wave4d_acestep_xl_sft_runs_sequential_batch1_and_slices_long_cover_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirm XL SFT cover slices long sources and executes sequential batch_size=1 Best-of-2."""
    sr = 16000
    t = np.linspace(0.0, 12.0, sr * 12, endpoint=False)
    env = np.where((t >= 4.0) & (t < 9.0), 0.45, 0.05)
    tone = env * (0.6 * np.sin(2.0 * np.pi * 60.0 * t) + 0.4 * np.sin(2.0 * np.pi * 330.0 * t))
    long_source = tmp_path / "extended_source.wav"
    sf.write(str(long_source), np.column_stack([tone, tone]).astype(np.float32), sr)

    observed_calls: list[dict[str, Any]] = []

    class _FakeHandler:
        def initialize_service(self, **_kwargs: Any) -> tuple[str, bool]:
            return ("initialized", True)

    @dataclass
    class _FakeGenParams:
        task_type: str = "cover"
        caption: str = ""
        lyrics: str = ""
        duration: float = 10.0
        inference_steps: int = 8
        guidance_scale: float = 6.0
        src_audio: str | None = None
        audio_cover_strength: float = 0.5
        bpm: int | None = None
        keyscale: str = ""
        timesignature: str = ""
        infer_method: str = "ode"
        thinking: bool = False
        use_cot_caption: bool = False
        use_cot_metas: bool = False
        use_cot_language: bool = False
        repainting_start: float = 0.0
        repainting_end: float = -1.0

    @dataclass
    class _FakeGenConfig:
        batch_size: int = 1
        use_random_seed: bool = True
        audio_format: str = "wav"

    def _fake_generate_music(
        _handler: Any,
        _llm: Any,
        params: Any,
        config: Any,
        save_dir: str | None = None,
    ) -> Any:
        idx = len(observed_calls)
        src_dur = float(sf.info(str(params.src_audio)).duration) if params.src_audio else 0.0
        observed_calls.append(
            {
                "src_audio": params.src_audio,
                "src_dur": src_dur,
                "batch_size": config.batch_size,
            }
        )
        out_dir = Path(save_dir or tmp_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        cand_wav = out_dir / f"cand_{idx}.wav"
        _write_tone_wav(cand_wav, sr=48000, duration_sec=4.0, amp=0.28 + 0.04 * idx)
        return SimpleNamespace(success=True, error=None, audios=[{"path": str(cand_wav)}])

    fake_pkg = types.ModuleType("acestep")
    fake_handler_mod = types.ModuleType("acestep.handler")
    fake_handler_mod.AceStepHandler = _FakeHandler  # type: ignore[attr-defined]
    fake_inf_mod = types.ModuleType("acestep.inference")
    fake_inf_mod.GenerationParams = _FakeGenParams  # type: ignore[attr-defined]
    fake_inf_mod.GenerationConfig = _FakeGenConfig  # type: ignore[attr-defined]
    fake_inf_mod.generate_music = _fake_generate_music  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "acestep", fake_pkg)
    monkeypatch.setitem(sys.modules, "acestep.handler", fake_handler_mod)
    monkeypatch.setitem(sys.modules, "acestep.inference", fake_inf_mod)

    cache_dir = tmp_path / "cache"
    model_dir = cache_dir / "acestep-v15-xl-sft"
    core_dir = cache_dir / "acestep-v15-core"
    for d in (model_dir, core_dir / "vae", core_dir / "Qwen3-Embedding-0.6B"):
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")

    out_wav = tmp_path / "xl_sft_winner.wav"
    ranking_out: dict[str, Any] = {}
    res = _run_acestep_v15_handler(
        model_dir=model_dir,
        cache_dir=cache_dir,
        source_wav_path=long_source,
        output_wav_path=out_wav,
        prompt="Underground UK garage club remix, warm rolling sub bass, crisp 2-step drums",
        duration_sec=5.0,
        checkpoint_id="ACE-Music/acestep-v15-xl-sft",
        routed_flash_to_xl_turbo=False,
        has_source_audio=True,
        retake_at_sec=None,
        remix_strength=0.68,
        lora_path=None,
        lora_scale=0.75,
        conditioning={
            "target_genre": "uk_garage",
            "bpm": 144.0,
            "key_musical": "G minor",
            "num_candidates": 2,
            "inference_steps": 32,
        },
        ranking_out=ranking_out,
        effective_engine="ace_step_15_xl_sft",
    )
    assert res is not None
    ran_ok, fb_reason, _mode, _ckpt = res
    assert ran_ok is True
    assert fb_reason is None
    assert out_wav.is_file()
    assert len(observed_calls) == 2
    assert all(call["batch_size"] == 1 for call in observed_calls)
    assert all(
        str(call["src_audio"]).endswith("cover_source_window.wav") for call in observed_calls
    )
    assert all(4.9 <= call["src_dur"] <= 5.1 for call in observed_calls)
    assert ranking_out["num_candidates"] == 2
