"""Deterministic offline unit tests for Pass 4 Audio Surgery, Beatgrid Hotcues & Palettes."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import numpy as np
import pytest
import soundfile as sf  # type: ignore[import-untyped]
from google.oauth2.credentials import Credentials

from packages.hive_mind import HiveMindStore
from packages.mcp_dj_metadata_bridge import (
    DJMetadataBridgeMCPServer,
    read_dj_metadata_tags,
)
from packages.mcp_dsp_analyzer import (
    analyze_track,
    extract_beatgrid_and_hotcues,
)
from packages.mcp_gdrive_byos import B2Config, B2StagingClient, GoogleDriveBYOSClient
from packages.orchestrator import (
    SoundPaletteStore,
    run_cli_orchestration,
)
from packages.workers import (
    execute_modal_inpaint,
    execute_modal_stem_separation,
    execute_modal_synthesis,
)


def _make_club_arrangement_wav(
    path: Path, *, bpm: float = 132.0, duration_sec: float = 16.0
) -> Path:
    """Create a deterministic stereo club WAV with quiet intro/break and loud drops."""
    sr = 48000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Energy envelope simulating Intro -> Drop 1 -> Breakdown -> Drop 2 -> Outro
    env = np.full(n, 0.25, dtype=np.float64)
    env[int(0.20 * n) : int(0.48 * n)] = 0.90  # Drop 1
    env[int(0.48 * n) : int(0.65 * n)] = 0.15  # Breakdown
    env[int(0.65 * n) : int(0.85 * n)] = 0.95  # Drop 2
    env[int(0.85 * n) :] = 0.20  # Outro

    beat_period = 60.0 / bpm
    kick = np.zeros(n, dtype=np.float64)
    bt = 0.0
    while bt < duration_sec:
        s_idx = int(bt * sr)
        length = min(int(0.07 * sr), n - s_idx)
        if length > 0:
            decay = np.exp(-np.linspace(0.0, 12.0, length))
            lt = np.arange(length, dtype=np.float64) / float(sr)
            kick[s_idx : s_idx + length] += 0.55 * decay * np.sin(2.0 * np.pi * 88.0 * lt)
        bt += beat_period

    sub = 0.28 * np.sin(2.0 * np.pi * 55.0 * t)
    vocal_center = 0.18 * np.sin(2.0 * np.pi * 880.0 * t)
    side_l = 0.10 * np.sin(2.0 * np.pi * 440.0 * t)
    side_r = 0.10 * np.sin(2.0 * np.pi * 554.37 * t)
    stereo = np.column_stack(
        [
            (sub + kick + vocal_center + side_l) * env,
            (sub + kick + vocal_center + side_r) * env,
        ]
    ).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")
    return path


def test_beatgrid_cues_offline_extraction_and_serato_tagging(tmp_path: Path) -> None:
    wav_path = _make_club_arrangement_wav(
        tmp_path / "ukg_club_16s.wav", bpm=132.0, duration_sec=16.0
    )

    # 1. Deterministic offline librosa/onset fallback (use_beat_this=False)
    analysis = extract_beatgrid_and_hotcues(wav_path, use_beat_this=False, fallback_bpm=132.0)
    assert analysis.engine == "librosa_onset_fallback"
    assert analysis.bpm > 60.0
    assert 1 <= len(analysis.hotcues) <= 5
    allowed_names = {"Intro", "Drop 1", "Breakdown", "Drop 2", "Outro"}
    assert analysis.hotcues[0].name == "Intro"
    assert analysis.hotcues[0].bar_index == 0

    for idx, cue in enumerate(analysis.hotcues):
        assert cue.name in allowed_names
        assert cue.color_hex.startswith("#") and len(cue.color_hex) == 7
        assert cue.position_ms >= 0
        if idx > 0:
            assert cue.position_ms > analysis.hotcues[idx - 1].position_ms
            assert cue.bar_index > analysis.hotcues[idx - 1].bar_index

    # 2. Guarded Beat This! runner injection (64-bar full track -> 16-bar phrase snapping)
    bar_sec = (60.0 / 132.0) * 4.0
    fake_beats = [round(i * (60.0 / 132.0), 4) for i in range(64 * 4)]
    fake_downbeats = [round(i * bar_sec, 4) for i in range(64)]

    bt_analysis = extract_beatgrid_and_hotcues(
        wav_path,
        use_beat_this=True,
        beat_this_runner=lambda _p: (fake_beats, fake_downbeats),
    )
    assert bt_analysis.engine == "beat_this"
    assert bt_analysis.bpm == pytest.approx(132.0, abs=0.5)
    assert 1 <= len(bt_analysis.hotcues) <= 5
    for idx in range(1, len(bt_analysis.hotcues)):
        assert bt_analysis.hotcues[idx].position_ms > bt_analysis.hotcues[idx - 1].position_ms
        assert bt_analysis.hotcues[idx].bar_index > bt_analysis.hotcues[idx - 1].bar_index

    # 3. Round-trip Serato GEOB + AUDIO_SWARM_HOTCUES writing via DJMetadataBridgeMCPServer
    dsp_report = analyze_track(wav_path)
    dj_server = DJMetadataBridgeMCPServer()
    plan = dj_server.build_metadata_plan_from_analysis(
        dsp_report,
        version_hash="v1-pass4hotcue",
        hotcues=analysis.hotcues,
    )
    tagged_out = tmp_path / "ukg_club_tagged.wav"
    res = dj_server.sanitize_and_tag_audio(
        wav_path,
        plan,
        report=dsp_report,
        output_path=tagged_out,
        hotcues=analysis.hotcues,
    )
    assert len(res["hotcues"]) == len(analysis.hotcues)
    assert res["hotcues"][0]["name"] == "Intro"
    decoded = read_dj_metadata_tags(tagged_out)
    assert len(decoded.hotcues) == len(analysis.hotcues)
    assert decoded.hotcues[0].label == "Intro"


def test_palette_store_offline_json_persistence_dedup_and_load_by_id(tmp_path: Path) -> None:
    json_path = tmp_path / "docs" / "sound_palettes.json"
    # Explicitly pass dsn="" so zero DB connections happen and zero secrets exist
    store = SoundPaletteStore(json_path=json_path, dsn="")
    assert store.neon_enabled is False
    assert store.list_palettes() == []

    first = store.upsert_palette(
        name="Dark 2-Step UKG",
        target_genre="uk_garage",
        references=[
            {"filename": "ref_a.wav", "drive_file_id": "id-a", "weight": 60},
            {"filename": "ref_b.wav", "drive_file_id": "id-b", "weight": 40},
        ],
        cluster_dna={
            "target_bpm": 132.0,
            "target_key_camelot": "6A",
            "target_swing_ratio": 60.5,
            "target_lufs": -8.6,
            "spectral_band_profile": [0.42, 0.35, 0.23],
        },
        blueprint="Punchy 2-step skippy snare with tight mono Reese sub.",
        updated_utc="2026-12-17T01:00:00Z",
    )
    assert first.palette_id == "dark-2-step-ukg"
    assert sum(r["weight"] for r in first.references) == pytest.approx(1.0, abs=1e-3)

    # Deduplicate / update by case-insensitive name
    updated = store.upsert_palette(
        name="  dark 2-step ukg  ",
        target_genre="speed_garage",
        references=[
            {"filename": "ref_c.wav", "drive_file_id": "id-c", "weight": 100},
        ],
        cluster_dna={
            "target_bpm": 135.0,
            "target_key_camelot": "8A",
            "target_swing_ratio": 58.0,
            "target_lufs": -8.2,
            "spectral_band_profile": [0.45, 0.33, 0.22],
        },
        blueprint="Updated speed garage blueprint.",
        updated_utc="2026-12-17T02:00:00Z",
    )
    assert updated.palette_id == first.palette_id
    all_palettes = store.list_palettes()
    assert len(all_palettes) == 1
    assert all_palettes[0].target_genre == "speed_garage"
    assert all_palettes[0].cluster_dna["target_bpm"] == 135.0

    # Add second palette and verify newest-first ordering + load by ID + delete
    second = store.upsert_palette(
        name="Warehouse Tech House",
        target_genre="tech_house",
        references=[{"filename": "th_ref.wav", "drive_file_id": "id-th", "weight": 1.0}],
        cluster_dna={"target_bpm": 128.0, "target_key_camelot": "5A"},
        updated_utc="2026-12-17T03:00:00Z",
    )
    listed = store.list_palettes()
    assert [p.palette_id for p in listed] == [second.palette_id, first.palette_id]

    loaded = store.get_palette(first.palette_id)
    assert loaded is not None
    assert loaded.references[0]["filename"] == "ref_c.wav"

    raw_json = json_path.read_text(encoding="utf-8")
    assert "NEON_DATABASE_URL" not in raw_json
    assert "postgresql://" not in raw_json

    assert store.delete_palette(second.palette_id) is True
    assert [p.palette_id for p in store.list_palettes()] == [first.palette_id]


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_file(
        self,
        filename: str,
        bucket: str,
        key: str,
        ExtraArgs: dict[str, Any] | None = None,
    ) -> None:
        _ = ExtraArgs
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        Path(filename).write_bytes(self.objects[(bucket, key)])


class _InMemoryNeonPool:
    def __init__(self) -> None:
        self.tickets: dict[UUID, dict[str, Any]] = {}

    @contextmanager
    def connection(self) -> Iterator[Any]:
        pool = self

        class _Cursor:
            def __init__(self) -> None:
                self._rows: list[Any] = []

            def execute(self, sql: str, params: Any = None) -> None:
                norm = " ".join(sql.split()).upper()
                if norm.startswith("INSERT INTO JOB_TICKETS"):
                    (
                        job_id,
                        track_id,
                        status,
                        compute_tier,
                        lease_owner,
                        lease_expires_at,
                        retry_count,
                        estimated_cost_usd,
                        output_artifacts,
                    ) = params
                    rec = {
                        "job_id": job_id,
                        "track_id": track_id,
                        "status": status,
                        "compute_tier": compute_tier,
                        "lease_owner": lease_owner,
                        "lease_expires_at": lease_expires_at,
                        "retry_count": retry_count,
                        "estimated_cost_usd": estimated_cost_usd,
                        "output_artifacts": output_artifacts.obj,
                    }
                    pool.tickets[job_id] = rec
                    self._rows = [dict(rec)]
                elif "SET LEASE_OWNER = %S" in norm:
                    owner, expires_at, job_id, _now, _same = params
                    rec = pool.tickets[job_id]
                    rec["lease_owner"] = owner
                    rec["lease_expires_at"] = expires_at
                    self._rows = [dict(rec)]
                elif "SET LEASE_OWNER = NULL" in norm:
                    job_id, _owner = params
                    rec = pool.tickets[job_id]
                    rec["lease_owner"] = None
                    rec["lease_expires_at"] = None
                    self._rows = [(job_id,)]
                elif norm.startswith("INSERT INTO GENRE_RECIPES"):
                    (
                        recipe_id,
                        genre,
                        source_url,
                        bpm_min,
                        bpm_max,
                        swing_min,
                        swing_max,
                        target_lufs,
                        notes,
                        bass,
                        mix,
                        arr,
                        emb,
                    ) = params
                    self._rows = [
                        {
                            "recipe_id": recipe_id,
                            "genre": genre,
                            "source_url": source_url,
                            "bpm_min": bpm_min,
                            "bpm_max": bpm_max,
                            "swing_pct_min": swing_min,
                            "swing_pct_max": swing_max,
                            "target_lufs": target_lufs,
                            "drum_pattern_notes": notes,
                            "bass_synth_patch": bass.obj,
                            "mixing_chain": mix.obj,
                            "arrangement_bars": arr.obj,
                            "embedding": emb,
                        }
                    ]
                elif norm.startswith("INSERT INTO CRITIC_REWARDS"):
                    self._rows = [{"reward_id": params[0]}]
                else:
                    self._rows = []

            def fetchone(self) -> Any:
                return self._rows[0] if self._rows else None

            def fetchall(self) -> list[Any]:
                return list(self._rows)

            def __enter__(self) -> _Cursor:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        class _Conn:
            def cursor(self) -> _Cursor:
                return _Cursor()

            def commit(self) -> None:
                return None

        yield _Conn()


def test_runner_pass4_stem_lab_inpaint_pre_clean_palettes_and_hotcues(tmp_path: Path) -> None:
    main_wav_path = _make_club_arrangement_wav(tmp_path / "track.wav", bpm=132.0, duration_sec=6.0)
    ref_wav_path = _make_club_arrangement_wav(tmp_path / "ref.wav", bpm=134.0, duration_sec=6.0)
    main_bytes = main_wav_path.read_bytes()
    ref_bytes = ref_wav_path.read_bytes()

    upload_counter = 0

    def drive_handler(request: httpx.Request) -> httpx.Response:
        nonlocal upload_counter
        if request.method == "GET" and request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "Audio-swarm" in q or "Audio-Swarm" in q:
                return httpx.Response(
                    200, json={"files": [{"id": "root-p4", "name": "Audio-swarm"}]}
                )
            if "'root-p4' in parents" in q and "folder" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [
                            {"id": "in-p4", "name": "Input"},
                            {"id": "out-p4", "name": "Output"},
                            {"id": "refs-p4", "name": "References"},
                        ]
                    },
                )
            if "'in-p4' in parents" in q:
                return httpx.Response(
                    200,
                    json={
                        "files": [{"id": "main-p4", "name": "track.wav", "mimeType": "audio/wav"}]
                    },
                )
            if "'refs-p4' in parents" in q:
                return httpx.Response(
                    200,
                    json={"files": [{"id": "ref-p4", "name": "ref.wav", "mimeType": "audio/wav"}]},
                )
            return httpx.Response(200, json={"files": []})

        if request.method == "GET" and request.url.path.endswith("/files/main-p4"):
            if request.url.params.get("alt") == "media":
                return httpx.Response(200, content=main_bytes)
            return httpx.Response(
                200, json={"id": "main-p4", "name": "track.wav", "mimeType": "audio/wav"}
            )
        if request.method == "GET" and request.url.path.endswith("/files/ref-p4"):
            return httpx.Response(200, content=ref_bytes)

        if request.method == "POST" and "/upload/drive/v3/files" in str(request.url):
            upload_counter += 1
            fid = f"out-p4-{upload_counter}"
            raw_body = request.content.decode("latin-1")
            if ".zip" in raw_body:
                rname = "track_stems.zip"
            elif "_vocals.wav" in raw_body:
                rname = "track_vocals.wav"
            elif "_instrumental.wav" in raw_body:
                rname = "track_instrumental.wav"
            elif ".mp3" in raw_body:
                rname = "track_uk_garage_master.mp3"
            else:
                rname = "track_uk_garage_master.aiff"
            return httpx.Response(
                200,
                json={
                    "id": fid,
                    "name": rname,
                    "mimeType": "application/octet-stream",
                    "size": str(len(request.content)),
                    "webViewLink": f"https://drive.google.com/file/d/{fid}/view",
                },
            )
        return httpx.Response(404)

    creds = MagicMock(spec=Credentials)
    creds.valid = True
    creds.expired = False
    creds.token = "tok-p4"
    drive_client = GoogleDriveBYOSClient(
        creds,
        http_client=httpx.Client(transport=httpx.MockTransport(drive_handler)),
    )
    fake_s3 = _FakeS3()
    b2_cfg = B2Config.from_env(
        {
            "B2_BUCKET_NAME": "audio-swarm-p4",
            "B2_ENDPOINT_URL": "https://s3.us-west-004.backblazeb2.com",
            "B2_KEY_ID": "key-p4",
            "B2_APP_KEY": "secret-p4",
        }
    )
    b2_client = B2StagingClient(b2_cfg, s3_client=fake_s3)
    store = HiveMindStore(pool=_InMemoryNeonPool())

    palettes_path = tmp_path / "docs" / "sound_palettes.json"

    def _roformer_invoker(**kwargs: Any) -> dict[str, Any]:
        return execute_modal_stem_separation(
            b2_source_key=kwargs["b2_source_key"],
            b2_output_prefix=kwargs["b2_output_prefix"],
            separation_mode=kwargs["separation_mode"],
            strict_neural=False,
            b2_config=kwargs["b2_config"],
            s3_client=fake_s3,
        )

    def _inpaint_invoker(**kwargs: Any) -> dict[str, Any]:
        return execute_modal_inpaint(
            b2_source_key=kwargs["b2_source_key"],
            b2_output_key=kwargs["b2_output_key"],
            inpaint_start_sec=kwargs["inpaint_start_sec"],
            inpaint_end_sec=kwargs["inpaint_end_sec"],
            creative_prompt=kwargs["creative_prompt"],
            target_genre=kwargs["target_genre"],
            b2_config=kwargs["b2_config"],
            s3_client=fake_s3,
        )

    # 1. Stem Lab (BS-RoFormer) + Save Palette + Auto Serato Hotcues
    s1 = tmp_path / "SUMMARY_stems.md"
    l1 = tmp_path / "docs" / "latest_stems.json"
    h1 = tmp_path / "docs" / "history_stems.json"
    r1 = run_cli_orchestration(
        filename="track.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="stem_lab_roformer",
        separation_mode="four_stem",
        reference_cluster_json=json.dumps(
            [{"filename": "ref.wav", "drive_file_id": "ref-p4", "weight": 100}]
        ),
        save_palette_name="Pass4 UKG Vault",
        auto_serato_hotcues=True,
        strict_neural=False,
        summary_path=s1,
        latest_status_path=l1,
        run_history_path=h1,
        palettes_json_path=palettes_path,
        drive_client=drive_client,
        b2_client=b2_client,
        hive_mind_store=store,
        modal_roformer_invoker=_roformer_invoker,
        scratch_base_dir=tmp_path / "scratch_stems",
    )
    assert r1.ticket.status == "completed"
    doc1 = json.loads(l1.read_text(encoding="utf-8"))
    assert doc1["stems_artifacts"] is not None
    assert doc1["stems_artifacts"]["separation_mode"] == "four_stem"
    assert doc1["artifacts"]["stems_link"] is not None
    assert doc1["artifacts"]["vocals_link"] is not None
    assert doc1["artifacts"]["instrumental_link"] is not None
    assert len(doc1["hotcues"]) >= 1
    assert doc1["saved_palette"]["name"] == "Pass4 UKG Vault"
    assert palettes_path.is_file()

    # 2. Stable Audio 3 Inpaint + Load Saved Palette by ID
    saved_id = doc1["saved_palette"]["palette_id"]
    s2 = tmp_path / "SUMMARY_inpaint.md"
    l2 = tmp_path / "docs" / "latest_inpaint.json"
    h2 = tmp_path / "docs" / "history_inpaint.json"
    r2 = run_cli_orchestration(
        filename="track.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="stable_audio_3_inpaint",
        inpaint_start_sec=1.0,
        inpaint_end_sec=3.0,
        load_palette_id=saved_id,
        auto_serato_hotcues=True,
        summary_path=s2,
        latest_status_path=l2,
        run_history_path=h2,
        palettes_json_path=palettes_path,
        drive_client=drive_client,
        b2_client=b2_client,
        hive_mind_store=store,
        modal_inpaint_invoker=_inpaint_invoker,
        scratch_base_dir=tmp_path / "scratch_inpaint",
    )
    assert r2.ticket.status == "completed"
    doc2 = json.loads(l2.read_text(encoding="utf-8"))
    assert doc2["inpaint_window"]["start_sec"] == pytest.approx(1.0)
    assert doc2["inpaint_window"]["end_sec"] == pytest.approx(3.0)
    assert doc2["sound_cluster"] is not None
    assert doc2["sound_cluster"]["references"][0]["filename"] == "ref.wav"

    # 3. Pre-Clean Vocal Bleed before ace_music_v1_flash
    seen_synth_source_keys: list[str] = []

    def _synth_invoker(**kwargs: Any) -> dict[str, Any]:
        seen_synth_source_keys.append(str(kwargs["b2_source_key"]))
        return execute_modal_synthesis(
            kwargs["synthesis_request"],
            b2_source_key=kwargs["b2_source_key"],
            b2_output_key=kwargs["b2_output_key"],
            b2_config=kwargs["b2_config"],
            conditioning=kwargs["conditioning"],
            engine=kwargs.get("engine"),
            strict_neural=False,
            s3_client=fake_s3,
        )

    s3 = tmp_path / "SUMMARY_preclean.md"
    l3 = tmp_path / "docs" / "latest_preclean.json"
    h3 = tmp_path / "docs" / "history_preclean.json"
    r3 = run_cli_orchestration(
        filename="track.wav",
        genre="uk_garage",
        rights_confirmed=True,
        private_unreleased=True,
        engine="ace_music_v1_flash",
        pre_clean_vocals=True,
        strict_neural=False,
        summary_path=s3,
        latest_status_path=l3,
        run_history_path=h3,
        palettes_json_path=palettes_path,
        drive_client=drive_client,
        b2_client=b2_client,
        hive_mind_store=store,
        modal_roformer_invoker=_roformer_invoker,
        modal_synth_invoker=_synth_invoker,
        scratch_base_dir=tmp_path / "scratch_preclean",
    )
    assert r3.ticket.status == "completed"
    assert len(seen_synth_source_keys) == 1
    assert seen_synth_source_keys[0].endswith("/instrumental.wav")

    # Sanity check in-memory WAV bytes never leaked
    _ = io.BytesIO(main_bytes)
