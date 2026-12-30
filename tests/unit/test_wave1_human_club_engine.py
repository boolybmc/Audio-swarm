"""Wave 1 unit tests: fast Stem Fission, Club Dub export, anti-meta lyrics, seamless DJ mix,
studio console 4-stem finisher, soft-clip mastering, and 16th-note UKG hi-hat swing detector.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as signal  # type: ignore[import-untyped]
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master.club_finisher import (
    apply_bass_harmonic_warmth,
    apply_parallel_drum_glue_and_air,
    attenuate_diffusion_shimmer,
    measure_hf_shimmer_and_mud,
    polish_vocal_stem,
)
from packages.club_midside_master.dj_extended_mix import build_dj_extended_club_mix
from packages.club_midside_master.mastering import apply_true_peak_brickwall_limiter
from packages.mcp_dsp_analyzer.dsp_metrics import (
    compute_loudness_metrics,
    estimate_rhythm_and_grid,
)
from packages.orchestrator.producer_director import plan_director_brief
from packages.orchestrator.runner import run_cli_orchestration
from packages.orchestrator.songwriter_planner import (
    _GENRE_PRODUCER_TEMPLATES,
    _META_LYRIC_BANNED_RE,
    _sanitize_meta_lyrics,
    plan_song_blueprint,
)
from packages.workers.modal_worker import _try_run_stem_fission_separator


def _write_stereo_wav(path: Path, arr: np.ndarray, sr: int = 48000) -> Path:
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim == 1:
        data = np.column_stack([data, data])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sr, subtype="PCM_24", format="WAV")
    return path


def _make_musical_loop(
    duration_sec: float = 6.0, sr: int = 48000, bpm: float = 132.0
) -> np.ndarray:
    n = round(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros((n, 2), dtype=np.float64)
    # Tonal chords + sub + punchy kicks
    chords = (
        0.18 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 261.63 * t)
        + 0.12 * np.sin(2.0 * np.pi * 329.63 * t)
        + 0.25 * np.sin(2.0 * np.pi * 55.0 * t)
    )
    out[:, 0] = chords
    out[:, 1] = chords * 0.96
    beat_samp = round((60.0 / bpm) * sr)
    for pos in range(0, n, beat_samp):
        seg = min(round(0.11 * sr), n - pos)
        tk = np.arange(seg, dtype=np.float64) / float(sr)
        kick = (
            0.50
            * np.exp(-tk * 26.0)
            * np.sin(2.0 * np.pi * (55.0 + 70.0 * np.exp(-tk * 35.0)) * tk)
        )
        out[pos : pos + seg, 0] += kick
        out[pos : pos + seg, 1] += kick
    peak = max(float(np.max(np.abs(out))), 1e-6)
    return out * (0.75 / peak)


def test_stem_fission_default_quality_fast_and_medium(tmp_path: Path, monkeypatch: Any) -> None:
    sf_dir = tmp_path / "stem-fission"
    sf_dir.mkdir(parents=True, exist_ok=True)
    # Populate minimal cached checkpoint filenames for v1-Small, v1-Large, dereverb-v1-Large
    for fname in (
        "stem-fission-v1-Small-encoder-001.pt",
        "stem-fission-v1-Small-separator-001.pt",
        "stem-fission-v1-Large-encoder-001.pt",
        "stem-fission-v1-Large-vocals-001.pt",
        "stem-fission-v1-Large-drums-001.pt",
        "stem-fission-v1-Large-bass-001.pt",
        "stem-fission-dereverb-v1-Large-encoder-001.pt",
        "stem-fission-dereverb-v1-Large-separator-001.pt",
    ):
        (sf_dir / fname).write_bytes(b"ckpt")

    src_wav = _write_stereo_wav(tmp_path / "src.wav", _make_musical_loop(2.0))
    calls: list[dict[str, Any]] = []

    class _FakeSep:
        def __init__(self, variant: str) -> None:
            self.variant = variant

        @classmethod
        def from_pretrained(
            cls,
            variant: str,
            *,
            stems: Any = None,
            weights_dir: str = "",
            quality: str = "",
        ) -> _FakeSep:
            calls.append({"variant": variant, "stems": stems, "quality": quality})
            return cls(variant)

        def separate(self, waveform: np.ndarray, sr: int) -> dict[str, np.ndarray]:
            if self.variant == "dereverb-v1-Large":
                return {"vocals": waveform * 0.8, "reverb": waveform * 0.2}
            return {
                "vocals": waveform * 0.25,
                "drums": waveform * 0.25,
                "bass": waveform * 0.25,
                "other": waveform * 0.25,
            }

    fake_mod = types.SimpleNamespace(
        StemSeparator=_FakeSep,
        load_audio=lambda p: (sf.read(p, dtype="float64", always_2d=True)[0], 48000),
        save_wav=lambda dest, arr, sr: sf.write(dest, arr, sr, subtype="PCM_24", format="WAV"),
    )
    monkeypatch.setitem(sys.modules, "stem_fission", fake_mod)

    # 1. stem_fission_fast -> v1-Small defaults to quality="highest"
    stems_fast, err_fast = _try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_fast",
        out_dir=tmp_path / "out_fast",
        cache_dir=tmp_path,
    )
    assert err_fast is None and stems_fast is not None
    assert calls[-1]["variant"] == "v1-Small"
    assert calls[-1]["quality"] == "highest"

    # 2. stem_fission_large -> v1-Large defaults to quality="medium" (6x faster)
    stems_large, err_large = _try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_large",
        out_dir=tmp_path / "out_large",
        cache_dir=tmp_path,
    )
    assert err_large is None and stems_large is not None
    assert calls[-1]["variant"] == "v1-Large"
    assert calls[-1]["quality"] == "medium"

    # 3. stem_fission_dereverb -> dereverb-v1-Large defaults to quality="medium"
    stems_derev, err_derev = _try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_dereverb",
        out_dir=tmp_path / "out_derev",
        cache_dir=tmp_path,
    )
    assert err_derev is None and stems_derev is not None
    assert calls[-1]["variant"] == "dereverb-v1-Large"
    assert calls[-1]["quality"] == "medium"

    # 4. Explicit quality override is respected
    _, err_override = _try_run_stem_fission_separator(
        src_wav,
        separation_mode="stem_fission_large",
        out_dir=tmp_path / "out_override",
        cache_dir=tmp_path,
        quality="highest",
    )
    assert err_override is None
    assert calls[-1]["quality"] == "highest"


def test_runner_stem_fission_fast_fallback_and_club_dub_export(tmp_path: Path) -> None:
    from packages.mcp_gdrive_byos.drive_client import DriveFileEntry

    sr = 48000
    loop = _make_musical_loop(8.0, sr=sr, bpm=132.0)
    b2_store: dict[str, bytes] = {}
    drive_uploads: list[str] = []

    class _FakeDrive:
        def list_input_files(self) -> list[DriveFileEntry]:
            return []

        def list_reference_files(self) -> list[DriveFileEntry]:
            return []

        def upload_output(
            self,
            local_path: Path,
            *,
            output_folder_id: str | None = None,
            remote_name: str | None = None,
            manifest: Any = None,
        ) -> DriveFileEntry:
            _ = (output_folder_id, manifest)
            name = remote_name or local_path.name
            drive_uploads.append(name)
            return DriveFileEntry(
                file_id=f"drv-{len(drive_uploads)}",
                name=name,
                mime_type="audio/aiff" if name.endswith(".aiff") else "audio/mpeg",
                size_bytes=local_path.stat().st_size,
            )

        def get_file_metadata(self, file_id: str) -> DriveFileEntry:
            return DriveFileEntry(file_id=file_id, name="track.wav", mime_type="audio/wav")

        @property
        def config(self) -> Any:
            return types.SimpleNamespace(
                input_folder_id="in",
                output_folder_id="out",
                shortlist_folder_id="short",
                reference_folder_id="ref",
            )

    class _FakeB2:
        provider = "backblaze_b2"
        config = types.SimpleNamespace(
            endpoint_url="https://s3.us-west-004.backblazeb2.com",
            bucket_name="test-bucket",
            access_key_id="k",
            secret_access_key="s",
            region_name="us-west-004",
            provider="backblaze_b2",
        )

        def upload_file(self, local_path: Path, key: str, **kwargs: Any) -> str:
            _ = kwargs
            b2_store[key] = Path(local_path).read_bytes()
            return key

        def download_file(self, key: str, dest: Path) -> Path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b2_store[key])
            return dest

        def delete_object(self, key: str) -> None:
            b2_store.pop(key, None)

        def to_worker_config(self) -> dict[str, str]:
            return {"provider": "backblaze_b2", "bucket": "test"}

    class _FakeStore:
        def apply_schema(self) -> None:
            pass

        def seed_genre_recipes(self) -> None:
            pass

        def upsert_job_ticket(self, ticket: Any) -> Any:
            return ticket

        def acquire_lease(self, job_id: Any, owner: str, ttl_seconds: int = 600) -> Any:
            _ = (job_id, owner, ttl_seconds)
            return None

        def release_lease(self, job_id: Any, owner: str) -> None:
            _ = (job_id, owner)

        def list_genre_recipes(self, target_genre: str) -> list[Any]:
            _ = target_genre
            return []

        def record_reward_score(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def log_critic_reward(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def close(self) -> None:
            pass

    def _fake_synth(**kwargs: Any) -> dict[str, Any]:
        out_key = str(kwargs["b2_output_key"])
        wav_p = _write_stereo_wav(tmp_path / "synth_cand.wav", loop, sr=sr)
        b2_store[out_key] = wav_p.read_bytes()
        return {
            "b2_output_key": out_key,
            "engine_used": "ace_music_v1_flash",
            "model_mode": "ace_music_v1_flash_gpu",
            "gpu_type": "L4",
            "is_fallback": False,
            "elapsed_sec": 3.5,
        }

    roformer_modes_tried: list[str] = []

    def _fake_roformer(**kwargs: Any) -> dict[str, Any]:
        mode = str(kwargs.get("separation_mode", ""))
        roformer_modes_tried.append(mode)
        if mode == "stem_fission_fast":
            raise RuntimeError("simulated fast timeout")
        prefix = str(kwargs["b2_output_prefix"]).rstrip("/")
        stems_keys: dict[str, str] = {}
        for role, scale in (("drums", 0.45), ("bass", 0.30), ("vocals", 0.10), ("other", 0.25)):
            p = _write_stereo_wav(tmp_path / f"stem_{role}.wav", loop * scale, sr=sr)
            k = f"{prefix}/{role}.wav"
            b2_store[k] = p.read_bytes()
            stems_keys[role] = k
        return {
            "model_mode": mode,
            "stems_b2_keys": stems_keys,
        }

    res = run_cli_orchestration(
        filename="",
        genre="uk_garage",
        engine="ace_music_v1_flash",
        creative_prompt="Dark London 2-step garage club groove",
        studio_mode="create",
        quality_mode="fast",
        club_humanizer=True,
        club_humanize_stems=True,
        dj_extended_mix=True,
        rights_confirmed=True,
        private_unreleased=True,
        summary_path=tmp_path / "SUMMARY.md",
        latest_status_path=tmp_path / "docs" / "latest_status.json",
        run_history_path=tmp_path / "docs" / "run_history.json",
        drive_client=_FakeDrive(),  # type: ignore[arg-type]
        b2_client=_FakeB2(),  # type: ignore[arg-type]
        hive_mind_store=_FakeStore(),  # type: ignore[arg-type]
        modal_synth_invoker=_fake_synth,
        modal_roformer_invoker=_fake_roformer,
        env={"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "sec"},
    )
    assert res.ticket.status == "completed"
    assert roformer_modes_tried == ["stem_fission_fast", "subroformer_4stem_48k"]
    arts = res.ticket.output_artifacts
    assert arts.get("club_humanize_stems_source") == "subroformer_4stem_48k"
    assert arts.get("club_humanizer_mode") == "4stem_hybrid_club_mixdown"
    assert arts.get("dj_extended_mix_arrangement_mode") == "natural_record"
    assert arts.get("dj_extended_mix_bars") == "0+0"
    if shutil.which("ffmpeg") is not None:
        assert arts.get("drive_output_dub_mp3_file_id")
        assert str(arts.get("drive_output_dub_mp3_filename", "")).endswith("_dub.mp3")
        assert any(name.endswith("_dub.mp3") for name in drive_uploads)


def test_anti_meta_human_lyricist_and_producer_director_clean_phrasing() -> None:
    # 1. All 4 deterministic vocal templates have ZERO meta buzzwords in sung lines
    for genre_key, tpl in _GENRE_PRODUCER_TEMPLATES.items():
        for line in tpl["lyrics_vocal"].splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("["):
                continue
            assert not _META_LYRIC_BANNED_RE.search(stripped), (
                f"Meta buzzword found in {genre_key} template line: {stripped!r}"
            )

    # 2. _sanitize_meta_lyrics cleans sung buzzwords while preserving [Bracket] notes verbatim
    dirty_lyrics = (
        "[Drop 1 - Full Swung 2-Step Groove, Warped FM Wobble Bass, Chopped Vocal Hook]\n"
        "Lost in the two-step craze until the dawn\n"
        "Feel it when the wobble bites all night long\n"
        "(Reload it, spin it back)\n"
        "Stay with me till the morning light\n"
    )
    cleaned = _sanitize_meta_lyrics(dirty_lyrics, "uk_garage")
    lines = cleaned.splitlines()
    assert (
        lines[0] == "[Drop 1 - Full Swung 2-Step Groove, Warped FM Wobble Bass, Chopped Vocal Hook]"
    )
    assert lines[4] == "Stay with me till the morning light"
    for sung in lines[1:]:
        assert not _META_LYRIC_BANNED_RE.search(sung), f"Unsanitized sung line: {sung!r}"
    assert lines[3].startswith("(") and lines[3].endswith(")")

    # 3. Gemini songwriter output is sanitized, while explicit user lyrics pass untouched
    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            return types.SimpleNamespace(
                text=json.dumps(
                    {
                        "producer_caption": (
                            "Modern dark London UK garage club weapon with crisp 2-step drums, "
                            "warm warped FM bass, Rhodes minor-9th chords, and soulful UK vocals."
                        ),
                        "lyrics_with_tags": dirty_lyrics,
                        "is_instrumental": False,
                        "bpm": 132,
                        "keyscale": "A minor",
                        "negative_prompt": "brass horns, saxophone",
                    }
                )
            )

    fake_client = types.SimpleNamespace(models=_FakeModels())
    plan_ai = plan_song_blueprint(
        creative_prompt="Dark London UK garage banger",
        target_genre="uk_garage",
        is_private_unreleased=False,
        gemini_client=fake_client,
    )
    assert plan_ai.source == "gemini_songwriter"
    for line in plan_ai.lyrics_with_tags.splitlines():
        if line.strip() and not line.strip().startswith("["):
            assert not _META_LYRIC_BANNED_RE.search(line)

    explicit = "Two-step wobble reload custom user line"
    plan_explicit = plan_song_blueprint(
        creative_prompt="Dark London UK garage banger",
        target_genre="uk_garage",
        explicit_lyrics=explicit,
        is_private_unreleased=True,
    )
    assert explicit in plan_explicit.lyrics_with_tags

    # 4. producer_director prompt uses clean musical phrasing (no Camelot or decimal swing %)
    brief = plan_director_brief(target_genre="uk_garage", use_gemini=False)
    assert "(8A)" not in brief.describe_your_track_prompt
    assert "(4A)" not in brief.describe_your_track_prompt
    assert "% human swing" not in brief.describe_your_track_prompt


def test_dj_extended_mix_bar_overlap_energy_intro_and_energy_hotcues(tmp_path: Path) -> None:
    sr = 48000
    bpm = 132.0
    bar_sec = 4.0 * (60.0 / bpm)
    bar_samples = round(bar_sec * sr)
    n_bars = 24
    n = n_bars * bar_samples
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Build a 24-bar track with distinct sections:
    # Bars 0..3: quiet melodic intro (low RMS -> intro_energy_ratio < 0.55)
    # Bars 4..11: loud Drop 1 (sub + drums + chords)
    # Bars 12..15: quiet Breakdown
    # Bars 16..23: loud Drop 2
    drums = np.zeros((n, 2), dtype=np.float64)
    bass = np.zeros((n, 2), dtype=np.float64)
    chords = np.column_stack(
        [0.10 * np.sin(2.0 * np.pi * 220.0 * t), 0.10 * np.sin(2.0 * np.pi * 330.0 * t)]
    )
    for bar in range(n_bars):
        s0 = bar * bar_samples
        s1 = s0 + bar_samples
        tb = t[s0:s1]
        if (4 <= bar < 12) or (16 <= bar < 24):
            drums[s0:s1, 0] = 0.40 * np.sin(2.0 * np.pi * 180.0 * tb)
            drums[s0:s1, 1] = 0.40 * np.sin(2.0 * np.pi * 180.0 * tb)
            bass[s0:s1, 0] = 0.55 * np.sin(2.0 * np.pi * 55.0 * tb)
            bass[s0:s1, 1] = 0.55 * np.sin(2.0 * np.pi * 55.0 * tb)
        else:
            # Quiet intro / breakdown
            chords[s0:s1] *= 0.65

    main = drums + bass + chords
    main_wav = _write_stereo_wav(tmp_path / "structured_main.wav", main, sr=sr)
    drums_wav = _write_stereo_wav(tmp_path / "structured_drums.wav", drums, sr=sr)
    bass_wav = _write_stereo_wav(tmp_path / "structured_bass.wav", bass, sr=sr)

    ext = build_dj_extended_club_mix(
        main_wav,
        tmp_path / "structured_ext.wav",
        bpm=bpm,
        stem_paths={"drums": drums_wav, "bass": bass_wav},
        intro_bars=16,
        outro_bars=16,
    )
    assert ext.used_stems is True
    main_sec = n / float(sr)
    # 16+16 bars minus 2+2 bar overlap = net +28 bars (~50.9s), shorter than 32 bars (~58.2s)
    assert main_sec + 46.0 < ext.total_duration_sec < main_sec + 54.0

    # Energy-aware quiet intro: opening 12 bars should have almost zero 55 Hz sub bass
    ext_audio, _ = sf.read(str(ext.output_path), dtype="float64", always_2d=True)
    intro_body = ext_audio[: 12 * bar_samples]
    sos_sub = signal.butter(2, 90.0 / (0.5 * sr), btype="lowpass", output="sos")
    intro_sub = signal.sosfiltfilt(sos_sub, intro_body[:, 0])
    intro_sub_rms = float(np.sqrt(np.mean(np.square(intro_sub))))
    drop1_body = ext_audio[18 * bar_samples : 22 * bar_samples]
    drop1_sub = signal.sosfiltfilt(sos_sub, drop1_body[:, 0])
    drop1_sub_rms = float(np.sqrt(np.mean(np.square(drop1_sub))))
    assert intro_sub_rms < drop1_sub_rms * 0.20

    # Energy-curve hotcues: Drop 1 snaps near bar 18, Breakdown near 26, Drop 2 near 30
    cues = {c.name: c for c in ext.hotcues}
    assert [c.name for c in ext.hotcues] == ["Intro", "Drop 1", "Breakdown", "Drop 2", "Outro"]
    times = [c.position_ms for c in ext.hotcues]
    assert times == sorted(times) and len(set(times)) == 5
    # Drop 1 must be strictly AFTER main_start (bar 14) because bars 0..3 were quiet intro!
    assert cues["Drop 1"].bar_index >= 16
    assert cues["Breakdown"].bar_index > cues["Drop 1"].bar_index
    assert cues["Drop 2"].bar_index > cues["Breakdown"].bar_index


def test_club_finisher_adaptive_shimmer_console_stages_and_soft_clip_master() -> None:
    sr = 48000
    n = sr * 3
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(123)

    # 1. Adaptive shimmer: preserves clean audio while cutting heavy diffusion fizz
    clean_mix = np.column_stack(
        [
            0.35 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1000.0 * t),
            0.35 * np.sin(2.0 * np.pi * 60.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1000.0 * t),
        ]
    )
    clean_sh, _ = measure_hf_shimmer_and_mud(clean_mix, sr)
    assert clean_sh <= 0.015
    clean_out = attenuate_diffusion_shimmer(clean_mix, sr, strength=0.60)
    assert float(np.max(np.abs(clean_out - clean_mix))) < 1e-3

    sos_hf = signal.butter(
        3, [7000.0 / (0.5 * sr), 13000.0 / (0.5 * sr)], btype="bandpass", output="sos"
    )
    fizzy_hf = 0.25 * signal.sosfiltfilt(sos_hf, rng.standard_normal(n))
    fizzy_mix = clean_mix + np.column_stack([fizzy_hf, fizzy_hf])
    sh_before, _ = measure_hf_shimmer_and_mud(fizzy_mix, sr)
    assert sh_before > 0.025
    fizzy_out = attenuate_diffusion_shimmer(fizzy_mix, sr, strength=0.60)
    sh_after, _ = measure_hf_shimmer_and_mud(fizzy_out, sr)
    assert sh_after < sh_before
    hf_before_rms = float(np.sqrt(np.mean(np.square(signal.sosfiltfilt(sos_hf, fizzy_mix[:, 0])))))
    hf_after_rms = float(np.sqrt(np.mean(np.square(signal.sosfiltfilt(sos_hf, fizzy_out[:, 0])))))
    assert hf_after_rms < hf_before_rms * 0.85

    # 2. Parallel NYC drum glue + Silk Air shelf
    drums_out = apply_parallel_drum_glue_and_air(clean_mix, sr)
    assert drums_out.shape == clean_mix.shape and np.all(np.isfinite(drums_out))

    # 3. Bass small-speaker warmth keeps <85 Hz pure mono while warming 95-380 Hz
    bass_in = np.column_stack(
        [
            0.40 * np.sin(2.0 * np.pi * 55.0 * t) + 0.25 * np.sin(2.0 * np.pi * 180.0 * t),
            0.25 * np.sin(2.0 * np.pi * 55.0 * t + 0.6) + 0.25 * np.sin(2.0 * np.pi * 180.0 * t),
        ]
    )
    bass_out = apply_bass_harmonic_warmth(bass_in, sr, drive=0.28)
    sos_85 = signal.butter(2, 85.0 / (0.5 * sr), btype="lowpass", output="sos")
    sub_l = signal.sosfiltfilt(sos_85, bass_out[:, 0])
    sub_r = signal.sosfiltfilt(sos_85, bass_out[:, 1])
    corr = float(np.corrcoef(sub_l, sub_r)[0, 1])
    assert corr > 0.995

    # 4. Vocal dub micro-throw adds subtle L/R stereo width to a mono vocal
    vocal_mono = 0.35 * np.sin(2.0 * np.pi * 1200.0 * t) * np.exp(-np.mod(t, 0.5) * 6.0)
    vocal_in = np.column_stack([vocal_mono, vocal_mono])
    vocal_out = polish_vocal_stem(vocal_in, sr)
    side_energy = float(np.sqrt(np.mean(np.square(vocal_out[:, 0] - vocal_out[:, 1]))))
    assert side_energy > 1e-4

    # 5. Mastering 4x-oversampled pre-limiter soft-clipper preserves true-peak & crest bounds
    punchy = _make_musical_loop(4.0, sr=sr, bpm=132.0)
    limited = apply_true_peak_brickwall_limiter(
        punchy,
        sr,
        target_lufs=-8.5,
        ceiling_dbtp=-1.0,
        min_crest_factor_db=6.5,
    )
    assert np.all(np.isfinite(limited))
    loud = compute_loudness_metrics(limited, sr)
    assert loud.true_peak_dbtp <= -0.95
    assert loud.crest_factor_db >= 6.4


def test_ukg_16th_note_hihat_swing_detector() -> None:
    sr = 48000
    bpm = 132.0
    beat_sec = 60.0 / bpm
    duration_sec = 16.0 * beat_sec  # 16 beats = 4 bars
    n = round(duration_sec * sr)
    rng = np.random.default_rng(42)

    def _synth_ukg_drums(swing_pct: float) -> np.ndarray:
        sig = np.zeros(n, dtype=np.float64)
        hat_dur = round(0.014 * sr)
        sos_hat = signal.butter(3, 4500.0 / (0.5 * sr), btype="highpass", output="sos")
        raw_hat = signal.sosfiltfilt(sos_hat, rng.standard_normal(hat_dur))
        hat_env = np.exp(-np.arange(hat_dur, dtype=np.float64) / (0.004 * sr))
        hat_hit = 0.55 * (raw_hat / max(float(np.max(np.abs(raw_hat))), 1e-6)) * hat_env

        kick_dur = round(0.08 * sr)
        tk = np.arange(kick_dur, dtype=np.float64) / float(sr)
        kick_hit = (
            0.85
            * np.exp(-tk * 30.0)
            * np.sin(2.0 * np.pi * (55.0 + 75.0 * np.exp(-tk * 40.0)) * tk)
        )

        s_frac = swing_pct / 100.0
        for b in range(16):
            t_beat = b * beat_sec
            # Steady beat pulse so librosa locks onto exact 132 BPM beat grid
            k_pos = round(t_beat * sr)
            k_end = min(n, k_pos + kick_dur)
            sig[k_pos:k_end] += kick_hit[: k_end - k_pos]

            # Swung 16th-note UKG hi-hats at 0.5*s_frac and 0.5 + 0.5*s_frac of each beat
            for off in (0.5 * s_frac, 0.5 + 0.5 * s_frac):
                h_pos = round((t_beat + off * beat_sec) * sr)
                h_end = min(n, h_pos + hat_dur)
                if 0 <= h_pos < n:
                    sig[h_pos:h_end] += hat_hit[: h_end - h_pos]
        return sig

    straight_metrics = estimate_rhythm_and_grid(_synth_ukg_drums(50.0), sr)
    swung_metrics = estimate_rhythm_and_grid(_synth_ukg_drums(62.0), sr)
    assert math.isfinite(straight_metrics.swing_ratio_pct)
    assert swung_metrics.swing_ratio_pct >= 56.0
    assert swung_metrics.swing_ratio_pct > straight_metrics.swing_ratio_pct + 5.0
