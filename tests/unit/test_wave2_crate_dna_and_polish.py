"""Wave 2 unit tests: Personal Crate Sound DNA, Zero-Bleed Club Dub, Breakdown De-Masking,
GPU CLAP2-L/TuneJury optimization, and runner telemetry/timings."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf  # type: ignore[import-untyped]

from packages.club_midside_master.club_finisher import (
    apply_crate_spectral_match,
    apply_vocal_sub_demasking,
    humanize_club_stems_mixdown,
    suppress_dub_vocal_bleed,
)
from packages.contracts import CriticVerdict, JobTicket
from packages.orchestrator.adversarial_critic import _score_clap2_open_clip
from packages.orchestrator.crate_dna import (
    CrateDNAProfile,
    calibrate_crate_dna_from_drive,
    calibrate_genre_crate_dna,
    compute_perceptual_eq_profile,
    load_crate_dna,
    save_crate_dna,
    score_crate_dna_affinity,
)
from packages.orchestrator.prompt_compiler import compile_taste_scaps_prompt
from packages.orchestrator.runner import (
    ModalCLAP2Scorer,
    _PhaseTimer,
    build_telemetry_payload,
    render_summary_markdown,
)
from packages.orchestrator.taste_learner import (
    LearnedProducerProfile,
    score_candidate_taste_affinity,
)


def _write_club_wav(
    path: Path,
    *,
    sr: int = 48000,
    duration_sec: float = 4.0,
    bpm: float = 132.0,
    sub_amp: float = 0.35,
    mid_amp: float = 0.14,
    high_amp: float = 0.08,
) -> Path:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig_l = (
        sub_amp * np.sin(2.0 * np.pi * 55.0 * t)
        + mid_amp * np.sin(2.0 * np.pi * 880.0 * t)
        + high_amp * np.sin(2.0 * np.pi * 8200.0 * t)
    )
    sig_r = (
        sub_amp * np.sin(2.0 * np.pi * 55.0 * t)
        + mid_amp * np.sin(2.0 * np.pi * 880.0 * t + 0.3)
        + high_amp * np.sin(2.0 * np.pi * 8200.0 * t + 0.6)
    )
    # Add rhythmic kick pulses at `bpm`
    beat_samples = max(1, round((60.0 / bpm) * sr))
    for start in range(0, n, beat_samples):
        end = min(n, start + round(0.06 * sr))
        dt = np.arange(end - start, dtype=np.float64) / float(sr)
        kick = 0.45 * np.exp(-dt * 42.0) * np.sin(2.0 * np.pi * (95.0 - 45.0 * dt * 10.0) * dt)
        sig_l[start:end] += kick
        sig_r[start:end] += kick
    stereo = np.clip(np.column_stack([sig_l, sig_r]), -0.92, 0.92)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="PCM_24", format="WAV")
    return path


def test_suppress_dub_vocal_bleed_ducks_center_mid_preserves_side_and_silence() -> None:
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Vocal active strictly during 1.0s..3.0s; silent in 0..1s and 3..4s
    vocals = np.zeros((n, 2), dtype=np.float64)
    voc_slice = slice(sr * 1, sr * 3)
    voc_tone = 0.35 * np.sin(2.0 * np.pi * 1100.0 * t[voc_slice])
    vocals[voc_slice, 0] = voc_tone
    vocals[voc_slice, 1] = voc_tone

    # `other` stem has center vocal bleed (1100 Hz Mid) + stereo Side pad (opposite polarity)
    mid_bleed = 0.25 * np.sin(2.0 * np.pi * 1100.0 * t)
    side_pad = 0.18 * np.sin(2.0 * np.pi * 1400.0 * t)
    other = np.column_stack([mid_bleed + side_pad, mid_bleed - side_pad])

    cleaned, max_duck_db = suppress_dub_vocal_bleed(other, vocals, sr, max_mid_duck_db=14.0)
    assert max_duck_db >= 10.0

    # Measure Mid RMS during vocal core (1.4s..2.6s) vs original
    core = slice(int(sr * 1.4), int(sr * 2.6))
    mid_before = 0.5 * (other[core, 0] + other[core, 1])
    mid_after = 0.5 * (cleaned[core, 0] + cleaned[core, 1])
    reduction_db = 20.0 * math.log10(
        float(np.sqrt(np.mean(mid_before**2))) / max(float(np.sqrt(np.mean(mid_after**2))), 1e-9)
    )
    assert reduction_db >= 6.0

    # Stereo Side pad must stay practically untouched (< 0.5 dB change)
    side_before = 0.5 * (other[core, 0] - other[core, 1])
    side_after = 0.5 * (cleaned[core, 0] - cleaned[core, 1])
    side_diff_db = abs(
        20.0
        * math.log10(
            float(np.sqrt(np.mean(side_before**2)))
            / max(float(np.sqrt(np.mean(side_after**2))), 1e-9)
        )
    )
    assert side_diff_db < 0.5

    # Non-vocal intro (0.1s..0.8s) must remain untouched
    quiet = slice(int(sr * 0.1), int(sr * 0.8))
    quiet_err = float(np.max(np.abs(cleaned[quiet] - other[quiet])))
    assert quiet_err < 1e-3


def test_apply_vocal_sub_demasking_clears_breakdown_and_keeps_mono_sub() -> None:
    sr = 48000
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Drums active 0..2s (drop), silent 2..4s (breakdown)
    drums = np.zeros((n, 2), dtype=np.float64)
    kick_env = np.where((np.arange(sr * 2) % (sr // 2)) < round(0.08 * sr), 1.0, 0.0)
    kick_sig = 0.5 * kick_env * np.sin(2.0 * np.pi * 65.0 * t[: sr * 2])
    drums[: sr * 2, 0] = kick_sig
    drums[: sr * 2, 1] = kick_sig

    # Vocals have 110 Hz chest rumble + 1000 Hz main voice throughout 0.5..3.8s
    vocals = np.zeros((n, 2), dtype=np.float64)
    v_slice = slice(int(sr * 0.5), int(sr * 3.8))
    v_sig = 0.20 * np.sin(2.0 * np.pi * 110.0 * t[v_slice]) + 0.30 * np.sin(
        2.0 * np.pi * 1000.0 * t[v_slice]
    )
    vocals[v_slice, 0] = v_sig
    vocals[v_slice, 1] = v_sig

    # Bass has 55 Hz pure sub + 240 Hz upper bass harmonics
    bass_mono = 0.35 * np.sin(2.0 * np.pi * 55.0 * t) + 0.25 * np.sin(2.0 * np.pi * 240.0 * t)
    bass = np.column_stack([bass_mono, bass_mono])

    # Other has 1000 Hz synth pad
    other_sig = 0.22 * np.sin(2.0 * np.pi * 1000.0 * t)
    other = np.column_stack([other_sig, other_sig])

    voc_out, bass_out, other_out, max_demask_db = apply_vocal_sub_demasking(
        vocals,
        bass,
        other,
        drums,
        sr,
        bass_pocket_db=2.2,
        other_pocket_db=1.8,
    )
    assert bass_out is not None and other_out is not None
    assert max_demask_db >= 1.5

    # Breakdown 110 Hz vocal rumble should be reduced compared to raw vocals
    bd = slice(int(sr * 2.5), int(sr * 3.5))
    fft_freqs = np.fft.rfftfreq(bd.stop - bd.start, d=1.0 / sr)
    v_before_110 = float(np.abs(np.fft.rfft(vocals[bd, 0]))[np.argmin(np.abs(fft_freqs - 110.0))])
    v_after_110 = float(np.abs(np.fft.rfft(voc_out[bd, 0]))[np.argmin(np.abs(fft_freqs - 110.0))])
    assert v_after_110 < v_before_110 * 0.78

    # Bass 240 Hz carved while 55 Hz pure sub remains intact (> 94%)
    b_before_55 = float(np.abs(np.fft.rfft(bass[bd, 0]))[np.argmin(np.abs(fft_freqs - 55.0))])
    b_after_55 = float(np.abs(np.fft.rfft(bass_out[bd, 0]))[np.argmin(np.abs(fft_freqs - 55.0))])
    b_before_240 = float(np.abs(np.fft.rfft(bass[bd, 0]))[np.argmin(np.abs(fft_freqs - 240.0))])
    b_after_240 = float(np.abs(np.fft.rfft(bass_out[bd, 0]))[np.argmin(np.abs(fft_freqs - 240.0))])
    assert b_after_55 > b_before_55 * 0.94
    assert b_after_240 < b_before_240 * 0.88


def test_apply_crate_spectral_match_moves_eq_toward_target_and_respects_ceiling() -> None:
    sr = 48000
    n = sr * 3
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (
        0.30 * np.sin(2.0 * np.pi * 60.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 150.0 * t)
        + 0.20 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 9000.0 * t)
    )
    stereo = np.column_stack([sig, sig])

    target = {
        "sub_30_90": -4.0,
        "punch_90_220": -6.0,
        "low_mid_220_500": -12.0,
        "mid_500_2000": -9.0,
        "presence_2k_6k": -12.0,
        "air_6k_14k": -10.0,  # target brighter air than current weak 9 kHz tone
    }
    matched, applied = apply_crate_spectral_match(
        stereo, sr, target, max_correction_db=2.0, blend=0.55
    )
    assert applied is True
    assert float(np.max(np.abs(matched))) <= 10.0 ** (-0.5 / 20.0)

    # Verify 9 kHz air band energy increased toward target
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    idx_9k = int(np.argmin(np.abs(freqs - 9000.0)))
    before_9k = float(np.abs(np.fft.rfft(stereo[:, 0]))[idx_9k])
    after_9k = float(np.abs(np.fft.rfft(matched[:, 0]))[idx_9k])
    assert after_9k > before_9k * 1.10


def test_crate_dna_calibration_drive_and_cold_start_taste_affinity(tmp_path: Path) -> None:
    ref1 = _write_club_wav(tmp_path / "ref1.wav", bpm=132.0, sub_amp=0.38, high_amp=0.09)
    ref2 = _write_club_wav(tmp_path / "ref2.wav", bpm=134.0, sub_amp=0.34, high_amp=0.10)

    dna = calibrate_genre_crate_dna([ref1, ref2], genre="uk_garage")
    assert dna.track_count == 2
    assert len(dna.centroid) == 8
    assert set(dna.target_band_db.keys()) == {
        "sub_30_90",
        "punch_90_220",
        "low_mid_220_500",
        "mid_500_2000",
        "presence_2k_6k",
        "air_6k_14k",
    }
    assert "Calibrated uk garage crate physics" in dna.sonic_summary

    out_json = tmp_path / "crate_dna.json"
    profile = CrateDNAProfile(
        schema_version="1.0",
        updated_utc="2026-12-29T12:00:00Z",
        genres={"uk_garage": dna},
    )
    save_crate_dna(profile, out_json)
    reloaded = load_crate_dna(out_json)
    assert reloaded.for_genre("uk_garage") is not None
    assert reloaded.for_genre("uk_garage").track_count == 2  # type: ignore[union-attr]

    # Cold-start LearnedProducerProfile MUST now return non-flat affinity when crate_dna is passed
    cold = LearnedProducerProfile()
    eq1 = compute_perceptual_eq_profile(ref1)
    good_sig = {
        "bpm": 133.0,
        "swing_ratio_pct": dna.target_swing_pct,
        "crest_factor_db": dna.target_crest_db,
        "integrated_lufs": dna.target_lufs,
        "sub_mono_corr": 0.99,
        "spec_low": 0.72,
        "spec_mid": 0.55,
        "spec_high": 0.42,
    }
    aff_with_crate = score_candidate_taste_affinity(
        good_sig, cold, "uk_garage", crate_dna=reloaded, candidate_band_db=eq1
    )
    aff_without_crate = score_candidate_taste_affinity(good_sig, cold, "uk_garage")
    assert aff_without_crate == 0.5
    assert aff_with_crate != 0.5
    assert aff_with_crate > 0.65

    # Prompt compiler picks up crate_dna BPM/swing when source_dsp is absent
    compiled = compile_taste_scaps_prompt(
        target_genre="uk_garage",
        creative_prompt="Dark London club groove",
        crate_dna=dna.to_dict(),
    )
    assert abs(compiled.resolved_bpm - dna.target_bpm) < 0.01

    # Mock Drive client for calibrate_crate_dna_from_drive
    class _FakeDrive:
        def list_reference_tracks(self, *, create_if_missing: bool = False) -> list[dict[str, Any]]:
            _ = create_if_missing
            return [
                {"file_id": "id1", "name": "Track A MASTER.wav", "size_bytes": 1000},
                {"file_id": "id2", "name": "Track B.wav", "size_bytes": 1000},
            ]

        def download_track(
            self,
            file_id: str,
            destination: Path,
            *,
            rights_attestation_confirmed: bool = True,
        ) -> tuple[Path, str]:
            _ = rights_attestation_confirmed
            src = ref1 if file_id == "id1" else ref2
            destination.write_bytes(src.read_bytes())
            return destination, "0" * 64

    drive_dna = calibrate_crate_dna_from_drive(_FakeDrive(), genre="uk_garage", max_tracks=4)
    assert drive_dna.track_count == 2
    assert score_crate_dna_affinity(good_sig, drive_dna, candidate_band_db=eq1) > 0.65


def test_clap2_gpu_cuda_transfer_segment_cap_and_compact_modal_scorer(tmp_path: Path) -> None:
    wav_long = _write_club_wav(tmp_path / "long_master.wav", sr=48000, duration_sec=6.0)

    moved_devices: list[str] = []
    encode_audio_calls = 0

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = arr
            self.ndim = arr.ndim

        def __getitem__(self, item: Any) -> _FakeTensor:
            return _FakeTensor(self.arr[item])

        def to(self, device: str) -> _FakeTensor:
            moved_devices.append(f"tensor:{device}")
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeModel:
        def to(self, device: str) -> _FakeModel:
            moved_devices.append(f"model:{device}")
            return self

        def eval(self) -> None:
            return None

        def encode_audio(self, batched: Any, normalize: bool = True) -> _FakeTensor:
            nonlocal encode_audio_calls
            _ = (batched, normalize)
            encode_audio_calls += 1
            return _FakeTensor(np.array([0.8, 0.6], dtype=np.float32))

        def encode_text(self, tokens: Any, normalize: bool = True) -> _FakeTensor:
            _ = (tokens, normalize)
            return _FakeTensor(np.array([0.8, 0.6], dtype=np.float32))

    class _FakeOpenClip:
        def create_model_from_pretrained(self, ref: str) -> tuple[_FakeModel, Any]:
            _ = ref
            return _FakeModel(), lambda _p: {"waveform": _FakeTensor(np.ones(16, dtype=np.float32))}

        def get_tokenizer(self, ref: str) -> Any:
            _ = ref
            return lambda texts: _FakeTensor(np.ones((len(texts), 4), dtype=np.int64))

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class _FakeTorch:
        cuda = _FakeCuda()

        @staticmethod
        def no_grad() -> Any:
            import contextlib

            return contextlib.nullcontext()

    # With max_segment_sec=1.0 on 6.0s audio (6 segments), max_segments=3 caps encode calls to 3
    a_sim, t_sim = _score_clap2_open_clip(
        wav_long,
        text_prompt="uk garage club master",
        open_clip_module=_FakeOpenClip(),
        torch_module=_FakeTorch(),
        max_segment_sec=1.0,
        max_segments=3,
    )
    assert a_sim is None
    assert t_sim is not None and t_sim > 0.99
    assert encode_audio_calls == 3
    assert "model:cuda" in moved_devices
    assert "tensor:cuda" in moved_devices

    # Verify ModalCLAP2Scorer uploads compact 32kHz mono WAV (< 4 MB) and records mode + TuneJury
    uploaded_sizes: list[int] = []

    class _FakeB2:
        def upload_file(self, local_path: Path, key: str, content_type: str = "") -> None:
            _ = (key, content_type)
            uploaded_sizes.append(local_path.stat().st_size)

    scorer = ModalCLAP2Scorer(
        b2_client=_FakeB2(),  # type: ignore[arg-type]
        b2_worker_cfg={},
        track_id="trk-wave2",
        invoker=lambda **_kw: {
            "anchor_sim": 0.88,
            "text_sim": 0.91,
            "tunejury_preference_score": 8.42,
            "model_mode": "clap2_l_open_clip",
            "is_fallback": False,
        },
        timeout_sec=480.0,
    )
    got_a, got_t = scorer.score(
        wav_long,
        anchor_audio_path=None,
        text_prompt="uk garage club master",
        model_id="projects.laion.ai/clap2",
    )
    assert got_a == 0.88 and got_t == 0.91
    assert scorer.last_mode == "clap2_l_open_clip"
    assert scorer.last_tunejury_score == 8.42
    assert scorer.last_fallback_reason is None
    assert uploaded_sizes and uploaded_sizes[0] < 4 * 1024 * 1024


def test_runner_telemetry_dub_link_stage_timings_and_stem_dub_bleed(tmp_path: Path) -> None:
    # 1. Verify humanize_club_stems_mixdown passes dub_vocal_bleed_ref cleanly
    drums = _write_club_wav(tmp_path / "drums.wav", duration_sec=3.0)
    bass = _write_club_wav(tmp_path / "bass.wav", duration_sec=3.0, high_amp=0.0)
    other = _write_club_wav(tmp_path / "other.wav", duration_sec=3.0, sub_amp=0.0, mid_amp=0.30)
    vocals = _write_club_wav(tmp_path / "vocals.wav", duration_sec=3.0, sub_amp=0.0, mid_amp=0.35)

    dub_res = humanize_club_stems_mixdown(
        {"drums": drums, "bass": bass, "other": other},
        tmp_path / "dub_out.wav",
        target_genre="uk_garage",
        dub_vocal_bleed_ref=vocals,
    )
    assert dub_res.output_path.is_file()
    assert dub_res.dub_bleed_suppression_db > 0.0

    # 2. Verify build_telemetry_payload exposes dub_mp3_link, stage_timings_sec & CLAP2 fields
    timer = _PhaseTimer(emit=False)
    timer.mark("setup_and_ingest")
    timer.mark("club_master")
    timings = timer.to_dict()

    ticket = JobTicket(
        job_id="00000000-0000-0000-0000-000000000099",
        track_id="00000000-0000-0000-0000-000000000001",
        status="completed",
        compute_tier="modal_l4",
        output_artifacts={
            "drive_output_status": "uploaded",
            "drive_output_mp3_link": "https://drive.google.com/file/d/main123/view",
            "drive_output_dub_mp3_link": "https://drive.google.com/file/d/dub456/view",
            "drive_output_dub_mp3_filename": "track_uk_garage_dub.mp3",
            "drive_output_dub_mp3_file_id": "dub456",
        },
    )
    verdict = CriticVerdict(
        accepted=True,
        dsp_hard_pass=True,
        clap2_anchor_sim=0.86,
        clap2_text_sim=0.91,
        gemini_structure_score=0.88,
        composite_score=0.90,
        actionable_feedback="Clean UKG pocket.",
    )
    payload = build_telemetry_payload(
        ticket,
        verdict=verdict,
        clap2_scorer_mode="clap2_l_open_clip",
        clap2_tunejury_score=8.35,
        clap2_fallback_reason=None,
        stage_timings_sec=timings,
    )
    assert payload["artifacts"]["dub_mp3_link"] == "https://drive.google.com/file/d/dub456/view"
    assert payload["output_artifacts"]["drive_output_dub_mp3_file_id"] == "dub456"
    assert payload["critic_gates"]["clap2_scorer_mode"] == "clap2_l_open_clip"
    assert payload["critic_gates"]["clap2_tunejury_score"] == 8.35
    assert "total_sec" in payload["stage_timings_sec"]

    summary_md = render_summary_markdown(
        ticket,
        verdict=verdict,
        stage_timings_sec={"modal_synth": 120.5, "total_sec": 180.0},
    )
    assert "## Stage Timings" in summary_md
    assert "`modal_synth=120.5s`" in summary_md

    # 3. Verify repo docs/crate_dna.json is valid JSON & secret/artist-free
    repo_crate_path = Path("docs/crate_dna.json")
    assert repo_crate_path.is_file()
    raw_crate_text = repo_crate_path.read_text(encoding="utf-8")
    parsed_crate = json.loads(raw_crate_text)
    assert parsed_crate["schema_version"] == "1.0"
    for forbidden in ("sammy virji", "interplanetary criminal", "ghp_", "AIzaSy", "postgres://"):
        assert forbidden not in raw_crate_text.lower()
