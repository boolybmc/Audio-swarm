# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-17T04:20:04Z`
- **Job ID:** `23a7ee39-cee1-4c2a-a1b1-11888709a6b2`
- **Track ID:** `d57f3d8f-e2d5-45f3-8fbb-8fb8ad0df677`
- **Status:** `completed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `stable_audio_3_inpaint`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (stable_audio_3_inpaint [30s-44s] via dsp_spectral_bridge_inpaint_fallback)

## Track Manifest
- **Filename:** `test_track.mp3`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `130.81 BPM` / `3A` (`Bb minor`)
- **Swing Ratio:** `50.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9999`
- **Integrated LUFS:** `-8.97 LUFS`
- **True Peak:** `-1.02 dBTP`
- **Crest Factor:** `9.73 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.9997` / `0.9000`
- **Gemini Structure Score:** `0.85`
- **Composite Score:** `0.9574`
- **Feedback:** Gemini audio critic: Solid UK garage arrangement flow with effective build-ups and drop timing; vocal elements sit cleanly in the mix without disruptive bleeding or harmonic clashes.

## Sound Cluster (Mimic Palette)
- **References (1):** `Sammy Virji & Interplanetary Criminal - Damager (Quartz Edit) 140.mp3` (100%)
- **Target BPM / Key / Swing:** `140.62` BPM / `8A` / `50.0%`
- **Target Loudness:** `-8.19 LUFS`
- **Matchering 2.0 Applied:** `True`
- **Cluster Match Score:** `0.6412`
- **Blueprint:** This 140.6 BPM A-minor UK Garage production centers on crisp, snappy drum transients paired with a heavily saturated, monolithic mono sub-bass anchored tightly below 120Hz. The rhythmic feel relies on a driving, straight-grid momentum with punchy, high-crest percussion that cuts cleanly through a dense, highly compressed -8.2 LUFS club mix. The harmonic mood is dark and urgent, characterized by stripped-back mid-range textures and an aggressive, modern sound-design polish designed for high-impact sound systems.

## Saved Sound Palette
- **Palette Name:** `UKG Bounce v1` (id: `ukg-bounce-v1`)
- **Genre:** `uk_garage`

## Stable Audio 3 Inpaint
- **Window:** `30.0s` → `44.0s`
- **Model Mode:** `dsp_spectral_bridge_inpaint_fallback`

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:28` (bar 16), `Breakdown 1:56` (bar 64), `Drop 2 2:25` (bar 80), `Outro 3:23` (bar 112)

## Output Artifacts
- **drive_output_file_id:** `1E5pphVT2UR7vQNMLGpOuma8paTS_TQF9`
- **drive_output_filename:** `test_track_uk_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1E5pphVT2UR7vQNMLGpOuma8paTS_TQF9/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1fcZSO82F7flHOdfkkVEjdxnYhN-8k6zO`
- **drive_output_mp3_filename:** `test_track_uk_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1fcZSO82F7flHOdfkkVEjdxnYhN-8k6zO/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **dsp_bpm:** `130.81`
- **dsp_crest_factor_db:** `9.73 dB`
- **dsp_integrated_lufs:** `-8.97 LUFS`
- **dsp_key_camelot:** `3A`
- **dsp_sub_mono_correlation_120hz:** `0.9999`
- **dsp_true_peak_dbtp:** `-1.02 dBTP`
- **engine_used:** `stable_audio_3_inpaint`
- **inpaint_end_sec:** `44`
- **inpaint_start_sec:** `30`
- **staging_b2_key:** `staging/d57f3d8f-e2d5-45f3-8fbb-8fb8ad0df677/test_track.mp3`
- **synth_b2_key:** `synth/d57f3d8f-e2d5-45f3-8fbb-8fb8ad0df677/test_track_uk_garage_inpaint.wav`
- **synth_gpu_type:** `L4`
- **synth_model_mode:** `dsp_spectral_bridge_inpaint_fallback`
- **version_hash:** `v1-c822af7993ef`
