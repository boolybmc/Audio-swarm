# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-29T18:48:58Z`
- **Job ID:** `f81deac1-6f3d-4b78-95d9-eada14bd0b31`
- **Track ID:** `9abff80b-99ac-4d1d-9fe2-cb2f55cadc44`
- **Status:** `completed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_music_v1_flash`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (modal_l4)
- **Neural Execution Mode:** `neural` (is_fallback=`False`, remix_strength=`0.65`)
- **Neural Checkpoint:** `ACE-Music/ACE-Music-V1-Flash`

## Track Manifest
- **Filename:** `original_uk_garage.wav`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `133.93 BPM` / `9A` (`E minor`)
- **Swing Ratio:** `50.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9999`
- **Integrated LUFS:** `-9.81 LUFS`
- **True Peak:** `-1.05 dBTP`
- **Crest Factor:** `8.15 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.8500` / `0.9000`
- **Gemini Structure Score:** `0.85`
- **Composite Score:** `0.9125`
- **Feedback:** Gemini audio critic: Tighten up the vocal arrangement in the breakdown to prevent masking the sub-bass frequencies on club sound systems.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:29` (bar 16), `Breakdown 1:29` (bar 49), `Drop 2 2:00` (bar 66), `Outro 2:29` (bar 82)

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`
- **Best-of-N Rerank:** Picked `#2/2` (score `6.87/10`)
- **Taste Stage:** `cold_start` · Affinity `0.50`

## Output Artifacts
- **audio_integrity_flatness:** `0.0013`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `42.81`
- **audio_integrity_zcr:** `0.0294`
- **club_humanize_stems_error:** `TimeoutError: Modal remote call 'audio-swarm-synth.separate_stems_roformer' timed out after 480s`
- **club_humanizer_mode:** `2bus_de_ai_finisher`
- **club_humanizer_mud_delta:** `0.136->0.131`
- **club_humanizer_shimmer_delta:** `0.008->0.006`
- **club_humanizer_sidechain_db:** `0.00`
- **dj_extended_mix_bars:** `16+16`
- **dj_extended_mix_duration_sec:** `178.15`
- **dj_extended_mix_used_stems:** `false`
- **drive_output_file_id:** `1nNg4dwjt3wcIuQx0Eev1x2J0u-tWBmV9`
- **drive_output_filename:** `original_uk_garage_uk_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1nNg4dwjt3wcIuQx0Eev1x2J0u-tWBmV9/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1s6aHBsWatYULPSrHlbU6x_2pHK2wRVX1`
- **drive_output_mp3_filename:** `original_uk_garage_uk_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1s6aHBsWatYULPSrHlbU6x_2pHK2wRVX1/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **dsp_bpm:** `133.93`
- **dsp_crest_factor_db:** `8.15 dB`
- **dsp_integrated_lufs:** `-9.81 LUFS`
- **dsp_key_camelot:** `9A`
- **dsp_sub_mono_correlation_120hz:** `0.9999`
- **dsp_true_peak_dbtp:** `-1.05 dBTP`
- **engine_used:** `ace_music_v1_flash`
- **quality_mode:** `studio`
- **songwriter_caption_chars:** `361`
- **songwriter_source:** `gemini_songwriter`
- **staging_b2_key:** ``
- **synth_b2_key:** `synth/9abff80b-99ac-4d1d-9fe2-cb2f55cadc44/original_uk_garage_uk_garage_synth.wav`
- **synth_engine_used:** `ace_music_v1_flash`
- **synth_gpu_type:** `NVIDIA A10`
- **synth_model_mode:** `ace_music_v1_flash_gpu`
- **version_hash:** `v1-2a37a3ac7c9f`
