# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-29T20:34:32Z`
- **Job ID:** `cdaf7c28-a9ad-4cee-98c3-62f2416dbc9c`
- **Track ID:** `8e02aed2-085a-421f-b327-1a51f5dc95af`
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
- **Swing Ratio:** `66.7%`
- **Sub Mono Correlation (<120 Hz):** `0.9998`
- **Integrated LUFS:** `-8.98 LUFS`
- **True Peak:** `-1.03 dBTP`
- **Crest Factor:** `9.18 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.8500` / `0.9000`
- **Gemini Structure Score:** `0.85`
- **Composite Score:** `0.9125`
- **Feedback:** Gemini audio critic: Clean UK garage arrangement flow with effective vocal placement; minimal harmonic clash detected in the mid-range.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:25` (bar 14), `Breakdown 1:09` (bar 38), `Drop 2 2:07` (bar 70), `Outro 2:21` (bar 78)

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`
- **Best-of-N Rerank:** Picked `#1/2` (score `8.08/10`)
- **Taste Stage:** `cold_start` · Affinity `0.93`

## Stage Timings
- `setup_and_ingest=5.5s` · `crate_dna_calibrate=61.0s` · `modal_synth=278.6s` · `stem_fission_4stem=166.2s` · `club_humanizer=13.0s` · `dj_extended_mix=1.3s` · `club_master=13.7s` · `critic_3gate=14.8s` · `tagging_and_upload=7.1s` · `club_dub_export=28.7s` · `total_sec=590.3s`

## Output Artifacts
- **audio_integrity_flatness:** `0.0113`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `39.11`
- **audio_integrity_zcr:** `0.0787`
- **clap2_fallback_reason:** `ImportError: cannot import name 'genai' from 'google' (unknown location)`
- **clap2_scorer_mode:** `spectral_anchor_fallback`
- **club_dub_bleed_suppression_db:** `14.00`
- **club_humanize_stems_source:** `stem_fission_v1_small_gpu`
- **club_humanizer_crate_eq_applied:** `true`
- **club_humanizer_mode:** `4stem_hybrid_club_mixdown`
- **club_humanizer_mud_delta:** `0.102->0.081`
- **club_humanizer_shimmer_delta:** `0.032->0.041`
- **club_humanizer_sidechain_db:** `3.40`
- **club_humanizer_vocal_demask_db:** `2.20`
- **dj_extended_mix_bars:** `16+16`
- **dj_extended_mix_duration_sec:** `170.83`
- **dj_extended_mix_used_stems:** `true`
- **drive_output_dub_mp3_file_id:** `11n2SuHUhLdO2TuXVCzBV6ATnwbEixptg`
- **drive_output_dub_mp3_filename:** `original_uk_garage_uk_garage_dub.mp3`
- **drive_output_dub_mp3_link:** `https://drive.google.com/file/d/11n2SuHUhLdO2TuXVCzBV6ATnwbEixptg/view?usp=drivesdk`
- **drive_output_file_id:** `1zYbQqa1TQsMy85tlGNgxcu49B4LXdteL`
- **drive_output_filename:** `original_uk_garage_uk_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1zYbQqa1TQsMy85tlGNgxcu49B4LXdteL/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1oZd_OA2XEb0VY3faWXH95FRzdZqaK2-Y`
- **drive_output_mp3_filename:** `original_uk_garage_uk_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1oZd_OA2XEb0VY3faWXH95FRzdZqaK2-Y/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **dsp_bpm:** `133.93`
- **dsp_crest_factor_db:** `9.18 dB`
- **dsp_integrated_lufs:** `-8.98 LUFS`
- **dsp_key_camelot:** `9A`
- **dsp_sub_mono_correlation_120hz:** `0.9998`
- **dsp_true_peak_dbtp:** `-1.03 dBTP`
- **engine_used:** `ace_music_v1_flash`
- **quality_mode:** `studio`
- **songwriter_caption_chars:** `359`
- **songwriter_source:** `gemini_songwriter`
- **staging_b2_key:** ``
- **synth_b2_key:** `synth/8e02aed2-085a-421f-b327-1a51f5dc95af/original_uk_garage_uk_garage_synth.wav`
- **synth_engine_used:** `ace_music_v1_flash`
- **synth_gpu_type:** `NVIDIA A10`
- **synth_model_mode:** `ace_music_v1_flash_gpu`
- **version_hash:** `v1-85894bc107fc`
