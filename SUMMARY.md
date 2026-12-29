# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-29T21:07:31Z`
- **Job ID:** `edf0393a-7300-4860-a95d-e81a0a612538`
- **Track ID:** `fe9006ec-c61e-488b-abc2-c0390bafe526`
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
- **BPM / Key:** `130.81 BPM` / `8A` (`A minor`)
- **Swing Ratio:** `63.9%`
- **Sub Mono Correlation (<120 Hz):** `1.0000`
- **Integrated LUFS:** `-8.83 LUFS`
- **True Peak:** `-1.03 dBTP`
- **Crest Factor:** `8.46 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.8500` / `0.8800`
- **Gemini Structure Score:** `0.85`
- **Composite Score:** `0.9085`
- **Feedback:** Gemini audio critic: Smooth garage arrangement with a solid 2-step groove; ensure the vocal sits tightly in the mix without clashing with the underlying bassline.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 1:01` (bar 34), `Breakdown 1:38` (bar 54), `Drop 2 1:52` (bar 62), `Outro 2:21` (bar 78)

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`
- **Best-of-N Rerank:** Picked `#1/2` (score `8.18/10`)
- **Taste Stage:** `cold_start` · Affinity `0.90`

## Stage Timings
- `setup_and_ingest=4.7s` · `dsp_and_prompt=1.1s` · `modal_synth=488.4s` · `stem_fission_4stem=138.3s` · `club_humanizer=12.8s` · `dj_extended_mix=0.9s` · `club_master=22.6s` · `critic_3gate=35.4s` · `tagging_and_upload=8.0s` · `club_dub_export=30.6s` · `total_sec=743.3s`

## Output Artifacts
- **audio_integrity_flatness:** `0.0276`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `41.88`
- **audio_integrity_zcr:** `0.0762`
- **clap2_fallback_reason:** `ValueError: too many values to unpack (expected 2)`
- **clap2_scorer_mode:** `deterministic_spectral_fallback`
- **club_dub_bleed_suppression_db:** `14.00`
- **club_humanize_stems_source:** `stem_fission_v1_small_gpu`
- **club_humanizer_crate_eq_applied:** `true`
- **club_humanizer_mode:** `4stem_hybrid_club_mixdown`
- **club_humanizer_mud_delta:** `0.102->0.121`
- **club_humanizer_shimmer_delta:** `0.061->0.063`
- **club_humanizer_sidechain_db:** `3.40`
- **club_humanizer_vocal_demask_db:** `2.20`
- **dj_extended_mix_bars:** `16+16`
- **dj_extended_mix_duration_sec:** `170.23`
- **dj_extended_mix_used_stems:** `true`
- **drive_output_dub_mp3_file_id:** `12r4nf8ilaT_0aB-JNKyJed-8ZYuykGO4`
- **drive_output_dub_mp3_filename:** `original_uk_garage_uk_garage_dub.mp3`
- **drive_output_dub_mp3_link:** `https://drive.google.com/file/d/12r4nf8ilaT_0aB-JNKyJed-8ZYuykGO4/view?usp=drivesdk`
- **drive_output_file_id:** `1pWosINwvpVAxw5oiqXy0z1YKKxUTsRCU`
- **drive_output_filename:** `original_uk_garage_uk_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1pWosINwvpVAxw5oiqXy0z1YKKxUTsRCU/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1Bu4y37lnosND3Swq6iftuZiqgL_U-Wa1`
- **drive_output_mp3_filename:** `original_uk_garage_uk_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1Bu4y37lnosND3Swq6iftuZiqgL_U-Wa1/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **dsp_bpm:** `130.81`
- **dsp_crest_factor_db:** `8.46 dB`
- **dsp_integrated_lufs:** `-8.83 LUFS`
- **dsp_key_camelot:** `8A`
- **dsp_sub_mono_correlation_120hz:** `1.0000`
- **dsp_true_peak_dbtp:** `-1.03 dBTP`
- **engine_used:** `ace_music_v1_flash`
- **quality_mode:** `studio`
- **songwriter_caption_chars:** `338`
- **songwriter_source:** `gemini_songwriter`
- **staging_b2_key:** ``
- **synth_b2_key:** `synth/fe9006ec-c61e-488b-abc2-c0390bafe526/original_uk_garage_uk_garage_synth.wav`
- **synth_engine_used:** `ace_music_v1_flash`
- **synth_gpu_type:** `L4`
- **synth_model_mode:** `ace_music_v1_flash_gpu`
- **version_hash:** `v1-180d046e7dfd`
