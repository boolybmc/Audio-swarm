# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T18:27:34Z`
- **Job ID:** `faa3aec7-6018-41e5-9453-ab713d2fc7f2`
- **Track ID:** `5279f063-ac0b-42b6-ae20-a50d5337fc39`
- **Status:** `completed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (modal_l4)
- **Neural Execution Mode:** `neural` (is_fallback=`False`, remix_strength=`0.657`)
- **Neural Checkpoint:** `ACE-Music/acestep-v15-xl-sft`
- **LoRA Adapter:** `booly_club_v2`

## Track Manifest
- **Filename:** `test_track.mp3`
- **Target Genre:** `speed_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `True`

## DSP Physics
- **BPM / Key:** `131.99 BPM` / `6A` (`G minor`)
- **Swing Ratio:** `62.8%`
- **Sub Mono Correlation (<120 Hz):** `0.9999`
- **Integrated LUFS:** `-8.19 LUFS`
- **True Peak:** `-1.05 dBTP`
- **Crest Factor:** `8.12 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.9023` / `0.2858`
- **Gemini Structure Score:** `None`
- **Composite Score:** `0.9016`
- **Feedback:** All active critic gates passed; cleared for next stage.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:24` (bar 14), `Breakdown 1:21` (bar 46), `Drop 2 2:31` (bar 86), `Outro 2:51` (bar 97)

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`
- **Best-of-N Rerank:** Picked `#1/3` (score `6.36/10`)
- **Taste Stage:** `personalized` · Affinity `0.98`

## Stage Timings
- `setup_and_ingest=7.0s` · `dsp_and_prompt=20.4s` · `modal_synth=928.6s` · `stem_fission_4stem=130.3s` · `club_humanizer=23.6s` · `dj_extended_mix=1.4s` · `club_master=18.0s` · `critic_3gate=31.9s` · `tagging_and_upload=8.6s` · `club_dub_export=44.8s` · `dj_stems_and_acapella=4.8s` · `total_sec=1219.8s`

## Output Artifacts
- **acapella_vocal_rms_dbfs:** `-60.68`
- **audio_integrity_flatness:** `0.0717`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `25.54`
- **audio_integrity_zcr:** `0.0881`
- **clap2_scorer_mode:** `clap2_l_open_clip`
- **clap2_tunejury_score:** `5.80`
- **club_dub_bleed_suppression_db:** `0.00`
- **club_humanize_stems_source:** `stem_fission_v1_small_gpu`
- **club_humanizer_bass_projected:** `true`
- **club_humanizer_bus_glue_gr_db:** `0.64`
- **club_humanizer_crate_eq_applied:** `true`
- **club_humanizer_drift_compensated:** `true`
- **club_humanizer_hf_drift_db:** `0.60`
- **club_humanizer_mode:** `4stem_hybrid_club_mixdown`
- **club_humanizer_mud_delta:** `0.085->0.093`
- **club_humanizer_shimmer_delta:** `0.056->0.048`
- **club_humanizer_sidechain_db:** `3.20`
- **club_humanizer_vocal_demask_db:** `0.00`
- **club_humanizer_width_drift_pct:** `-15.45`
- **dj_extended_edge_silence_trimmed_sec:** `0.00`
- **dj_extended_mix_bars:** `16+16`
- **dj_extended_mix_duration_sec:** `199.41`
- **dj_extended_mix_used_stems:** `true`
- **dj_extended_phrase_sweeps:** `true`
- **dj_extended_pre_drop_fakeout:** `true`
- **dj_extended_progressive_arrangement:** `true`
- **drive_output_dub_mp3_file_id:** `1n2c1wAbwsJJrjW3OyZu22955iBfDKY7j`
- **drive_output_dub_mp3_filename:** `test_track_speed_garage_dub.mp3`
- **drive_output_dub_mp3_link:** `https://drive.google.com/file/d/1n2c1wAbwsJJrjW3OyZu22955iBfDKY7j/view?usp=drivesdk`
- **drive_output_file_id:** `1dT4omSczdU1RUji7el0hADDXOPsfxXc-`
- **drive_output_filename:** `test_track_speed_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1dT4omSczdU1RUji7el0hADDXOPsfxXc-/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1yFtpGlFYRWzfP_bIfjirrK9nTKhzk4Le`
- **drive_output_mp3_filename:** `test_track_speed_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1yFtpGlFYRWzfP_bIfjirrK9nTKhzk4Le/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **drive_output_stems_pack_file_id:** `1VMracz0zzd_Nsb8AvDdULcp_Y1Mr6uiX`
- **drive_output_stems_pack_filename:** `test_track_speed_garage_stems_pack.zip`
- **drive_output_stems_pack_link:** `https://drive.google.com/file/d/1VMracz0zzd_Nsb8AvDdULcp_Y1Mr6uiX/view?usp=drivesdk`
- **dsp_bpm:** `131.99`
- **dsp_crest_factor_db:** `8.12 dB`
- **dsp_integrated_lufs:** `-8.19 LUFS`
- **dsp_key_camelot:** `6A`
- **dsp_sub_mono_correlation_120hz:** `0.9999`
- **dsp_true_peak_dbtp:** `-1.05 dBTP`
- **engine_used:** `ace_step_15_xl_sft`
- **melodic_density:** `bass_hook_stabs`
- **quality_mode:** `studio`
- **scratch_acapella_fallback:** `TimeoutError: Modal remote call 'audio-swarm-synth.separate_stems_roformer' timed out after 480s`
- **songwriter_caption_chars:** `400`
- **songwriter_source:** `deterministic_genre_blueprint`
- **staging_b2_key:** `staging/5279f063-ac0b-42b6-ae20-a50d5337fc39/test_track.mp3`
- **synth_b2_key:** `synth/5279f063-ac0b-42b6-ae20-a50d5337fc39/test_track_speed_garage_synth.wav`
- **synth_engine_used:** `ace_step_15_xl_sft`
- **synth_gpu_type:** `NVIDIA A10`
- **synth_model_mode:** `ace_step_15_xl_sft_gpu`
- **version_hash:** `v1-c822af7993ef`
- **vocal_mode:** `build_hook_only`
