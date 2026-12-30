# Audio-Swarm Autopilot — Morning A&R Digest

- **Updated (UTC):** `2026-12-30T20:05:48Z`
- **Job ID:** `74469f80-8faa-47c9-a964-e1d96b44b0f0`
- **Track ID:** `b11c7178-fcaa-4890-b158-aa3adf189b75`
- **Status:** `completed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (modal_l4)
- **Neural Execution Mode:** `neural` (is_fallback=`False`, remix_strength=`0.656`)
- **Neural Checkpoint:** `ACE-Music/acestep-v15-xl-sft`
- **LoRA Adapter:** `booly_club_v3`

## Track Manifest
- **Filename:** `B.O.T.A. (Baddest Of Them All) copy.mp3`
- **Target Genre:** `speed_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `True`

## DSP Physics
- **BPM / Key:** `90.58 BPM` / `4A` (`F minor`)
- **Swing Ratio:** `65.3%`
- **Sub Mono Correlation (<120 Hz):** `0.9998`
- **Integrated LUFS:** `-8.27 LUFS`
- **True Peak:** `-1.05 dBTP`
- **Crest Factor:** `9.39 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `False`
- **DSP Hard Pass:** `False`
- **CLAP2 Anchor / Text Sim:** `0.8863` / `0.2491`
- **Gemini Structure Score:** `None`
- **Composite Score:** `0.7593`
- **Feedback:** DSP gate failures: bpm_drift (0.3389, got 90.58 vs 137.01) > 0.05

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:41` (bar 16), `Breakdown 1:23` (bar 32), `Drop 2 1:44` (bar 40), `Outro 2:05` (bar 48)

## Quality & Producer Taste Brain
- **Quality Mode:** `master`
- **Best-of-N Rerank:** Picked `#1/1` 
- **Taste Stage:** `personalized` · Affinity `0.83`

## Stage Timings
- `setup_and_ingest=4.7s` · `dsp_and_prompt=21.6s` · `modal_synth=497.0s` · `club_humanizer=10.3s` · `club_master=10.8s` · `critic_3gate=33.5s` · `tagging_and_upload=8.6s` · `total_sec=586.8s`

## Output Artifacts
- **audio_integrity_flatness:** `0.0123`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `30.58`
- **audio_integrity_zcr:** `0.0612`
- **clap2_scorer_mode:** `clap2_l_open_clip`
- **clap2_tunejury_score:** `4.15`
- **club_humanizer_bass_projected:** `false`
- **club_humanizer_bus_glue_gr_db:** `0.43`
- **club_humanizer_crate_eq_applied:** `true`
- **club_humanizer_drift_compensated:** `false`
- **club_humanizer_dub_space:** `false`
- **club_humanizer_hf_drift_db:** `0.12`
- **club_humanizer_mode:** `2bus_de_ai_finisher`
- **club_humanizer_mud_delta:** `0.225->0.139`
- **club_humanizer_shimmer_delta:** `0.023->0.026`
- **club_humanizer_sidechain_db:** `0.00`
- **club_humanizer_stem_drums_db:** `+0.00`
- **club_humanizer_stem_other_db:** `+0.00`
- **club_humanizer_vocal_demask_db:** `0.00`
- **club_humanizer_width_drift_pct:** `-5.76`
- **drive_output_file_id:** `1sO6J4hUAc2Pvwjt1bO976g_GV3spYejr`
- **drive_output_filename:** `B.O.T.A. (Baddest Of Them All) copy_speed_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1sO6J4hUAc2Pvwjt1bO976g_GV3spYejr/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1AVSicrI44Ez09m_GWGj9pYDM2Pa0c8M2`
- **drive_output_mp3_filename:** `B.O.T.A. (Baddest Of Them All) copy_speed_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1AVSicrI44Ez09m_GWGj9pYDM2Pa0c8M2/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **dsp_bpm:** `90.58`
- **dsp_crest_factor_db:** `9.39 dB`
- **dsp_integrated_lufs:** `-8.27 LUFS`
- **dsp_key_camelot:** `4A`
- **dsp_sub_mono_correlation_120hz:** `0.9998`
- **dsp_true_peak_dbtp:** `-1.05 dBTP`
- **engine_used:** `ace_step_15_xl_sft`
- **melodic_density:** `bass_hook_stabs`
- **quality_mode:** `master`
- **remix_from_scratch:** `true`
- **remix_from_scratch_downbeat_locked:** `true`
- **remix_from_scratch_drop_stops:** `2`
- **remix_from_scratch_fold_mode:** `direct_1x`
- **remix_from_scratch_harmonic_alignment:** `0.9031`
- **remix_from_scratch_outro_breath_locked:** `true`
- **remix_from_scratch_outro_dub_tail:** `true`
- **remix_from_scratch_pitch_shift_semitones:** `0`
- **remix_from_scratch_pocket_carve_db:** `4.20`
- **remix_from_scratch_stretch_ratio:** `0.9926`
- **remix_from_scratch_vocal_mode:** `full_acapella`
- **scratch_acapella_source_mode:** `stem_fission_v1_small_gpu`
- **scratch_downbeat_offset_sec:** `0.1600`
- **scratch_song_dna_arc:** `dynamic_breakdown_lift`
- **scratch_song_dna_chords:** `Em -> C# -> C -> C`
- **scratch_song_dna_hook_sec:** `201.50`
- **song_root_id:** `74469f80-8faa-47c9-a964-e1d96b44b0f0`
- **song_version_label:** `v1`
- **songwriter_caption_chars:** `414`
- **songwriter_source:** `deterministic_genre_blueprint`
- **staging_b2_key:** `staging/b11c7178-fcaa-4890-b158-aa3adf189b75/B.O.T.A._Baddest_Of_Them_All_copy.mp3`
- **synth_b2_key:** `synth/b11c7178-fcaa-4890-b158-aa3adf189b75/B.O.T.A._Baddest_Of_Them_All_copy_speed_garage_synth.wav`
- **synth_engine_used:** `ace_step_15_xl_sft`
- **synth_gpu_type:** `L4`
- **synth_model_mode:** `ace_step_15_xl_sft_gpu`
- **version_hash:** `v1-227fe1518a08`
- **vocal_mode:** `instrumental_dub`
