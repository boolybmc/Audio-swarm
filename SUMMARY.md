# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T21:20:28Z`
- **Job ID:** `a6b2891c-4a13-4c46-9694-a910cae306bd`
- **Track ID:** `2b378aed-4327-406a-8efd-9b461aebbe11`
- **Status:** `completed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (modal_l4)
- **Neural Execution Mode:** `neural` (is_fallback=`False`, remix_strength=`0.655`)
- **Neural Checkpoint:** `ACE-Music/acestep-v15-xl-sft`
- **LoRA Adapter:** `booly_club_v3`

## Track Manifest
- **Filename:** `__CREATE_ORIGINAL__`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `True`

## DSP Physics
- **BPM / Key:** `132.09 BPM` / `12B` (`E major`)
- **Swing Ratio:** `58.1%`
- **Sub Mono Correlation (<120 Hz):** `0.9993`
- **Integrated LUFS:** `-9.04 LUFS`
- **True Peak:** `-1.05 dBTP`
- **Crest Factor:** `10.53 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.8500` / `0.2699`
- **Gemini Structure Score:** `None`
- **Composite Score:** `0.8674`
- **Feedback:** All active critic gates passed; cleared for next stage.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:00` (bar 0), `Drop 1 0:36` (bar 20), `Breakdown 1:27` (bar 48), `Drop 2 1:58` (bar 68), `Outro 1:59` (bar 69)

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`
- **Best-of-N Rerank:** Picked `#1/1` 
- **Taste Stage:** `personalized` · Affinity `0.97`

## Stage Timings
- `setup_and_ingest=9.8s` · `dsp_and_prompt=3.4s` · `modal_synth=456.6s` · `stem_fission_4stem=280.2s` · `club_humanizer=36.4s` · `dj_extended_mix=1.3s` · `club_master=14.0s` · `critic_3gate=12.7s` · `tagging_and_upload=7.4s` · `club_dub_export=51.8s` · `dj_stems_and_acapella=13.6s` · `total_sec=888.6s`

## Output Artifacts
- **acapella_vocal_rms_dbfs:** `-36.85`
- **audio_integrity_flatness:** `0.1043`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `19.69`
- **audio_integrity_zcr:** `0.1111`
- **bpm_grid_snapped_from:** `131.83`
- **bpm_grid_snapped_to:** `132.00`
- **clap2_scorer_mode:** `clap2_l_open_clip`
- **clap2_tunejury_score:** `4.48`
- **club_dub_bleed_suppression_db:** `19.50`
- **club_humanize_stems_source:** `stem_fission_v1_large_gpu`
- **club_humanizer_bass_projected:** `true`
- **club_humanizer_bus_glue_gr_db:** `1.08`
- **club_humanizer_crate_eq_applied:** `true`
- **club_humanizer_drift_compensated:** `false`
- **club_humanizer_dub_space:** `true`
- **club_humanizer_hf_drift_db:** `0.21`
- **club_humanizer_mode:** `4stem_hybrid_club_mixdown`
- **club_humanizer_mud_delta:** `0.146->0.141`
- **club_humanizer_shimmer_delta:** `0.173->0.153`
- **club_humanizer_sidechain_db:** `4.50`
- **club_humanizer_stem_drums_db:** `+0.00`
- **club_humanizer_stem_other_db:** `+0.00`
- **club_humanizer_vocal_demask_db:** `2.20`
- **club_humanizer_width_drift_pct:** `13.13`
- **dj_extended_edge_silence_trimmed_sec:** `2.19`
- **dj_extended_mix_arrangement_mode:** `natural_record`
- **dj_extended_mix_bars:** `0+0`
- **dj_extended_mix_duration_sec:** `134.66`
- **dj_extended_mix_used_stems:** `false`
- **dj_extended_phrase_sweeps:** `false`
- **dj_extended_pre_drop_fakeout:** `true`
- **dj_extended_progressive_arrangement:** `false`
- **drive_output_acapella_mp3_file_id:** `1j4g7NCuhKYyITzDp18SSShi-lrNwEZ4H`
- **drive_output_acapella_mp3_filename:** `__CREATE_ORIGINAL___uk_garage_acapella.mp3`
- **drive_output_acapella_mp3_link:** `https://drive.google.com/file/d/1j4g7NCuhKYyITzDp18SSShi-lrNwEZ4H/view?usp=drivesdk`
- **drive_output_dub_mp3_file_id:** `12Nc_LP5PVarYNaaTvYdY9Mgp-MiOcgCi`
- **drive_output_dub_mp3_filename:** `__CREATE_ORIGINAL___uk_garage_dub.mp3`
- **drive_output_dub_mp3_link:** `https://drive.google.com/file/d/12Nc_LP5PVarYNaaTvYdY9Mgp-MiOcgCi/view?usp=drivesdk`
- **drive_output_file_id:** `1hbBmxPE1_A5GNw3rbOnGjed6rv929EQg`
- **drive_output_filename:** `__CREATE_ORIGINAL___uk_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1hbBmxPE1_A5GNw3rbOnGjed6rv929EQg/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1VFTogI_RMAh5AcmNXIjcTv5hstm9Fiqj`
- **drive_output_mp3_filename:** `__CREATE_ORIGINAL___uk_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1VFTogI_RMAh5AcmNXIjcTv5hstm9Fiqj/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **drive_output_stems_pack_file_id:** `1pCxE5DSalyI3j4f_f-IyxVCbIM40hKEm`
- **drive_output_stems_pack_filename:** `__CREATE_ORIGINAL___uk_garage_stems_pack.zip`
- **drive_output_stems_pack_link:** `https://drive.google.com/file/d/1pCxE5DSalyI3j4f_f-IyxVCbIM40hKEm/view?usp=drivesdk`
- **dsp_bpm:** `132.09`
- **dsp_crest_factor_db:** `10.53 dB`
- **dsp_integrated_lufs:** `-9.04 LUFS`
- **dsp_key_camelot:** `12B`
- **dsp_sub_mono_correlation_120hz:** `0.9993`
- **dsp_true_peak_dbtp:** `-1.05 dBTP`
- **engine_used:** `ace_step_15_xl_sft`
- **melodic_density:** `bass_hook_stabs`
- **quality_mode:** `studio`
- **song_root_id:** `a6b2891c-4a13-4c46-9694-a910cae306bd`
- **song_version_label:** `v1`
- **songwriter_caption_chars:** `357`
- **songwriter_source:** `deterministic_genre_blueprint`
- **staging_b2_key:** ``
- **synth_b2_key:** `synth/2b378aed-4327-406a-8efd-9b461aebbe11/CREATE_ORIGINAL_uk_garage_synth.wav`
- **synth_engine_used:** `ace_step_15_xl_sft`
- **synth_gpu_type:** `L4`
- **synth_model_mode:** `ace_step_15_xl_sft_gpu`
- **version_hash:** `v1-c03db52de3eb`
- **vocal_mode:** `build_hook_only`
