# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T19:26:58Z`
- **Job ID:** `959c672c-b0eb-41c8-a545-c5fa794b1132`
- **Track ID:** `34c3e4a4-7a87-430d-a19e-ba3730855cea`
- **Status:** `completed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** completed (modal_l4)
- **Neural Execution Mode:** `neural` (is_fallback=`False`, remix_strength=`0.658`)
- **Neural Checkpoint:** `ACE-Music/acestep-v15-xl-sft`

## Track Manifest
- **Filename:** `original_uk_garage.wav`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `True`

## DSP Physics
- **BPM / Key:** `132.05 BPM` / `9B` (`G major`)
- **Swing Ratio:** `64.3%`
- **Sub Mono Correlation (<120 Hz):** `0.9968`
- **Integrated LUFS:** `-9.00 LUFS`
- **True Peak:** `-1.04 dBTP`
- **Crest Factor:** `10.77 dB`

## Calibrated 3-Gate Critic
- **Accepted:** `True`
- **DSP Hard Pass:** `True`
- **CLAP2 Anchor / Text Sim:** `0.8500` / `0.2805`
- **Gemini Structure Score:** `None`
- **Composite Score:** `0.8780`
- **Feedback:** All active critic gates passed; cleared for next stage.

## Serato Auto Hotcues
- **Cues (5):** `Intro 0:01` (bar 0), `Drop 1 0:59` (bar 32), `Breakdown 1:28` (bar 48), `Drop 2 1:57` (bar 64), `Outro 1:59` (bar 65)

## Quality & Producer Taste Brain
- **Quality Mode:** `master`
- **Best-of-N Rerank:** Picked `#2/3` (score `5.82/10`)
- **Taste Stage:** `personalized` · Affinity `0.98`

## Stage Timings
- `setup_and_ingest=4.7s` · `dsp_and_prompt=1.7s` · `modal_synth=398.8s` · `club_humanizer=11.6s` · `club_master=13.0s` · `critic_3gate=27.2s` · `tagging_and_upload=9.6s` · `total_sec=467.3s`

## Output Artifacts
- **audio_integrity_flatness:** `0.0720`
- **audio_integrity_passed:** `true`
- **audio_integrity_tonal_p2m_db:** `24.97`
- **audio_integrity_zcr:** `0.1154`
- **bpm_grid_snapped_from:** `132.66`
- **bpm_grid_snapped_to:** `132.00`
- **clap2_scorer_mode:** `clap2_l_open_clip`
- **clap2_tunejury_score:** `5.16`
- **club_humanizer_bass_projected:** `false`
- **club_humanizer_bus_glue_gr_db:** `0.64`
- **club_humanizer_crate_eq_applied:** `true`
- **club_humanizer_drift_compensated:** `false`
- **club_humanizer_dub_space:** `false`
- **club_humanizer_hf_drift_db:** `1.10`
- **club_humanizer_mode:** `2bus_de_ai_finisher`
- **club_humanizer_mud_delta:** `0.484->0.313`
- **club_humanizer_shimmer_delta:** `0.128->0.109`
- **club_humanizer_sidechain_db:** `0.00`
- **club_humanizer_stem_drums_db:** `+0.00`
- **club_humanizer_stem_other_db:** `+0.00`
- **club_humanizer_vocal_demask_db:** `0.00`
- **club_humanizer_width_drift_pct:** `3.57`
- **drive_output_file_id:** `1VVexNEZAiyfI6zyfntMAmB8L-PKWiFIm`
- **drive_output_filename:** `original_uk_garage_uk_garage_master.aiff`
- **drive_output_link:** `https://drive.google.com/file/d/1VVexNEZAiyfI6zyfntMAmB8L-PKWiFIm/view?usp=drivesdk`
- **drive_output_mp3_file_id:** `1Mt26WMns9eVcDwoQkXSWuc93DKlrtXF5`
- **drive_output_mp3_filename:** `original_uk_garage_uk_garage_master.mp3`
- **drive_output_mp3_link:** `https://drive.google.com/file/d/1Mt26WMns9eVcDwoQkXSWuc93DKlrtXF5/view?usp=drivesdk`
- **drive_output_status:** `uploaded`
- **dsp_bpm:** `132.05`
- **dsp_crest_factor_db:** `10.77 dB`
- **dsp_integrated_lufs:** `-9.00 LUFS`
- **dsp_key_camelot:** `9B`
- **dsp_sub_mono_correlation_120hz:** `0.9968`
- **dsp_true_peak_dbtp:** `-1.04 dBTP`
- **engine_used:** `ace_step_15_xl_sft`
- **melodic_density:** `bass_hook_stabs`
- **quality_mode:** `master`
- **song_root_id:** `959c672c-b0eb-41c8-a545-c5fa794b1132`
- **song_version_label:** `v1`
- **songwriter_caption_chars:** `387`
- **songwriter_source:** `deterministic_genre_blueprint`
- **staging_b2_key:** ``
- **synth_b2_key:** `synth/34c3e4a4-7a87-430d-a19e-ba3730855cea/original_uk_garage_uk_garage_synth.wav`
- **synth_engine_used:** `ace_step_15_xl_sft`
- **synth_gpu_type:** `NVIDIA A10`
- **synth_model_mode:** `ace_step_15_xl_sft_gpu`
- **version_hash:** `v1-f4247ad30c45`
- **vocal_mode:** `build_hook_only`
