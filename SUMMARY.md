# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T23:08:58Z`
- **Job ID:** `32bd43d8-0168-49a5-b78f-83ccc8ac76b1`
- **Track ID:** `9a0b42ea-0c8a-4eb2-818b-5a6a70ceb414`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_music_v1_flash`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** fallback (Modal unreachable: RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_music_v1_flash' (reason=acemusic_service_start_exit_124:timeout after 120s). Expected cached weights in '/models_cache/acestep-v15-xl-turbo'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.; continued with live DSP mastering and Serato DJ tagging)
- **Neural Execution Mode:** `fallback` (is_fallback=`True`, remix_strength=`0.655`)
- **Neural Fallback Reason:** `RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_music_v1_flash' (reason=acemusic_service_start_exit_124:timeout after 120s). Expected cached weights in '/models_cache/acestep-v15-xl-turbo'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.`

## Failure Diagnostics
- **Error:** `StrictNeuralExecutionError: RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_music_v1_flash' (reason=acemusic_service_start_exit_124:timeout after 120s). Expected cached weights in '/models_cache/acestep-v15-xl-turbo'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.`

## Track Manifest
- **Filename:** `__CREATE_ORIGINAL__`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `True`

## DSP Physics
- **BPM / Key:** `132.00 BPM` / `8A` (`A minor`)
- **Swing Ratio:** `58.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9900`
- **Integrated LUFS:** `-9.00 LUFS`
- **True Peak:** `-1.00 dBTP`
- **Crest Factor:** `8.00 dB`

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`

## Stage Timings
- `setup_and_ingest=8.7s` · `crate_dna_calibrate=58.2s` · `dsp_and_prompt=0.0s` · `total_sec=259.4s`

## Output Artifacts
- _None yet_
