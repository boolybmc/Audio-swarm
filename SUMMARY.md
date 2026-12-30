# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-30T23:08:12Z`
- **Job ID:** `f2f5601e-7d4c-42b7-b022-7a249c7e437c`
- **Track ID:** `30a925e2-e765-40dc-9431-48669b90a253`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_music_v1_flash`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** fallback (Modal unreachable: RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_music_v1_flash' (reason=acemusic_service_start_exit_124:timeout after 120s). Expected cached weights in '/models_cache/acestep-v15-xl-turbo'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.; continued with live DSP mastering and Serato DJ tagging)
- **Neural Execution Mode:** `fallback` (is_fallback=`True`, remix_strength=`0.657`)
- **Neural Fallback Reason:** `RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_music_v1_flash' (reason=acemusic_service_start_exit_124:timeout after 120s). Expected cached weights in '/models_cache/acestep-v15-xl-turbo'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.`

## Failure Diagnostics
- **Error:** `StrictNeuralExecutionError: RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_music_v1_flash' (reason=acemusic_service_start_exit_124:timeout after 120s). Expected cached weights in '/models_cache/acestep-v15-xl-turbo'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.`

## Track Manifest
- **Filename:** `__CREATE_ORIGINAL__`
- **Target Genre:** `tech_house`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `True`

## DSP Physics
- **BPM / Key:** `128.00 BPM` / `8A` (`A minor`)
- **Swing Ratio:** `52.0%`
- **Sub Mono Correlation (<120 Hz):** `0.9900`
- **Integrated LUFS:** `-9.00 LUFS`
- **True Peak:** `-1.00 dBTP`
- **Crest Factor:** `8.00 dB`

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`

## Stage Timings
- `setup_and_ingest=9.2s` · `crate_dna_calibrate=47.0s` · `dsp_and_prompt=0.0s` · `total_sec=223.2s`

## Output Artifacts
- _None yet_
