# SUMMARY.md — Audio-swarm Latest Job Status

- **Updated (UTC):** `2026-12-29T22:11:46Z`
- **Job ID:** `2430c231-ee6e-4eaf-b991-648a67297282`
- **Track ID:** `4e73dd00-6031-463d-b71c-ca95ab8a8218`
- **Status:** `failed`
- **Compute Tier:** `modal_l4`
- **Retries:** `0`
- **Estimated Spend:** `$0.00` ($0/month guardrail)
- **Engine:** `ace_step_15_xl_sft`
- **Execution Mode:** `live`
- **Live Readiness:** `drive=set, b2=set, neon=set, gemini=set, modal=set`
- **Routing Reason:** Selected Modal Starter L4 (spend $0.00/$28.00, active 0/2).
- **Neural Synthesis:** fallback (Modal unreachable: RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_step_15_xl_sft' (reason=acestep_v15_generate_failed:Insufficient free VRAM: need ~11.1 GB, only 11.0 GB available. Reduce batch size (currently 2) or audio duration (currently 319s).). Expected cached weights in '/models_cache/acestep-v15-xl-sft'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.; continued with live DSP mastering and Serato DJ tagging)
- **Neural Execution Mode:** `fallback` (is_fallback=`True`, remix_strength=`0.68`)
- **Neural Fallback Reason:** `RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_step_15_xl_sft' (reason=acestep_v15_generate_failed:Insufficient free VRAM: need ~11.1 GB, only 11.0 GB available. Reduce batch size (currently 2) or audio duration (currently 319s).). Expected cached weights in '/models_cache/acestep-v15-xl-sft'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.`

## Failure Diagnostics
- **Error:** `StrictNeuralExecutionError: RuntimeError: StrictNeuralExecutionError: Strict Neural Mode blocked DSP fallback for engine='ace_step_15_xl_sft' (reason=acestep_v15_generate_failed:Insufficient free VRAM: need ~11.1 GB, only 11.0 GB available. Reduce batch size (currently 2) or audio duration (currently 319s).). Expected cached weights in '/models_cache/acestep-v15-xl-sft'. Run GitHub Actions workflow 'Warmup Modal Model Weights' (.github/workflows/warmup_modal_weights.yml) or disable Strict Neural Mode.`

## Track Manifest
- **Filename:** `Diffrent - A Little Closer (Extended).mp3`
- **Target Genre:** `uk_garage`
- **Rights Attestation Confirmed:** `True`
- **Private / Unreleased:** `False`

## DSP Physics
- **BPM / Key:** `144.23 BPM` / `6A` (`G minor`)
- **Swing Ratio:** `52.6%`
- **Sub Mono Correlation (<120 Hz):** `0.9595`
- **Integrated LUFS:** `-8.18 LUFS`
- **True Peak:** `0.67 dBTP`
- **Crest Factor:** `9.32 dB`

## Quality & Producer Taste Brain
- **Quality Mode:** `studio`

## Stage Timings
- `setup_and_ingest=10.7s` · `dsp_and_prompt=23.5s` · `total_sec=180.0s`

## Output Artifacts
- _None yet_
